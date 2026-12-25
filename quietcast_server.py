import asyncio
import base64
import json
import logging
import os
import socket
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import numpy as np
import pyaudiowpatch as pyaudio
import qrcode
import uvicorn
import websockets
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

# ---------------------------------------------------------------------------
# Configuration & Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("quietcast")

PORT = int(os.environ.get("QUIETCAST_PORT", "9090"))
CHUNK_FRAMES = 1024
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
MODEL_NAME = os.environ.get("GEMINI_LIVE_MODEL", "gemini-4-live-translate")

GEMINI_WS_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
    f"?key={GEMINI_API_KEY}"
)

# Supported languages:
# - Source (PC Video): all entries below
# - Target (Phone Audio): English + Indian languages ("indian_target": True)
SUPPORTED_LANGUAGES: Dict[str, dict] = {
    # --- Source-only / Global PC video languages ---
    "auto": {"name": "Auto Detect", "native": "Auto", "source_only": True},
    "es": {"name": "Spanish", "native": "Español", "source_only": True},
    "fr": {"name": "French", "native": "Français", "source_only": True},
    "de": {"name": "German", "native": "Deutsch", "source_only": True},
    "ja": {"name": "Japanese", "native": "日本語", "source_only": True},
    "ko": {"name": "Korean", "native": "한국어", "source_only": True},
    "zh": {"name": "Mandarin", "native": "中文", "source_only": True},
    "ar": {"name": "Arabic", "native": "العربية", "source_only": True},
    "pt": {"name": "Portuguese", "native": "Português", "source_only": True},
    "ru": {"name": "Russian", "native": "Русский", "source_only": True},
    "it": {"name": "Italian", "native": "Italiano", "source_only": True},
    # --- Target-enabled: English + Indian languages ---
    "en": {"name": "English", "native": "English", "target_code": "en", "indian_target": True},
    "hi": {"name": "Hindi", "native": "हिन्दी", "target_code": "hi", "indian_target": True},
    "hinglish": {
        "name": "Hinglish",
        "native": "Hinglish (Mix)",
        "target_code": "hi",
        "indian_target": True,
        "hint": (
            "Translate into natural, everyday Hinglish (a smooth conversational mix "
            "of Hindi and common English technical/daily words, just like educated "
            "Indian speakers talk)."
        ),
    },
    "bn": {"name": "Bengali", "native": "বাংলা", "target_code": "bn", "indian_target": True},
    "gu": {"name": "Gujarati", "native": "ગુજરાતી", "target_code": "gu", "indian_target": True},
    "kn": {"name": "Kannada", "native": "ಕನ್ನಡ", "target_code": "kn", "indian_target": True},
    "ml": {"name": "Malayalam", "native": "മലയാളം", "target_code": "ml", "indian_target": True},
    "mr": {"name": "Marathi", "native": "मराठी", "target_code": "mr", "indian_target": True},
    "pa": {"name": "Punjabi", "native": "ਪੰਜਾਬੀ", "target_code": "pa", "indian_target": True},
    "ta": {"name": "Tamil", "native": "தமிழ்", "target_code": "ta", "indian_target": True},
    "te": {"name": "Telugu", "native": "తెలుగు", "target_code": "te", "indian_target": True},
    "ur": {"name": "Urdu", "native": "اردو", "target_code": "ur", "indian_target": True},
}


def build_system_instruction(source_lang: str, target_lang: str) -> str:
    src_info = SUPPORTED_LANGUAGES.get(source_lang, SUPPORTED_LANGUAGES["auto"])
    tgt_info = SUPPORTED_LANGUAGES.get(target_lang, SUPPORTED_LANGUAGES["hi"])

    src_clause = (
        "Detect the spoken source language automatically."
        if source_lang == "auto"
        else f"The input audio is primarily spoken in {src_info['name']}."
    )
    tgt_clause = tgt_info.get(
        "hint",
        f"Translate naturally and accurately into conversational {tgt_info['name']}.",
    )
    return (
        f"{src_clause} {tgt_clause} "
        "Match each distinct speaker's tone, pitch, and pacing closely so "
        "different speakers remain easy to distinguish. Keep latency low and "
        "avoid adding filler commentary or explaining the translation."
    )


# ---------------------------------------------------------------------------
# Translation Session Management
# ---------------------------------------------------------------------------
@dataclass
class TranslationSession:
    source_lang: str
    target_lang: str
    clients: Set[WebSocket] = field(default_factory=set)
    in_queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=8))
    task: Optional[asyncio.Task] = None
    active: bool = True

    @property
    def key(self) -> Tuple[str, str]:
        return (self.source_lang, self.target_lang)

    def clear_queue(self) -> None:
        while not self.in_queue.empty():
            try:
                self.in_queue.get_nowait()
            except asyncio.QueueEmpty:
                break


raw_clients: Set[WebSocket] = set()
raw_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=12)
sessions: Dict[Tuple[str, str], TranslationSession] = {}

event_loop: Optional[asyncio.AbstractEventLoop] = None
stop_event = threading.Event()
stream_info = {"rate": 48000, "channels": 2, "device": "Initializing..."}


# ---------------------------------------------------------------------------
# Utilities & Audio Processing
# ---------------------------------------------------------------------------
def get_local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def print_qr(url: str) -> None:
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.make(fit=True)
    qr.print_ascii(invert=True)


def to_16k_mono_pcm(pcm_bytes: bytes, orig_rate: int, channels: int) -> bytes:
    """Downmixes cleanly to 16 kHz mono 16-bit PCM while preserving vocal timbre."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if orig_rate == 48000:
        trim = (len(samples) // 3) * 3
        if trim <= 0:
            return b""
        samples = samples[:trim].reshape(-1, 3).mean(axis=1)
    elif orig_rate != 16000:
        new_len = int(len(samples) * 16000 / orig_rate)
        if new_len <= 0:
            return b""
        samples = np.interp(
            np.linspace(0, len(samples) - 1, new_len),
            np.arange(len(samples)),
            samples,
        )
    return np.clip(samples, -32768, 32767).astype(np.int16).tobytes()


async def send_bytes_safe(ws: WebSocket, chunk: bytes) -> bool:
    try:
        await asyncio.wait_for(ws.send_bytes(chunk), timeout=0.3)
        return True
    except Exception:
        return False


async def send_text_safe(ws: WebSocket, text: str) -> bool:
    try:
        await asyncio.wait_for(ws.send_text(text), timeout=0.3)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Audio Capture Worker (WASAPI Loopback)
# ---------------------------------------------------------------------------
def audio_capture_worker() -> None:
    with pyaudio.PyAudio() as p:
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        except OSError:
            logger.error("WASAPI is not available on this system.")
            stream_info["device"] = "ERROR: WASAPI unavailable"
            return

        dev = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
        if not dev["isLoopbackDevice"]:
            for lb in p.get_loopback_device_info_generator():
                if dev["name"] in lb["name"]:
                    dev = lb
                    break
            else:
                logger.error("Default loopback device not found.")
                stream_info["device"] = "ERROR: Loopback not found"
                return

        rate = int(dev["defaultSampleRate"])
        channels = min(2, int(dev["maxInputChannels"]))
        stream_info.update({"rate": rate, "channels": channels, "device": dev["name"]})
        logger.info("Capturing: %s (%d Hz, %dch, 16-bit PCM)", dev["name"], rate, channels)

        pcm_16k_buffer = bytearray()

        def enqueue_chunk(data: bytes) -> None:
            if raw_clients:
                if raw_queue.full():
                    try:
                        raw_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    raw_queue.put_nowait(data)
                except asyncio.QueueFull:
                    pass

            active_sessions = [s for s in sessions.values() if s.clients and s.active]
            if active_sessions and GEMINI_API_KEY:
                chunk_16k = to_16k_mono_pcm(data, rate, channels)
                pcm_16k_buffer.extend(chunk_16k)
                # 100 ms chunks at 16 kHz mono 16-bit = 3200 bytes
                while len(pcm_16k_buffer) >= 3200:
                    frame_100ms = bytes(pcm_16k_buffer[:3200])
                    del pcm_16k_buffer[:3200]
                    for session in active_sessions:
                        if session.in_queue.full():
                            try:
                                session.in_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                pass
                        try:
                            session.in_queue.put_nowait(frame_100ms)
                        except asyncio.QueueFull:
                            pass
            else:
                pcm_16k_buffer.clear()

        def callback(in_data, frame_count, time_info, status):
            if event_loop is not None and not stop_event.is_set():
                event_loop.call_soon_threadsafe(enqueue_chunk, in_data)
            return (None, pyaudio.paContinue)

        with p.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=rate,
            frames_per_buffer=CHUNK_FRAMES,
            input=True,
            input_device_index=dev["index"],
            stream_callback=callback,
        ):
            while not stop_event.is_set():
                stop_event.wait(0.2)


# ---------------------------------------------------------------------------
# Broadcasters & Gemini Live Bridge
# ---------------------------------------------------------------------------
async def broadcast_raw_worker() -> None:
    while not stop_event.is_set():
        try:
            chunk = await asyncio.wait_for(raw_queue.get(), timeout=0.5)
        except asyncio.TimeoutError:
            continue
        if not raw_clients:
            continue
        active = list(raw_clients)
        results = await asyncio.gather(*(send_bytes_safe(ws, chunk) for ws in active))
        for ws, ok in zip(active, results):
            if not ok:
                raw_clients.discard(ws)


async def broadcast_session_bytes(session: TranslationSession, chunk: bytes) -> None:
    if not session.clients:
        return
    active = list(session.clients)
    results = await asyncio.gather(*(send_bytes_safe(ws, chunk) for ws in active))
    for ws, ok in zip(active, results):
        if not ok:
            session.clients.discard(ws)


async def broadcast_session_text(session: TranslationSession, payload: dict) -> None:
    if not session.clients:
        return
    msg = json.dumps(payload, ensure_ascii=False)
    active = list(session.clients)
    results = await asyncio.gather(*(send_text_safe(ws, msg) for ws in active))
    for ws, ok in zip(active, results):
        if not ok:
            session.clients.discard(ws)


async def run_gemini_session(session: TranslationSession) -> None:
    """Runs an isolated Gemini Live Translate bridge for a (source, target) pair."""
    key_label = f"{session.source_lang}->{session.target_lang}"
    target_info = SUPPORTED_LANGUAGES.get(session.target_lang, SUPPORTED_LANGUAGES["hi"])
    api_target_code = target_info.get("target_code", "hi")
    backoff = 1.0

    while session.active and session.clients and not stop_event.is_set():
        if not GEMINI_API_KEY:
            await broadcast_session_text(
                session,
                {"type": "error", "text": "GEMINI_API_KEY is not configured on PC."},
            )
            await asyncio.sleep(2.0)
            continue

        try:
            session.clear_queue()
            logger.info("[%s] Connecting to Gemini Live Translate...", key_label)
            await broadcast_session_text(
                session,
                {"type": "status", "text": f"Connecting ({key_label})..."},
            )

            async with websockets.connect(
                GEMINI_WS_URL, max_size=None, ping_interval=20, ping_timeout=20
            ) as gws:
                backoff = 1.0  # reset on healthy connect
                setup_msg = {
                    "setup": {
                        "model": f"models/{MODEL_NAME}",
                        "systemInstruction": {
                            "parts": [
                                {
                                    "text": build_system_instruction(
                                        session.source_lang, session.target_lang
                                    )
                                }
                            ]
                        },
                        "generationConfig": {
                            "responseModalities": ["AUDIO"],
                            "translationConfig": {
                                "targetLanguageCode": api_target_code,
                                "echoTargetLanguage": False,
                            },
                        },
                        "inputAudioTranscription": {},
                        "outputAudioTranscription": {},
                    }
                }
                await gws.send(json.dumps(setup_msg))
                logger.info("[%s] Gemini Live session ready.", key_label)
                await broadcast_session_text(
                    session,
                    {"type": "status", "text": "Live"},
                )

                async def sender():
                    while session.active and session.clients and not stop_event.is_set():
                        try:
                            pcm_chunk = await asyncio.wait_for(
                                session.in_queue.get(), timeout=0.5
                            )
                        except asyncio.TimeoutError:
                            continue
                        b64 = base64.b64encode(pcm_chunk).decode("ascii")
                        await gws.send(
                            json.dumps(
                                {
                                    "realtimeInput": {
                                        "audio": {
                                            "data": b64,
                                            "mimeType": "audio/pcm;rate=16000",
                                        }
                                    }
                                }
                            )
                        )

                async def receiver():
                    try:
                        async for message in gws:
                            if not session.active or not session.clients:
                                break
                            data = json.loads(message)
                            sc = data.get("serverContent")
                            if not sc:
                                continue

                            if "inputTranscription" in sc:
                                txt = sc["inputTranscription"].get("text", "")
                                if txt:
                                    await broadcast_session_text(
                                        session, {"type": "src", "text": txt}
                                    )

                            if "outputTranscription" in sc:
                                txt = sc["outputTranscription"].get("text", "")
                                if txt:
                                    await broadcast_session_text(
                                        session, {"type": "tgt", "text": txt}
                                    )

                            model_turn = sc.get("modelTurn", {})
                            for part in model_turn.get("parts", []):
                                inline = part.get("inlineData")
                                if inline and "data" in inline:
                                    pcm_24k = base64.b64decode(inline["data"])
                                    await broadcast_session_bytes(session, pcm_24k)
                    except (asyncio.CancelledError, websockets.exceptions.ConnectionClosed):
                        pass

                send_task = asyncio.create_task(sender())
                recv_task = asyncio.create_task(receiver())
                try:
                    _, pending = await asyncio.wait(
                        {send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED
                    )
                finally:
                    for task in (send_task, recv_task):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(send_task, recv_task, return_exceptions=True)
                    try:
                        await gws.close(code=1000)
                    except Exception:
                        pass

        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.warning("[%s] Gemini bridge error: %s", key_label, exc)
            await broadcast_session_text(
                session,
                {"type": "status", "text": f"Reconnecting ({backoff:.0f}s)..."},
            )
            await asyncio.sleep(backoff)
            backoff = min(backoff * 1.5, 10.0)

    logger.info("[%s] Translation session stopped.", key_label)


def get_or_create_session(source_lang: str, target_lang: str) -> TranslationSession:
    key = (source_lang, target_lang)
    session = sessions.get(key)
    if session is None or not session.active:
        session = TranslationSession(source_lang=source_lang, target_lang=target_lang)
        sessions[key] = session
        session.task = asyncio.create_task(run_gemini_session(session))
    return session


async def cleanup_session_if_empty(session: TranslationSession) -> None:
    if not session.clients and session.active:
        session.active = False
        sessions.pop(session.key, None)
        if session.task and not session.task.done():
            session.task.cancel()


# ---------------------------------------------------------------------------
# FastAPI Lifecycle & Routes
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global event_loop
    event_loop = asyncio.get_running_loop()
    stop_event.clear()

    t = threading.Thread(target=audio_capture_worker, daemon=True)
    t.start()
    raw_task = asyncio.create_task(broadcast_raw_worker())

    url = f"http://{get_local_ip()}:{PORT}"
    print("\n" + "=" * 60)
    print(f"  QuietCast Multi-Language Live Server -> {url}")
    if not GEMINI_API_KEY:
        print("  WARNING: GEMINI_API_KEY not set (Original Audio still works)")
    print("=" * 60)
    print_qr(url)

    yield

    stop_event.set()
    raw_task.cancel()
    for s in list(sessions.values()):
        s.active = False
        if s.task:
            s.task.cancel()
    sessions.clear()


app = FastAPI(title="QuietCast", version="2.0.0", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")


@app.get("/api/languages")
async def get_languages():
    source_list = [
        {"code": code, "name": info["name"], "native": info["native"]}
        for code, info in SUPPORTED_LANGUAGES.items()
    ]
    target_list = [
        {"code": code, "name": info["name"], "native": info["native"]}
        for code, info in SUPPORTED_LANGUAGES.items()
        if info.get("indian_target", False)
    ]
    return JSONResponse({"source": source_list, "target": target_list})


@app.get("/api/health")
async def health():
    return JSONResponse(
        {
            "status": "ok",
            "api_key_configured": bool(GEMINI_API_KEY),
            "device": stream_info["device"],
            "raw_clients": len(raw_clients),
            "active_sessions": {
                f"{k[0]}->{k[1]}": len(v.clients) for k, v in sessions.items()
            },
        }
    )


@app.websocket("/audio")
async def raw_audio_ws(websocket: WebSocket):
    await websocket.accept()
    raw_clients.add(websocket)
    await websocket.send_text(
        json.dumps(
            {
                "type": "config",
                "rate": stream_info["rate"],
                "channels": stream_info["channels"],
            }
        )
    )
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        raw_clients.discard(websocket)


@app.websocket("/audio-live")
async def live_translate_ws(
    websocket: WebSocket,
    source: str = Query("auto"),
    target: str = Query("hi"),
):
    await websocket.accept()

    if source not in SUPPORTED_LANGUAGES:
        source = "auto"
    if target not in SUPPORTED_LANGUAGES or not SUPPORTED_LANGUAGES[target].get(
        "indian_target", False
    ):
        target = "hi"

    session = get_or_create_session(source, target)
    session.clients.add(websocket)

    await websocket.send_text(
        json.dumps(
            {
                "type": "config",
                "rate": 24000,
                "channels": 1,
                "source": source,
                "target": target,
            }
        )
    )
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        session.clients.discard(websocket)
        await cleanup_session_if_empty(session)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")