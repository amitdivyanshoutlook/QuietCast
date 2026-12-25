# QuietCast

Real-time PC system audio streaming and live Indian-language translation over local Wi-Fi. Capture Windows 11 WASAPI loopback audio, translate it live into Hindi, Hinglish, English, or regional Indian languages via Gemini Live Translate, and listen or read captions on any phone browser on the same network.

## Features
- **Original Audio Mode (`/audio`)**: Low-latency raw PCM streaming of your PC's system audio directly to your phone.
- **Live Translate Mode (`/audio-live`)**: Real-time audio dubbing and dual captions (source + translated) using the Gemini Live Translate API.
- **Multi-Language Support**: Supports global source languages (`auto`, `en`, `hi`, `es`, `fr`, `de`, `ja`, `ko`, `zh`, `ar`, `pt`, `ru`, `it`) and Indian target languages (`en`, `hi`, `hinglish`, `bn`, `gu`, `kn`, `ml`, `mr`, `pa`, `ta`, `te`, `ur`).
- **QR Code Onboarding**: Prints an ASCII QR code in the terminal on startup so phones can connect instantly.
- **Multi-Client Sessions**: Multiple phones can connect simultaneously to the same or different `(source, target)` translation pairs.

## Prerequisites
- **Windows 11** (or Windows 10) PC with WASAPI loopback support
- **Python 3.10+** installed
- A free **Google AI Studio API Key** (required only for **Live Translate** mode; **Original Audio** mode works offline without a key)
- PC and phone connected to the **same Wi-Fi / LAN network**

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/amitdivyanshoutlook/QuietCast.git
   cd QuietCast
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Set your Gemini API key (do **not** hardcode it in the script):
   - **PowerShell (current session):**
     ```powershell
     $env:GEMINI_API_KEY="your_api_key_here"
     ```
   - **Command Prompt (CMD):**
     ```cmd
     set GEMINI_API_KEY=your_api_key_here
     ```
   - **Optional configuration:**
     - `QUIETCAST_PORT` (default: `9090`)
     - `GEMINI_LIVE_MODEL` (default: `gemini-4-live-translate`)

## How to Run

### Option 1: Using the Launcher (Windows)
Double-click `run.bat` (or run it from terminal). It activates the virtual environment if present and starts the server.

### Option 2: Manual Run
```bash
python quietcast_server.py
```

1. Scan the **QR code** printed in the terminal using your phone's camera, **or** open the URL shown (e.g., `http://192.168.1.10:9090`) in your phone's browser.
2. Raise your phone's **Media** volume and tap **Tap to Listen**.
3. Choose **Original Audio** or **Live Translate**, select your source/target languages, and play audio on your PC.

> **Firewall Tip:** If your phone cannot open the URL, allow Python through **Windows Defender Firewall** for **Private networks**.

## API Endpoints
- `GET /` — Serves the mobile web interface (`index.html`)
- `GET /api/languages` — Lists supported source and target languages
- `GET /api/health` — Returns server status, audio device, API key configuration state, and active client counts
- `WS /audio` — Streams raw PC loopback audio (PCM)
- `WS /audio-live?source=en&target=hi` — Streams translated 24 kHz mono PCM audio and JSON captions

## License
Licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
