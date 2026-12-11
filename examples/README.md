# Examples and clients

Everything here talks to a **running** Gemweb2api server (`run.bat` in the
folder above) at `http://localhost:8081/v1` by default. No file here contains
a real key — they all read `GEMWEB2API_API_KEY` from the environment, or use
`YOUR_API_KEY` placeholders you replace locally.

Set the key once per window (it is the key in your `config.json`, or one you
made in the dashboard):

```powershell
$env:GEMWEB2API_API_KEY = "YOUR_API_KEY"   # PowerShell
```

```bat
set GEMWEB2API_API_KEY=YOUR_API_KEY        :: cmd.exe
```

Optional everywhere: `GEMWEB2API_BASE_URL` (if your port differs),
`GEMWEB2API_MODEL`, `GEMWEB2API_ADMIN_KEY` (diagnostics only),
`GEMWEB2API_TIMEOUT`.

## What's here

| File | What it is |
|---|---|
| `python_client.py` | Stdlib-only Python: models, chat, streaming, skills. No pip install. |
| `javascript_client.mjs` | Plain `fetch`, Node 18+; browser notes inside, including why keys never go in public pages. |
| `powershell_models.ps1` | List models. |
| `powershell_chat.ps1` | One chat request, UTF-8-safe on PowerShell 5.1. |
| `powershell_streaming.ps1` | Streaming answer, piece by piece, via .NET directly. |
| `powershell_image_video.ps1` | Nano Banana 3 image or an Omni video job, with plan check and polling. |
| `media_generation.py` | Same in stdlib Python: `--plan`, images, `--video` jobs, `--auto-fallback`. |
| `curl.md` | `curl.exe` on Windows without the quoting pain, plus a failure table. |
| `postman_collection.json` | Import into Postman; set `{{base_url}}`, `{{root_url}}`, `{{api_key}}`, `{{admin_key}}`, `{{model}}`. |
| `openai-compatible-setup.md` | The exact values for any tool with a custom base URL, and what the gateway does *not* implement. |
| `mcp-config-windows.json` | Generic MCP client config for `../mcp_server.py`, using the `py` launcher. |

## Bigger tools, one folder up

- **`chat.bat` / `gemweb2api_cli.py`** — terminal chat with history, streaming,
  `--model`, `--system`, and `--attach` for images, video, text, PDF and audio;
  plus `models`, `skills`, `skill` and `doctor` subcommands.
- **`mcp_server.py`** — the gateway as MCP tools (`list_models`, `chat`,
  `list_skills`, `run_skill`, `delegate`, `web_fetch`, `diagnostics`) for any
  MCP client. Start from `mcp-config-windows.json`.
- **`doctor.bat`** — checks the install and the live server; run this first
  when an example fails.

## Honest limits

- Skills endpoints (`/v1/skills`), `/admin/diagnostics`, `/docs` and
  `/openapi.json` are in this build. Against an older server those examples
  get a 404 and say so; chat, models and streaming are unaffected.
- Generic file attachments (PDF, mp3/wav/ogg/m4a audio) use an `input_file`
  part and are validated/uploaded by the server; text/code is inlined.
  Honest caveat: whether Gemini Web actually *understands* an uploaded
  PDF/audio/video is not live-verified (mocked-boundary tests only) — see
  the main README's attachments table and limitations.
- Token counts are estimates (the Gemini web UI does not report exact usage),
  so treat cost displays in other tools as fiction.
- These are local-machine examples. Before exposing the gateway beyond your
  own PC, read the main README's security notes and change every default key.
