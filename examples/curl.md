# Gemweb2api with curl

Windows 10/11 already ship a real curl as **`curl.exe`**. Use that full name in
PowerShell — plain `curl` there is an alias for `Invoke-WebRequest`, which takes
completely different arguments. (In cmd.exe, `curl` is the real one.)

Set your key once per window. It is the key from your `config.json` (or one you
made in the dashboard) — the examples below never contain a real key:

```powershell
# PowerShell
$env:GEMWEB2API_API_KEY = "YOUR_API_KEY"
```

```bat
:: cmd.exe
set GEMWEB2API_API_KEY=YOUR_API_KEY
```

The server must be running (`run.bat`). Base URL below is the default
`http://localhost:8081`; change the port if your `config.json` says otherwise.

## Is it up?

```bat
curl.exe http://localhost:8081/health
```

## List models

```powershell
# PowerShell
curl.exe http://localhost:8081/v1/models -H "Authorization: Bearer $env:GEMWEB2API_API_KEY"
```

```bat
:: cmd.exe
curl.exe http://localhost:8081/v1/models -H "Authorization: Bearer %GEMWEB2API_API_KEY%"
```

## Chat (the reliable way: body in a file)

Quoting JSON inside cmd.exe and PowerShell is where everyone loses an hour.
Put the body in `request.json` instead:

```json
{
  "model": "gemini-4-neon",
  "messages": [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Explain MCP in two lines."}
  ]
}
```

Omit `"model"` entirely to use the gateway's default. Then:

```powershell
# PowerShell
curl.exe http://localhost:8081/v1/chat/completions -H "Content-Type: application/json" -H "Authorization: Bearer $env:GEMWEB2API_API_KEY" -d "@request.json"
```

```bat
:: cmd.exe
curl.exe http://localhost:8081/v1/chat/completions -H "Content-Type: application/json" -H "Authorization: Bearer %GEMWEB2API_API_KEY%" -d @request.json
```

Note the quotes around `"@request.json"` in PowerShell — `@` is a PowerShell
operator, so unquoted it will not reach curl.

## Streaming

Add `"stream": true` to `request.json` and `-N` (no buffering) to curl, and the
answer arrives as Server-Sent Events, ending with `data: [DONE]`:

```powershell
curl.exe -N http://localhost:8081/v1/chat/completions -H "Content-Type: application/json" -H "Authorization: Bearer $env:GEMWEB2API_API_KEY" -d "@request.json"
```

Lines starting with `:` are heartbeats that keep the connection alive while
Gemini thinks — ignore them in your own parser.

## Responses API shape

`POST /v1/responses` takes the newer shape:

```json
{
  "model": "gemini-4-neon",
  "input": "Explain MCP in two lines."
}
```

```powershell
curl.exe http://localhost:8081/v1/responses -H "Content-Type: application/json" -H "Authorization: Bearer $env:GEMWEB2API_API_KEY" -d "@request.json"
```

## Skills

In this build (a 404 means the server you are pointing at is older — update
it; chat still uses skills server-side either way). A skill-level failure
comes back as HTTP 200 with `{"ok": false, "result": "Error: ..."}`:

```powershell
curl.exe http://localhost:8081/v1/skills -H "Authorization: Bearer $env:GEMWEB2API_API_KEY"
```

`skill.json`:

```json
{"input": "3 bullets, for a beginner:\n\n<paste the text to summarize here>"}
```

```powershell
curl.exe http://localhost:8081/v1/skills/summarize -H "Content-Type: application/json" -H "Authorization: Bearer $env:GEMWEB2API_API_KEY" -d "@skill.json"
```

Structured skills also accept `args`, for example web-fetch:
`{"args": {"url": "https://example.com"}, "input": "https://example.com"}`.

## Images

An image is a message part with a base64 data URL (or a public `https://` URL).
Building that JSON by hand in curl is miserable — use the CLI, which does it
for you:

```bat
chat.bat --attach photo.png "What is in this picture?"
```

## Admin diagnostics (admin key, not the API key)

```powershell
$env:GEMWEB2API_ADMIN_KEY = "YOUR_ADMIN_KEY"
curl.exe http://localhost:8081/admin/diagnostics -H "Authorization: Bearer $env:GEMWEB2API_ADMIN_KEY"
```

The admin key is the one the server prints at every startup (`sk-gemini`
until you change it, when you started from `config.example.json`). A
dashboard client API key does not unlock `/admin/*`. Keep it out of
scripts and screenshots; an environment variable in one window is enough.

## Linux / macOS

Same commands with `curl` and `$GEMWEB2API_API_KEY`, and single quotes work for
inline JSON there:

```bash
curl http://localhost:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GEMWEB2API_API_KEY" \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

## When it fails

| What you see | Usually means |
|---|---|
| `Failed to connect` / `(7)` | Server not running, or wrong port. Start `run.bat`, check `config.json`. |
| `401` | Key missing or wrong. Client endpoints want the API key; `/admin/...` wants the admin key. |
| `404` on `/v1/skills` | Older gateway build without the skill endpoints. |
| Hangs, then answers | Normal for a long generation. Use streaming, or raise curl's patience with `--max-time 600`. |
| PowerShell mangles the JSON | You used inline JSON or unquoted `@file`. Use the file form above. |

`doctor.bat` checks most of this for you.
