# gemini-web2api Extended

An OpenAI-compatible API for Google Gemini Web, built on the
[Sophomoresty/gemini-web2api](https://github.com/Sophomoresty/gemini-web2api)
base — same StreamGenerate web protocol, same OpenAI-compatible surface —
extended with the latest Gemini 4 models, full 1M-token context windows,
function/tool calling, a muse2api-style management dashboard, and a
multi-account system with load balancing.

**Zero third-party dependencies: Python 3.8+ standard library only.**
No `pip install` needed. Single file: `gemini_web2api_extended.py`.

> **What this is:** a reverse-engineered wrapper around the Gemini web app
> (gemini.google.com). It is not Google's official API. It works anonymously
> for Flash models; real Pro routing needs a Gemini Advanced account cookie.
> Use it with your own account, and respect Google's terms.

---

## Install & run

**Requirements:** Python 3.8+ and git. No `pip install` — the server uses
the Python standard library only, and it's a single file.

```bash
git clone https://github.com/PRIYAGDEV/Gemweb2api.git
cd Gemweb2api
./run.sh            # or: python3 gemini_web2api_extended.py
```

The first run creates `config.json` from `config.example.json`
automatically. The server then starts at:

- **API:** `http://localhost:8081/v1`
- **Dashboard:** `http://localhost:8081/dashboard`

### Check it's working

```bash
curl http://localhost:8081/v1/models
```

You should see the full model list, including the Gemini 4 series
(`gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-argon`).

### Make your first chat call (OpenAI-compatible)

```bash
curl http://localhost:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gemini-4-neon", "messages": [{"role": "user", "content": "Hello"}]}'
```

The default model is `gemini-4-neon`. Point any OpenAI-compatible client
at `http://localhost:8081/v1` with any API key (keys are managed in the
dashboard under **API Keys**).

### Notes

- **Anonymous works** for Flash models out of the box — no account needed.
- **For Pro models** (Carbon, Neon at full power) and higher limits, add a
  Gemini Advanced account cookie — see
  [Getting cookies](#getting-cookies-for-pro--higher-limits) below.
- To run on another port: `./run.sh --port 9000` (or
  `python3 gemini_web2api_extended.py --port 9000`).

## Quick start

```bash
cd extended
./run.sh            # or: python3 gemini_web2api_extended.py
```

Server starts at `http://localhost:8081/v1`, dashboard at
`http://localhost:8081/dashboard`.

```bash
curl http://localhost:8081/v1/models
```

## Getting cookies (for Pro + higher limits)

Anonymous access works for Flash models. For real Pro routing you need a
**Gemini Advanced** (paid) account cookie:

1. Open Chrome, sign in at [gemini.google.com](https://gemini.google.com).
2. DevTools (F12) → Application → Cookies → `https://gemini.google.com`.
3. Copy: `SID`, `HSID`, `SSID`, `APISID`, `SAPISID`, `__Secure-1PSID`.
4. Add the account in the dashboard (**Accounts → Add account**) and paste
   the cookie string, or put it in a file and set `cookie_file` in
   `config.json`:

```
SID=...; HSID=...; SSID=...; APISID=...; SAPISID=...; __Secure-1PSID=...
```

Or JSON format: `{"cookie": "SID=...; ...", "sapisid": "..."}`.

If your Gemini URL contains an account index (`/u/1/app/...`), set
`auth_user` to that index for the account (dashboard field or config).
If authenticated requests fail with an `xsrf` error, refresh Gemini Web
and set `xsrf_token` from the page source (`SNlM0e`).

**Never commit cookies, `config.json` with keys, or `data/` to git.**
Cookies are stored in `data/accounts.json` (0600 permissions) and are
never written to logs or returned by the API — the dashboard only shows
a masked preview.

## Multi-account system

Add as many Gemini accounts as you like — dashboard (**Accounts**) or the
Admin API. Each account has its own cookies, label, and optional
`auth_user` index.

- **Load balancing:** every request leases a healthy account.
  Strategy is `round_robin` (default) or `lru` (least recently used),
  set in config or the dashboard.
- **Failover:** if an account's upstream call fails, the request is
  retried on the next healthy account (up to 3 attempts).
- **Cooldown:** after `account_max_failures` (default 3) consecutive
  failures, an account is cooled down for `account_cooldown_sec`
  (default 300s) and skipped by the pool.
- **Per-account usage:** requests, errors, tokens, last used and last
  error are visible on the Accounts page and in `/admin/stats` (by
  account) and `/admin/requests` (filter by `account_id`).
- **Manage:** enable/disable, renew (clear cooldown), reset counters,
  delete — from the dashboard or `PATCH/DELETE /admin/accounts/{id}`.

With no accounts configured, the server falls back to the single global
`cookie_file` (legacy mode), exactly like the base project.

## Dashboard

Open `http://localhost:8081/dashboard` and enter the admin key (kept in
the browser's localStorage, sent as `Bearer` to `/admin/*`). The admin
key is `admin_key` from config, or the first `api_keys` entry when unset.

Pages:

| Page | What it shows |
|---|---|
| **Overview** | Request volume, error rate, avg/max latency (1h / 24h / 7d), requests by model and by account |
| **Accounts** | Account pool: status, requests, errors, tokens, last used, cookie preview; add / renew / enable / disable / delete |
| **API Keys** | Client keys: create (shown once), revoke, delete |
| **Models** | Model list with context windows and max output |
| **Request Log** | Live log with status and path filters |
| **Config** | Default model, load-balancing strategy, temporary chats |

## API keys

Client keys for `/v1/*` are managed in the dashboard or at
`/admin/keys`. A created key is **shown once** — only its SHA-256 hash
and an 8-character prefix are stored. Keys look like `gw2a-...`.
Config `api_keys` and the admin key are also accepted.

```bash
# Create a key (admin key required)
curl -X POST http://localhost:8081/admin/keys \
  -H "Authorization: Bearer sk-gemini" -H "Content-Type: application/json" \
  -d '{"name": "cherry-studio"}'
# -> {"id": "key_...", "name": "cherry-studio", "prefix": "gw2a-...",
#     "key": "gw2a-<shown once>", ...}
```

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health`, `/healthz`, `/readyz` | Liveness / readiness (accounts, default model) |
| GET | `/dashboard` | Management dashboard |
| GET | `/v1/models`, `/v1/models/{id}` | Model list (with `context_window`, `max_output_tokens`) |
| POST | `/v1/chat/completions` | Chat, streaming (`stream: true`) and non-streaming, tools |
| POST | `/v1/responses` | OpenAI Responses API (streaming and non-streaming) |
| GET | `/v1beta/models` | Google-native model list |
| POST | `/v1beta/models/{model}:generateContent` | Google-native generation |
| POST | `/v1beta/models/{model}:streamGenerateContent` | Google-native streaming |
| GET | `/admin/status`, `/admin/stats?window=1h\|24h\|7d` | Service status, aggregates |
| GET | `/admin/requests?key_id=&account_id=&status=2xx\|4xx\|5xx&path=&since=&limit=` | Request log |
| GET/POST/PATCH/DELETE | `/admin/accounts[/{id}]` | Account CRUD |
| POST | `/admin/accounts/import` | Bulk import (`{"accounts": [...]}`) |
| POST | `/admin/accounts/{id}/renew`, `/reset` | Clear cooldown / reset counters |
| GET/POST/PATCH/DELETE | `/admin/keys[/{id}]` | API key CRUD (create returns the key once) |
| GET/PATCH | `/admin/config` | Runtime config (default model, strategy, …) |

## Supported models (December 2026)

All cloud models expose a **1,048,576-token input context window** and
up to **65,536 output tokens**. The server never truncates your prompt:
if an estimated prompt exceeds the model's window it returns a clear
400 error instead of silently cutting content.

| Model | Description |
|---|---|
| `gemini-4-carbon` | Most powerful model (Nov 2026). Hardest long-horizon projects, deep research. Needs Gemini Advanced cookie for real Pro routing |
| `gemini-4-neon` | **Default.** Frontier-level intelligence, fast end-to-end completion (Nov 2026). Coding, deep research, science. 1M context confirmed by Google |
| `gemini-4-hydrogen` | Fast everyday coding and agentic workflows, four thinking levels |
| `gemini-4-argon` | Frontier reasoning model (Oct 2026) |
| `gemini-4-live` | Real-time audio model (Dec 2026), 3x faster first audio. Audio-first |
| `gemini-4-live-translate` | Live speech translation, 70+ languages (Dec 2026). Audio-first |
| `gemini-3.1-pro` | Deep-reasoning flagship (preview). Needs Gemini Advanced cookie for real Pro routing |
| `gemini-3-pro` | Gemini 3 Pro — most capable, best for complex reasoning, coding, multimodal |
| `gemini-3.8-flash` | Previous default workhorse (GA Sep 2026) |
| `gemini-3.7-flash` | Most capable Flash for coding + agentic work, adjustable thinking |
| `gemini-3.6-flash` | All-around Flash (Jul 2026) |
| `gemini-3.5-flash` | Alias for gemini-3.6-flash |
| `gemini-3.5-flash-thinking` | Deep thinking mode, longest output |
| `gemini-3.5-flash-thinking-lite` | Dynamic thinking, adaptive depth |
| `gemini-3.5-flash-lite` | Cost-and-speed king, same 1M context |
| `gemini-2.5-pro`, `gemini-2.5-flash` | Previous generation (legacy) |
| `gemini-auto`, `gemini-flash-lite` | Auto selection / lightweight fast model |

Thinking depth: append `@think=N` to any model (`0`=deepest, `4`=shallowest),
e.g. `gemini-3.5-flash-thinking@think=0`.

> Note: some third-party trackers list a 2M-token window for the Gemini 3
> Pro **API**; the Gemini **web** interface this project wraps documents
> 1M, so the registry uses 1,048,576. The effective context also depends
> on what Gemini Web accepts for your account.

## Tool calling

OpenAI `tools` format. The web UI has no native function calling, so tool
definitions are injected into the prompt and the model is asked to emit
`` ```tool_call {"name": ..., "arguments": {...}} ``` `` blocks; those are
parsed back into OpenAI `tool_calls` with `finish_reason: "tool_calls"`.
Multiple blocks in one reply become parallel tool calls. `tool_choice`
(`none` / `auto` / `required` / a specific function) is honoured, with one
automatic retry if a required call is missing. Tool results come back as
`role: "tool"` messages in the next turn.

```bash
curl http://localhost:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-gemini" \
  -d '{
    "model": "gemini-4-neon",
    "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get the weather for a city",
        "parameters": {"type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]}
      }
    }]
  }'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8081/v1", api_key="sk-gemini")
resp = client.chat.completions.create(
    model="gemini-3.8-flash",
    messages=[{"role": "user", "content": "What's the weather in Tokyo?"}],
    tools=[{"type": "function", "function": {
        "name": "get_weather", "description": "Get weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}],
)
print(resp.choices[0].message.tool_calls)
```

Streaming works the same way; tool calls are emitted as a final chunk
once the reply is parsed.

## Chat examples

```bash
# Non-streaming
curl http://localhost:8081/v1/chat/completions \
  -H "Content-Type: application/json" -H "Authorization: Bearer sk-gemini" \
  -d '{"model":"gemini-3.8-flash","messages":[{"role":"user","content":"Hello!"}]}'

# Streaming (SSE)
curl -N http://localhost:8081/v1/chat/completions \
  -H "Content-Type: application/json" -H "Authorization: Bearer sk-gemini" \
  -d '{"model":"gemini-3.8-flash","messages":[{"role":"user","content":"Hello!"}],"stream":true}'

# Image input (URL or base64 data URL)
curl http://localhost:8081/v1/chat/completions \
  -H "Content-Type: application/json" -H "Authorization: Bearer sk-gemini" \
  -d '{"model":"gemini-3.8-flash","messages":[{"role":"user","content":[
    {"type":"text","text":"Describe this image"},
    {"type":"image_url","image_url":{"url":"https://example.com/image.png"}}]}]}'
```

## Configuration

`config.json` next to the script (copy `config.example.json`), or
`--config`, `--port`, `--host`, `--cookie-file`, `--proxy` flags, or
`GEMINI_WEB2API_*` environment variables.

| Key | Default | Description |
|---|---|---|
| `port` / `host` | `8081` / `0.0.0.0` | Listen address |
| `default_model` | `gemini-3.8-flash` | Model when the client doesn't specify one |
| `api_keys` | `["sk-gemini"]` | Client keys for `/v1/*`; `[]` disables auth |
| `admin_key` | first `api_keys` entry | Key for `/admin/*` and the dashboard |
| `cookie_file` | `null` | Global cookie file (legacy single-account mode) |
| `auth_user` | `null` | Global `/u/<index>/` account index |
| `xsrf_token` | `null` | `SNlM0e` token from the Gemini page, if required |
| `gemini_bl` | `boq_assistant-bard-web-server_20260716.08_p0` | Gemini Web build id |
| `proxy` | `null` | HTTP proxy, or `HTTPS_PROXY` env |
| `temporary_chats` | `false` | Use Gemini Web temporary chats (no history saved) |
| `retry_attempts` / `retry_delay_sec` | `3` / `2` | Upstream retries |
| `request_timeout_sec` | `180` | Upstream timeout |
| `data_dir` | `data` | Accounts, keys, request log storage |
| `account_strategy` | `round_robin` | `round_robin` or `lru` |
| `account_cooldown_sec` | `300` | Cooldown after repeated failures |
| `account_max_failures` | `3` | Consecutive failures before cooldown |
| `request_log_retention_days` | `14` | Request history retention |
| `log_requests` | `true` | Log to stderr |

## Docker

```bash
cp config.example.json config.json
docker build -t gemini-web2api-extended -f ../Dockerfile .   # from repo root, or adapt the base Dockerfile
docker run -d --name gemini-web2api -p 8081:8081 \
  -v ./config.json:/app/config.json -v ./data:/app/data gemini-web2api-extended
```

## Tests

```bash
python3 test_smoke.py
```

The smoke test needs no credentials: it checks the model registry,
tool-call parsing, prompt building, the HTTP server, the dashboard,
admin key/account/request-log endpoints, and that a chat completion
without cookies fails cleanly as structured JSON. End-to-end chat was
also verified live on 2026-12-10: the server answered a real anonymous
chat completion (`gemini-3.8-flash` → "Hey! How can I help you today?").
For Pro routing and higher limits, add a Gemini Advanced account in the
dashboard and call `/v1/chat/completions` again.

## Limitations (honest)

- **Web UI limits apply.** The web endpoint returns limited output
  length (~12–20k characters) and its effective context is whatever
  Gemini Web accepts; `max_tokens` is accepted but the web UI controls
  the actual length.
- **Not real Pro without a cookie.** Without a Gemini Advanced cookie,
  Pro model names route to the same Flash backend — the label is a UI
  preference, not a backend switch.
- **Tool calling is emulated** through the prompt (the web UI has no
  native function calling). Whether the model emits a call is up to it.
- **Single-turn upstream.** Each request is an independent Gemini Web
  conversation; multi-turn context is simulated by sending the message
  history in the prompt.
- **Rate limits.** Google may throttle high-frequency requests; the
  server retries and fails over to other accounts, but sustained heavy
  use may be blocked.
- **Image upload may require cookies.** Anonymous upload can fail; add
  an account cookie if it does.

## Security notes

- API keys are stored as SHA-256 hashes; only the 8-character prefix is
  shown in the dashboard. A created key is displayed exactly once.
- Account cookies are stored in `data/accounts.json` (0600) and are
  never logged, never returned by any API, and only shown masked.
- Keep `config.json` and `data/` out of version control (`.gitignore`
  covers them in this project layout — check before committing).
- The dashboard has no separate login page beyond the admin key; don't
  expose port 8081 to the public internet without a reverse proxy and
  TLS in front of it.
