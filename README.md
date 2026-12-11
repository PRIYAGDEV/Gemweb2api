# Gemweb2api — gemini-web2api Extended

Google Gemini Web as an **OpenAI-compatible API you run on your own machine**,
built on the [Sophomoresty/gemini-web2api](https://github.com/Sophomoresty/gemini-web2api)
base (same StreamGenerate web protocol, same OpenAI-compatible surface) and
extended into a full local gateway: the Gemini 4 family with 1M-token context
windows, tool calling, a management dashboard, multi-account load balancing,
a built-in web chat, a cookie-import browser extension, skills the model can
actually run (including parallel subagents), a terminal CLI, an MCP server,
API docs/playground, diagnostics and metrics.

**Windows first, zero dependencies.** Everything is Python standard library —
no `pip install`, ever. The code is written for **Python 3.8+**; CI actually
tests **3.10–3.13** on Windows and Linux (plus macOS 3.12), so 3.10+ is the
recommended, vouched-for floor and 3.8/3.9 are "should work, not CI-tested".

> **What this is:** a reverse-engineered wrapper around the Gemini web app
> (gemini.google.com). It is not Google's official API. It works anonymously
> for Flash models; real Pro routing needs a Gemini Advanced account cookie.
> Use it with your own account, and respect Google's terms. Google can change
> the web protocol at any time — when that happens, upstream calls break until
> the protocol details are updated.

| Area | What you get |
|---|---|
| API | `/v1/chat/completions` (streaming, tools, skills, attachments), `/v1/responses`, `/v1/models`, `/v1/skills`, Google-native `/v1beta/*`, OpenAPI 3.1 at `/openapi.json` |
| Generation | Nano Banana 3 image generation/editing, Gemini Omni video jobs, per-account Google AI plan detection (Free/Plus/Pro/Ultra) with plan-aware routing and opt-in auto-fallback |
| Web UI | Dashboard (accounts, keys, models, skills editor, request log, diagnostics, audit, config), web chat at `/chat` (installable PWA), playground at `/docs` |
| Accounts | Extension import, automatic local cookie capture, manual, bulk; round-robin / LRU / affinity routing, failover, cooldown, keepalive, per-account concurrency + queue |
| Skills | `delegate` (parallel subagents), `web-fetch`, research, summarize, code-review, translate, data-analysis, plus your own `SKILL.md` files; runnable from chat, API, CLI and MCP |
| Keys & safety | Hashed client keys with model allowlists, per-minute/daily limits, expiry, enable/disable; IP allowlist, CORS control, SSRF guard, redacted audit log |
| Ops | `doctor` diagnostics, Prometheus metrics, secret-free settings export/import, opt-in update check, Docker, CI + clean release zips |
| Clients | Terminal CLI, MCP server, PowerShell/curl/Python/JavaScript/Postman examples |

---

## Fastest start (Windows)

You need Python 3.10+ from [python.org](https://www.python.org/downloads/)
(tick **"Add python.exe to PATH"**) — or just run `setup.bat`, it checks and
tells you exactly what is missing, including the Microsoft Store stub trap.

```powershell
git clone https://github.com/PRIYAGDEV/Gemweb2api.git
cd Gemweb2api
.\setup.bat     # one-time: finds Python, creates config.json + data\, runs offline checks
.\run.bat       # start the server — keep this window open
```

No git? Download the release zip, unzip it (e.g. `C:\Gemweb2api`), then
double-click `setup.bat`, then `run.bat`. `setup.bat` never overwrites an
existing `config.json` or `data\`, and `run.bat` also creates `config.json`
from `config.example.json` if it is missing, so double-clicking `run.bat`
alone works too. Extra arguments pass through: `run.bat --port 9000`.

Prefer a terminal? In the project folder:

```powershell
py -m gemini_web2api_extended            # or: py gemini_web2api_extended.py
py -m gemini_web2api_extended doctor     # diagnostics without starting the server
```

(Use `py`, the Python launcher — `python3` usually does not exist on Windows.
Note `py -m` alone does **not** create `config.json`: with no config at all
the server uses defaults and generates a random admin key into `data\` —
see [Admin key](#admin-key-and-not-getting-locked-out). The `.bat` path is
the one that gives you the documented `sk-gemini` default.)

The startup banner prints everything you need:

```
gemini-web2api extended 2.0.0 listening on http://localhost:8081/v1
Dashboard: http://localhost:8081/dashboard
Chat: http://localhost:8081/chat
API docs/playground: http://localhost:8081/docs
Admin key: sk-gemini
```

| URL | What |
|---|---|
| `http://localhost:8081/v1` | OpenAI-compatible API base URL |
| `http://localhost:8081/chat` | Built-in web chat — open it and chat (`open-chat.bat`) |
| `http://localhost:8081/dashboard` | Admin dashboard (`open-dashboard.bat`) |
| `http://localhost:8081/docs` (or `/playground`) | API docs + try-it playground, no CDN, works offline |
| `http://localhost:8081/openapi.json` | OpenAPI 3.1 spec (also `/v1/openapi.json`) |

Always browse to **`localhost`**, never `0.0.0.0`: `0.0.0.0` is the
"listen on all interfaces" bind address, not a place a browser can go. The
server prints `localhost` for exactly this reason. On first run Windows
Firewall may ask about Python — allowing private networks is enough; set
`"host": "127.0.0.1"` in `config.json` if you want localhost-only.

Anonymous Flash chat works immediately. For Pro models at full power, connect
an account: [Connecting a Gemini account](#connecting-a-gemini-account).

### Linux / macOS

```bash
git clone https://github.com/PRIYAGDEV/Gemweb2api.git
cd Gemweb2api
./run.sh            # creates config.json if missing, then starts
# or: python3 -m gemini_web2api_extended
```

## Admin key (and not getting locked out)

Two different kinds of key — mixing them up is the number-one support issue:

- **Admin key** — unlocks the dashboard and `/admin/*` (including the browser
  extension import). **Printed in the server window at every startup.**
- **Client API keys** — for `/v1/*` calls. Config `api_keys`, the admin key
  itself, or keys created in the dashboard. A dashboard-created client key
  does **not** unlock `/admin/*`.

Defaults, exactly:

- Started via `setup.bat` / `run.bat` / `run.sh`: `config.json` comes from
  `config.example.json`, whose `api_keys` is `["sk-gemini"]` and `admin_key`
  is `null`, so the admin key is **`sk-gemini`** until you change it.
- Started with **no config and no keys anywhere**: the server generates a
  random admin key (`gw2a-admin-…`), saves it to `data/admin_key` (0600 where
  the OS supports it), and prints it at startup. Admin is never left open.
- Effective admin key, in order: config `admin_key`, else `data/admin_key`,
  else the first config `api_keys` entry.

**Change it** (do this before the server is reachable by anyone else):
dashboard → **API Keys → Change admin key**, or
`POST /admin/admin-key {"admin_key": "…"}` with the current admin key. It
takes effect immediately and is persisted to `config.json` when a config
file is in use, otherwise to `data/admin_key`. Empty keys are rejected.

**Locked out anyway?** You own the files, so you can always get back in: stop
the server, set `"admin_key": "a-new-key-you-choose"` in `config.json`
(create the file with just that if needed), start again — config `admin_key`
wins over everything. Normal startup also auto-heals the old lockout edge:
if stored client keys exist but no config/admin key does, the server creates
and persists a fresh admin key instead of treating client keys as admin
credentials.

## Web chat, dashboard, playground

All three pages (and the extension popup) share one **spatial 3D glass**
material: frosted slabs with real thickness (lit top edge, shaded underside,
layered contact/ambient shadows), aurora ambience behind the blur, cards
that tilt in perspective with a specular glare following your cursor,
physical buttons that press like keys, carved-in inputs and a cut-glass
spark logo — in a dark room or soft daylight. The design system was derived
from the MIT-licensed
[UI/UX Pro Max skill](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill)
(Spatial UI + Dimensional Layering + Glassmorphism over an AI-Native base),
reimplemented in pure CSS/vanilla JS: still **zero CDNs, webfonts or
libraries**, so it works fully offline. Depth is decoration only — tables,
logs and code stay still, tilt switches itself off on touch/small screens
and for `prefers-reduced-motion`, and the **3D effects** toggle in the
sidebar turns it down any time on a slower laptop.

**`/chat`** — streaming replies, model picker (Gemini 4 first, each model's
base URL shown), system prompt, presets, conversation search, edit-last /
regenerate, export/import conversation JSON, rough token estimate,
light/dark theme, keyboard shortcuts (Enter send, Ctrl+/ search,
Ctrl+Shift+R regenerate), and attachments by file picker or public URL
(image, video, PDF, audio, text/code). History, presets and your API key live
in that browser's localStorage only. It is a **PWA**: browsers that support it
offer "Install app"; the service worker caches only the static `/chat` +
`/docs` shell, never `/v1` or `/admin` traffic, so no authenticated response
is ever cached. (Chat presets are per-browser; the separate server-side
`/admin/presets` API exists for settings export/import and is not yet wired
into the chat page.)

**`/dashboard`** — enter the admin key once (kept in localStorage):

| Page | What it shows |
|---|---|
| Overview | Volume, error rate, latency (1h/24h/7d), requests by model/account, active requests |
| Accounts | Pool status/usage, capture automatically, Download extension, add/bulk-import/renew/enable/disable/reset/delete |
| API Keys | Create (shown once) with controls, edit controls, revoke, delete; Change admin key |
| Models | Context windows, max output, capability badges, base URL |
| Skills | Enable/disable, reload, **view/edit/create `SKILL.md`** in the browser |
| Request Log | Live log, status/path filters |
| Diagnostics | The redacted doctor report, metrics/update-check pointers |
| Audit Log | Redacted admin actions |
| Config | Runtime settings, settings export/import |

One honest wrinkle: **Config-page / `PATCH /admin/config` changes and skill
enable/disable toggles are in-memory** — they apply immediately but reset on
restart. For permanent config, edit `config.json`. Skill *content* edits are
written to `skills/<name>/SKILL.md` and do persist.

**`/docs`** (alias `/playground`) — dependency-free playground rendered from
`/openapi.json`: pick a model, send chat/skills/models calls with your key,
copy PowerShell/Python/JavaScript snippets, browse the full endpoint list.
That page plus `/openapi.json` is the canonical endpoint reference; the table
near the end of this README is the summary.

## Connecting a Gemini account

Anonymous works for Flash. Real Pro routing needs a **Gemini Advanced**
(paid) account's cookies. Four ways, easiest first:

### 1. Browser extension (Chrome, Brave, Edge, Opera, Firefox)

Gemini's session cookies are `httpOnly`, so page scripts cannot read them —
the small Manifest V3 extension in `extension/` can.

1. Dashboard → **Accounts → Download extension** (or
   `GET /admin/extension.zip`, admin key required). Unzip it — the files are
   at the zip root, so load the unzipped folder itself. Icons are included;
   if a text-only clone is missing `extension/icons/*.png`, the server
   generates valid PNG icons into the zip and patches the zipped manifest,
   without touching your folder.
2. Chrome/Brave/Edge/Opera: `chrome://extensions` (etc.) → Developer mode →
   Load unpacked → the unzipped folder. Firefox: `about:debugging` → This
   Firefox → Load Temporary Add-on → `manifest.json` (temporary add-ons
   vanish on Firefox restart unless signed).
3. Sign in to [gemini.google.com](https://gemini.google.com) in that browser
   profile, open the extension popup, enter the gateway URL
   (`http://localhost:8081`) and the **admin key printed at startup** (not a
   dashboard client key), optional label, click **Import**.

It posts the Gemini session cookies your browser actually has to
`POST /admin/capture-cookies` — only `__Secure-1PSID` and `SAPISID` are
required, because modern Google sessions (seen live in Brave) often have no
`SID`/`HSID`/`APISID` at all. The server validates the proven minimal set first (core + `SSID`/legacy when present); first-party extras (`__Secure-1PSIDTS/CC`, `__Secure-1PAPISID`, `SIDCC`) are only a fallback, and host-only `__Host-*` / third-party `__Secure-3P*` cookies are never sent to Gemini — replaying that whole stack got HTTP 302 live for a session that worked minimal. The popup shows **which account the current tab is** (Default account, or
Account N for `gemini.google.com/u/N/`) before you click, and records that
index (`auth_user`). The server validates the cookies, de-duplicates by
session + index (re-importing refreshes the cookies instead of duplicating),
and only ever shows a masked preview.
The dashboard download adapts the zipped manifest's loopback
`host_permissions` to the port the server is actually using. If you load
`extension/` directly from a clone instead, its checked-in manifest covers
8081, so download from the dashboard or edit that copy for another port.
Details:
[extension/README.md](extension/README.md).

### 2. Automatic capture from the local browser

Dashboard → **Accounts → Capture cookies automatically**, or:

```powershell
py capture_cookies.py            # scan Chrome/Edge/Brave profiles, show what it found
py capture_cookies.py --write    # add the best validated account directly
py capture_cookies.py --json     # machine-readable, masked previews only
```

Windows is the primary path: profiles from `%LOCALAPPDATA%`, values decrypted
with DPAPI via `ctypes` (no extra install). macOS uses the Keychain Safe
Storage password (approve the prompt), Linux the key in `Local State` with
the legacy fallback. Locked cookie DBs are copied first, so the browser can
stay open. Limits: same machine as the signed-in browser only; if decryption
cannot run it says why instead of failing silently; newer Chrome
app-bound encryption may defeat local decryption on some setups — the
extension is the reliable fallback.

### 3. Manual cookies

DevTools (F12) on gemini.google.com → Application → Cookies → copy the two
core cookies, `__Secure-1PSID` and `SAPISID` (plus `SSID` and legacy
`SID`/`HSID`/`APISID` **if your profile has them** — do not paste the
whole `__Secure-3P*`/`__Host-*` stack; extra names are stripped to the
proven minimal set anyway), then dashboard →
**Accounts → Add account** with a string like
`SSID=...; SAPISID=...; __Secure-1PSID=...`,
or a file referenced by `cookie_file` in `config.json` (plain string, or
`{"cookie": "SID=...; ...", "sapisid": "..."}`). If your Gemini URL contains
`/u/1/`, set that account's `auth_user` index. An `xsrf` error usually means
refreshing Gemini Web and setting `xsrf_token` from the page source
(`SNlM0e`).

### 4. Bulk import

Dashboard bulk-import box, one `label | cookie string` per line, or
`POST /admin/accounts/import {"text": "Personal | SAPISID=...; __Secure-1PSID=...\n..."}`
(`{"accounts": [...]}` JSON also works). Each line reports created or its
error; cookie values are never echoed back.

Cookies live in `data/accounts.json` (0600 where supported), are never logged
or returned by any API, and are shown only masked. **Never commit
`config.json`, `data/`, or cookie files** — `.gitignore` covers them, and the
release builder refuses to ship them.

### Multi-account from one browser (no fresh profiles)

Six Google accounts signed in to **one** Brave/Chrome profile is a supported
setup, not a problem. Google shares one cookie stack across the whole
profile; the `/u/N/` index in the URL (the *auth user*: 0 = default/first
account, then 1, 2, 3… in sign-in order) is what tells the accounts apart.
The gateway stores each index as its own account, with its own detected plan,
cooldown and usage, and carries the index everywhere upstream: chat,
images, video, uploads, page tokens, plan detection, keepalive, video
polling and session-bound downloads.

Per account, once:

1. Open [gemini.google.com](https://gemini.google.com) and switch to the
   account you want (top-right avatar). The URL becomes `/u/5/` etc. The
   dashboard's **Accounts → Add another account from the same browser** card
   also has `/u/0/` … `/u/9/` quick links; an index you are not signed in to
   just bounces to sign-in, nothing breaks.
2. Click the extension. It says "This tab: Account 5 (auth user 5)" — check
   that matches the avatar, label it something human ("Main — Pro",
   "Account 5"), and **Import**.
3. Switch account in Gemini, repeat. That is the whole flow: no new
   profiles, no signing out, no cookie copying.

Then set any plan the detector could not prove (Accounts → Plan). Routing
does the rest: a plain image can run on a free index while video goes to the
Pro index, automatically.

Honest details:

- **Shared cookies heal together.** Re-importing *any* account from that
  profile (or a validated keepalive) stores the newest cookie set on every
  stored account with the same session identity, and the import reply says
  how many were refreshed. The one exception: if Google rotates `SAPISID`
  itself, the identity no longer matches, so each account needs one fresh
  import — thirty seconds of avatar-switching.
- **One browser is still one browser.** Per-account concurrency limits apply
  per index, but Google sees a single session; don't point four parallel
  video jobs at four indexes of one profile and expect Google not to notice.
  `account_max_concurrency` is the knob.
- The extension shows the index, not names/emails: reading those would need
  a content script on Gemini or Google's undocumented `ListAccounts`
  format, and the index is the part routing actually uses. The avatar in
  the tab is the human name; your label records it.
- If Gemini ever answers as the wrong account, check the card's **Auth
  user** against the tab URL first — indexes can shift if you sign an
  account out of the profile and back in.

## Models and base URLs

30 models: 19 chat models exposing a **1,048,576-token input context** and
up to 65,536 output tokens, 7 image generation models and 4 video models
(null context — see [Image generation](#image-generation-nano-banana-3)).
Every `/v1/models` entry carries `kind`, `display_name`, `capabilities`,
`required_plan`, `plan_limits`, `available`/`lock_reason` for your connected
accounts, `context_window`, `max_output_tokens`,
`supports_image/video/files/pdf/audio` (input support) and its own
`base_url` (`http://localhost:8081/v1` by default, or
`<public_base_url>/v1`). The server never truncates your prompt: an estimated
prompt over the window gets a clear 400. Effective context is still whatever
Gemini Web accepts for your account — the 1M figure is the documented web
window, not a promise the web UI will swallow 1M tokens in one paste.

| Model | Notes |
|---|---|
| `gemini-4-carbon` | Most powerful; hardest long-horizon work. Advanced cookie for real Pro routing |
| `gemini-4-neon` | **Default.** Frontier intelligence, fast completion; coding, research, science |
| `gemini-4-hydrogen` | Fast everyday coding/agentic work, four thinking levels |
| `gemini-4-argon` | Frontier reasoning |
| `gemini-4-live`, `gemini-4-live-translate` | Real-time audio / live translation models; text here is a fallback |
| `gemini-3.1-pro`, `gemini-3-pro` | Deep-reasoning Pro family (cookie for real Pro) |
| `gemini-3.8-flash`, `gemini-3.7-flash`, `gemini-3.6-flash` | Flash workhorses |
| `gemini-3.5-flash` (+`-thinking`, `-thinking-lite`, `-flash-lite`) | Alias/thinking/lite variants |
| `gemini-2.5-pro`, `gemini-2.5-flash` | Legacy |
| `gemini-auto`, `gemini-flash-lite` | Auto selection / lightweight |

Aliases (`gemini-4`, `gemini-flash`, `gemini-pro`, `omni`, `veo`, …) resolve
to registry models, and `@think=N` sets thinking depth (`0` deepest, `4`
shallowest), e.g. `gemini-3.5-flash-thinking@think=0`. Unknown **chat** names
fall back to the default with a warning, so clients that hard-code ids still
work — check the `model` field in the response if you care. Generation
endpoints are strict instead: an unknown or wrong-kind model is a clear 400
listing what the endpoint accepts, and a generation model asked to chat is a
400 pointing at the right endpoint. Without an Advanced cookie,
Pro names route to the same backend Gemini Web gives anonymous/Flash users:
the label is a UI preference, not a backend switch.

Point any OpenAI-compatible tool at base URL `http://localhost:8081/v1` with
a client key — exact field-by-field values and what is *not* implemented
(embeddings, files/batch, billing…) are in
[examples/openai-compatible-setup.md](examples/openai-compatible-setup.md).

## API quick starts

Set your key once per window (examples read the environment; no real keys are
in this repo). With the shipped default that key is `sk-gemini` until you
change it — better, create a client key in the dashboard.

### PowerShell (Windows)

```powershell
$env:GEMWEB2API_API_KEY = "YOUR_API_KEY"
$headers = @{ Authorization = "Bearer $env:GEMWEB2API_API_KEY" }

Invoke-RestMethod http://localhost:8081/v1/models -Headers $headers |
  Select-Object -ExpandProperty data | Select-Object id, context_window, base_url

$body = @{ model = "gemini-4-neon"
           messages = @(@{ role = "user"; content = "Hello!" }) } | ConvertTo-Json -Depth 5
$r = Invoke-RestMethod http://localhost:8081/v1/chat/completions -Method Post `
       -Headers $headers -ContentType "application/json; charset=utf-8" `
       -Body ([Text.Encoding]::UTF8.GetBytes($body))
$r.choices[0].message.content
```

Ready-made scripts (models, chat, streaming, UTF-8-safe on PowerShell 5.1):
`examples\powershell_models.ps1`, `powershell_chat.ps1`,
`powershell_streaming.ps1`.

### curl

On Windows use `curl.exe` (plain `curl` in PowerShell is an alias) and a
request file to dodge quoting pain — full guide in
[examples/curl.md](examples/curl.md). Linux/macOS:

```bash
curl http://localhost:8081/v1/chat/completions \
  -H "Content-Type: application/json" -H "Authorization: Bearer $GEMWEB2API_API_KEY" \
  -d '{"model":"gemini-4-neon","messages":[{"role":"user","content":"Hello!"}]}'

# Streaming (SSE): add -N and "stream":true
curl -N http://localhost:8081/v1/chat/completions \
  -H "Content-Type: application/json" -H "Authorization: Bearer $GEMWEB2API_API_KEY" \
  -d '{"model":"gemini-4-neon","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

### Python

Stdlib-only client (models/chat/streaming/skills): `examples/python_client.py`.
If you already use the OpenAI SDK, it is just a base URL change:

```python
import os
from openai import OpenAI  # optional; the gateway itself needs no packages
client = OpenAI(base_url="http://localhost:8081/v1",
                api_key=os.environ["GEMWEB2API_API_KEY"])
resp = client.chat.completions.create(
    model="gemini-4-neon",
    messages=[{"role": "user", "content": "Hello!"}])
print(resp.choices[0].message.content)
```

### JavaScript (Node 18+)

`examples/javascript_client.mjs` — plain `fetch`, streaming included, with
browser notes (never put a gateway key in a public page).

```js
const r = await fetch("http://localhost:8081/v1/chat/completions", {
  method: "POST",
  headers: { "Content-Type": "application/json",
             Authorization: `Bearer ${process.env.GEMWEB2API_API_KEY}` },
  body: JSON.stringify({ model: "gemini-4-neon",
    messages: [{ role: "user", content: "Hello!" }] }) });
console.log((await r.json()).choices[0].message.content);
```

Also here: `POST /v1/responses` (OpenAI Responses shape, `instructions`,
string or message-list `input`, streaming events), Google-native
`GET /v1beta/models`, `POST /v1beta/models/{model}:generateContent` and
`:streamGenerateContent`, and a Postman collection
(`examples/postman_collection.json` — set `{{base_url}}`, `{{root_url}}`,
`{{api_key}}`, `{{admin_key}}`, `{{model}}` in an environment, not in the
shared file). Token counts everywhere are **estimates**; the web UI does not
report exact usage.

### Tool calling

OpenAI `tools` format, `tool_choice` (`none`/`auto`/`required`/specific),
parallel calls, `role:"tool"` results next turn. Honest mechanics: the web UI
has no native function calling, so definitions are injected into the prompt
and tool-call blocks the model emits are parsed back into `tool_calls` —
whether the model emits one is up to it, with one automatic retry when a call
was required. Streaming fetches the first upstream chunk before returning
200 (upstream errors stay proper HTTP errors), emits tool calls as a final
chunk, and can send SSE `: keepalive` heartbeats
(`stream_heartbeat_interval`, `0` = off).

## Attachments: image, video, PDF, audio, text/code

Chat (and Responses) message content parts, as public URLs or base64 data
URLs. Remote URLs are fetched server-side through an SSRF guard — private,
loopback, link-local, reserved and multicast addresses are rejected with a
clear 400, so "attach `http://localhost/…`" will not work by design; send
local files as base64 instead (the CLI and `/chat` do this for you).

| Kind | Part types | Formats | Server limit | How it travels |
|---|---|---|---|---|
| Image | `image_url`, `input_image`, `image` | whatever Gemini Web accepts (no server format check) | request body inline; 256 MiB remote-fetch cap | resumable upload, file ref |
| Video | `video_url`, `input_video`, `video` | mp4, webm, mov, mpeg/mpg, avi | 100 MiB | same upload |
| PDF | `input_file`, `file`, `document`, `file_url`, `attachment` | PDF (magic bytes checked) | `attachment_max_bytes`, default 50 MiB | same upload |
| Audio | `input_file`, `input_audio`, `audio`, `audio_url`, … | mp3, wav, ogg, m4a | 50 MiB default | same upload |
| Text/code | same generic parts | txt, md, csv, json, log, xml, html, yaml, toml, ini/cfg, and code: py, js/ts/jsx/tsx, java, c/h/cpp/cs, css, sh, ps1, bat, sql, rs, go, rb, php, swift, kt, r | **1 MiB per file**, binary rejected | decoded and **inlined into the prompt**, labelled with the filename |

Shapes accepted for generic files include OpenAI chat
`{"type":"file","file":{"filename":…,"file_data":"data:…;base64,…"}}`,
Responses `{"type":"input_file","filename":…,"file_data":…}` or
`{"file_url":…}`, Anthropic-ish `document` sources, and
`{"type":"input_audio","input_audio":{"data":"<base64>","format":"mp3"}}`.
Unsupported types and oversize files get a clear 400 naming the problem —
nothing is silently truncated server-side. (The CLI is the one exception: it
inlines text itself and truncates past ~200,000 characters, telling you so.)

Two practical caps to know: the whole request body is capped at
`max_body_bytes` (default 64 MiB), and base64 inflates by a third — so the
real inline ceiling is about **48 MiB of file**, whatever the per-kind limit
says; bigger video/PDF needs a public URL. And if the upstream *upload*
itself fails (as opposed to validation), the request continues without that
file and logs it, rather than failing the whole chat.

> **Honest verification status:** text/code inlining is deterministic and
> fully tested. Image upload uses the known web path (anonymous upload can
> fail — add an account). **PDF, audio and video are not live-verified**:
> they go through the same resumable endpoint as images and are exercised
> end-to-end against mocked upload boundaries, but no live Gemini account
> has confirmed the model actually understands them. If the web protocol
> rejects a ref, you get an upstream error or an answer that ignores the
> file. There is no frames-extraction or PDF-text fallback.


## Image generation (Nano Banana 3)

OpenAI-style image endpoints, running through the same signed-in Gemini Web
account as chat. The web chat at `/chat` has a **Create image** mode with the
same models and options, and the CLI/MCP cover it too.

| Model | Notes |
|---|---|
| `nano-banana-3` | **Default.** Google's best image model (8 Dec 2026): precision object edits, layers, transparent backgrounds, character consistency, native 1K/2K with 4K/8K upscale, up to 4 images at once free / 10 on Pro+Ultra. SynthID watermark |
| `nano-banana-pro` | Paid tier, most control. Google AI Pro/Ultra |
| `nano-banana-2.1`, `nano-banana-2`, `nano-banana-2-lite`, `nano-banana` | Earlier tiers; Lite is the speed tier, the original is Gemini 2.5 Flash Image |
| `imagen-4` | Dedicated text-to-image; generation only, no edits |

```powershell
$env:GEMWEB2API_API_KEY = "YOUR_API_KEY"
$headers = @{ Authorization = "Bearer $env:GEMWEB2API_API_KEY" }
$body = @{
  model = "nano-banana-3"; prompt = "a red panda astronaut, studio light"
  n = 2; aspect_ratio = "16:9"; resolution = "2K"
} | ConvertTo-Json
$result = Invoke-RestMethod -Method Post -Uri http://localhost:8081/v1/images/generations `
  -Headers $headers -ContentType "application/json" -Body $body
$result.data.url
```

Or from the terminal, straight to a file:

```powershell
py gemweb2api_cli.py image "a red panda astronaut" --n 2 --aspect 16:9 --out panda.png
py gemweb2api_cli.py image "make it sunset, keep the people" --edit photo.png --out sunset.png
```

`POST /v1/images/generations` takes `model`, `prompt` (required), `n`,
`aspect_ratio` (`16:9`, `4:3`, `1:1`, `3:4`, `9:16`) or an OpenAI-style
`size` (mapped to the nearest aspect), `resolution`, `response_format`
(`url` default, or `b64_json`), `transparent_background`, `quality`, `style`,
`auto_fallback`, `user`. It returns `{created, model, data: [{url}…], text}`.
`POST /v1/images/edits` is the same plus inputs: JSON `image` / `images`
(public URLs or data URLs), or `multipart/form-data` with `image` file parts.

Honest mechanics: this is Gemini's **native Images tool**, not a chat prompt
asking nicely. The request carries the tool mode and the page's own aspect
buttons (see "How generation works" below), your prompt goes up mostly
clean, and transparency/resolution/style travel as one concise line each.
The tool makes **one image per request** (its count option still returns
one), so `n` is up to `n` sequential requests — exactly what you asked to
spend, never a silent retry of a failed one. The first failure or repeat
stops the run; images already made come back with a `note` and
`partial_error` instead of being thrown away. A text-only reply, refusal, quota hit
or paywall is a clear error naming the likely cause, never fake media.
`b64_json` downloads only from allowlisted Google media hosts (HTTPS, SSRF
guard, 25 MB cap); generated URLs can be session-bound or short-lived, so if
Google refuses the download the error says so and `url` opened promptly in
your signed-in browser is the reliable path.

## Video generation (Omni / Veo)

| Model | Notes |
|---|---|
| `gemini-omni-1.2-flash` | **Default.** Gemini app video generation/editing, 3–10s (15s Ultra), image inputs, audio. Paid Google AI plan |
| `veo-3.1`, `veo-3.1-fast`, `veo-3.1-lite` | 8s, native audio, 720p/1080p/4K by tier. Flow + Gemini API models — they **may not be reachable through Gemini Web cookies**, in which case you get Gemini's own refusal, clearly labelled |

Video is a job, because Gemini renders asynchronously:

```powershell
$body = @{ prompt = "waves at dawn, slow drone shot"; duration = 8; aspect_ratio = "16:9" } | ConvertTo-Json
$job = Invoke-RestMethod -Method Post -Uri http://localhost:8081/v1/videos/generations `
  -Headers $headers -ContentType "application/json" -Body $body
$job.id   # vid_...
Invoke-RestMethod -Uri "http://localhost:8081/v1/videos/$($job.id)" -Headers $headers
```

```powershell
py gemweb2api_cli.py video "waves at dawn, slow drone shot" --duration 8
py gemweb2api_cli.py video --status vid_...
```

`POST /v1/videos/generations` (alias `POST /v1/videos`) takes `model`,
`prompt`, `duration`, `aspect_ratio`, `resolution`, `image` / `images` /
`reference_images`, `audio`, `auto_fallback`, and `wait: true` to block until
the job finishes (`wait_timeout` seconds, capped). Default is `202` with a
job you poll at `GET /v1/videos/{id}`: `queued → running → succeeded`
(with `data: [{url}]`) or `failed` (with `error.message`/`code`). Jobs persist
in `data/video_jobs.json` — no cookies, keys or input bytes — for
`video_job_retention_days` (7). Any valid API key on this local gateway can
read a job. A job interrupted by a server restart is marked failed with a
clear message and never silently re-run, because Google may already have
spent the generation. Gemini answers the Videos tool quickly with text and
renders in the background (about 1–2 minutes), so the gateway **polls the
saved conversation** (`hNvQHb`, every `video_poll_interval_sec`, 10s) until
the finished card appears — reads only, the prompt is never resubmitted, so
one job spends at most one video. Video conversations are always saved,
even with `temporary_chats` on, because the result is read back from
history. If no clip appears within `video_timeout_sec`, the job fails as
`upstream_pending` **with a link to that conversation** — check there before
submitting again.

> One honest note for both: Google decides the exact sub-model behind the
> tool — `nano-banana-2.1` selects this gateway's options, limits and
> routing, not an upstream pin — and live generation is verified by your
> real signed-in account, not by this repo's mocked tests. The slots,
> polling, extraction, plan routing and errors are all tested; the first
> real image is yours to smoke-test.

### How generation works (and its real limits)

This section exists because the first version got it wrong in an instructive
way: generation was sent as a plain **chat** prompt, so a confirmed Google
AI Pro account asking for a video got Gemini's generic upsell — "To create
videos, upgrade to a Google AI plan" (the `gemini_upsell_video_punt` link).
That message means *the tool was not invoked*, not that the plan is missing.
Now:

| | Images | Videos |
|---|---|---|
| Tool mode | `inner[49] = 14` (`FEATURE_MODE_IMAGE_GENERATION`) | `inner[49] = 11` |
| Composer options | `inner[55] = [[aspect_id, 65]]` — 9:16/3:4/1:1/4:3/16:9 = 59/60/61/62/63, 65 = Image format | `inner[55] = [[16]]` landscape / `[[17]]` portrait, `inner[54] = []` |
| Message media | `inner[0][9][6] = [null, [null, "16:9", 2, 1]]` | `inner[0][9][6] = [[null,null,null,1\|2]]` (1 landscape, 2 portrait) |
| Page | Referer `/image` | Referer `/videos`, conversation always saved |
| Result | In the response | Polled from history (`hNvQHb`) until the download card appears |

`inner[17]` is sent as `[[0]]`: multiple captures show it is the conversation
**turn index** (first turn `[[0]]`, follow-up `[[1]]`), which also explains
an older capture diff that read it as an image/video selector. Chat keeps
its existing values untouched. If Gemini ever answers `BardErrorInfo [1053]`
— the error one July 2026 capture tied to tool-slot drift — you get a clear
`upstream_protocol_error` pointing at the capture helper below, no blind
retry, no mark against the account.

Limits, plainly:

- **Sub-model:** `/image` shows a chat-model picker (Auto/Hydrogen/Neon);
  there is no direct Nano Banana Pro / Imagen switch in Gemini Web, and the
  Videos tool has no Omni/Veo picker. Model ids here select options, plan
  limits and routing. Real pickers live in Google Flow (below).
- **Video shape:** orientation is exact (Landscape/Portrait are the only
  buttons; `1:1` runs landscape with a square-framing ask in the prompt).
  Duration, resolution and audio have no evidenced web slots, so they travel
  as words and **Gemini decides the final clip** — about 10 seconds,
  1280×720 or 720×1280, with audio, per the recent public doc. Asking for
  3s/720p is honoured as an ask, not a guarantee.
- **Images:** aspect is exact; resolution/style/quality are prompt asks (the
  web tool returns its own tier, 2K-class in the December capture);
  transparency is evidenced prompt wording for a real alpha PNG, still
  worth eyeballing. GIF format is never sent — it was broken upstream.
- **The punt is never a plan verdict.** An upsell-punt reply is
  `upstream_punt`, is never learned as a capability block, and blocks
  learned from punts by older builds heal automatically.
- Unofficial protocol, your own session, Google can move the slots any
  week. Which is what this is for:

### If generation breaks: capture the slots, safely

`tools/capture_protocol.py` turns a browser capture into **slot facts only**
— numbers, enums, aspect strings. Prompt (length + short hash), cookies,
tokens (`at`/`SNlM0e`/…), UUIDs, conversation ids, emails, URLs and file
refs are redacted by default-deny; HAR headers/cookies are never read into
the output. Read the output once before sharing it anyway.

In Brave/Chrome, two minutes:

1. Open [gemini.google.com/image](https://gemini.google.com/image) (or
   `/videos`), press **F12 → Network**, tick *Preserve log*.
2. Make one image/video by hand — the one that works in the browser.
3. Click the **StreamGenerate** request. Either right-click the Network
   list → **Save all as HAR**, or open **Payload**, copy the `f.req` value
   into a text file.
4. Run it (or drag the file onto `capture-protocol.bat`):

```powershell
py tools\capture_protocol.py capture.har --out redacted.json
py tools\capture_protocol.py payload.txt
```

The `summary` shows slots 17/41/49/54/55/79 and `message[9][6]` — compare
with the table above, or paste the redacted JSON into an issue. Never share
the raw HAR: it contains your cookies.

### Google Flow: designed, not connected

Yes, the real model pickers are in [Flow](https://flow.google.com): Veo 3.1
Lite/Fast/Quality, Omni 1.2 Flash, Nano Banana 3/Pro/2.1/2 Lite, Imagen 4,
plus ingredients, extend and upscale. And no, this gateway does not fake it:
Flow generation is protected by **reCAPTCHA Enterprise and refuses requests
that do not come from its own UI** (the consistent finding of every public
Flow project checked 2026-12-11 — they all drive a real logged-in browser;
the reverse-engineered `aisandbox-pa` REST paths are experimental and still
sit behind that check). Bypassing it, or replaying Flow API calls with your
cookies, is off the table.

What is implemented now: `backend` on generation requests and in
`/v1/models` (`backend`, `backends`, `flow_model`), `GET /v1/backends`, and
a clear `503 flow_not_connected` if you ask for `"backend": "flow"` — never
a silent substitution. Veo ids stay on the default Gemini backend, where
Gemini's own Videos tool may serve them.

The designed backend, for a later batch: **extension-driven**, because it
needs no new dependency and no debug-port Chrome. A content script on
`flow.google.com` (new, explicit host permission) picks up a job from your
local gateway, fills the real Flow UI in your own logged-in tab — model,
aspect, ingredients — shows you the **credit quote first** (Flow video
spends monthly credits: Pro is about 1,000/month; Nano Banana 3 reportedly
spends none), and only submits on your confirm, or within a credit budget
you set. It then watches the result card and hands the media URL back to the
same `/v1/images` / `/v1/videos` job. Submissions are never auto-retried;
a stuck UI fails the job with the tab left open for you. CDP/Playwright was
the alternative and loses: Python stdlib has no websocket client, and a
separate automation browser is another profile to keep signed in — the
opposite of the one-browser setup above. Honest cost: UI automation breaks
when Flow redesigns, so it ships as an optional backend with the capture
helper's mindset, not as the default. Until then, Flow work is fastest by
hand at flow.google.com, and this gateway says so instead of pretending.

## Google AI plans: automatic detection, honest limits

Not everyone has Pro, so each connected account gets a plan —
`free`, `plus`, `pro`, `ultra` or `unknown` — and the gateway adapts:
which account a request is leased to, what the chat/dashboard offer, and
when a request is refused locally with a clear reason instead of burning an
upstream call that is certain to paywall.

| Plan | Chat | Images | Video |
|---|---|---|---|
| Free | Standard (Pro names still answer; Gemini Web may route them to a standard model) | Nano Banana 3, up to 4 at 1K; no Nano Banana Pro | — |
| Plus | Higher limits | As Free here — video/Pro access on Plus may vary, so it is not promised | — (may vary; use a manual override if yours has it) |
| Pro | Real Pro routing | Nano Banana Pro, up to 10, 2K native (4K/8K upscale where the model supports it) | Omni up to 10s |
| Ultra | Highest | Best tiers/resolutions | Omni up to 15s, 4K Veo tier |
| Unknown | Attempts allowed | Attempts allowed | Attempts allowed — upstream decides |

**Detection is best effort and conservative.** There is no documented plan
field in the Gemini Web bootstrap, and a free page is full of "Google AI Pro"
upsell banners — so marketing text never classifies an account. Only
structured evidence counts (a subscription/plan/tier key naming a tier, a
true subscriber flag, explicit "your current plan is…" phrasing), read from
the signed-in app page at capture/import, keepalive and Renew, parsed in
memory and discarded. Weak, conflicting or signed-out evidence stays
`unknown`, and unknown is never locked out. Reality then corrects the
matrix per account: a clear upstream paywall blocks that capability for that
account (7 days by default, cleared by Renew or a manual change), a gated
success confirms it, and transient network errors never downgrade anyone.

**Manual override always wins.** Dashboard → Accounts → Plan
(Auto/Free/Plus/Pro/Ultra), or:

```powershell
Invoke-RestMethod -Method Patch -Uri http://localhost:8081/admin/accounts/ACCOUNT_ID/plan `
  -Headers @{ Authorization = "Bearer YOUR_ADMIN_KEY" } -ContentType "application/json" `
  -Body (@{ plan_override = "pro" } | ConvertTo-Json)
```

If you know an account is Pro and detection says unknown, set it once and
forget it. Routing prefers the lowest sufficient plan (a plain image runs on
your free account, `n=10` at 2K on Pro), preserving round-robin/LRU/affinity
inside the tier; undetected accounts are tried only when no known-capable
account exists (`plan_try_unknown`). Over-limit requests get `403 plan_limit`
naming the limit and the plan needed — or send `"auto_fallback": true` to use
the best model and limits your connected plan can do, with the substitution
and every clamp reported in `fallback`, never silent. `GET /v1/plan` shows
connected plans and effective limits (`py gemweb2api_cli.py plan`);
`/v1/models` carries `kind`, `capabilities`, `required_plan`, `plan_limits`,
`available` and `lock_reason` per model. Chat is deliberately never
hard-gated by plan. Google can change markers and limits at any time;
Gemini Web is always the final judge.


## Skills

A skill is a folder under `skills/` with a `SKILL.md` (frontmatter `name:`,
`description:`, optional single-line JSON `parameters:`; body =
instructions). Files are **instructions text only — never executed as code**,
only read from `skills/`, no path traversal, 64 KB editor cap.

Shipped skills: **`delegate`** (run independent subtasks in parallel through
the gateway itself — `{"subtasks":[{"task":"…","model":"…"}]}`, default max
4 parallel, 120 s per subtask, one failure never fails the batch, results
labelled per subtask), **`web-fetch`** (SSRF-guarded public URL → text,
1 MiB fetch cap, ~20,000 chars returned), **research**, **summarize**,
**code-review**, **translate**, **data-analysis**. The last five run one
internal model turn with the skill instructions as the system message;
`delegate`/`web-fetch` have built-in execution, and a `SKILL.md` for them
overrides description/instructions only.

Three ways to use them:

1. **In chat, automatically** — enabled skills are added to the tool list of
   any chat request that already passes `tools` (client tools win name
   collisions; opt out per request with `{"skills": false}` or globally with
   `skills_enabled: false`). Skill calls are executed server-side and fed
   back for up to `skills_max_turns` (default 5); streaming buffers the skill
   turns, then streams the final answer. Note the trigger: a request with
   **no `tools` at all gets no skills** — that keeps plain chat plain.
2. **Directly** — `GET /v1/skills`, then
   `POST /v1/skills/{name} {"input":"…"}` and/or `{"args":{…},"model":"…","user":"…"}`
   (`url`/`subtasks`/`task` may also sit at the top level). Response:
   `{"skill","model","ok","result"}` — a skill-level failure is HTTP 200 with
   `"ok": false` and an `Error: …` result, while unknown/disabled skills are
   404/403. Stored-key model and rate controls apply.
3. **CLI / MCP** — below.

Manage them in the dashboard Skills page (toggle, reload, view/edit/create —
content edits persist, toggles are in-memory) or via `GET /admin/skills`,
`GET/PUT/POST /admin/skills/{name}`, `POST /admin/skills` (create, 409 if it
exists), `POST /admin/skills/reload`, `PATCH /admin/skills/{name}`.

## Terminal CLI

The server must be running. Key from `GEMWEB2API_API_KEY`, or a hidden prompt
— never saved, and deliberately no `--api-key` flag (shell history).

```powershell
.\chat.bat                                   # interactive (/help, /model, /attach, /clear…)
.\chat.bat "your question"                   # one-shot, streaming
.\chat.bat --model gemini-4-neon --system "Be terse." "hi"
.\chat.bat --attach photo.png --attach notes.md "what is this?"
py gemweb2api_cli.py models
py gemweb2api_cli.py skills
py gemweb2api_cli.py skill summarize "3 bullets: <text>"
py gemweb2api_cli.py skill web-fetch --args-json '{\"url\":\"https://example.com\"}'
py gemweb2api_cli.py image "a red panda" --out panda.png
py gemweb2api_cli.py video "waves at dawn" --duration 8
py gemweb2api_cli.py plan                    # connected plans + limits
py gemweb2api_cli.py doctor                  # or doctor.bat; --offline, --json
echo "summarise this" | py gemweb2api_cli.py # stdin works too
```

Attachments: images/video as data URLs, PDF/audio as `input_file`, text
inlined by the CLI (~200k chars, truncation announced); the CLI refuses
files over 50 MiB locally. Env: `GEMWEB2API_BASE_URL` (default
`http://localhost:8081/v1`), `GEMWEB2API_API_KEY`, `GEMWEB2API_ADMIN_KEY`
(doctor diagnostics only), `GEMWEB2API_MODEL`, `GEMWEB2API_TIMEOUT` (300).
A skill that returns `"ok": false` exits non-zero.

## MCP server

`mcp_server.py` — the gateway as Model Context Protocol tools over stdio
(JSON-RPC 2.0, newline-delimited; protocol 2024-11-05, also accepts
2025-03-26 / 2025-06-18). It is a *client*: the gateway must already be
running, and this process holds no cookies, only the keys in its environment.

Tools: `list_models`, `chat` (`prompt`/`system` or full `messages`),
`list_skills`, `run_skill`, `delegate` (subtask strings or `{task, model?}`),
`web_fetch`, `generate_image`, `generate_video`, `video_status`, `plan`,
`diagnostics` (needs `GEMWEB2API_ADMIN_KEY`; clear error without
it). Skill failures come back as MCP tool errors, not crashes.

Windows config: copy [examples/mcp-config-windows.json](examples/mcp-config-windows.json),
replace the folder path (keep the double backslashes — it is JSON) and keys,
delete the admin-key line unless you want diagnostics. It uses the `py`
launcher; the edited file contains real keys, so keep it out of git and
screenshots.

## API keys and their controls

Dashboard-created keys (`gw2a-…`) are **shown once**; only a SHA-256 hash and
an 8-character prefix are stored. Controls apply to these stored keys only —
config `api_keys` and the admin key are deliberately unlimited, so hand out
stored keys, not config keys:

| Control | Meaning |
|---|---|
| `allowed_models` | `[]` = all. Aliases resolve; unknown names rejected at save time. `/v1/models` is filtered too; a disallowed model is 403 `model_not_allowed` |
| `requests_per_minute` | Rolling 60 s; over = 429 `rate_limit_exceeded` |
| `daily_request_budget` | Requests since **local** midnight; over = 429 `daily_budget_exceeded` |
| `expires_at` | Epoch seconds or ISO date/datetime (naive = UTC); expired = 401 |
| `enabled` / `revoked` | Disabled/revoked = 401 with the reason named |

Limits are charged at authentication, so *every* authenticated `/v1` request
counts (a models list included), concurrent bursts count correctly, and
usage is seeded from the SQLite request log so limits survive restarts —
within the log's retention window. Create/edit in the dashboard or:

```bash
curl -X POST http://localhost:8081/admin/keys \
  -H "Authorization: Bearer $GEMWEB2API_ADMIN_KEY" -H "Content-Type: application/json" \
  -d '{"name":"laptop","allowed_models":["gemini-4-neon"],"requests_per_minute":20,
       "daily_request_budget":500,"expires_at":"2027-01-01"}'
# PATCH /admin/keys/{id} with any subset (null/0 clears a limit); DELETE removes
```

## Account routing, concurrency, failover

- **Strategy** (`account_strategy`): `round_robin` (default), `lru` (least
  recently used), or `affinity` — hashes the caller identity (API key id +
  the request's OpenAI `user` field) onto the pool so one client keeps
  landing on the same Gemini account, falling back to LRU when that account
  is busy/unhealthy or the caller is anonymous. Send distinct `user` values
  per end-user if several people share one key. Affinity is a routing
  preference, not session memory: upstream is still single-turn.
- **Per-account concurrency**: at most `account_max_concurrency` (default 4,
  `0` = unlimited) simultaneous upstream calls per account. If every healthy
  account is busy, the request waits up to `account_queue_timeout_sec`
  (default 30 s), then fails with a clear 503 `account_pool_busy` instead of
  piling on. Slots are always released, including on streams and errors;
  `delegate` subtasks take slots too, so delegate subtasks beyond the cap
  on a one-account pool queue — raise the limit or add accounts.
- **Failover/cooldown**: a failed upstream call retries on the next healthy
  account (up to 3 attempts); after `account_max_failures` (3) consecutive
  failures an account cools down for `account_cooldown_sec` (300 s).
- **Keepalive**: cookies re-validated every `keepalive_interval_sec` (600 s,
  `0` disables); proven-signed-out accounts are marked expired and skipped,
  inconclusive checks never kill a working account. **Renew** re-validates
  one account on demand. Expired cookies are not auto-repaired — re-import.
- No healthy pool account → legacy global `cookie_file`, else anonymous.

## Doctor, diagnostics, metrics, audit

```powershell
.\doctor.bat                 # local checks + live server checks
.\doctor.bat --offline       # install only; server need not run
py -m gemini_web2api_extended doctor --offline --json
```

Two doctors, same idea: `doctor.bat` / `gemweb2api_cli.py doctor` checks the
install folder and (online) the running server; the server's own
`doctor [--json] [--offline|--no-network] [--config …] [--port …]` prints
the exact redacted report behind `GET /admin/diagnostics`
(`?network=false` skips the gemini.google.com probe) without starting
anything — so it can tell you the port is taken or the config is broken.
Exit code 0 when the basics are sound. The report covers Python/platform,
config presence/validity/unknown keys, data-dir writability, port status,
browser profiles by name (cookie databases are never opened), account/key/
skill/model counts, extension icons, security settings and Gemini
reachability — **counts and booleans only where secrets are concerned**: no
cookie, key, proxy-URL or cookie-path values. It is safe to paste into a bug
report after a glance (it does contain your data-dir path and profile names).

- **Metrics**: `GET /admin/metrics` — Prometheus text, aggregates only
  (requests by endpoint group/status, errors, latency count/sum/max,
  accounts, active requests, keys, skills, uptime, version/strategy). No
  prompts, ids, raw paths or secrets. It needs the admin key, so a Prometheus
  scrape job needs a bearer token configured.
- **Audit**: `GET /admin/audit?limit=200` and `data/audit.jsonl` — admin
  actions (key/account/skill/config/settings/presets changes) with ids,
  labels, counts and field *names*; secret-smelling fields are dropped even
  if a caller passes them.
- **Request log**: SQLite `data/requests.db`, pruned after
  `request_log_retention_days` (14); key/model/account/status/latency/IP,
  never prompt or reply text.

## Security controls

This is a single-operator local server. Defaults assume your own machine;
change them before anyone else can reach it.

- **Bind**: `0.0.0.0` by default (LAN-reachable). `"host": "127.0.0.1"` for
  localhost-only. There is no TLS and no login page beyond the admin key —
  do not expose port 8081 to the internet without a reverse proxy + TLS,
  and change `sk-gemini` first either way.
- **IP allowlist**: `ip_allowlist: ["127.0.0.1", "192.168.1.0/24"]` (exact
  IPs or CIDRs; `[]` allows all). Checked against the real TCP peer, never
  `X-Forwarded-For` — so behind a reverse proxy it sees the proxy; allowlist
  the proxy and do client filtering there. A blocked client gets 403 on
  everything, health included. Careful: a runtime PATCH that excludes your
  own IP locks you out until restart (runtime config is in-memory) — a
  `config.json` mistake needs a file edit.
- **CORS**: `cors_origins: []` keeps the legacy behaviour (extension origins
  reflected, `*` on preflight). Set it and only listed origins, plus
  extension origins and localhost/127.0.0.1 on any port, are reflected.
  CORS is a browser rule, not authentication — keys still do the real work.
- **SSRF guard** on every server-side fetch (media URLs, `web-fetch`):
  public http(s) only, all resolved addresses checked. Known residual: DNS
  is resolved for the check and again for the fetch, so a hostile
  rebinding TTL is not fully excluded.
- **Secrets at rest**: cookies in `data/accounts.json`, key hashes in
  `data/keys.json`, generated admin key in `data/admin_key` (0600 where the
  OS supports it; on Windows rely on your user profile's ACLs). The admin
  key is printed at startup because it is your terminal — do not share that
  output. Dashboard/chat keys sit in browser localStorage.
- **Update check is off by default.** `update_check_enabled: true` lets
  `GET /admin/update-check` ask GitHub for the latest release tag of
  `update_check_repo` (default `PRIYAGDEV/Gemweb2api`), cached an hour. It
  never downloads and never auto-updates.

## Settings export / import (no secret backup, by design)

Dashboard → Config, or `GET /admin/settings/export` /
`POST /admin/settings/import`. The bundle is a safe config subset (never
host/port, paths, proxy, cookie file, XSRF, or any key), your `SKILL.md`
texts, and server-side presets (`GET/POST /admin/presets`, max 100).
**Cookies, accounts, API/admin keys — even hashes — and logs are never
included.** There is intentionally no secret backup feature; moving machines
means copying `config.json` + `data\` yourself, or re-importing accounts.
Import validates everything, ignores unknown/unsafe config keys, cannot
write outside `skills/` and `data/presets.json`, and executes nothing.
Imported *config* values are in-memory like any runtime PATCH — put the ones
you want permanently into `config.json`; skills and presets persist.

## Configuration

`config.json` next to the script (start from `config.example.json`), or
`--config/--port/--host/--cookie-file/--proxy`, or `GEMINI_WEB2API_*`
environment variables (`PORT`, `HOST`, `COOKIE_FILE`, `PROXY`, `BL`,
`AUTH_USER`, `XSRF_TOKEN`, `API_KEYS=key1,key2`). The example file is a
starter subset; every key below has a built-in default. Runtime-patchable
keys (dashboard Config / `PATCH /admin/config`, in-memory only) are marked †.

| Key | Default | Description |
|---|---|---|
| `port` / `host` | `8081` / `0.0.0.0` | Listen address (displayed as `localhost`) |
| `public_base_url` † | `null` | Public base shown in per-model `base_url` |
| `default_model` † | `gemini-4-neon` | Model when the client doesn't specify one |
| `api_keys` | `[]` in code, `["sk-gemini"]` in the example | Config client keys (unlimited) |
| `admin_key` | `null` | See [Admin key](#admin-key-and-not-getting-locked-out) |
| `cookie_file` / `auth_user` / `xsrf_token` | `null` | Legacy single-account cookie, `/u/<index>/`, `SNlM0e` |
| `gemini_bl` | shipped build id | Gemini Web build id; update if the protocol moves |
| `proxy` | `null` | HTTP proxy, or `HTTPS_PROXY` env |
| `temporary_chats` † | `false` | Gemini Web temporary chats (no history saved upstream) |
| `retry_attempts` † / `retry_delay_sec` † / `request_timeout_sec` † | `3` / `2` / `180` | Upstream retries and timeout |
| `data_dir` | `data` | Accounts, keys, logs, presets, audit |
| `account_strategy` † | `round_robin` | `round_robin`, `lru` or `affinity` |
| `account_max_concurrency` † / `account_queue_timeout_sec` † | `4` / `30` | Per-account slots (`0` = unlimited), queue wait before 503 |
| `account_cooldown_sec` † / `account_max_failures` † | `300` / `3` | Cooldown after repeated failures |
| `keepalive_interval_sec` † | `600` | Re-validate cookies; `0` disables |
| `stream_heartbeat_interval` † | `0` | SSE keepalive seconds awaiting first token; `0` off |
| `skills_enabled` † / `skills_max_turns` † | `true` / `5` | Skill injection and loop cap |
| `delegate_max_parallel` † / `delegate_timeout_sec` † | `4` / `120` | Subagent fan-out and per-subtask timeout |
| `attachment_max_bytes` † | `52428800` | 50 MiB cap for PDF/audio |
| `max_body_bytes` | `67108864` | 64 MiB request-body cap |
| `ip_allowlist` † / `cors_origins` † | `[]` / `[]` | See [Security controls](#security-controls) |
| `update_check_enabled` † / `update_check_repo` † | `false` / `PRIYAGDEV/Gemweb2api` | Opt-in release check |
| `request_log_retention_days` † / `log_requests` † | `14` / `true` | Log retention, stderr logging |
| `diagnostics_timeout_sec` | `5` | Doctor network probe |
| `image_timeout_sec` † / `video_timeout_sec` † | `300` / `900` | Per image request / whole video job (submit + polling) |
| `video_poll_interval_sec` † | `10` | History polls while a clip renders; reads only, never a resubmit |
| `video_job_retention_days` † / `generated_media_max_bytes` † | `7` / `26214400` | Finished job records; 25 MB `b64_json` download cap |
| `plan_detection_enabled` † / `plan_try_unknown` † | `true` / `true` | Best-effort plan detection; undetected accounts may attempt gated models |
| `plan_block_ttl_sec` † / `auto_fallback` † | `604800` / `false` | Learned paywall blocks expire after 7 days; fallback substitution is opt-in |

## Endpoints (summary)

Canonical, always-current list: `GET /docs` or `/openapi.json`. Client
endpoints take a client key (`Authorization: Bearer …` or `x-api-key`);
`/admin/*` takes the admin key; health/docs/chat/dashboard pages load
without a key (their API calls still need one).

| Method | Path | What |
|---|---|---|
| GET | `/`, `/health`, `/healthz`, `/readyz` | Info, liveness, readiness |
| GET | `/chat`, `/dashboard`, `/docs`, `/playground`, `/openapi.json`, `/v1/openapi.json` | UIs and spec (+ PWA manifest/service worker/icons) |
| GET | `/v1/models`, `/v1/models/{id}` | Models (allowlist-filtered for stored keys) |
| POST | `/v1/chat/completions`, `/v1/responses` | Chat, streaming, tools, skills, attachments |
| GET / POST | `/v1/skills`, `/v1/skills/{name}` | List / run a skill directly |
| POST | `/v1/images/generations`, `/v1/images/edits` | Nano Banana / Imagen generation and edits (JSON or multipart) |
| POST / GET | `/v1/videos/generations`, `/v1/videos`, `/v1/videos/{id}` | Omni/Veo video jobs |
| GET | `/v1/plan` | Connected Google AI plans + effective limits |
| GET | `/v1/backends` | `gemini` (default, working) and `flow` (designed, not connected) |
| GET / POST | `/v1beta/models`, `/v1beta/models/{model}:generateContent`, `:streamGenerateContent` | Google-native |
| GET | `/admin/status`, `/admin/stats`, `/admin/requests`, `/admin/diagnostics`, `/admin/metrics`, `/admin/audit`, `/admin/update-check` | Ops |
| CRUD | `/admin/accounts[/{id}]`, `/admin/accounts/import`, `/{id}/renew`, `/{id}/reset`, `/{id}/plan`, `/admin/capture-cookies`, `/admin/extension.zip` | Accounts + manual plan override |
| CRUD | `/admin/keys[/{id}]`, `/admin/admin-key` | Keys |
| CRUD | `/admin/skills[/{name}]`, `/admin/skills/reload` | Skills + editor |
| GET/POST/PATCH | `/admin/config`, `/admin/presets`, `/admin/settings/export`, `/admin/settings/import` | Settings |

## Docker

Docker Desktop on Windows, same commands everywhere. Non-root user, dropped
capabilities, `/health` healthcheck, and `.dockerignore` keeps `config.json`,
`data/`, cookies, keys and `.env*` out of the image.

```powershell
docker compose up -d --build
docker compose logs -f        # startup prints the admin key
```

No `config.json` needed: defaults plus `GEMINI_WEB2API_*` env, a generated
admin key in the mounted `./data`, state persisted across restarts. Change
only the left side of `"8081:8081"` for another host port, or prefix
`127.0.0.1:` to stay off the LAN; `docker-compose.yml` has commented
config-mount and proxy examples. Caveats: local cookie capture cannot see
your Windows browser from inside a container (use the extension — it talks
to the published port, keep it 8081 — or manual cookies), and skill edits
write to the container's `skills/` unless you also mount that folder. The
image was validated by inspection; treat your first `docker compose up` as
the live test and check `docker compose ps` shows `(healthy)`.

## Tests, CI, releases

```powershell
py test_smoke.py                 # server: 408 checks, offline fakes, no credentials
py test_tools.py                 # CLI/MCP/examples/scripts/skills/capture: 69 tests
py test_release.py               # release builder + workflows: 46 tests
py tools\ci_checks.py            # compile all .py, parse JSON, node --check JS
py tools\build_release.py --list-only
```

CI (`.github/workflows/ci.yml`) runs static checks + all suites on
**Windows and Linux × Python 3.10–3.13, plus macOS 3.12** — 3.8/3.9 parse
and are the code floor, but are end-of-life and not CI-vouched. Nothing in CI
touches the network or a real Gemini account. End-to-end anonymous chat was
verified live once (2026-12-10); everything account/cookie/upload-shaped is
tested against fakes, which is why the limitations below say what they say.

Releases: push a `v*` tag, or run the Release workflow manually for a dry-run
artifact. `tools/build_release.py` is allowlist-first with the denylist
always winning — code, launchers, docs, examples, extension (icons when
present), skills, tools, workflows ship; `config.json`, `data/`, cookies,
keys, `.env*`, databases, logs, caches and old zips never do, symlinks are
not followed, and every shipped text file is scanned for obvious real
secrets (a hit aborts the build, printing file/line/pattern only). Output is
a deterministic `Gemweb2api-<version>.zip` under one top folder, plus a
`.sha256`.

## Updating, startup, shortcuts, uninstalling

- **`update.bat`** — git installs: shows status, *refuses* if tracked files
  have uncommitted changes, then `git pull --ff-only`. Never resets, cleans
  or stashes. Zip installs: it prints the safe manual dance (new folder,
  copy `config.json` + `data\` + your own skills, `setup.bat`, `run.bat`).
  Stop the server first either way. Your config and data are never touched.
- **`install-startup.bat`** — one small file in your own Startup folder, no
  admin rights, no service/registry/scheduled task; starts `run.bat`
  minimized at sign-in. `--force` after moving the folder.
  **`uninstall-startup.bat`** deletes exactly that file.
- **`create-desktop-shortcut.bat`** — a Desktop shortcut to `run.bat`
  (known limit: a single quote in the folder path breaks it; use
  right-click → Send to → Desktop then).
- **`open-dashboard.bat` / `open-chat.bat`** — open the page; port from an
  argument, `GEMWEB2API_PORT`, `config.json`, else 8081. The server must
  already be running.
- **Uninstall** — there is no installer: run `uninstall-startup.bat`, delete
  the shortcut, delete the folder. `data\` inside it holds your cookies and
  keys, so deleting the folder really is the whole uninstall.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Browser can't open `0.0.0.0:8081` | Nobody can — that's the bind address. Use `http://localhost:8081/...` |
| `python` opens the Microsoft Store | The Store stub. `setup.bat`/`run.bat` detect it by actually running candidates; install Python from python.org with "Add python.exe to PATH", or turn off the `python.exe` alias in Settings → Apps → Advanced app settings → App execution aliases |
| `python3` not found (Windows) | Normal. Use `py` or `python` |
| Port already in use | Another copy is running, or something else has 8081. `doctor.bat` names the port status; stop the other thing, or `run.bat --port 9000` / set `port` in `config.json` (extension import wants 8081 — see above) |
| Firewall prompt / LAN device can't connect | Allow Python on private networks; check `host` isn't `127.0.0.1` and `ip_allowlist` isn't excluding the device. Localhost use needs no inbound rule at all |
| 401 on `/v1` | Missing/wrong/disabled/expired/revoked client key — the message says which. Default is `sk-gemini` only if you started from the example config and haven't changed it |
| 401 on dashboard/extension | That's the **admin** key, printed at startup; dashboard client keys don't work there. Locked out? Set `admin_key` in `config.json` |
| 403 `model_not_allowed` / `ip_not_allowed`, 429, 503 `account_pool_busy` | Stored-key allowlist / IP allowlist / key rate-or-daily limit / every account at its concurrency cap — each message names the knob |
| Pro answers look like Flash, or auth errors | Cookies expired/rotated, or the account isn't Advanced. Dashboard → Renew to check, then re-import with the extension; check `auth_user` if your Gemini URL has `/u/1/` |
| Extension can't reach the server | Server running? URL exactly `http://localhost:8081`? Non-8081 ports need a manifest `host_permissions` edit. Signed in to Gemini in *that* profile? Firefox temporary add-on gone after restart is expected |
| Cookie capture finds nothing | Signed in to Chrome/Edge/Brave on this machine? App-bound encryption can block decryption — use the extension |
| "Some Gemini cookies are missing: SID, HSID, APISID" | An old extension/server. Modern Google sessions often have no SID/HSID/APISID; current builds need only `__Secure-1PSID` + `SAPISID`. Update, re-download the extension from the dashboard, and Import again |
| 403 `plan_limit` / `capability_blocked` | The connected plan cannot do that model/options, or Gemini paywalled it recently. The message names the limit; connect the right plan, lower options, send `auto_fallback: true`, Renew to clear a learned block, or set the plan manually if detection missed it |
| Plan shows Unknown | Normal when the page carries no structured marker. Unknown still attempts everything; set Dashboard → Accounts → Plan if you know it |
| Video job `upstream_pending` | No finished clip within the polling budget. The error links the saved conversation — check there with that account before resubmitting (a new submit spends another video) |
| `upstream_punt` / "upgrade to a Google AI plan" on a Pro account | Gemini's generic upsell: the tool mode was not invoked or the slots drifted. Not your plan, nothing learned against the account. Update, check the same account works at gemini.google.com/image or /videos, then see "If generation breaks" |
| `upstream_protocol_error` (1053) | Tool-slot drift. Capture one working browser request with `capture-protocol.bat` and compare slots 49/55 |
| Wrong account answers | Check the card's Auth user against the Gemini tab URL (`/u/N/`); indexes can shift after signing an account out and back in. Re-import that tab |
| Attachment ignored | Check the server log (upload failures continue without the file), the size/body caps, and the honest PDF/audio/video status above. Text/code inlining always works |
| Skills don't trigger in chat | Skills inject only when the request already passes `tools`. Or call `POST /v1/skills/{name}` directly |
| Config change vanished after restart | Dashboard/PATCH config and skill toggles are in-memory. Edit `config.json` for permanent |
| Something else | `doctor.bat`, then `/admin/diagnostics`. Both are redacted and paste-safe after a glance |

## Limitations (honest)

- **Web UI limits apply.** Output length (~12–20k characters), effective
  context and rate limits are whatever Gemini Web gives your account;
  `max_tokens` is accepted but the web UI controls the real length. Token
  counts are estimates. Sustained heavy use may be throttled or blocked by
  Google; retries/failover help, they don't repeal that.
- **Not real Pro without a cookie**, and model names are web-UI modes, not
  API model pins. Unknown names fall back to the default.
- **Tool calling and skills-in-chat are emulated** through the prompt.
  Whether the model emits a call, and how well it follows skill
  instructions, is up to the model.
- **Single-turn upstream.** History is re-sent in the prompt each request;
  affinity routing does not create upstream memory. Long histories cost
  context and time.
- **PDF/audio/video understanding is not live-verified** (mocked boundaries
  only, no fallback extraction). Image upload may require an account.
  Upload failures degrade to "answer without the file" plus a log line.
- **Image/video generation is best-effort web protocol.** Native tool-mode
  slots from public captures (credited below), no fabricated media, clear
  errors for punt/paywall/quota/refusal/pending/1053, and a redacted capture
  helper for when Google moves the slots. Google picks the exact sub-model
  and the final video shape, Veo may not be reachable through web cookies,
  Flow is designed-not-connected, generated URLs can be session-bound, and
  plan detection reads undocumented markers conservatively (unknown + manual
  override are first-class). Mocked tests cover the boundaries; your
  signed-in account is the live test.
- **No live browser test** of the extension click-through, dashboard, chat
  or PWA install — HTTP/HTML/JS checks and unit tests only. Windows paths,
  DPAPI capture and the `.bat` helpers are covered by CI on Windows runners
  and code audit, but your browser/profile/firewall combination is still
  yours to smoke-test. Docker likewise: first `up` is the live test.
- **Runtime config and skill toggles don't persist**; server presets aren't
  wired into `/chat` yet; key limits are per-process (one server instance
  per `data/` — don't run two against the same folder).
- **Single operator.** No users, roles, TLS or secret backup. The admin key
  is the whole admin boundary; treat `data/` like a password vault.

## Repository layout

```
gemini_web2api_extended.py   the server (dashboard/chat/docs included)
capture_cookies.py           local browser cookie capture
gemweb2api_cli.py            terminal CLI        mcp_server.py   MCP server
setup/run/doctor/chat/update/open-*/install-startup/… .bat, run.sh
extension/                   cookie-import browser extension
skills/                      SKILL.md skills     examples/       clients + Postman
tools/                       ci_checks.py, build_release.py, capture_protocol.py
test_smoke.py  test_tools.py  test_release.py
Dockerfile  docker-compose.yml  .github/workflows/  config.example.json
```

More detail lives where it belongs: [examples/README.md](examples/README.md),
[extension/README.md](extension/README.md), `/docs` on your running server,
and the docstrings — `py gemweb2api_cli.py --help`,
`py -m gemini_web2api_extended doctor --help`, `py tools\build_release.py --help`.

## Protocol credits

Clean-room, facts only — no code copied from any of these:

- Image tool slots: [mmmahne/nano-banana3-skill](https://github.com/mmmahne/nano-banana3-skill),
  `references/web-protocol.md` (web build `boq_gemini-web-uiserver_20261208.07_p0`,
  live-checked 2026-12-09). That repo carries no licence file, so only the
  documented slot facts are used, reimplemented here.
- Video tool + polling shape:
  [gemini-web-to-api `docs/video-generation.md`](https://gitea.agentc.asia/hoangphuctran93/gemini-web-to-api/src/branch/main/docs/video-generation.md)
  (recent), cross-checked against the July 2026 capture devlogs in
  [FarisHijazi/gemini-web-api](https://github.com/farishijazi/gemini-web-api)
  — including where they conflict, and why the newer evidence wins (see the
  code comment above `_apply_media_tool_mode`).
- `hNvQHb` batchexecute transport and captured args:
  [AndrewDongminYoo/user-scripts](https://github.com/andrewdongminyoo/user-scripts)
  blueprint (2026-07-12); turn-index reading of `inner[17]`:
  [HanaokaYuzu/Gemini-API issue 254](https://github.com/hanaokayuzu/gemini-api/issues/254)
  and [zexadev/gemini-web2api-go](https://github.com/zexadev/gemini-web2api-go).
- Flow reality check (reCAPTCHA Enterprise, UI-only generation): the public
  Flow projects checked 2026-12-11, including peacebaba/gflow-cli and
  RohaanA/google-flow-mcp. Their finding is why the Flow backend here is a
  design, not a cookie replay.
