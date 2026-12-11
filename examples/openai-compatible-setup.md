# Using Gemweb2api in any OpenAI-compatible tool

The gateway speaks the OpenAI-style HTTP API, so most chat apps, editor
extensions, agent frameworks and SDKs that let you set a **custom base URL**
can talk to it without any Gemweb2api-specific code. This page gives the
exact values and the generic shapes. It deliberately does not promise that
any particular third-party product works — their settings screens change
often, and some tools only allow their own built-in providers. If a tool has
fields like the ones below, these are the values to put in them.

## The card

| Field (names vary by tool) | Value |
|---|---|
| Provider type | OpenAI / OpenAI-compatible / Custom |
| Base URL / API URL / Endpoint | `http://localhost:8081/v1` |
| API key | The key from your `config.json`, or one made in the dashboard |
| Model | Any id from `GET /v1/models` — e.g. `gemini-4-neon` |
| Organization / Project | Leave empty |

Things that trip people up:

- **Keep the `/v1`.** Some tools want the base *without* a trailing slash;
  `http://localhost:8081/v1` is the safe form. If a tool appends
  `/chat/completions` itself, this is right. If it asks for the *full* chat
  endpoint, give `http://localhost:8081/v1/chat/completions`.
- **Port**: 8081 is the default in `config.example.json`. If you changed
  `port` in `config.json`, use yours.
- **Model names are the gateway's**, not OpenAI's. If the tool validates
  against a fixed list of OpenAI models and will not let you type a custom
  one, that tool cannot be pointed here — nothing on the gateway side fixes
  that.
- **The key is a local key you invented**, not an OpenAI or Google key. A
  tool that checks the key "looks like" a real provider key may complain;
  making a longer key in the dashboard usually satisfies shape checks.
- **localhost means this machine.** A tool running in a browser tab on the
  same PC can usually reach it; a phone, another PC, or a cloud service
  cannot, unless you deliberately expose the server — read the main README's
  security notes before doing that, and never expose it with the example key
  still in place.
- **Timeouts**: web-UI generation can take a while on long prompts. If the
  tool has a request-timeout setting, 300 seconds is a sane value. Streaming
  on, where offered, makes waits visible instead of silent.

## What the gateway implements

- `GET /v1/models`, `GET /v1/models/{id}`
- `POST /v1/chat/completions` — messages, system prompt, streaming (SSE),
  tool/function calling, image/video/PDF/audio/text parts, `max_tokens`, skills
  (opt out per request with `{"skills": false}`)
- `POST /v1/responses`
- Google-native shapes too: `GET /v1beta/models`,
  `POST /v1beta/models/{model}:generateContent` and `:streamGenerateContent`
- `GET /v1/skills`, `POST /v1/skills/{name}` — run gateway skills directly
- `GET /docs` (playground), `GET /openapi.json` and `/v1/openapi.json`

Not implemented, so do not go looking: embeddings, audio transcription
endpoints, image generation endpoints, fine-tuning, files/batch APIs, and
OpenAI's billing/usage endpoints. A tool that *requires* one of those to
start will not work against this gateway. Token counts in responses are
estimates, because the Gemini web UI does not report exact usage — treat
any cost display in a third-party tool as fiction.

## Generic snippets

Environment variables many tools and SDKs read (PowerShell):

```powershell
$env:OPENAI_BASE_URL = "http://localhost:8081/v1"
$env:OPENAI_API_KEY  = "YOUR_GATEWAY_KEY"
```

cmd.exe:

```bat
set OPENAI_BASE_URL=http://localhost:8081/v1
set OPENAI_API_KEY=YOUR_GATEWAY_KEY
```

A config-file shape lots of tools use some variant of (adapt the keys to your
tool's docs; this is a template, not a specific product's format):

```json
{
  "providers": {
    "gemweb2api": {
      "type": "openai-compatible",
      "baseURL": "http://localhost:8081/v1",
      "apiKey": "YOUR_GATEWAY_KEY",
      "models": ["gemini-4-neon"]
    }
  }
}
```

Python with the official `openai` package, if you already have it installed
(the gateway itself needs nothing):

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8081/v1",
    api_key=os.environ["GEMWEB2API_API_KEY"],
)
print(client.chat.completions.create(
    model="gemini-4-neon",
    messages=[{"role": "user", "content": "Hello"}],
).choices[0].message.content)
```

JavaScript with the official `openai` package, likewise:

```js
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://localhost:8081/v1",
  apiKey: process.env.GEMWEB2API_API_KEY,
});
const reply = await client.chat.completions.create({
  model: "gemini-4-neon",
  messages: [{ role: "user", content: "Hello" }],
});
console.log(reply.choices[0].message.content);
```

No package at all? `python_client.py` and `javascript_client.mjs` in this
folder do the same with the standard library / plain fetch.

## Checking it before you blame the tool

1. `doctor.bat` — install and server checks in one go.
2. `chat.bat "hello"` — if the CLI answers, the gateway, key and model are
   fine, and the problem is in the other tool's settings (usually a missing
   `/v1`, a fixed model list, or a short timeout).
3. The dashboard's request log shows whether the tool's requests arrived at
   all, and what the gateway answered.
