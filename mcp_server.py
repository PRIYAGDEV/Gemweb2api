#!/usr/bin/env python3
"""Gemweb2api MCP server — the gateway as tools, over stdio.

A Model Context Protocol server speaking JSON-RPC 2.0 on stdin/stdout
(newline-delimited, the MCP stdio transport). Point any MCP client at
it and the model in that client can list your gateway's models, chat
through it, run its skills (delegate, web-fetch, your own presets),
and check diagnostics. Python 3.8+ standard library only.

It is a *client* of the gateway: the Gemweb2api server must already
be running (run.bat on Windows). This process holds no cookies and no
accounts, only the keys you pass it in the environment:

    GEMWEB2API_BASE_URL   default http://localhost:8081/v1
    GEMWEB2API_API_KEY    client key for /v1 endpoints
    GEMWEB2API_ADMIN_KEY  optional; only the diagnostics tool uses it
    GEMWEB2API_MODEL      optional default model for the chat tool
    GEMWEB2API_TIMEOUT    per-request timeout in seconds (default 300)

No secret is ever written to stdout, stderr, or disk by this file.
stdout carries JSON-RPC and nothing else; diagnostics go to stderr.

Windows config example: examples/mcp-config-windows.json
(uses the `py` launcher and an absolute path you fill in).

Tools: list_models, chat, list_skills, run_skill, delegate,
web_fetch, diagnostics. Skill tools need a gateway build with
GET /v1/skills and POST /v1/skills/{name}; on an older gateway they
return a clear error saying so, and chat/list_models still work.
"""

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

__version__ = "1.0.0"
SERVER_NAME = "gemweb2api"
DEFAULT_BASE_URL = "http://localhost:8081/v1"
DEFAULT_PROTOCOL = "2024-11-05"
# Protocol versions this server is known to satisfy. If a client asks
# for one of these we echo it; anything else gets our default, which
# is what the MCP spec says to do (client decides if it can proceed).
KNOWN_PROTOCOLS = ("2024-11-05", "2025-03-26", "2025-06-18")


def log(message):
    print("[gemweb2api-mcp] %s" % message, file=sys.stderr, flush=True)


class GatewayError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.message = message
        self.status = status


class Gateway:
    """Small stdlib HTTP client, kept local so mcp_server.py can be
    copied anywhere on its own."""

    def __init__(self, base_url=None, api_key=None, admin_key=None,
                 timeout=None):
        self.base_url = (base_url or os.environ.get("GEMWEB2API_BASE_URL")
                         or DEFAULT_BASE_URL).rstrip("/")
        self.root = self.base_url[:-3].rstrip("/") \
            if self.base_url.endswith("/v1") else self.base_url
        self.api_key = api_key if api_key is not None \
            else os.environ.get("GEMWEB2API_API_KEY")
        self.admin_key = admin_key if admin_key is not None \
            else os.environ.get("GEMWEB2API_ADMIN_KEY")
        if timeout is None:
            try:
                timeout = float(os.environ.get("GEMWEB2API_TIMEOUT", "300"))
            except ValueError:
                timeout = 300
        self.timeout = timeout

    def request(self, method, path, body=None, key="api", timeout=None):
        """path '/x' is under /v1; '//x' is at the server root."""
        url = self.root + path[1:] if path.startswith("//") \
            else self.base_url + path
        token = {"api": self.api_key, "admin": self.admin_key,
                 None: None}.get(key, key)
        headers = {"Accept": "application/json",
                   "User-Agent": "gemweb2api-mcp/%s" % __version__}
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if token:
            headers["Authorization"] = "Bearer " + token
        req = urllib.request.Request(url, data=data, headers=headers,
                                     method=method)
        try:
            with urllib.request.urlopen(
                    req, timeout=self.timeout if timeout is None
                    else timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            text = exc.read().decode("utf-8", "replace").strip()
            try:
                parsed = json.loads(text)
                err = parsed.get("error") if isinstance(parsed, dict) else None
                if isinstance(err, dict) and err.get("message"):
                    text = str(err["message"])
                elif isinstance(err, str) and err:
                    text = err
            except ValueError:
                pass
            if exc.code == 401:
                text += (" (check GEMWEB2API_API_KEY / GEMWEB2API_ADMIN_KEY "
                         "in this MCP server's env)")
            raise GatewayError("HTTP %s: %s" % (exc.code, text or "error"),
                               status=exc.code)
        except urllib.error.URLError as exc:
            raise GatewayError(
                "Cannot reach the Gemweb2api gateway at %s (%s). Is the "
                "server running? Start it with run.bat, and check "
                "GEMWEB2API_BASE_URL." % (self.root, exc.reason))
        except OSError as exc:
            raise GatewayError("Network error talking to %s: %s"
                               % (self.root, exc))
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            raise GatewayError("Gateway returned non-JSON from %s" % url)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "list_models",
        "description": "List the Gemini models the local Gemweb2api "
                       "gateway offers (GET /v1/models).",
        "inputSchema": {"type": "object", "properties": {},
                        "additionalProperties": False},
    },
    {
        "name": "chat",
        "description": "Send one chat request through the Gemweb2api "
                       "gateway and return the assistant's text. Give "
                       "`prompt` (plus optional `system`), or full "
                       "OpenAI-style `messages`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string",
                           "description": "The user message"},
                "system": {"type": "string",
                           "description": "Optional system prompt"},
                "messages": {"type": "array",
                             "description": "OpenAI-style messages; "
                                            "overrides prompt/system",
                             "items": {"type": "object"}},
                "model": {"type": "string",
                          "description": "Model id; gateway default "
                                         "if omitted"},
                "max_tokens": {"type": "integer"},
                "skills": {"type": "boolean",
                           "description": "false disables gateway "
                                          "skills for this request"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "list_skills",
        "description": "List skills installed on the gateway "
                       "(GET /v1/skills): delegate, web-fetch, and any "
                       "SKILL.md presets.",
        "inputSchema": {"type": "object", "properties": {},
                        "additionalProperties": False},
    },
    {
        "name": "run_skill",
        "description": "Run one gateway skill by name "
                       "(POST /v1/skills/{name}), e.g. summarize, "
                       "translate, code-review.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Skill name"},
                "input": {"type": "string",
                          "description": "Input text for the skill"},
                "args": {"type": "object",
                         "description": "Structured args, if the skill "
                                        "takes them"},
                "model": {"type": "string"},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "delegate",
        "description": "Run several independent subtasks in parallel "
                       "as gateway subagents and return the combined, "
                       "labelled results (the gateway's delegate "
                       "skill). Each subtask must be self-contained.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "subtasks": {
                    "type": "array",
                    "description": "List of {task, model?} objects, or "
                                   "plain task strings",
                    "items": {"type": ["object", "string"]},
                },
                "model": {"type": "string",
                          "description": "Default model for subtasks"},
            },
            "required": ["subtasks"],
            "additionalProperties": False,
        },
    },
    {
        "name": "web_fetch",
        "description": "Fetch a public http(s) URL through the gateway's "
                       "SSRF-guarded web-fetch skill and return its "
                       "text. Private/local addresses are blocked by "
                       "the gateway.",
        "inputSchema": {
            "type": "object",
            "properties": {"url": {"type": "string",
                                   "description": "Public http(s) URL"}},
            "required": ["url"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_image",
        "description": "Generate or edit images through the gateway "
                       "(Nano Banana 3 by default; nano-banana-pro, "
                       "imagen-4 and older Nano Banana tiers too). "
                       "Pass `images` (URLs or data URLs) to edit. "
                       "Plan-aware: a free account gets up to 4 images "
                       "at 1K, Google AI Pro up to 10 and Nano Banana "
                       "Pro; over-limit requests error clearly unless "
                       "auto_fallback is true (the substitution is "
                       "always reported). Returns image URLs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "model": {"type": "string",
                          "description": "Image model id; nano-banana-3 "
                                         "if omitted"},
                "n": {"type": "integer", "default": 1},
                "aspect_ratio": {"type": "string",
                                 "enum": ["16:9", "4:3", "1:1", "3:4", "9:16"]},
                "resolution": {"type": "string",
                               "description": "1K, 2K, 4K or 8K by model/plan"},
                "transparent_background": {"type": "boolean"},
                "images": {"type": "array", "items": {"type": "string"},
                           "description": "Input image URLs/data URLs to edit"},
                "auto_fallback": {"type": "boolean", "default": False},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_video",
        "description": "Start a video generation job (Gemini Omni "
                       "1.2 Flash by default, paid Google AI plan; "
                       "Veo 3.1 tiers may not be reachable through "
                       "Gemini Web cookies). Returns a job id to poll "
                       "with video_status, or set wait=true to block "
                       "until it finishes. Video can take minutes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "model": {"type": "string"},
                "duration": {"type": "integer",
                             "description": "Seconds (Omni 3-10, 15 Ultra; Veo 8)"},
                "aspect_ratio": {"type": "string"},
                "resolution": {"type": "string",
                               "description": "720p, 1080p or 4K"},
                "images": {"type": "array", "items": {"type": "string"},
                           "description": "Reference image URLs/data URLs"},
                "audio": {"type": "boolean", "default": True},
                "wait": {"type": "boolean", "default": False},
                "wait_timeout": {"type": "integer"},
                "auto_fallback": {"type": "boolean", "default": False},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "video_status",
        "description": "Poll one video job by id (queued / running / "
                       "succeeded with URLs / failed with the reason).",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "string",
                                  "description": "Job id, e.g. vid_..."}},
            "required": ["id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "plan",
        "description": "Connected Google AI plans and effective limits "
                       "(GET /v1/plan): best plan, counts, max images, "
                       "video seconds. Check this before promising a "
                       "user Nano Banana Pro or a 15-second clip.",
        "inputSchema": {"type": "object", "properties": {},
                        "additionalProperties": False},
    },
    {
        "name": "diagnostics",
        "description": "Gateway diagnostics (GET /admin/diagnostics). "
                       "Needs GEMWEB2API_ADMIN_KEY in this server's "
                       "env; returns a clear error without it.",
        "inputSchema": {"type": "object", "properties": {},
                        "additionalProperties": False},
    },
]


def _text_of(data):
    """Readable text from a gateway response, whatever key it uses."""
    if isinstance(data, str):
        return data
    if isinstance(data, dict):
        for choice in data.get("choices") or []:
            message = choice.get("message") or {}
            if isinstance(message.get("content"), str) and message["content"]:
                return message["content"]
            if choice.get("text"):
                return choice["text"]
        for key in ("result", "output", "text", "content", "response",
                    "output_text"):
            value = data.get(key)
            if isinstance(value, str) and value:
                return value
            if isinstance(value, (dict, list)) and value:
                return json.dumps(value, ensure_ascii=False, indent=2)
    return json.dumps(data, ensure_ascii=False, indent=2)


def _run_skill(gateway, name, input_text=None, args=None, model=None):
    body = {}
    if args:
        body["args"] = args
    if input_text is not None:
        body["input"] = input_text
    if model:
        body["model"] = model
    try:
        data = gateway.request(
            "POST", "/skills/" + urllib.parse.quote(name, safe=""),
            body=body)
        if isinstance(data, dict) and data.get("ok") is False:
            raise GatewayError(str(data.get("result")
                                   or "skill %s failed" % name))
        return data
    except GatewayError as exc:
        if exc.status == 404:
            raise GatewayError(
                "POST /v1/skills/%s returned 404: either this gateway "
                "build has no skill endpoint yet (update the server) "
                "or the skill is not installed. chat and list_models "
                "still work." % name, status=404)
        raise


def call_tool(gateway, name, args):
    """Execute one tool; return result text. Raises GatewayError /
    ValueError, which the protocol layer turns into an MCP tool error
    (isError), not a crashed server."""
    args = args or {}
    if name == "list_models":
        data = gateway.request("GET", "/models", timeout=30)
        items = data.get("data") if isinstance(data, dict) else data
        lines = []
        for m in items or []:
            if isinstance(m, dict):
                desc = m.get("description") or m.get("desc") or ""
                lines.append("%s%s" % (m.get("id", "?"),
                                       (" - " + desc) if desc else ""))
            else:
                lines.append(str(m))
        return "\n".join(lines) or "(no models returned)"

    if name == "chat":
        messages = args.get("messages")
        if not messages:
            prompt = args.get("prompt")
            if not prompt:
                raise ValueError("chat needs `prompt` or `messages`.")
            messages = []
            if args.get("system"):
                messages.append({"role": "system",
                                 "content": args["system"]})
            messages.append({"role": "user", "content": prompt})
        body = {"messages": messages, "stream": False}
        model = args.get("model") or os.environ.get("GEMWEB2API_MODEL")
        if model:
            body["model"] = model
        if args.get("max_tokens"):
            body["max_tokens"] = args["max_tokens"]
        if args.get("skills") is not None:
            body["skills"] = bool(args["skills"])
        return _text_of(gateway.request("POST", "/chat/completions",
                                        body=body))

    if name == "list_skills":
        try:
            data = gateway.request("GET", "/skills", timeout=30)
        except GatewayError as exc:
            if exc.status == 404:
                raise GatewayError(
                    "This gateway build does not expose GET /v1/skills "
                    "yet (404). Update the server; skills still run "
                    "server-side during chat.", status=404)
            raise
        items = (data.get("data") or data.get("skills") or []) \
            if isinstance(data, dict) else data
        lines = []
        for s in items or []:
            if isinstance(s, dict):
                lines.append("%s - %s" % (s.get("name", "?"),
                                          s.get("description", "")))
            else:
                lines.append(str(s))
        return "\n".join(lines) or "(no skills returned)"

    if name == "run_skill":
        skill = args.get("name")
        if not skill:
            raise ValueError("run_skill needs `name`.")
        return _text_of(_run_skill(gateway, skill,
                                   input_text=args.get("input"),
                                   args=args.get("args"),
                                   model=args.get("model")))

    if name == "delegate":
        subtasks = args.get("subtasks")
        if not isinstance(subtasks, list) or not subtasks:
            raise ValueError("delegate needs a non-empty `subtasks` list.")
        normalised = []
        for item in subtasks:
            if isinstance(item, str):
                normalised.append({"task": item})
            elif isinstance(item, dict) and item.get("task"):
                entry = {"task": item["task"]}
                if item.get("model"):
                    entry["model"] = item["model"]
                normalised.append(entry)
            else:
                raise ValueError(
                    "each subtask must be a string or {\"task\": ...}; "
                    "got %r" % (item,))
        # Send structured args AND the same thing as input JSON, so the
        # skill works whichever of the two the gateway build reads.
        return _text_of(_run_skill(
            gateway, "delegate",
            input_text=json.dumps(normalised, ensure_ascii=False),
            args={"subtasks": normalised},
            model=args.get("model")))

    if name == "web_fetch":
        url = args.get("url")
        if not url or not str(url).lower().startswith(("http://", "https://")):
            raise ValueError("web_fetch needs a public http(s) `url`.")
        return _text_of(_run_skill(gateway, "web-fetch", input_text=url,
                                   args={"url": url}))

    if name in ("generate_image", "generate_video"):
        if not args.get("prompt"):
            raise ValueError("%s needs `prompt`." % name)
        body = {k: v for k, v in args.items() if v is not None}
        if name == "generate_image":
            path = "/images/edits" if body.get("images") \
                else "/images/generations"
        else:
            path = "/videos/generations"
        try:
            data = gateway.request("POST", path, body=body)
        except GatewayError as exc:
            if exc.status == 404:
                raise GatewayError(
                    "This gateway build has no %s yet (404). Update the "
                    "server; chat still works." % path, status=404)
            raise
        return json.dumps(data, ensure_ascii=False, indent=2)

    if name == "video_status":
        job_id = args.get("id")
        if not job_id:
            raise ValueError("video_status needs `id` (vid_...).")
        return json.dumps(
            gateway.request("GET", "/videos/"
                            + urllib.parse.quote(str(job_id), safe=""),
                            timeout=30),
            ensure_ascii=False, indent=2)

    if name == "plan":
        return json.dumps(gateway.request("GET", "/plan", timeout=30),
                          ensure_ascii=False, indent=2)

    if name == "diagnostics":
        if not gateway.admin_key:
            raise GatewayError(
                "diagnostics needs the admin key: set "
                "GEMWEB2API_ADMIN_KEY in this MCP server's env (the "
                "key the server printed at first start / dashboard). "
                "It is deliberately not read from config.json.")
        try:
            data = gateway.request("GET", "//admin/diagnostics",
                                   key="admin", timeout=30)
        except GatewayError as exc:
            if exc.status == 404:
                raise GatewayError(
                    "This gateway build has no GET /admin/diagnostics "
                    "yet (404). Update the server, or use doctor.bat.",
                    status=404)
            raise
        return json.dumps(data, ensure_ascii=False, indent=2)

    raise ValueError("Unknown tool: %s (have: %s)"
                     % (name, ", ".join(t["name"] for t in TOOLS)))


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 / MCP protocol layer
# ---------------------------------------------------------------------------

def _result(msg_id, result):
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _error(msg_id, code, message):
    return {"jsonrpc": "2.0", "id": msg_id,
            "error": {"code": code, "message": message}}


def handle_message(gateway, message):
    """One JSON-RPC message in, one response dict or None (for
    notifications) out. Never raises for protocol-level problems."""
    if not isinstance(message, dict):
        return _error(None, -32600, "Invalid Request: not an object")
    method = message.get("method")
    msg_id = message.get("id")
    params = message.get("params") or {}
    if not isinstance(params, dict):
        params = {}

    # Notifications (no id) never get a response.
    if msg_id is None or (isinstance(method, str)
                          and method.startswith("notifications/")):
        return None
    if not isinstance(method, str):
        return _error(msg_id, -32600, "Invalid Request: missing method")

    if method == "initialize":
        asked = params.get("protocolVersion")
        return _result(msg_id, {
            "protocolVersion": asked if asked in KNOWN_PROTOCOLS
            else DEFAULT_PROTOCOL,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": __version__},
            "instructions": (
                "Tools backed by a local Gemweb2api gateway at %s. "
                "chat sends a request through the user's own Gemini "
                "accounts; delegate runs parallel subagents; "
                "web_fetch reads public URLs. If a tool says the "
                "gateway is unreachable, tell the user to start it "
                "with run.bat." % gateway.root),
        })
    if method == "ping":
        return _result(msg_id, {})
    if method == "tools/list":
        return _result(msg_id, {"tools": TOOLS})
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not name:
            return _error(msg_id, -32602, "tools/call needs params.name")
        if not isinstance(arguments, dict):
            return _error(msg_id, -32602,
                          "tools/call arguments must be an object")
        try:
            text = call_tool(gateway, name, arguments)
            return _result(msg_id, {
                "content": [{"type": "text", "text": text}],
                "isError": False,
            })
        except (GatewayError, ValueError) as exc:
            # Tool-level failure: reported to the model, not a
            # protocol error, so it can read it and adjust.
            return _result(msg_id, {
                "content": [{"type": "text",
                             "text": "Error: %s" % exc}],
                "isError": True,
            })
        except Exception as exc:  # keep the server alive no matter what
            log("unexpected error in tool %s: %r" % (name, exc))
            return _result(msg_id, {
                "content": [{"type": "text",
                             "text": "Error: unexpected %s: %s"
                                     % (type(exc).__name__, exc)}],
                "isError": True,
            })
    if method in ("resources/list", "prompts/list"):
        key = method.split("/")[0]
        return _result(msg_id, {key: []})
    return _error(msg_id, -32601, "Method not found: %s" % method)


def serve(gateway=None, stdin=None, stdout=None):
    gateway = gateway or Gateway()
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    log("ready; gateway %s (stdout is JSON-RPC only)" % gateway.root)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            response = _error(None, -32700, "Parse error")
            stdout.write(json.dumps(response) + "\n")
            stdout.flush()
            continue
        # JSON-RPC batches are not part of MCP stdio, but answering a
        # list item by item costs nothing and helps hand testing.
        messages = message if isinstance(message, list) else [message]
        for item in messages:
            response = handle_message(gateway, item)
            if response is not None:
                stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                stdout.flush()
    return 0


def main():
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass
    if "--help" in sys.argv[1:] or "-h" in sys.argv[1:]:
        print(__doc__, file=sys.stderr)
        return 0
    try:
        return serve()
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
