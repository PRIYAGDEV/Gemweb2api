#!/usr/bin/env python3
"""Gemweb2api command-line client — chat, models, skills, doctor.

Talks to a running Gemweb2api gateway (start it with run.bat on
Windows, or `python gemini_web2api_extended.py` anywhere). Python
3.8+ standard library only, like the server: nothing to pip install.

Windows first:
    chat.bat                              interactive chat
    chat.bat "your question"              one-shot answer
    python gemweb2api_cli.py models
    python gemweb2api_cli.py doctor
    python gemweb2api_cli.py --model gemini-4-neon "hi"
    python gemweb2api_cli.py --attach photo.png "what is this?"
    python gemweb2api_cli.py image "a red panda astronaut" --out panda.png
    python gemweb2api_cli.py image "make it sunset" --edit photo.png
    python gemweb2api_cli.py video "waves at dawn" --duration 8
    python gemweb2api_cli.py plan

The API key comes from the GEMWEB2API_API_KEY environment variable,
or you are asked for it with hidden input. It is never written to
disk, never put in a URL, and there is deliberately no --api-key
flag (command lines end up in shell history). In PowerShell:

    $env:GEMWEB2API_API_KEY = "the key from your config.json"

in cmd.exe:

    set GEMWEB2API_API_KEY=the key from your config.json

Environment:
    GEMWEB2API_BASE_URL   default http://localhost:8081/v1
    GEMWEB2API_API_KEY    client key for /v1 endpoints
    GEMWEB2API_ADMIN_KEY  optional; lets `doctor` check diagnostics
    GEMWEB2API_MODEL      default model when --model is not given
    GEMWEB2API_TIMEOUT    request timeout in seconds (default 300)

Attachments (--attach, repeatable):
    images  sent as OpenAI-style image_url data URLs (server supports)
    videos  sent as video_url data URLs (server supports; size/format
            limits are enforced by the server, which explains refusals)
    text    .txt/.md/.py/.json/.csv/... inlined as text, so they work
            with every server version (truncated past ~200k chars)
    other   PDF and mp3/wav/ogg/m4a audio sent as an `input_file`
            part with a base64 data URL. The gateway validates type
            and size (50 MiB cap; the 64 MiB request-body cap makes
            the practical inline limit about 48 MiB) and explains
            refusals. PDF/audio understanding by Gemini Web itself
            is not live-verified - see README limitations.
"""

import argparse
import base64
import getpass
import json
import mimetypes
import os
import platform
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

__version__ = "1.0.0"
DEFAULT_BASE_URL = "http://localhost:8081/v1"
COMMANDS = ("chat", "models", "doctor", "skills", "skill",
            "image", "video", "plan")

MAX_ATTACH_BYTES = 50 * 1024 * 1024      # refuse locally past 50 MiB
MAX_TEXT_CHARS = 200000                  # inline-text truncation point

_TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".py", ".js", ".mjs", ".ts", ".json",
    ".csv", ".tsv", ".log", ".ini", ".cfg", ".toml", ".yaml", ".yml",
    ".xml", ".html", ".htm", ".css", ".c", ".h", ".cpp", ".java",
    ".rs", ".go", ".rb", ".php", ".sh", ".bat", ".ps1", ".sql", ".srt",
}
_MIME_OVERRIDES = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
    ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
    ".mp4": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm",
    ".mkv": "video/x-matroska", ".avi": "video/x-msvideo",
    ".pdf": "application/pdf", ".mp3": "audio/mpeg", ".wav": "audio/wav",
    ".m4a": "audio/mp4", ".ogg": "audio/ogg", ".flac": "audio/flac",
}


def _setup_console():
    """Make Unicode print cleanly in Windows consoles (cp1252 etc.)."""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            pass  # older console / redirected output: reconfigure below
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


class GatewayError(Exception):
    """A gateway request failed. `status` is the HTTP code or None."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.message = message
        self.status = status


def root_url(base_url):
    """http://host:8081/v1 -> http://host:8081 (for /health, /admin)."""
    base = (base_url or DEFAULT_BASE_URL).rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return base


def _error_message(status, raw):
    """Pull a human message out of an error body, whatever its shape."""
    text = raw.decode("utf-8", "replace").strip() if raw else ""
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            text = str(err["message"])
        elif isinstance(err, str) and err:
            text = err
        elif data.get("message"):
            text = str(data["message"])
    if status == 401:
        text = (text or "Unauthorized") + (
            " — check GEMWEB2API_API_KEY against config.json / the "
            "dashboard (admin endpoints need the admin key instead).")
    return "HTTP %s: %s" % (status, text or "(no error detail)")


class GatewayClient:
    """Minimal stdlib client for the gateway's OpenAI-style API."""

    def __init__(self, base_url=None, api_key=None, admin_key=None,
                 timeout=300):
        self.base_url = (base_url or os.environ.get("GEMWEB2API_BASE_URL")
                         or DEFAULT_BASE_URL).rstrip("/")
        self.root = root_url(self.base_url)
        self.api_key = api_key
        self.admin_key = admin_key
        self.timeout = timeout

    # -- plumbing --------------------------------------------------------
    def _open(self, method, url, body=None, key=None, timeout=None):
        headers = {"Accept": "application/json",
                   "User-Agent": "gemweb2api-cli/%s" % __version__}
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if key:
            headers["Authorization"] = "Bearer " + key
        req = urllib.request.Request(url, data=data, headers=headers,
                                     method=method)
        try:
            return urllib.request.urlopen(
                req, timeout=self.timeout if timeout is None else timeout)
        except urllib.error.HTTPError as exc:
            raise GatewayError(_error_message(exc.code, exc.read()),
                               status=exc.code)
        except urllib.error.URLError as exc:
            raise GatewayError(
                "Cannot reach the gateway at %s (%s). Is the server "
                "running? Start it with run.bat, and check the port in "
                "config.json / GEMWEB2API_BASE_URL." % (self.root, exc.reason))
        except OSError as exc:
            raise GatewayError("Network error talking to %s: %s"
                               % (self.root, exc))

    def request_json(self, method, path, body=None, key="api",
                     timeout=None):
        """path is relative to /v1 when it starts with '/', unless it
        starts with '//' meaning server root (e.g. '//health')."""
        if path.startswith("//"):
            url = self.root + path[1:]
        else:
            url = self.base_url + path
        token = {"api": self.api_key, "admin": self.admin_key,
                 None: None}.get(key, key)
        with self._open(method, url, body=body, key=token,
                        timeout=timeout) as resp:
            raw = resp.read()
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            raise GatewayError("Gateway returned non-JSON from %s: %s"
                               % (url, raw[:200].decode("utf-8", "replace")))

    # -- endpoints -------------------------------------------------------
    def health(self):
        return self.request_json("GET", "//health", key=None, timeout=10)

    def models(self):
        data = self.request_json("GET", "/models", timeout=30)
        items = data.get("data") if isinstance(data, dict) else data
        return items if isinstance(items, list) else []

    def chat(self, messages, model=None, max_tokens=None, skills=None):
        body = {"messages": messages, "stream": False}
        if model:
            body["model"] = model
        if max_tokens:
            body["max_tokens"] = max_tokens
        if skills is not None:
            body["skills"] = bool(skills)
        return self.request_json("POST", "/chat/completions", body=body)

    def chat_stream(self, messages, model=None, max_tokens=None,
                    skills=None):
        """Yield text deltas from a streaming (SSE) completion.

        Heartbeat comments and keep-alives are skipped; an error object
        sent mid-stream raises GatewayError instead of vanishing."""
        body = {"messages": messages, "stream": True}
        if model:
            body["model"] = model
        if max_tokens:
            body["max_tokens"] = max_tokens
        if skills is not None:
            body["skills"] = bool(skills)
        resp = self._open("POST", self.base_url + "/chat/completions",
                          body=body, key=self.api_key)
        try:
            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line or line.startswith(":") or line.startswith("event:"):
                    continue
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except ValueError:
                    continue  # tolerate a malformed keep-alive line
                if isinstance(chunk, dict) and chunk.get("error"):
                    err = chunk["error"]
                    msg = err.get("message") if isinstance(err, dict) else err
                    raise GatewayError("Gateway error while streaming: %s"
                                       % msg)
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or choice.get("message") or {}
                    text = delta.get("content")
                    if text:
                        yield text
        finally:
            resp.close()

    def list_skills(self):
        try:
            data = self.request_json("GET", "/skills", timeout=30)
        except GatewayError as exc:
            if exc.status == 404:
                raise GatewayError(
                    "This gateway does not expose GET /v1/skills yet "
                    "(HTTP 404). Update the server, or see the skills in "
                    "the dashboard. Chat still uses skills server-side.",
                    status=404)
            raise
        if isinstance(data, dict):
            items = data.get("data") or data.get("skills") or []
        else:
            items = data
        return items if isinstance(items, list) else []

    def run_skill(self, name, input_text=None, args=None, model=None):
        body = {}
        if args:
            body["args"] = args
        if input_text is not None:
            body["input"] = input_text
        if model:
            body["model"] = model
        path = "/skills/" + urllib.parse.quote(name, safe="")
        try:
            return self.request_json("POST", path, body=body)
        except GatewayError as exc:
            if exc.status == 404:
                raise GatewayError(
                    "Skill endpoint or skill %r not found (HTTP 404). "
                    "Older gateways have no POST /v1/skills/{name}; "
                    "update the server, or ask for the skill in chat."
                    % name, status=404)
            raise

    def plan(self):
        return self.request_json("GET", "/plan", timeout=30)

    def generate_image(self, body, edit=False):
        return self.request_json(
            "POST", "/images/edits" if edit else "/images/generations",
            body=body)

    def create_video(self, body):
        return self.request_json("POST", "/videos/generations", body=body)

    def video_status(self, job_id):
        return self.request_json(
            "GET", "/videos/" + urllib.parse.quote(job_id, safe=""),
            timeout=30)

    def diagnostics(self):
        return self.request_json("GET", "//admin/diagnostics",
                                 key="admin", timeout=30)


def completion_text(data):
    """Assistant text from a chat completion, tolerant of variants."""
    if not isinstance(data, dict):
        return ""
    for choice in data.get("choices") or []:
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, str) and content:
            return content
        if isinstance(content, list):
            parts = [p.get("text", "") for p in content
                     if isinstance(p, dict)]
            if any(parts):
                return "".join(parts)
        if message.get("tool_calls"):
            return ("[the model asked to call tools instead of "
                    "answering: %s]" % json.dumps(message["tool_calls"],
                                                   ensure_ascii=False))
        if choice.get("text"):
            return choice["text"]
    return data.get("output_text") or ""


def skill_result_text(data):
    """Readable text from a skill response, whatever key it uses."""
    if isinstance(data, str):
        return data
    if isinstance(data, dict):
        for key in ("result", "output", "text", "content", "response"):
            value = data.get(key)
            if isinstance(value, str) and value:
                return value
            if isinstance(value, (dict, list)) and value:
                return json.dumps(value, ensure_ascii=False, indent=2)
        text = completion_text(data)
        if text:
            return text
    return json.dumps(data, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Attachments
# ---------------------------------------------------------------------------

def attachment_part(path):
    """One local file -> (message part, kind, note-or-None).

    kind is 'image' | 'video' | 'text' | 'file'. Raises GatewayError
    with a plain explanation for missing/oversize files."""
    if not os.path.isfile(path):
        raise GatewayError("Attachment not found: %s" % path)
    size = os.path.getsize(path)
    if size > MAX_ATTACH_BYTES:
        raise GatewayError(
            "%s is %.1f MiB; this CLI refuses attachments over %d MiB "
            "(the gateway and Gemini have their own, usually smaller, "
            "limits too)." % (path, size / 1048576.0,
                              MAX_ATTACH_BYTES // 1048576))
    name = os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    mime = (_MIME_OVERRIDES.get(ext)
            or mimetypes.guess_type(name)[0]
            or "application/octet-stream")

    if ext in _TEXT_EXTS or mime.startswith("text/"):
        with open(path, "rb") as fh:
            text = fh.read().decode("utf-8", "replace")
        note = None
        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS]
            note = ("%s truncated to %d characters for inlining"
                    % (name, MAX_TEXT_CHARS))
            text += "\n[... truncated by the CLI ...]"
        return ({"type": "text",
                 "text": "--- attached file: %s ---\n%s\n--- end of %s ---"
                         % (name, text, name)}, "text", note)

    with open(path, "rb") as fh:
        encoded = base64.b64encode(fh.read()).decode("ascii")
    data_url = "data:%s;base64,%s" % (mime, encoded)
    if mime.startswith("image/"):
        return ({"type": "image_url", "image_url": {"url": data_url}},
                "image", None)
    if mime.startswith("video/"):
        return ({"type": "video_url", "video_url": {"url": data_url}},
                "video", None)
    # PDF / audio / anything else: OpenAI-style generic file part.
    return ({"type": "input_file", "filename": name, "file_data": data_url},
            "file",
            "%s sent as a generic input_file part (%s). The gateway "
            "validates type and size and explains refusals; PDF/audio "
            "understanding by Gemini Web is not live-verified."
            % (name, mime))


def build_user_message(text, attach_paths):
    """(message to send, message to keep in history, [notes]).

    History keeps a short placeholder instead of megabytes of base64,
    so follow-up turns do not re-upload every attachment."""
    if not attach_paths:
        message = {"role": "user", "content": text}
        return message, dict(message), []
    parts, labels, notes = [], [], []
    if text:
        parts.append({"type": "text", "text": text})
    for path in attach_paths:
        part, kind, note = attachment_part(path)
        parts.append(part)
        labels.append("[attached %s: %s]" % (kind, os.path.basename(path)))
        if note:
            notes.append(note)
    history_text = "\n".join([text] + labels) if text else "\n".join(labels)
    return ({"role": "user", "content": parts},
            {"role": "user", "content": history_text}, notes)


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------

def resolve_api_key(prompt=True):
    """Env first; hidden prompt on a terminal; empty means no header.

    Never saved anywhere. A gateway with no keys configured at all
    accepts keyless requests, so an empty answer is legitimate."""
    key = os.environ.get("GEMWEB2API_API_KEY")
    if key:
        return key
    if prompt and sys.stdin.isatty():
        try:
            key = getpass.getpass(
                "API key (hidden, Enter for none; set "
                "GEMWEB2API_API_KEY to skip this): ")
        except (EOFError, KeyboardInterrupt):
            key = ""
        return key.strip() or None
    return None


def make_client(args, prompt=True):
    timeout = getattr(args, "timeout", None)
    if timeout is None:
        try:
            timeout = float(os.environ.get("GEMWEB2API_TIMEOUT", "300"))
        except ValueError:
            timeout = 300
    return GatewayClient(
        base_url=getattr(args, "base_url", None),
        api_key=resolve_api_key(prompt=prompt and not args.no_key_prompt),
        admin_key=os.environ.get("GEMWEB2API_ADMIN_KEY"),
        timeout=timeout)


# ---------------------------------------------------------------------------
# Doctor
# ---------------------------------------------------------------------------

def _check(results, name, status, detail=""):
    results.append({"name": name, "status": status, "detail": detail})


def run_doctor(client=None, root=None, offline=False):
    """Return (results, exit_code). Statuses: ok / warn / fail / skip.

    Reads only non-secret config fields (port, host, default_model,
    data_dir) and never prints keys or cookies."""
    root = root or os.path.dirname(os.path.abspath(__file__))
    results = []

    version = sys.version_info
    if version >= (3, 10):
        _check(results, "Python", "ok",
               "%s (%s)" % (platform.python_version(), sys.executable))
    elif version >= (3, 8):
        _check(results, "Python", "warn",
               "%s works; 3.10+ recommended" % platform.python_version())
    else:
        _check(results, "Python", "fail",
               "%s is too old; 3.8+ required" % platform.python_version())
    _check(results, "Platform", "ok", platform.platform())

    server = os.path.join(root, "gemini_web2api_extended.py")
    _check(results, "Server file",
           "ok" if os.path.isfile(server) else "fail",
           server if os.path.isfile(server)
           else "gemini_web2api_extended.py missing next to this CLI")

    config_path = os.path.join(root, "config.json")
    config = {}
    if os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as fh:
                config = json.load(fh)
            safe = {k: config[k] for k in
                    ("host", "port", "default_model", "data_dir")
                    if k in config}
            _check(results, "config.json", "ok",
                   "valid JSON; %s (keys not shown)"
                   % ", ".join("%s=%s" % kv for kv in sorted(safe.items())))
        except (ValueError, OSError) as exc:
            _check(results, "config.json", "fail",
                   "unreadable/invalid JSON: %s" % exc)
    else:
        _check(results, "config.json", "warn",
               "missing - run setup.bat (server defaults would be used)")

    data_dir = os.path.join(root, str(config.get("data_dir") or "data"))
    _check(results, "Data folder",
           "ok" if os.path.isdir(data_dir) else "warn",
           data_dir if os.path.isdir(data_dir)
           else "%s missing - run setup.bat" % data_dir)

    skills_dir = os.path.join(root, "skills")
    if os.path.isdir(skills_dir):
        names = sorted(d for d in os.listdir(skills_dir)
                       if os.path.isfile(os.path.join(skills_dir, d,
                                                      "SKILL.md")))
        _check(results, "Skills folder", "ok",
               "%d skill(s): %s" % (len(names), ", ".join(names) or "-"))
    else:
        _check(results, "Skills folder", "warn", "no skills/ folder")

    if offline:
        _check(results, "Server", "skip", "--offline: live checks skipped")
    elif client is None:
        _check(results, "Server", "skip", "no client")
    else:
        try:
            health = client.health()
            _check(results, "Server /health", "ok",
                   "%s %s" % (health.get("status", "?"),
                              ("v" + str(health["version"]))
                              if health.get("version") else ""))
            live = True
        except GatewayError as exc:
            _check(results, "Server /health", "fail", exc.message)
            live = False
        if live:
            try:
                models = client.models()
                _check(results, "GET /v1/models", "ok",
                       "%d model(s)%s" % (
                           len(models),
                           ": " + ", ".join(m.get("id", "?")
                                            for m in models[:4])
                           + ("..." if len(models) > 4 else "")
                           if models else ""))
            except GatewayError as exc:
                _check(results, "GET /v1/models", "fail", exc.message)
            for label, fn in (
                    ("GET /v1/skills", lambda: "%d skill(s)"
                     % len(client.list_skills())),
                    ("GET /v1/plan", lambda: (lambda p: "best plan %s, "
                     "%d healthy account(s)" % (p.get("best_plan") or "unknown",
                                                p.get("accounts_healthy", 0))
                     )(client.plan())),
                    ("GET /openapi.json", lambda: "present (%s)"
                     % (client.request_json("GET", "//openapi.json",
                                            key="api", timeout=10)
                        .get("openapi", "spec")))):
                try:
                    _check(results, label, "ok", fn())
                except GatewayError as exc:
                    _check(results, label,
                           "skip" if exc.status == 404 else "warn",
                           "not in this gateway build (404) - optional"
                           if exc.status == 404 else exc.message)
            if client.admin_key:
                try:
                    diag = client.diagnostics()
                    keys = ", ".join(sorted(diag)[:8]) \
                        if isinstance(diag, dict) else type(diag).__name__
                    _check(results, "GET /admin/diagnostics", "ok",
                           "answered (%s); values not printed" % keys)
                except GatewayError as exc:
                    _check(results, "GET /admin/diagnostics",
                           "skip" if exc.status == 404 else "warn",
                           "not in this gateway build (404) - optional"
                           if exc.status == 404 else exc.message)
            else:
                _check(results, "GET /admin/diagnostics", "skip",
                       "set GEMWEB2API_ADMIN_KEY to check it")

    code = 1 if any(r["status"] == "fail" for r in results) else 0
    return results, code


def print_doctor(results):
    marks = {"ok": "[OK]  ", "warn": "[!]   ", "fail": "[X]   ",
             "skip": "[skip]"}
    for r in results:
        print("%s %-24s %s" % (marks[r["status"]], r["name"], r["detail"]))


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

def _send(client, messages, args, stream):
    """Send one turn, print it (streaming or not), return the text."""
    model = getattr(args, "model", None) or os.environ.get("GEMWEB2API_MODEL")
    skills = False if getattr(args, "no_skills", False) else None
    if stream:
        chunks = []
        for delta in client.chat_stream(messages, model=model,
                                        max_tokens=args.max_tokens,
                                        skills=skills):
            chunks.append(delta)
            sys.stdout.write(delta)
            sys.stdout.flush()
        text = "".join(chunks)
        if text and not text.endswith("\n"):
            sys.stdout.write("\n")
        return text
    data = client.chat(messages, model=model, max_tokens=args.max_tokens,
                       skills=skills)
    if getattr(args, "json", False):
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return completion_text(data)
    text = completion_text(data)
    print(text if text else "(the gateway returned no text)")
    return text


def _print_models(client):
    models = client.models()
    if not models:
        print("(no models returned)")
        return
    for m in models:
        extra = m.get("description") or m.get("desc") or ""
        print("%-28s %s" % (m.get("id", "?"),
                            (extra[:80] + "...") if len(extra) > 83 else extra))


_INTERACTIVE_HELP = """Commands:
  /models            list models          /model NAME   switch model
  /attach PATH       attach a file to your next message
  /system TEXT       set the system prompt (clears history)
  /clear             forget this conversation
  /stream on|off     toggle streaming     /help         this text
  /exit              quit (Ctrl+C / Ctrl+D also work)
Anything else is sent as a message. History lives only in this session."""


def interactive(client, args):
    stream = not args.no_stream
    system = args.system
    history = []
    pending = list(args.attach or [])
    model_label = args.model or os.environ.get("GEMWEB2API_MODEL") \
        or "gateway default"
    print("Gemweb2api chat - %s, model: %s" % (client.base_url, model_label))
    print("/help for commands, /exit to quit.")
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line.startswith("/"):
            command, _, rest = line[1:].partition(" ")
            command, rest = command.lower(), rest.strip()
            if command in ("exit", "quit", "q"):
                return 0
            if command == "help":
                print(_INTERACTIVE_HELP)
            elif command == "clear":
                history, pending = [], []
                print("(conversation cleared)")
            elif command == "models":
                try:
                    _print_models(client)
                except GatewayError as exc:
                    print("Error: %s" % exc.message, file=sys.stderr)
            elif command == "model":
                if rest:
                    args.model = rest
                    print("(model: %s)" % rest)
                else:
                    print("(model: %s)" % (args.model or "gateway default"))
            elif command == "system":
                system, history = rest or None, []
                print("(system prompt %s; history cleared)"
                      % ("set" if system else "cleared"))
            elif command == "attach":
                path = rest.strip('"')
                if os.path.isfile(path):
                    pending.append(path)
                    print("(will attach %s to your next message)" % path)
                else:
                    print("Error: no such file: %s" % path, file=sys.stderr)
            elif command == "stream":
                stream = rest.lower() not in ("off", "no", "false")
                print("(streaming %s)" % ("on" if stream else "off"))
            else:
                print("Unknown command /%s - try /help" % command)
            continue

        try:
            send_msg, history_msg, notes = build_user_message(line, pending)
        except GatewayError as exc:
            print("Error: %s" % exc.message, file=sys.stderr)
            continue
        for note in notes:
            print("Note: %s" % note, file=sys.stderr)
        pending = []
        messages = ([{"role": "system", "content": system}] if system
                    else []) + history + [send_msg]
        try:
            print("\nassistant> ", end="" if stream else "\n")
            text = _send(client, messages, args, stream)
        except GatewayError as exc:
            print("\nError: %s" % exc.message, file=sys.stderr)
            continue
        except KeyboardInterrupt:
            print("\n(interrupted; turn not saved to history)")
            continue
        history.append(history_msg)
        history.append({"role": "assistant", "content": text})


def cmd_chat(args):
    prompt = " ".join(args.prompt).strip()
    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read().strip()   # echo hi | cli.py
    client = make_client(args, prompt=bool(prompt) or sys.stdin.isatty())
    if not prompt:
        if sys.stdin.isatty():
            return interactive(client, args)
        print("Error: no prompt given and stdin is empty.", file=sys.stderr)
        return 2
    send_msg, _history, notes = build_user_message(prompt, args.attach or [])
    for note in notes:
        print("Note: %s" % note, file=sys.stderr)
    messages = ([{"role": "system", "content": args.system}]
                if args.system else []) + [send_msg]
    stream = not args.no_stream and not args.json
    _send(client, messages, args, stream)
    return 0


# ---------------------------------------------------------------------------
# Image / video generation
# ---------------------------------------------------------------------------

def _image_data_url(path):
    part, kind, _note = attachment_part(path)
    if kind != "image":
        raise GatewayError("%s is not an image file" % path)
    return part["image_url"]["url"]


def _print_fallback(data):
    fallback = (data or {}).get("fallback")
    if fallback:
        print("Note: auto_fallback used %s instead of %s - %s"
              % (fallback.get("used_model"), fallback.get("requested_model"),
                 fallback.get("reason")), file=sys.stderr)
    if (data or {}).get("note"):
        print("Note: %s" % data["note"], file=sys.stderr)


def cmd_image(args):
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        print("Error: give an image prompt, e.g. image \"a red panda\"",
              file=sys.stderr)
        return 2
    body = {"prompt": prompt, "n": args.n}
    if args.model:
        body["model"] = args.model
    if args.aspect:
        body["aspect_ratio"] = args.aspect
    if args.resolution:
        body["resolution"] = args.resolution
    if args.transparent:
        body["transparent_background"] = True
    if args.auto_fallback:
        body["auto_fallback"] = True
    edits = [_image_data_url(p) for p in (args.edit or [])]
    if edits:
        body["images"] = edits
    if args.out:
        body["response_format"] = "b64_json"
    client = make_client(args)
    data = client.generate_image(body, edit=bool(edits))
    _print_fallback(data)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    items = data.get("data") or []
    if args.out:
        stem, ext = os.path.splitext(args.out)
        for index, item in enumerate(items):
            path = args.out if index == 0 else "%s-%d%s" % (stem, index + 1, ext)
            if item.get("b64_json"):
                with open(path, "wb") as fh:
                    fh.write(base64.b64decode(item["b64_json"]))
                print(path)
            else:
                print(item.get("url", ""))
    else:
        for item in items:
            print(item.get("url") or "(base64 image; use --out FILE)")
    if data.get("text"):
        print(data["text"], file=sys.stderr)
    return 0 if items else 1


def _print_video_job(job):
    _print_fallback(job)
    print("%s  %s  %s" % (job.get("id"), job.get("status"),
                          job.get("model")))
    for item in job.get("data") or []:
        print(item.get("url", ""))
    if job.get("text"):
        print(job["text"], file=sys.stderr)
    error = job.get("error")
    if error:
        print("Error: %s" % (error.get("message") if isinstance(error, dict)
                             else error), file=sys.stderr)


def cmd_video(args):
    client = make_client(args)
    if args.status:
        job = client.video_status(args.status)
        if args.json:
            print(json.dumps(job, ensure_ascii=False, indent=2))
        else:
            _print_video_job(job)
        return 0 if job.get("status") != "failed" else 1
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        print("Error: give a video prompt, or --status vid_...",
              file=sys.stderr)
        return 2
    body = {"prompt": prompt}
    if args.model:
        body["model"] = args.model
    if args.duration:
        body["duration"] = args.duration
    if args.aspect:
        body["aspect_ratio"] = args.aspect
    if args.resolution:
        body["resolution"] = args.resolution
    if args.no_audio:
        body["audio"] = False
    if args.auto_fallback:
        body["auto_fallback"] = True
    if args.image:
        body["images"] = [_image_data_url(p) for p in args.image]
    job = client.create_video(body)
    if args.no_wait:
        if args.json:
            print(json.dumps(job, ensure_ascii=False, indent=2))
        else:
            _print_video_job(job)
            print("Poll it with: video --status %s" % job.get("id"),
                  file=sys.stderr)
        return 0
    deadline = time.time() + max(10, args.wait_timeout)
    while job.get("status") in ("queued", "running") \
            and time.time() < deadline:
        print("%s: %s..." % (job.get("id"), job.get("status")),
              file=sys.stderr)
        time.sleep(5)
        job = client.video_status(job["id"])
    if args.json:
        print(json.dumps(job, ensure_ascii=False, indent=2))
    else:
        _print_video_job(job)
    return 0 if job.get("status") == "succeeded" else 1


def cmd_plan(args):
    data = make_client(args).plan()
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    limits = data.get("limits") or {}
    print("Best connected plan: %s" % (data.get("best_plan_label")
                                       or data.get("best_plan")
                                       or "unknown"))
    print("Accounts: %d healthy of %d  %s"
          % (data.get("accounts_healthy", 0), data.get("accounts_total", 0),
             data.get("plans") or {}))
    print("Limits: up to %s images (%s), video %s (up to %ss), "
          "Nano Banana Pro %s"
          % (limits.get("max_images"),
             "/".join(limits.get("image_resolutions") or []),
             "yes" if limits.get("video") else "no",
             limits.get("max_video_seconds"),
             "yes" if limits.get("nano_banana_pro") else "no"))
    if data.get("notes"):
        print(data["notes"])
    return 0


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--base-url", default=None,
                        help="gateway /v1 URL (default "
                             "$GEMWEB2API_BASE_URL or %s)" % DEFAULT_BASE_URL)
    common.add_argument("--timeout", type=float, default=None,
                        help="request timeout in seconds (default 300)")
    common.add_argument("--no-key-prompt", action="store_true",
                        help="never ask for an API key; env only")

    parser = argparse.ArgumentParser(
        prog="gemweb2api_cli.py",
        description="Chat with a running Gemweb2api gateway from the "
                    "terminal. No subcommand means chat.")
    parser.add_argument("--version", action="version",
                        version="gemweb2api_cli %s" % __version__)
    sub = parser.add_subparsers(dest="command")

    chat = sub.add_parser("chat", parents=[common],
                          help="one-shot or interactive chat (default)")
    chat.add_argument("prompt", nargs="*", help="your message; omit for "
                                                "interactive chat")
    chat.add_argument("--model", default=None)
    chat.add_argument("--system", default=None, help="system prompt")
    chat.add_argument("--attach", "-a", action="append", default=[],
                      metavar="PATH", help="image/video/text/PDF/audio "
                                           "file (repeatable)")
    chat.add_argument("--max-tokens", type=int, default=None)
    # default spelled out: store_false alone would default to True and
    # silently turn streaming off.
    chat.add_argument("--stream", dest="no_stream", action="store_false",
                      default=False, help="stream the reply (default)")
    chat.add_argument("--no-stream", dest="no_stream", action="store_true",
                      default=False, help="wait for the whole reply")
    chat.add_argument("--no-skills", action="store_true",
                      help="ask the gateway not to inject skills")
    chat.add_argument("--json", action="store_true",
                      help="print the raw JSON response (implies "
                           "--no-stream)")

    sub.add_parser("models", parents=[common], help="list models")

    doctor = sub.add_parser("doctor", parents=[common],
                            help="check the install and the server")
    doctor.add_argument("--offline", action="store_true",
                        help="local checks only")
    doctor.add_argument("--root", default=None,
                        help="project folder to inspect (default: this "
                             "file's folder)")
    doctor.add_argument("--json", action="store_true",
                        help="machine-readable results")

    sub.add_parser("skills", parents=[common],
                   help="list gateway skills (GET /v1/skills)")

    skill = sub.add_parser("skill", parents=[common],
                           help="run one skill (POST /v1/skills/{name})")
    skill.add_argument("name", help="skill name, e.g. summarize")
    skill.add_argument("input", nargs="*", help="input text for the skill")
    skill.add_argument("--model", default=None)
    skill.add_argument("--args-json", default=None,
                       help='extra args as JSON, e.g. \'{"url": "..."}\'')
    image = sub.add_parser("image", parents=[common],
                           help="generate or edit images (Nano Banana 3)")
    image.add_argument("prompt", nargs="*", help="what to make / change")
    image.add_argument("--model", default=None,
                       help="nano-banana-3 (default), nano-banana-pro, imagen-4, ...")
    image.add_argument("--n", type=int, default=1)
    image.add_argument("--aspect", default=None, help="16:9, 4:3, 1:1, 3:4, 9:16")
    image.add_argument("--resolution", default=None, help="1K, 2K, 4K, 8K")
    image.add_argument("--transparent", action="store_true")
    image.add_argument("--edit", action="append", default=[], metavar="PATH",
                       help="input image to edit (repeatable)")
    image.add_argument("--out", default=None, metavar="FILE",
                       help="save the image(s) to a file instead of printing URLs")
    image.add_argument("--auto-fallback", action="store_true",
                       help="use the best model/limits your plan can do (reported)")
    image.add_argument("--json", action="store_true")

    video = sub.add_parser("video", parents=[common],
                           help="generate a video (Gemini Omni) or poll a job")
    video.add_argument("prompt", nargs="*", help="what to film")
    video.add_argument("--model", default=None,
                       help="gemini-omni-1.2-flash (default), veo-3.1, ...")
    video.add_argument("--duration", type=int, default=None, help="seconds")
    video.add_argument("--aspect", default=None)
    video.add_argument("--resolution", default=None, help="720p, 1080p, 4K")
    video.add_argument("--image", action="append", default=[], metavar="PATH",
                       help="reference image (repeatable)")
    video.add_argument("--no-audio", action="store_true")
    video.add_argument("--status", default=None, metavar="VID_ID")
    video.add_argument("--no-wait", action="store_true",
                       help="print the job id and exit instead of polling")
    video.add_argument("--wait-timeout", type=int, default=900)
    video.add_argument("--auto-fallback", action="store_true")
    video.add_argument("--json", action="store_true")

    plan = sub.add_parser("plan", parents=[common],
                          help="connected Google AI plans and limits")
    plan.add_argument("--json", action="store_true")
    return parser


def main(argv=None):
    _setup_console()
    argv = list(sys.argv[1:] if argv is None else argv)
    # No subcommand (or options/prompt first) means chat.
    if not argv or argv[0] not in COMMANDS + ("-h", "--help", "--version"):
        argv = ["chat"] + argv
    args = build_parser().parse_args(argv)
    try:
        if args.command == "chat":
            return cmd_chat(args)
        if args.command == "models":
            _print_models(make_client(args))
            return 0
        if args.command == "skills":
            for s in make_client(args).list_skills():
                if isinstance(s, dict):
                    print("%-20s %s" % (s.get("name", "?"),
                                        s.get("description", "")))
                else:
                    print(s)
            return 0
        if args.command == "skill":
            extra = None
            if args.args_json:
                try:
                    extra = json.loads(args.args_json)
                except ValueError as exc:
                    print("Error: --args-json is not valid JSON: %s" % exc,
                          file=sys.stderr)
                    return 2
            data = make_client(args).run_skill(
                args.name, input_text=" ".join(args.input) or None,
                args=extra, model=args.model)
            text = skill_result_text(data)
            if isinstance(data, dict) and data.get("ok") is False:
                print(text, file=sys.stderr)
                return 1
            print(text)
            return 0
        if args.command == "image":
            return cmd_image(args)
        if args.command == "video":
            return cmd_video(args)
        if args.command == "plan":
            return cmd_plan(args)
        if args.command == "doctor":
            client = None if args.offline else make_client(args)
            results, code = run_doctor(client=client, root=args.root,
                                       offline=args.offline)
            if args.json:
                print(json.dumps(results, ensure_ascii=False, indent=2))
            else:
                print_doctor(results)
                print("\n%s" % ("All required checks passed." if code == 0
                                else "Some checks FAILED - see [X] above."))
            return code
    except GatewayError as exc:
        print("Error: %s" % exc.message, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n(interrupted)", file=sys.stderr)
        return 130
    return 2


if __name__ == "__main__":
    sys.exit(main())
