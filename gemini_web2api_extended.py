#!/usr/bin/env python3
"""gemini-web2api Extended — OpenAI-compatible API for Google Gemini Web.

A clean-room extended implementation built on the architecture of the
Sophomoresty/gemini-web2api base project (same StreamGenerate web protocol,
same OpenAI-compatible surface), with:

  * Latest Gemini 3 family models (Dec 2026) with full 1M-token context
    windows exposed in /v1/models — prompts are never truncated server-side.
  * Function/tool calling in OpenAI /chat/completions format, including
    tool_choice (none/auto/required/specific tool), parallel tool calls,
    and multi-turn tool-result messages.
  * SSE streaming, Responses API (/v1/responses), and Google native API
    (/v1beta/models/...:generateContent, :streamGenerateContent).
  * Cookie auth (Gemini Advanced for real Pro routing), optional Bearer
    API keys, proxy support, temporary-chat mode. Cookies can be
    captured automatically from the local browser
    (capture_cookies.py / POST /admin/capture-cookies) instead of
    copy-pasting them from DevTools.
  * Multimodal image input via Gemini Web's resumable upload.
  * Management dashboard at /dashboard (muse2api-style): request volume,
    error rate and latency, API key management, model list, live request
    log, and runtime config — admin key in browser localStorage.
  * Multi-account system: add/manage/switch multiple Gemini accounts
    (each with its own cookies, stored with 0600 permissions and never
    logged or shown in full); requests rotate across healthy accounts
    with automatic cooldown and failover; per-account usage in the
    dashboard and /admin/stats.

Zero third-party dependencies: Python 3.8+ standard library only.

This file was written from scratch for this project. It does not import or
reuse code from the base repository; it only speaks the same public web
protocol the Gemini web app itself uses.

Usage:
    python3 gemini_web2api_extended.py [--port 8081] [--config config.json]
    python3 gemini_web2api_extended.py --cookie-file cookie.txt

See README.md in this folder for setup, endpoints and examples.
"""

import argparse
import base64
import binascii
import datetime
import hashlib
import hmac
import io
import ipaddress
import json
import os
import platform
import queue
import re
import secrets
import socket
import sqlite3
import ssl
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import capture_cookies
except Exception:  # noqa: BLE001 - capture stays optional
    capture_cookies = None

__version__ = "2.0.0"

DEFAULT_BL = "boq_assistant-bard-web-server_20260716.08_p0"
GEMINI_ORIGIN = "https://gemini.google.com"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"

# ---------------------------------------------------------------------------
# Model registry — current as of December 2026.
# Context windows are the documented input windows for the Gemini 4 family
# (1,048,576 tokens — Gemini 4 Neon is confirmed 1M by Google's Nov 2026
# announcement; the rest of the family shares the 1M window), the Gemini 3
# family (1,048,576 tokens) and the Gemini 2.5 family (1,048,576 tokens).
# `mode` is the Gemini Web MODE_CATEGORY used in the StreamGenerate payload:
#   1=FAST, 2=THINKING, 3=PRO, 4=AUTO, 5=FAST_DYNAMIC_THINKING, 6=FLASH_LITE
# `think` is the thinking depth (0=deepest, 4=shallowest).
# ---------------------------------------------------------------------------

MODELS = {
    "gemini-4-carbon": {
        "mode": 3, "think": 0,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Gemini 4 Carbon — most powerful model (Nov 2026). Best for hardest long-horizon projects and deep research. Needs a Gemini Advanced cookie for real Pro routing.",
    },
    "gemini-4-neon": {
        "mode": 1, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Gemini 4 Neon — frontier-level intelligence with fast end-to-end task completion (Nov 2026). Coding, deep research, science. 1M-token context confirmed by Google.",
    },
    "gemini-4-hydrogen": {
        "mode": 1, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Gemini 4 Hydrogen — fast everyday coding and agentic workflows, four configurable thinking levels.",
    },
    "gemini-4-argon": {
        "mode": 2, "think": 0,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Gemini 4 Argon — frontier reasoning model (Oct 2026).",
    },
    "gemini-4-live": {
        "mode": 1, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Gemini 4 Live — real-time audio model (Dec 2026), 3x faster first audio (0.39s) vs Gemini 3.8 Live. Audio-first; text use is a fallback.",
    },
    "gemini-4-live-translate": {
        "mode": 1, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Gemini 4 Live Translate — live speech translation across 70+ languages (Dec 2026). Audio-first; text use is a fallback.",
    },
    "gemini-3.1-pro": {
        "mode": 3, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Deep-reasoning flagship (preview, Feb 2026). Needs a Gemini Advanced cookie for real Pro routing.",
    },
    "gemini-3-pro": {
        "mode": 3, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Gemini 3 Pro — most capable model, best for complex reasoning, coding and multimodal work.",
    },
    "gemini-3.8-flash": {
        "mode": 1, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Current default workhorse (GA Sep 2026). Frontier coding + agent scores at Flash latency.",
    },
    "gemini-3.7-flash": {
        "mode": 1, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Most capable Flash for complex coding and agentic workflows; adjustable thinking levels.",
    },
    "gemini-3.6-flash": {
        "mode": 1, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "All-around Flash model (Jul 2026).",
    },
    "gemini-3.5-flash": {
        "mode": 1, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Alias for gemini-3.6-flash (backend upgraded).",
    },
    "gemini-3.5-flash-thinking": {
        "mode": 2, "think": 0,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Deep thinking mode, longest output.",
    },
    "gemini-3.5-flash-thinking-lite": {
        "mode": 5, "think": 0,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Dynamic thinking with adaptive depth.",
    },
    "gemini-3.5-flash-lite": {
        "mode": 6, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Cost-and-speed king; same 1M context window.",
    },
    "gemini-2.5-pro": {
        "mode": 3, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Previous-generation Pro (legacy).",
    },
    "gemini-2.5-flash": {
        "mode": 1, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Previous-generation Flash (legacy).",
    },
    "gemini-auto": {
        "mode": 4, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Auto model selection by Gemini Web.",
    },
    "gemini-flash-lite": {
        "mode": 6, "think": 4,
        "context_window": 1048576, "max_output_tokens": 65536,
        "desc": "Lightweight fast model.",
    },
}

# Short aliases that resolve to a registry model.
ALIASES = {
    "gemini-4": "gemini-4-neon",
    "gemini-4-flash": "gemini-4-neon",
    "gemini-3-flash": "gemini-3.8-flash",
    "gemini-flash": "gemini-3.8-flash",
    "gemini-3-pro-preview": "gemini-3.1-pro",
    "gemini-pro": "gemini-3-pro",
}

DEFAULT_MODEL = "gemini-4-neon"


def resolve_model(name, default=DEFAULT_MODEL):
    """Resolve a requested model name.

    Returns (canonical_name, cfg, error). Supports the ``@think=N`` suffix
    (0=deepest, 4=shallowest). Unknown names fall back to the default model
    with a warning, so upstream clients requesting arbitrary ids still work.
    """
    think_override = None
    if "@think=" in name:
        name, think_str = name.rsplit("@think=", 1)
        try:
            think_override = int(think_str)
            if not 0 <= think_override <= 4:
                raise ValueError
        except ValueError:
            return None, None, "Invalid think level: %s (use 0-4)" % think_str
    name = ALIASES.get(name, name)
    cfg = MODELS.get(name)
    if cfg is None:
        log("Unknown model '%s', falling back to '%s'" % (name, default))
        name = default
        cfg = MODELS[default]
    cfg = dict(cfg)
    if think_override is not None:
        cfg["think"] = think_override
    return name, cfg, None


def estimate_tokens(text):
    """Rough token estimate (~4 chars per token) used for context checks."""
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "port": 8081,
    "host": "0.0.0.0",
    "retry_attempts": 3,
    "retry_delay_sec": 2,
    "request_timeout_sec": 180,
    "gemini_bl": DEFAULT_BL,
    "auth_user": None,
    "xsrf_token": None,
    "default_model": DEFAULT_MODEL,
    "log_requests": True,
    "cookie_file": None,
    "proxy": None,
    "api_keys": [],
    "admin_key": None,
    "temporary_chats": False,
    "max_body_bytes": 67108864,  # 64 MB request bodies (long-context prompts)
    "data_dir": "data",
    "account_strategy": "round_robin",  # round_robin | lru | affinity
    "account_cooldown_sec": 300,        # cooldown after repeated failures
    "account_max_failures": 3,          # consecutive failures before cooldown
    "request_log_retention_days": 14,
    "public_base_url": None,             # e.g. https://example.com/gw — shown as base_url; else host/port
    "keepalive_interval_sec": 600,      # re-validate account cookies; 0 = disabled
    "stream_heartbeat_interval": 0,     # SSE ": keepalive" seconds while awaiting first token; 0 = off
    "skills_enabled": True,
    "skills_max_turns": 5,
    "delegate_max_parallel": 4,
    "delegate_timeout_sec": 120,
    # Per-account upstream concurrency: at most this many simultaneous
    # upstream calls per pooled account (0 = unlimited). Requests that
    # find every healthy account busy wait up to the queue timeout, then
    # fail with a clear 503 instead of hammering the account.
    "account_max_concurrency": 4,
    "account_queue_timeout_sec": 30,
    # Optional client IP allowlist: [] = allow all (the local default).
    # Entries are exact IPs or CIDRs, e.g. ["127.0.0.1", "192.168.1.0/24"].
    # Checked against the real TCP peer, never X-Forwarded-For.
    "ip_allowlist": [],
    # Browser CORS origins: [] = legacy behaviour (extension origins
    # reflected, "*" on preflight). When set, only these origins (plus
    # chrome-extension:// / moz-extension:// and localhost) are allowed.
    "cors_origins": [],
    # Update check is OFF unless explicitly enabled; it only ever asks
    # GitHub for the latest release tag and never downloads or updates.
    "update_check_enabled": False,
    "update_check_repo": "PRIYAGDEV/Gemweb2api",
    "attachment_max_bytes": 52428800,  # 50 MB cap for PDF / audio attachments
    "diagnostics_timeout_sec": 5,      # doctor / diagnostics network probe
}

CONFIG = dict(DEFAULT_CONFIG)

# Path of the config file main() loaded (None when no config file is
# in use). Used by the change-admin-key endpoint to decide where the
# new key is persisted so it survives restarts.
CONFIG_PATH = None


def load_config(path=None):
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            CONFIG.update(json.load(f))
    # Environment overrides (handy in Docker / systemd).
    for key, env in (
        ("port", "GEMINI_WEB2API_PORT"),
        ("host", "GEMINI_WEB2API_HOST"),
        ("cookie_file", "GEMINI_WEB2API_COOKIE_FILE"),
        ("proxy", "GEMINI_WEB2API_PROXY"),
        ("gemini_bl", "GEMINI_WEB2API_BL"),
        ("auth_user", "GEMINI_WEB2API_AUTH_USER"),
        ("xsrf_token", "GEMINI_WEB2API_XSRF_TOKEN"),
    ):
        val = os.environ.get(env)
        if val:
            CONFIG[key] = int(val) if key == "port" else val
    if os.environ.get("GEMINI_WEB2API_API_KEYS"):
        CONFIG["api_keys"] = [
            k.strip() for k in os.environ["GEMINI_WEB2API_API_KEYS"].split(",") if k.strip()
        ]
    return CONFIG


class GatewayError(Exception):
    """An error that maps directly onto an HTTP status + error code
    (key limits, busy account pool, ...), so deep helpers can fail a
    request cleanly without the handler guessing a status."""

    def __init__(self, message, status=500, code=None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code or "server_error"


_STARTED_AT = time.time()
_RUNNING_SERVER = {"host": None, "port": None}


def log(msg):
    if CONFIG.get("log_requests"):
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), msg))
        sys.stderr.flush()


# ---------------------------------------------------------------------------
# Cookie / auth helpers
# ---------------------------------------------------------------------------

# Per-request context, carried on thread-local storage because the HTTP
# server is multi-threaded. Fields: account_id, account (dict or None),
# key_id, model. The account pool sets `account` for each upstream call so
# load_cookie() below can serve that account's cookies.
_request_ctx = threading.local()


def _ctx_account():
    return getattr(_request_ctx, "account", None)


def _ctx_set(**kwargs):
    for key, value in kwargs.items():
        setattr(_request_ctx, key, value)


def _cookie_from_text(cookie_str):
    """Split a cookie string into (cookie_string, sapisid)."""
    if cookie_str.startswith("{"):
        data = json.loads(cookie_str)
        return data.get("cookie", ""), data.get("sapisid", "") or None
    pairs = dict(p.split("=", 1) for p in cookie_str.split("; ") if "=" in p)
    return cookie_str, pairs.get("SAPISID") or None


_cookie_cache = {"text": "", "sapisid": None, "mtime": 0}


def load_cookie():
    """Return (cookie_string, sapisid).

    Priority: the account leased for this request (multi-account pool),
    then the single global cookie file (legacy single-account mode).
    Cookie values are never logged.
    """
    account = _ctx_account()
    if account is not None:
        cookie_str = account.get("cookie", "") or ""
        if cookie_str:
            try:
                return _cookie_from_text(cookie_str)
            except (ValueError, AttributeError):
                return cookie_str, None
        # Account configured with a cookie file instead of inline cookies.
        cookie_file = account.get("cookie_file")
        if cookie_file and os.path.exists(cookie_file):
            try:
                with open(cookie_file, "r", encoding="utf-8") as f:
                    return _cookie_from_text(f.read().strip())
            except Exception as exc:  # noqa: BLE001
                log("Account %s cookie file error: %s" % (account.get("id"), exc))
        return "", None
    path = CONFIG.get("cookie_file")
    if not path or not os.path.exists(path):
        return "", None
    try:
        mtime = os.path.getmtime(path)
        if mtime == _cookie_cache["mtime"] and _cookie_cache["text"]:
            return _cookie_cache["text"], _cookie_cache["sapisid"]
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if content.startswith("{"):
            data = json.loads(content)
            cookie_str = data.get("cookie", "")
            sapisid = data.get("sapisid", "")
        else:
            cookie_str = content
            pairs = dict(p.split("=", 1) for p in cookie_str.split("; ") if "=" in p)
            sapisid = pairs.get("SAPISID", "")
        _cookie_cache.update(
            {"text": cookie_str, "sapisid": sapisid or None, "mtime": mtime}
        )
        return cookie_str, sapisid or None
    except Exception as exc:  # noqa: BLE001 - keep serving without cookies
        log("Cookie load error: %s" % exc)
        return _cookie_cache["text"], _cookie_cache["sapisid"]


def make_sapisidhash(sapisid):
    ts = int(time.time())
    digest = hashlib.sha1(
        ("%d %s %s" % (ts, sapisid, GEMINI_ORIGIN)).encode()
    ).hexdigest()
    return "SAPISIDHASH %d_%s" % (ts, digest)


def _account_prefix():
    auth_user = CONFIG.get("auth_user")
    if auth_user is None or str(auth_user) == "":
        return ""
    return "/u/%s" % auth_user


def _ssl_context():
    return ssl.create_default_context()


def _opener():
    """urllib opener honouring the configured proxy."""
    proxy = CONFIG.get("proxy")
    handlers = [urllib.request.HTTPSHandler(context=_ssl_context())]
    if proxy:
        handlers.insert(0, urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener(*handlers)


def _gemini_headers(extra=None):
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Origin": GEMINI_ORIGIN,
        "Referer": "%s%s/app" % (GEMINI_ORIGIN, _account_prefix()),
        "X-Same-Domain": "1",
        "User-Agent": USER_AGENT,
    }
    if _account_prefix():
        headers["X-Goog-AuthUser"] = str(CONFIG["auth_user"])
    cookie_str, sapisid = load_cookie()
    if cookie_str:
        headers["Cookie"] = cookie_str
    if sapisid:
        headers["Authorization"] = make_sapisidhash(sapisid)
    if extra:
        headers.update(extra)
    return headers


# ---------------------------------------------------------------------------
# Tool calling — OpenAI format in, structured tool_calls out
# ---------------------------------------------------------------------------

_TOOL_CALL_PATTERNS = [
    re.compile(r"```(?:tool_call|function_call)\s*\n(.*?)\n```", re.DOTALL),
    re.compile(r"(?:^|\n)function_call\s*\n(\{[^`]*?\})", re.DOTALL),
]


def _tool_choice_instruction(tool_choice, tool_defs):
    """Constraint text for the tool_choice parameter."""
    if tool_choice == "none":
        return "\n\nIMPORTANT: Do NOT call any tools. Respond with text only."
    if tool_choice == "required":
        return "\n\nIMPORTANT: You MUST call at least one tool. Do not respond with text only."
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function", {})
        name = fn.get("name", "")
        if name:
            return (
                '\n\nIMPORTANT: You MUST call the tool "%s". '
                "Do not call any other tool." % name
            )
    return ""


def _normalise_tool_defs(tools):
    """Accept OpenAI tools or Google functionDeclarations; return a uniform list."""
    defs = []
    for tool in tools or []:
        if isinstance(tool, dict) and "functionDeclarations" in tool:
            for fn in tool.get("functionDeclarations", []):
                entry = {"name": fn.get("name", ""), "description": fn.get("description", "")}
                params = fn.get("parameters") or fn.get("parametersJsonSchema")
                if params:
                    entry["parameters"] = params
                defs.append(entry)
            continue
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        defs.append({
            "name": fn.get("name", tool.get("name", "") if isinstance(tool, dict) else ""),
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {}),
        })
    return defs


def _tool_spec_block(tool_defs, tool_choice=None):
    constraint = _tool_choice_instruction(tool_choice, tool_defs)
    return (
        "# Tool Use\n\n"
        "You can call the following tools to help accomplish the task. "
        "These tools run in the user's environment and will execute when called.\n\n"
        "Call format (use this exact format):\n"
        "```tool_call\n"
        '{"name": "<tool_name>", "arguments": {<arguments>}}\n'
        "```\n\n"
        "When calling tools:\n"
        "- Output ONLY the tool_call block(s), nothing else\n"
        "- You may call several tools with several blocks (parallel calls)\n"
        "- After receiving a [Tool result for ...], use that data to answer\n\n"
        "Available tools:\n%s%s"
        % (json.dumps(tool_defs, indent=2, ensure_ascii=False), constraint)
    )


def parse_tool_calls(text):
    """Extract tool calls from model output.

    Returns (clean_text, tool_calls) where tool_calls are OpenAI-shaped
    dicts. Handles ```tool_call / ```function_call blocks, bare
    ``function_call`` lines, and a raw JSON object with name+arguments.
    """
    tool_calls = []
    clean = text
    for pattern in _TOOL_CALL_PATTERNS:
        for match in pattern.findall(clean):
            try:
                data = json.loads(match.strip())
                if "name" not in data:
                    continue
                args = data.get("arguments", data.get("args", {}))
                tool_calls.append({
                    "id": "call_%s" % uuid.uuid4().hex[:24],
                    "type": "function",
                    "function": {
                        "name": data["name"],
                        "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                    },
                })
            except (json.JSONDecodeError, KeyError, AttributeError):
                continue
        clean = pattern.sub("", clean).strip()
    if not tool_calls and clean.strip().startswith("{"):
        try:
            data = json.loads(clean.strip())
            if "name" in data and ("arguments" in data or "args" in data):
                args = data.get("arguments", data.get("args", {}))
                tool_calls.append({
                    "id": "call_%s" % uuid.uuid4().hex[:24],
                    "type": "function",
                    "function": {
                        "name": data["name"],
                        "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                    },
                })
                clean = ""
        except (json.JSONDecodeError, KeyError, AttributeError):
            pass
    return clean, tool_calls


# ---------------------------------------------------------------------------
# Message conversion — OpenAI messages -> single prompt string (+ images)
# ---------------------------------------------------------------------------

VIDEO_MAX_BYTES = 100 * 1024 * 1024  # 100 MB cap on video input

# Accepted video formats (mp4, webm, mov, mpeg/mpg, avi). Anything else
# is rejected with a clear 400 naming the format.
SUPPORTED_VIDEO_MIMES = {
    "video/mp4", "video/webm", "video/quicktime", "video/mpeg",
    "video/x-msvideo", "video/avi",
}
_VIDEO_EXTENSIONS = {
    ".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
    ".mpeg": "video/mpeg", ".mpg": "video/mpeg", ".avi": "video/x-msvideo",
}


def _video_mime_for_url(url):
    """Guess a video MIME from a remote URL's extension (None if unknown)."""
    path = urllib.parse.urlparse(url or "").path.lower()
    for ext, mime in _VIDEO_EXTENSIONS.items():
        if path.endswith(ext):
            return mime
    return None


def _is_video_url(url):
    return _video_mime_for_url(url) is not None


def _check_video_bytes(data, mime):
    """Validate video bytes + MIME. Raises ValueError with a clear
    message for unsupported formats or oversize videos."""
    if mime and mime not in SUPPORTED_VIDEO_MIMES:
        raise ValueError(
            "Unsupported video format: %s (supported: mp4, webm, mov, mpeg, avi)"
            % mime)
    if len(data) > VIDEO_MAX_BYTES:
        raise ValueError(
            "Video is too large: %d bytes (max %d MB)"
            % (len(data), VIDEO_MAX_BYTES // (1024 * 1024)))
    if not mime:
        sniffed = _detect_mime(data, fallback="")
        if sniffed not in SUPPORTED_VIDEO_MIMES:
            raise ValueError(
                "Could not determine video format (supported: mp4, webm, mov, mpeg, avi)")


def _resolve_video_mime(content_type, url, fallback):
    """Pick the video MIME for a fetched remote video: the server's
    Content-Type wins, then the URL extension, then the declared
    fallback. Raises ValueError when none identifies a supported format."""
    for candidate in (content_type, _video_mime_for_url(url), fallback):
        if candidate and candidate in SUPPORTED_VIDEO_MIMES:
            return candidate
    raise ValueError(
        "Unsupported video format: %s (supported: mp4, webm, mov, mpeg, avi)"
        % (content_type or fallback or "unknown"))


def _decode_data_url(url):
    match = re.match(r"^data:([^;,]+)?(;base64)?,(.*)$", url, re.DOTALL)
    if not match:
        return None
    mime = match.group(1) or "image/png"
    data = match.group(3)
    try:
        if match.group(2):
            return base64.b64decode(data, validate=True), mime
        return urllib.parse.unquote_to_bytes(data), mime
    except (ValueError, TypeError, binascii.Error):
        return None


# --- Generic attachments (PDF / audio / text-like files) -------------------
# PDF and audio go through the same resumable upload as image/video and
# travel as file refs. Text-like files (txt/md/csv/json/code) are decoded
# and inlined into the prompt instead: that is deterministic, works on
# every model, and does not depend on whether the web upload endpoint
# accepts a .py file this week. Text attachments are therefore capped
# much smaller than uploaded ones.
TEXT_ATTACHMENT_MAX_BYTES = 1024 * 1024  # 1 MB of text inlined per file

SUPPORTED_AUDIO_MIMES = {
    "audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav", "audio/ogg",
    "audio/mp4", "audio/x-m4a", "audio/m4a",
}
_ATTACHMENT_EXTENSIONS = {
    ".pdf": ("application/pdf", "document"),
    ".mp3": ("audio/mpeg", "audio"), ".wav": ("audio/wav", "audio"),
    ".ogg": ("audio/ogg", "audio"), ".m4a": ("audio/mp4", "audio"),
    ".txt": ("text/plain", "text"), ".md": ("text/markdown", "text"),
    ".markdown": ("text/markdown", "text"), ".csv": ("text/csv", "text"),
    ".json": ("application/json", "text"), ".log": ("text/plain", "text"),
    ".xml": ("application/xml", "text"), ".html": ("text/html", "text"),
    ".htm": ("text/html", "text"), ".yaml": ("application/yaml", "text"),
    ".yml": ("application/yaml", "text"), ".toml": ("text/plain", "text"),
    ".ini": ("text/plain", "text"), ".cfg": ("text/plain", "text"),
    ".py": ("text/x-python", "text"), ".js": ("text/javascript", "text"),
    ".ts": ("text/plain", "text"), ".jsx": ("text/plain", "text"),
    ".tsx": ("text/plain", "text"), ".java": ("text/x-java", "text"),
    ".c": ("text/plain", "text"), ".h": ("text/plain", "text"),
    ".cpp": ("text/plain", "text"), ".cs": ("text/plain", "text"),
    ".css": ("text/css", "text"), ".sh": ("text/plain", "text"),
    ".ps1": ("text/plain", "text"), ".bat": ("text/plain", "text"),
    ".sql": ("text/plain", "text"), ".rs": ("text/plain", "text"),
    ".go": ("text/plain", "text"), ".rb": ("text/plain", "text"),
    ".php": ("text/plain", "text"), ".swift": ("text/plain", "text"),
    ".kt": ("text/plain", "text"), ".r": ("text/plain", "text"),
}
_TEXT_MIMES = {"application/json", "application/xml", "application/yaml",
               "application/x-yaml", "application/javascript",
               "application/toml", "application/sql"}


def _attachment_max_bytes():
    try:
        return int(CONFIG.get("attachment_max_bytes") or 52428800)
    except (TypeError, ValueError):
        return 52428800


def _safe_filename(name, fallback="attachment"):
    """Basename only, no path separators or control characters — the
    name ends up in the prompt label and the upload, never on disk."""
    name = str(name or "").replace("\\", "/").split("/")[-1].strip()
    name = "".join(c for c in name if c.isprintable() and c not in '<>:"|?*')
    return (name or fallback)[:120]


def _classify_attachment(mime, filename):
    """(mime, kind) for a generic attachment, kind document|audio|text.

    Declared MIME wins when it is one we support; otherwise the file
    extension decides (browsers send application/octet-stream for code
    files). Raises ValueError (-> HTTP 400) for anything else.
    """
    mime = (mime or "").split(";")[0].strip().lower()
    name = (filename or "").lower()
    ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    by_ext = _ATTACHMENT_EXTENSIONS.get(ext)
    if mime == "application/pdf":
        return mime, "document"
    if mime in SUPPORTED_AUDIO_MIMES:
        return ("audio/mpeg" if mime == "audio/mp3" else mime), "audio"
    if mime.startswith("text/") or mime in _TEXT_MIMES:
        return mime, "text"
    if by_ext:
        return by_ext
    raise ValueError(
        "Unsupported attachment type: %s%s (supported: PDF, mp3/wav/ogg/m4a "
        "audio, and text-like files such as txt/md/csv/json/code)"
        % (mime or "unknown", (" (%s)" % filename) if filename else ""))


def _check_attachment_bytes(data, mime, kind, filename=""):
    if kind == "text":
        if len(data) > TEXT_ATTACHMENT_MAX_BYTES:
            raise ValueError(
                "Text attachment %s is too large: %d bytes (max %d MB inlined)"
                % (filename or "", len(data), TEXT_ATTACHMENT_MAX_BYTES // (1024 * 1024)))
        if b"\x00" in data:
            raise ValueError("Text attachment %s looks binary, not text" % (filename or ""))
        return
    limit = _attachment_max_bytes()
    if len(data) > limit:
        raise ValueError(
            "Attachment %s is too large: %d bytes (max %d MB)"
            % (filename or "", len(data), limit // (1024 * 1024)))
    if kind == "document" and not data.startswith(b"%PDF"):
        raise ValueError("Attachment %s is declared as PDF but is not a PDF file"
                         % (filename or ""))


def _inline_text_attachment(data, filename):
    text = data.decode("utf-8", "replace")
    name = _safe_filename(filename, "file.txt")
    return ("[Attached file: %s]\n--- begin %s ---\n%s\n--- end %s ---"
            % (name, name, text, name))


def _attachment_from_part(part):
    """Extract a generic attachment part, or None when the part is not one.

    Accepted shapes (OpenAI chat / Responses / Anthropic-ish):
      {"type":"file","file":{"filename":..,"file_data":"data:..;base64,.."}}
      {"type":"input_file","filename":..,"file_data":..} or {"file_url":..}
      {"type":"document","source":{"type":"base64","media_type":..,"data":..}}
      {"type":"document","source":{"type":"url","url":..}}
      {"type":"file_url","file_url":{"url":..},"filename":..}
      {"type":"input_audio","input_audio":{"data":"<base64>","format":"mp3"}}
      {"type":"audio"|"audio_url", ...}   {"type":"attachment", ...}

    Returns (data, mime, kind, filename); data is bytes or ("url:"+url).
    Text-like files are returned with kind "text" and inlined by the
    prompt builder. Raises ValueError for unsupported/oversize files.
    """
    ptype = part.get("type")
    if ptype not in ("file", "input_file", "document", "file_url",
                     "input_audio", "audio", "audio_url", "attachment"):
        return None
    inner = {}
    for key in ("file", "input_file", "input_audio", "audio", "document",
                "attachment", "source"):
        if isinstance(part.get(key), dict):
            inner.update(part[key])
    source = part.get("source") if isinstance(part.get("source"), dict) else {}
    filename = _safe_filename(
        part.get("filename") or part.get("name") or inner.get("filename")
        or inner.get("name") or "", "")
    mime = (part.get("mime_type") or part.get("media_type") or part.get("mimeType")
            or inner.get("mime_type") or inner.get("media_type")
            or inner.get("mimeType") or "")
    fmt = (inner.get("format") or part.get("format") or "").lower()
    if fmt and not mime:
        mime = {"mp3": "audio/mpeg", "wav": "audio/wav", "ogg": "audio/ogg",
                "m4a": "audio/mp4"}.get(fmt, "")
        if not filename:
            filename = "audio." + fmt
    url = (part.get("file_url") or part.get("url") or inner.get("file_url")
           or inner.get("url") or source.get("url"))
    if isinstance(url, dict):
        filename = filename or _safe_filename(url.get("filename") or "", "")
        url = url.get("url")
    raw = (part.get("file_data") or part.get("data") or part.get("base64")
           or inner.get("file_data") or inner.get("data") or inner.get("base64"))
    if isinstance(raw, str) and raw.startswith("data:"):
        decoded = _decode_data_url(raw)
        if not decoded:
            raise ValueError("Attachment %s has an invalid data URL" % (filename or ""))
        data, data_mime = decoded
        mime = mime or data_mime
        mime, kind = _classify_attachment(mime, filename)
        _check_attachment_bytes(data, mime, kind, filename)
        return data, mime, kind, filename
    if isinstance(raw, str) and raw:
        try:
            data = base64.b64decode(raw, validate=True)
        except (ValueError, TypeError, binascii.Error):
            raise ValueError("Attachment %s is not valid base64" % (filename or ""))
        mime, kind = _classify_attachment(mime, filename)
        _check_attachment_bytes(data, mime, kind, filename)
        return data, mime, kind, filename
    if isinstance(url, str) and url:
        if url.startswith("data:"):
            return _attachment_from_part(dict(part, file_data=url, file_url=None,
                                              url=None, source={}))
        if not filename:
            filename = _safe_filename(
                urllib.parse.urlparse(url).path.rsplit("/", 1)[-1], "")
        mime, kind = _classify_attachment(mime, filename)
        return "url:" + url, mime, kind, filename
    raise ValueError("Attachment part of type %r needs file_data/data or a URL" % ptype)



def _media_from_part(part):
    """Extract one media item from a chat message part.

    Accepts image parts (image_url / input_image / image) and video
    parts (video_url / input_video / video), as remote URLs or base64
    data URLs. Returns (data, mime, kind) where kind is "image" or
    "video" and data is bytes or ("url:" + url) for remote URLs.
    Raises ValueError for unsupported video formats and oversize videos
    (surfaces as HTTP 400).
    """
    attachment = _attachment_from_part(part)
    if attachment is not None:
        return attachment
    ptype = part.get("type")
    if ptype in ("image_url", "video_url"):
        kind = "video" if ptype == "video_url" else "image"
        key = ptype
        url_obj = part.get(key, {})
        url = url_obj.get("url") if isinstance(url_obj, dict) else url_obj
        if isinstance(url, str) and url.startswith("data:"):
            decoded = _decode_data_url(url)
            if not decoded:
                return None
            data, mime = decoded
            if kind == "video":
                _check_video_bytes(data, mime)
            return data, mime, kind
        if isinstance(url, str) and url:
            if kind == "video":
                return "url:" + url, _video_mime_for_url(url) or "", kind
            return "url:" + url, "image/png", kind
        return None
    if ptype in ("input_image", "image", "input_video", "video"):
        kind = "video" if "video" in ptype else "image"
        url = part.get("image_url") or part.get("video_url") or part.get("url")
        if isinstance(url, dict):
            url = url.get("url")
        if isinstance(url, str) and url:
            if url.startswith("data:"):
                decoded = _decode_data_url(url)
                if not decoded:
                    return None
                data, mime = decoded
                if kind == "video":
                    _check_video_bytes(data, mime)
                return data, mime, kind
            if kind == "video":
                return "url:" + url, _video_mime_for_url(url) or "", kind
            return "url:" + url, "image/png", kind
        data = part.get("data") or part.get("base64")
        if isinstance(data, str):
            mime = part.get("mime_type") or part.get("media_type") or (
                "video/mp4" if kind == "video" else "image/png")
            if data.startswith("data:"):
                decoded = _decode_data_url(data)
                if not decoded:
                    return None
                data, mime = decoded
            else:
                try:
                    data = base64.b64decode(data, validate=True)
                except (ValueError, TypeError, binascii.Error):
                    return None
            if kind == "video":
                _check_video_bytes(data, mime)
            return data, mime, kind
    return None


def _image_from_part(part):
    """Backwards-compatible alias: returns (data, mime) for image parts."""
    media = _media_from_part(part)
    if media is None or media[2] != "image":
        return None
    return media[0], media[1]


def messages_to_prompt(messages, tools=None, tool_choice=None):
    """Convert OpenAI chat messages to (prompt, media).

    media: list of (data, mime, kind) tuples, kind "image" or "video";
    data is bytes, or ("url:" + url) for remote URLs. Every registry
    model accepts image and video input — there is no per-model media
    restriction.
    """
    parts = []
    media = []
    tool_defs = _normalise_tool_defs(tools) if tools else []
    if tool_defs and tool_choice != "none":
        parts.append(_tool_spec_block(tool_defs, tool_choice))

    for msg in messages or []:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if isinstance(content, list):
            text_bits = []
            for chunk in content:
                ctype = chunk.get("type")
                if ctype in ("text", "input_text"):
                    text_bits.append(chunk.get("text", ""))
                else:
                    item = _media_from_part(chunk)
                    if item:
                        data, mime, kind = item[0], item[1], item[2]
                        filename = item[3] if len(item) > 3 else ""
                        if kind == "text":
                            # Inlined into the prompt (remote text is
                            # fetched here, SSRF-guarded and capped).
                            if isinstance(data, str) and data.startswith("url:"):
                                raw, _ct = _fetch_url_bytes(
                                    data[4:], max_bytes=TEXT_ATTACHMENT_MAX_BYTES)
                                if not raw:
                                    raise ValueError(
                                        "Could not fetch text attachment: %s"
                                        % (filename or data[4:]))
                                _check_attachment_bytes(raw, mime, kind, filename)
                                data = raw
                            text_bits.append(_inline_text_attachment(data, filename))
                        else:
                            media.append(item)
                            label = {"video": "Video", "audio": "Audio",
                                     "document": "Document"}.get(kind, "Image")
                            text_bits.append(
                                "[%s attached%s]" % (label,
                                                     (": " + filename) if filename else ""))
            content = " ".join(text_bits)

        if role == "system":
            parts.append("[System instruction]: %s" % content)
        elif role == "assistant":
            if msg.get("tool_calls"):
                calls = []
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    calls.append(
                        '```tool_call\n{"name": "%s", "arguments": %s}\n```'
                        % (fn.get("name"), fn.get("arguments", "{}"))
                    )
                parts.append("[Assistant]: %s\n%s" % (content or "", "\n".join(calls)))
            else:
                parts.append("[Assistant]: %s" % content)
        elif role == "tool":
            parts.append(
                "[Tool result for %s]: %s" % (msg.get("name", ""), content)
            )
        else:
            parts.append(content if content else "")

    prompt = "\n\n".join(p for p in parts if p)
    return prompt, media


def google_contents_to_prompt(req):
    """Convert a Google-native generateContent request to (prompt, media)."""
    parts = []
    media = []
    tool_config = req.get("toolConfig", {})
    fc = tool_config.get("functionCallingConfig", {})
    fc_mode = fc.get("mode", "AUTO")

    tool_defs = _normalise_tool_defs(req.get("tools")) if req.get("tools") else []
    sys_inst = req.get("systemInstruction")
    if sys_inst:
        sys_text = " ".join(
            p.get("text", "") for p in sys_inst.get("parts", []) if p.get("text")
        )
        if sys_text:
            block = sys_text
            if tool_defs and fc_mode != "NONE":
                block += "\n\n" + _tool_spec_block(tool_defs)
                if fc_mode == "ANY":
                    allowed = fc.get("allowedFunctionNames", [])
                    if allowed:
                        block += "\n\nIMPORTANT: You MUST call one of: %s." % ", ".join('"%s"' % n for n in allowed)
                    else:
                        block += "\n\nIMPORTANT: You MUST call at least one tool."
            parts.append(block)
    elif tool_defs and fc_mode != "NONE":
        parts.append(_tool_spec_block(tool_defs))

    for content in req.get("contents", []):
        role = content.get("role", "user")
        bits = []
        for p in content.get("parts", []):
            if p.get("text"):
                bits.append(p["text"])
            elif p.get("inlineData"):
                data = p["inlineData"]
                try:
                    raw = base64.b64decode(data["data"], validate=True)
                except (KeyError, ValueError, TypeError, binascii.Error):
                    continue
                mime = data.get("mimeType", "image/png")
                if mime.startswith("video/"):
                    _check_video_bytes(raw, mime)  # ValueError propagates -> 400
                    media.append((raw, mime, "video"))
                    bits.append("[Video attached]")
                elif mime.startswith("image/"):
                    media.append((raw, mime, "image"))
                    bits.append("[Image attached]")
                else:
                    filename = _safe_filename(data.get("displayName") or "", "")
                    mime, kind = _classify_attachment(mime, filename)
                    _check_attachment_bytes(raw, mime, kind, filename)
                    if kind == "text":
                        bits.append(_inline_text_attachment(raw, filename))
                    else:
                        media.append((raw, mime, kind, filename))
                        bits.append("[%s attached%s]" % (
                            "Audio" if kind == "audio" else "Document",
                            (": " + filename) if filename else ""))
            elif p.get("fileData"):
                fd = p["fileData"]
                uri = fd.get("fileUri") or ""
                filename = _safe_filename(
                    fd.get("displayName")
                    or urllib.parse.urlparse(uri).path.rsplit("/", 1)[-1], "")
                mime, kind = _classify_attachment(fd.get("mimeType") or "", filename)
                if kind == "text":
                    raw, _ct = _fetch_url_bytes(uri, max_bytes=TEXT_ATTACHMENT_MAX_BYTES)
                    if not raw:
                        raise ValueError("Could not fetch text attachment: %s" % uri)
                    _check_attachment_bytes(raw, mime, kind, filename)
                    bits.append(_inline_text_attachment(raw, filename))
                else:
                    media.append(("url:" + uri, mime, kind, filename))
                    bits.append("[%s attached%s]" % (
                        "Audio" if kind == "audio" else "Document",
                        (": " + filename) if filename else ""))
            elif p.get("functionCall"):
                call = p["functionCall"]
                bits.append(
                    '```tool_call\n%s\n```' % json.dumps(
                        {"name": call["name"], "arguments": call.get("args", {})},
                        ensure_ascii=False,
                    )
                )
            elif p.get("functionResponse"):
                fr = p["functionResponse"]
                bits.append(
                    "[Tool result for %s]: %s"
                    % (fr.get("name", ""), json.dumps(fr.get("response", {}), ensure_ascii=False))
                )
        text = "\n".join(bits)
        parts.append("[Assistant]: %s" % text if role == "model" else text)

    return "\n\n".join(p for p in parts if p), media


# ---------------------------------------------------------------------------
# Gemini Web StreamGenerate protocol
# ---------------------------------------------------------------------------

def _stream_url():
    reqid = int(time.time()) % 1000000
    return (
        "%s%s/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate"
        "?bl=%s&hl=en&_reqid=%d&rt=c"
        % (GEMINI_ORIGIN, _account_prefix(), CONFIG["gemini_bl"], reqid)
    )


def _build_payload(prompt, mode_id, think_mode, file_refs=None, extra_fields=None):
    """Build the form-encoded StreamGenerate request body.

    `inner` mirrors the Gemini Web frontend request: index 0 holds the
    prompt (plus uploaded file refs), 17 the thinking depth, 59 a request
    UUID, 79 the model category, 41/45 the chat-persistence flags.
    """
    inner = [None] * 102
    if file_refs:
        refs = [[None, None, ref] for ref in file_refs]
        inner[0] = [prompt, 0, None, refs, None, None, 0]
    else:
        inner[0] = [prompt, 0, None, None, None, None, 0]
    inner[1] = ["en"]
    inner[2] = ["", "", "", None, None, None, None, None, None, ""]
    inner[6] = [0]
    inner[7] = 1
    inner[10] = 1
    inner[11] = 0
    inner[17] = [[think_mode]]
    inner[18] = 0
    inner[27] = 1
    inner[30] = [4]
    if CONFIG.get("temporary_chats", False):
        inner[41] = [1]
        inner[45] = 1
    else:
        inner[41] = [2]
    inner[53] = 0
    inner[59] = str(uuid.uuid4())
    inner[61] = []
    inner[68] = 1
    inner[79] = mode_id
    if extra_fields:
        for key, value in extra_fields.items():
            inner[key] = value
    params = {"f.req": json.dumps([None, json.dumps(inner)])}
    if CONFIG.get("xsrf_token"):
        params["at"] = CONFIG["xsrf_token"]
    return urllib.parse.urlencode(params)


def _clean_text(text, strip=True):
    text = re.sub(
        r"```(?:python|javascript|text)\?code_(?:reference|stdout)&code_event_index=\d+\n.*?```\n?",
        "", text, flags=re.DOTALL,
    )
    text = re.sub(r"http://googleusercontent\.com/card_content/\d+\n?", "", text)
    return text.strip() if strip else text


def _texts_from_line(line):
    """Extract candidate text strings from one ``wrb.fr`` response line."""
    if '"wrb.fr"' not in line or len(line) < 200:
        return []
    try:
        outer = json.loads(line)
        inner_raw = outer[0][2]
        if not inner_raw or len(inner_raw) < 50:
            return []
        inner = json.loads(inner_raw)
        if not (isinstance(inner, list) and len(inner) > 4 and inner[4]):
            return []
        texts = []
        for part in inner[4]:
            if isinstance(part, list) and len(part) > 1 and isinstance(part[1], list):
                for item in part[1]:
                    if isinstance(item, str) and item:
                        texts.append(item)
        return texts
    except (json.JSONDecodeError, IndexError, TypeError):
        return []


def _check_bard_error(raw):
    match = re.search(r"BardErrorInfo\s*\[(\d+)\]", raw)
    if match:
        raise RuntimeError(
            "Gemini upstream rejected request: BardErrorInfo [%s]" % match.group(1)
        )


def extract_response_text(raw):
    """Parse a complete StreamGenerate body into the final reply text."""
    _check_bard_error(raw)
    best = ""
    for line in raw.split("\n"):
        for text in _texts_from_line(line):
            if len(text) > len(best):
                best = text
    return _clean_text(best)


def _post_stream(body, timeout):
    """POST to StreamGenerate and return the raw response object."""
    url = _stream_url()
    headers = _gemini_headers()
    req = urllib.request.Request(url, data=body.encode(), headers=headers, method="POST")
    return _opener().open(req, timeout=timeout)


def generate(prompt, mode_id, think_mode, file_refs=None, extra_fields=None):
    """Non-streaming generation with retries."""
    body = _build_payload(prompt, mode_id, think_mode, file_refs, extra_fields)
    last_err = None
    for attempt in range(CONFIG["retry_attempts"]):
        try:
            resp = _post_stream(body, CONFIG["request_timeout_sec"])
            raw = resp.read().decode("utf-8", errors="replace")
            return extract_response_text(raw)
        except Exception as exc:  # noqa: BLE001 - retry then surface
            last_err = exc
            if attempt < CONFIG["retry_attempts"] - 1:
                log("Retry %d/%d: %s" % (attempt + 1, CONFIG["retry_attempts"], exc))
                time.sleep(CONFIG["retry_delay_sec"])
    raise last_err


def generate_stream(prompt, mode_id, think_mode, file_refs=None, extra_fields=None):
    """Streaming generation. Yields text deltas as they arrive.

    The web endpoint re-sends the growing full text on each line, so deltas
    are computed against the longest text seen so far. Retries resume from
    the already-emitted prefix and raise if the stream content changes.
    """
    body = _build_payload(prompt, mode_id, think_mode, file_refs, extra_fields)
    last_err = None
    emitted = ""
    for attempt in range(CONFIG["retry_attempts"]):
        try:
            resp = _post_stream(body, CONFIG["request_timeout_sec"])
            buf = ""
            while True:
                chunk = resp.read(8192)
                if not chunk:
                    break
                buf += chunk.decode("utf-8", errors="replace")
                if "BardErrorInfo" in buf:
                    _check_bard_error(buf)
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    for text in _texts_from_line(line):
                        if text == emitted or emitted.startswith(text):
                            continue
                        if not text.startswith(emitted):
                            raise RuntimeError("Gemini stream content changed during retry")
                        delta = _clean_text(text[len(emitted):], strip=False)
                        emitted = text
                        if delta:
                            yield delta
            return
        except Exception as exc:  # noqa: BLE001 - retry then surface
            last_err = exc
            if attempt < CONFIG["retry_attempts"] - 1:
                log("Stream retry %d/%d: %s" % (attempt + 1, CONFIG["retry_attempts"], exc))
                time.sleep(CONFIG["retry_delay_sec"])
    raise last_err


# ---------------------------------------------------------------------------
# Multimodal — resumable image upload to Gemini Web
# ---------------------------------------------------------------------------

_page_tokens = {"tokens": {}, "ts": 0}


def _detect_mime(data, fallback="image/png"):
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"RIFF") and data[8:12] == b"AVI ":
        return "video/x-msvideo"
    if data.startswith(b"BM"):
        return "image/bmp"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "video/quicktime" if data[8:12] == b"qt  " else "video/mp4"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    if data.startswith((b"\x00\x00\x01\xba", b"\x00\x00\x01\xb3")):
        return "video/mpeg"
    return fallback


def _page_tokens():
    """Scrape WIZ_global_data tokens from the Gemini app page (cached 10 min)."""
    now = time.time()
    if now - _page_tokens["ts"] < 600 and _page_tokens["tokens"]:
        return _page_tokens["tokens"]
    tokens = {}
    try:
        cookie_str, sapisid = load_cookie()
        headers = {"User-Agent": USER_AGENT}
        if cookie_str:
            headers["Cookie"] = cookie_str
        if sapisid:
            headers["Authorization"] = make_sapisidhash(sapisid)
        req = urllib.request.Request(
            "%s%s/app" % (GEMINI_ORIGIN, _account_prefix()), headers=headers
        )
        resp = _opener().open(req, timeout=30)
        html = resp.read().decode("utf-8", errors="replace")
        for key, pattern in (
            ("push_id", r'"qKIAYe":"([^"]+)"'),
            ("pctx", r'"Ylro7b":"([^"]+)"'),
            ("at", r'"thykhd":"([^"]+)"'),
        ):
            match = re.search(pattern, html)
            if match:
                tokens[key] = match.group(1)
    except Exception as exc:  # noqa: BLE001 - uploads fall back to defaults
        log("Page token fetch failed: %s" % exc)
    _page_tokens.update({"tokens": tokens, "ts": now})
    return tokens


def _fetch_url_bytes(url, max_bytes=None):
    """Fetch a remote media URL with the SSRF guard.

    Returns (bytes, content_type). Raises ValueError for SSRF-guard
    rejections and for bodies over max_bytes; returns (b"", "") when
    the fetch itself fails, so the caller can degrade gracefully.
    """
    _assert_public_url(url)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with _opener().open(req, timeout=120) as resp:
            content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            limit = max_bytes if max_bytes else 256 * 1024 * 1024
            chunks, total = [], 0
            while True:
                chunk = resp.read(min(1024 * 1024, limit - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise ValueError(
                        "Remote media is too large (%d bytes > %d max)"
                        % (total, limit))
                chunks.append(chunk)
            return b"".join(chunks), content_type
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        log("Remote media fetch failed: %s" % exc)
        return b"", ""


def _fetch_image_bytes(url):
    return _fetch_url_bytes(url)[0]


def _assert_public_url(url):
    """SSRF guard: reject non-http(s) URLs and hosts resolving to a
    non-public IP (private, loopback, link-local, reserved, multicast,
    unspecified). Raises ValueError with a clear message.

    Shared by server-side image fetches and the web-fetch skill.
    """
    parsed = urllib.parse.urlparse(url or "")
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("URL must be a public http(s) URL: %s" % (url or ""))
    try:
        infos = socket.getaddrinfo(parsed.hostname, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise ValueError("URL host does not resolve: %s" % parsed.hostname)
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            raise ValueError("URL host resolves to an invalid IP: %s" % parsed.hostname)
        if ip.version == 6 and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_multicast or ip.is_reserved or ip.is_unspecified):
            raise ValueError(
                "URL must resolve to a public IP address (SSRF guard): %s"
                % parsed.hostname)
    return url


def upload_media(media_bytes, filename="media", mime_type=None):
    """Upload an image or video via Gemini Web's resumable upload.

    The upload protocol is media-agnostic (the MIME travels in the
    X-Goog-Upload-Header-Content-Type header), so video uses the same
    path as images. Returns a file ref.
    """
    mime_type = mime_type or _detect_mime(media_bytes)
    tokens = _page_tokens()
    push_id = tokens.get("push_id", "feeds/mcudyrk2a4khkz")
    pctx = tokens.get("pctx", "CgcSBWjK7pYx")
    cookie_str, sapisid = load_cookie()

    start_headers = {
        "Push-ID": push_id,
        "X-Tenant-Id": "bard-storage",
        "X-Client-Pctx": pctx,
        "X-Goog-Upload-Header-Content-Length": str(len(media_bytes)),
        "X-Goog-Upload-Header-Content-Type": mime_type,
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
        "User-Agent": USER_AGENT,
    }
    if cookie_str:
        start_headers["Cookie"] = cookie_str
    if sapisid:
        start_headers["Authorization"] = make_sapisidhash(sapisid)

    req = urllib.request.Request(
        "https://content-push.googleapis.com/upload/",
        data=b"", headers=start_headers, method="POST",
    )
    resp = _opener().open(req, timeout=30)
    upload_url = resp.headers.get("X-Goog-Upload-URL") or resp.headers.get("x-goog-upload-url")
    if not upload_url:
        raise RuntimeError("No upload URL returned by Gemini upload endpoint")

    upload_headers = {
        "X-Goog-Upload-Command": "upload, finalize",
        "X-Goog-Upload-Offset": "0",
        "Content-Type": "application/octet-stream",
        "User-Agent": USER_AGENT,
    }
    req2 = urllib.request.Request(
        upload_url, data=media_bytes, headers=upload_headers, method="POST"
    )
    resp2 = _opener().open(req2, timeout=300)
    file_ref = resp2.read().decode("utf-8", errors="replace").strip()
    if not file_ref or not file_ref.startswith("/"):
        raise RuntimeError("Invalid file reference from upload: %s" % file_ref[:100])
    return file_ref


# Backwards-compatible name: the upload path was image-only.
upload_image = upload_media


def _media_tuple(item):
    """Normalise a media item to (data, mime, kind), tolerating the
    older 2-tuple (data, mime) shape."""
    if len(item) == 4:
        return item
    if len(item) == 3:
        return item[0], item[1], item[2], ""
    data, mime = item
    kind = "video" if (mime or "").startswith("video/") else "image"
    return data, mime, kind, ""


def _upload_media(media):
    """Upload prompt media (images + videos); returns file refs.

    Remote URLs are fetched server-side through the SSRF guard (video
    fetches are capped at VIDEO_MAX_BYTES and format-checked); base64
    media goes straight to the resumable upload. Upload failures for
    individual items degrade gracefully, but SSRF-guard, format and
    size failures raise ValueError so they surface as HTTP 400.
    """
    refs = []
    for item in media:
        data, mime, kind, filename = _media_tuple(item)
        try:
            if isinstance(data, str) and data.startswith("url:"):
                url = data[4:]
                if kind == "video":
                    raw, content_type = _fetch_url_bytes(url, max_bytes=VIDEO_MAX_BYTES)
                    if not raw:
                        continue
                    mime = _resolve_video_mime(content_type, url, mime)
                    _check_video_bytes(raw, mime)
                    refs.append(upload_media(raw, mime_type=mime))
                elif kind in ("document", "audio"):
                    raw, content_type = _fetch_url_bytes(
                        url, max_bytes=_attachment_max_bytes())
                    if not raw:
                        raise ValueError("Could not fetch attachment: %s"
                                         % (filename or url))
                    # A specific Content-Type wins; octet-stream keeps
                    # the declared/extension type the client asked for.
                    if content_type and content_type != "application/octet-stream":
                        mime, kind = _classify_attachment(content_type, filename)
                    _check_attachment_bytes(raw, mime, kind, filename)
                    refs.append(upload_media(raw, filename=filename or "attachment",
                                             mime_type=mime))
                else:
                    raw = _fetch_image_bytes(url)
                    if not raw:
                        continue
                    refs.append(upload_media(raw, mime_type=mime))
            else:
                if kind == "video":
                    _check_video_bytes(data, mime)
                elif kind in ("document", "audio"):
                    _check_attachment_bytes(data, mime, kind, filename)
                refs.append(upload_media(data, filename=filename or "media",
                                         mime_type=mime))
        except ValueError:
            # SSRF guard / format / size failures surface as a 400 to
            # the client instead of silently dropping the media.
            raise
        except Exception as exc:  # noqa: BLE001
            log("Media upload failed, continuing without it: %s" % exc)
    return refs


# Backwards-compatible name.
_upload_images = _upload_media


# ---------------------------------------------------------------------------
# Chat completion core — shared by /v1/chat/completions and /v1/responses
# ---------------------------------------------------------------------------

def _check_context(prompt, model_cfg):
    """Full-context support: never truncate; fail fast with a clear error
    if the estimated prompt size exceeds the model's context window."""
    tokens = estimate_tokens(prompt)
    limit = model_cfg["context_window"]
    if tokens > limit:
        raise ValueError(
            "Prompt is about %d tokens, exceeding this model's %d-token "
            "context window. Shorten the prompt or split it across requests."
            % (tokens, limit)
        )
    return tokens


def _run_chat(model_name, messages, tools=None, tool_choice=None,
              stream=False, max_tokens=None):
    """Run one chat turn. Returns (text, tool_calls, prompt_tokens).

    Leases a healthy account from the pool for the upstream call and
    records the outcome (success/failure, tokens) on that account. On
    failure it fails over to the next healthy account (up to 3 attempts).
    If tools are required but the model returns no tool call, one retry is
    made with a stronger instruction before giving up.
    """
    name, cfg, err = resolve_model(model_name)
    if err:
        raise ValueError(err)
    prompt, media = messages_to_prompt(messages, tools, tool_choice)
    prompt_tokens = _check_context(prompt, cfg)
    _ctx_set(model=name)
    # Media is uploaded inside each attempt, after the account lease:
    # upload file refs belong to the account whose cookies uploaded
    # them, so uploading before leasing (or reusing refs across a
    # failover) would hand Gemini another account's files.

    def _once(file_refs=None, instruction_suffix=""):
        use_prompt = prompt + instruction_suffix if instruction_suffix else prompt
        if stream:
            return "".join(
                generate_stream(use_prompt, cfg["mode"], cfg["think"], file_refs, cfg.get("extra"))
            )
        return generate(use_prompt, cfg["mode"], cfg["think"], file_refs, cfg.get("extra"))

    last_err = None
    text = None
    for _attempt in range(3):
        # Acquire a concurrency slot (waits briefly when every healthy
        # account is busy, then raises a clear 503 GatewayError). The
        # slot is released in `finally`, so errors can never leak it.
        account = _acquire_account()
        _ctx_set(account=account, account_id=(account or {}).get("id") or "default")
        try:
            text = _once(_upload_media(media) if media else None)
            _note_account_result(account, True, tokens=estimate_tokens(text))
            break
        except (ValueError, GatewayError):
            raise  # client errors (SSRF, bad attachment) are not failover
        except Exception as exc:  # noqa: BLE001 - failover to next account
            last_err = exc
            _note_account_result(account, False, error=str(exc))
            if not load_accounts():
                break  # single-account (legacy) mode: nothing to fail over to
            log("Upstream failed on account %s, failing over: %s"
                % ((account or {}).get("id"), exc))
        finally:
            _release_account(account)
    if text is None:
        raise last_err
    clean, calls = parse_tool_calls(text)
    if not calls and tools and tool_choice not in (None, "none", "auto"):
        # tool_choice asked for a call but none came back: one firm retry.
        retry_account = _acquire_account()
        _ctx_set(account=retry_account,
                 account_id=(retry_account or {}).get("id") or "default")
        try:
            text = _once(
                _upload_media(media) if media else None,
                "\n\nYou MUST output a tool_call block now. Do not respond with text only."
            )
        finally:
            _release_account(retry_account)
        clean, calls = parse_tool_calls(text)
    return clean, calls, prompt_tokens, name, cfg


# ---------------------------------------------------------------------------
# Skills system — the model using the gateway can use skills, like an
# agent harness. A skill is a folder under skills/ next to this file,
# containing SKILL.md with YAML-ish frontmatter (name, description,
# optional parameters JSON schema) and markdown instructions as the body.
# SKILL.md is instructions text only — code from a skill file is never
# executed. Built-in skills (web-fetch, delegate) are always available.
# ---------------------------------------------------------------------------

_SKILL_NAME_RE = re.compile(r"^[a-z0-9_-]+$")
_SKILL_DEFAULT_PARAMS = {
    "type": "object",
    "properties": {"input": {"type": "string", "description": "Input for the skill"}},
    "required": ["input"],
}

SKILLS = {}
_skills_lock = threading.Lock()

_BUILTIN_SKILLS = {
    "web-fetch": {
        "description": "Fetch a public URL server-side and return its text (SSRF-guarded).",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Public http(s) URL to fetch"},
                "input": {"type": "string", "description": "Public http(s) URL to fetch"},
            },
            "required": [],
        },
        "instructions": "Fetch the given public URL and return its text.",
    },
    "delegate": {
        "description": "Run subtasks as parallel focused subagents and combine their results.",
        "parameters": {
            "type": "object",
            "properties": {
                "subtasks": {"type": "array", "description": "List of {task, model} subtasks"},
                "input": {"type": "string", "description": "JSON list of {task, model} subtasks"},
            },
            "required": [],
        },
        "instructions": "Run each subtask as a focused subagent and combine the results.",
    },
}


def _skills_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills")


def _parse_skill_file(path):
    """Parse one SKILL.md. Returns a skill dict, or None when invalid."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except OSError as exc:
        log("Skill file unreadable %s: %s" % (path, exc))
        return None
    return _parse_skill_text(text, path)


def _parse_skill_text(text, path=None):
    """Parse SKILL.md content (shared by the loader and the editor)."""
    lines = (text or "").splitlines()
    if not lines or lines[0].strip() != "---":
        log("Skill file %s has no leading frontmatter, ignoring" % path)
        return None
    front, body_start = {}, None
    for i, line in enumerate(lines[1:], 1):
        if line.strip() == "---":
            body_start = i + 1
            break
        if ":" in line:
            key, value = line.split(":", 1)
            front[key.strip()] = value.strip()
    if body_start is None:
        log("Skill file %s has unterminated frontmatter, ignoring" % path)
        return None
    name = front.get("name", "")
    description = front.get("description", "")
    if not name or not _SKILL_NAME_RE.match(name):
        log("Skill file %s has invalid/missing name %r, ignoring" % (path, name))
        return None
    if not description:
        log("Skill file %s has no description, ignoring" % path)
        return None
    params = _SKILL_DEFAULT_PARAMS
    if front.get("parameters"):
        try:
            params = json.loads(front["parameters"])
            if not isinstance(params, dict) or params.get("type") != "object":
                raise ValueError("parameters must be a JSON object schema")
        except (ValueError, json.JSONDecodeError) as exc:
            log("Skill %s has invalid parameters, using default: %s" % (name, exc))
            params = _SKILL_DEFAULT_PARAMS
    return {
        "name": name,
        "description": description,
        "parameters": params,
        "instructions": "\n".join(lines[body_start:]).strip(),
        "path": path,
        "enabled": True,
    }


def load_skills(skills_dir=None):
    """(Re)load skills from skills/ into the registry.

    Built-ins are always present. Folders without a valid SKILL.md are
    ignored with a warning, never a crash. Skill files that escape the
    skills dir (e.g. via a symlink) are rejected. Enabled flags survive
    a reload. Returns the registry dict.
    """
    base = os.path.abspath(skills_dir or _skills_dir())
    registry = {}
    for name, builtin in _BUILTIN_SKILLS.items():
        registry[name] = dict(builtin, name=name, path=None, enabled=True)
    if os.path.isdir(base):
        base_real = os.path.realpath(base)
        for entry in sorted(os.listdir(base)):
            folder = os.path.join(base, entry)
            if not os.path.isdir(folder):
                continue
            skill_file = os.path.join(folder, "SKILL.md")
            if not os.path.isfile(skill_file):
                log("Skill folder %s has no SKILL.md, ignoring" % entry)
                continue
            real = os.path.realpath(skill_file)
            if os.path.commonpath([real, base_real]) != base_real:
                log("Skill file %s escapes the skills dir, ignoring" % skill_file)
                continue
            skill = _parse_skill_file(skill_file)
            if skill is None:
                continue
            if skill["name"] in registry and registry[skill["name"]].get("path") is None:
                # A SKILL.md for a built-in overrides its description /
                # parameters / instructions but keeps built-in execution.
                registry[skill["name"]].update({
                    "description": skill["description"],
                    "parameters": skill["parameters"],
                    "instructions": skill["instructions"],
                    "path": skill["path"],
                })
            else:
                registry[skill["name"]] = skill
    with _skills_lock:
        for name, old in SKILLS.items():
            if name in registry:
                registry[name]["enabled"] = bool(old.get("enabled", True))
        SKILLS.clear()
        SKILLS.update(registry)
    return SKILLS


def list_skills():
    with _skills_lock:
        return [{"name": s["name"], "description": s["description"],
                 "enabled": bool(s.get("enabled", True))}
                for s in sorted(SKILLS.values(), key=lambda s: s["name"])]


def _enabled_skills():
    with _skills_lock:
        return {n: s for n, s in SKILLS.items() if s.get("enabled", True)}


def _skills_request_active(tools, skills_opt=None):
    """True when skills should be injected for this chat request:
    skills not opted out, globally enabled, the request already carries
    tools, and at least one skill is enabled."""
    if skills_opt is False:
        return False
    if not CONFIG.get("skills_enabled", True):
        return False
    if not tools:
        return False
    return bool(_enabled_skills())


def _merge_skill_tools(tools):
    """Client tools + enabled skills as function tools (a client tool
    wins on name collision)."""
    merged = list(tools or [])
    names = set()
    for tool in merged:
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        names.add(fn.get("name", ""))
    for skill in _enabled_skills().values():
        if skill["name"] in names:
            continue
        merged.append({"type": "function", "function": {
            "name": skill["name"],
            "description": skill["description"],
            "parameters": skill["parameters"],
        }})
    return merged


def _skill_args(tool_call):
    """Parse a skill tool call's arguments into a dict."""
    raw = (tool_call.get("function") or {}).get("arguments") or ""
    try:
        args = json.loads(raw) if raw else {}
    except (ValueError, TypeError):
        return {"input": raw}
    if isinstance(args, str):
        return {"input": args}
    if not isinstance(args, dict):
        return {"input": json.dumps(args, ensure_ascii=False)}
    return args


def _skill_input(args):
    if isinstance(args, str):
        return args
    for key in ("input", "url", "task"):
        if args.get(key):
            return args[key]
    return json.dumps(args, ensure_ascii=False)


def _fetch_public_text(url, max_chars=20000):
    """Fetch a public URL's text with the SSRF guard (web-fetch skill)."""
    _assert_public_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with _opener().open(req, timeout=30) as resp:
        raw = resp.read(1024 * 1024)  # 1 MiB cap
    text = raw.decode("utf-8", "replace")
    if len(text) > max_chars:
        return text[:max_chars] + "\n\n[... truncated to %d chars ...]" % max_chars
    return text


def _run_delegate(subtasks, model_name):
    """Run subtasks as parallel internal chat completions.

    Each subtask is {"task": "...", "model": "..."} (model optional).
    Results are labelled per subtask; a failing subtask yields a
    per-subtask error and never fails the whole batch.
    """
    max_workers = max(1, int(CONFIG.get("delegate_max_parallel") or 4))
    timeout = float(CONFIG.get("delegate_timeout_sec") or 120)

    caller = (getattr(_request_ctx, "key_id", None),
              getattr(_request_ctx, "request_user", None))

    def _one(index, subtask):
        _ctx_set(key_id=caller[0], request_user=caller[1])
        task = subtask.get("task", "") if isinstance(subtask, dict) else str(subtask)
        sub_model = ((subtask.get("model") or model_name)
                     if isinstance(subtask, dict) else model_name)
        if not task:
            return {"index": index, "task": task, "error": "empty task"}
        try:
            text, _calls, _pt, _n, _c = _run_chat(
                sub_model,
                [{"role": "system", "content": (
                    "You are a focused subagent. Do exactly the task below "
                    "and return only the result, no preamble.")},
                 {"role": "user", "content": task}],
                tools=None, tool_choice=None, stream=False)
            return {"index": index, "task": task, "result": text}
        except Exception as exc:  # noqa: BLE001 - per-subtask isolation
            return {"index": index, "task": task, "error": str(exc)}

    results = [None] * len(subtasks)
    pool = ThreadPoolExecutor(max_workers=min(max_workers, len(subtasks)))
    try:
        futures = {pool.submit(_one, i, st): i for i, st in enumerate(subtasks)}
        for fut, i in futures.items():
            try:
                results[i] = fut.result(timeout=timeout)
            except Exception as exc:  # noqa: BLE001 - timeout / cancellation
                st = subtasks[i]
                task = st.get("task", "") if isinstance(st, dict) else str(st)
                results[i] = {"index": i, "task": task,
                              "error": "timed out after %ss: %s" % (timeout, exc)}
    finally:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except TypeError:  # Python < 3.9 has no cancel_futures
            pool.shutdown(wait=False)
    return json.dumps({"subtasks": results}, ensure_ascii=False, indent=2)


def _execute_skill(name, tool_call, model_name):
    """Execute one skill tool call. Returns the result string; errors
    are returned as text, never raised, so one bad skill call does not
    kill the turn."""
    args = _skill_args(tool_call)
    if name == "web-fetch":
        url = args.get("url") or _skill_input(args)
        if not isinstance(url, str) or not url.strip():
            return "Error: web-fetch needs a URL (pass {\"url\": \"https://...\"})."
        try:
            return _fetch_public_text(url.strip())
        except ValueError as exc:
            return "Error: %s" % exc
        except Exception as exc:  # noqa: BLE001
            return "Error fetching %s: %s" % (url, exc)
    if name == "delegate":
        subtasks = args.get("subtasks")
        if subtasks is None:
            raw = args.get("input") or ""
            try:
                subtasks = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                return ("Error: delegate needs a JSON list of "
                        "{\"task\": ..., \"model\": ...} subtasks.")
        if isinstance(subtasks, dict):
            subtasks = subtasks.get("subtasks") or []
        if not isinstance(subtasks, list) or not subtasks:
            return "Error: delegate needs a non-empty list of subtasks."
        return _run_delegate(subtasks, model_name)
    skill = _enabled_skills().get(name)
    if skill is None:
        return "Error: skill %r is not available." % name
    try:
        text, _calls, _pt, _n, _c = _run_chat(
            model_name,
            [{"role": "system", "content": skill["instructions"]},
             {"role": "user", "content": _skill_input(args)}],
            tools=None, tool_choice=None, stream=False)
        return text or "(skill returned no text)"
    except Exception as exc:  # noqa: BLE001
        return "Error running skill %s: %s" % (name, exc)


def _run_chat_with_skills(model_name, messages, tools=None, tool_choice=None,
                          stream=False, max_tokens=None, skills_opt=None):
    """_run_chat plus the skill tool loop.

    Enabled skills are injected as function tools (unless the request
    opts out with {"skills": false} or skills are disabled). After each
    turn, tool calls that name an enabled skill are executed and fed
    back as tool messages for up to skills_max_turns turns. Client
    (non-skill) tool calls are returned to the caller unchanged.
    Returns (clean_text, tool_calls, prompt_tokens, name, cfg) like
    _run_chat. Turns run non-streaming internally; streaming callers
    stream the final answer afterwards.
    """
    skills_on = _skills_request_active(tools, skills_opt)
    merged = _merge_skill_tools(tools) if skills_on else tools
    msgs = list(messages or [])
    clean, calls, prompt_tokens, name, cfg = _run_chat(
        model_name, msgs, merged, tool_choice, stream=False, max_tokens=max_tokens)
    if not skills_on:
        return clean, calls, prompt_tokens, name, cfg
    max_turns = int(CONFIG.get("skills_max_turns") or 5)
    for _turn in range(max_turns):
        if not calls:
            break
        skill_names = set(_enabled_skills())
        if any(tc["function"]["name"] not in skill_names for tc in calls):
            break  # client tool calls present: hand them to the client
        msgs.append({"role": "assistant", "content": clean or "", "tool_calls": calls})
        for tc in calls:
            result = _execute_skill(tc["function"]["name"], tc, name)
            msgs.append({"role": "tool", "tool_call_id": tc["id"],
                         "name": tc["function"]["name"], "content": result})
        clean, calls, prompt_tokens, name, cfg = _run_chat(
            model_name, msgs, merged, tool_choice, stream=False, max_tokens=max_tokens)
    return clean, calls, prompt_tokens, name, cfg


# ---------------------------------------------------------------------------
# HTTP server — OpenAI-compatible + Google-native endpoints
# ---------------------------------------------------------------------------

def _usage(prompt, text):
    return {
        "prompt_tokens": estimate_tokens(prompt),
        "completion_tokens": estimate_tokens(text),
        "total_tokens": estimate_tokens(prompt) + estimate_tokens(text),
    }


def _gateway_base_url():
    """This gateway's own OpenAI-compatible base URL for a model.

    Uses public_base_url when configured, else the configured host/port
    with the localhost display rule (0.0.0.0 / :: are shown as
    localhost, never as 0.0.0.0).
    """
    public = (CONFIG.get("public_base_url") or "").strip()
    if public:
        return public.rstrip("/") + "/v1"
    return "http://%s:%d/v1" % (_display_host(), CONFIG.get("port"))


def _model_object(name, cfg):
    return {
        "id": name,
        "object": "model",
        "created": 1765400000,
        "owned_by": "google",
        "description": cfg["desc"],
        "context_window": cfg["context_window"],
        "max_output_tokens": cfg["max_output_tokens"],
        "supports_image": True,
        "supports_video": True,
        "supports_files": True,
        "supports_pdf": True,
        "supports_audio": True,
        "base_url": _gateway_base_url(),
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # -- plumbing ----------------------------------------------------------
    def log_message(self, *args):  # keep stdout clean
        pass

    def _send_json(self, data, status=200):
        # A JSON response means the upstream work is over: free the
        # account slot before the client can race in with the next call
        # (the do_* finally remains the safety net for streams/errors).
        self._release_held()
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._send_extension_cors()
        self.end_headers()
        self.wfile.write(body)
        self._record(status)

    def _send_extension_cors(self):
        """Reflect a browser-extension Origin on JSON responses.

        The extension posts from chrome-extension:// / moz-extension://
        origins with an Authorization header, so those origins get a
        reflected Access-Control-Allow-Origin (plus Vary: Origin).
        Every other origin gets no CORS headers here.
        """
        allowed = _cors_allowed_origin(self.headers.get("Origin", ""))
        if allowed:
            self.send_header("Access-Control-Allow-Origin", allowed)
            self.send_header("Vary", "Origin")

    def _send_error_json(self, message, status=500, code=None):
        self._send_json(
            {"error": {"message": message, "type": code or "server_error", "code": code}},
            status=status,
        )

    def _record(self, status):
        """Log this request to the SQLite request log (once, /v1* only)."""
        if getattr(self, "_logged", False):
            return
        self._logged = True
        path = urllib.parse.urlparse(self.path).path
        if not (path.startswith("/v1") or path.startswith("/dashboard")):
            return
        if path.startswith("/dashboard"):
            return
        latency = (time.time() - getattr(self, "_started_at", time.time())) * 1000
        account_id = getattr(_request_ctx, "account_id", None)
        model = getattr(_request_ctx, "model", None)
        record_request(
            getattr(self, "_key_id", None), account_id, model,
            self.command, path, status, latency,
            self.headers.get("X-Forwarded-For", "") or self.client_address[0],
        )

    def _read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > CONFIG["max_body_bytes"]:
            raise ValueError(
                "Request body too large (%d bytes > %d max)"
                % (length, CONFIG["max_body_bytes"])
            )
        return self.rfile.read(length) if length else b""

    def _parse_body(self):
        raw = self._read_body()
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ValueError("Invalid JSON body")
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object")
        return data

    def _begin_request(self):
        self._started_at = time.time()
        self._logged = False
        self._key_id = None
        self._key_record = None
        self._auth_error = None
        self._held_account = None
        self._sse_started = False
        _ctx_set(account=None, account_id=None, model=None,
                 key_id=None, request_user=None)
        return _ip_allowed(self.client_address[0])

    def _reject_ip(self):
        return self._send_error_json(
            "Forbidden: client IP is not in ip_allowlist", 403, "ip_not_allowed")

    def _send_auth_error(self):
        err = getattr(self, "_auth_error", None)
        if err is not None:
            return self._send_error_json(err.message, err.status, err.code)
        return self._send_error_json("Unauthorized: invalid API key", 401, "unauthorized")

    def _model_allowed(self, model):
        """True, or sends the stored key's 403 and returns False."""
        err = _key_model_error(getattr(self, "_key_record", None), model)
        if err is not None:
            self._send_error_json(err.message, err.status, err.code)
            return False
        return True

    def _acquire_for_request(self):
        """Take an account concurrency slot for this HTTP request. The
        do_* finally block always releases it, so streaming returns,
        errors and client disconnects can never leak a slot."""
        account = _acquire_account()
        self._held_account = account
        _ctx_set(account=account,
                 account_id=(account or {}).get("id") or "default")
        return account

    def _release_held(self):
        _release_account(getattr(self, "_held_account", None))
        self._held_account = None

    def _send_bytes(self, data, content_type, status=200, extra=None):
        if isinstance(data, str):
            data = data.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self._send_extension_cors()
        self.end_headers()
        self.wfile.write(data)

    def _bearer_token(self):
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            return auth[7:]
        return self.headers.get("x-api-key", "") or ""

    def _authorized(self):
        """Client auth for /v1* endpoints.

        Accepts, in order: a key from config `api_keys`, the admin key, or
        any non-revoked key created in the dashboard. When no keys are
        configured at all, auth is disabled (like the base project).
        The matched key id is kept for the request log.
        """
        self._key_id = None
        keys = CONFIG.get("api_keys") or []
        token = self._bearer_token()
        if token:
            if token in keys:
                self._key_id = "config"
                _ctx_set(key_id="config")
                return True
            admin = _admin_key()
            if admin and hmac.compare_digest(token, admin):
                self._key_id = "admin"
                _ctx_set(key_id="admin")
                return True
            record = _find_api_key(token)
            if record:
                reason = _key_invalid_reason(record)
                if reason:
                    self._auth_error = GatewayError(
                        "Unauthorized: %s" % reason, status=401,
                        code="invalid_api_key")
                    return False
                limit_error = _check_key_limits(record)
                if limit_error is not None:
                    self._key_id = record["id"]
                    self._auth_error = limit_error
                    return False
                self._key_id = record["id"]
                self._key_record = record
                _ctx_set(key_id=record["id"])
                _touch_key(record["id"])
                return True
        cookie = self.headers.get("Cookie", "")
        for pair in cookie.split(";"):
            pair = pair.strip()
            if pair.startswith("key=") and pair[4:] in keys:
                self._key_id = "config"
                return True
        # No keys configured anywhere: open access.
        if not keys and not CONFIG.get("admin_key") and not _json_load(_keys_path(), []):
            return True
        return False

    def _admin_key(self):
        """Admin key: config `admin_key`, else the generated key file
        (data/admin_key, written by main() on first run), else the first
        config api_key."""
        return _admin_key()

    def _authorized_admin(self):
        token = self._bearer_token()
        admin = self._admin_key()
        if admin and token and hmac.compare_digest(token, admin):
            self._key_id = "admin"
            return True
        # Deliberately NO open-access fallback: when no admin credential
        # is configured, main() generates and persists one first, even if
        # stored client keys already exist.
        return False

    def _start_sse(self):
        self._sse_started = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        # An SSE body has no Content-Length, so the connection must close
        # at the end of the stream or HTTP/1.1 clients hang waiting.
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

    def _sse(self, payload):
        data = ("data: %s\n\n" % json.dumps(payload, ensure_ascii=False)).encode("utf-8")
        self.wfile.write(data)
        self.wfile.flush()

    # -- routing -----------------------------------------------------------
    def do_OPTIONS(self):
        if not self._begin_request():
            return self._reject_ip()
        origin = self.headers.get("Origin", "")
        allow_origin = _cors_allowed_origin(origin)
        if allow_origin is None and not (CONFIG.get("cors_origins") or []):
            allow_origin = "*"  # legacy default when no origins are configured
        self.send_response(204)
        if allow_origin:
            self.send_header("Access-Control-Allow-Origin", allow_origin)
            if allow_origin != "*":
                self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if not self._begin_request():
            return self._reject_ip()
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            if path == "/health" or path == "/healthz":
                return self._send_json({"status": "ok", "version": __version__})
            if path == "/readyz":
                accounts = load_accounts()
                return self._send_json({
                    "status": "ready",
                    "accounts": len(accounts),
                    "healthy_accounts": len(_healthy_accounts(accounts)),
                    "default_model": CONFIG.get("default_model", DEFAULT_MODEL),
                })
            if path == "/dashboard" or path == "/dashboard.html":
                return self._send_dashboard()
            if path == "/chat" or path == "/chat.html":
                return self._send_chat_page()
            if path in ("/openapi.json", "/v1/openapi.json"):
                return self._send_json(_openapi_document())
            if path in ("/docs", "/docs.html", "/playground"):
                return self._send_bytes(DOCS_HTML, "text/html; charset=utf-8")
            if path == "/manifest.webmanifest":
                return self._send_bytes(json.dumps(PWA_MANIFEST),
                                        "application/manifest+json")
            if path == "/sw.js":
                return self._send_bytes(SERVICE_WORKER_JS,
                                        "text/javascript; charset=utf-8",
                                        extra={"Cache-Control": "no-cache"})
            if path in ("/icon-192.png", "/icon-512.png"):
                return self._send_bytes(_png_icon(192 if "192" in path else 512),
                                        "image/png",
                                        extra={"Cache-Control": "max-age=86400"})
            if path.startswith("/admin/"):
                if not self._authorized_admin():
                    return self._send_error_json("Unauthorized: invalid admin key", 401, "unauthorized")
                return self._handle_admin_get(path, query)
            if path == "/":
                return self._send_json({
                    "name": "gemini-web2api extended",
                    "version": __version__,
                    "default_model": CONFIG.get("default_model", DEFAULT_MODEL),
                    "dashboard": "/dashboard",
                    "chat": "/chat",
                    "docs": "/docs",
                    "openapi": "/openapi.json",
                    "endpoints": [
                        "GET /v1/models",
                        "POST /v1/chat/completions",
                        "POST /v1/responses",
                        "GET /v1beta/models",
                        "POST /v1beta/models/{model}:generateContent",
                        "POST /v1beta/models/{model}:streamGenerateContent",
                        "GET /dashboard",
                        "GET /chat",
                        "GET /docs",
                        "GET /openapi.json",
                        "GET /v1/skills",
                        "POST /v1/skills/{name}",
                    ],
                })
            if path.startswith("/v1") and not self._authorized():
                return self._send_auth_error()
            if path == "/v1/skills":
                if not CONFIG.get("skills_enabled", True):
                    return self._send_json({"object": "list", "data": []})
                return self._send_json({"object": "list", "data": [
                    {"name": s["name"], "description": s["description"],
                     "parameters": s.get("parameters") or _SKILL_DEFAULT_PARAMS}
                    for s in sorted(_enabled_skills().values(),
                                    key=lambda s: s["name"])]})
            if path == "/v1/models":
                allowed = (self._key_record or {}).get("allowed_models") or []
                return self._send_json({
                    "object": "list",
                    "data": [_model_object(n, c) for n, c in MODELS.items()
                             if not allowed or n in allowed],
                })
            if path.startswith("/v1/models/"):
                name = urllib.parse.unquote(path[len("/v1/models/"):])
                cname, cfg, err = resolve_model(name)
                if err:
                    return self._send_error_json(err, 400, "invalid_model")
                return self._send_json(_model_object(cname, cfg))
            if path.startswith("/v1beta/models"):
                return self._send_json({
                    "models": [
                        {
                            "name": "models/%s" % n,
                            "displayName": n,
                            "description": c["desc"],
                            "inputTokenLimit": c["context_window"],
                            "outputTokenLimit": c["max_output_tokens"],
                            "supportedGenerationMethods": ["generateContent", "streamGenerateContent"],
                        }
                        for n, c in MODELS.items()
                    ]
                })
            return self._send_error_json("Not found: %s" % path, 404, "not_found")
        except GatewayError as exc:
            self._send_error_json(exc.message, exc.status, exc.code)
        except ValueError as exc:
            self._send_error_json(str(exc), 400, "invalid_request")
        except Exception as exc:  # noqa: BLE001
            log("GET %s failed: %s" % (self.path, exc))
            self._send_error_json(str(exc), 500)
        finally:
            self._release_held()

    def do_POST(self):
        if not self._begin_request():
            return self._reject_ip()
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path.startswith("/admin/"):
                if not self._authorized_admin():
                    return self._send_error_json("Unauthorized: invalid admin key", 401, "unauthorized")
                return self._handle_admin_post(path)
            if path.startswith("/v1") and not self._authorized():
                return self._send_auth_error()
            if path.startswith("/v1/skills/"):
                return self._handle_skill_run(
                    urllib.parse.unquote(path[len("/v1/skills/"):]).strip("/"))
            if path == "/v1/chat/completions":
                return self._handle_chat()
            if path == "/v1/responses":
                return self._handle_responses()
            if path.startswith("/v1beta/models/") and (
                path.endswith(":generateContent") or path.endswith(":streamGenerateContent")
            ):
                stream = path.endswith(":streamGenerateContent")
                model = path[len("/v1beta/models/"):]
                model = model[: -len(":streamGenerateContent")] if stream else model[: -len(":generateContent")]
                return self._handle_google_generate(model, stream)
            return self._send_error_json("Not found: %s" % path, 404, "not_found")
        except GatewayError as exc:
            self._send_stream_error_or_json(exc.message, exc.status, exc.code)
        except ValueError as exc:
            self._send_stream_error_or_json(str(exc), 400, "invalid_request")
        except Exception as exc:  # noqa: BLE001
            log("POST %s failed: %s" % (self.path, exc))
            self._send_stream_error_or_json(str(exc), 500)
        finally:
            self._release_held()

    def _send_stream_error_or_json(self, message, status, code=None):
        """Error reporting for POST handlers that may already be
        streaming: once _start_sse() has sent the 200 headers, a JSON
        error would be a corrupt second response on the same
        connection, so emit an SSE error event + [DONE] instead."""
        if getattr(self, "_sse_started", False):
            try:
                self._sse({"error": {"message": message,
                                     "type": code or "server_error",
                                     "code": code}})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            self._record(200)
            return
        self._send_error_json(message, status, code)

    def do_PATCH(self):
        if not self._begin_request():
            return self._reject_ip()
        try:
            path = urllib.parse.urlparse(self.path).path
            if path.startswith("/admin/"):
                if not self._authorized_admin():
                    return self._send_error_json("Unauthorized: invalid admin key", 401, "unauthorized")
                return self._handle_admin_modify(path, "PATCH")
            return self._send_error_json("Not found: %s" % path, 404, "not_found")
        except GatewayError as exc:
            self._send_error_json(exc.message, exc.status, exc.code)
        except ValueError as exc:
            self._send_error_json(str(exc), 400, "invalid_request")
        except Exception as exc:  # noqa: BLE001
            log("PATCH %s failed: %s" % (self.path, exc))
            self._send_error_json(str(exc), 500)
        finally:
            self._release_held()

    def do_DELETE(self):
        if not self._begin_request():
            return self._reject_ip()
        try:
            path = urllib.parse.urlparse(self.path).path
            if path.startswith("/admin/"):
                if not self._authorized_admin():
                    return self._send_error_json("Unauthorized: invalid admin key", 401, "unauthorized")
                return self._handle_admin_modify(path, "DELETE")
            return self._send_error_json("Not found: %s" % path, 404, "not_found")
        except GatewayError as exc:
            self._send_error_json(exc.message, exc.status, exc.code)
        except ValueError as exc:
            self._send_error_json(str(exc), 400, "invalid_request")
        except Exception as exc:  # noqa: BLE001
            log("DELETE %s failed: %s" % (self.path, exc))
            self._send_error_json(str(exc), 500)
        finally:
            self._release_held()

    def do_PUT(self):
        if not self._begin_request():
            return self._reject_ip()
        try:
            path = urllib.parse.urlparse(self.path).path
            if path.startswith("/admin/"):
                if not self._authorized_admin():
                    return self._send_error_json("Unauthorized: invalid admin key", 401, "unauthorized")
                return self._handle_admin_modify(path, "PUT")
            return self._send_error_json("Not found: %s" % path, 404, "not_found")
        except GatewayError as exc:
            self._send_error_json(exc.message, exc.status, exc.code)
        except ValueError as exc:
            self._send_error_json(str(exc), 400, "invalid_request")
        except Exception as exc:  # noqa: BLE001
            log("PUT %s failed: %s" % (self.path, exc))
            self._send_error_json(str(exc), 500)
        finally:
            self._release_held()

    def _handle_skill_run(self, name):
        """POST /v1/skills/{name} — run one enabled skill directly, so an
        MCP server or CLI can call delegate / web-fetch / SKILL.md skills
        without a chat turn. Body: {"input": ...} and/or {"args": {...}},
        plus optional model/user. Stored-key model/rate controls apply
        (rate was charged at auth; the model is checked here). Skill-level
        failures come back as {"ok": false, "result": "Error: ..."}."""
        body = self._parse_body()
        if not CONFIG.get("skills_enabled", True):
            return self._send_error_json("Skills are disabled on this server",
                                         403, "skills_disabled")
        with _skills_lock:
            skill = SKILLS.get(name)
        if not skill:
            return self._send_error_json("Skill not found: %s" % name, 404, "not_found")
        if not skill.get("enabled", True):
            return self._send_error_json("Skill is disabled: %s" % name,
                                         403, "skill_disabled")
        args = dict(body.get("args") or {}) if isinstance(body.get("args"), dict) else {}
        for field in ("input", "url", "subtasks", "task"):
            if field in body and field not in args:
                args[field] = body[field]
        model = body.get("model") or CONFIG.get("default_model", DEFAULT_MODEL)
        if (name != "web-fetch" or body.get("model")) and not self._model_allowed(model):
            return
        canonical, _cfg, err = resolve_model(model)
        if err:
            return self._send_error_json(err, 400, "invalid_model")
        _ctx_set(model=canonical, request_user=body.get("user"))
        result = _execute_skill(name, {"function": {
            "name": name, "arguments": json.dumps(args, ensure_ascii=False)}}, canonical)
        return self._send_json({"skill": name, "model": canonical,
                                "ok": not str(result).startswith("Error:"),
                                "result": result})

    # -- Dashboard + admin API ----------------------------------------------
    def _send_dashboard(self):
        body = DASHBOARD_HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_chat_page(self):
        """GET /chat — the built-in web chat UI. No auth is needed to
        load the page itself; API calls from the page use the key the
        user enters (stored in the browser's localStorage)."""
        body = CHAT_HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_admin_get(self, path, query):
        if path == "/admin/status":
            accounts = load_accounts()
            return self._send_json({
                "status": "ok",
                "version": __version__,
                "accounts": len(accounts),
                "healthy_accounts": len(_healthy_accounts(accounts)),
                "default_model": CONFIG.get("default_model", DEFAULT_MODEL),
                "strategy": CONFIG.get("account_strategy"),
                "cookie_configured": bool(CONFIG.get("cookie_file")),
                "max_concurrency": CONFIG.get("account_max_concurrency"),
                "active_requests": sum(_account_active.values()),
                "active_by_account": dict(_account_active),
                "skills": len(_enabled_skills()),
                "uptime_sec": round(time.time() - _STARTED_AT, 1),
            })
        if path == "/admin/stats":
            window = (query.get("window") or ["24h"])[0]
            return self._send_json(request_stats(window))
        if path == "/admin/requests":
            def _q(name):
                vals = query.get(name)
                return vals[0] if vals else None
            return self._send_json(query_requests(
                key_id=_q("key_id"), account_id=_q("account_id"),
                status=_q("status"), path=_q("path"), since=_q("since"),
                limit=_q("limit") or 100,
            ))
        if path == "/admin/accounts":
            return self._send_json([_public_account(a) for a in load_accounts()])
        if path == "/admin/keys":
            return self._send_json(list_api_keys())
        if path == "/admin/extension.zip":
            return self._send_extension_zip()
        if path == "/admin/skills":
            return self._send_json(list_skills())
        if path == "/admin/diagnostics":
            network = (query.get("network") or ["true"])[0].lower() not in (
                "false", "0", "no")
            return self._send_json(_diagnostics(
                check_network=network,
                current_port=self.server.server_address[1]))
        if path == "/admin/metrics":
            return self._send_bytes(_metrics_text(),
                                    "text/plain; version=0.0.4; charset=utf-8")
        if path == "/admin/audit":
            return self._send_json(_read_audit((query.get("limit") or [200])[0]))
        if path == "/admin/update-check":
            return self._send_json(_update_check())
        if path == "/admin/presets":
            return self._send_json(_json_load(_presets_path(), []))
        if path == "/admin/settings/export":
            return self._send_json(_settings_export())
        if path.startswith("/admin/skills/"):
            name = urllib.parse.unquote(path[len("/admin/skills/"):]).strip("/")
            content = _skill_content(name)
            if content is None:
                return self._send_error_json("Skill not found: %s" % name,
                                             404, "not_found")
            return self._send_json(content)
        if path == "/admin/config":
            public = {k: v for k, v in CONFIG.items()
                      if k not in ("api_keys", "admin_key", "xsrf_token", "proxy")}
            public["proxy_configured"] = bool(CONFIG.get("proxy"))
            return self._send_json(public)
        return self._send_error_json("Not found: %s" % path, 404, "not_found")

    def _send_extension_zip(self):
        """GET /admin/extension.zip — zip the extension/ folder on the fly."""
        ext_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extension")
        if not os.path.isdir(ext_dir):
            return self._send_error_json(
                "Extension folder not found on the server: %s" % ext_dir,
                500, "extension_missing")
        data = _extension_zip_bytes(ext_dir, port=self.server.server_address[1])
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header(
            "Content-Disposition", 'attachment; filename="gemini-web2api-extension.zip"')
        self.send_header("Content-Length", str(len(data)))
        self._send_extension_cors()
        self.end_headers()
        self.wfile.write(data)

    def _handle_capture_cookies(self, body):
        """POST /admin/capture-cookies — automatic cookie capture.

        Two modes:

        * Extension mode: the JSON body contains a non-empty "cookie"
          string (posted by the browser extension). It is parsed,
          checked for all six required cookies, validated with the same
          lightweight check capture_cookies.py uses, de-duplicated by
          SAPISID, and added to the pool. No local browser is touched.
        * Local mode: no "cookie" field — runs capture_cookies on the
          machine the server runs on, picks the best complete set
          (validated first), and adds it to the account pool.

        Responses never contain cookie values — only masked previews.
        """
        if capture_cookies is None:
            return self._send_error_json(
                "Automatic cookie capture is unavailable: capture_cookies "
                "module failed to import", 500, "capture_unavailable")
        cookie = body.get("cookie")
        if isinstance(cookie, str) and cookie.strip():
            return self._handle_capture_cookies_extension(body, cookie.strip())
        validate = bool(body.get("validate", True))
        label_override = (body.get("label") or "").strip()
        results = capture_cookies.capture_all(validate=validate)
        complete = [r for r in results if r.get("cookie")]
        if not complete:
            return self._send_error_json(
                "No complete Gemini cookie set found in any browser profile "
                "on this machine", 422, "capture_failed")
        complete.sort(key=lambda r: (r.get("validated") is not True,
                                     r.get("validated") is None))
        best = complete[0]
        cookie = best["cookie"]
        # De-duplicate: same SAPISID already in the pool?
        sapisid = capture_cookies.parse_cookie_string(cookie).get("SAPISID", "")
        if sapisid:
            for account in load_accounts():
                existing = capture_cookies.parse_cookie_string(
                    account.get("cookie", "") or "").get("SAPISID", "")
                if existing and existing == sapisid:
                    return self._send_json({
                        "account": _public_account(account),
                        "already_exists": True,
                        "source": "%s / %s" % (best["browser"], best["profile"]),
                        "browser": best["browser"],
                        "profile": best["profile"],
                        "validated": best.get("validated"),
                        "validation_detail": best.get("validation_detail", ""),
                        "captured": best.get("found", []),
                    }, status=200)
        label = label_override or "%s (%s)" % (best["browser"], best["profile"])
        account = add_account(label, cookie=cookie)
        _audit("account.capture", account_id=account["id"],
               browser=best["browser"], profile=best["profile"], source="local")
        log("Captured cookies automatically from %s / %s (validated=%s)"
            % (best["browser"], best["profile"], best.get("validated")))
        return self._send_json({
            "account": account,
            "already_exists": False,
            "source": "%s / %s" % (best["browser"], best["profile"]),
            "browser": best["browser"],
            "profile": best["profile"],
            "validated": best.get("validated"),
            "validation_detail": best.get("validation_detail", ""),
            "captured": best.get("found", []),
        }, status=201)

    def _handle_capture_cookies_extension(self, body, cookie):
        """Extension mode for POST /admin/capture-cookies.

        The extension POSTs {"cookie": "SID=...; ...", "label": "...",
        "source": "extension"}. All six cookies are required; the set
        is validated (when enabled) with capture_cookies'
        validate_cookie_string and de-duplicated by SAPISID.
        """
        pairs = capture_cookies.parse_cookie_string(cookie)
        missing = [n for n in capture_cookies.REQUIRED_COOKIES if not pairs.get(n)]
        if missing:
            return self._send_error_json(
                "Incomplete cookie set — missing: %s" % ", ".join(missing),
                400, "incomplete_cookies")
        label = (body.get("label") or "").strip() or "Extension"
        validate = bool(body.get("validate", True))
        validated, detail = None, "validation skipped"
        if validate:
            validated, detail = capture_cookies.validate_cookie_string(cookie)
            if validated is False:
                return self._send_error_json(
                    "Cookie validation failed: %s" % detail,
                    422, "cookie_invalid")
        sapisid = pairs.get("SAPISID", "")
        if sapisid:
            for account in load_accounts():
                existing = capture_cookies.parse_cookie_string(
                    account.get("cookie", "") or "").get("SAPISID", "")
                if existing and existing == sapisid:
                    public = _public_account(account)
                    return self._send_json({
                        "ok": True,
                        "account_id": account["id"],
                        "label": account.get("label", ""),
                        "masked": public["cookie_preview"],
                        "validated": validated,
                        "already_exists": True,
                        "account": public,
                    }, status=200)
        account = add_account(label, cookie=cookie)
        _audit("account.capture", account_id=account["id"], source="extension")
        log("Captured cookies from browser extension (validated=%s)" % validated)
        return self._send_json({
            "ok": True,
            "account_id": account["id"],
            "label": account["label"],
            "masked": account["cookie_preview"],
            "validated": validated,
            "already_exists": False,
            "account": account,
        }, status=201)

    def _handle_admin_post(self, path):
        body = self._parse_body()
        if path == "/admin/accounts":
            label = body.get("label", "")
            cookie = body.get("cookie", "") or ""
            cookie_file = body.get("cookie_file") or None
            auth_user = body.get("auth_user") or None
            if not cookie and not cookie_file:
                return self._send_error_json(
                    "Provide a cookie string or a cookie_file path", 400, "invalid_request")
            return self._send_json(add_account(label, cookie, cookie_file, auth_user), status=201)
        if path == "/admin/accounts/import":
            if isinstance(body.get("text"), str):
                created, errors = [], []
                for lineno, line in enumerate(body["text"].splitlines(), 1):
                    line = line.strip()
                    if not line:
                        continue
                    if "|" in line:
                        label, cookie = line.split("|", 1)
                        label, cookie = label.strip(), cookie.strip()
                    else:
                        label, cookie = "", line
                    problem = _bulk_import_error(cookie)
                    if problem:
                        errors.append({"line": lineno, "error": problem})
                        continue
                    try:
                        created.append(add_account(label, cookie))
                    except Exception as exc:  # noqa: BLE001
                        errors.append({"line": lineno, "error": str(exc)})
                _audit("account.import", created=len(created), errors=len(errors),
                       format="text")
                return self._send_json({"created": created, "errors": errors}, status=201)
            entries = body.get("accounts") or []
            created, errors = [], []
            for entry in entries:
                try:
                    created.append(add_account(
                        entry.get("label", ""),
                        entry.get("cookie", "") or "",
                        entry.get("cookie_file"),
                        entry.get("auth_user"),
                    ))
                except Exception as exc:  # noqa: BLE001
                    errors.append(str(exc))
            _audit("account.import", created=len(created), errors=len(errors),
                   format="json")
            return self._send_json({"created": created, "errors": errors}, status=201)
        if path == "/admin/keys":
            controls = {k: v for k, v in body.items() if k != "name"}
            return self._send_json(
                create_api_key(body.get("name", "key"), controls), status=201)
        if path == "/admin/skills":
            return self._send_json(_save_skill_content(
                body.get("name"), body.get("content"), create_only=True), status=201)
        if path == "/admin/presets":
            presets = _validate_presets(body.get("presets"))
            _json_save(_presets_path(), presets)
            _audit("presets.update", presets=len(presets))
            return self._send_json(presets)
        if path == "/admin/settings/import":
            return self._send_json(_settings_import(body))
        if path == "/admin/admin-key":
            new_key = (body.get("admin_key") or "").strip()
            if not new_key:
                return self._send_error_json(
                    "admin_key must not be empty", 400, "invalid_request")
            stored = _persist_admin_key(new_key)
            CONFIG["admin_key"] = new_key
            _audit("admin_key.change", stored=stored)  # never the value
            return self._send_json({"ok": True, "stored": stored})
        if path == "/admin/skills/reload":
            load_skills()
            _audit("skill.reload", skills=len(SKILLS))
            return self._send_json(list_skills())
        if path.startswith("/admin/skills/"):
            name = urllib.parse.unquote(path[len("/admin/skills/"):]).strip("/")
            return self._send_json(_save_skill_content(name, body.get("content")))
        if path == "/admin/capture-cookies":
            return self._handle_capture_cookies(body)
        if path.startswith("/admin/accounts/") and path.endswith("/renew"):
            account_id = path[len("/admin/accounts/"):-len("/renew")].strip("/")
            account = next((a for a in load_accounts() if a["id"] == account_id), None)
            if not account:
                return self._send_error_json("Account not found", 404, "not_found")
            # Live re-validation: the cookies are actually checked
            # against gemini.google.com instead of just resetting
            # counters. A failed check marks the account expired (it is
            # then not leased); an inconclusive check clears the
            # cooldown but leaves the status alone.
            validated, _detail = _validate_account_cookies(account)
            if validated is not False:
                _update_account(account_id, failures=0, cooldown_until=None)
                if validated is True:
                    _update_account(account_id, status="active", last_error="")
            account = next((a for a in load_accounts() if a["id"] == account_id), account)
            return self._send_json(_public_account(account))
        if path.startswith("/admin/accounts/") and path.endswith("/reset"):
            account_id = path[len("/admin/accounts/"):-len("/reset")].strip("/")
            account = _update_account(account_id, failures=0, errors=0, requests=0,
                                      tokens=0, status="active", cooldown_until=None,
                                      last_error="", last_used=None)
            if not account:
                return self._send_error_json("Account not found", 404, "not_found")
            return self._send_json(_public_account(account))
        return self._send_error_json("Not found: %s" % path, 404, "not_found")

    def _handle_admin_modify(self, path, method):
        if path == "/admin/config" and method == "PATCH":
            body = self._parse_body()
            clean = _validate_config_patch(body, CONFIG_PATCH_ALLOWED)
            CONFIG.update(clean)
            _audit("config.update", fields=sorted(clean))  # names only
            return self._send_json({k: CONFIG.get(k) for k in CONFIG_PATCH_ALLOWED})
        if path.startswith("/admin/skills/"):
            skill_name = urllib.parse.unquote(path[len("/admin/skills/"):]).strip("/")
            if method == "PUT":
                body = self._parse_body()
                return self._send_json(
                    _save_skill_content(skill_name, body.get("content")))
            if method != "PATCH":
                return self._send_error_json("Not found: %s" % path, 404, "not_found")
            body = self._parse_body()
            with _skills_lock:
                skill = SKILLS.get(skill_name)
                if not skill:
                    return self._send_error_json(
                        "Skill not found: %s" % skill_name, 404, "not_found")
                if "enabled" in body:
                    skill["enabled"] = bool(body["enabled"])
                updated = {"name": skill["name"], "description": skill["description"],
                           "enabled": bool(skill.get("enabled", True))}
            _audit("skill.toggle", skill=skill_name, enabled=updated["enabled"])
            return self._send_json(updated)
        if path.startswith("/admin/accounts/"):
            account_id = path[len("/admin/accounts/"):]
            if method == "DELETE":
                delete_account(account_id)
                return self._send_json({"deleted": account_id})
            body = self._parse_body()
            fields = {}
            for key in ("label", "enabled", "auth_user"):
                if key in body:
                    fields[key] = body[key]
            if "cookie" in body and body["cookie"]:
                fields["cookie"] = body["cookie"]
            if "cookie_file" in body:
                fields["cookie_file"] = body["cookie_file"]
            account = _update_account(account_id, **fields)
            if not account:
                return self._send_error_json("Account not found", 404, "not_found")
            _audit("account.update", account_id=account_id,
                   fields=sorted(k for k in fields if k != "cookie"))
            return self._send_json(_public_account(account))
        if path.startswith("/admin/keys/"):
            key_id = path[len("/admin/keys/"):]
            if method == "DELETE":
                delete_api_key(key_id)
                return self._send_json({"deleted": key_id})
            body = self._parse_body()
            updated = update_api_key(key_id, **body)
            if not updated:
                return self._send_error_json("Key not found", 404, "not_found")
            return self._send_json(updated)
        return self._send_error_json("Not found: %s" % path, 404, "not_found")

    # -- OpenAI chat completions -------------------------------------------
    def _handle_chat(self):
        body = self._parse_body()
        model = body.get("model") or CONFIG.get("default_model", DEFAULT_MODEL)
        messages = body.get("messages") or []
        tools = body.get("tools")
        tool_choice = body.get("tool_choice")
        stream = bool(body.get("stream"))
        max_tokens = body.get("max_tokens")
        _ctx_set(request_user=body.get("user"))
        if not self._model_allowed(model):
            return

        if stream:
            return self._handle_chat_stream(model, messages, tools, tool_choice,
                                            max_tokens, skills_opt=body.get("skills"))

        clean, calls, prompt_tokens, name, cfg = _run_chat_with_skills(
            model, messages, tools, tool_choice, stream=False, max_tokens=max_tokens,
            skills_opt=body.get("skills"),
        )
        message = {"role": "assistant", "content": clean or None}
        finish = "stop"
        if calls:
            message["tool_calls"] = calls
            finish = "tool_calls"
        self._send_json({
            "id": "chatcmpl-%s" % uuid.uuid4().hex[:24],
            "object": "chat.completion",
            "created": int(time.time()),
            "model": name,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish,
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": estimate_tokens(clean),
                "total_tokens": prompt_tokens + estimate_tokens(clean),
            },
        })

    def _handle_chat_stream(self, model, messages, tools, tool_choice, max_tokens, skills_opt=None):
        name, cfg, err = resolve_model(model)
        if err:
            return self._send_error_json(err, 400, "invalid_model")

        # Skills active on this request: run the tool loop buffered
        # (no partial streaming), then stream the final answer.
        if _skills_request_active(tools, skills_opt):
            try:
                clean, calls, _pt, name, cfg = _run_chat_with_skills(
                    model, messages, tools, tool_choice, max_tokens=max_tokens)
            except ValueError as exc:
                return self._send_error_json(str(exc), 400, "invalid_request")
            except Exception as exc:  # noqa: BLE001
                return self._send_error_json(str(exc), 502, "upstream_error")
            completion_id = "chatcmpl-%s" % uuid.uuid4().hex[:24]
            created = int(time.time())
            self._start_sse()

            def chunk(delta=None, tool_calls=None, finish=None):
                choice = {"index": 0, "delta": {}}
                if delta is not None:
                    choice["delta"]["content"] = delta
                if tool_calls is not None:
                    choice["delta"]["tool_calls"] = tool_calls
                if finish is not None:
                    choice["finish_reason"] = finish
                self._sse({
                    "id": completion_id, "object": "chat.completion.chunk",
                    "created": created, "model": name, "choices": [choice],
                })

            chunk(delta="")  # role priming chunk
            for i in range(0, len(clean or ""), 200):
                chunk(delta=clean[i:i + 200])
            if calls:
                chunk(tool_calls=[
                    {"index": i, "id": tc["id"], "type": "function",
                     "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}}
                    for i, tc in enumerate(calls)
                ])
                chunk(finish="tool_calls")
            else:
                chunk(finish="stop")
            self.wfile.write(b"data: [DONE]\n\n")
            self._record(200)
            return

        prompt, media = messages_to_prompt(messages, tools, tool_choice)
        prompt_tokens = _check_context(prompt, cfg)
        _ctx_set(model=name)
        account = self._acquire_for_request()
        file_refs = _upload_media(media) if media else None
        completion_id = "chatcmpl-%s" % uuid.uuid4().hex[:24]
        created = int(time.time())

        def chunk(delta=None, tool_calls=None, finish=None):
            choice = {"index": 0, "delta": {}}
            if delta is not None:
                choice["delta"]["content"] = delta
            if tool_calls is not None:
                choice["delta"]["tool_calls"] = tool_calls
            if finish is not None:
                choice["finish_reason"] = finish
            self._sse({
                "id": completion_id, "object": "chat.completion.chunk",
                "created": created, "model": name, "choices": [choice],
            })

        # Fetch the first upstream chunk BEFORE committing to a 200, so
        # an upstream failure surfaces as a proper HTTP error instead of
        # a 200 stream that dies. The pull runs in a worker thread so a
        # heartbeat can be emitted while waiting (see below); the
        # account context is thread-local, so it is carried over.
        gen = generate_stream(prompt, cfg["mode"], cfg["think"], file_refs, cfg.get("extra"))
        first_q = queue.Queue()
        ctx_account = _ctx_account()
        ctx_account_id = getattr(_request_ctx, "account_id", None)

        def _pull_first():
            _ctx_set(account=ctx_account, account_id=ctx_account_id, model=name)
            try:
                first_q.put(("ok", next(gen)))
            except StopIteration:
                first_q.put(("done", None))
            except Exception as exc:  # noqa: BLE001
                first_q.put(("err", exc))

        threading.Thread(target=_pull_first, daemon=True).start()
        interval = float(CONFIG.get("stream_heartbeat_interval") or 0)
        first, first_err, first_done = None, None, False
        if interval > 0:
            # Heartbeat mode: the 200 goes out immediately and
            # ": keepalive" SSE comments are sent while the first token
            # is pending; an upstream failure then surfaces as an SSE
            # error event instead of an HTTP status.
            self._start_sse()
            while True:
                try:
                    kind, val = first_q.get(timeout=interval)
                except queue.Empty:
                    try:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    continue
                if kind == "err":
                    first_err = val
                elif kind == "done":
                    first_done = True
                else:
                    first = val
                break
            if first_err is not None:
                _note_account_result(account, False, error=str(first_err))
                self._sse({"error": {"message": str(first_err), "type": "upstream_error"}})
                self.wfile.write(b"data: [DONE]\n\n")
                self._record(200)
                return
        else:
            timeout = (CONFIG.get("request_timeout_sec") or 180) + 60
            try:
                kind, val = first_q.get(timeout=timeout)
            except queue.Empty:
                return self._send_error_json(
                    "Upstream timed out before the first token", 504, "upstream_timeout")
            if kind == "err":
                _note_account_result(account, False, error=str(val))
                if isinstance(val, ValueError):
                    return self._send_error_json(str(val), 400, "invalid_request")
                return self._send_error_json(
                    "Upstream error before first token: %s" % val, 502, "upstream_error")
            if kind == "done":
                first_done = True
            else:
                first = val
            self._start_sse()

        full_text = ""
        chunk(delta="")  # role priming chunk
        try:
            if first:
                full_text += first
                chunk(delta=first)
            if not first_done:
                for delta in gen:
                    full_text += delta
                    chunk(delta=delta)
        except Exception as exc:  # noqa: BLE001
            _note_account_result(account, False, error=str(exc))
            chunk(delta="\n\n[upstream error: %s]" % exc)
            chunk(finish="stop")
            self.wfile.write(b"data: [DONE]\n\n")
            self._record(200)
            return
        _note_account_result(account, True, tokens=estimate_tokens(full_text))

        clean, calls = parse_tool_calls(full_text)
        if not calls and tools and tool_choice not in (None, "none", "auto"):
            retry_text = generate(
                prompt + "\n\nYou MUST output a tool_call block now. Do not respond with text only.",
                cfg["mode"], cfg["think"], file_refs, cfg.get("extra"),
            )
            clean, calls = parse_tool_calls(retry_text)
            if retry_text and not calls:
                chunk(delta=retry_text)

        if calls:
            chunk(tool_calls=[
                {"index": i, "id": tc["id"], "type": "function",
                 "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}}
                for i, tc in enumerate(calls)
            ])
            chunk(finish="tool_calls")
        else:
            chunk(finish="stop")
        self.wfile.write(b"data: [DONE]\n\n")
        self._record(200)
    def _handle_responses(self):
        body = self._parse_body()
        model = body.get("model") or CONFIG.get("default_model", DEFAULT_MODEL)
        raw_input = body.get("input", "")
        stream = bool(body.get("stream"))
        tools = body.get("tools")

        if isinstance(raw_input, str):
            messages = [{"role": "user", "content": raw_input}]
        elif isinstance(raw_input, list):
            messages = []
            for item in raw_input:
                if isinstance(item, dict) and item.get("type") == "message":
                    # Keep the content parts as-is: input_text, input_image,
                    # input_file and friends are all understood downstream.
                    content = item.get("content", [])
                    if isinstance(content, list):
                        content = [dict(p, type="text") if isinstance(p, dict)
                                   and p.get("type") == "output_text" else p
                                   for p in content]
                    messages.append({"role": item.get("role", "user"),
                                     "content": content})
                elif isinstance(item, dict):
                    messages.append(item)
        else:
            messages = [{"role": "user", "content": str(raw_input)}]

        system = body.get("instructions")
        if system:
            messages.insert(0, {"role": "system", "content": system})
        _ctx_set(request_user=body.get("user"))
        if not self._model_allowed(model):
            return

        clean, calls, prompt_tokens, name, cfg = _run_chat_with_skills(
            model, messages, tools, None, stream=False, skills_opt=body.get("skills"),
        )
        resp_id = "resp_%s" % uuid.uuid4().hex[:24]
        output = []
        if calls:
            for tc in calls:
                output.append({
                    "type": "function_call",
                    "id": tc["id"],
                    "call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                    "status": "completed",
                })
        output.append({
            "type": "message",
            "id": "msg_%s" % uuid.uuid4().hex[:12],
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": clean}],
        })
        response = {
            "id": resp_id,
            "object": "response",
            "created_at": int(time.time()),
            "model": name,
            "status": "completed",
            "output": output,
            "output_text": clean,
            "usage": {
                "input_tokens": prompt_tokens,
                "output_tokens": estimate_tokens(clean),
                "total_tokens": prompt_tokens + estimate_tokens(clean),
            },
        }
        if not stream:
            return self._send_json(response)

        self._start_sse()
        self._sse({"type": "response.created", "response": response})
        self._sse({"type": "response.output_text.delta", "item_id": output[-1]["id"],
                   "output_index": len(output) - 1, "content_index": 0, "delta": clean})
        self._sse({"type": "response.completed", "response": response})
        self.wfile.write(b"data: [DONE]\n\n")
        self._record(200)

    # -- Google native API ---------------------------------------------------
    def _handle_google_generate(self, model, stream):
        body = self._parse_body()
        name, cfg, err = resolve_model(model)
        if err:
            return self._send_error_json(err, 400, "invalid_model")
        if not self._model_allowed(model):
            return
        prompt, media = google_contents_to_prompt(body)
        prompt_tokens = _check_context(prompt, cfg)
        _ctx_set(model=name)
        account = self._acquire_for_request()
        file_refs = _upload_media(media) if media else None
        generation_config = body.get("generationConfig", {}) or {}
        max_tokens = generation_config.get("maxOutputTokens")

        def to_candidate(text, calls):
            parts = []
            if text:
                parts.append({"text": text})
            for call in calls:
                try:
                    args = json.loads(call["function"]["arguments"])
                except (json.JSONDecodeError, TypeError):
                    args = {}
                parts.append({"functionCall": {"name": call["function"]["name"], "args": args}})
            return {
                "content": {"parts": parts, "role": "model"},
                "finishReason": "STOP" if not calls else "STOP",
            }

        if not stream:
            try:
                text = generate(prompt, cfg["mode"], cfg["think"], file_refs, cfg.get("extra"))
                _note_account_result(account, True, tokens=estimate_tokens(text))
            except Exception as exc:  # noqa: BLE001
                _note_account_result(account, False, error=str(exc))
                raise
            clean, calls = parse_tool_calls(text)
            return self._send_json({
                "candidates": [to_candidate(clean, calls)],
                "usageMetadata": {
                    "promptTokenCount": prompt_tokens,
                    "candidatesTokenCount": estimate_tokens(clean),
                    "totalTokenCount": prompt_tokens + estimate_tokens(clean),
                },
                "modelVersion": name,
            })

        self._start_sse()
        full_text = ""
        try:
            for delta in generate_stream(prompt, cfg["mode"], cfg["think"], file_refs, cfg.get("extra")):
                full_text += delta
                self._sse({"candidates": [{"content": {"parts": [{"text": delta}], "role": "model"}}]})
        except Exception as exc:  # noqa: BLE001
            _note_account_result(account, False, error=str(exc))
            self._sse({"candidates": [{"content": {"parts": [{"text": "[upstream error: %s]" % exc}], "role": "model"}}]})
        else:
            _note_account_result(account, True, tokens=estimate_tokens(full_text))
        clean, calls = parse_tool_calls(full_text)
        self._sse({"candidates": [to_candidate(clean, calls)],
                   "usageMetadata": {"promptTokenCount": prompt_tokens,
                                     "candidatesTokenCount": estimate_tokens(clean),
                                     "totalTokenCount": prompt_tokens + estimate_tokens(clean)}})
        self.wfile.write(b"data: [DONE]\n\n")
        self._record(200)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _display_host(host=None):
    """Host for user-facing URLs: 0.0.0.0 / :: are bind-all addresses
    that no browser can open, so show localhost instead. The bind
    address itself is unchanged — only what is printed/shown."""
    host = host if host is not None else CONFIG.get("host")
    return "localhost" if host in ("0.0.0.0", "::") else host


def _doctor_main(argv):
    """`py -m gemini_web2api_extended doctor [--json] [--no-network]`.

    Same redacted report as GET /admin/diagnostics, without starting the
    server (so it can tell you the port is taken, the config is broken,
    or no account exists yet). Exit code 0 when the basics are sound.
    """
    parser = argparse.ArgumentParser(
        description="gemini-web2api doctor — redacted local diagnostics")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--json", action="store_true", help="print JSON")
    parser.add_argument("--no-network", "--offline", action="store_true",
                        help="skip the gemini.google.com reachability probe")
    args = parser.parse_args(argv)
    config_path = args.config
    if not config_path:
        for candidate in ("./config.json", "config.json"):
            if os.path.exists(candidate):
                config_path = candidate
                break
    global CONFIG_PATH
    CONFIG_PATH = config_path
    try:
        load_config(config_path)
    except Exception:  # noqa: BLE001 - a broken config is a finding, not a crash
        pass
    if args.port is not None:
        CONFIG["port"] = args.port
    if args.host is not None:
        CONFIG["host"] = args.host
    try:
        load_skills()
    except Exception:  # noqa: BLE001
        pass
    report = _diagnostics(check_network=not args.no_network)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    else:
        _print_doctor(report)
    return 0 if report["ok"] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("doctor", "--doctor"):
        return _doctor_main(argv[1:])
    parser = argparse.ArgumentParser(
        description="gemini-web2api extended — Gemini Web as an OpenAI-compatible API"
    )
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--cookie-file", type=str, default=None)
    parser.add_argument("--proxy", type=str, default=None, help="HTTP proxy, e.g. http://127.0.0.1:7890")
    parser.add_argument("--version", action="version", version="gemini-web2api extended %s" % __version__)
    args = parser.parse_args(argv)

    config_path = args.config
    if not config_path:
        for candidate in ("./config.json", "config.json"):
            if os.path.exists(candidate):
                config_path = candidate
                break
    load_config(config_path)
    global CONFIG_PATH
    CONFIG_PATH = config_path
    if args.port is not None:
        CONFIG["port"] = args.port
    if args.host is not None:
        CONFIG["host"] = args.host
    if args.cookie_file is not None:
        CONFIG["cookie_file"] = args.cookie_file
    if args.proxy is not None:
        CONFIG["proxy"] = args.proxy

    host, port = CONFIG["host"], CONFIG["port"]
    _data_dir()
    _ensure_admin_key()
    load_skills()
    _start_keepalive_thread()
    prune_request_log()
    accounts = load_accounts()
    server = ThreadingHTTPServer((host, port), Handler)
    _RUNNING_SERVER.update({"host": host, "port": server.server_address[1]})
    shown = _display_host(host)
    log("gemini-web2api extended %s listening on http://%s:%d/v1" % (__version__, shown, port))
    log("Dashboard: http://%s:%d/dashboard" % (shown, port))
    log("Chat: http://%s:%d/chat" % (shown, port))
    log("API docs/playground: http://%s:%d/docs" % (shown, port))
    # Startup banner: always show the effective admin key in the
    # operator's own terminal (printed, not logged, so it appears even
    # when request logging is off). On a first run with no keys
    # configured this is the generated key, already printed once above
    # with the "save it" notice.
    _key = _admin_key()
    if _key:
        print("Admin key: %s" % _key, flush=True)
    log("Accounts: %d configured (%d healthy) | Default model: %s"
        % (len(accounts), len(_healthy_accounts(accounts)), CONFIG.get("default_model")))
    log("Models: %s" % ", ".join(MODELS))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("Shutting down")
        server.shutdown()


# ---------------------------------------------------------------------------
# Data directory, account pool, API-key store, request log
#
# Accounts: each Gemini account has its own cookies (inline string or a
# cookie file path). Cookies are stored in data/accounts.json with 0600
# permissions, are never written to logs, and are never returned by the
# admin API — only a masked preview (first 6 chars of the SAPISID) is shown.
# Requests are load-balanced across healthy accounts (round-robin or LRU)
# with automatic cooldown after repeated failures and failover to the next
# healthy account.
#
# API keys: created keys are shown ONCE. Only the SHA-256 hash and an
# 8-character prefix are stored (data/keys.json), like muse2api.
#
# Request log: every /v1/* and /v1beta/* request is recorded in a SQLite
# database (data/requests.db) with key, model, account, status, latency
# and client IP, and pruned after request_log_retention_days.
# ---------------------------------------------------------------------------

_data_lock = threading.Lock()
_audit_lock = threading.Lock()


def _audit(event, **detail):
    """Append one redacted admin audit event to data/audit.jsonl.

    Only ids, labels, counts and field NAMES belong here. Anything whose
    field name smells like a secret (cookie/password/secret/token, or a
    bare key) is dropped even if a caller passes it by mistake, strings
    are truncated, and a failed write never breaks serving.
    """
    clean = {}
    for key, value in detail.items():
        lowered = key.lower()
        if any(w in lowered for w in ("cookie", "password", "secret", "token")):
            continue
        if "key" in lowered and key not in ("key_id", "key_name"):
            continue
        if isinstance(value, str):
            clean[key] = value[:200]
        elif isinstance(value, (int, float, bool)) or value is None:
            clean[key] = value
        elif isinstance(value, (list, tuple)):
            clean[key] = [str(v)[:80] for v in list(value)[:40]]
    try:
        path = os.path.join(_data_dir(), "audit.jsonl")
        line = json.dumps({"ts": time.time(), "event": event, **clean},
                          ensure_ascii=False)
        with _audit_lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
    except Exception as exc:  # noqa: BLE001 - audit must never break serving
        log("Audit log write failed: %s" % exc)


def _read_audit(limit=200):
    path = os.path.join(_data_dir(), "audit.jsonl")
    if not os.path.exists(path):
        return []
    rows = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        return []
    try:
        limit = max(1, min(int(limit), 1000))
    except (TypeError, ValueError):
        limit = 200
    return list(reversed(rows[-limit:]))


def _data_dir():
    path = CONFIG.get("data_dir") or "data"
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    os.makedirs(path, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def _json_load(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (ValueError, OSError):
        return default


def _json_save(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _accounts_path():
    return os.path.join(_data_dir(), "accounts.json")


def _keys_path():
    return os.path.join(_data_dir(), "keys.json")


def _admin_key_path():
    return os.path.join(_data_dir(), "admin_key")


def _read_admin_key_file():
    """The auto-generated admin key, if one was saved by an earlier run."""
    path = _admin_key_path()
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            key = f.read().strip()
        return key or None
    except OSError:
        return None


def _admin_key():
    """Effective admin key: config `admin_key`, else the generated key
    file (data/admin_key), else the first config api_key."""
    admin = CONFIG.get("admin_key")
    if admin:
        return admin
    stored = _read_admin_key_file()
    if stored:
        return stored
    keys = CONFIG.get("api_keys") or []
    return keys[0] if keys else None


def _persist_admin_key(new_key):
    """Persist a changed admin key so it survives restarts.

    If the server was started with a config file, the file's admin_key
    is updated in place; otherwise the key is written to the
    data/admin_key file (0600). The effective-key lookup (_admin_key)
    prefers config admin_key, then the key file, then the first api_key,
    so either path wins on the next restart. Returns where it was
    stored: "config" or "admin_key_file".
    """
    if CONFIG_PATH and os.path.isfile(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                data = {}
            data["admin_key"] = new_key
            tmp = CONFIG_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, CONFIG_PATH)
            return "config"
        except (ValueError, OSError) as exc:
            log("Could not update config file %s (%s); using key file instead"
                % (CONFIG_PATH, exc))
    path = _admin_key_path()
    with open(path, "w", encoding="utf-8") as f:
        f.write(new_key + "\n")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return "admin_key_file"


def _ensure_admin_key():
    """Generate (first run) or reuse the admin key.

    If neither an admin_key nor config api_keys are configured, generate
    a random admin key, save it to data/admin_key with 0600 permissions,
    print it ONCE to stdout, and use it. Stored client keys deliberately
    do not suppress generation: they cannot unlock /admin/*, and treating
    them as an admin credential would permanently lock the dashboard.
    If a key file already exists from a previous run, reuse it silently.
    Returns the key in use, or None when config keys are configured.
    The key is never logged anywhere else.
    """
    if CONFIG.get("admin_key"):
        return CONFIG["admin_key"]
    if CONFIG.get("api_keys"):
        return None
    existing = _read_admin_key_file()
    if existing:
        CONFIG["admin_key"] = existing
        return existing
    key = "gw2a-admin-" + secrets.token_urlsafe(24)
    path = _admin_key_path()
    with open(path, "w", encoding="utf-8") as f:
        f.write(key + "\n")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    CONFIG["admin_key"] = key
    print("Admin key (save it, shown only once): %s" % key, flush=True)
    return key


def _mask_cookie(cookie_str):
    """Safe preview of a cookie for the dashboard (never the full value)."""
    if not cookie_str:
        return ""
    pairs = dict(p.split("=", 1) for p in cookie_str.split("; ") if "=" in p)
    sapisid = pairs.get("SAPISID", "")
    return ("SAPISID %s… (%d chars)" % (sapisid[:6], len(cookie_str))) if sapisid else ("set (%d chars)" % len(cookie_str))


def _public_account(account):
    """Account record safe to return via the API (no cookie values)."""
    return {
        "id": account["id"],
        "label": account.get("label", ""),
        "enabled": bool(account.get("enabled", True)),
        "status": account.get("status", "active"),
        "cookie_preview": _mask_cookie(account.get("cookie", "")),
        "cookie_file": account.get("cookie_file") or "",
        "auth_user": account.get("auth_user") or "",
        "requests": account.get("requests", 0),
        "errors": account.get("errors", 0),
        "tokens": account.get("tokens", 0),
        "last_used": account.get("last_used"),
        "last_error": account.get("last_error") or "",
        "failures": account.get("failures", 0),
        "cooldown_until": account.get("cooldown_until"),
        "last_checked": account.get("last_checked"),
        "created_at": account.get("created_at"),
        "active_requests": _account_active.get(account["id"], 0),
    }


def load_accounts():
    with _data_lock:
        return _json_load(_accounts_path(), [])


def save_accounts(accounts):
    with _data_lock:
        _json_save(_accounts_path(), accounts)


def _bulk_import_error(cookie):
    """Validate one bulk-import cookie string. Returns an error string
    or None when the entry looks usable."""
    if not cookie:
        return "empty cookie string"
    if capture_cookies is not None:
        pairs = capture_cookies.parse_cookie_string(cookie)
        missing = [n for n in capture_cookies.REQUIRED_COOKIES
                   if not pairs.get(n)]
        if missing:
            return "incomplete cookie set — missing: %s" % ", ".join(missing)
    elif "SAPISID=" not in cookie:
        return "cookie string does not look like a Gemini cookie set"
    return None


def add_account(label, cookie="", cookie_file=None, auth_user=None):
    """Create an account. Returns the public (masked) record."""
    accounts = load_accounts()
    account = {
        "id": "acc_%s" % uuid.uuid4().hex[:12],
        "label": label or "Account %d" % (len(accounts) + 1),
        "cookie": cookie or "",
        "cookie_file": cookie_file or "",
        "auth_user": auth_user or "",
        "enabled": True,
        "status": "active",
        "requests": 0,
        "errors": 0,
        "tokens": 0,
        "last_used": None,
        "last_error": "",
        "failures": 0,
        "cooldown_until": None,
        "last_checked": None,
        "created_at": int(time.time()),
    }
    accounts.append(account)
    save_accounts(accounts)
    _audit("account.add", account_id=account["id"], label=account["label"])
    return _public_account(account)


def _update_account(account_id, **fields):
    accounts = load_accounts()
    for account in accounts:
        if account["id"] == account_id:
            account.update(fields)
            save_accounts(accounts)
            return account
    return None


def delete_account(account_id):
    accounts = [a for a in load_accounts() if a["id"] != account_id]
    save_accounts(accounts)
    _audit("account.delete", account_id=account_id)
    return True


def _healthy_accounts(accounts):
    now = time.time()
    healthy = []
    for account in accounts:
        if not account.get("enabled", True):
            continue
        if account.get("status") == "expired":
            continue
        cooldown_until = account.get("cooldown_until")
        if cooldown_until and cooldown_until > now:
            continue
        healthy.append(account)
    return healthy


_rr_counter = [0]
_account_active = {}          # account id -> in-flight upstream calls
_account_cond = threading.Condition()


def _affinity_identity():
    """Stable caller identity for the affinity strategy: the API key id
    plus the request's OpenAI `user` field when the client sends one."""
    key_id = getattr(_request_ctx, "key_id", None) or ""
    user = getattr(_request_ctx, "request_user", None) or ""
    return ("%s|%s" % (key_id, user)) if (key_id or user) else ""


def _pick_account(healthy, busy_ids=()):
    """Choose one healthy account that is not busy, or None.

    round_robin rotates, lru takes the least recently used, and affinity
    hashes the caller identity (API key + request user) onto the pool so
    one client keeps landing on the same Gemini account — falling back
    to LRU when that account is busy/unhealthy or the caller is anonymous.
    """
    healthy = sorted(healthy, key=lambda a: a["id"])
    available = [a for a in healthy if a["id"] not in busy_ids]
    if not available:
        return None
    strategy = CONFIG.get("account_strategy", "round_robin")
    if strategy == "affinity":
        identity = _affinity_identity()
        if identity:
            digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            preferred = healthy[int(digest[:12], 16) % len(healthy)]
            if preferred in available:
                return preferred
        strategy = "lru"  # anonymous caller or preferred account busy
    if strategy == "lru":
        return sorted(available, key=lambda a: (a.get("last_used") or 0, a["id"]))[0]
    chosen = available[_rr_counter[0] % len(available)]
    _rr_counter[0] += 1
    return chosen


def _busy_account_ids():
    limit = CONFIG.get("account_max_concurrency", 4)
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 4
    if limit <= 0:
        return set()
    return {aid for aid, n in _account_active.items() if n >= limit}


def lease_account():
    """Pick the next healthy account for a request (selection only).

    Upstream calls use _acquire_account(), which also takes a
    concurrency slot; this stays for callers/tests that only need the
    routing decision. Busy accounts are avoided when another is free.
    Leasing updates last_used immediately so consecutive leases rotate
    even before any call completes. Returns None when no pool account is
    healthy (the legacy global cookie file then applies).
    """
    healthy = _healthy_accounts(load_accounts())
    if not healthy:
        return None
    chosen = _pick_account(healthy, _busy_account_ids()) or _pick_account(healthy)
    _update_account(chosen["id"], last_used=int(time.time()))
    return next((a for a in load_accounts() if a["id"] == chosen["id"]), chosen)


def _acquire_account(timeout=None):
    """Lease a healthy account AND a per-account concurrency slot.

    When every healthy account already runs account_max_concurrency
    upstream calls, wait up to account_queue_timeout_sec for a slot and
    then raise a clear 503 GatewayError rather than piling onto an
    account. Returns None in legacy/no-healthy-account mode (no slot).
    Every non-None return MUST be paired with _release_account().
    """
    if timeout is None:
        try:
            timeout = float(CONFIG.get("account_queue_timeout_sec", 30))
        except (TypeError, ValueError):
            timeout = 30.0
    deadline = time.time() + max(0.0, timeout)
    with _account_cond:
        while True:
            healthy = _healthy_accounts(load_accounts())
            if not healthy:
                return None
            chosen = _pick_account(healthy, _busy_account_ids())
            if chosen is not None:
                _account_active[chosen["id"]] = _account_active.get(chosen["id"], 0) + 1
                break
            remaining = deadline - time.time()
            if remaining <= 0:
                raise GatewayError(
                    "All %d healthy Gemini account(s) are busy (%d concurrent "
                    "request(s) each). Retry shortly, add an account, or raise "
                    "account_max_concurrency."
                    % (len(healthy), CONFIG.get("account_max_concurrency", 4)),
                    status=503, code="account_pool_busy")
            _account_cond.wait(min(remaining, 1.0))
    _update_account(chosen["id"], last_used=int(time.time()))
    return next((a for a in load_accounts() if a["id"] == chosen["id"]), chosen)


def _release_account(account):
    """Release a slot taken by _acquire_account() (None is a no-op)."""
    if not account or not account.get("id"):
        return
    with _account_cond:
        remaining = _account_active.get(account["id"], 0) - 1
        if remaining > 0:
            _account_active[account["id"]] = remaining
        else:
            _account_active.pop(account["id"], None)
        _account_cond.notify_all()

def _note_account_result(account, success, tokens=0, error=""):
    """Record the outcome of one upstream call on an account."""
    if account is None:
        return
    fields = {
        "requests": account.get("requests", 0) + 1,
        "tokens": account.get("tokens", 0) + tokens,
        "last_used": int(time.time()),
    }
    if success:
        fields["failures"] = 0
        fields["status"] = "active"
        fields["cooldown_until"] = None
        fields["last_error"] = ""
    else:
        failures = account.get("failures", 0) + 1
        fields["failures"] = failures
        fields["errors"] = account.get("errors", 0) + 1
        fields["last_error"] = (error or "upstream error")[:200]
        if failures >= CONFIG.get("account_max_failures", 3):
            fields["status"] = "cooldown"
            fields["cooldown_until"] = time.time() + CONFIG.get("account_cooldown_sec", 300)
    _update_account(account["id"], **fields)


def _validate_account_cookies(account):
    """Live re-validation of one account's cookies.

    Uses the lightweight check from capture_cookies.py and updates the
    stored account: last_checked always; status "active" (failures and
    cooldown cleared) when the check passes, "expired" when it proves
    the session signed out. When the check itself could not run
    (validated is None — no network, …) the status is left alone so an
    inconclusive check never kills a working account.
    Returns (validated, detail); validated is True/False/None.
    """
    if capture_cookies is None:
        return None, "capture_cookies module unavailable"
    cookie = account.get("cookie", "") or ""
    if not cookie:
        return None, "account has no inline cookie to validate"
    validated, detail = capture_cookies.validate_cookie_string(cookie)
    now = int(time.time())
    fields = {"last_checked": now}
    if validated is True:
        fields.update({"status": "active", "failures": 0,
                       "cooldown_until": None, "last_error": ""})
    elif validated is False:
        fields.update({"status": "expired",
                       "last_error": (detail or "validation failed")[:200]})
    _update_account(account["id"], **fields)
    return validated, detail


def _keepalive_once():
    """One keepalive round: re-validate every enabled account that has
    inline cookies. Returns per-account results (never raises)."""
    if capture_cookies is None:
        return []
    results = []
    for account in load_accounts():
        if not account.get("enabled", True):
            continue
        if not (account.get("cookie") or ""):
            continue
        try:
            validated, detail = _validate_account_cookies(account)
        except Exception as exc:  # noqa: BLE001 - one bad account must not stop the round
            log("Keepalive failed for %s: %s" % (account.get("id"), exc))
            validated, detail = None, str(exc)
        results.append({"account_id": account["id"],
                        "validated": validated, "detail": detail})
    return results


def _keepalive_loop():
    """Background keepalive thread: re-validate on keepalive_interval_sec."""
    while True:
        interval = CONFIG.get("keepalive_interval_sec") or 0
        if not interval or interval <= 0:
            return
        time.sleep(interval)
        try:
            _keepalive_once()
        except Exception as exc:  # noqa: BLE001 - keepalive must never crash the server
            log("Keepalive round failed: %s" % exc)


def _start_keepalive_thread():
    interval = CONFIG.get("keepalive_interval_sec") or 0
    if interval and interval > 0:
        thread = threading.Thread(target=_keepalive_loop, daemon=True)
        thread.start()
        return thread
    return None


# -- API keys ---------------------------------------------------------------

def _hash_key(key):
    return hashlib.sha256(key.encode()).hexdigest()


def _validate_key_controls(fields):
    """Validate/clean per-key controls. Returns a dict of stored fields.

    allowed_models (alias: models) — [] means every model;
    requests_per_minute / daily_request_budget — None or 0 means
    unlimited; expires_at — epoch seconds or an ISO date/datetime;
    enabled / revoked booleans. Raises ValueError (-> 400) on junk.
    """
    fields = dict(fields or {})
    if "models" in fields and "allowed_models" not in fields:
        fields["allowed_models"] = fields.pop("models")
    clean = {}
    if "name" in fields:
        clean["name"] = str(fields["name"] or "key")[:80]
    if "allowed_models" in fields:
        models = fields["allowed_models"] or []
        if isinstance(models, str):
            models = [m.strip() for m in models.split(",") if m.strip()]
        if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
            raise ValueError("allowed_models must be a list of model names")
        resolved = []
        for model in models:
            base = model.split("@think=")[0].strip()
            base = ALIASES.get(base, base)
            if base not in MODELS:
                raise ValueError("Unknown model in allowed_models: %s" % model)
            if base not in resolved:
                resolved.append(base)
        clean["allowed_models"] = resolved
    for field in ("requests_per_minute", "daily_request_budget"):
        if field in fields:
            value = fields[field]
            if value in (None, "", 0):
                clean[field] = None
            else:
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    raise ValueError("%s must be a positive integer or null" % field)
                if value < 1:
                    raise ValueError("%s must be a positive integer or null" % field)
                clean[field] = value
    if "expires_at" in fields:
        value = fields["expires_at"]
        if value in (None, ""):
            clean["expires_at"] = None
        elif isinstance(value, (int, float)):
            clean["expires_at"] = int(value)
        elif isinstance(value, str):
            text = value.strip().replace("Z", "+00:00")
            try:
                moment = datetime.datetime.fromisoformat(text)
            except ValueError:
                raise ValueError("expires_at must be epoch seconds or an ISO date/datetime")
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=datetime.timezone.utc)
            clean["expires_at"] = int(moment.timestamp())
        else:
            raise ValueError("expires_at must be epoch seconds or an ISO date/datetime")
    for field in ("enabled", "revoked"):
        if field in fields:
            clean[field] = bool(fields[field])
    return clean


def create_api_key(name, controls=None):
    """Create a client API key. The full key is returned ONCE."""
    keys = _json_load(_keys_path(), [])
    full = "gw2a-" + secrets.token_urlsafe(24)
    record = {
        "id": "key_%s" % uuid.uuid4().hex[:12],
        "name": name or "key",
        "prefix": full[:8],
        "hash": _hash_key(full),
        "revoked": False,
        "enabled": True,
        "allowed_models": [],
        "requests_per_minute": None,
        "daily_request_budget": None,
        "expires_at": None,
        "created_at": int(time.time()),
        "last_used": None,
        "requests": 0,
    }
    record.update(_validate_key_controls(controls))
    record["name"] = record.get("name") or name or "key"
    keys.append(record)
    _json_save(_keys_path(), keys)
    _audit("key.create", key_id=record["id"], key_name=record["name"],
           controls=sorted((controls or {}).keys()))
    public = dict(record)
    public["key"] = full  # shown once only — never stored in full
    del public["hash"]
    return public


def _public_key(record):
    public = {k: v for k, v in record.items() if k != "hash"}
    public.setdefault("enabled", True)
    public.setdefault("allowed_models", [])
    public.setdefault("requests_per_minute", None)
    public.setdefault("daily_request_budget", None)
    public.setdefault("expires_at", None)
    return public


def _find_api_key(key):
    if not key:
        return None
    digest = _hash_key(key)
    for record in _json_load(_keys_path(), []):
        if hmac.compare_digest(record.get("hash", ""), digest):
            return record
    return None


def _key_invalid_reason(record):
    if record.get("revoked"):
        return "API key has been revoked"
    if record.get("enabled", True) is False:
        return "API key is disabled"
    expires = record.get("expires_at")
    if expires and time.time() >= float(expires):
        return "API key has expired"
    return None


_key_usage = {}
_key_usage_lock = threading.Lock()


def _local_midnight(now=None):
    moment = datetime.datetime.fromtimestamp(now or time.time())
    return moment.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def _check_key_limits(record):
    """Rate/budget gate for one stored key. Returns a GatewayError or None.

    Usage is kept in memory (seeded once per key from the SQLite request
    log, so limits survive restarts) and the current request is reserved
    immediately, which makes concurrent bursts count correctly instead of
    racing the request-log write at the end of each response. Config and
    admin keys never reach this function.
    """
    rpm = record.get("requests_per_minute")
    daily = record.get("daily_request_budget")
    if not rpm and not daily:
        return None
    now = time.time()
    midnight = _local_midnight(now)
    with _key_usage_lock:
        stamps = _key_usage.get(record["id"])
        if stamps is None:
            stamps = []
            try:
                conn = _requests_db()
                stamps = [row[0] for row in conn.execute(
                    "SELECT ts FROM requests WHERE key_id = ? AND ts >= ?",
                    (record["id"], min(midnight, now - 120))).fetchall()]
                conn.close()
            except Exception:  # noqa: BLE001 - in-memory counting still applies
                stamps = []
            _key_usage[record["id"]] = stamps
        stamps[:] = [t for t in stamps if t >= min(midnight, now - 120)]
        if rpm and sum(1 for t in stamps if t > now - 60) >= int(rpm):
            return GatewayError(
                "API key rate limit reached: %d requests per minute" % int(rpm),
                status=429, code="rate_limit_exceeded")
        if daily and sum(1 for t in stamps if t >= midnight) >= int(daily):
            return GatewayError(
                "API key daily request budget reached: %d requests today" % int(daily),
                status=429, code="daily_budget_exceeded")
        stamps.append(now)
    return None


def _key_model_error(record, model_name):
    """403 GatewayError when a stored key's allowlist excludes the model."""
    if not record:
        return None
    allowed = record.get("allowed_models") or []
    if not allowed:
        return None
    canonical, _cfg, err = resolve_model(model_name or CONFIG.get("default_model", DEFAULT_MODEL))
    if err:
        return None  # the handler reports the invalid model itself
    if canonical not in allowed:
        return GatewayError(
            "API key is not allowed to use model %s (allowed: %s)"
            % (canonical, ", ".join(allowed)),
            status=403, code="model_not_allowed")
    return None


def verify_api_key(key):
    """Return the key record for a presented key, or None."""
    record = _find_api_key(key)
    if record is None or _key_invalid_reason(record):
        return None
    return record


def _touch_key(key_id):
    keys = _json_load(_keys_path(), [])
    for record in keys:
        if record["id"] == key_id:
            record["last_used"] = int(time.time())
            record["requests"] = record.get("requests", 0) + 1
            _json_save(_keys_path(), keys)
            return


def list_api_keys():
    return [_public_key(k) for k in _json_load(_keys_path(), [])]


def update_api_key(key_id, **fields):
    keys = _json_load(_keys_path(), [])
    for record in keys:
        if record["id"] == key_id:
            clean = _validate_key_controls(fields)
            record.update(clean)
            _json_save(_keys_path(), keys)
            _audit("key.revoke" if clean.get("revoked") else "key.update",
                   key_id=key_id, fields=sorted(clean))
            return _public_key(record)
    return None


def delete_api_key(key_id):
    keys = [k for k in _json_load(_keys_path(), []) if k["id"] != key_id]
    _json_save(_keys_path(), keys)
    _audit("key.delete", key_id=key_id)
    return True


# -- Request log (SQLite) ----------------------------------------------------

def _requests_db():
    path = os.path.join(_data_dir(), "requests.db")
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS requests ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, key_id TEXT, "
        "account_id TEXT, model TEXT, method TEXT, path TEXT, status INTEGER, "
        "latency_ms REAL, client_ip TEXT, error TEXT)"
    )
    conn.commit()
    return conn


def record_request(key_id, account_id, model, method, path, status, latency_ms, client_ip, error=""):
    try:
        conn = _requests_db()
        conn.execute(
            "INSERT INTO requests (ts, key_id, account_id, model, method, path,"
            " status, latency_ms, client_ip, error) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (time.time(), key_id, account_id, model, method, path, status,
             latency_ms, client_ip, (error or "")[:200]),
        )
        conn.commit()
        conn.close()
    except Exception as exc:  # noqa: BLE001 - logging must never break serving
        log("Request log write failed: %s" % exc)


def query_requests(key_id=None, account_id=None, status=None, path=None,
                   since=None, hide_polls=False, limit=100):
    conn = _requests_db()
    conn.row_factory = sqlite3.Row
    clauses = []
    params = []
    if key_id:
        clauses.append("key_id = ?")
        params.append(key_id)
    if account_id:
        clauses.append("account_id = ?")
        params.append(account_id)
    if status == "2xx":
        clauses.append("status BETWEEN 200 AND 299")
    elif status == "4xx":
        clauses.append("status BETWEEN 400 AND 499")
    elif status == "5xx":
        clauses.append("status BETWEEN 500 AND 599")
    if path:
        clauses.append("path LIKE ?")
        params.append("%%%s%%" % path)
    if since:
        clauses.append("ts >= ?")
        params.append(float(since))
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = conn.execute(
        "SELECT * FROM requests %s ORDER BY id DESC LIMIT ?" % where,
        params + [int(limit)],
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def request_stats(window="24h"):
    seconds = {"1h": 3600, "24h": 86400, "7d": 604800}.get(window, 86400)
    since = time.time() - seconds
    conn = _requests_db()
    row = conn.execute(
        "SELECT COUNT(*) AS total, "
        "SUM(CASE WHEN status BETWEEN 200 AND 299 THEN 1 ELSE 0 END) AS ok, "
        "SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END) AS errors, "
        "AVG(latency_ms) AS avg_latency, MAX(latency_ms) AS max_latency "
        "FROM requests WHERE ts >= ?",
        (since,),
    ).fetchone()
    per_model = conn.execute(
        "SELECT model, COUNT(*) AS n FROM requests WHERE ts >= ? "
        "GROUP BY model ORDER BY n DESC LIMIT 10",
        (since,),
    ).fetchall()
    per_account = conn.execute(
        "SELECT account_id, COUNT(*) AS n FROM requests WHERE ts >= ? "
        "GROUP BY account_id ORDER BY n DESC LIMIT 10",
        (since,),
    ).fetchall()
    conn.close()
    total = row[0] or 0
    return {
        "window": window,
        "total": total,
        "success": row[1] or 0,
        "errors": row[2] or 0,
        "error_rate": round((row[2] or 0) / total, 4) if total else 0,
        "avg_latency_ms": round(row[3] or 0, 1),
        "max_latency_ms": round(row[4] or 0, 1),
        "by_model": [{"model": m[0], "requests": m[1]} for m in per_model],
        "by_account": [{"account_id": a[0], "requests": a[1]} for a in per_account],
    }


def prune_request_log():
    try:
        days = CONFIG.get("request_log_retention_days", 14)
        conn = _requests_db()
        conn.execute("DELETE FROM requests WHERE ts < ?", (time.time() - days * 86400,))
        conn.commit()
        conn.close()
    except Exception as exc:  # noqa: BLE001
        log("Request log prune failed: %s" % exc)


# ---------------------------------------------------------------------------
# Diagnostics / doctor, extension icons, OpenAPI, metrics, update check,
# skill editor, presets and secret-free settings export/import
# ---------------------------------------------------------------------------

def _ip_allowed(client_ip):
    """ip_allowlist gate: empty allows all; entries are IPs or CIDRs.

    Checked against the real TCP peer only — X-Forwarded-For is a client
    claim, not evidence. An unparsable peer is denied when a list is set;
    unparsable list entries are ignored (config PATCH validates them).
    """
    entries = CONFIG.get("ip_allowlist") or []
    if not entries:
        return True
    try:
        peer = ipaddress.ip_address(client_ip)
    except ValueError:
        return False
    for entry in entries:
        try:
            network = ipaddress.ip_network(str(entry), strict=False)
        except ValueError:
            continue
        if peer.version == network.version and peer in network:
            return True
        if peer.version == 6 and peer.ipv4_mapped is not None \
                and network.version == 4 and peer.ipv4_mapped in network:
            return True
    return False


def _cors_allowed_origin(origin):
    """Access-Control-Allow-Origin value for an Origin, or None.

    Extension origins are always reflected (the connect extension needs
    them). With no cors_origins configured the legacy behaviour stands
    (None here; preflight falls back to "*"). Once cors_origins is set,
    only listed origins plus localhost/127.0.0.1 (any port, so local
    tools keep working) are reflected.
    """
    origin = origin or ""
    if origin.startswith("chrome-extension://") or origin.startswith("moz-extension://"):
        return origin
    configured = CONFIG.get("cors_origins") or []
    if not configured or not origin:
        return None
    if "*" in configured or origin in configured:
        return origin
    host = urllib.parse.urlparse(origin).hostname or ""
    if host in ("localhost", "127.0.0.1", "::1"):
        return origin
    return None


def _validate_config_patch(body, allowed):
    """Validate a runtime config PATCH / settings import. Raises ValueError."""
    clean = {}
    for key, value in (body or {}).items():
        if key not in allowed:
            continue
        if key == "account_strategy" and value not in ("round_robin", "lru", "affinity"):
            raise ValueError("account_strategy must be round_robin, lru or affinity")
        if key == "ip_allowlist":
            if not isinstance(value, list):
                raise ValueError("ip_allowlist must be a list of IPs/CIDRs")
            for entry in value:
                try:
                    ipaddress.ip_network(str(entry), strict=False)
                except ValueError:
                    raise ValueError("Invalid ip_allowlist entry: %s" % entry)
            value = [str(v) for v in value]
        if key == "cors_origins":
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ValueError("cors_origins must be a list of origins")
        if key == "update_check_repo" and not re.match(r"^[\w.-]+/[\w.-]+$", str(value or "")):
            raise ValueError("update_check_repo must look like owner/repo")
        if key in ("account_max_concurrency", "attachment_max_bytes") \
                and value is not None:
            try:
                value = int(value)
            except (TypeError, ValueError):
                raise ValueError("%s must be an integer" % key)
            if value < 0:
                raise ValueError("%s must not be negative" % key)
        clean[key] = value
    return clean


CONFIG_PATCH_ALLOWED = (
    "default_model", "account_strategy", "temporary_chats",
    "retry_attempts", "retry_delay_sec", "request_timeout_sec",
    "account_cooldown_sec", "account_max_failures",
    "request_log_retention_days", "log_requests",
    "keepalive_interval_sec", "stream_heartbeat_interval",
    "skills_enabled", "skills_max_turns",
    "delegate_max_parallel", "delegate_timeout_sec",
    "public_base_url", "account_max_concurrency",
    "account_queue_timeout_sec", "ip_allowlist", "cors_origins",
    "update_check_enabled", "update_check_repo", "attachment_max_bytes",
)

# Settings export: deliberately a small safe subset. Never host/port,
# paths, proxy (may embed credentials), cookie file, XSRF, API/admin keys.
SAFE_CONFIG_KEYS = tuple(
    k for k in CONFIG_PATCH_ALLOWED if k != "public_base_url") + ("gemini_bl",)


def _png_icon(size):
    """A valid RGBA PNG icon generated with zlib/struct only.

    A blue rounded-ish square with a lighter inner diamond — good enough
    for a browser toolbar / PWA, and it means a fresh text-only clone
    (no extension/icons/*.png) still ships a complete extension.
    """
    size = int(size)
    rows = []
    for y in range(size):
        row = bytearray(b"\x00")  # filter: none
        for x in range(size):
            nx, ny = x / size, y / size
            edge = min(nx, ny, 1 - nx, 1 - ny)
            if edge < 0.04:
                row += bytes((0, 0, 0, 0))
            elif abs(nx - 0.5) + abs(ny - 0.5) < 0.26:
                row += bytes((140, 190, 255, 255))
            else:
                row += bytes((37, 82, 180, 255))
        rows.append(bytes(row))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(rows), 9))
            + chunk(b"IEND", b""))


def _extension_zip_bytes(ext_dir=None, port=None):
    """Zip extension/, generating any missing icons in memory.

    Existing icon files are used as-is. When icons are generated (or the
    manifest does not reference icons at all), the zipped manifest gains
    icon references so Chrome/Firefox accept it without warnings. The
    folder on disk is never modified.
    """
    ext_dir = ext_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "extension")
    files = {}
    for root, _dirs, names in os.walk(ext_dir):
        for name in sorted(names):
            full = os.path.join(root, name)
            arc = os.path.relpath(full, ext_dir).replace(os.sep, "/")
            with open(full, "rb") as f:
                files[arc] = f.read()
    generated = False
    for size in (16, 48, 128):
        arc = "icons/icon%d.png" % size
        if arc not in files:
            files[arc] = _png_icon(size)
            generated = True
    if "manifest.json" in files:
        try:
            manifest = json.loads(files["manifest.json"].decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            manifest = None
        if isinstance(manifest, dict):
            if generated or "icons" not in manifest:
                icons = {str(n): "icons/icon%d.png" % n for n in (16, 48, 128)}
                manifest["icons"] = icons
                action = manifest.setdefault("action", {})
                if isinstance(action, dict):
                    action.setdefault("default_icon", icons)
            # A downloaded extension should work on the port this server
            # is actually using, not only the shipped 8081 default. Keep
            # Google permissions, replace stale loopback permissions with
            # the effective local port, and never modify the disk copy.
            try:
                port = int(port or _RUNNING_SERVER.get("port") or CONFIG.get("port") or 8081)
            except (TypeError, ValueError):
                port = 8081
            permissions = [p for p in manifest.get("host_permissions", [])
                           if not (isinstance(p, str) and (
                               "://localhost" in p or "://127.0.0.1" in p))]
            permissions.extend([
                "http://localhost:%d/*" % port,
                "http://127.0.0.1:%d/*" % port,
            ])
            manifest["host_permissions"] = permissions
            files["manifest.json"] = json.dumps(
                manifest, indent=2, ensure_ascii=False).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for arc in sorted(files):
            zf.writestr(arc, files[arc])
    return buf.getvalue()


def _port_status(current_port=None):
    """Is the configured port free, occupied, or this very server?"""
    host, port = CONFIG.get("host") or "127.0.0.1", CONFIG.get("port")
    result = {"host": host, "configured_port": port,
              "current_server_port": current_port or _RUNNING_SERVER.get("port")}
    if not port:
        result["status"] = "ephemeral"
        return result
    if result["current_server_port"] and int(result["current_server_port"]) == int(port):
        result["status"] = "current_server"
        return result
    # A listener we can connect to means occupied; otherwise try the
    # bind the server itself would do (SO_REUSEADDR, so a port still in
    # TIME_WAIT from a just-stopped server correctly reads as free).
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "") else (
        "::1" if host == "::" else host)
    family = socket.AF_INET6 if ":" in str(probe_host) else socket.AF_INET
    probe = socket.socket(family, socket.SOCK_STREAM)
    probe.settimeout(0.4)
    try:
        if probe.connect_ex((probe_host, int(port))) == 0:
            result["status"] = "occupied"
            return result
    except OSError:
        pass
    finally:
        probe.close()
    sock = socket.socket(socket.AF_INET6 if ":" in str(host) else socket.AF_INET,
                         socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, int(port)))
        result["status"] = "free"
    except OSError as exc:
        result["status"] = "occupied"
        result["detail"] = str(exc)[:160]
    finally:
        sock.close()
    return result


def _gemini_reachable(timeout=None):
    """Short, quiet reachability probe (no cookies are sent)."""
    if timeout is None:
        try:
            timeout = float(CONFIG.get("diagnostics_timeout_sec", 5))
        except (TypeError, ValueError):
            timeout = 5.0
    started = time.time()
    try:
        req = urllib.request.Request(GEMINI_ORIGIN + "/",
                                     headers={"User-Agent": USER_AGENT},
                                     method="GET")
        with _opener().open(req, timeout=timeout) as resp:
            status = resp.status
            resp.read(1024)
        return {"reachable": True, "http_status": status,
                "latency_ms": round((time.time() - started) * 1000)}
    except urllib.error.HTTPError as exc:
        return {"reachable": True, "http_status": exc.code,
                "latency_ms": round((time.time() - started) * 1000)}
    except Exception as exc:  # noqa: BLE001 - doctor must never crash
        return {"reachable": False, "error": type(exc).__name__,
                "detail": str(exc)[:160]}


def _diagnostics(check_network=True, current_port=None):
    """Redacted health report for `doctor` and GET /admin/diagnostics.

    Counts and booleans only where secrets are concerned: no cookie
    values (browser profiles are listed by browser/profile NAME and their
    cookie databases are never opened), no API/admin key values, no proxy
    URL, no paths to cookie files.
    """
    config_info = {"path": CONFIG_PATH, "present": bool(CONFIG_PATH and os.path.isfile(CONFIG_PATH)),
                   "valid": None, "api_keys_configured": len(CONFIG.get("api_keys") or []),
                   "admin_key_configured": bool(CONFIG.get("admin_key")),
                   "cookie_file_configured": bool(CONFIG.get("cookie_file")),
                   "proxy_configured": bool(CONFIG.get("proxy"))}
    if config_info["present"]:
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                parsed = json.load(f)
            config_info["valid"] = isinstance(parsed, dict)
            if isinstance(parsed, dict):
                config_info["keys_present"] = sorted(parsed)
                config_info["unknown_keys"] = sorted(
                    k for k in parsed if k not in DEFAULT_CONFIG)
        except (ValueError, OSError) as exc:
            config_info["valid"] = False
            config_info["error"] = str(exc)[:200]
    data_dir = _data_dir()
    writable = False
    probe = os.path.join(data_dir, ".doctor-write-probe")
    try:
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        os.unlink(probe)
        writable = True
    except OSError:
        pass
    browsers = {"available": capture_cookies is not None, "profiles": [], "counts": {}}
    if capture_cookies is not None:
        try:
            for profile in capture_cookies.find_browser_profiles():
                browsers["profiles"].append(
                    {"browser": profile.get("browser"), "profile": profile.get("profile")})
                name = profile.get("browser") or "unknown"
                browsers["counts"][name] = browsers["counts"].get(name, 0) + 1
        except Exception as exc:  # noqa: BLE001
            browsers["error"] = type(exc).__name__
    accounts = load_accounts()
    ext_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extension")
    report = {
        "version": __version__,
        "python": {"version": platform.python_version(),
                   "implementation": platform.python_implementation(),
                   "executable": os.path.basename(sys.executable or "")},
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine()},
        "config": config_info,
        "data_dir": {"path": data_dir, "exists": os.path.isdir(data_dir),
                     "writable": writable},
        "port": _port_status(current_port),
        "browsers": browsers,
        "accounts": {"total": len(accounts),
                     "healthy": len(_healthy_accounts(accounts)),
                     "strategy": CONFIG.get("account_strategy"),
                     "max_concurrency": CONFIG.get("account_max_concurrency"),
                     "active_requests": sum(_account_active.values())},
        "api_keys": {"stored": len(_json_load(_keys_path(), [])),
                     "config": len(CONFIG.get("api_keys") or [])},
        "skills": {"total": len(SKILLS), "enabled": len(_enabled_skills()),
                   "names": sorted(SKILLS)},
        "models": {"total": len(MODELS),
                   "default": CONFIG.get("default_model", DEFAULT_MODEL)},
        "extension": {"present": os.path.isdir(ext_dir),
                      "icons_on_disk": sorted(
                          n for n in ("icon16.png", "icon48.png", "icon128.png")
                          if os.path.isfile(os.path.join(ext_dir, "icons", n)))},
        "security": {"ip_allowlist_entries": len(CONFIG.get("ip_allowlist") or []),
                     "cors_origins_configured": len(CONFIG.get("cors_origins") or []),
                     "update_check_enabled": bool(CONFIG.get("update_check_enabled"))},
        "gemini": _gemini_reachable() if check_network else {"checked": False},
        "uptime_sec": round(time.time() - _STARTED_AT, 1),
    }
    warnings = []
    if config_info["valid"] is False:
        warnings.append("Config file is not valid JSON — defaults are in use.")
    if not writable:
        warnings.append("Data directory is not writable: %s" % data_dir)
    if not accounts and not CONFIG.get("cookie_file"):
        warnings.append("No Gemini account yet — capture cookies or add one "
                        "in the dashboard before chatting.")
    if report["port"]["status"] == "occupied":
        warnings.append("Configured port %s is already in use by something else."
                        % CONFIG.get("port"))
    if check_network and report["gemini"].get("reachable") is False:
        warnings.append("gemini.google.com was not reachable just now "
                        "(offline, proxy, or firewall?).")
    report["warnings"] = warnings
    report["ok"] = bool(writable and config_info["valid"] is not False)
    return report


def _print_doctor(report):
    lines = [
        "gemini-web2api extended %s — doctor" % report["version"],
        "Python %s (%s) on %s %s %s" % (
            report["python"]["version"], report["python"]["implementation"],
            report["platform"]["system"], report["platform"]["release"],
            report["platform"]["machine"]),
        "Config: %s" % (report["config"]["path"] or "(none — defaults)"),
        "  present=%s valid=%s api_keys=%d admin_key=%s cookie_file=%s" % (
            report["config"]["present"], report["config"]["valid"],
            report["config"]["api_keys_configured"],
            report["config"]["admin_key_configured"],
            report["config"]["cookie_file_configured"]),
        "Data dir: %s (writable=%s)" % (report["data_dir"]["path"],
                                        report["data_dir"]["writable"]),
        "Port %s on %s: %s" % (report["port"]["configured_port"],
                               report["port"]["host"], report["port"]["status"]),
        "Browser profiles found: %s" % (
            ", ".join("%s/%s" % (p["browser"], p["profile"])
                      for p in report["browsers"]["profiles"]) or "none"),
        "Accounts: %d (%d healthy, strategy %s) | stored API keys: %d | "
        "skills: %d (%d enabled) | models: %d (default %s)" % (
            report["accounts"]["total"], report["accounts"]["healthy"],
            report["accounts"]["strategy"], report["api_keys"]["stored"],
            report["skills"]["total"], report["skills"]["enabled"],
            report["models"]["total"], report["models"]["default"]),
        "Gemini reachable: %s" % json.dumps(report["gemini"]),
    ]
    lines += ["WARNING: " + w for w in report["warnings"]]
    lines.append("Doctor: %s" % ("OK" if report["ok"] else "problems found (see above)"))
    print("\n".join(lines), flush=True)


def _version_tuple(text):
    parts = re.findall(r"\d+", str(text or ""))
    return tuple(int(p) for p in parts[:4]) or (0,)


_update_cache = {"ts": 0, "repo": None, "result": None}


def _update_check():
    """Opt-in latest-release check. Never downloads, never auto-updates.
    Cached for an hour so dashboard refreshes do not hammer GitHub."""
    result = {"enabled": bool(CONFIG.get("update_check_enabled")),
              "current_version": __version__,
              "repo": CONFIG.get("update_check_repo") or "PRIYAGDEV/Gemweb2api",
              "update_available": None, "latest_version": None}
    if not result["enabled"]:
        result["detail"] = ("Update check is off. Set update_check_enabled: true "
                            "in config to ask GitHub for the latest release tag.")
        return result
    if (_update_cache["result"] is not None
            and _update_cache["repo"] == result["repo"]
            and time.time() - _update_cache["ts"] < 3600):
        return dict(_update_cache["result"])
    if not re.match(r"^[\w.-]+/[\w.-]+$", str(result["repo"])):
        result["detail"] = "update_check_repo must look like owner/repo"
        return result
    url = "https://api.github.com/repos/%s/releases/latest" % result["repo"]
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "gemini-web2api/%s" % __version__,
            "Accept": "application/vnd.github+json"})
        with _opener().open(req, timeout=5) as resp:
            data = json.loads(resp.read(1024 * 1024).decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        result["detail"] = ("No published release found (HTTP %d)." % exc.code
                            if exc.code == 404 else "GitHub answered HTTP %d." % exc.code)
        result["update_available"] = False if exc.code == 404 else None
        return result
    except Exception as exc:  # noqa: BLE001 - offline is not an error here
        result["detail"] = "Could not reach GitHub (%s)." % type(exc).__name__
        return result
    tag = data.get("tag_name") or ""
    result["latest_version"] = tag.lstrip("v") or None
    result["release_url"] = data.get("html_url")
    result["update_available"] = bool(
        tag and _version_tuple(tag) > _version_tuple(__version__))
    result["detail"] = ("A newer release is available — update manually; "
                        "nothing was downloaded." if result["update_available"]
                        else "You are on the latest published release.")
    _update_cache.update({"ts": time.time(), "repo": result["repo"],
                          "result": dict(result)})
    return result


def _endpoint_group(path):
    """Low-cardinality endpoint label (never a raw path with user content)."""
    path = path or ""
    if path == "/v1/chat/completions":
        return "chat"
    if path == "/v1/responses":
        return "responses"
    if path.startswith("/v1/skills"):
        return "skills"
    if path.startswith("/v1/models"):
        return "models"
    if path.startswith("/v1beta/"):
        return "google"
    return "other"


def _metrics_text():
    """Prometheus text exposition. Aggregates only: no prompts, no key or
    account ids, no raw paths, no secrets."""
    groups = {}
    latency = {"count": 0, "sum_ms": 0.0, "max_ms": 0.0}
    try:
        conn = _requests_db()
        for path, status, n, total_ms, max_ms in conn.execute(
                "SELECT path, status, COUNT(*), COALESCE(SUM(latency_ms),0), "
                "COALESCE(MAX(latency_ms),0) FROM requests GROUP BY path, status"):
            key = (_endpoint_group(path), int(status or 0))
            groups[key] = groups.get(key, 0) + n
            latency["count"] += n
            latency["sum_ms"] += total_ms or 0
            latency["max_ms"] = max(latency["max_ms"], max_ms or 0)
        conn.close()
    except Exception as exc:  # noqa: BLE001
        log("Metrics read failed: %s" % exc)
    accounts = load_accounts()
    lines = [
        "# HELP gemini_web2api_requests_total API requests by endpoint group and status",
        "# TYPE gemini_web2api_requests_total counter",
    ]
    for (group, status), n in sorted(groups.items()):
        lines.append('gemini_web2api_requests_total{endpoint="%s",status="%d"} %d'
                     % (group, status, n))
    errors = sum(n for (_g, st), n in groups.items() if st >= 400)
    lines += [
        "# HELP gemini_web2api_request_errors_total API requests with status >= 400",
        "# TYPE gemini_web2api_request_errors_total counter",
        "gemini_web2api_request_errors_total %d" % errors,
        "# HELP gemini_web2api_request_latency_ms Request latency aggregates",
        "# TYPE gemini_web2api_request_latency_ms summary",
        "gemini_web2api_request_latency_ms_count %d" % latency["count"],
        "gemini_web2api_request_latency_ms_sum %.1f" % latency["sum_ms"],
        "gemini_web2api_request_latency_ms_max %.1f" % latency["max_ms"],
        "# TYPE gemini_web2api_accounts gauge",
        'gemini_web2api_accounts{state="total"} %d' % len(accounts),
        'gemini_web2api_accounts{state="healthy"} %d' % len(_healthy_accounts(accounts)),
        "# TYPE gemini_web2api_account_active_requests gauge",
        "gemini_web2api_account_active_requests %d" % sum(_account_active.values()),
        "# TYPE gemini_web2api_api_keys gauge",
        "gemini_web2api_api_keys %d" % len(_json_load(_keys_path(), [])),
        "# TYPE gemini_web2api_skills gauge",
        'gemini_web2api_skills{state="total"} %d' % len(SKILLS),
        'gemini_web2api_skills{state="enabled"} %d' % len(_enabled_skills()),
        "# TYPE gemini_web2api_uptime_seconds gauge",
        "gemini_web2api_uptime_seconds %.1f" % (time.time() - _STARTED_AT),
        "# TYPE gemini_web2api_info gauge",
        'gemini_web2api_info{version="%s",strategy="%s"} 1'
        % (__version__, CONFIG.get("account_strategy", "round_robin")),
        "",
    ]
    return "\n".join(lines)


# -- Skill viewer/editor, presets, secret-free settings ---------------------

SKILL_MAX_BYTES = 65536
_SKILL_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _skill_content(name):
    """Admin view of one skill: SKILL.md text, or a generated equivalent
    for a built-in that has no file yet."""
    with _skills_lock:
        skill = dict(SKILLS.get(name) or {})
    if not skill:
        return None
    content = None
    if skill.get("path") and os.path.isfile(skill["path"]):
        try:
            with open(skill["path"], "r", encoding="utf-8") as f:
                content = f.read()
        except OSError:
            content = None
    if content is None:
        content = ("---\nname: %s\ndescription: %s\n---\n\n%s\n"
                   % (skill["name"], skill["description"],
                      skill.get("instructions", "")))
    return {"name": skill["name"], "description": skill["description"],
            "enabled": bool(skill.get("enabled", True)),
            "builtin": name in _BUILTIN_SKILLS,
            "has_file": bool(skill.get("path")), "content": content}


def _save_skill_content(name, content, create_only=False):
    """Create/update skills/<slug>/SKILL.md after strict validation.

    Instructions text only — skill code is never executed anywhere in
    this server. Slug, frontmatter name match, size, and symlink escape
    are all checked; built-ins may be edited (their SKILL.md overrides
    description/instructions while built-in execution stays in code).
    """
    name = str(name or "").strip()
    if not _SKILL_SLUG_RE.match(name):
        raise ValueError("Skill name must be a slug like my-skill (a-z, 0-9, - _)")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Skill content must be SKILL.md text")
    if len(content.encode("utf-8")) > SKILL_MAX_BYTES:
        raise ValueError("Skill content is too large (max %d KB)" % (SKILL_MAX_BYTES // 1024))
    parsed = _parse_skill_text(content, path="skills/%s/SKILL.md" % name)
    if parsed is None:
        raise ValueError("Invalid SKILL.md: needs --- frontmatter with name and "
                         "description, then instructions")
    if parsed["name"] != name:
        raise ValueError("Frontmatter name %r does not match skill %r"
                         % (parsed["name"], name))
    base = os.path.abspath(_skills_dir())
    folder = os.path.join(base, name)
    if os.path.islink(folder) or (os.path.exists(folder)
                                 and os.path.commonpath(
                                     [os.path.realpath(folder), os.path.realpath(base)])
                                 != os.path.realpath(base)):
        raise ValueError("Skill folder escapes the skills directory")
    target = os.path.join(folder, "SKILL.md")
    existed = os.path.isfile(target)
    if create_only and (existed or name in SKILLS):
        raise GatewayError("Skill %s already exists" % name, status=409,
                           code="skill_exists")
    os.makedirs(folder, exist_ok=True)
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(content if content.endswith("\n") else content + "\n")
    os.replace(tmp, target)
    load_skills()
    _audit("skill.edit" if existed else "skill.create", skill=name,
           bytes=len(content.encode("utf-8")))
    return _skill_content(name)


def _presets_path():
    return os.path.join(_data_dir(), "presets.json")


def _validate_presets(presets):
    if not isinstance(presets, list) or len(presets) > 100:
        raise ValueError("presets must be a list of at most 100 presets")
    clean = []
    for preset in presets:
        if not isinstance(preset, dict):
            raise ValueError("Each preset must be an object")
        name = str(preset.get("name") or "").strip()[:80]
        prompt = preset.get("system_prompt", preset.get("prompt", ""))
        if not name or not isinstance(prompt, str) or len(prompt) > 20000:
            raise ValueError("Each preset needs a name and a system_prompt (max 20000 chars)")
        model = preset.get("model") or None
        if model is not None and ALIASES.get(str(model), str(model)) not in MODELS:
            raise ValueError("Unknown preset model: %s" % model)
        clean.append({"name": name, "system_prompt": prompt, "model": model})
    return clean


def _settings_export():
    """Secret-free settings bundle: safe config subset, SKILL.md texts,
    server-side presets. Cookies, accounts, admin/API keys (even hashes),
    request/audit logs and paths are never included — there is no secret
    backup in this server, by design."""
    skills = {}
    base = _skills_dir()
    if os.path.isdir(base):
        for entry in sorted(os.listdir(base)):
            if not _SKILL_SLUG_RE.match(entry):
                continue
            path = os.path.join(base, entry, "SKILL.md")
            if os.path.isfile(path) and not os.path.islink(os.path.join(base, entry)):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        text = f.read(SKILL_MAX_BYTES + 1)
                    if len(text.encode("utf-8")) <= SKILL_MAX_BYTES:
                        skills[entry] = text
                except OSError:
                    continue
    return {
        "format": "gemini-web2api-settings",
        "format_version": 1,
        "exported_at": int(time.time()),
        "server_version": __version__,
        "config": {k: CONFIG.get(k) for k in SAFE_CONFIG_KEYS},
        "skills": skills,
        "presets": _json_load(_presets_path(), []),
        "note": "No cookies, accounts, API keys, admin key or logs are included.",
    }


def _settings_import(bundle):
    """Apply a settings bundle after validating every piece. Unknown or
    unsafe config keys are ignored, skill names/paths/sizes are checked
    by _save_skill_content, and nothing here can write outside skills/
    or data/presets.json or execute code."""
    if not isinstance(bundle, dict):
        raise ValueError("Settings import must be a JSON object")
    if bundle.get("format") not in (None, "gemini-web2api-settings"):
        raise ValueError("Not a gemini-web2api settings bundle")
    applied = {"config_fields": [], "skills": [], "presets": 0}
    config = _validate_config_patch(bundle.get("config") or {}, SAFE_CONFIG_KEYS)
    CONFIG.update(config)
    applied["config_fields"] = sorted(config)
    skills = bundle.get("skills") or {}
    if isinstance(skills, list):
        skills = {s.get("name"): s.get("content") for s in skills if isinstance(s, dict)}
    if not isinstance(skills, dict) or len(skills) > 100:
        raise ValueError("skills must be an object of name -> SKILL.md text (max 100)")
    for name, content in skills.items():
        _save_skill_content(name, content)
        applied["skills"].append(name)
    if bundle.get("presets") is not None:
        presets = _validate_presets(bundle["presets"])
        _json_save(_presets_path(), presets)
        applied["presets"] = len(presets)
    _audit("settings.import", config_fields=applied["config_fields"],
           skills=applied["skills"], presets=applied["presets"])
    return applied


def _openapi_document():
    """OpenAPI 3.1 description of the public + admin surface (no secrets,
    no example keys beyond placeholders)."""
    def op(summary, tag, auth="bearer", body=None, responses=None, params=None):
        entry = {"summary": summary, "tags": [tag],
                 "responses": responses or {"200": {"description": "OK"},
                                            "400": {"$ref": "#/components/responses/BadRequest"},
                                            "401": {"$ref": "#/components/responses/Unauthorized"}}}
        if auth:
            entry["security"] = [{"bearerAuth": []}]
        if body is not None:
            entry["requestBody"] = {"required": True, "content": {
                "application/json": {"schema": body}}}
        if params:
            entry["parameters"] = params
        return entry

    def path_param(name):
        return {"name": name, "in": "path", "required": True,
                "schema": {"type": "string"}}

    obj = {"type": "object"}
    chat = {"$ref": "#/components/schemas/ChatCompletionRequest"}
    paths = {
        "/health": {"get": op("Liveness", "meta", auth=None)},
        "/readyz": {"get": op("Readiness + account counts", "meta", auth=None)},
        "/openapi.json": {"get": op("This OpenAPI document", "meta", auth=None)},
        "/docs": {"get": op("Dependency-free API playground", "meta", auth=None)},
        "/chat": {"get": op("Built-in web chat", "meta", auth=None)},
        "/dashboard": {"get": op("Admin dashboard", "meta", auth=None)},
        "/v1/models": {"get": op("List models (context, capabilities, base_url)", "openai")},
        "/v1/models/{model}": {"get": op("One model", "openai", params=[path_param("model")])},
        "/v1/chat/completions": {"post": op(
            "Chat completion (tools, skills, streaming, image/video/PDF/audio/text attachments)",
            "openai", body=chat)},
        "/v1/responses": {"post": op("Responses API", "openai", body=obj)},
        "/v1/skills": {"get": op("List enabled skills", "skills")},
        "/v1/skills/{name}": {"post": op(
            "Run one skill directly (delegate, web-fetch, or a SKILL.md skill)",
            "skills", params=[path_param("name")],
            body={"type": "object", "properties": {
                "input": {"type": "string"},
                "args": {"type": "object"},
                "model": {"type": "string"}}})},
        "/v1beta/models": {"get": op("Google-native model list", "google")},
        "/v1beta/models/{model}:generateContent": {"post": op(
            "Google-native generateContent", "google", body=obj,
            params=[path_param("model")])},
        "/v1beta/models/{model}:streamGenerateContent": {"post": op(
            "Google-native streaming generateContent", "google", body=obj,
            params=[path_param("model")])},
    }
    admin = {
        "/admin/status": ("get", "Server status, strategy, active requests"),
        "/admin/diagnostics": ("get", "Redacted doctor report (?network=false to skip the probe)"),
        "/admin/metrics": ("get", "Prometheus metrics (text)"),
        "/admin/audit": ("get", "Redacted admin audit log"),
        "/admin/update-check": ("get", "Opt-in latest-release check (never auto-updates)"),
        "/admin/stats": ("get", "Request stats (?window=1h|24h|7d)"),
        "/admin/requests": ("get", "Request log"),
        "/admin/accounts": ("get", "Account pool (masked)"),
        "/admin/keys": ("get", "API keys (hashes never returned)"),
        "/admin/config": ("get", "Runtime config without secrets"),
        "/admin/skills": ("get", "Skill registry"),
        "/admin/presets": ("get", "Server-side chat presets"),
        "/admin/settings/export": ("get", "Secret-free settings bundle"),
        "/admin/extension.zip": ("get", "Browser extension zip (icons generated if missing)"),
    }
    for path, (method, summary) in admin.items():
        paths[path] = {method: op(summary, "admin")}
    paths["/admin/accounts"]["post"] = op("Add an account", "admin", body=obj)
    paths["/admin/accounts/import"] = {"post": op("Bulk-import accounts", "admin", body=obj)}
    paths["/admin/accounts/{id}"] = {
        "patch": op("Update an account", "admin", body=obj, params=[path_param("id")]),
        "delete": op("Delete an account", "admin", params=[path_param("id")])}
    paths["/admin/accounts/{id}/renew"] = {"post": op(
        "Re-validate an account session now", "admin", body=obj,
        params=[path_param("id")])}
    paths["/admin/accounts/{id}/reset"] = {"post": op(
        "Reset an account's counters and cooldown", "admin", body=obj,
        params=[path_param("id")])}
    paths["/admin/capture-cookies"] = {"post": op(
        "Capture cookies locally or from the extension", "admin", body=obj)}
    paths["/admin/keys"]["post"] = op(
        "Create an API key (shown once; optional allowed_models, "
        "requests_per_minute, daily_request_budget, expires_at, enabled)",
        "admin", body=obj)
    paths["/admin/keys/{id}"] = {
        "patch": op("Update key controls / revoke", "admin", body=obj,
                    params=[path_param("id")]),
        "delete": op("Delete a key", "admin", params=[path_param("id")])}
    paths["/admin/admin-key"] = {"post": op("Change the admin key", "admin", body=obj)}
    paths["/admin/config"]["patch"] = op("Patch runtime config", "admin", body=obj)
    paths["/admin/skills"]["post"] = op("Create a skill (SKILL.md text)", "admin", body=obj)
    paths["/admin/skills/reload"] = {"post": op("Reload skills from disk", "admin", body=obj)}
    paths["/admin/skills/{name}"] = {
        "get": op("View one skill's SKILL.md", "admin", params=[path_param("name")]),
        "put": op("Replace one skill's SKILL.md", "admin", body=obj,
                  params=[path_param("name")]),
        "patch": op("Enable/disable a skill", "admin", body=obj,
                    params=[path_param("name")])}
    paths["/admin/presets"]["post"] = op("Replace server-side presets", "admin", body=obj)
    paths["/admin/settings/import"] = {"post": op(
        "Import a secret-free settings bundle", "admin", body=obj)}
    return {
        "openapi": "3.1.0",
        "info": {"title": "gemini-web2api extended", "version": __version__,
                 "description": "Google Gemini Web as an OpenAI-compatible API. "
                                "Local, single-operator, zero dependencies. "
                                "Client endpoints take a Bearer API key; /admin/* "
                                "takes the admin key."},
        "servers": [{"url": "/", "description": "This server"}],
        "tags": [{"name": t} for t in ("meta", "openai", "google", "skills", "admin")],
        "paths": paths,
        "components": {
            "securitySchemes": {"bearerAuth": {
                "type": "http", "scheme": "bearer",
                "description": "API key for /v1*, admin key for /admin/*"}},
            "responses": {
                "BadRequest": {"description": "Invalid request",
                               "content": {"application/json": {"schema": {
                                   "$ref": "#/components/schemas/Error"}}}},
                "Unauthorized": {"description": "Missing/invalid/expired key",
                                 "content": {"application/json": {"schema": {
                                     "$ref": "#/components/schemas/Error"}}}},
            },
            "schemas": {
                "Error": {"type": "object", "properties": {"error": {
                    "type": "object", "properties": {
                        "message": {"type": "string"}, "type": {"type": "string"},
                        "code": {"type": ["string", "null"]}}}}},
                "ChatCompletionRequest": {"type": "object", "properties": {
                    "model": {"type": "string", "example": DEFAULT_MODEL},
                    "messages": {"type": "array", "items": {"type": "object",
                                 "description": "OpenAI messages; content parts may be "
                                                "text, image_url, video_url, file, "
                                                "input_file, document, input_audio, "
                                                "file_url (PDF/audio uploaded, "
                                                "text-like files inlined)"}},
                    "stream": {"type": "boolean", "default": False},
                    "tools": {"type": "array", "items": obj},
                    "tool_choice": {},
                    "skills": {"type": "boolean",
                               "description": "false opts out of skill injection"},
                    "user": {"type": "string",
                             "description": "Caller id (used by affinity routing)"},
                    "max_tokens": {"type": "integer"},
                }, "required": ["messages"]},
            },
        },
    }


PWA_MANIFEST = {
    "name": "gemini-web2api chat", "short_name": "gw2a chat",
    "start_url": "/chat", "scope": "/", "display": "standalone",
    "background_color": "#0f1115", "theme_color": "#0f1115",
    "icons": [{"src": "/icon-192.png", "sizes": "192x192", "type": "image/png"},
              {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png"}],
}

# Service worker: caches ONLY the static chat/docs shell, network-first.
# API and admin traffic is never intercepted, so no authenticated response
# can ever be cached.
SERVICE_WORKER_JS = r"""const CACHE = 'gw2a-shell-v1';
const SHELL = ['/chat', '/docs', '/manifest.webmanifest'];
self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys().then((keys) =>
    Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET') return;
  if (url.pathname.startsWith('/v1') || url.pathname.startsWith('/admin')) return;
  if (!SHELL.includes(url.pathname)) return;
  e.respondWith(
    fetch(e.request).then((res) => {
      const copy = res.clone();
      caches.open(CACHE).then((c) => c.put(e.request, copy));
      return res;
    }).catch(() => caches.match(e.request))
  );
});
"""


# ---------------------------------------------------------------------------
# Dashboard (single-page admin UI, muse2api-style)
# ---------------------------------------------------------------------------

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>gemini-web2api — Dashboard</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--panel2:#1e222c;--border:#2a2f3a;--text:#e6e9ef;--muted:#9aa3b2;--accent:#4f8cff;--green:#3fb68b;--red:#e5534b;--amber:#d29922}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,"Segoe UI",Roboto,sans-serif}
a{color:var(--accent);text-decoration:none}
.sidebar{position:fixed;left:0;top:0;bottom:0;width:220px;background:var(--panel);border-right:1px solid var(--border);padding:20px 0}
.sidebar h1{font-size:16px;padding:0 20px 16px;border-bottom:1px solid var(--border)}
.sidebar h1 span{color:var(--accent)}
.sidebar nav{padding:12px 0}
.sidebar button{display:block;width:100%;text-align:left;background:none;border:none;color:var(--muted);padding:10px 20px;font-size:14px;cursor:pointer}
.sidebar button.active,.sidebar button:hover{color:var(--text);background:var(--panel2);border-left:3px solid var(--accent)}
.main{margin-left:220px;padding:24px;max-width:1100px}
h2{font-size:20px;margin-bottom:4px}
.sub{color:var(--muted);margin-bottom:20px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-bottom:24px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px}
.card .label{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.5px}
.card .value{font-size:26px;font-weight:700;margin-top:4px}
.card .hint{color:var(--muted);font-size:12px}
table{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--border);border-radius:10px;overflow:hidden}
th,td{padding:10px 12px;text-align:left;border-bottom:1px solid var(--border);font-size:13px}
th{color:var(--muted);font-weight:600;background:var(--panel2)}
tr:last-child td{border-bottom:none}
.badge{display:inline-block;padding:2px 8px;border-radius:20px;font-size:12px}
.badge.green{background:rgba(63,182,139,.15);color:var(--green)}
.badge.red{background:rgba(229,83,75,.15);color:var(--red)}
.badge.amber{background:rgba(210,153,34,.15);color:var(--amber)}
.badge.grey{background:rgba(154,163,178,.15);color:var(--muted)}
button.btn{background:var(--accent);color:#fff;border:none;border-radius:8px;padding:8px 14px;cursor:pointer;font-size:13px}
button.btn.danger{background:var(--red)}
button.btn.ghost{background:var(--panel2);color:var(--text);border:1px solid var(--border)}
input,select,textarea{width:100%;background:var(--panel2);border:1px solid var(--border);color:var(--text);border-radius:8px;padding:8px 10px;font-size:13px}
label{display:block;color:var(--muted);font-size:12px;margin:12px 0 4px}
.form-row{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.page{display:none}.page.active{display:block}
#login{max-width:380px;margin:120px auto;background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:28px}
#login h2{margin-bottom:8px}
.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;word-break:break-all}
.notice{background:rgba(79,140,255,.12);border:1px solid rgba(79,140,255,.4);border-radius:8px;padding:12px;margin-bottom:16px;font-size:13px}
.toolbar{display:flex;gap:8px;align-items:center;margin-bottom:12px;flex-wrap:wrap}
.toolbar select,.toolbar input{width:auto}
pre.log{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:14px;overflow:auto;font-size:12px;max-height:420px}
</style>
</head>
<body>
<div id="login" style="display:none">
  <h2>gemini-web2api</h2>
  <p class="sub">Enter the admin key to open the dashboard.</p>
  <label>Admin key</label>
  <input id="adminKeyInput" type="password" placeholder="sk-... or admin key" autocomplete="off">
  <div style="height:12px"></div>
  <button class="btn" onclick="doLogin()" style="width:100%">Open dashboard</button>
  <p class="sub" id="loginError" style="color:var(--red);margin-top:10px"></p>
</div>
<div id="app" style="display:none">
  <div class="sidebar">
    <h1>gemini-<span>web2api</span></h1>
    <nav>
      <a href="/chat" style="display:block;padding:10px 20px;color:var(--accent);font-size:14px">Chat &nearr;</a>
      <a href="/docs" style="display:block;padding:10px 20px;color:var(--accent);font-size:14px">API Docs &amp; Playground &nearr;</a>
      <button data-page="overview" class="active" onclick="showPage('overview')">Overview</button>
      <button data-page="accounts" onclick="showPage('accounts')">Accounts</button>
      <button data-page="skills" onclick="showPage('skills')">Skills</button>
      <button data-page="keys" onclick="showPage('keys')">API Keys</button>
      <button data-page="models" onclick="showPage('models')">Models</button>
      <button data-page="logs" onclick="showPage('logs')">Request Log</button>
      <button data-page="diagnostics" onclick="showPage('diagnostics')">Diagnostics</button>
      <button data-page="audit" onclick="showPage('audit')">Audit Log</button>
      <button data-page="config" onclick="showPage('config')">Config</button>
    </nav>
    <div style="padding:16px 20px;color:var(--muted);font-size:12px" id="sideStatus">—</div>
  </div>
  <div class="main">
    <div class="page active" id="page-overview">
      <h2>Overview</h2><p class="sub">Request volume, error rate and latency for the selected window.</p>
      <div class="toolbar">
        <select id="statWindow" onchange="loadOverview()">
          <option value="1h">Last hour</option>
          <option value="24h" selected>Last 24 hours</option>
          <option value="7d">Last 7 days</option>
        </select>
        <button class="btn ghost" onclick="loadOverview()">Refresh</button>
      </div>
      <div class="notice" id="updateNotice" style="display:none"></div>
      <div class="notice" id="routingNotice" style="display:none"></div>
      <div class="cards" id="statCards"></div>
      <h3 style="margin-bottom:8px">Requests by model</h3>
      <table><thead><tr><th>Model</th><th>Requests</th></tr></thead><tbody id="byModel"></tbody></table>
      <div style="height:16px"></div>
      <h3 style="margin-bottom:8px">Requests by account</h3>
      <table><thead><tr><th>Account</th><th>Requests</th></tr></thead><tbody id="byAccount"></tbody></table>
    </div>
    <div class="page" id="page-accounts">
      <h2>Accounts</h2><p class="sub">Each Gemini account has its own cookies. Requests rotate across healthy accounts; failed accounts cool down automatically. Cookies are stored locally and never shown in full.</p>
      <div class="notice" id="accountNotice" style="display:none"></div>
      <table><thead><tr><th>Label</th><th>Status</th><th>Requests</th><th>Errors</th><th>Tokens</th><th>Active now</th><th>Last used</th><th>Cookie</th><th>Actions</th></tr></thead><tbody id="accountRows"></tbody></table>
      <h3 style="margin:20px 0 4px">Add account</h3>
      <div class="form-row">
        <div><label>Label</label><input id="accLabel" placeholder="e.g. Personal"></div>
        <div><label>Auth user index (optional)</label><input id="accAuthUser" placeholder="0, 1, 2…"></div>
      </div>
      <label>Cookie string (SID=…; HSID=…; SAPISID=…; __Secure-1PSID=…)</label>
      <textarea id="accCookie" rows="3" placeholder="Paste the gemini.google.com cookie string here"></textarea>
      <label>…or cookie file path on the server (optional)</label>
      <input id="accCookieFile" placeholder="/path/to/cookie.txt">
      <div style="height:12px"></div>
      <button class="btn" onclick="addAccount()">Add account</button>
      <h3 style="margin:20px 0 4px">Capture automatically</h3>
      <p class="sub">Reads the signed-in Chrome / Edge / Brave profile on this machine — no copy-paste. Only works when the server runs on the same computer as your browser, and the browser must be signed in to Google.</p>
      <button class="btn" onclick="captureCookies()">Capture cookies automatically</button>
      <button class="btn ghost" onclick="downloadExtension()">Download extension</button>
      <h3 style="margin:20px 0 4px">Bulk import</h3>
      <p class="sub">One account per line: <span class="mono">label | SID=…; HSID=…; SSID=…; APISID=…; SAPISID=…; __Secure-1PSID=…</span> — the label (and the " | ") is optional.</p>
      <textarea id="bulkImport" rows="4" placeholder="Personal | SID=…; HSID=…; …&#10;SID=…; HSID=…; …"></textarea>
      <div style="height:12px"></div>
      <button class="btn" onclick="bulkImport()">Import accounts</button>
    </div>
    <div class="page" id="page-skills">
      <h2>Skills</h2><p class="sub">Skills are extra function tools the model can call. Built-ins: <span class="mono">web-fetch</span> (fetch a public URL) and <span class="mono">delegate</span> (run subtasks as parallel subagents). Add your own by dropping a folder with a <span class="mono">SKILL.md</span> into the server's <span class="mono">skills/</span> directory, then Reload. A chat request opts out with <span class="mono">{"skills": false}</span>.</p>
      <div class="toolbar"><button class="btn ghost" onclick="reloadSkills()">Reload skills</button></div>
      <table><thead><tr><th>Name</th><th>Description</th><th>Enabled</th><th>Actions</th></tr></thead><tbody id="skillRows"></tbody></table>
      <h3 style="margin:20px 0 4px">View / edit skill</h3>
      <p class="sub">Instructions only — skill code is never executed. Editing a built-in (web-fetch, delegate) changes its description and instructions; its execution stays in the server. Skills travel in the secret-free settings export on the Config page.</p>
      <div class="form-row">
        <div><label>Skill name (slug, e.g. my-skill)</label><input id="skillEditorName" placeholder="my-skill"></div>
        <div><label>&nbsp;</label><button class="btn ghost" onclick="newSkill()">New skill template</button></div>
      </div>
      <label>SKILL.md</label>
      <textarea id="skillEditorContent" rows="12" class="mono" placeholder="Pick View / Edit above, or start a new skill."></textarea>
      <div style="height:12px"></div>
      <button class="btn" onclick="saveSkill()">Save skill</button>
      <span class="sub" id="skillNotice"></span>
    </div>
    <div class="page" id="page-keys">
      <h2>API Keys</h2><p class="sub">Keys are shown once when created — only a hash is stored. Use them as <span class="mono">Authorization: Bearer &lt;key&gt;</span> for /v1/*.</p>
      <div class="notice" id="keyNotice" style="display:none"></div>
      <table><thead><tr><th>Name</th><th>Prefix</th><th>Requests</th><th>Last used</th><th>Controls</th><th>Status</th><th>Actions</th></tr></thead><tbody id="keyRows"></tbody></table>
      <h3 style="margin:20px 0 4px" id="keyFormTitle">Create key</h3>
      <p class="sub">Optional controls for dashboard keys (config and admin keys are never limited): leave a field empty for no limit. Model allowlist is comma-separated; empty means every model.</p>
      <div class="form-row">
        <div><label>Name</label><input id="keyName" placeholder="e.g. cherry-studio"></div>
        <div><label>Allowed models (comma-separated, empty = all)</label><input id="keyModels" placeholder="gemini-4-neon, gemini-3.8-flash"></div>
        <div><label>Requests per minute</label><input id="keyRpm" type="number" min="1" placeholder="unlimited"></div>
        <div><label>Daily request budget</label><input id="keyDaily" type="number" min="1" placeholder="unlimited"></div>
        <div><label>Expires at</label><input id="keyExpires" type="datetime-local"></div>
        <div><label>Enabled</label><select id="keyEnabled"><option value="true">true</option><option value="false">false</option></select></div>
      </div>
      <div style="height:12px"></div>
      <button class="btn" id="keySaveBtn" onclick="createKey()">Create key</button>
      <button class="btn ghost" id="keyCancelBtn" style="display:none" onclick="cancelKeyEdit()">Cancel edit</button>
      <h3 style="margin:20px 0 4px">Change admin key</h3>
      <p class="sub">Takes effect immediately and is saved so it survives restarts (config file when one is in use, otherwise the server's admin key file). You will be asked to log in again with the new key.</p>
      <div class="form-row"><div><label>New admin key</label><input id="newAdminKey" type="password" placeholder="Enter a new admin key" autocomplete="off"></div></div>
      <div style="height:12px"></div>
      <button class="btn" onclick="changeAdminKey()">Change admin key</button>
    </div>
    <div class="page" id="page-models">
      <h2>Models</h2><p class="sub">Latest Gemini models with their full context windows. Prompts are never truncated — oversize prompts fail with a clear error.</p>
      <table><thead><tr><th>Model</th><th>Description</th><th>Context</th><th>Max output</th><th>Input</th><th>Base URL</th></tr></thead><tbody id="modelRows"></tbody></table>
    </div>
    <div class="page" id="page-logs">
      <h2>Request Log</h2><p class="sub">Every /v1/* and /v1beta/* request, newest first.</p>
      <div class="toolbar">
        <select id="logStatus" onchange="loadLogs()"><option value="">All statuses</option><option value="2xx">2xx</option><option value="4xx">4xx</option><option value="5xx">5xx</option></select>
        <input id="logPath" placeholder="Filter path…" oninput="loadLogs()">
        <button class="btn ghost" onclick="loadLogs()">Refresh</button>
      </div>
      <table><thead><tr><th>Time</th><th>Method</th><th>Path</th><th>Model</th><th>Account</th><th>Status</th><th>Latency</th></tr></thead><tbody id="logRows"></tbody></table>
    </div>
    <div class="page" id="page-config">
      <h2>Config</h2><p class="sub">Runtime settings. Changes apply to new requests; restart to change host/port.</p>
      <pre class="log" id="configView">{}</pre>
      <div style="height:12px"></div>
      <label>Default model</label><input id="cfgDefaultModel">
      <label>Load-balancing strategy</label>
      <select id="cfgStrategy"><option value="round_robin">round_robin</option><option value="lru">lru</option><option value="affinity">affinity (same key+user → same account)</option></select>
      <label>Max concurrent requests per account (0 = unlimited)</label><input id="cfgConcurrency" type="number" min="0">
      <label>Seconds to wait for a free account before 503</label><input id="cfgQueueTimeout" type="number" min="0">
      <label>Check GitHub for a newer release (never auto-updates)</label>
      <select id="cfgUpdateCheck"><option value="false">false</option><option value="true">true</option></select>
      <label>Temporary chats (don't save to account history)</label>
      <select id="cfgTemp"><option value="false">false</option><option value="true">true</option></select>
      <div style="height:12px"></div>
      <button class="btn" onclick="saveConfig()">Save config</button>
      <h3 style="margin:24px 0 4px">Settings export / import</h3>
      <p class="sub">Safe config, SKILL.md skills and presets only — never cookies, accounts, API keys, the admin key, or logs. There is deliberately no secret backup. IP allowlist / CORS origins are settings, so check them before importing someone else's bundle.</p>
      <div class="toolbar">
        <button class="btn ghost" onclick="exportSettings()">Export settings (JSON)</button>
        <input type="file" id="settingsFile" accept=".json,application/json" style="width:auto">
        <button class="btn" onclick="importSettings()">Import settings</button>
      </div>
      <p class="sub" id="settingsNotice"></p>
      <p class="sub">Prometheus metrics: <span class="mono">GET /admin/metrics</span> with the admin key. OpenAPI: <a href="/openapi.json">/openapi.json</a>.</p>
    </div>
    <div class="page" id="page-diagnostics">
      <h2>Diagnostics</h2><p class="sub">The same redacted report as <span class="mono">py -m gemini_web2api_extended doctor</span> — counts and booleans only, no cookies or key values, and browser cookie databases are never opened.</p>
      <div class="toolbar">
        <button class="btn" onclick="loadDiagnostics()">Run diagnostics</button>
        <label style="margin:0"><input type="checkbox" id="diagNetwork" checked style="width:auto"> probe gemini.google.com</label>
      </div>
      <div class="notice" id="diagWarnings" style="display:none"></div>
      <pre class="log" id="diagView">Not run yet.</pre>
    </div>
    <div class="page" id="page-audit">
      <h2>Audit Log</h2><p class="sub">Admin changes (accounts, keys, config field names, skills, imports), newest first. Values of secrets are never recorded.</p>
      <div class="toolbar"><button class="btn ghost" onclick="loadAudit()">Refresh</button></div>
      <table><thead><tr><th>Time</th><th>Event</th><th>Detail</th></tr></thead><tbody id="auditRows"></tbody></table>
    </div>
  </div>
</div>
<script>
let ADMIN_KEY = localStorage.getItem('gw2a_admin_key') || '';
function headers(){ return {'Authorization':'Bearer '+ADMIN_KEY,'Content-Type':'application/json'}; }
async function api(path, opts){
  const res = await fetch(path, Object.assign({headers: headers()}, opts||{}));
  if(res.status===401){ localStorage.removeItem('gw2a_admin_key'); showLogin('Admin key rejected — try again.'); throw new Error('unauthorized'); }
  return res.json();
}
function showLogin(msg){
  document.getElementById('app').style.display='none';
  document.getElementById('login').style.display='block';
  if(msg) document.getElementById('loginError').textContent = msg;
}
function showApp(){
  document.getElementById('login').style.display='none';
  document.getElementById('app').style.display='block';
  loadOverview(); loadAccounts(); loadSkills(); loadKeys(); loadModels(); loadLogs(); loadConfig(); loadStatus();
}
async function loadSkills(){
  try{
    const list = await api('/admin/skills');
    document.getElementById('skillRows').innerHTML = list.map(s=>
      '<tr><td class="mono">'+esc(s.name)+'</td><td>'+esc(s.description||'')+'</td><td>'+(s.enabled?badge('active'):badge('disabled'))+'</td><td>'
      +'<button class="btn ghost" onclick="viewSkill(\''+esc(s.name)+'\')">View / Edit</button> '
      +'<button class="btn ghost" onclick="toggleSkill(\''+esc(s.name)+'\','+(!s.enabled)+')">'+(s.enabled?'Disable':'Enable')+'</button></td></tr>'
    ).join('') || '<tr><td colspan="4">No skills loaded.</td></tr>';
  }catch(e){}
}
async function toggleSkill(name, enabled){ await api('/admin/skills/'+encodeURIComponent(name), {method:'PATCH', body: JSON.stringify({enabled: enabled})}); loadSkills(); }
async function reloadSkills(){ await api('/admin/skills/reload', {method:'POST', body: JSON.stringify({})}); loadSkills(); }
async function doLogin(){
  ADMIN_KEY = document.getElementById('adminKeyInput').value.trim();
  if(!ADMIN_KEY) return;
  try{ await api('/admin/status'); localStorage.setItem('gw2a_admin_key', ADMIN_KEY); showApp(); }
  catch(e){ /* login error shown by api() */ }
}
function showPage(name){
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('active'));
  document.getElementById('page-'+name).classList.add('active');
  document.querySelectorAll('.sidebar button').forEach(b=>b.classList.toggle('active', b.dataset.page===name));
  if(name==='overview') loadOverview();
  if(name==='accounts') loadAccounts();
  if(name==='skills') loadSkills();
  if(name==='keys') loadKeys();
  if(name==='models') loadModels();
  if(name==='logs') loadLogs();
  if(name==='config') loadConfig();
  if(name==='diagnostics') loadDiagnostics();
  if(name==='audit') loadAudit();
}
function fmtTime(ts){ if(!ts) return '—'; return new Date(ts*1000).toLocaleString(); }
function badge(status){
  const map={active:'green',cooldown:'amber',disabled:'grey',error:'red'};
  return '<span class="badge '+(map[status]||'grey')+'">'+status+'</span>';
}
async function loadStatus(){
  try{ const s = await api('/admin/status');
    document.getElementById('sideStatus').textContent = 'v'+s.version+' · '+s.accounts+' account(s) · default '+s.default_model;
  }catch(e){}
}
async function loadOverview(){
  loadUpdateAndRouting();
  try{
    const w = document.getElementById('statWindow').value;
    const s = await api('/admin/stats?window='+w);
    document.getElementById('statCards').innerHTML =
      card('Requests', s.total, 'in '+s.window) +
      card('Errors', s.errors, (s.error_rate*100).toFixed(1)+'% error rate') +
      card('Avg latency', s.avg_latency_ms+' ms', 'max '+s.max_latency_ms+' ms');
    document.getElementById('byModel').innerHTML = s.by_model.map(r=>'<tr><td>'+r.model+'</td><td>'+r.requests+'</td></tr>').join('') || '<tr><td colspan="2">No requests yet</td></tr>';
    document.getElementById('byAccount').innerHTML = s.by_account.map(r=>'<tr><td>'+(r.account_id||'default')+'</td><td>'+r.requests+'</td></tr>').join('') || '<tr><td colspan="2">No requests yet</td></tr>';
  }catch(e){}
}
function card(label, value, hint){ return '<div class="card"><div class="label">'+label+'</div><div class="value">'+value+'</div><div class="hint">'+hint+'</div></div>'; }
async function loadAccounts(){
  try{
    const list = await api('/admin/accounts');
    document.getElementById('accountRows').innerHTML = list.map(a=>
      '<tr><td>'+esc(a.label)+'</td><td>'+badge(a.status)+'</td><td>'+a.requests+'</td><td>'+a.errors+'</td><td>'+a.tokens+'</td><td>'+(a.active_requests||0)+'</td><td>'+fmtTime(a.last_used)+'</td><td class="mono">'+esc(a.cookie_preview||'—')+'</td><td>'
      +'<button class="btn ghost" onclick="renewAccount(\''+a.id+'\')">Renew</button> '
      +'<button class="btn ghost" onclick="toggleAccount(\''+a.id+'\','+(!a.enabled)+')">'+(a.enabled?'Disable':'Enable')+'</button> '
      +'<button class="btn danger" onclick="deleteAccount(\''+a.id+'\')">Delete</button></td></tr>'
    ).join('') || '<tr><td colspan="9">No accounts yet — add one below, or set a global cookie file in config.</td></tr>';
  }catch(e){}
}
function esc(s){ return String(s==null?'':s).replace(/[&<>"]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
async function addAccount(){
  const body = {label: document.getElementById('accLabel').value.trim(),
    cookie: document.getElementById('accCookie').value.trim(),
    cookie_file: document.getElementById('accCookieFile').value.trim(),
    auth_user: document.getElementById('accAuthUser').value.trim()};
  if(!body.cookie && !body.cookie_file){ alert('Provide a cookie string or a cookie file path.'); return; }
  const res = await api('/admin/accounts', {method:'POST', body: JSON.stringify(body)});
  document.getElementById('accountNotice').style.display='block';
  document.getElementById('accountNotice').textContent = 'Account added: '+res.label+' ('+res.id+')';
  document.getElementById('accCookie').value=''; loadAccounts();
}
async function renewAccount(id){ await api('/admin/accounts/'+id+'/renew', {method:'POST'}); loadAccounts(); }
async function downloadExtension(){
  const res = await fetch('/admin/extension.zip', {headers: {'Authorization':'Bearer '+ADMIN_KEY}});
  if(!res.ok){ alert('Extension download failed (HTTP '+res.status+').'); return; }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = 'gemini-web2api-extension.zip'; a.click();
  URL.revokeObjectURL(url);
}
async function bulkImport(){
  const text = document.getElementById('bulkImport').value;
  if(!text.trim()){ alert('Paste at least one account line first.'); return; }
  const n = document.getElementById('accountNotice');
  try{
    const res = await fetch('/admin/accounts/import', {method:'POST', headers: headers(), body: JSON.stringify({text: text})}).then(r=>r.json());
    const errs = (res.errors||[]).map(e=>'Line '+e.line+': '+e.error).join('; ');
    n.style.display='block';
    n.textContent = 'Imported '+(res.created||[]).length+' account(s).' + (errs ? ' Errors — '+errs : '');
    document.getElementById('bulkImport').value='';
    loadAccounts();
  }catch(e){ n.style.display='block'; n.textContent='Bulk import failed — see the server log.'; }
}
async function captureCookies(){
  const n = document.getElementById('accountNotice');
  n.style.display='block'; n.textContent='Capturing cookies from your browser…';
  try{
    const res = await api('/admin/capture-cookies', {method:'POST', body: JSON.stringify({})});
    if(res.account){
      const v = res.validated===true ? 'signed-in check passed' : res.validated===false ? 'signed-in check failed' : 'signed-in check unknown';
      n.textContent = (res.already_exists ? 'Account already in pool: ' : 'Account added: ')+res.account.label+' ('+res.source+') — '+v;
      loadAccounts();
    } else {
      n.textContent = 'Capture failed: '+((res.error && res.error.message) || res.error || 'no complete cookie set found');
    }
  }catch(e){ n.textContent='Capture failed — see the server log.'; }
}
async function toggleAccount(id, enabled){ await api('/admin/accounts/'+id, {method:'PATCH', body: JSON.stringify({enabled: enabled})}); loadAccounts(); }
async function deleteAccount(id){ if(!confirm('Delete this account?')) return; await api('/admin/accounts/'+id, {method:'DELETE'}); loadAccounts(); }
let loadedKeys = [], editingKeyId = null;
function keyControlsText(k){
  const bits = [];
  if(k.allowed_models && k.allowed_models.length) bits.push(k.allowed_models.join(', '));
  if(k.requests_per_minute) bits.push(k.requests_per_minute + '/min');
  if(k.daily_request_budget) bits.push(k.daily_request_budget + '/day');
  if(k.expires_at) bits.push('expires ' + fmtTime(k.expires_at));
  return bits.join(' · ') || 'unlimited';
}
async function loadKeys(){
  try{
    loadedKeys = await api('/admin/keys');
    document.getElementById('keyRows').innerHTML = loadedKeys.map(k=>
      '<tr><td>'+esc(k.name)+'</td><td class="mono">'+k.prefix+'…</td><td>'+k.requests+'</td><td>'+fmtTime(k.last_used)+'</td><td>'+esc(keyControlsText(k))+'</td><td>'
      +(k.revoked?badge('disabled'):(k.enabled===false?badge('disabled'):badge('active')))+'</td><td>'
      +'<button class="btn ghost" onclick="editKey(\''+k.id+'\')">Edit controls</button> '
      +'<button class="btn ghost" onclick="revokeKey(\''+k.id+'\','+(!k.revoked)+')">'+(k.revoked?'Unrevoke':'Revoke')+'</button> '
      +'<button class="btn danger" onclick="deleteKey(\''+k.id+'\')">Delete</button></td></tr>'
    ).join('') || '<tr><td colspan="7">No keys yet — create one below.</td></tr>';
  }catch(e){}
}
function keyFormBody(){
  const expires = document.getElementById('keyExpires').value;
  return {name: document.getElementById('keyName').value.trim() || 'key',
    allowed_models: document.getElementById('keyModels').value.split(',').map(x=>x.trim()).filter(Boolean),
    requests_per_minute: document.getElementById('keyRpm').value ? Number(document.getElementById('keyRpm').value) : null,
    daily_request_budget: document.getElementById('keyDaily').value ? Number(document.getElementById('keyDaily').value) : null,
    expires_at: expires ? new Date(expires).toISOString() : null,
    enabled: document.getElementById('keyEnabled').value === 'true'};
}
function editKey(id){
  const k = loadedKeys.find(x=>x.id===id); if(!k) return;
  editingKeyId = id;
  document.getElementById('keyFormTitle').textContent = 'Edit key controls — ' + k.name;
  document.getElementById('keySaveBtn').textContent = 'Save controls';
  document.getElementById('keyCancelBtn').style.display = '';
  document.getElementById('keyName').value = k.name || '';
  document.getElementById('keyModels').value = (k.allowed_models||[]).join(', ');
  document.getElementById('keyRpm').value = k.requests_per_minute || '';
  document.getElementById('keyDaily').value = k.daily_request_budget || '';
  document.getElementById('keyEnabled').value = String(k.enabled !== false);
  document.getElementById('keyExpires').value = k.expires_at
    ? new Date((k.expires_at - new Date().getTimezoneOffset()*60)*1000).toISOString().slice(0,16) : '';
}
function cancelKeyEdit(){
  editingKeyId = null;
  document.getElementById('keyFormTitle').textContent = 'Create key';
  document.getElementById('keySaveBtn').textContent = 'Create key';
  document.getElementById('keyCancelBtn').style.display = 'none';
}
async function createKey(){
  const body = keyFormBody();
  const n = document.getElementById('keyNotice');
  if(editingKeyId){
    const res = await api('/admin/keys/'+editingKeyId, {method:'PATCH', body: JSON.stringify(body)});
    n.style.display='block';
    n.textContent = res.error ? ('Could not save: ' + res.error.message) : 'Key controls saved.';
    if(!res.error) cancelKeyEdit();
    loadKeys(); return;
  }
  const res = await api('/admin/keys', {method:'POST', body: JSON.stringify(body)});
  n.style.display='block';
  n.innerHTML = res.error ? esc('Could not create key: ' + res.error.message)
    : 'Key created — copy it now, it will not be shown again:<br><span class="mono">'+esc(res.key)+'</span>';
  loadKeys();
}
async function revokeKey(id, revoked){ await api('/admin/keys/'+id, {method:'PATCH', body: JSON.stringify({revoked: revoked})}); loadKeys(); }
async function changeAdminKey(){
  const v = document.getElementById('newAdminKey').value.trim();
  if(!v){ alert('Enter a new admin key first.'); return; }
  const res = await fetch('/admin/admin-key', {method:'POST', headers: headers(), body: JSON.stringify({admin_key: v})});
  if(res.status===401){ localStorage.removeItem('gw2a_admin_key'); ADMIN_KEY=''; showLogin('Admin key rejected — try again.'); return; }
  let data = {};
  try{ data = await res.json(); }catch(e){}
  if(!res.ok){ alert('Could not change the admin key: '+((data.error && data.error.message) || ('HTTP '+res.status))); return; }
  document.getElementById('newAdminKey').value='';
  localStorage.removeItem('gw2a_admin_key');
  ADMIN_KEY='';
  showLogin('Admin key changed. Enter the new admin key to continue.');
}
async function deleteKey(id){ if(!confirm('Delete this key?')) return; await api('/admin/keys/'+id, {method:'DELETE'}); loadKeys(); }
async function loadModels(){
  try{
    const res = await fetch('/v1/models').then(r=>r.json());
    document.getElementById('modelRows').innerHTML = res.data.map(m=>
      '<tr><td class="mono">'+m.id+'</td><td>'+esc(m.description||'')+'</td><td>'+(m.context_window||'').toLocaleString()+'</td><td>'+(m.max_output_tokens||'').toLocaleString()+'</td><td>'
      +(m.supports_image!==false?'<span class="badge green">image</span> ':'')
      +(m.supports_video!==false?'<span class="badge green">video</span> ':'')
      +(m.supports_pdf?'<span class="badge green">pdf</span> ':'')
      +(m.supports_audio?'<span class="badge green">audio</span> ':'')
      +(m.supports_files?'<span class="badge green">files</span>':'')
      +'</td><td class="mono">'+esc(m.base_url||'')+'</td></tr>'
    ).join('');
  }catch(e){}
}
async function loadLogs(){
  try{
    const status = document.getElementById('logStatus').value;
    const path = document.getElementById('logPath').value;
    const q = new URLSearchParams({limit: 50});
    if(status) q.set('status', status);
    if(path) q.set('path', path);
    const rows = await api('/admin/requests?'+q.toString());
    document.getElementById('logRows').innerHTML = rows.map(r=>
      '<tr><td>'+new Date(r.ts*1000).toLocaleTimeString()+'</td><td>'+r.method+'</td><td class="mono">'+esc(r.path)+'</td><td>'+esc(r.model||'—')+'</td><td>'+esc(r.account_id||'—')+'</td><td>'+r.status+'</td><td>'+Math.round(r.latency_ms)+' ms</td></tr>'
    ).join('') || '<tr><td colspan="7">No requests logged yet</td></tr>';
  }catch(e){}
}
async function loadConfig(){
  try{
    const c = await api('/admin/config');
    document.getElementById('configView').textContent = JSON.stringify(c, null, 2);
    document.getElementById('cfgDefaultModel').value = c.default_model || '';
    document.getElementById('cfgStrategy').value = c.account_strategy || 'round_robin';
    document.getElementById('cfgTemp').value = String(!!c.temporary_chats);
    document.getElementById('cfgConcurrency').value = c.account_max_concurrency ?? 4;
    document.getElementById('cfgQueueTimeout').value = c.account_queue_timeout_sec ?? 30;
    document.getElementById('cfgUpdateCheck').value = String(!!c.update_check_enabled);
  }catch(e){}
}
async function saveConfig(){
  const body = {default_model: document.getElementById('cfgDefaultModel').value.trim(),
    account_strategy: document.getElementById('cfgStrategy').value,
    temporary_chats: document.getElementById('cfgTemp').value === 'true',
    account_max_concurrency: Number(document.getElementById('cfgConcurrency').value),
    account_queue_timeout_sec: Number(document.getElementById('cfgQueueTimeout').value),
    update_check_enabled: document.getElementById('cfgUpdateCheck').value === 'true'};
  await api('/admin/config', {method:'PATCH', body: JSON.stringify(body)});
  loadConfig();
}
async function loadDiagnostics(){
  const network = document.getElementById('diagNetwork').checked;
  document.getElementById('diagView').textContent = 'Running…';
  try{
    const d = await api('/admin/diagnostics' + (network ? '' : '?network=false'));
    document.getElementById('diagView').textContent = JSON.stringify(d, null, 2);
    const w = document.getElementById('diagWarnings');
    w.style.display = (d.warnings||[]).length ? 'block' : 'none';
    w.textContent = (d.warnings||[]).join(' ');
  }catch(e){ document.getElementById('diagView').textContent = 'Diagnostics failed.'; }
}
async function loadAudit(){
  try{
    const rows = await api('/admin/audit?limit=100');
    document.getElementById('auditRows').innerHTML = rows.map(r=>{
      const detail = Object.assign({}, r); delete detail.ts; delete detail.event;
      return '<tr><td>'+new Date(r.ts*1000).toLocaleString()+'</td><td class="mono">'+esc(r.event)+'</td><td class="mono">'+esc(JSON.stringify(detail))+'</td></tr>';
    }).join('') || '<tr><td colspan="3">No admin changes recorded yet.</td></tr>';
  }catch(e){}
}
async function loadUpdateAndRouting(){
  try{
    const s = await api('/admin/status');
    const r = document.getElementById('routingNotice');
    r.style.display='block';
    r.textContent = 'Routing: ' + s.strategy + ' · ' + (s.active_requests||0) + ' request(s) in flight · max '
      + (s.max_concurrency || '∞') + ' per account · ' + s.healthy_accounts + '/' + s.accounts + ' accounts healthy';
  }catch(e){}
  try{
    const u = await api('/admin/update-check');
    if(u.enabled && u.update_available){
      const n = document.getElementById('updateNotice');
      n.style.display='block';
      n.textContent = 'A newer release (' + u.latest_version + ') is available for ' + u.repo
        + '. Nothing was downloaded — update manually when you are ready.';
    }
  }catch(e){}
}
async function viewSkill(name){
  try{
    const s = await api('/admin/skills/'+encodeURIComponent(name));
    document.getElementById('skillEditorName').value = s.name;
    document.getElementById('skillEditorContent').value = s.content || '';
    document.getElementById('skillNotice').textContent = s.builtin ? 'Built-in skill — instructions can be edited, execution stays in the server.' : '';
  }catch(e){}
}
function newSkill(){
  const name = document.getElementById('skillEditorName').value.trim() || 'my-skill';
  document.getElementById('skillEditorName').value = name;
  document.getElementById('skillEditorContent').value =
    '---\nname: ' + name + '\ndescription: What this skill does, in one line.\n---\n\n'
    + 'You are a focused helper. Do exactly what the input asks and return only the result.\n';
}
async function saveSkill(){
  const name = document.getElementById('skillEditorName').value.trim();
  const content = document.getElementById('skillEditorContent').value;
  const n = document.getElementById('skillNotice');
  if(!name || !content.trim()){ n.textContent = 'Name and SKILL.md content are both needed.'; return; }
  const res = await fetch('/admin/skills/'+encodeURIComponent(name),
    {method:'PUT', headers: headers(), body: JSON.stringify({content: content})}).then(r=>r.json()).catch(()=>({}));
  n.textContent = res.error ? ('Could not save: ' + res.error.message) : ('Saved skill ' + name + '.');
  loadSkills();
}
async function exportSettings(){
  const res = await fetch('/admin/settings/export', {headers: {'Authorization':'Bearer '+ADMIN_KEY}});
  if(!res.ok){ alert('Export failed (HTTP '+res.status+').'); return; }
  const blob = await res.blob(); const url = URL.createObjectURL(blob);
  const a = document.createElement('a'); a.href = url;
  a.download = 'gemini-web2api-settings.json'; a.click(); URL.revokeObjectURL(url);
}
async function importSettings(){
  const f = document.getElementById('settingsFile').files[0];
  const n = document.getElementById('settingsNotice');
  if(!f){ n.textContent = 'Choose a settings JSON file first.'; return; }
  let bundle;
  try{ bundle = JSON.parse(await f.text()); }catch(e){ n.textContent = 'That file is not valid JSON.'; return; }
  const res = await fetch('/admin/settings/import',
    {method:'POST', headers: headers(), body: JSON.stringify(bundle)}).then(r=>r.json()).catch(()=>({}));
  n.textContent = res.error ? ('Import failed: ' + res.error.message)
    : ('Imported config fields: ' + (res.config_fields||[]).length + ', skills: ' + (res.skills||[]).join(', ') + ', presets: ' + res.presets + '.');
  loadConfig(); loadSkills();
}
if(ADMIN_KEY){ showApp(); } else { showLogin(); }
</script>
</body>
</html>
"""


DOCS_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>gemini-web2api — API docs &amp; playground</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--panel2:#1e222c;--border:#2a2f3a;--text:#e6e9ef;--muted:#9aa3b2;--accent:#4f8cff;--green:#3fb68b;--red:#e5534b}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,"Segoe UI",Roboto,sans-serif;padding:24px;max-width:1000px;margin:0 auto}
a{color:var(--accent);text-decoration:none}
h1{font-size:20px} h1 span{color:var(--accent)} h2{font-size:16px;margin:24px 0 8px}
.sub{color:var(--muted);margin:4px 0 16px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px;margin-bottom:16px}
label{display:block;color:var(--muted);font-size:12px;margin:12px 0 4px}
input,select,textarea{width:100%;background:var(--panel2);border:1px solid var(--border);color:var(--text);border-radius:8px;padding:8px 10px;font-size:13px}
.row{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:640px){.row{grid-template-columns:1fr}}
button{background:var(--accent);color:#fff;border:none;border-radius:8px;padding:8px 14px;cursor:pointer;font-size:13px}
button.ghost{background:var(--panel2);color:var(--text);border:1px solid var(--border)}
button:disabled{opacity:.5}
pre{background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:12px;overflow:auto;font-size:12px;white-space:pre-wrap;word-break:break-word;max-height:420px}
.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px}
.toolbar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:12px 0}
.toolbar label{margin:0}
table{width:100%;border-collapse:collapse} th,td{padding:7px 10px;border-bottom:1px solid var(--border);text-align:left;font-size:13px}
th{color:var(--muted)} .err{color:var(--red)} .ok{color:var(--green)}
</style>
</head>
<body>
<h1>gemini-<span>web2api</span> — API docs &amp; playground</h1>
<p class="sub">OpenAI-compatible Gemini on this machine. Machine-readable spec:
<a href="/openapi.json">/openapi.json</a> · <a href="/chat">Chat</a> · <a href="/dashboard">Dashboard</a>.
Your API key is kept only in this browser's localStorage — it is never sent anywhere except this server,
and the copy-paste snippets below always show a placeholder, never a real key.</p>

<div class="card">
  <h2 style="margin-top:0">Try it</h2>
  <div class="row">
    <div><label for="modelSelect">Model</label>
      <select id="modelSelect"><option value="gemini-4-neon">gemini-4-neon</option></select></div>
    <div><label for="apiKey">API key (browser only)</label>
      <input id="apiKey" type="password" placeholder="gw2a-… or sk-…" autocomplete="off"></div>
  </div>
  <div class="row">
    <div><label for="mode">Call</label>
      <select id="mode">
        <option value="chat">POST /v1/chat/completions</option>
        <option value="chat-tools">Chat + example tool (skills can join in)</option>
        <option value="skill-web-fetch">POST /v1/skills/web-fetch</option>
        <option value="skill-delegate">POST /v1/skills/delegate</option>
        <option value="models">GET /v1/models</option>
        <option value="skills">GET /v1/skills</option>
      </select></div>
    <div><label for="baseUrl">Base URL for clients</label>
      <input id="baseUrl" class="mono" readonly></div>
  </div>
  <label for="prompt">Prompt / input (for delegate: one subtask per line; for web-fetch: a public URL)</label>
  <textarea id="prompt" rows="3">Say hello in one short sentence.</textarea>
  <div class="toolbar">
    <button id="sendBtn" onclick="run(false)">Send</button>
    <button id="streamBtn" class="ghost" onclick="run(true)">Send (streaming)</button>
    <span id="status" class="sub" style="margin:0" role="status" aria-live="polite"></span>
  </div>
  <label>Output</label>
  <pre id="output" aria-live="polite">Nothing sent yet.</pre>
</div>

<div class="card">
  <h2 style="margin-top:0">Copy-paste snippets</h2>
  <p class="sub">Correct address for this server, placeholder key. Pick a language, then Copy.</p>
  <div class="toolbar" role="tablist" aria-label="Snippet language">
    <button class="ghost" onclick="showSnippet('powershell')">PowerShell</button>
    <button class="ghost" onclick="showSnippet('curl')">curl</button>
    <button class="ghost" onclick="showSnippet('python')">Python</button>
    <button class="ghost" onclick="showSnippet('js')">JavaScript</button>
    <button onclick="copySnippet()">Copy</button>
    <span id="copied" class="sub" style="margin:0"></span>
  </div>
  <pre id="snippet"></pre>
</div>

<div class="card">
  <h2 style="margin-top:0">Endpoints</h2>
  <div id="endpointList" class="sub">Loading /openapi.json…</div>
  <h2>Attachments</h2>
  <p class="sub">Chat content parts accept <span class="mono">image_url</span>, <span class="mono">video_url</span>,
  <span class="mono">file</span> / <span class="mono">input_file</span> / <span class="mono">document</span> /
  <span class="mono">file_url</span> (PDF uploaded; txt/md/csv/json/code inlined into the prompt) and
  <span class="mono">input_audio</span> (mp3/wav/ogg/m4a), as base64 data URLs or public URLs.
  Private/loopback URLs are refused, and oversize or unsupported files get a clear 400.</p>
  <h2>Keys, limits, routing</h2>
  <p class="sub">Dashboard-created keys can carry a model allowlist, requests-per-minute, a daily budget and an
  expiry (403/429/401 with a JSON error). Send <span class="mono">"user": "someone"</span> and set the account
  strategy to <span class="mono">affinity</span> to keep one client on one Gemini account.</p>
</div>

<script>
const KEY = 'gw2a_api_key';
const $ = (id) => document.getElementById(id);
const origin = location.origin;
let snippetKind = 'powershell';
$('apiKey').value = localStorage.getItem(KEY) || '';
$('baseUrl').value = origin + '/v1';
$('apiKey').addEventListener('change', () => { localStorage.setItem(KEY, $('apiKey').value.trim()); loadModels(); });
$('modelSelect').addEventListener('change', () => showSnippet(snippetKind));
function esc(s){ return String(s==null?'':s).replace(/[&<>"]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function headers(){ const h = {'Content-Type':'application/json'}; const k = $('apiKey').value.trim(); if(k) h['Authorization'] = 'Bearer ' + k; return h; }
async function loadModels(){
  try{
    const r = await fetch('/v1/models', {headers: headers()});
    if(!r.ok) return;
    const j = await r.json();
    const prev = $('modelSelect').value;
    $('modelSelect').innerHTML = (j.data||[]).map(m=>'<option value="'+esc(m.id)+'">'+esc(m.id)+'</option>').join('');
    if((j.data||[]).some(m=>m.id===prev)) $('modelSelect').value = prev;
    showSnippet(snippetKind);
  }catch(e){}
}
async function loadEndpoints(){
  try{
    const spec = await (await fetch('/openapi.json')).json();
    const rows = [];
    Object.keys(spec.paths).sort().forEach(path=>{
      Object.keys(spec.paths[path]).forEach(method=>{
        rows.push('<tr><td class="mono">'+esc(method.toUpperCase())+'</td><td class="mono">'+esc(path)+'</td><td>'+esc(spec.paths[path][method].summary||'')+'</td></tr>');
      });
    });
    $('endpointList').innerHTML = '<table><thead><tr><th>Method</th><th>Path</th><th>What</th></tr></thead><tbody>'+rows.join('')+'</tbody></table>';
  }catch(e){ $('endpointList').textContent = 'Could not load /openapi.json.'; }
}
function requestFor(stream){
  const mode = $('mode').value, model = $('modelSelect').value, text = $('prompt').value.trim();
  if(mode === 'models') return {method:'GET', url:'/v1/models'};
  if(mode === 'skills') return {method:'GET', url:'/v1/skills'};
  if(mode === 'skill-web-fetch') return {method:'POST', url:'/v1/skills/web-fetch', body:{args:{url:text}}};
  if(mode === 'skill-delegate') return {method:'POST', url:'/v1/skills/delegate',
    body:{model:model, args:{subtasks:text.split('\n').filter(Boolean).map(t=>({task:t}))}}};
  const body = {model:model, messages:[{role:'user', content:text}], stream:!!stream};
  if(mode === 'chat-tools') body.tools = [{type:'function', function:{name:'get_weather',
    description:'Get the weather for a city',
    parameters:{type:'object', properties:{city:{type:'string'}}, required:['city']}}}];
  return {method:'POST', url:'/v1/chat/completions', body:body, stream:!!stream};
}
async function run(stream){
  const req = requestFor(stream);
  $('output').textContent = '…'; $('status').textContent = req.method + ' ' + req.url;
  $('sendBtn').disabled = $('streamBtn').disabled = true;
  const started = Date.now();
  try{
    const res = await fetch(req.url, {method:req.method, headers:headers(),
      body: req.body ? JSON.stringify(req.body) : undefined});
    $('status').innerHTML = req.method + ' ' + esc(req.url) + ' → HTTP ' + res.status +
      ' in ' + (Date.now()-started) + ' ms';
    if(req.stream && res.ok && res.body){
      const reader = res.body.getReader(); const decoder = new TextDecoder();
      let buf = '', full = '';
      for(;;){
        const chunk = await reader.read(); if(chunk.done) break;
        buf += decoder.decode(chunk.value, {stream:true});
        let idx;
        while((idx = buf.indexOf('\n\n')) >= 0){
          const event = buf.slice(0, idx); buf = buf.slice(idx+2);
          event.split('\n').forEach(line=>{
            if(!line.startsWith('data:')) return;
            const data = line.slice(5).trim(); if(data === '[DONE]') return;
            try{
              const j = JSON.parse(data);
              if(j.error) full += '\n[error] ' + (j.error.message || JSON.stringify(j.error));
              const d = j.choices && j.choices[0] && j.choices[0].delta;
              if(d && d.content) full += d.content;
              if(d && d.tool_calls) full += '\n[tool_calls] ' + JSON.stringify(d.tool_calls, null, 2);
            }catch(e){}
          });
          $('output').textContent = full || '…';
        }
      }
      $('output').textContent = full || '(empty stream)';
      return;
    }
    const text = await res.text();
    try{ $('output').textContent = JSON.stringify(JSON.parse(text), null, 2); }
    catch(e){ $('output').textContent = text; }
    if(!res.ok) $('output').textContent = 'HTTP ' + res.status + '\n' + $('output').textContent;
  }catch(e){
    $('output').innerHTML = '<span class="err">Request failed: ' + esc(e && e.message ? e.message : e) + '</span>';
  }finally{ $('sendBtn').disabled = $('streamBtn').disabled = false; }
}
function snippets(){
  const model = $('modelSelect').value;
  const url = origin + '/v1/chat/completions';
  return {
powershell: [
'$headers = @{ Authorization = "Bearer YOUR_API_KEY"; "Content-Type" = "application/json" }',
'$body = @{',
'  model = "' + model + '"',
'  messages = @(@{ role = "user"; content = "Say hello" })',
'} | ConvertTo-Json -Depth 5',
'Invoke-RestMethod -Method Post -Uri "' + url + '" -Headers $headers -Body $body',
'',
'# Any OpenAI client works too:  base URL ' + origin + '/v1   model ' + model].join('\n'),
curl: [
'curl ' + url + ' \\',
'  -H "Authorization: Bearer YOUR_API_KEY" \\',
'  -H "Content-Type: application/json" \\',
'  -d \'{"model":"' + model + '","messages":[{"role":"user","content":"Say hello"}]}\''].join('\n'),
python: [
'# pip install openai   (or use urllib — this server needs no SDK)',
'from openai import OpenAI',
'',
'client = OpenAI(base_url="' + origin + '/v1", api_key="YOUR_API_KEY")',
'reply = client.chat.completions.create(',
'    model="' + model + '",',
'    messages=[{"role": "user", "content": "Say hello"}],',
')',
'print(reply.choices[0].message.content)'].join('\n'),
js: [
'const res = await fetch("' + url + '", {',
'  method: "POST",',
'  headers: { "Authorization": "Bearer YOUR_API_KEY", "Content-Type": "application/json" },',
'  body: JSON.stringify({',
'    model: "' + model + '",',
'    messages: [{ role: "user", content: "Say hello" }],',
'  }),',
'});',
'const data = await res.json();',
'console.log(data.choices[0].message.content);'].join('\n')};
}
function showSnippet(kind){ snippetKind = kind; $('snippet').textContent = snippets()[kind]; $('copied').textContent = ''; }
async function copySnippet(){
  try{ await navigator.clipboard.writeText($('snippet').textContent); $('copied').textContent = 'Copied.'; }
  catch(e){ $('copied').textContent = 'Copy blocked by the browser — select the text instead.'; }
}
showSnippet('powershell');
loadModels();
loadEndpoints();
</script>
</body>
</html>
"""


CHAT_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>gemini-web2api — Chat</title>
<link rel="manifest" href="/manifest.webmanifest">
<meta name="theme-color" content="#0f1115">
<style>
:root{--bg:#0f1115;--panel:#171a21;--panel2:#1e222c;--border:#2a2f3a;--text:#e6e9ef;--muted:#9aa3b2;--accent:#4f8cff;--green:#3fb68b;--red:#e5534b}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,"Segoe UI",Roboto,sans-serif;height:100vh;display:flex;flex-direction:column}
header{background:var(--panel);border-bottom:1px solid var(--border);padding:12px 16px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
header h1{font-size:16px;margin-right:8px}
header h1 span{color:var(--accent)}
header a{color:var(--accent);text-decoration:none;font-size:13px}
header label{color:var(--muted);font-size:12px}
select,input,textarea{background:var(--panel2);border:1px solid var(--border);color:var(--text);border-radius:8px;padding:8px 10px;font-size:13px}
select{min-width:200px}
#apiKey{width:220px}
button{background:var(--accent);color:#fff;border:none;border-radius:8px;padding:8px 14px;cursor:pointer;font-size:13px}
button:disabled{opacity:.5;cursor:default}
button.ghost{background:var(--panel2);color:var(--text);border:1px solid var(--border)}
#hint{background:rgba(210,153,34,.12);border:1px solid rgba(210,153,34,.5);border-radius:8px;padding:10px 14px;margin:12px 16px 0;font-size:13px;display:none}
#hint a{color:var(--accent)}
#messages{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:12px;max-width:900px;width:100%;margin:0 auto}
.msg{max-width:85%;padding:10px 14px;border-radius:12px;white-space:pre-wrap;word-break:break-word}
.msg .role{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.5px;margin-bottom:4px}
.msg.user{align-self:flex-end;background:#24406b}
.msg.assistant{align-self:flex-start;background:var(--panel);border:1px solid var(--border)}
.msg.error{align-self:flex-start;background:rgba(229,83,75,.12);border:1px solid rgba(229,83,75,.5)}
.msg.streaming{opacity:.85}
#composer{border-top:1px solid var(--border);padding:12px 16px;display:flex;gap:10px;max-width:900px;width:100%;margin:0 auto}
#composer textarea{flex:1;resize:none;min-height:44px}
.empty{color:var(--muted);text-align:center;margin-top:40px}
body.light{--bg:#f4f6fa;--panel:#ffffff;--panel2:#eef1f6;--border:#d5dbe6;--text:#17202e;--muted:#5b6779}
body.light .msg.user{background:#d7e5ff}
#chatTools{padding:8px 16px 0;display:flex;gap:8px;max-width:900px;width:100%;margin:0 auto;flex-wrap:wrap;align-items:center}
#chatTools details{flex:1 1 100%}
#chatTools summary{color:var(--muted);cursor:pointer;font-size:13px;padding:4px 0}
#chatTools textarea{width:100%;margin-top:6px}
.msg .actions{margin-top:6px;display:flex;gap:6px}
.msg .actions button{padding:3px 9px;font-size:11px}
button:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@media(max-width:640px){.msg{max-width:96%} select{min-width:140px} #apiKey{width:150px} header{padding:10px}}
</style>
</head>
<body>
<header>
  <h1>gemini-<span>web2api</span> chat</h1>
  <a href="/dashboard">Dashboard</a>
  <label for="modelSelect">Model</label>
  <select id="modelSelect"><option value="gemini-4-neon">gemini-4-neon</option></select>
  <label for="apiKey">API key</label>
  <input id="apiKey" type="password" placeholder="gw2a-… (optional if auth is off)" autocomplete="off">
  <button class="ghost" onclick="clearChat()">Clear / New chat</button>
  <a href="/docs">API docs</a>
  <button class="ghost" id="themeBtn" onclick="toggleTheme()" aria-label="Toggle light or dark theme">Light</button>
</header>
<div id="hint">No API key set. If this server has API keys configured, create one on the
<a href="/dashboard">dashboard under API Keys</a>, paste it above, and it will be saved in this browser.</div>
<div id="modelBase" class="mono" style="padding:8px 16px 0;color:var(--muted);font-size:12px"></div>
<div id="chatTools">
  <input id="chatSearch" type="search" placeholder="Search this conversation… (Ctrl+/)" aria-label="Search this conversation" style="flex:1;min-width:170px">
  <button class="ghost" onclick="regenerate()" title="Drop the last reply and ask again">Regenerate</button>
  <button class="ghost" onclick="editLast()" title="Put your last message back in the box">Edit last</button>
  <button class="ghost" onclick="exportChat()">Export JSON</button>
  <label class="ghost" style="border:1px solid var(--border);background:var(--panel2);border-radius:8px;padding:7px 12px;cursor:pointer;font-size:13px">Import JSON
    <input id="importFile" type="file" accept=".json,application/json" style="display:none"></label>
  <span id="tokenEstimate" style="color:var(--muted);font-size:12px" role="status"></span>
  <details>
    <summary>System prompt &amp; presets (saved in this browser)</summary>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:6px">
      <label for="presetSelect" style="color:var(--muted);font-size:12px">Preset</label>
      <select id="presetSelect" style="min-width:170px"></select>
      <button class="ghost" onclick="applyPreset()">Use preset</button>
      <button class="ghost" onclick="savePreset()">Save current as preset</button>
      <button class="ghost" onclick="deletePreset()">Delete preset</button>
    </div>
    <label for="systemPrompt" style="color:var(--muted);font-size:12px">System prompt sent with every message</label>
    <textarea id="systemPrompt" rows="3" placeholder="e.g. You are a terse senior engineer. Answer with code first."></textarea>
    <p style="color:var(--muted);font-size:12px;margin-top:6px">Shortcuts: Enter send · Shift+Enter new line · Ctrl+Enter send · Ctrl+/ search · Esc clear search · Ctrl+Shift+R regenerate. Attach images, video, PDF, audio, or text/code files below.</p>
  </details>
</div>
<div id="messages" aria-live="polite" aria-label="Conversation"><div class="empty">Ask anything — replies stream in live.</div></div>
<div id="attachRow" style="border-top:1px solid var(--border);padding:10px 16px 0;display:flex;gap:10px;max-width:900px;width:100%;margin:0 auto;flex-wrap:wrap;align-items:center">
  <label style="color:var(--muted);font-size:12px">Attach</label>
  <input type="file" id="attachFile" accept="image/*,video/*,audio/*,.pdf,.txt,.md,.csv,.json,.xml,.html,.yaml,.yml,.toml,.py,.js,.ts,.java,.c,.cpp,.css,.sh,.ps1,.sql,.log" style="max-width:260px">
  <input id="attachUrl" placeholder="…or paste a public image/video/PDF/audio/text URL" style="flex:1;min-width:200px">
  <span id="attachName" style="color:var(--muted);font-size:12px"></span>
</div>
<div id="composer">
  <textarea id="input" rows="2" placeholder="Type a message… (Enter to send)"></textarea>
  <button id="sendBtn" onclick="send()">Send</button>
</div>
<script>
const KEY = 'gw2a_api_key', HIST = 'gw2a_chat_history';
const PREFERRED = ['gemini-4-neon','gemini-4-carbon','gemini-4-hydrogen','gemini-4-argon'];
const modelSelect = document.getElementById('modelSelect');
const keyInput = document.getElementById('apiKey');
const input = document.getElementById('input');
const sendBtn = document.getElementById('sendBtn');
const messagesEl = document.getElementById('messages');
const hintEl = document.getElementById('hint');
const attachFile = document.getElementById('attachFile');
const attachUrl = document.getElementById('attachUrl');
const attachName = document.getElementById('attachName');
const modelBaseEl = document.getElementById('modelBase');
let modelBaseUrls = {};
let history = [];
try { history = JSON.parse(localStorage.getItem(HIST) || '[]'); } catch(e) { history = []; }
keyInput.value = localStorage.getItem(KEY) || '';
let streaming = false;

function esc(s){ return String(s==null?'':s).replace(/[&<>"]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function refreshHint(){ hintEl.style.display = keyInput.value.trim() ? 'none' : 'block'; }
keyInput.addEventListener('change', ()=>{ localStorage.setItem(KEY, keyInput.value.trim()); refreshHint(); loadModels(); });
function headers(){ const h = {'Content-Type':'application/json'}; const k = keyInput.value.trim(); if(k) h['Authorization'] = 'Bearer '+k; return h; }
function render(){
  const q = (document.getElementById('chatSearch').value || '').trim().toLowerCase();
  const chars = history.reduce((n,m)=>n + String(m.content||'').length, 0)
    + (document.getElementById('systemPrompt').value || '').length;
  const tokens = Math.max(0, Math.round(chars / 4));
  document.getElementById('tokenEstimate').textContent = history.length
    ? ('~' + tokens.toLocaleString() + ' tokens of 1,048,576 (' + (tokens/10485.76).toFixed(1) + '%)') : '';
  if(!history.length){ messagesEl.innerHTML = '<div class="empty">Ask anything — replies stream in live.</div>'; return; }
  const shown = history.map((m,i)=>({m:m, i:i}))
    .filter(x=>!q || String(x.m.content||'').toLowerCase().includes(q));
  messagesEl.innerHTML = shown.length ? shown.map(x=>
    '<div class="msg '+x.m.role+'"><div class="role">'+esc(x.m.role)+'</div>'+esc(x.m.content)
    + '<div class="actions"><button class="ghost" onclick="copyMessage('+x.i+')" aria-label="Copy this message">Copy</button></div></div>'
  ).join('') : '<div class="empty">No messages match that search.</div>';
  if(!q) messagesEl.scrollTop = messagesEl.scrollHeight;
}
async function copyMessage(i){
  try{ await navigator.clipboard.writeText(String((history[i]||{}).content || '')); }
  catch(e){ showError('Copy was blocked by the browser.'); }
}
function regenerate(){
  if(streaming) return;
  while(history.length && history[history.length-1].role === 'assistant') history.pop();
  const last = history.pop();
  if(!last || last.role !== 'user'){ if(last) history.push(last); return; }
  saveHistory(); render();
  input.value = String(last.content || '').replace(/\n\[Attached [^\]]*\]$/, '');
  send();
}
function editLast(){
  if(streaming) return;
  let i = history.length - 1;
  while(i >= 0 && history[i].role !== 'user') i--;
  if(i < 0) return;
  const text = String(history[i].content || '').replace(/\n\[Attached [^\]]*\]$/, '');
  history = history.slice(0, i);
  saveHistory(); render();
  input.value = text; input.focus();
}
function exportChat(){
  const bundle = {format:'gemini-web2api-chat', format_version:1,
    exported_at:new Date().toISOString(), model:modelSelect.value,
    system_prompt:document.getElementById('systemPrompt').value, history:history};
  const url = URL.createObjectURL(new Blob([JSON.stringify(bundle, null, 2)], {type:'application/json'}));
  const a = document.createElement('a'); a.href = url;
  a.download = 'gemini-web2api-chat.json'; a.click(); URL.revokeObjectURL(url);
}
async function importChat(file){
  try{
    const data = JSON.parse(await file.text());
    const rows = Array.isArray(data) ? data : data.history;
    if(!Array.isArray(rows)) throw new Error('no history list in that file');
    history = rows.filter(m=>m && (m.role==='user' || m.role==='assistant')
      && typeof m.content === 'string').slice(-200);
    if(data.system_prompt) setSystemPrompt(String(data.system_prompt));
    saveHistory(); render();
  }catch(e){ showError('Could not import that chat — ' + (e && e.message ? e.message : e)); }
}
function setSystemPrompt(text){
  document.getElementById('systemPrompt').value = text;
  localStorage.setItem('gw2a_system_prompt', text);
}
const BUILTIN_PRESETS = [
  {name:'Default (none)', system_prompt:''},
  {name:'Concise', system_prompt:'Answer briefly and directly. No preamble, no filler.'},
  {name:'Senior engineer', system_prompt:'You are a senior engineer. Give working code first, then the trade-offs and the failure modes.'},
  {name:'Teacher', system_prompt:'Explain step by step with a small example, then check understanding with one question.'},
  {name:'Editor', system_prompt:'Edit for clarity and precision. Show the revised text first, then a short list of what changed.'}];
function userPresets(){
  try{ return JSON.parse(localStorage.getItem('gw2a_presets') || '[]'); }catch(e){ return []; }
}
function refreshPresets(){
  const all = BUILTIN_PRESETS.concat(userPresets());
  document.getElementById('presetSelect').innerHTML =
    all.map((p,i)=>'<option value="'+i+'">'+esc(p.name)+'</option>').join('');
  return all;
}
function applyPreset(){
  const p = refreshPresets()[Number(document.getElementById('presetSelect').value)];
  if(p){ setSystemPrompt(p.system_prompt || ''); render(); }
}
function savePreset(){
  const name = prompt('Preset name?'); if(!name) return;
  const rows = userPresets().filter(p=>p.name !== name);
  rows.push({name:name.slice(0,80), system_prompt:document.getElementById('systemPrompt').value});
  localStorage.setItem('gw2a_presets', JSON.stringify(rows.slice(-50)));
  refreshPresets();
}
function deletePreset(){
  const all = refreshPresets();
  const p = all[Number(document.getElementById('presetSelect').value)];
  if(!p || BUILTIN_PRESETS.some(b=>b.name===p.name)) return;
  localStorage.setItem('gw2a_presets', JSON.stringify(userPresets().filter(x=>x.name!==p.name)));
  refreshPresets();
}
function applyTheme(theme){
  document.body.classList.toggle('light', theme === 'light');
  document.getElementById('themeBtn').textContent = theme === 'light' ? 'Dark' : 'Light';
  localStorage.setItem('gw2a_theme', theme);
}
function toggleTheme(){
  applyTheme(document.body.classList.contains('light') ? 'dark' : 'light');
}
function saveHistory(){ try{ localStorage.setItem(HIST, JSON.stringify(history.slice(-50))); }catch(e){} }
function clearChat(){ if(!confirm('Clear this conversation?')) return; history = []; saveHistory(); render(); }
attachFile.addEventListener('change', ()=>{
  const f = attachFile.files && attachFile.files[0];
  attachName.textContent = f ? ('Attached: ' + f.name + ' (' + (f.type || 'file') + ')') : '';
  if(f) attachUrl.value = '';
});
attachUrl.addEventListener('input', ()=>{
  if(attachUrl.value.trim()){ attachFile.value = ''; attachName.textContent = ''; }
});
function readFileAsDataURL(file){
  return new Promise((resolve, reject)=>{
    const r = new FileReader();
    r.onload = ()=>resolve(r.result);
    r.onerror = ()=>reject(new Error('Could not read the attached file.'));
    r.readAsDataURL(file);
  });
}
const VIDEO_EXTS = ['.mp4','.webm','.mov','.mpeg','.mpg','.avi'];
function isVideoTarget(nameOrUrl){
  const s = String(nameOrUrl || '').toLowerCase().split('?')[0];
  if(s.startsWith('data:video/')) return true;
  if(s.startsWith('data:image/')) return false;
  return VIDEO_EXTS.some(ext=>s.endsWith(ext));
}
async function buildUserMessage(text){
  // Returns {message, label}: the message object for the API call
  // (string, or a parts list when media is attached) and a short
  // label stored in the local history instead of the raw data URL.
  const file = attachFile.files && attachFile.files[0];
  const url = attachUrl.value.trim();
  if(file){
    const dataUrl = await readFileAsDataURL(file);
    const type = file.type || '';
    let part, kind;
    if(type.startsWith('video/') || isVideoTarget(file.name)){
      kind = 'video'; part = {type:'video_url', video_url:{url: dataUrl}};
    } else if(type.startsWith('image/')){
      kind = 'image'; part = {type:'image_url', image_url:{url: dataUrl}};
    } else {
      // PDF / audio are uploaded server-side; text and code are inlined.
      kind = type.startsWith('audio/') ? 'audio' : (file.name.toLowerCase().endsWith('.pdf') ? 'PDF' : 'file');
      part = {type:'file', file:{filename: file.name, file_data: dataUrl}};
    }
    return {message: {role:'user', content: [{type:'text', text: text}, part]},
            label: 'Attached ' + kind + ': ' + file.name};
  }
  if(url){
    const path = url.toLowerCase().split('?')[0];
    const isFile = /\.(pdf|mp3|wav|ogg|m4a|txt|md|csv|json|xml|html|ya?ml|toml|py|js|ts|java|c|cpp|css|sh|ps1|sql|log)$/.test(path);
    const part = isVideoTarget(url) ? {type:'video_url', video_url:{url: url}}
      : isFile ? {type:'file_url', file_url:{url: url},
                  filename: decodeURIComponent(path.split('/').pop() || 'attachment')}
      : {type:'image_url', image_url:{url: url}};
    return {message: {role:'user', content: [{type:'text', text: text}, part]},
            label: 'Attached ' + (isVideoTarget(url) ? 'video' : isFile ? 'file' : 'image') + ' URL: ' + url};
  }
  return {message: {role:'user', content: text}, label: null};
}
async function loadModels(){
  let ids = [];
  try{
    const r = await fetch('/v1/models', {headers: headers()});
    if(r.ok){ const j = await r.json(); ids = (j.data||[]).map(m=>m.id); modelBaseUrls = {}; (j.data||[]).forEach(m=>{ if(m.base_url) modelBaseUrls[m.id] = m.base_url; }); }
  }catch(e){ /* offline / unauthorised: fall back to the Gemini 4 list */ }
  if(!ids.length) ids = PREFERRED.slice();
  ids.sort((a,b)=>{
    const ia = PREFERRED.indexOf(a), ib = PREFERRED.indexOf(b);
    if(ia>=0 || ib>=0) return (ia<0?99:ia) - (ib<0?99:ib);
    return a.localeCompare(b);
  });
  const prev = modelSelect.value;
  modelSelect.innerHTML = ids.map(id=>'<option value="'+esc(id)+'">'+esc(id)+'</option>').join('');
  modelSelect.value = ids.includes(prev) ? prev : 'gemini-4-neon';
  refreshModelBase();
}
function refreshModelBase(){
  const base = modelBaseUrls[modelSelect.value] || '';
  modelBaseEl.textContent = base ? ('Base URL: ' + base + '  ·  model: ' + modelSelect.value) : '';
}
modelSelect.addEventListener('change', refreshModelBase);
function showError(text){
  const div = document.createElement('div');
  div.className = 'msg error';
  div.innerHTML = '<div class="role">error</div>' + esc(text);
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}
async function send(){
  if(streaming) return;
  const text = input.value.trim();
  if(!text) return;
  let userMsg, label;
  try{
    const built = await buildUserMessage(text);
    userMsg = built.message; label = built.label;
  }catch(e){
    showError('Could not attach the file — ' + (e && e.message ? e.message : e));
    return;
  }
  // History keeps a short label instead of the raw data URL; the API
  // call below carries the real attachment for this turn only.
  history.push({role:'user', content: label ? (text + '\n[' + label + ']') : text});
  input.value = '';
  attachFile.value = ''; attachUrl.value = ''; attachName.textContent = '';
  render(); saveHistory();
  streaming = true; sendBtn.disabled = true;
  const bubble = document.createElement('div');
  bubble.className = 'msg assistant streaming';
  bubble.innerHTML = '<div class="role">assistant</div><span></span>';
  messagesEl.appendChild(bubble);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  const span = bubble.querySelector('span');
  let full = '';
  try{
    const res = await fetch('/v1/chat/completions', {
      method:'POST', headers: headers(),
      body: JSON.stringify({model: modelSelect.value,
        messages: (document.getElementById('systemPrompt').value.trim()
          ? [{role:'system', content: document.getElementById('systemPrompt').value.trim()}] : [])
          .concat(history.slice(0, -1), [userMsg]), stream: true}),
    });
    if(!res.ok){
      let detail = res.statusText;
      try{ const j = await res.json(); detail = (j.error && j.error.message) || detail; }catch(e){}
      throw new Error('HTTP ' + res.status + ': ' + detail);
    }
    if(!res.body) throw new Error('Streaming is not supported by this browser.');
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    for(;;){
      const {done, value} = await reader.read();
      if(done) break;
      buf += decoder.decode(value, {stream:true});
      let idx;
      while((idx = buf.indexOf('\n\n')) >= 0){
        const event = buf.slice(0, idx); buf = buf.slice(idx+2);
        for(const line of event.split('\n')){
          if(!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if(data === '[DONE]') break;
          let j;
          try{ j = JSON.parse(data); }catch(e){ continue; }
          if(j.error) throw new Error(j.error.message || 'Upstream error');
          const d = j.choices && j.choices[0] && j.choices[0].delta;
          if(d && d.content){ full += d.content; span.textContent = full; messagesEl.scrollTop = messagesEl.scrollHeight; }
        }
      }
    }
    bubble.remove();
    if(full){ history.push({role:'assistant', content:full}); saveHistory(); }
    render();
  }catch(e){
    bubble.remove();
    showError('Could not get a reply — ' + (e && e.message ? e.message : e) +
      (keyInput.value.trim() ? '' : ' (No API key set — add one above.)'));
  }finally{
    streaming = false; sendBtn.disabled = false; input.focus();
  }
}
input.addEventListener('keydown', (e)=>{ if(e.key === 'Enter' && !e.shiftKey){ e.preventDefault(); send(); } });
document.getElementById('chatSearch').addEventListener('input', render);
document.getElementById('systemPrompt').value = localStorage.getItem('gw2a_system_prompt') || '';
document.getElementById('systemPrompt').addEventListener('change', (e)=>{ setSystemPrompt(e.target.value); render(); });
document.getElementById('importFile').addEventListener('change', (e)=>{
  if(e.target.files[0]) importChat(e.target.files[0]); e.target.value = ''; });
document.addEventListener('keydown', (e)=>{
  if((e.ctrlKey || e.metaKey) && e.key === '/'){ e.preventDefault(); document.getElementById('chatSearch').focus(); }
  else if((e.ctrlKey || e.metaKey) && e.key === 'Enter'){ e.preventDefault(); send(); }
  else if((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 'r'){ e.preventDefault(); regenerate(); }
  else if(e.key === 'Escape'){ document.getElementById('chatSearch').value = ''; render(); }
});
applyTheme(localStorage.getItem('gw2a_theme')
  || (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'));
refreshPresets();
if('serviceWorker' in navigator){ navigator.serviceWorker.register('/sw.js').catch(()=>{}); }
refreshHint();
render();
loadModels();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
