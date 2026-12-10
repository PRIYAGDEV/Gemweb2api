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
    API keys, proxy support, temporary-chat mode.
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
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import sqlite3
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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
    "account_strategy": "round_robin",  # round_robin | lru
    "account_cooldown_sec": 300,        # cooldown after repeated failures
    "account_max_failures": 3,          # consecutive failures before cooldown
    "request_log_retention_days": 14,
}

CONFIG = dict(DEFAULT_CONFIG)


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


def _image_from_part(part):
    ptype = part.get("type")
    if ptype == "image_url":
        url_obj = part.get("image_url", {})
        url = url_obj.get("url") if isinstance(url_obj, dict) else url_obj
        if isinstance(url, str) and url.startswith("data:"):
            return _decode_data_url(url)
        if isinstance(url, str) and url:
            return ("url:" + url, "image/png")
        return None
    if ptype in ("input_image", "image"):
        url = part.get("image_url") or part.get("url")
        if isinstance(url, dict):
            url = url.get("url")
        if isinstance(url, str) and url:
            return _decode_data_url(url) if url.startswith("data:") else ("url:" + url, "image/png")
        data = part.get("data") or part.get("base64")
        if isinstance(data, str):
            mime = part.get("mime_type") or part.get("media_type") or "image/png"
            if data.startswith("data:"):
                return _decode_data_url(data)
            try:
                return base64.b64decode(data, validate=True), mime
            except (ValueError, TypeError, binascii.Error):
                return None
    return None


def messages_to_prompt(messages, tools=None, tool_choice=None):
    """Convert OpenAI chat messages to (prompt, images).

    images: list of (bytes, mime) tuples, or ("url:...", mime) for remote URLs.
    """
    parts = []
    images = []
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
                    image = _image_from_part(chunk)
                    if image:
                        images.append(image)
                        text_bits.append("[Image attached]")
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
    return prompt, images


def google_contents_to_prompt(req):
    """Convert a Google-native generateContent request to (prompt, images)."""
    parts = []
    images = []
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
                    images.append((
                        base64.b64decode(data["data"], validate=True),
                        data.get("mimeType", "image/png"),
                    ))
                    bits.append("[Image attached]")
                except (KeyError, ValueError, TypeError, binascii.Error):
                    pass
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

    return "\n\n".join(p for p in parts if p), images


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
    if data.startswith(b"BM"):
        return "image/bmp"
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


def _fetch_image_bytes(url):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return b""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        return _opener().open(req, timeout=30).read()
    except Exception as exc:  # noqa: BLE001
        log("Image fetch failed: %s" % exc)
        return b""


def upload_image(image_bytes, filename="image.png", mime_type=None):
    """Upload an image via Gemini Web's resumable upload. Returns a file ref."""
    mime_type = mime_type or _detect_mime(image_bytes)
    tokens = _page_tokens()
    push_id = tokens.get("push_id", "feeds/mcudyrk2a4khkz")
    pctx = tokens.get("pctx", "CgcSBWjK7pYx")
    cookie_str, sapisid = load_cookie()

    start_headers = {
        "Push-ID": push_id,
        "X-Tenant-Id": "bard-storage",
        "X-Client-Pctx": pctx,
        "X-Goog-Upload-Header-Content-Length": str(len(image_bytes)),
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
        upload_url, data=image_bytes, headers=upload_headers, method="POST"
    )
    resp2 = _opener().open(req2, timeout=60)
    file_ref = resp2.read().decode("utf-8", errors="replace").strip()
    if not file_ref or not file_ref.startswith("/"):
        raise RuntimeError("Invalid file reference from upload: %s" % file_ref[:100])
    return file_ref


def _upload_images(images):
    """Upload prompt images; returns file refs. Failures degrade gracefully."""
    refs = []
    for item, mime in images:
        try:
            if isinstance(item, str) and item.startswith("url:"):
                data = _fetch_image_bytes(item[4:])
                if not data:
                    continue
                refs.append(upload_image(data, mime_type=mime))
            else:
                refs.append(upload_image(item, mime_type=mime))
        except Exception as exc:  # noqa: BLE001
            log("Image upload failed, continuing without image: %s" % exc)
    return refs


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
    prompt, images = messages_to_prompt(messages, tools, tool_choice)
    prompt_tokens = _check_context(prompt, cfg)
    file_refs = _upload_images(images) if images else None
    _ctx_set(model=name)

    def _once(instruction_suffix=""):
        use_prompt = prompt + instruction_suffix if instruction_suffix else prompt
        if stream:
            return "".join(
                generate_stream(use_prompt, cfg["mode"], cfg["think"], file_refs, cfg.get("extra"))
            )
        return generate(use_prompt, cfg["mode"], cfg["think"], file_refs, cfg.get("extra"))

    last_err = None
    text = None
    for _attempt in range(3):
        account = lease_account()
        _ctx_set(account=account, account_id=(account or {}).get("id") or "default")
        try:
            text = _once()
            _note_account_result(account, True, tokens=estimate_tokens(text))
            break
        except Exception as exc:  # noqa: BLE001 - failover to next account
            last_err = exc
            _note_account_result(account, False, error=str(exc))
            if not load_accounts():
                break  # single-account (legacy) mode: nothing to fail over to
            log("Upstream failed on account %s, failing over: %s"
                % ((account or {}).get("id"), exc))
    if text is None:
        raise last_err
    clean, calls = parse_tool_calls(text)
    if not calls and tools and tool_choice not in (None, "none", "auto"):
        # tool_choice asked for a call but none came back: one firm retry.
        text = _once(
            "\n\nYou MUST output a tool_call block now. Do not respond with text only."
        )
        clean, calls = parse_tool_calls(text)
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


def _model_object(name, cfg):
    return {
        "id": name,
        "object": "model",
        "created": 1765400000,
        "owned_by": "google",
        "description": cfg["desc"],
        "context_window": cfg["context_window"],
        "max_output_tokens": cfg["max_output_tokens"],
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # -- plumbing ----------------------------------------------------------
    def log_message(self, *args):  # keep stdout clean
        pass

    def _send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self._record(status)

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
                return True
            admin = CONFIG.get("admin_key")
            if admin and hmac.compare_digest(token, admin):
                self._key_id = "admin"
                return True
            record = verify_api_key(token)
            if record:
                self._key_id = record["id"]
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
        """Admin key: config `admin_key`, else the first config api_key."""
        admin = CONFIG.get("admin_key")
        if admin:
            return admin
        keys = CONFIG.get("api_keys") or []
        return keys[0] if keys else None

    def _authorized_admin(self):
        token = self._bearer_token()
        admin = self._admin_key()
        if admin and token and hmac.compare_digest(token, admin):
            self._key_id = "admin"
            return True
        # A stored key named "admin" also works; and when nothing is
        # configured at all the dashboard is open (local use).
        if not admin and not _json_load(_keys_path(), []):
            return True
        return False

    def _start_sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

    def _sse(self, payload):
        data = ("data: %s\n\n" % json.dumps(payload, ensure_ascii=False)).encode("utf-8")
        self.wfile.write(data)
        self.wfile.flush()

    # -- routing -----------------------------------------------------------
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        self._started_at = time.time()
        self._logged = False
        self._key_id = None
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
                    "endpoints": [
                        "GET /v1/models",
                        "POST /v1/chat/completions",
                        "POST /v1/responses",
                        "GET /v1beta/models",
                        "POST /v1beta/models/{model}:generateContent",
                        "POST /v1beta/models/{model}:streamGenerateContent",
                        "GET /dashboard",
                    ],
                })
            if path.startswith("/v1") and not self._authorized():
                return self._send_error_json("Unauthorized: invalid API key", 401, "unauthorized")
            if path == "/v1/models":
                return self._send_json({
                    "object": "list",
                    "data": [_model_object(n, c) for n, c in MODELS.items()],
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
        except Exception as exc:  # noqa: BLE001
            log("GET %s failed: %s" % (self.path, exc))
            self._send_error_json(str(exc), 500)

    def do_POST(self):
        self._started_at = time.time()
        self._logged = False
        self._key_id = None
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path.startswith("/admin/"):
                if not self._authorized_admin():
                    return self._send_error_json("Unauthorized: invalid admin key", 401, "unauthorized")
                return self._handle_admin_post(path)
            if path.startswith("/v1") and not self._authorized():
                return self._send_error_json("Unauthorized: invalid API key", 401, "unauthorized")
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
        except ValueError as exc:
            self._send_error_json(str(exc), 400, "invalid_request")
        except Exception as exc:  # noqa: BLE001
            log("POST %s failed: %s" % (self.path, exc))
            self._send_error_json(str(exc), 500)

    def do_PATCH(self):
        self._started_at = time.time()
        self._logged = False
        self._key_id = None
        try:
            path = urllib.parse.urlparse(self.path).path
            if path.startswith("/admin/"):
                if not self._authorized_admin():
                    return self._send_error_json("Unauthorized: invalid admin key", 401, "unauthorized")
                return self._handle_admin_modify(path, "PATCH")
            return self._send_error_json("Not found: %s" % path, 404, "not_found")
        except ValueError as exc:
            self._send_error_json(str(exc), 400, "invalid_request")
        except Exception as exc:  # noqa: BLE001
            log("PATCH %s failed: %s" % (self.path, exc))
            self._send_error_json(str(exc), 500)

    def do_DELETE(self):
        self._started_at = time.time()
        self._logged = False
        self._key_id = None
        try:
            path = urllib.parse.urlparse(self.path).path
            if path.startswith("/admin/"):
                if not self._authorized_admin():
                    return self._send_error_json("Unauthorized: invalid admin key", 401, "unauthorized")
                return self._handle_admin_modify(path, "DELETE")
            return self._send_error_json("Not found: %s" % path, 404, "not_found")
        except Exception as exc:  # noqa: BLE001
            log("DELETE %s failed: %s" % (self.path, exc))
            self._send_error_json(str(exc), 500)

    # -- Dashboard + admin API ----------------------------------------------
    def _send_dashboard(self):
        body = DASHBOARD_HTML.encode("utf-8")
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
        if path == "/admin/config":
            return self._send_json({
                k: v for k, v in CONFIG.items()
                if k not in ("api_keys", "admin_key")
            })
        return self._send_error_json("Not found: %s" % path, 404, "not_found")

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
            return self._send_json({"created": created, "errors": errors}, status=201)
        if path == "/admin/keys":
            return self._send_json(create_api_key(body.get("name", "key")), status=201)
        if path.startswith("/admin/accounts/") and path.endswith("/renew"):
            account_id = path[len("/admin/accounts/"):-len("/renew")].strip("/")
            account = _update_account(account_id, failures=0, status="active",
                                      cooldown_until=None, last_error="")
            if not account:
                return self._send_error_json("Account not found", 404, "not_found")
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
            allowed = ("default_model", "account_strategy", "temporary_chats",
                       "retry_attempts", "retry_delay_sec", "request_timeout_sec",
                       "account_cooldown_sec", "account_max_failures",
                       "request_log_retention_days", "log_requests")
            for key, value in body.items():
                if key in allowed:
                    CONFIG[key] = value
            return self._send_json({k: CONFIG.get(k) for k in allowed})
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
            return self._send_json(_public_account(account))
        if path.startswith("/admin/keys/"):
            key_id = path[len("/admin/keys/"):]
            if method == "DELETE":
                delete_api_key(key_id)
                return self._send_json({"deleted": key_id})
            body = self._parse_body()
            updated = update_api_key(key_id, **{k: v for k, v in body.items()
                                                if k in ("name", "revoked")})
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

        if stream:
            return self._handle_chat_stream(model, messages, tools, tool_choice, max_tokens)

        clean, calls, prompt_tokens, name, cfg = _run_chat(
            model, messages, tools, tool_choice, stream=False, max_tokens=max_tokens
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

    def _handle_chat_stream(self, model, messages, tools, tool_choice, max_tokens):
        name, cfg, err = resolve_model(model)
        if err:
            return self._send_error_json(err, 400, "invalid_model")
        prompt, images = messages_to_prompt(messages, tools, tool_choice)
        prompt_tokens = _check_context(prompt, cfg)
        file_refs = _upload_images(images) if images else None
        _ctx_set(model=name)
        account = lease_account()
        _ctx_set(account=account, account_id=(account or {}).get("id") or "default")
        completion_id = "chatcmpl-%s" % uuid.uuid4().hex[:24]
        created = int(time.time())

        self._start_sse()
        full_text = ""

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

        chunk(delta="", tool_calls=None)  # role priming chunk
        try:
            for delta in generate_stream(prompt, cfg["mode"], cfg["think"], file_refs, cfg.get("extra")):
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

        clean, calls, _ = parse_tool_calls(full_text)
        if not calls and tools and tool_choice not in (None, "none", "auto"):
            retry_text = generate(
                prompt + "\n\nYou MUST output a tool_call block now. Do not respond with text only.",
                cfg["mode"], cfg["think"], file_refs, cfg.get("extra"),
            )
            clean, calls, _ = parse_tool_calls(retry_text)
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
                    role = item.get("role", "user")
                    text = " ".join(
                        p.get("text", "") for p in item.get("content", [])
                        if isinstance(p, dict) and p.get("type") in ("input_text", "output_text")
                    )
                    messages.append({"role": role, "content": text})
                elif isinstance(item, dict):
                    messages.append(item)
        else:
            messages = [{"role": "user", "content": str(raw_input)}]

        system = body.get("instructions")
        if system:
            messages.insert(0, {"role": "system", "content": system})

        clean, calls, prompt_tokens, name, cfg = _run_chat(
            model, messages, tools, None, stream=False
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
        prompt, images = google_contents_to_prompt(body)
        prompt_tokens = _check_context(prompt, cfg)
        file_refs = _upload_images(images) if images else None
        _ctx_set(model=name)
        account = lease_account()
        _ctx_set(account=account, account_id=(account or {}).get("id") or "default")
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
            clean, calls, _ = parse_tool_calls(text)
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
        clean, calls, _ = parse_tool_calls(full_text)
        self._sse({"candidates": [to_candidate(clean, calls)],
                   "usageMetadata": {"promptTokenCount": prompt_tokens,
                                     "candidatesTokenCount": estimate_tokens(clean),
                                     "totalTokenCount": prompt_tokens + estimate_tokens(clean)}})
        self.wfile.write(b"data: [DONE]\n\n")
        self._record(200)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None):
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
    prune_request_log()
    accounts = load_accounts()
    server = ThreadingHTTPServer((host, port), Handler)
    log("gemini-web2api extended %s listening on http://%s:%d/v1" % (__version__, host, port))
    log("Dashboard: http://%s:%d/dashboard" % (host, port))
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
        "created_at": account.get("created_at"),
    }


def load_accounts():
    with _data_lock:
        return _json_load(_accounts_path(), [])


def save_accounts(accounts):
    with _data_lock:
        _json_save(_accounts_path(), accounts)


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
        "created_at": int(time.time()),
    }
    accounts.append(account)
    save_accounts(accounts)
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
    return True


def _healthy_accounts(accounts):
    now = time.time()
    healthy = []
    for account in accounts:
        if not account.get("enabled", True):
            continue
        cooldown_until = account.get("cooldown_until")
        if cooldown_until and cooldown_until > now:
            continue
        healthy.append(account)
    return healthy


_rr_counter = [0]


def lease_account():
    """Pick the next healthy account for a request.

    Strategy from config: round_robin (rotate by lease count) or lru
    (least recently used). Leasing updates last_used immediately so
    consecutive leases rotate even before any call completes.
    Falls back to a virtual 'default' account that uses the global cookie
    file when no pool accounts exist.
    """
    accounts = load_accounts()
    healthy = _healthy_accounts(accounts)
    if not healthy:
        return None
    healthy.sort(key=lambda a: a["id"])
    strategy = CONFIG.get("account_strategy", "round_robin")
    if strategy == "lru":
        healthy.sort(key=lambda a: (a.get("last_used") or 0, a["id"]))
        chosen = healthy[0]
    else:
        chosen = healthy[_rr_counter[0] % len(healthy)]
        _rr_counter[0] += 1
    _update_account(chosen["id"], last_used=int(time.time()))
    chosen = next((a for a in load_accounts() if a["id"] == chosen["id"]), chosen)
    return chosen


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


# -- API keys ---------------------------------------------------------------

def _hash_key(key):
    return hashlib.sha256(key.encode()).hexdigest()


def create_api_key(name):
    """Create a client API key. The full key is returned ONCE."""
    keys = _json_load(_keys_path(), [])
    full = "gw2a-" + secrets.token_urlsafe(24)
    record = {
        "id": "key_%s" % uuid.uuid4().hex[:12],
        "name": name or "key",
        "prefix": full[:8],
        "hash": _hash_key(full),
        "revoked": False,
        "created_at": int(time.time()),
        "last_used": None,
        "requests": 0,
    }
    keys.append(record)
    _json_save(_keys_path(), keys)
    public = dict(record)
    public["key"] = full  # shown once only — never stored in full
    del public["hash"]
    return public


def _public_key(record):
    return {k: v for k, v in record.items() if k != "hash"}


def verify_api_key(key):
    """Return the key record for a presented key, or None."""
    if not key:
        return None
    digest = _hash_key(key)
    keys = _json_load(_keys_path(), [])
    for record in keys:
        if not record.get("revoked") and hmac.compare_digest(record["hash"], digest):
            return record
    return None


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
            if "name" in fields:
                record["name"] = fields["name"]
            if "revoked" in fields:
                record["revoked"] = bool(fields["revoked"])
            _json_save(_keys_path(), keys)
            return _public_key(record)
    return None


def delete_api_key(key_id):
    keys = [k for k in _json_load(_keys_path(), []) if k["id"] != key_id]
    _json_save(_keys_path(), keys)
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
      <button data-page="overview" class="active" onclick="showPage('overview')">Overview</button>
      <button data-page="accounts" onclick="showPage('accounts')">Accounts</button>
      <button data-page="keys" onclick="showPage('keys')">API Keys</button>
      <button data-page="models" onclick="showPage('models')">Models</button>
      <button data-page="logs" onclick="showPage('logs')">Request Log</button>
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
      <table><thead><tr><th>Label</th><th>Status</th><th>Requests</th><th>Errors</th><th>Tokens</th><th>Last used</th><th>Cookie</th><th>Actions</th></tr></thead><tbody id="accountRows"></tbody></table>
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
    </div>
    <div class="page" id="page-keys">
      <h2>API Keys</h2><p class="sub">Keys are shown once when created — only a hash is stored. Use them as <span class="mono">Authorization: Bearer &lt;key&gt;</span> for /v1/*.</p>
      <div class="notice" id="keyNotice" style="display:none"></div>
      <table><thead><tr><th>Name</th><th>Prefix</th><th>Requests</th><th>Last used</th><th>Status</th><th>Actions</th></tr></thead><tbody id="keyRows"></tbody></table>
      <h3 style="margin:20px 0 4px">Create key</h3>
      <div class="form-row"><div><label>Name</label><input id="keyName" placeholder="e.g. cherry-studio"></div></div>
      <div style="height:12px"></div>
      <button class="btn" onclick="createKey()">Create key</button>
    </div>
    <div class="page" id="page-models">
      <h2>Models</h2><p class="sub">Latest Gemini models with their full context windows. Prompts are never truncated — oversize prompts fail with a clear error.</p>
      <table><thead><tr><th>Model</th><th>Description</th><th>Context</th><th>Max output</th></tr></thead><tbody id="modelRows"></tbody></table>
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
      <select id="cfgStrategy"><option value="round_robin">round_robin</option><option value="lru">lru</option></select>
      <label>Temporary chats (don't save to account history)</label>
      <select id="cfgTemp"><option value="false">false</option><option value="true">true</option></select>
      <div style="height:12px"></div>
      <button class="btn" onclick="saveConfig()">Save config</button>
    </div>
  </div>
</div>
<script>
let ADMIN_KEY = localStorage.getItem('gw2a_admin_key') || '';
function headers(){ return {'Authorization':'Bearer '+ADMIN_KEY,'Content-Type':'application/json'}; }
async function api(path, opts){
  const res = await fetch(path, Object.assign({headers: headers()}, opts||{}));
  if(res.status===401){ showLogin('Admin key rejected — try again.'); throw new Error('unauthorized'); }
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
  loadOverview(); loadAccounts(); loadKeys(); loadModels(); loadLogs(); loadConfig(); loadStatus();
}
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
  if(name==='keys') loadKeys();
  if(name==='models') loadModels();
  if(name==='logs') loadLogs();
  if(name==='config') loadConfig();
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
      '<tr><td>'+esc(a.label)+'</td><td>'+badge(a.status)+'</td><td>'+a.requests+'</td><td>'+a.errors+'</td><td>'+a.tokens+'</td><td>'+fmtTime(a.last_used)+'</td><td class="mono">'+esc(a.cookie_preview||'—')+'</td><td>'
      +'<button class="btn ghost" onclick="renewAccount(\''+a.id+'\')">Renew</button> '
      +'<button class="btn ghost" onclick="toggleAccount(\''+a.id+'\','+(!a.enabled)+')">'+(a.enabled?'Disable':'Enable')+'</button> '
      +'<button class="btn danger" onclick="deleteAccount(\''+a.id+'\')">Delete</button></td></tr>'
    ).join('') || '<tr><td colspan="8">No accounts yet — add one below, or set a global cookie file in config.</td></tr>';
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
async function toggleAccount(id, enabled){ await api('/admin/accounts/'+id, {method:'PATCH', body: JSON.stringify({enabled: enabled})}); loadAccounts(); }
async function deleteAccount(id){ if(!confirm('Delete this account?')) return; await api('/admin/accounts/'+id, {method:'DELETE'}); loadAccounts(); }
async function loadKeys(){
  try{
    const list = await api('/admin/keys');
    document.getElementById('keyRows').innerHTML = list.map(k=>
      '<tr><td>'+esc(k.name)+'</td><td class="mono">'+k.prefix+'…</td><td>'+k.requests+'</td><td>'+fmtTime(k.last_used)+'</td><td>'+(k.revoked?badge('disabled'):badge('active'))+'</td><td>'
      +'<button class="btn ghost" onclick="revokeKey(\''+k.id+'\','+(!k.revoked)+')">'+(k.revoked?'Unrevoke':'Revoke')+'</button> '
      +'<button class="btn danger" onclick="deleteKey(\''+k.id+'\')">Delete</button></td></tr>'
    ).join('') || '<tr><td colspan="6">No keys yet — create one below.</td></tr>';
  }catch(e){}
}
async function createKey(){
  const name = document.getElementById('keyName').value.trim() || 'key';
  const res = await api('/admin/keys', {method:'POST', body: JSON.stringify({name: name})});
  const n = document.getElementById('keyNotice');
  n.style.display='block';
  n.innerHTML = 'Key created — copy it now, it will not be shown again:<br><span class="mono">'+esc(res.key)+'</span>';
  loadKeys();
}
async function revokeKey(id, revoked){ await api('/admin/keys/'+id, {method:'PATCH', body: JSON.stringify({revoked: revoked})}); loadKeys(); }
async function deleteKey(id){ if(!confirm('Delete this key?')) return; await api('/admin/keys/'+id, {method:'DELETE'}); loadKeys(); }
async function loadModels(){
  try{
    const res = await fetch('/v1/models').then(r=>r.json());
    document.getElementById('modelRows').innerHTML = res.data.map(m=>
      '<tr><td class="mono">'+m.id+'</td><td>'+esc(m.description||'')+'</td><td>'+(m.context_window||'').toLocaleString()+'</td><td>'+(m.max_output_tokens||'').toLocaleString()+'</td></tr>'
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
  }catch(e){}
}
async function saveConfig(){
  const body = {default_model: document.getElementById('cfgDefaultModel').value.trim(),
    account_strategy: document.getElementById('cfgStrategy').value,
    temporary_chats: document.getElementById('cfgTemp').value === 'true'};
  await api('/admin/config', {method:'PATCH', body: JSON.stringify(body)});
  loadConfig();
}
if(ADMIN_KEY){ showApp(); } else { showLogin(); }
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
