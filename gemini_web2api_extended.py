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
  * Image generation/editing (Nano Banana 3 and family, Imagen 4) and
    video generation jobs (Gemini Omni 1.2 Flash, Veo 3.1 tiers)
    through the same signed-in session, with per-account Google AI
    plan detection (conservative; manual override always wins),
    plan-aware routing, clear plan-limit errors and opt-in, always
    reported auto_fallback. Media is never fabricated.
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

DEFAULT_IMAGE_MODEL = "nano-banana-3"
DEFAULT_VIDEO_MODEL = "gemini-omni-1.2-flash"

# Display names for the chat registry above (ids stay the API contract;
# these are only what the dashboard / chat picker show a human).
_CHAT_DISPLAY_NAMES = {
    "gemini-4-carbon": "Gemini 4 Carbon",
    "gemini-4-neon": "Gemini 4 Neon",
    "gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "gemini-4-argon": "Gemini 4 Argon",
    "gemini-4-live": "Gemini 4 Live",
    "gemini-4-live-translate": "Gemini 4 Live Translate",
    "gemini-3.1-pro": "Gemini 3.1 Pro",
    "gemini-3-pro": "Gemini 3 Pro",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-3.7-flash": "Gemini 3.7 Flash",
    "gemini-3.6-flash": "Gemini 3.6 Flash",
    "gemini-3.5-flash": "Gemini 3.5 Flash",
    "gemini-3.5-flash-thinking": "Gemini 3.5 Flash Thinking",
    "gemini-3.5-flash-thinking-lite": "Gemini 3.5 Flash Thinking Lite",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash Lite",
    "gemini-2.5-pro": "Gemini 2.5 Pro",
    "gemini-2.5-flash": "Gemini 2.5 Flash",
    "gemini-auto": "Gemini Auto",
    "gemini-flash-lite": "Gemini Flash Lite",
}

_CHAT_CAPABILITIES = {
    "chat": True, "tools": True, "skills": True,
    "image_input": True, "video_input": True, "file_input": True,
}

for _chat_name, _chat_cfg in MODELS.items():
    _chat_cfg.update({
        "kind": "chat",
        "display_name": _CHAT_DISPLAY_NAMES.get(
            _chat_name, _chat_name.replace("-", " ").title()),
        "default_for": "chat" if _chat_name == DEFAULT_MODEL else None,
        "capabilities": dict(_CHAT_CAPABILITIES),
        # Mode 3 is Gemini Web's PRO category: real Pro routing needs a
        # paid Google AI plan. Chat is deliberately NOT hard-gated on
        # this (a free session still answers, Gemini Web just routes it
        # to a standard model upstream); the plan only steers account
        # preference and the honest labels in /v1/models.
        "required_plan": "pro" if _chat_cfg.get("mode") == 3 else "free",
    })
del _chat_name, _chat_cfg

_IMAGE_ASPECTS = ["16:9", "4:3", "1:1", "3:4", "9:16"]

# Image / video generation models (facts checked 2026-12-11). These run
# through the same signed-in Gemini Web session as chat: Gemini Web
# itself picks the generation model behind the chat surface, so the
# gateway asks for the named model in the generation prompt and reports
# what came back — the exact sub-model Google used is upstream's call
# and is never fabricated here. context_window / max_output_tokens are
# null because generation models do not expose a chat context.
MODELS.update({
    "nano-banana-3": {
        "mode": 1, "think": 4, "kind": "image",
        "display_name": "Nano Banana 3", "default_for": "image",
        "context_window": None, "max_output_tokens": None,
        "required_plan": "free",
        "desc": "Nano Banana 3 (8 Dec 2026) — Google's best image model: precision object edits, layers, transparent backgrounds, character consistency, native 1K/2K with 4K/8K upscale, up to 4 images at once (10 on Google AI Pro/Ultra). SynthID watermark.",
        "capabilities": {
            "generate": True, "edit": True, "aspect_ratios": list(_IMAGE_ASPECTS),
            "max_images": 10, "resolutions": ["1K", "2K", "4K", "8K"],
            "transparent_background": True, "paid_plan": False,
            "notes": "Free accounts: up to 4 images at 1K. Google AI Pro/Ultra: up to 10 images, 2K native with 4K/8K upscale. SynthID watermark.",
        },
    },
    "nano-banana-pro": {
        "mode": 3, "think": 4, "kind": "image",
        "display_name": "Nano Banana Pro", "default_for": None,
        "context_window": None, "max_output_tokens": None,
        "required_plan": "pro",
        "desc": "Nano Banana Pro — the paid tier with the most control over composition, text and detail. Needs a Google AI Pro (or Ultra) account.",
        "capabilities": {
            "generate": True, "edit": True, "aspect_ratios": list(_IMAGE_ASPECTS),
            "max_images": 10, "resolutions": ["1K", "2K", "4K"],
            "transparent_background": False, "paid_plan": "pro",
            "notes": "Paid Google AI plan (Pro/Ultra); the most control. Plus access may vary, so Pro is the required plan here.",
        },
    },
    "nano-banana-2.1": {
        "mode": 1, "think": 4, "kind": "image",
        "display_name": "Nano Banana 2.1", "default_for": None,
        "context_window": None, "max_output_tokens": None,
        "required_plan": "free",
        "desc": "Nano Banana 2.1 — previous generation, strong all-round generation and editing.",
        "capabilities": {
            "generate": True, "edit": True, "aspect_ratios": list(_IMAGE_ASPECTS),
            "max_images": 4, "resolutions": ["1K", "2K"],
            "transparent_background": False, "paid_plan": False,
            "notes": "2K needs a paid Google AI plan; free accounts get 1K.",
        },
    },
    "nano-banana-2": {
        "mode": 1, "think": 4, "kind": "image",
        "display_name": "Nano Banana 2", "default_for": None,
        "context_window": None, "max_output_tokens": None,
        "required_plan": "free",
        "desc": "Nano Banana 2 — earlier generation image generation and editing.",
        "capabilities": {
            "generate": True, "edit": True, "aspect_ratios": list(_IMAGE_ASPECTS),
            "max_images": 4, "resolutions": ["1K", "2K"],
            "transparent_background": False, "paid_plan": False,
            "notes": "2K needs a paid Google AI plan; free accounts get 1K.",
        },
    },
    "nano-banana-2-lite": {
        "mode": 6, "think": 4, "kind": "image",
        "display_name": "Nano Banana 2 Lite", "default_for": None,
        "context_window": None, "max_output_tokens": None,
        "required_plan": "free",
        "desc": "Nano Banana 2 Lite — the speed tier: fastest images, 1K.",
        "capabilities": {
            "generate": True, "edit": True, "aspect_ratios": list(_IMAGE_ASPECTS),
            "max_images": 4, "resolutions": ["1K"],
            "transparent_background": False, "paid_plan": False,
            "notes": "Speed tier, 1K only.",
        },
    },
    "nano-banana": {
        "mode": 1, "think": 4, "kind": "image",
        "display_name": "Nano Banana", "default_for": None,
        "context_window": None, "max_output_tokens": None,
        "required_plan": "free",
        "desc": "Nano Banana (original, Gemini 2.5 Flash Image) — the model that started the line.",
        "capabilities": {
            "generate": True, "edit": True, "aspect_ratios": list(_IMAGE_ASPECTS),
            "max_images": 4, "resolutions": ["1K"],
            "transparent_background": False, "paid_plan": False,
            "notes": "Original Nano Banana (Gemini 2.5 Flash Image), 1K.",
        },
    },
    "imagen-4": {
        "mode": 1, "think": 4, "kind": "image",
        "display_name": "Imagen 4", "default_for": None,
        "context_window": None, "max_output_tokens": None,
        "required_plan": "free",
        "desc": "Imagen 4 — Google's dedicated text-to-image model (generation only, no image editing here).",
        "capabilities": {
            "generate": True, "edit": False, "aspect_ratios": list(_IMAGE_ASPECTS),
            "max_images": 4, "resolutions": ["1K", "2K"],
            "transparent_background": False, "paid_plan": False,
            "notes": "Dedicated text-to-image; use a Nano Banana model for edits. 2K needs a paid Google AI plan.",
        },
    },
    "gemini-omni-1.2-flash": {
        "mode": 1, "think": 4, "kind": "video",
        "display_name": "Gemini Omni 1.2 Flash", "default_for": "video",
        "context_window": None, "max_output_tokens": None,
        "required_plan": "pro",
        "desc": "Gemini Omni 1.2 Flash — video generation and editing in the Gemini app, 3-10 seconds (15 on Ultra), image/video inputs. Needs a paid Google AI plan.",
        "capabilities": {
            "generate": True, "edit": True,
            "aspect_ratios": ["16:9", "9:16", "1:1"],
            "durations": [3, 5, 8, 10, 15], "resolutions": ["720p", "1080p"],
            "audio": True, "image_input": True, "paid_plan": "pro",
            "notes": "Paid Google AI plan in the Gemini app (Plus may vary, so Pro is required here). 3-10s, 15s on Ultra. Generation is asynchronous upstream and can take minutes.",
        },
    },
    "veo-3.1": {
        "mode": 1, "think": 4, "kind": "video",
        "display_name": "Veo 3.1", "default_for": None,
        "context_window": None, "max_output_tokens": None,
        "required_plan": "pro",
        "desc": "Veo 3.1 Standard — 8-second clips with native audio, up to 4K by tier. Lives in Flow and the Gemini API; it may NOT be reachable through Gemini Web cookies, in which case this endpoint returns Gemini's own refusal instead of a video.",
        "capabilities": {
            "generate": True, "edit": False,
            "aspect_ratios": ["16:9", "9:16"],
            "durations": [8], "resolutions": ["720p", "1080p", "4K"],
            "audio": True, "image_input": True, "paid_plan": "pro",
            "notes": "Flow + Gemini API model; may not be reachable via Gemini Web cookies. 8s, native audio, 4K on the top tier. Gemini Omni is the in-app default.",
        },
    },
    "veo-3.1-fast": {
        "mode": 1, "think": 4, "kind": "video",
        "display_name": "Veo 3.1 Fast", "default_for": None,
        "context_window": None, "max_output_tokens": None,
        "required_plan": "pro",
        "desc": "Veo 3.1 Fast — faster 8-second clips with native audio. Flow / Gemini API model; may NOT be reachable through Gemini Web cookies.",
        "capabilities": {
            "generate": True, "edit": False,
            "aspect_ratios": ["16:9", "9:16"],
            "durations": [8], "resolutions": ["720p", "1080p"],
            "audio": True, "image_input": True, "paid_plan": "pro",
            "notes": "Flow + Gemini API model; may not be reachable via Gemini Web cookies. 8s, native audio.",
        },
    },
    "veo-3.1-lite": {
        "mode": 6, "think": 4, "kind": "video",
        "display_name": "Veo 3.1 Lite", "default_for": None,
        "context_window": None, "max_output_tokens": None,
        "required_plan": "pro",
        "desc": "Veo 3.1 Lite — the light 8-second tier with native audio. Flow / Gemini API model; may NOT be reachable through Gemini Web cookies.",
        "capabilities": {
            "generate": True, "edit": False,
            "aspect_ratios": ["16:9", "9:16"],
            "durations": [8], "resolutions": ["720p"],
            "audio": True, "image_input": True, "paid_plan": "pro",
            "notes": "Flow + Gemini API model; may not be reachable via Gemini Web cookies. 8s, native audio, 720p.",
        },
    },
})

ALIASES.update({
    "gemini-nano-banana-3": "nano-banana-3",
    "nano-banana-3.0": "nano-banana-3",
    "omni-1.2-flash": "gemini-omni-1.2-flash",
    "gemini-omni": "gemini-omni-1.2-flash",
    "omni": "gemini-omni-1.2-flash",
    "veo": "veo-3.1",
    "imagen": "imagen-4",
})

# The web Images/Videos tools do not offer a direct sub-model switch:
# /image shows a chat-model picker (Auto/Hydrogen/Neon) and Google
# picks the generation model behind it. Say so on every media model
# instead of implying nano-banana-pro / veo-* is selectable upstream.
# Backends: "gemini" (Gemini Web tool mode, working path) and "flow"
# (Google Flow, DESIGNED, not connected -- see _resolve_backend and
# README "Google Flow"). Flow is where Veo 3.1 tiers, Omni, Nano
# Banana 3/Pro and Imagen 4 live with real model pickers, ingredients,
# extend and upscale, but Flow generation is protected by reCAPTCHA
# Enterprise and refuses non-UI requests, so the only honest backend
# is the user's own logged-in browser driving the real UI. Nothing
# here bypasses that check or fakes Flow API calls with cookies.
_FLOW_MODELS = {
    "nano-banana-3": "Nano Banana 3", "nano-banana-pro": "Nano Banana Pro",
    "nano-banana-2.1": "Nano Banana 2.1",
    "nano-banana-2-lite": "Nano Banana 2 Lite", "imagen-4": "Imagen 4",
    "gemini-omni-1.2-flash": "Omni 1.2 Flash",
    "veo-3.1": "Veo 3.1 Quality", "veo-3.1-fast": "Veo 3.1 Fast",
    "veo-3.1-lite": "Veo 3.1 Lite",
}
for _media_name, _media_cfg in MODELS.items():
    _media_cfg["backend"] = "gemini"
    _media_cfg["backends"] = ["gemini"] + (
        ["flow"] if _media_name in _FLOW_MODELS else [])
    _media_cfg["flow_model"] = _FLOW_MODELS.get(_media_name)
    if _media_cfg.get("kind") in ("image", "video"):
        _tool = "Images" if _media_cfg["kind"] == "image" else "Videos"
        _media_cfg["capabilities"]["notes"] += (
            " Sent through Gemini Web's native %s tool; Google picks "
            "the exact sub-model behind it, so this id selects the "
            "gateway's options, limits and routing, not a guaranteed "
            "upstream sub-model." % _tool)
del _media_name, _media_cfg

MEDIA_ENDPOINTS = {
    "image": "POST /v1/images/generations (or /v1/images/edits)",
    "video": "POST /v1/videos/generations",
    "chat": "POST /v1/chat/completions",
}


def _models_of_kind(kind):
    return [n for n, c in MODELS.items() if c.get("kind", "chat") == kind]


# ---------------------------------------------------------------------------
# Google AI plans — one capability matrix, best-known limits.
#
# Gemini Web is always the final judge: this matrix only decides which
# connected account a request is leased to, what the GUI offers, and
# when a request is refused locally with a clear reason instead of
# burning an upstream call that is certain to paywall. Google can
# change limits at any time; learned paywall blocks and successes (see
# the media section) correct the matrix per account as reality reports
# in. "unknown" is deliberately permissive: a failed detection must
# never lock anyone out, so unknown accounts may attempt everything
# and upstream decides.
# ---------------------------------------------------------------------------

PLAN_RANK = {"free": 0, "plus": 1, "pro": 2, "ultra": 3}
PLAN_LABELS = {"free": "Free", "plus": "Google AI Plus",
               "pro": "Google AI Pro", "ultra": "Google AI Ultra",
               "unknown": "Unknown"}

PLAN_CAPABILITIES = {
    "free": {
        "chat": True, "pro_chat": False, "images": True, "video": False,
        "nano_banana_pro": False, "max_images": 4,
        "image_resolutions": ["1K"], "max_video_seconds": 0,
        "notes": "Standard chat and Nano Banana 3 (up to 4 images, 1K). No Nano Banana Pro, no Omni video.",
    },
    "plus": {
        "chat": True, "pro_chat": False, "images": True, "video": False,
        "nano_banana_pro": False, "max_images": 4,
        "image_resolutions": ["1K"], "max_video_seconds": 0,
        "notes": "Higher usage limits than Free; video and Nano Banana Pro access on Plus may vary by account and region, so this gateway does not promise them. Set a manual plan override if your Plus account does have them.",
    },
    "pro": {
        "chat": True, "pro_chat": True, "images": True, "video": True,
        "nano_banana_pro": True, "max_images": 10,
        "image_resolutions": ["1K", "2K", "4K", "8K"],
        "max_video_seconds": 10,
        "notes": "Pro chat, Nano Banana Pro, up to 10 images, 2K native (4K/8K upscale where the model supports it), Omni video up to 10s.",
    },
    "ultra": {
        "chat": True, "pro_chat": True, "images": True, "video": True,
        "nano_banana_pro": True, "max_images": 10,
        "image_resolutions": ["1K", "2K", "4K", "8K"],
        "max_video_seconds": 15,
        "notes": "Highest limits: Omni up to 15s, best tiers and resolutions.",
    },
    "unknown": {
        "chat": True, "pro_chat": True, "images": True, "video": True,
        "nano_banana_pro": True, "max_images": 10,
        "image_resolutions": ["1K", "2K", "4K", "8K"],
        "max_video_seconds": 15,
        "notes": "Plan not detected yet: attempts are allowed and Gemini Web decides. Renew the account to re-detect, or set the plan manually in the dashboard.",
    },
}


def _effective_plan(account):
    """Manual override wins; otherwise the detected plan (or unknown)."""
    override = (account or {}).get("plan_override") or "auto"
    if override in PLAN_RANK:
        return override
    detected = (account or {}).get("plan_detected") or "unknown"
    return detected if detected in PLAN_RANK else "unknown"


def _plan_source(account):
    if (account or {}).get("plan_override") in PLAN_RANK:
        return "manual"
    if (account or {}).get("plan_detected") in PLAN_RANK:
        return "detected"
    if (account or {}).get("capabilities_confirmed"):
        return "learned"
    return "unknown"


# Gemini's "punt" upsell: when a plain CHAT request asks for a video
# (or image) the model cannot invoke the generation tool and answers
# with marketing copy linking one.google.com/ai?...gemini_upsell_*_punt
# ("To create videos, upgrade to a Google AI plan") -- seen live
# 2026-12-11 on a confirmed Google AI Pro account, because the old
# gateway sent generation as chat. A punt is therefore NEVER evidence
# about the account's plan: it means the tool mode was not invoked or
# the protocol drifted, and it must never be learned as a block.
_PUNT_PATTERNS = (
    r"gemini_upsell_\w*_punt",
    r"gemini_upsell",
    r"to create (?:videos?|images?|music)[^.]{0,40}upgrade to a google ai plan",
    r"upgrade to a google ai plan",
    r"one\.google\.com/ai\?[^\s\"']*upsell",
)


def _is_upstream_punt(text, raw=""):
    haystack = ((text or "") + "\n" + (raw or "")).lower()
    return any(re.search(p, haystack) for p in _PUNT_PATTERNS)


def _account_blocks(account):
    """Learned capability blocks still in force (expired ones dropped).

    A block is only ever written on a CLEAR upstream paywall, expires
    after plan_block_ttl_sec (default 7 days), and is cleared early by
    Renew or a manual plan change — never by a transient error.
    """
    blocks = (account or {}).get("capability_blocks") or {}
    if not isinstance(blocks, dict):
        return {}
    try:
        ttl = float(CONFIG.get("plan_block_ttl_sec", 604800))
    except (TypeError, ValueError):
        ttl = 604800.0
    now = time.time()
    active = {}
    for name, block in blocks.items():
        if not isinstance(block, dict):
            continue
        if ttl > 0 and (block.get("at") or 0) + ttl <= now:
            continue
        if _is_upstream_punt(str(block.get("reason") or "")):
            # Heal blocks learned before tool mode existed: a punt
            # upsell was never a plan verdict (see _PUNT_PATTERNS).
            continue
        active[name] = {"at": block.get("at"),
                        "reason": str(block.get("reason") or "")[:300]}
    return active


def _account_capabilities(account):
    """Effective capabilities for one account: the plan matrix, minus
    learned blocks, plus capabilities a real success confirmed."""
    caps = dict(PLAN_CAPABILITIES[_effective_plan(account)])
    confirmed = (account or {}).get("capabilities_confirmed") or {}
    if "nano_banana_pro" in confirmed:
        caps["nano_banana_pro"] = True
    if any(k in confirmed for k in ("omni_video", "veo_video")):
        caps["video"] = True
        caps["max_video_seconds"] = max(caps["max_video_seconds"], 10)
    blocks = _account_blocks(account)
    if "images" in blocks:
        caps["images"] = False
    if "nano_banana_pro" in blocks:
        caps["nano_banana_pro"] = False
    if "omni_video" in blocks and "veo_video" in blocks:
        caps["video"] = False
    return caps


def _capability_for_model(name, cfg):
    """Learned-block / confirmation key for a generation model."""
    if name == "nano-banana-pro":
        return "nano_banana_pro"
    if cfg.get("kind") == "video":
        return "veo_video" if name.startswith("veo") else "omni_video"
    if cfg.get("kind") == "image":
        return "images"
    return "chat"


def _model_plan_limits(name, cfg):
    """Per-plan limits for /v1/models (null where the plan cannot use
    the model at all). Chat is never null: a Pro chat model on a free
    session still answers, Gemini Web just routes it upstream."""
    kind = cfg.get("kind", "chat")
    caps = cfg.get("capabilities") or {}
    limits = {}
    for plan in ("free", "plus", "pro", "ultra"):
        matrix = PLAN_CAPABILITIES[plan]
        if kind == "chat":
            entry = {"chat": True, "pro_chat": bool(matrix["pro_chat"])}
            if cfg.get("required_plan") == "pro" and not matrix["pro_chat"]:
                entry["notes"] = ("Answers, but Gemini Web may route a %s "
                                  "session to a standard model; real Pro "
                                  "routing needs Google AI Pro."
                                  % PLAN_LABELS[plan])
            limits[plan] = entry
        elif PLAN_RANK[plan] < PLAN_RANK[cfg.get("required_plan", "free")]:
            limits[plan] = None
        elif kind == "image":
            limits[plan] = {
                "max_images": min(caps.get("max_images", 4),
                                  matrix["max_images"]),
                "resolutions": [r for r in caps.get("resolutions", [])
                                if r in matrix["image_resolutions"]],
            }
        else:
            limits[plan] = {
                "max_video_seconds": min(max(caps.get("durations") or [0]),
                                         matrix["max_video_seconds"]),
                # 4K video is Ultra in the request rules; the model
                # list must not promise it to Pro.
                "resolutions": [r for r in caps.get("resolutions", [])
                                if r != "4K" or plan == "ultra"],
            }
    return limits


def _plan_counts(accounts):
    counts = {"free": 0, "plus": 0, "pro": 0, "ultra": 0, "unknown": 0}
    for account in accounts:
        counts[_effective_plan(account)] += 1
    return counts


def _best_plan(accounts):
    """Highest KNOWN plan among accounts, or None (unknown is unranked)."""
    known = [_effective_plan(a) for a in accounts
             if _effective_plan(a) in PLAN_RANK]
    return max(known, key=lambda p: PLAN_RANK[p]) if known else None


def _connected_plans_label(accounts):
    plans = []
    for account in accounts:
        label = PLAN_LABELS[_effective_plan(account)]
        if label not in plans:
            plans.append(label)
    return ", ".join(plans) or "none"


def _account_can(account, capability, required_plan):
    """(state, tier) for one account vs a capability + required plan.

    state "known": plan (or a learned success) covers it; tier is the
    plan rank, so routing can prefer the lowest sufficient plan.
    state "unknown": plan undetected — may attempt when no known-capable
    account exists. state None: insufficient plan or a learned block.
    """
    if capability in _account_blocks(account):
        return None, None
    plan = _effective_plan(account)
    if capability in ((account or {}).get("capabilities_confirmed") or {}) \
            and capability != "images" \
            and PLAN_RANK.get(required_plan, 0) <= PLAN_RANK["pro"]:
        # A real success proves the capability (a paid tier), but not
        # Ultra-only options like a 15-second clip.
        return "known", max(PLAN_RANK.get(plan, 2), 2)
    if plan == "unknown":
        return "unknown", 10
    if PLAN_RANK[plan] >= PLAN_RANK.get(required_plan, 0):
        return "known", PLAN_RANK[plan]
    return None, None


def _model_availability(name, cfg, accounts=None):
    """(available, lock_reason) for /v1/models.

    True when a healthy connected account is known-capable, False only
    when every healthy account is KNOWN to be insufficient (or blocked
    by a real paywall), and None when the gateway cannot know (no
    accounts yet, or only undetected plans) — the GUI must not lock a
    model on a guess.
    """
    if accounts is None:
        accounts = _healthy_accounts(load_accounts())
    if not accounts:
        return None, None
    if cfg.get("kind", "chat") == "chat":
        return True, None
    capability = _capability_for_model(name, cfg)
    states = [_account_can(a, capability, cfg.get("required_plan", "free"))[0]
              for a in accounts]
    if "known" in states:
        return True, None
    if "unknown" in states:
        return None, None
    if all(capability in _account_blocks(a) for a in accounts):
        return False, ("Gemini Web paywalled this for every connected "
                       "account recently; Renew an account to retry, or "
                       "connect a %s account."
                       % PLAN_LABELS[cfg.get("required_plan", "pro")])
    return False, ("Needs %s — connected accounts: %s"
                   % (PLAN_LABELS[cfg.get("required_plan", "pro")],
                      _connected_plans_label(accounts)))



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
    # Image / video generation through Gemini Web's native tool
    # modes. No silent retries spending quota (n>1 images are the
    # separate requests the caller asked for); video is submitted
    # once, then its saved conversation is polled.
    "image_timeout_sec": 300,
    "video_timeout_sec": 900,
    "video_poll_interval_sec": 10,  # hNvQHb conversation polls; never resubmits
    "video_job_retention_days": 7,     # finished jobs kept in data/
    "generated_media_max_bytes": 26214400,  # 25 MB b64_json download cap
    # Google AI plans: best-effort detection from the signed-in app
    # page, unknown plans may still attempt gated models when no
    # known-capable account exists, learned paywall blocks expire,
    # and auto_fallback (substitute/clamp, always reported) is opt-in.
    "plan_detection_enabled": True,
    "plan_try_unknown": True,
    "plan_block_ttl_sec": 604800,      # 7 days
    "auto_fallback": False,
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


def _heal_cookie(cookie_str):
    """Upstream-safe cookie string (see capture_cookies.heal_*).

    A stored stack with __Host-*/__Secure-3P* cookies drops to the
    live-proven minimal set: replaying those got HTTP 302 from
    Gemini for a session that worked minimal (2026-12-11).
    """
    if capture_cookies is not None and cookie_str:
        try:
            return capture_cookies.heal_cookie_string(cookie_str)
        except Exception:  # noqa: BLE001 - never break auth on healing
            pass
    return cookie_str


def _cookie_from_text(cookie_str):
    """Split a cookie string into (healed_cookie_string, sapisid)."""
    if cookie_str.startswith("{"):
        data = json.loads(cookie_str)
        healed = _heal_cookie(data.get("cookie", ""))
        pairs = dict(p.split("=", 1) for p in healed.split("; ")
                     if "=" in p)
        return healed, data.get("sapisid", "") or pairs.get("SAPISID") or None
    healed = _heal_cookie(cookie_str)
    pairs = dict(p.split("=", 1) for p in healed.split("; ") if "=" in p)
    return healed, pairs.get("SAPISID") or None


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
        cookie_str = _heal_cookie(cookie_str)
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


def _effective_auth_user(account=None):
    """Google account index for this request, '' for the default.

    Cookies are shared across every Google account signed in to one
    browser profile; /u/N/ + X-Goog-AuthUser is what selects among
    them. The leased account's stored index wins over global config.
    """
    if account is None:
        account = _ctx_account()
    raw = (account or {}).get("auth_user")
    if raw is None or str(raw).strip() == "":
        raw = CONFIG.get("auth_user")
    if capture_cookies is not None:
        return capture_cookies.normalise_auth_user(raw)
    return str(raw).strip() if raw not in (None, "", 0, "0") else ""


def _account_prefix(account=None):
    auth_user = _effective_auth_user(account)
    return "/u/%s" % auth_user if auth_user else ""


def _ssl_context():
    return ssl.create_default_context()


def _opener(extra_handlers=None):
    """urllib opener honouring the configured proxy."""
    proxy = CONFIG.get("proxy")
    handlers = [urllib.request.HTTPSHandler(context=_ssl_context())]
    handlers.extend(extra_handlers or [])
    if proxy:
        handlers.insert(0, urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener(*handlers)


def _gemini_headers(extra=None, referer_path="/app"):
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Origin": GEMINI_ORIGIN,
        "Referer": "%s%s%s" % (GEMINI_ORIGIN, _account_prefix(),
                               referer_path),
        "X-Same-Domain": "1",
        "User-Agent": USER_AGENT,
    }
    if _effective_auth_user():
        headers["X-Goog-AuthUser"] = _effective_auth_user()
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


# -- Native generation tool modes -------------------------------------------
# Clean-room protocol facts (no code copied; see README credits):
#  * Images, live-checked 2026-12-09 against web build
#    boq_gemini-web-uiserver_20261208.07_p0 (mmmahne/nano-banana3-skill,
#    references/web-protocol.md; that repo has no licence file, so only
#    the documented slot FACTS are used): inner[49]=14
#    (FEATURE_MODE_IMAGE_GENERATION; Deep Research 1, video 11, music
#    21), inner[55]=[[aspect_option, 65]] composer options (aspect ids
#    below; 64=GIF, 65=Image), message inner[0][9][6]=
#    [null, [null, aspect, 2, 1]] (format enum 2=Image, count 1 -- the
#    count option still returned one image, so n>1 is separate
#    requests), Referer /image. Format 1 (GIF) was broken upstream.
#  * Videos (recent gemini-web-to-api docs/video-generation.md, plus a
#    July 2026 capture diff): inner[49]=11, inner[55]=[[16]] landscape
#    / [[17]] portrait, inner[0][9][6]=[[null,null,null,1|2]], saved
#    conversation always, Referer /videos, result polled from history
#    with hNvQHb. The July capture pairs landscape 16:9 (inner[55]=
#    [[16]]) with media enum 1, and the recent doc lists 1|2 in
#    landscape|portrait order, so 1=landscape, 2=portrait. That capture
#    also had inner[54]=[] on video, kept here.
#  * inner[17] decision: older proxies (this one included, for chat)
#    call it "thinking depth", but multiple captures show it is the
#    TURN INDEX -- [[0]] first turn, [[1]] the follow-up carrying a
#    conversation id (HanaokaYuzu/Gemini-API issue 254;
#    zexadev/gemini-web2api-go README). That also explains the July
#    diff's image [[0]] vs video [[1]]: its video capture was a
#    follow-up turn, not a media selector. Generation here is always
#    a fresh conversation, so tool mode sends [[0]]. Chat keeps its
#    existing think values untouched (live-proven for this project;
#    changing chat is a separate, testable decision).
#  * Conflict on record: the July devlog claimed inner[49] was a turn
#    counter whose setting caused BardError 1053 and that video needed
#    a primed conversation. The December bundle enum
#    (FEATURE_MODE_IMAGE_GENERATION=14, live) and the recent video doc
#    (49=11, fresh saved conversation) supersede it. If 1053 ever
#    comes back we report it clearly with the capture helper and do
#    NOT blind-retry at quota cost.
_IMAGE_ASPECT_OPTION_IDS = {"9:16": 59, "3:4": 60, "1:1": 61,
                            "4:3": 62, "16:9": 63}
_FEATURE_MODE_IMAGE = 14
_FEATURE_MODE_VIDEO = 11


def _media_tool_request(kind, opts):
    """The tool-mode descriptor _build_payload shapes slots from."""
    request = dict(opts or {})
    request["kind"] = kind
    return request


def _apply_media_tool_mode(inner, media_request):
    """Write the native Images/Videos tool slots into a payload."""
    kind = media_request.get("kind")
    aspect = media_request.get("aspect_ratio")
    inner[17] = [[0]]  # fresh conversation turn index (see above)
    message = inner[0]
    while len(message) < 10:
        message.append(None)
    extras = [None] * 7
    message[9] = extras
    if kind == "image":
        inner[49] = _FEATURE_MODE_IMAGE
        option_ids = []
        if aspect in _IMAGE_ASPECT_OPTION_IDS:
            option_ids.append(_IMAGE_ASPECT_OPTION_IDS[aspect])
        option_ids.append(65)  # Format: Image (never 64/GIF)
        inner[55] = [option_ids]
        extras[6] = [None, [None, aspect if aspect in
                            _IMAGE_ASPECT_OPTION_IDS else None, 2, 1]]
    elif kind == "video":
        inner[49] = _FEATURE_MODE_VIDEO
        inner[54] = []
        # Only Landscape/Portrait buttons exist upstream. 1:1 (and no
        # aspect) runs the landscape tool; the square framing ask
        # travels in the prompt and Gemini decides the final frame.
        portrait = aspect == "9:16"
        inner[55] = [[17 if portrait else 16]]
        extras[6] = [[None, None, None, 2 if portrait else 1]]
        # The finished clip is read back from conversation history, so
        # a video conversation is ALWAYS saved, whatever
        # temporary_chats says for chat.
        inner[41] = [2]
        inner[45] = None
    return inner


def _media_referer_path(media_request):
    if not media_request:
        return "/app"
    return "/videos" if media_request.get("kind") == "video" else "/image"


def _build_payload(prompt, mode_id, think_mode, file_refs=None,
                   extra_fields=None, media_request=None):
    """Build the form-encoded StreamGenerate request body.

    `inner` mirrors the Gemini Web frontend request: index 0 holds the
    prompt (plus uploaded file refs), 17 the thinking depth / turn
    index, 59 a request UUID, 79 the model category, 41/45 the
    chat-persistence flags. `media_request` additionally writes the
    native Images/Videos tool slots (49/55/message[9][6]) -- without
    them Gemini treats generation as chat and punts with an upsell.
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
    if media_request:
        # Last, so a model cfg "extra" can never un-invoke the tool.
        _apply_media_tool_mode(inner, media_request)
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
    # Image-studio placeholders, e.g. "_1132 <StyleElicitation />".
    text = re.sub(r"_\d+\s*<[A-Za-z][\w-]*\s*/>\n?", "", text)
    text = re.sub(r"<StyleElicitation\s*/>\n?", "", text)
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


def _post_stream(body, timeout, referer_path="/app"):
    """POST to StreamGenerate and return the raw response object."""
    url = _stream_url()
    headers = _gemini_headers(referer_path=referer_path)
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

_page_tokens_cache = {}   # "account_id|auth_user" -> {"tokens", "ts"}
_page_tokens_lock = threading.Lock()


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


def _page_tokens(force=False):
    """WIZ_global_data tokens from the signed-in Gemini page.

    Cached 10 minutes PER ACCOUNT + AUTH USER (a dict, not the old
    single slot -- and not shadowed by this function's own name, which
    made every upload crash): accounts sharing one browser profile
    still get their own /u/N/ page and their own tokens. Keys:
    push_id (qKIAYe) and pctx (Ylro7b) for uploads; at (SNlM0e),
    f_sid (FdrFJe) and bl (cfb2h) for batchexecute. thykhd is kept
    only as a legacy fallback for at.
    """
    now = time.time()
    cache_key = "%s|%s" % ((_ctx_account() or {}).get("id", ""),
                           _effective_auth_user())
    with _page_tokens_lock:
        cached = _page_tokens_cache.get(cache_key) or {}
        if (not force and now - cached.get("ts", 0) < 600
                and cached.get("tokens")):
            return dict(cached["tokens"])
    tokens = {}
    try:
        cookie_str, sapisid = load_cookie()
        headers = {"User-Agent": USER_AGENT}
        if cookie_str:
            headers["Cookie"] = cookie_str
        if sapisid:
            headers["Authorization"] = make_sapisidhash(sapisid)
        if _effective_auth_user():
            headers["X-Goog-AuthUser"] = _effective_auth_user()
        req = urllib.request.Request(
            "%s%s/app" % (GEMINI_ORIGIN, _account_prefix()), headers=headers
        )
        resp = _opener().open(req, timeout=30)
        html = resp.read().decode("utf-8", errors="replace")
        for key, wiz in (("push_id", "qKIAYe"), ("pctx", "Ylro7b"),
                         ("at", "SNlM0e"), ("f_sid", "FdrFJe"),
                         ("bl", "cfb2h"), ("thykhd", "thykhd")):
            match = re.search(r'"%s"\s*:\s*"([^"]+)"' % wiz, html)
            if match:
                tokens[key] = match.group(1)
        if "at" not in tokens and tokens.get("thykhd"):
            tokens["at"] = tokens["thykhd"]
    except Exception as exc:  # noqa: BLE001 - uploads fall back to defaults
        log("Page token fetch failed: %s" % exc)
    with _page_tokens_lock:
        _page_tokens_cache[cache_key] = {"tokens": tokens, "ts": now}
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
    if _effective_auth_user():
        # Same-browser accounts share cookies; the index is what
        # attaches the upload to the leased account, not the default.
        start_headers["X-Goog-AuthUser"] = _effective_auth_user()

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
    if _effective_auth_user():
        upload_headers["X-Goog-AuthUser"] = _effective_auth_user()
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
    _ensure_chat_model(name, cfg)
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
        account = _acquire_account(account_filter=_chat_account_filter(cfg))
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
        retry_account = _acquire_account(
            account_filter=_chat_account_filter(cfg))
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
# Image / video generation — Nano Banana, Imagen, Omni, Veo
#
# Protocol approach, and its limits, stated plainly:
#
# Gemini Web has no documented generation API, but the Images/Videos
# tools DO have evidenced payload slots in the same StreamGenerate
# call chat uses (full facts + sources above _apply_media_tool_mode).
# The first build here sent generation as a natural-language chat
# prompt instead, and a confirmed Pro account got Gemini's generic
# "upgrade to a Google AI plan" punt live (2026-12-11) -- the tool
# was never invoked. Now the tool mode, composer options and message
# media slots are written, the prompt goes up mostly clean, edits
# upload through the resumable upload, media is extracted from the
# FULL raw response (lh3.../gg-dl images, *.usercontent.google.com
# video downloads, sometimes double-escaped), and video is submitted
# once then polled from saved history (hNvQHb).
#
# Consequences, honestly: Google decides the exact sub-model behind
# the tool and the final video shape; Veo may not be reachable through
# web cookies; Flow (real pickers) is reCAPTCHA-protected and stays a
# designed, not-connected backend. A punt is protocol, never a plan
# verdict. Media is never fabricated. Live generation cannot be
# verified in a sandbox without a signed-in account -- a real Windows
# account is the real test, and tools/capture_protocol.py exists for
# the day Google moves the slots.
# ---------------------------------------------------------------------------

MEDIA_INPUT_MAX_BYTES = 25 * 1024 * 1024   # per edit / reference image
MEDIA_INPUT_MAX_COUNT = 8
GENERATED_MEDIA_MAX_BYTES = 25 * 1024 * 1024

# Hosts Gemini Web actually serves generated media from. The b64_json
# download is restricted to these (suffix match), over HTTPS, behind
# the SSRF guard, with redirects re-checked — account cookies are only
# ever sent to a host on this list, and only after an anonymous fetch
# was refused.
GOOGLE_MEDIA_HOST_SUFFIXES = (
    "googleusercontent.com",      # lh3.../gg-dl generated images, CDN
    "usercontent.google.com",     # contribution/work download URLs
    "storage.googleapis.com",     # signed Google storage objects
)


def _resolve_backend(body, name, cfg):
    """backend=gemini|flow for a generation request (default gemini).

    Flow is designed, not connected, so asking for it is a clear 503
    -- never a silent Gemini substitution, never fake Flow media.
    Veo ids stay reachable on the default Gemini backend (Gemini's
    own Videos tool may serve them; Google decides the sub-model).
    Credit guardrail for the future backend, recorded here so it
    cannot be forgotten: Flow video spends MONTHLY credits (Pro is
    about 1,000/month; Nano Banana 3 reportedly spends none), so a
    Flow job must quote/confirm the credit cost before spending and
    must never auto-retry a submission.
    """
    backend = str((body or {}).get("backend") or "gemini").strip().lower()
    if backend in ("gemini", "gemini-web", "web", ""):
        return "gemini"
    if backend != "flow":
        raise ValueError("backend must be 'gemini' (default) or 'flow'")
    if name not in _FLOW_MODELS:
        raise ValueError(
            "%s is not a Google Flow model here; Flow models: %s"
            % (name, ", ".join(sorted(_FLOW_MODELS))))
    raise GatewayError(
        "The Google Flow backend is not connected in this build. "
        "Flow (%s, real model pickers, ingredients/extend/upscale) "
        "protects generation with reCAPTCHA Enterprise and refuses "
        "requests that do not come from its own UI, so this gateway "
        "will not fake Flow API calls with your cookies. The designed "
        "backend drives your own logged-in browser through the "
        "extension (README: \"Google Flow\"), with a credit quote "
        "before any video spends monthly Flow credits. Until it "
        "lands, use backend=\"gemini\" (the default) or make it at "
        "flow.google.com yourself." % _FLOW_MODELS[name],
        status=503, code="flow_not_connected")


def _backends_status():
    return {
        "gemini": {"connected": bool(_healthy_accounts(load_accounts())),
                   "label": "Gemini Web tool mode",
                   "notes": "Native Images/Videos tools through the "
                            "signed-in session; Google picks the "
                            "exact sub-model."},
        "flow": {"connected": False, "label": "Google Flow (browser)",
                 "models": dict(_FLOW_MODELS),
                 "notes": "Designed, not connected: Flow generation "
                          "is reCAPTCHA-Enterprise protected, so the "
                          "backend must drive your own logged-in "
                          "browser UI via the extension. Flow video "
                          "spends monthly credits and will quote the "
                          "cost first; submissions are never "
                          "auto-retried. See README."},
    }


def _resolve_media_model(name, kind):
    """Strict model resolution for generation endpoints.

    Unlike chat (where an unknown id falls back to the default so odd
    clients keep working), a generation request must never silently
    become a different model: unknown ids and wrong-kind ids are clear
    400s listing what this endpoint accepts.
    """
    default = DEFAULT_IMAGE_MODEL if kind == "image" else DEFAULT_VIDEO_MODEL
    requested = str(name or default).strip() or default
    base = requested.split("@think=")[0].strip()
    canonical = ALIASES.get(base, base)
    cfg = MODELS.get(canonical)
    if cfg is None:
        raise ValueError(
            "Unknown %s model '%s'. %s models: %s"
            % (kind, requested, kind.capitalize(),
               ", ".join(_models_of_kind(kind))))
    if cfg.get("kind", "chat") != kind:
        raise ValueError(
            "'%s' is a %s model, not an %s model. Use %s for it, or pick "
            "one of: %s"
            % (canonical, cfg.get("kind", "chat"), kind,
               MEDIA_ENDPOINTS[cfg.get("kind", "chat")],
               ", ".join(_models_of_kind(kind))))
    return canonical, dict(cfg)


def _ensure_chat_model(name, cfg):
    """A generation model asked to chat is a clear 400, not a fallback."""
    kind = (cfg or {}).get("kind", "chat")
    if kind != "chat":
        raise ValueError(
            "'%s' is an %s generation model and cannot chat. Use %s, or "
            "pick a chat model such as %s."
            % (name, kind, MEDIA_ENDPOINTS[kind], DEFAULT_MODEL))


def _opt_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _opt_int(body, key, default=None):
    value = body.get(key)
    if value in (None, ""):
        return default
    try:
        if isinstance(value, bool):
            raise ValueError
        return int(float(value)) if isinstance(value, str) else int(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be an integer" % key)


def _media_prompt_text(body):
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt is required (a non-empty string)")
    if len(prompt) > 20000:
        raise ValueError("prompt is too long (%d chars > 20000 max)"
                         % len(prompt))
    return prompt.strip()


def _aspect_from_size(size, allowed):
    """Map an OpenAI-style size ("1024x1024", "1792x1024") to the
    nearest aspect ratio the model actually offers."""
    match = re.match(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$", str(size or ""))
    if not match:
        if str(size or "").strip().lower() in ("", "auto"):
            return None
        raise ValueError("size must look like '1024x1024' (or use "
                         "aspect_ratio instead)")
    width, height = int(match.group(1)), int(match.group(2))
    if not width or not height:
        raise ValueError("size must look like '1024x1024'")
    ratio = width / float(height)

    def _distance(aspect):
        w, h = aspect.split(":")
        return abs(ratio - int(w) / float(h))

    return min(allowed, key=_distance)


def _validate_aspect(body, cfg):
    allowed = (cfg.get("capabilities") or {}).get("aspect_ratios") or []
    aspect = body.get("aspect_ratio") or body.get("aspectRatio")
    if aspect:
        aspect = str(aspect).strip().replace("/", ":").replace("x", ":")
        if aspect not in allowed:
            raise ValueError("aspect_ratio must be one of: %s"
                             % ", ".join(allowed))
        return aspect
    if body.get("size"):
        return _aspect_from_size(body.get("size"), allowed)
    return None


def _validate_image_resolution(body, cfg):
    value = body.get("resolution")
    if value in (None, ""):
        return None
    text = str(value).strip().upper().replace(" ", "")
    text = {"1024": "1K", "2048": "2K", "4096": "4K", "8192": "8K",
            "1024PX": "1K", "2048PX": "2K"}.get(text, text)
    allowed = (cfg.get("capabilities") or {}).get("resolutions") or []
    if text not in allowed:
        raise ValueError("resolution must be one of: %s"
                         % ", ".join(allowed))
    return text


def _validate_video_resolution(body, cfg):
    value = body.get("resolution")
    if value in (None, ""):
        return None
    text = str(value).strip().lower().replace(" ", "")
    text = {"720": "720p", "1080": "1080p", "4k": "4K", "2160p": "4K",
            "2160": "4K"}.get(text, text)
    allowed = (cfg.get("capabilities") or {}).get("resolutions") or []
    if text not in allowed:
        raise ValueError("resolution must be one of: %s"
                         % ", ".join(allowed))
    return text


def _validate_image_opts(body, cfg):
    caps = cfg.get("capabilities") or {}
    n = _opt_int(body, "n", 1)
    if n < 1:
        raise ValueError("n must be at least 1")
    if n > caps.get("max_images", 4):
        raise ValueError(
            "n=%d is more than %s can make at once (%d max)"
            % (n, cfg.get("display_name"), caps.get("max_images", 4)))
    response_format = str(body.get("response_format") or "url").strip().lower()
    if response_format not in ("url", "b64_json"):
        raise ValueError("response_format must be 'url' or 'b64_json'")
    quality = body.get("quality")
    if quality is not None and str(quality).lower() not in (
            "auto", "low", "medium", "high", "standard", "hd"):
        raise ValueError("quality must be auto, low, medium, high, "
                         "standard or hd")
    transparent = _opt_bool(body.get("transparent_background"), False)
    if transparent and not caps.get("transparent_background"):
        raise ValueError(
            "%s does not offer transparent backgrounds here; "
            "nano-banana-3 does." % cfg.get("display_name"))
    return {
        "prompt": _media_prompt_text(body),
        "n": n,
        "aspect_ratio": _validate_aspect(body, cfg),
        "resolution": _validate_image_resolution(body, cfg),
        "response_format": response_format,
        "quality": str(quality).lower() if quality else None,
        "style": str(body.get("style"))[:200] if body.get("style") else None,
        "transparent_background": transparent,
    }


def _validate_video_opts(body, cfg):
    caps = cfg.get("capabilities") or {}
    durations = caps.get("durations") or [8]
    duration = _opt_int(body, "duration", None)
    if duration is None:
        duration = _opt_int(body, "seconds", 8)
    if duration < min(durations) or duration > max(durations):
        raise ValueError(
            "duration must be between %d and %d seconds for %s "
            "(offered: %s)"
            % (min(durations), max(durations), cfg.get("display_name"),
               ", ".join("%ds" % d for d in durations)))
    return {
        "prompt": _media_prompt_text(body),
        "duration": duration,
        "aspect_ratio": _validate_aspect(body, cfg),
        "resolution": _validate_video_resolution(body, cfg),
        "audio": _opt_bool(body.get("audio"), True),
    }


def _media_input_images(body, files=None, keys=("image", "images")):
    """Edit / reference inputs -> upload tuples for _upload_media.

    Accepts data URLs, public http(s) URLs (fetched later behind the
    SSRF guard) and multipart file parts. Size and type are checked
    here so junk is a 400, not an upstream surprise.
    """
    values = []
    for key in keys:
        value = body.get(key)
        if value in (None, ""):
            continue
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, list):
            values.extend(v for v in value if v not in (None, ""))
        elif isinstance(value, dict) and value.get("url"):
            values.append(value["url"])
        else:
            raise ValueError("%s must be a URL, a data URL, or a list of "
                             "them" % key)
    inputs = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError("input images must be URLs or data URLs")
        if value.startswith("data:"):
            decoded = _decode_data_url(value)
            if not decoded:
                raise ValueError("input image data URL could not be decoded")
            data, mime = decoded
            if not (mime or "").startswith("image/"):
                raise ValueError("input image must be an image (got %s)" % mime)
            if len(data) > MEDIA_INPUT_MAX_BYTES:
                raise ValueError("input image is too large (%d bytes > %d max)"
                                 % (len(data), MEDIA_INPUT_MAX_BYTES))
            inputs.append((data, mime, "image"))
        elif value.startswith(("http://", "https://")):
            inputs.append(("url:" + value, "image/png", "image"))
        else:
            raise ValueError("input image must be an http(s) URL or a "
                             "data: URL")
    for filename, mime, data in files or []:
        if not data:
            continue
        mime = (mime or "").split(";")[0].strip().lower()
        if not mime.startswith("image/"):
            mime = _detect_mime(data, fallback="")
        if not mime.startswith("image/"):
            raise ValueError("uploaded file '%s' is not an image"
                             % (filename or "image"))
        if len(data) > MEDIA_INPUT_MAX_BYTES:
            raise ValueError("uploaded image is too large (%d bytes > %d max)"
                             % (len(data), MEDIA_INPUT_MAX_BYTES))
        inputs.append((data, mime, "image", _safe_filename(filename, "image")))
    if len(inputs) > MEDIA_INPUT_MAX_COUNT:
        raise ValueError("at most %d input images per request"
                         % MEDIA_INPUT_MAX_COUNT)
    return inputs


def _parse_multipart(raw, content_type):
    """Small, bounded multipart/form-data parser (stdlib only, no cgi).

    Returns (fields, files): fields is a dict of text fields, files a
    list of (field_name, filename, mime, bytes). The caller has already
    capped the whole body; part count and per-file size are capped here.
    """
    match = re.search(r'boundary=(?:"([^"]+)"|([^;]+))', content_type or "")
    if not match:
        raise ValueError("multipart/form-data body has no boundary")
    boundary = (match.group(1) or match.group(2)).strip().encode("utf-8")
    if not boundary or len(boundary) > 200:
        raise ValueError("multipart boundary looks wrong")
    fields, files = {}, []
    parts = raw.split(b"--" + boundary)
    if len(parts) > 40:
        raise ValueError("multipart body has too many parts")
    for part in parts[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        elif part.startswith(b"\n"):
            part = part[1:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        elif part.endswith(b"\n"):
            part = part[:-1]
        head, sep, data = part.partition(b"\r\n\r\n")
        if not sep:
            head, sep, data = part.partition(b"\n\n")
        if not sep:
            continue
        headers = {}
        for line in head.replace(b"\r\n", b"\n").split(b"\n"):
            key, _, value = line.partition(b":")
            if value:
                headers[key.strip().lower().decode("utf-8", "replace")] = \
                    value.strip().decode("utf-8", "replace")
        disposition = headers.get("content-disposition", "")
        name_match = re.search(r'name="([^"]*)"', disposition)
        if not name_match:
            continue
        name = name_match.group(1)
        file_match = re.search(r'filename="([^"]*)"', disposition)
        if file_match is not None:
            if len(data) > MEDIA_INPUT_MAX_BYTES:
                raise ValueError(
                    "uploaded file '%s' is too large (%d bytes > %d max)"
                    % (file_match.group(1) or name, len(data),
                       MEDIA_INPUT_MAX_BYTES))
            files.append((name, file_match.group(1),
                          headers.get("content-type", ""), data))
        else:
            fields[name] = data.decode("utf-8", "replace")
    return fields, files


# -- Plan-aware preparation --------------------------------------------------

def _required_plan_for(name, cfg, opts):
    """Minimum known plan for this model WITH these options."""
    required = cfg.get("required_plan", "free")
    kind = cfg.get("kind", "chat")
    if kind == "image":
        if (opts.get("n") or 1) > PLAN_CAPABILITIES["free"]["max_images"] \
                or (opts.get("resolution") or "1K") != "1K":
            required = max(required, "pro", key=lambda p: PLAN_RANK[p])
    elif kind == "video":
        if (opts.get("duration") or 0) > PLAN_CAPABILITIES["pro"]["max_video_seconds"] \
                or opts.get("resolution") == "4K":
            required = "ultra"
    return required


def _plan_violations(name, cfg, opts, plan):
    """Human sentences for everything `plan` cannot do in this request."""
    matrix = PLAN_CAPABILITIES[plan]
    label = PLAN_LABELS[plan]
    problems = []
    if PLAN_RANK[plan] < PLAN_RANK[cfg.get("required_plan", "free")]:
        problems.append("%s needs %s" % (
            cfg.get("display_name", name),
            PLAN_LABELS[cfg.get("required_plan", "pro")]))
    if cfg.get("kind") == "image":
        limit = min((cfg.get("capabilities") or {}).get("max_images", 4),
                    matrix["max_images"])
        if (opts.get("n") or 1) > limit:
            problems.append(
                "n=%d exceeds the %s limit of %d images at once "
                "(Google AI Pro allows up to 10)"
                % (opts["n"], label, limit))
        if opts.get("resolution") and opts["resolution"] not in \
                matrix["image_resolutions"]:
            problems.append(
                "%s resolution needs Google AI Pro (%s is %s)"
                % (opts["resolution"], label,
                   "/".join(matrix["image_resolutions"])))
    if cfg.get("kind") == "video":
        if (opts.get("duration") or 0) > matrix["max_video_seconds"]:
            problems.append(
                "duration=%ds exceeds the %s limit of %ds%s"
                % (opts["duration"], label, matrix["max_video_seconds"],
                   " (Google AI Ultra allows 15s)" if plan == "pro" else "")
                if matrix["max_video_seconds"] else
                "video generation is not included in the %s plan" % label)
        if opts.get("resolution") == "4K" and plan != "ultra":
            problems.append("4K video needs Google AI Ultra")
    return problems


def _media_fallback(kind, name, cfg, opts, best_plan, edit=False):
    """Best honest substitute for `best_plan`, or None when there is one
    no plan connected here can do (e.g. any video on a free account).

    Returns (name, cfg, opts, fallback_report). Nothing is silent: the
    report names the requested model, the model used, why, and every
    option that was clamped.
    """
    if best_plan is None:
        return None
    matrix = PLAN_CAPABILITIES[best_plan]
    used_name, used_cfg, used = name, cfg, dict(opts)
    clamped, reasons = {}, []
    if kind == "image":
        if PLAN_RANK[best_plan] < PLAN_RANK[cfg.get("required_plan", "free")]:
            used_name = DEFAULT_IMAGE_MODEL
            used_cfg = dict(MODELS[used_name])
            reasons.append("%s needs %s; best connected plan is %s" % (
                cfg.get("display_name", name),
                PLAN_LABELS[cfg.get("required_plan", "pro")],
                PLAN_LABELS[best_plan]))
        limit = min((used_cfg.get("capabilities") or {}).get("max_images", 4),
                    matrix["max_images"])
        if used.get("n", 1) > limit:
            clamped["n"] = {"requested": used["n"], "used": limit}
            reasons.append("n clamped %d -> %d (%s limit)"
                           % (used["n"], limit, PLAN_LABELS[best_plan]))
            used["n"] = limit
        allowed = [r for r in (used_cfg.get("capabilities") or {}).get(
            "resolutions", []) if r in matrix["image_resolutions"]]
        if used.get("resolution") and used["resolution"] not in allowed:
            replacement = allowed[-1] if allowed else None
            clamped["resolution"] = {"requested": used["resolution"],
                                     "used": replacement}
            reasons.append("resolution clamped %s -> %s (%s limit)" % (
                used["resolution"], replacement, PLAN_LABELS[best_plan]))
            used["resolution"] = replacement
        if used.get("transparent_background") and not (
                used_cfg.get("capabilities") or {}).get("transparent_background"):
            clamped["transparent_background"] = {"requested": True,
                                                 "used": False}
            used["transparent_background"] = False
            reasons.append("transparent background dropped (not offered "
                           "by %s)" % used_cfg.get("display_name"))
    else:
        if not matrix["video"]:
            return None
        limit = min(max((cfg.get("capabilities") or {}).get("durations") or [8]),
                    matrix["max_video_seconds"])
        if used.get("duration", 8) > limit:
            clamped["duration"] = {"requested": used["duration"],
                                   "used": limit}
            reasons.append("duration clamped %ds -> %ds (%s limit)"
                           % (used["duration"], limit, PLAN_LABELS[best_plan]))
            used["duration"] = limit
        if used.get("resolution") == "4K" and best_plan != "ultra":
            clamped["resolution"] = {"requested": "4K", "used": "1080p"}
            reasons.append("resolution clamped 4K -> 1080p (%s limit)"
                           % PLAN_LABELS[best_plan])
            used["resolution"] = "1080p"
    if used_name == name and not clamped:
        return None
    return used_name, used_cfg, used, {
        "requested_model": name,
        "used_model": used_name,
        "reason": "; ".join(reasons) or "adjusted to the best connected plan",
        "clamped": clamped,
    }


def _prepare_media_request(kind, name, cfg, opts, auto_fallback=False,
                           edit=False):
    """Decide who may run this generation, before any upstream call.

    Returns (name, cfg, opts, fallback_or_None, account_filter).
    Eligible accounts are plan-sufficient and unblocked, lowest
    sufficient plan first (round-robin/LRU/affinity inside the tier);
    undetected-plan accounts only when no known-capable account exists
    and plan_try_unknown allows it; the legacy global cookie file when
    the pool is empty. Refusals are precise: 503 when nothing is
    connected, 403 "plan_limit" naming the limit and the plan needed.
    """
    healthy = _healthy_accounts(load_accounts())
    if not healthy:
        _ctx_set(account=None)
        if load_cookie()[0]:
            return name, cfg, opts, None, None  # legacy single cookie file
        need = ("a paid Google AI plan (Pro or Ultra) for video"
                if kind == "video" else "a signed-in Google account")
        raise GatewayError(
            "No healthy Gemini account is connected, so %s generation "
            "cannot run. Connect one in the dashboard (browser extension "
            "Import, automatic capture, or manual cookies) — this needs "
            "%s. If an account is connected but expired or cooling down, "
            "Renew it first." % (kind, need),
            status=503, code="no_healthy_account")

    def _route(model_name, model_cfg, options):
        capability = _capability_for_model(model_name, model_cfg)
        required = _required_plan_for(model_name, model_cfg, options)
        states = [_account_can(a, capability, required)[0] for a in healthy]
        if "known" in states:
            return (lambda a: _account_can(a, capability, required)[1]
                    if _account_can(a, capability, required)[0] == "known"
                    else None)
        if "unknown" in states and CONFIG.get("plan_try_unknown", True):
            return (lambda a: 10
                    if _account_can(a, capability, required)[0] == "unknown"
                    else None)
        return None

    account_filter = _route(name, cfg, opts)
    if account_filter is not None:
        return name, cfg, opts, None, account_filter

    best = _best_plan(healthy)
    if auto_fallback:
        substitute = _media_fallback(kind, name, cfg, opts, best, edit=edit)
        if substitute is not None:
            used_name, used_cfg, used_opts, report = substitute
            account_filter = _route(used_name, used_cfg, used_opts)
            if account_filter is not None:
                return used_name, used_cfg, used_opts, report, account_filter

    capability = _capability_for_model(name, cfg)
    required = _required_plan_for(name, cfg, opts)
    unknown = [a for a in healthy if _effective_plan(a) == "unknown"]
    hint = ""
    if unknown:
        hint = (" %d connected account(s) have an undetected plan: "
                "Renew one to re-detect, or set its plan manually in the "
                "dashboard (Accounts -> Plan) if you know it is %s."
                % (len(unknown), PLAN_LABELS[required]))
    blocked_capable = [
        a for a in healthy if capability in _account_blocks(a)
        and (_effective_plan(a) == "unknown"
             or PLAN_RANK[_effective_plan(a)] >= PLAN_RANK[required])]
    if blocked_capable:
        raise GatewayError(
            "Gemini Web recently paywalled %s for every connected "
            "account that could otherwise run it, so this request was "
            "not sent again. Renew an account to clear the learned "
            "block and retry, or connect a %s account.%s"
            % (cfg.get("display_name", name), PLAN_LABELS[required], hint),
            status=403, code="capability_blocked")
    problems = _plan_violations(name, cfg, opts, best) if best else []
    detail = "; ".join(problems) or (
        "%s with these options needs %s"
        % (cfg.get("display_name", name), PLAN_LABELS[required]))
    raise GatewayError(
        "%s. Connected accounts: %s. Connect a %s account, lower the "
        "options, or send \"auto_fallback\": true to use the best model "
        "and limits your connected plan can do (the substitution is "
        "always reported, never silent).%s"
        % (detail, _connected_plans_label(healthy),
           PLAN_LABELS[required], hint),
        status=403, code="plan_limit")


def _chat_account_filter(cfg):
    """Account preference for chat: known Pro first for Pro models, then
    undetected, then everyone else. Never a lockout — a free session
    still answers a Pro model, Gemini Web just routes it upstream."""
    if (cfg or {}).get("required_plan") != "pro":
        return None

    def _tier(account):
        plan = _effective_plan(account)
        if plan in PLAN_RANK and PLAN_RANK[plan] >= PLAN_RANK["pro"]:
            return 0
        return 1 if plan == "unknown" else 2

    return _tier


# -- Learned plan reality ----------------------------------------------------

def _learn_capability_block(account, capability, reason):
    if not account or not account.get("id"):
        return
    if _is_upstream_punt(str(reason or "")):
        return  # a punt upsell is protocol, never a plan verdict
    fresh = next((a for a in load_accounts() if a["id"] == account["id"]),
                 account)
    blocks = dict(fresh.get("capability_blocks") or {})
    blocks[capability] = {"at": int(time.time()),
                          "reason": str(reason or "")[:300]}
    confirmed = dict(fresh.get("capabilities_confirmed") or {})
    confirmed.pop(capability, None)
    _update_account(account["id"], capability_blocks=blocks,
                    capabilities_confirmed=confirmed)


def _learn_capability_success(account, capability):
    """A real gated success confirms the capability for that account
    (and clears any block). Plain images prove nothing about the plan,
    so they are not recorded as a confirmation."""
    if not account or not account.get("id") or capability == "images":
        return
    fresh = next((a for a in load_accounts() if a["id"] == account["id"]),
                 account)
    confirmed = dict(fresh.get("capabilities_confirmed") or {})
    confirmed[capability] = int(time.time())
    blocks = dict(fresh.get("capability_blocks") or {})
    blocks.pop(capability, None)
    _update_account(account["id"], capabilities_confirmed=confirmed,
                    capability_blocks=blocks)


# -- Upstream generation -----------------------------------------------------

def _image_generation_prompt(name, cfg, opts, edit=False, input_count=0):
    """The user's prompt, mostly clean.

    Tool mode (inner[49]=14) already says "make an image", the aspect
    buttons carry the ratio and the format slot says Image -- the old
    giant "Generate an image using X. Requirements: ..." chat prompt
    is exactly what made Gemini answer as chat. Only options with no
    slot travel as words, concisely: transparency (prompt wording is
    the evidenced route to a real alpha PNG), resolution, style,
    quality. The sub-model name stays out: Google picks it.
    """
    if edit:
        text = ("Edit the attached image%s: %s\nKeep everything the "
                "instruction does not mention unchanged."
                % ("s" if input_count > 1 else "", opts["prompt"]))
    else:
        text = opts["prompt"]
    additions = []
    if opts.get("transparent_background"):
        additions.append(
            "Isolated on a transparent background, PNG with a real "
            "alpha channel, zero white outline, zero outer glow, "
            "zero drop shadow.")
    if opts.get("resolution"):
        additions.append("Resolution: %s." % opts["resolution"])
    if opts.get("style"):
        additions.append("Style: %s." % opts["style"])
    if opts.get("quality") and opts["quality"] != "auto":
        additions.append("Quality: %s." % opts["quality"])
    return "\n".join([text] + additions)


def _video_generation_prompt(name, cfg, opts, input_count=0):
    """Clean prompt for the Videos tool (inner[49]=11).

    Orientation is a slot; duration / resolution / audio have no
    evidenced web slots, so they travel as one concise line and
    Gemini decides the final clip (about 10s, 1280x720 or 720x1280,
    with audio, per the recent public doc). 1:1 has no native
    button: landscape tool + a square-framing ask.
    """
    text = opts["prompt"]
    additions = []
    if input_count:
        additions.append("Use the attached image%s as the reference / "
                         "starting frame."
                         % ("s" if input_count > 1 else ""))
    if opts.get("aspect_ratio") == "1:1":
        additions.append("Square 1:1 framing, subject centred with "
                         "room to crop square.")
    bits = ["about %d seconds" % opts["duration"]]
    if opts.get("resolution"):
        bits.append(opts["resolution"])
    bits.append("with natural audio" if opts.get("audio") else "no audio")
    additions.append("Video: %s." % ", ".join(bits))
    return "\n".join([text] + additions)

def _media_upstream(prompt, cfg, file_refs=None, timeout=None,
                    media_request=None):
    """ONE StreamGenerate call in native tool mode; returns the raw body.

    This is the single mockable upstream seam for tests. Deliberately
    no automatic retries: a retry can spend a second image/video from
    the account's quota for a request Google may already have accepted.
    `media_request` carries the Images/Videos slots and picks the
    /image or /videos Referer (auth-user prefix included).
    """
    body = _build_payload(prompt, cfg["mode"], cfg["think"], file_refs,
                          cfg.get("extra"), media_request=media_request)
    resp = _post_stream(body, timeout or CONFIG.get("request_timeout_sec", 180),
                        referer_path=_media_referer_path(media_request))
    return resp.read().decode("utf-8", errors="replace")

def _unescape_upstream(raw):
    """Undo JSON escaping at any depth (finished-video URLs are known
    to arrive double-escaped: \\\\u003d for '=', \\\\u0026 for '&')."""
    text = raw or ""
    for _ in range(3):
        # Double-escaped JSON (\\\\u003d) collapses one level first,
        # or the decode below would leave a stray backslash in the URL.
        text = text.replace("\\\\u", "\\u").replace("\\\\/", "\\/")
        decoded = re.sub(r"\\u([0-9a-fA-F]{4})",
                         lambda m: chr(int(m.group(1), 16)), text)
        decoded = decoded.replace("\\/", "/").replace("&amp;", "&")
        if decoded == text:
            break
        text = decoded
    return text


def _is_google_media_host(host):
    host = (host or "").lower().rstrip(".")
    return any(host == suffix or host.endswith("." + suffix)
               for suffix in GOOGLE_MEDIA_HOST_SUFFIXES)


def _classify_media_url(url):
    """'image' / 'video' / None for a URL found in an upstream body."""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or not _is_google_media_host(host):
        return None
    path = parsed.path.lower()
    query = parsed.query.lower()
    # Placeholders in the reply text and account avatars are not results.
    if any(marker in path for marker in (
            "card_content", "image_generation_content",
            "video_generation_content", "media_generation_content")):
        return None
    if host.endswith("googleusercontent.com") and re.search(
            r"^/a[/-]", path):
        return None
    if re.search(r"\.(mp4|webm|mov|m4v)(\b|$)", path + "?" + query) \
            or "filename=video" in query \
            or (host.endswith("usercontent.google.com")
                and path.endswith("/download") and "video" in query):
        return "video"
    if host.endswith("usercontent.google.com") and path.endswith("/download"):
        return "video"  # Gemini's finished-media download endpoint
    return "image"


def _media_url_base_score(url):
    """(dedup base, size score): the same image at =s256 and =s2048 is
    one image, and the larger variant wins. No size suffix is treated
    as the original."""
    match = re.search(r"=([swh])(\d+)[\w-]*(\?[^#]*)?$", url)
    if not match:
        return url, 4096
    return url[:match.start()] + (match.group(3) or ""), int(match.group(2))


def _extract_generated_media(raw, kind):
    """Media + accompanying text from a FULL StreamGenerate body.

    Scans the whole (unescaped) response instead of one positional
    slot, because Google moves those slots: generated-image CDN URLs
    (preferring /gg-dl/ and /gg/ over any web image that wandered in),
    finished-video download URLs (preferred over thumbnails), inline
    base64 data URLs, deduped with the largest variant kept.
    """
    text = extract_response_text(raw)
    text = re.sub(
        r"https?://googleusercontent\.com/\w+_generation_content/\d+\n?",
        "", text).strip()
    decoded = _unescape_upstream(raw)
    found = []
    for match in re.finditer(r"https?://[^\s\"'\\<>\]\)\},]+", decoded):
        url = match.group(0).rstrip(".,;:")
        if _classify_media_url(url) == kind:
            found.append(url)
    if kind == "image":
        generated = [u for u in found if "/gg-dl/" in u or "/gg/" in u]
        if generated:
            found = generated
    else:
        downloads = [u for u in found
                     if "usercontent.google.com" in u and "/download" in u]
        if downloads:
            found = downloads
    best, order = {}, []
    for url in found:
        base, score = _media_url_base_score(url)
        if base not in best:
            best[base] = (score, url)
            order.append(base)
        elif score > best[base][0]:
            best[base] = (score, url)
    inline, seen = [], set()
    for match in re.finditer(
            r"data:(image/[\w.+-]+|video/[\w.+-]+);base64,([A-Za-z0-9+/=]{100,})",
            decoded):
        mime, b64 = match.group(1), match.group(2)
        if not mime.startswith(kind + "/") or b64[:64] in seen:
            continue
        seen.add(b64[:64])
        inline.append({"mime": mime, "b64": b64})
    return {"urls": [best[b][1] for b in order], "inline": inline,
            "text": text}


_PAYWALL_PATTERNS = (
    r"upgrade (?:to|for|with)[^.]{0,60}(?:google ai|gemini|ai )?(?:pro|ultra|plus|advanced|paid)",
    r"(?:requires|needs|only (?:available|for)|available (?:with|to|on))[^.]{0,60}(?:google ai (?:pro|ultra|plus)|gemini advanced|paid (?:plan|subscription)|subscription)",
    r"not (?:available|included) (?:on|with|in) your (?:current )?(?:plan|subscription|account)",
    r"(?:subscribe|subscription) (?:to|required|needed)",
    r"google ai (?:pro|ultra) (?:members|subscribers|plan) only",
    r"your (?:current )?plan (?:does ?n.t|does not|can.t|cannot) (?:include|support|allow)",
)
_QUOTA_PATTERNS = (
    r"(?:reached|hit|exceeded) your (?:daily |monthly )?(?:limit|quota)",
    r"limit of generated (?:images|videos)",
    r"try again (?:tomorrow|later|in \d+)",
    r"out of (?:credits|generations)",
)


def _media_failure(name, cfg, kind, text, raw=""):
    """(message, code, is_clear_paywall) for a media-less upstream reply.

    Only a CLEAR paywall is learned as a capability block; quota,
    refusals, pending video and protocol drift never downgrade an
    account.
    """
    display = cfg.get("display_name", name)
    lower = (text or "").lower()
    said = (" Gemini said: \"%s\"" % " ".join(text.split())[:240]) if text else ""
    if _is_upstream_punt(text, raw):
        # Before quota/paywall, always: this exact upsell was seen live
        # on a confirmed Pro account when generation was sent as chat.
        return (
            "Gemini answered with its generic \"upgrade to a Google AI "
            "plan\" upsell (the gemini_upsell punt) instead of running "
            "the %s tool. That is NOT a verdict on this account's plan "
            "-- it is what Gemini says when the generation tool mode "
            "was not invoked, so either Google changed the web "
            "protocol slots or this surface is not offered to the "
            "session right now. Nothing was learned against the "
            "account. Check the same account can make a %s at "
            "gemini.google.com/%s in your browser; if it can, capture "
            "that request with tools/capture_protocol.py (README: "
            "\"If generation breaks\") and compare slots 49/55.%s"
            % (kind, kind, "videos" if kind == "video" else "image", said),
            "upstream_punt", False)
    if kind == "video" and (
            "generating your video" in lower or "check back" in lower
            or "video is being" in lower or "still generating" in lower
            or "video_gen_chip" in (raw or "")):
        return (
            "Gemini accepted the %s request and says the video is still "
            "generating, but the response carried no finished video "
            "and no conversation id to poll. Video is asynchronous in "
            "Gemini Web: open gemini.google.com with this account and "
            "the clip may appear in the conversation there. Nothing "
            "was resubmitted, so no second quota unit was spent.%s"
            % (display, said),
            "upstream_pending", False)
    # Quota first: 'you reached your limit, upgrade for more' is a
    # limit, not proof the plan lacks the capability.
    if any(re.search(p, lower) for p in _QUOTA_PATTERNS):
        return (
            "This Gemini account has hit its %s generation limit for "
            "now. Wait for the limit to reset, or connect another "
            "account and the pool will use it.%s" % (kind, said),
            "upstream_quota", False)
    if any(re.search(p, lower) for p in _PAYWALL_PATTERNS):
        return (
            "Gemini Web paywalled %s for this account: it needs %s. "
            "Connect an account on that plan, check the account's plan "
            "in the dashboard (Renew re-detects; a manual override is "
            "under Accounts -> Plan), or pick a model your plan can "
            "use.%s"
            % (display, PLAN_LABELS[cfg.get("required_plan", "pro")], said),
            "upstream_paywall", True)
    if name.startswith("veo"):
        hint = ("%s lives in Flow and the Gemini API and may not be "
                "reachable through Gemini Web cookies at all — "
                "gemini-omni-1.2-flash is the in-app video model. "
                % display)
    elif kind == "video":
        hint = ("Omni video needs a paid Google AI plan (Pro or Ultra) "
                "on the signed-in account, and generation can also "
                "finish asynchronously in the web conversation. ")
    elif name == "nano-banana-pro":
        hint = "Nano Banana Pro needs a Google AI Pro or Ultra account. "
    else:
        hint = ""
    return (
        "Gemini Web replied without any %s, so there is nothing honest "
        "to return. %sLikely causes: the account is signed out or its "
        "cookies went stale (Renew it in the dashboard), the plan does "
        "not include this, the prompt was refused, or Google changed "
        "the web protocol.%s" % (kind, hint, said),
        "upstream_no_media", False)


class _AllowlistRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirects may only stay on allowlisted Google media hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme != "https" or not _is_google_media_host(parsed.hostname):
            raise ValueError("generated-media redirect left the Google "
                             "media allowlist: %s" % (parsed.hostname or newurl))
        _assert_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download_generated_media(url, max_bytes=None):
    """Fetch one generated-media URL for b64_json. Returns (bytes, mime).

    HTTPS + Google media host allowlist + SSRF guard + size cap, and
    redirects re-checked. Anonymous first; the leased account's cookies
    are retried only when an allowlisted Google host refuses (generated
    URLs are sometimes session-bound), never sent anywhere else.
    """
    parsed = urllib.parse.urlparse(url or "")
    if parsed.scheme != "https" or not _is_google_media_host(parsed.hostname):
        raise ValueError(
            "Refusing to download generated media from a non-Google "
            "host: %s (allowed: %s)"
            % (parsed.hostname or url, ", ".join(GOOGLE_MEDIA_HOST_SUFFIXES)))
    _assert_public_url(url)
    limit = max_bytes or CONFIG.get("generated_media_max_bytes",
                                    GENERATED_MEDIA_MAX_BYTES)
    auth_user = _effective_auth_user()
    session_bound = (parsed.hostname or "").lower().endswith(
        "usercontent.google.com")
    if session_bound and auth_user and "authuser=" not in (parsed.query or ""):
        url = url + ("&" if parsed.query else "?") + "authuser=" + auth_user

    def _fetch(headers):
        req = urllib.request.Request(url, headers=headers)
        opener = _opener(extra_handlers=[_AllowlistRedirectHandler()])
        with opener.open(req, timeout=60) as resp:
            mime = (resp.headers.get("Content-Type") or "").split(";")[0] \
                .strip().lower()
            chunks, total = [], 0
            while True:
                chunk = resp.read(min(1024 * 1024, limit - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise GatewayError(
                        "Generated media is too large to inline as "
                        "b64_json (%d bytes > %d max); use "
                        "response_format \"url\" instead." % (total, limit),
                        status=502, code="media_too_large")
                chunks.append(chunk)
            return b"".join(chunks), mime

    headers = {"User-Agent": USER_AGENT, "Referer": GEMINI_ORIGIN + "/"}
    if auth_user:
        headers["X-Goog-AuthUser"] = auth_user
    if session_bound:
        cookie_str, sapisid = load_cookie()
        if cookie_str:
            headers["Cookie"] = cookie_str
        if sapisid:
            headers["Authorization"] = make_sapisidhash(sapisid)
    try:
        return _fetch(headers)
    except urllib.error.HTTPError as exc:
        cookie_str, sapisid = load_cookie()
        if exc.code not in (401, 403) or not cookie_str:
            raise GatewayError(
                "Google refused the generated-media download (HTTP %d). "
                "Generated URLs can be session-bound or short-lived; "
                "response_format \"url\" and opening the link promptly "
                "in the signed-in browser is the reliable path." % exc.code,
                status=502, code="media_download_failed")
        headers["Cookie"] = cookie_str
        if sapisid:
            headers["Authorization"] = make_sapisidhash(sapisid)
        try:
            return _fetch(headers)
        except Exception as retry_exc:  # noqa: BLE001
            raise GatewayError(
                "Google refused the generated-media download even with "
                "the account session (%s). Generated URLs can be "
                "session-locked to the browser tab; use response_format "
                "\"url\" and open the link promptly while signed in."
                % retry_exc, status=502, code="media_download_failed")
    except (ValueError, GatewayError):
        raise
    except Exception as exc:  # noqa: BLE001
        raise GatewayError("Generated-media download failed: %s" % exc,
                           status=502, code="media_download_failed")


# -- Video result polling (hNvQHb) -------------------------------------------
# Facts: batchexecute transport + hNvQHb args captured from the app's
# own XHR (AndrewDongminYoo/user-scripts blueprint, 2026-07-12:
# ["c_<id>",10,null,1,[1],[4],null,1] -- some clients send [0] where
# the capture has [1]; the captured form wins), tokens SNlM0e/FdrFJe/
# cfb2h from WIZ_global_data, x-same-domain: 1. Recent video doc:
# poll every 10s, finished card's download URL is on
# contribution.usercontent.google.com. Polling only READS history;
# the prompt is never resubmitted.

def _conversation_id_from_raw(raw):
    """c_<hex> from a StreamGenerate body: structured first
    (inner[1][0] in the wrb.fr lines), regex over the unescaped
    body as fallback. None when Google sent no conversation."""
    for line in (raw or "").split("\n"):
        if '"wrb.fr"' not in line:
            continue
        try:
            inner = json.loads(json.loads(line)[0][2])
        except (ValueError, IndexError, TypeError):
            continue
        if isinstance(inner, list) and len(inner) > 1:
            head = inner[1]
            candidates = head if isinstance(head, list) else [head]
            for cand in candidates:
                if isinstance(cand, str) and re.fullmatch(
                        r"c_[0-9a-f]{8,}", cand):
                    return cand
                if isinstance(cand, list):
                    for sub in cand:
                        if isinstance(sub, str) and re.fullmatch(
                                r"c_[0-9a-f]{8,}", sub):
                            return sub
    match = re.search(r"\bc_[0-9a-f]{8,}\b", _unescape_upstream(raw or ""))
    return match.group(0) if match else None


def _read_conversation_raw(conversation_id, timeout=30):
    """One hNvQHb batchexecute read of a saved conversation.

    The mockable polling seam for tests. Auth-user aware end to end:
    /u/N/ path, source-path, X-Goog-AuthUser, and that account's own
    page tokens.
    """
    tokens = _page_tokens()
    if not tokens.get("at") or not tokens.get("f_sid"):
        tokens = _page_tokens(force=True)
    if not tokens.get("at"):
        raise RuntimeError(
            "no signed-in page token (SNlM0e) for this account, so the "
            "conversation cannot be polled -- the session may be stale")
    prefix = _account_prefix()
    query = urllib.parse.urlencode({
        "rpcids": "hNvQHb",
        "source-path": "%s/app" % prefix,
        "bl": tokens.get("bl") or CONFIG["gemini_bl"],
        "f.sid": tokens.get("f_sid", ""),
        "hl": "en",
        "_reqid": int(time.time()) % 1000000,
        "rt": "c",
    })
    args = [conversation_id, 10, None, 1, [1], [4], None, 1]
    body = urllib.parse.urlencode({
        "f.req": json.dumps([[["hNvQHb", json.dumps(args), None,
                               "generic"]]]),
        "at": tokens["at"],
    })
    req = urllib.request.Request(
        "%s%s/_/BardChatUi/data/batchexecute?%s"
        % (GEMINI_ORIGIN, prefix, query),
        data=body.encode(),
        headers=_gemini_headers(
            {"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"}),
        method="POST")
    resp = _opener().open(req, timeout=timeout)
    return resp.read().decode("utf-8", errors="replace")


def _poll_video_conversation(conversation_id, timeout, initial_text="",
                             interval=None, sleep_fn=None, clock=None):
    """Poll history until the clip appears. Returns (media, polls,
    last_error); media is None on timeout. Injectable interval /
    sleep / clock so tests run instantly with no network. A failed
    poll read is remembered and retried -- reads are free, unlike
    the submission, which is never repeated."""
    if interval is None:
        try:
            interval = float(CONFIG.get("video_poll_interval_sec", 10))
        except (TypeError, ValueError):
            interval = 10.0
    sleep_fn = sleep_fn or time.sleep
    clock = clock or time.monotonic
    deadline = clock() + max(0.0, float(timeout or 0))
    polls, last_error = 0, ""
    while True:
        remaining = deadline - clock()
        if polls and remaining <= 0:
            break
        if interval > 0:
            sleep_fn(min(interval, max(0.0, remaining)) if polls or remaining > 0 else 0)
        polls += 1
        try:
            raw = _read_conversation_raw(conversation_id)
            media = _extract_generated_media(raw, "video")
        except Exception as exc:  # noqa: BLE001 - a read may be retried
            last_error = str(exc)
            media = None
        if media and (media["urls"] or media["inline"]):
            # History text slots differ from StreamGenerate's; the
            # submission's own reply is the trustworthy caption.
            media["text"] = initial_text or media["text"]
            return media, polls, last_error
        if clock() >= deadline:
            break
    return None, polls, last_error


def _run_media_generation(kind, name, cfg, prompt, inputs, account_filter,
                          timeout=None, media_request=None):
    """Lease an eligible account, upload inputs, generate, extract.

    Images: the tool returns one image per request (live evidence),
    so n>1 is up to n SEQUENTIAL requests -- exactly what the caller
    asked to spend, never a silent retry of a failed one. The first
    failure stops the run; images already made are returned with a
    partial_error instead of being thrown away. Video: submitted
    ONCE, then the saved conversation is polled (reads only).
    A clear paywall is learned per account; a punt, quota, 1053 or
    transient error never downgrades an account's plan.
    """
    account = _acquire_account(account_filter=account_filter)
    _ctx_set(account=account,
             account_id=(account or {}).get("id") or "default",
             model=name)
    try:
        refs = _upload_media(inputs) if inputs else None
        if inputs and len(refs or []) != len(inputs):
            raise GatewayError(
                "Could not upload every input image to Gemini Web "
                "(%d of %d). The account session may be stale -- Renew "
                "it in the dashboard -- or a remote image URL could not "
                "be fetched." % (len(refs or []), len(inputs)),
                status=502, code="media_upload_failed")

        def _once(call_timeout):
            try:
                raw = _media_upstream(prompt, cfg, refs,
                                      timeout=call_timeout,
                                      media_request=media_request)
            except Exception as exc:  # noqa: BLE001
                _note_account_result(account, False, error=str(exc))
                raise GatewayError(
                    "Gemini Web %s request failed: %s. Check the account "
                    "session (Renew it), your connection, and try again."
                    % (kind, exc), status=502, code="upstream_error")
            try:
                return raw, _extract_generated_media(raw, kind)
            except RuntimeError as exc:  # BardErrorInfo and friends
                if "1053" in str(exc):
                    # The one error the July capture tied to tool-mode
                    # slots in a fresh conversation. Protocol, not the
                    # account: no cooldown, no block, no blind retry.
                    raise GatewayError(
                        "Gemini rejected the %s tool request with "
                        "BardErrorInfo [1053]. Public captures tie 1053 "
                        "to generation slot drift (inner[49]/turn "
                        "shape), not to your plan or cookies, and the "
                        "gateway will not blind-retry it at quota cost. "
                        "Make one %s at gemini.google.com/%s in your "
                        "browser, capture it with "
                        "tools/capture_protocol.py (README: \"If "
                        "generation breaks\"), and the slots can be "
                        "corrected from the redacted output."
                        % (kind, kind,
                           "videos" if kind == "video" else "image"),
                        status=502, code="upstream_protocol_error")
                _note_account_result(account, False, error=str(exc))
                raise GatewayError(
                    "Gemini Web rejected the %s request (%s). The session "
                    "may be stale (Renew the account), or Google changed "
                    "the web protocol." % (kind, exc),
                    status=502, code="upstream_error")

        def _fail(media, raw):
            message, code, paywall = _media_failure(
                name, cfg, kind, media["text"], raw)
            if paywall:
                _learn_capability_block(
                    account, _capability_for_model(name, cfg),
                    media["text"][:200] or message)
            return GatewayError(message, status=502, code=code)

        if kind == "video":
            budget = timeout or CONFIG.get("video_timeout_sec", 900)
            raw, media = _once(min(int(budget), 300))
            if not media["urls"] and not media["inline"]:
                _msg, code, _pay = _media_failure(
                    name, cfg, kind, media["text"], raw)
                conversation = None
                if code not in ("upstream_punt", "upstream_quota",
                                "upstream_paywall"):
                    conversation = _conversation_id_from_raw(raw)
                if not conversation:
                    raise _fail(media, raw)
                found, polls, last_error = _poll_video_conversation(
                    conversation, budget, initial_text=media["text"])
                if found is None:
                    link = "%s%s/app/%s" % (GEMINI_ORIGIN,
                                            _account_prefix(),
                                            conversation[2:])
                    raise GatewayError(
                        "Gemini accepted the video and saved the "
                        "conversation, but no finished clip appeared "
                        "after %d history poll(s) over %ss. It may "
                        "still finish there: %s -- open it with this "
                        "account before submitting again, because a "
                        "new submission spends another video from the "
                        "quota.%s"
                        % (polls, budget, link,
                           (" Last poll error: %s" % last_error)
                           if last_error else ""),
                        status=502, code="upstream_pending")
                media = found
        else:
            wanted = max(1, int((media_request or {}).get("n") or 1))
            media = {"urls": [], "inline": [], "text": ""}
            for attempt in range(wanted):
                if len(media["urls"]) + len(media["inline"]) >= wanted:
                    break
                try:
                    raw, got = _once(timeout)
                except GatewayError as exc:
                    if attempt and (media["urls"] or media["inline"]):
                        media["partial_error"] = {"message": exc.message,
                                                  "code": exc.code}
                        break
                    raise
                if not got["urls"] and not got["inline"]:
                    error = _fail(got, raw)
                    if media["urls"] or media["inline"]:
                        media["partial_error"] = {"message": error.message,
                                                  "code": error.code}
                        break
                    raise error
                new = [u for u in got["urls"] if u not in media["urls"]]
                media["urls"].extend(new)
                for item in got["inline"]:
                    if item["b64"][:64] not in [i["b64"][:64]
                                                for i in media["inline"]]:
                        media["inline"].append(item)
                        new.append(item)
                media["text"] = media["text"] or got["text"]
                if not new:
                    break  # same image again: stop spending quota
        _note_account_result(account, True,
                             tokens=estimate_tokens(media["text"]))
        _learn_capability_success(account, _capability_for_model(name, cfg))
        return media, account
    finally:
        _release_account(account)

# -- Video jobs ---------------------------------------------------------------
# Persisted in data/video_jobs.json (atomic writes, 0600, no cookies, no
# keys, no input-image bytes — inputs live only in the worker thread).
# A job that was queued/running when the server stopped is marked failed
# on the next start with a clear message, never silently re-run: Google
# may already have spent the generation.

_video_jobs_lock = threading.Lock()


def _video_jobs_path():
    return os.path.join(_data_dir(), "video_jobs.json")


def _load_video_jobs():
    jobs = _json_load(_video_jobs_path(), [])
    return jobs if isinstance(jobs, list) else []


def _prune_video_jobs(jobs):
    try:
        days = float(CONFIG.get("video_job_retention_days", 7))
    except (TypeError, ValueError):
        days = 7.0
    if days <= 0:
        return jobs
    cutoff = time.time() - days * 86400
    return [j for j in jobs
            if j.get("status") in ("queued", "running")
            or (j.get("updated_at") or 0) >= cutoff]


def _save_video_job(job):
    with _video_jobs_lock:
        jobs = _prune_video_jobs(_load_video_jobs())
        jobs = [j for j in jobs if j.get("id") != job["id"]] + [job]
        _json_save(_video_jobs_path(), jobs)
    return job


def _update_video_job(job_id, **fields):
    with _video_jobs_lock:
        jobs = _load_video_jobs()
        updated = None
        for job in jobs:
            if job.get("id") == job_id:
                job.update(fields)
                job["updated_at"] = int(time.time())
                updated = job
        if updated is not None:
            _json_save(_video_jobs_path(), _prune_video_jobs(jobs))
        return updated


def _get_video_job(job_id):
    return next((j for j in _load_video_jobs() if j.get("id") == job_id), None)


def _recover_video_jobs():
    """Startup recovery: interrupted jobs fail clearly, never re-run."""
    with _video_jobs_lock:
        jobs = _load_video_jobs()
        changed = False
        for job in jobs:
            if job.get("status") in ("queued", "running"):
                job.update({
                    "status": "failed",
                    "updated_at": int(time.time()),
                    "error": {"message": "The gateway restarted while this "
                                         "video job was %s, so it was not "
                                         "re-run (Google may already have "
                                         "spent the generation). Check "
                                         "gemini.google.com, or submit it "
                                         "again." % job.get("status"),
                              "code": "server_restarted"},
                })
                changed = True
        if changed:
            _json_save(_video_jobs_path(), _prune_video_jobs(jobs))
    return jobs


def _public_video_job(job):
    public = {
        "id": job["id"], "object": "video.job",
        "status": job.get("status", "queued"),
        "model": job.get("model"), "prompt": job.get("prompt", ""),
        "created_at": job.get("created_at"),
        "updated_at": job.get("updated_at"),
        "data": job.get("data") or [],
        "text": job.get("text") or "",
        "error": job.get("error"),
    }
    if job.get("fallback"):
        public["fallback"] = job["fallback"]
    if job.get("options"):
        public["options"] = job["options"]
    return public


def _execute_video_job(job_id, name, cfg, prompt, inputs, account_filter,
                       key_id=None, request_user=None, media_request=None):
    _ctx_set(account=None, account_id=None, model=name, key_id=key_id,
             request_user=request_user)
    _update_video_job(job_id, status="running")
    try:
        media, _account = _run_media_generation(
            "video", name, cfg, prompt, inputs, account_filter,
            timeout=CONFIG.get("video_timeout_sec", 900),
            media_request=media_request)
        data = [{"url": url} for url in media["urls"]]
        if not data:
            for item in media["inline"]:
                if len(item["b64"]) <= 4 * 1024 * 1024:
                    data.append({"url": "data:%s;base64,%s"
                                        % (item["mime"], item["b64"])})
        if not data:
            raise GatewayError(
                "Gemini returned video bytes too large to store in a "
                "job record and no URL; open gemini.google.com with "
                "this account to download the clip.",
                status=502, code="upstream_no_media")
        _update_video_job(job_id, status="succeeded", data=data,
                          text=media["text"], error=None)
    except GatewayError as exc:
        _update_video_job(job_id, status="failed",
                          error={"message": exc.message, "code": exc.code})
    except Exception as exc:  # noqa: BLE001 - a job must always terminate
        _update_video_job(job_id, status="failed",
                          error={"message": "Video generation failed: %s"
                                            % exc,
                                 "code": "upstream_error"})


# -- Plan detection ------------------------------------------------------------
# Best effort and deliberately conservative. No public write-up documents
# a stable "plan" field in the Gemini Web bootstrap, and a free page is
# full of "Google AI Pro" upsell copy — so bare marketing text NEVER
# classifies an account. Only structured evidence counts:
#   1. a subscription/plan/tier/entitlement KEY whose value names a tier
#      (upsell/offer/available keys and values excluded);
#   2. a true boolean subscriber flag (isUltraSubscriber, hasGeminiAdvanced);
#   3. explicit current-plan phrasing ("your current plan is Google AI Pro").
# Anything weaker, conflicting, or signed-out is "unknown", which may
# still attempt everything. Page HTML is parsed in memory and discarded:
# never stored, never logged.

_PLAN_KEY_RE = re.compile(
    r"""["']([\w.-]{0,60})["']\s*[:=]\s*["']([^"']{1,80})["']""")
_PLAN_FLAG_RE = re.compile(
    r"""["']((?:is|has)[\w.-]{0,50})["']\s*[:=]\s*(?:true|1)\b""",
    re.IGNORECASE)
_PLAN_PHRASE_RE = re.compile(
    r"(?:your current plan|current plan|current subscription|"
    r"you(?:'re| are) (?:on|subscribed to|a member of)|"
    r"subscription plan)\s*(?:is|:)?\s*(?:the\s*)?(?:google ai\s*|gemini\s*)?"
    r"(ultra|pro|plus|advanced|free)\b", re.IGNORECASE)
_PLAN_KEY_WANTED = re.compile(
    r"(current|user|account|subscription|entitlement|membership|active|my|ai|gemini|google)"
    r"[\w.-]*(plan|tier|subscription|product|entitlement)"
    r"|^(plan|tier|subscription)(type|name|id|level|status|tier)?$",
    re.IGNORECASE)
_PLAN_MARKETING = re.compile(
    r"upsell|upgrade|offer|promo|marketing|available|eligible|target|"
    r"recommended|compare|pricing|price|trial_offer|campaign",
    re.IGNORECASE)


def _plan_from_token(text):
    value = re.sub(r"[^a-z]", "", str(text or "").lower())
    if "ultra" in value:
        return "ultra"
    if "plus" in value:
        return "plus"
    if "pro" in value or "advanced" in value or "premium" in value:
        return "pro"
    if value in ("free", "none", "basic", "freetier", "noplan",
                 "nosubscription", "standard"):
        return "free"
    return None


def _detect_plan_from_html(html):
    """Conservative plan from a signed-in Gemini app page (see above)."""
    if not html or ("SNlM0e" not in html and "thykhd" not in html):
        return "unknown"  # signed-out / interstitial page proves nothing
    text = _unescape_upstream(html)
    findings = set()
    for key, value in _PLAN_KEY_RE.findall(text):
        if _PLAN_MARKETING.search(key) or _PLAN_MARKETING.search(value):
            continue
        if not _PLAN_KEY_WANTED.search(key):
            continue
        plan = _plan_from_token(value)
        if plan:
            findings.add(plan)
    for key in _PLAN_FLAG_RE.findall(text):
        if _PLAN_MARKETING.search(key):
            continue
        if not re.search(r"subscriber|subscription|plan|tier|member|"
                         r"advanced|premium|paid|user|account", key,
                         re.IGNORECASE):
            continue
        plan = _plan_from_token(key)
        if plan:
            findings.add(plan)
    for token in _PLAN_PHRASE_RE.findall(text):
        plan = _plan_from_token(token)
        if plan:
            findings.add(plan)
    if not findings:
        return "unknown"
    if "free" in findings and len(findings) > 1:
        return "unknown"  # conflicting evidence is not evidence
    return max(findings, key=lambda p: PLAN_RANK[p])


def _fetch_account_app_page(account, timeout=15):
    """The account's signed-in Gemini app page, in memory only.

    The single mockable seam for plan-detection tests. Returns "" on any
    failure; the HTML is never stored or logged by callers.
    """
    cookie_str = (account or {}).get("cookie", "") or ""
    if not cookie_str and (account or {}).get("cookie_file"):
        try:
            with open(account["cookie_file"], "r", encoding="utf-8") as f:
                cookie_str = f.read().strip()
        except OSError:
            return ""
    if not cookie_str:
        return ""
    try:
        cookie_str, sapisid = _cookie_from_text(cookie_str)
    except (ValueError, AttributeError):
        sapisid = None
    prefix = _account_prefix(account)
    headers = {"User-Agent": USER_AGENT, "Cookie": cookie_str}
    if _effective_auth_user(account):
        headers["X-Goog-AuthUser"] = _effective_auth_user(account)
    if sapisid:
        headers["Authorization"] = make_sapisidhash(sapisid)
    try:
        req = urllib.request.Request("%s%s/app" % (GEMINI_ORIGIN, prefix),
                                     headers=headers)
        with _opener().open(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001 - detection must never break auth
        log("Plan detection fetch failed for %s: %s"
            % ((account or {}).get("id"), type(exc).__name__))
        return ""


def _detect_account_plan(account, force=False):
    """Detect + store one account's plan (best effort, never raises).

    A weak/unknown result keeps the last known plan rather than
    downgrading on missing markers; plan_checked_at always moves so
    keepalive does not hammer the page. Manual overrides are untouched.
    """
    if not account or not account.get("id"):
        return "unknown"
    if not CONFIG.get("plan_detection_enabled", True):
        return account.get("plan_detected") or "unknown"
    checked = account.get("plan_checked_at") or 0
    if not force and time.time() - checked < 6 * 3600:
        return account.get("plan_detected") or "unknown"
    try:
        detected = _detect_plan_from_html(_fetch_account_app_page(account))
    except Exception:  # noqa: BLE001
        detected = "unknown"
    previous = account.get("plan_detected") or "unknown"
    stored = detected if detected != "unknown" else previous
    _update_account(account["id"], plan_detected=stored,
                    plan_checked_at=int(time.time()))
    return stored


def _detect_plan_soon(account_id):
    """Background plan detection after capture / import / manual add, so
    connecting an account never waits on (or fails because of) it."""
    if not CONFIG.get("plan_detection_enabled", True):
        return None

    def _run():
        account = next((a for a in load_accounts()
                        if a["id"] == account_id), None)
        if account:
            _detect_account_plan(account, force=True)

    thread = threading.Thread(target=_run, daemon=True,
                              name="plan-detect-%s" % account_id)
    thread.start()
    return thread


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


def _model_object(name, cfg, accounts=None):
    """One /v1/models entry. supports_image/video mean INPUT support;
    kind + capabilities describe generation. available/lock_reason are
    computed from the healthy connected accounts (null = cannot know,
    never locked on a guess)."""
    kind = cfg.get("kind", "chat")
    caps = cfg.get("capabilities") or {}
    available, lock_reason = _model_availability(name, cfg, accounts)
    if kind == "chat":
        supports = {"supports_image": True, "supports_video": True,
                    "supports_files": True, "supports_pdf": True,
                    "supports_audio": True}
    elif kind == "image":
        supports = {"supports_image": bool(caps.get("edit")),
                    "supports_video": False, "supports_files": False,
                    "supports_pdf": False, "supports_audio": False}
    else:
        supports = {"supports_image": bool(caps.get("image_input")),
                    "supports_video": bool(caps.get("edit")),
                    "supports_files": False, "supports_pdf": False,
                    "supports_audio": False}
    entry = {
        "id": name,
        "object": "model",
        "created": 1765400000,
        "owned_by": "google",
        "description": cfg["desc"],
        "context_window": cfg.get("context_window"),
        "max_output_tokens": cfg.get("max_output_tokens"),
        "kind": kind,
        "display_name": cfg.get("display_name", name),
        "default_for": cfg.get("default_for"),
        "capabilities": dict(caps),
        "required_plan": cfg.get("required_plan", "free"),
        "plan_limits": _model_plan_limits(name, cfg),
        "available": available,
        "lock_reason": lock_reason,
        "backend": cfg.get("backend", "gemini"),
        "backends": list(cfg.get("backends") or ["gemini"]),
        "flow_model": cfg.get("flow_model"),
        "base_url": _gateway_base_url(),
    }
    entry.update(supports)
    return entry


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

    def _acquire_for_request(self, account_filter=None):
        """Take an account concurrency slot for this HTTP request. The
        do_* finally block always releases it, so streaming returns,
        errors and client disconnects can never leak a slot."""
        account = _acquire_account(account_filter=account_filter)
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
                        "POST /v1/images/generations",
                        "POST /v1/images/edits",
                        "POST /v1/videos/generations",
                        "GET /v1/videos/{id}",
                        "GET /v1/plan",
                        "GET /v1/backends",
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
            if path == "/v1/plan":
                return self._handle_plan()
            if path == "/v1/backends":
                return self._send_json({"backends": _backends_status(),
                                        "default": "gemini"})
            if path.startswith("/v1/videos/"):
                return self._handle_video_get(
                    urllib.parse.unquote(path[len("/v1/videos/"):]).strip("/"))
            if path == "/v1/models":
                allowed = (self._key_record or {}).get("allowed_models") or []
                healthy = _healthy_accounts(load_accounts())
                return self._send_json({
                    "object": "list",
                    "data": [_model_object(n, c, healthy)
                             for n, c in MODELS.items()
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
                            "displayName": c.get("display_name", n),
                            "description": c["desc"],
                            "kind": c.get("kind", "chat"),
                            "inputTokenLimit": c.get("context_window"),
                            "outputTokenLimit": c.get("max_output_tokens"),
                            # Generation models are listed too, with the
                            # method they actually serve on this gateway
                            # (POST /v1/images/* or /v1/videos/*), never
                            # dressed up as generateContent.
                            "supportedGenerationMethods": (
                                ["generateContent", "streamGenerateContent"]
                                if c.get("kind", "chat") == "chat" else
                                ["generateImages"] if c.get("kind") == "image"
                                else ["generateVideos"]),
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
            if path == "/v1/images/generations":
                return self._handle_images(edit=False)
            if path == "/v1/images/edits":
                return self._handle_images(edit=True)
            if path in ("/v1/videos/generations", "/v1/videos"):
                return self._handle_videos_create()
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
                "plans": _plan_counts(_healthy_accounts(accounts)),
                "best_plan": _best_plan(_healthy_accounts(accounts)),
                "models": {kind: len(_models_of_kind(kind))
                           for kind in ("chat", "image", "video")},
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
          checked for the two CORE cookies (__Secure-1PSID + SAPISID;
          modern Google sessions often have no SID/HSID/APISID at all),
          validated with the same lightweight check capture_cookies.py
          uses, de-duplicated by SAPISID (or a __Secure-1PSID hash),
          and added to the pool. No local browser is touched.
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
            seen = "; ".join(
                "%s/%s found: %s" % (r.get("browser"), r.get("profile"),
                                     ", ".join(r.get("found") or []) or "none")
                for r in results[:4])
            return self._send_error_json(
                "No usable Gemini session found in any browser profile on "
                "this machine. Only two cookies are required "
                "(__Secure-1PSID and SAPISID) — sign in at "
                "gemini.google.com in Chrome, Edge or Brave, then try "
                "again.%s" % ((" Cookie names seen (never values): " + seen)
                              if seen else ""),
                422, "capture_failed")
        complete.sort(key=lambda r: (r.get("validated") is not True,
                                     r.get("validated") is None))
        best = complete[0]
        cookie = best["cookie"]
        # De-duplicate: same session identity already in the pool?
        identity = capture_cookies.cookie_identity(cookie)
        if identity:
            for account in load_accounts():
                existing = capture_cookies.cookie_identity(
                    account.get("cookie", "") or "")
                if (existing and existing == identity
                        and not capture_cookies.normalise_auth_user(
                            account.get("auth_user"))):
                    _update_account(account["id"], cookie=cookie)
                    shared = _propagate_shared_cookie(
                        cookie, exclude_id=account["id"],
                        validated=best.get("validated"))
                    account = next(a for a in load_accounts()
                                   if a["id"] == account["id"])
                    return self._send_json({
                        "account": _public_account(account),
                        "already_exists": True, "refreshed": True,
                        "shared_accounts_refreshed": shared,
                        "source": "%s / %s" % (best["browser"], best["profile"]),
                        "browser": best["browser"],
                        "profile": best["profile"],
                        "validated": best.get("validated"),
                        "validation_detail": best.get("validation_detail", ""),
                        "captured": best.get("found", []),
                    }, status=200)
        label = label_override or "%s (%s)" % (best["browser"], best["profile"])
        account = add_account(label, cookie=cookie)
        _detect_plan_soon(account["id"])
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
        "source": "extension"}. Only the two CORE cookies are required
        (__Secure-1PSID + SAPISID): modern Google/Brave sessions often
        have no SID/HSID/APISID at all, and live validation — not a
        cookie checklist — decides whether the session works. The set
        is canonicalised to known session cookies, validated (when
        enabled), and de-duplicated by SAPISID / __Secure-1PSID hash.
        """
        pairs = capture_cookies.parse_cookie_string(cookie)
        missing = [n for n in capture_cookies.CORE_COOKIES if not pairs.get(n)]
        found_names = [n for n in capture_cookies.KNOWN_COOKIES
                       if pairs.get(n)]
        auth_user = capture_cookies.normalise_auth_user(
            body.get("auth_user"))
        if missing:
            return self._send_error_json(
                "Core Gemini cookies missing: %s (found: %s). Only "
                "__Secure-1PSID and SAPISID are required — open "
                "gemini.google.com, sign in, then try Import again."
                % (", ".join(missing), ", ".join(found_names) or "none"),
                400, "incomplete_cookies")
        # Proven minimal set first; 1P extras only if minimal is
        # rejected. __Host-*/__Secure-3P* are never sent: replaying
        # that stack got HTTP 302 live for a working session.
        cookie = capture_cookies.build_cookie_string(pairs)
        label = (body.get("label") or "").strip() or "Extension"
        validate = bool(body.get("validate", True))
        validated, detail = None, "validation skipped"
        if validate:
            validated, detail, cookie = (
                capture_cookies.resolve_validated_cookie(
                    capture_cookies.build_cookie_string(pairs, extended=True),
                    auth_user=auth_user or None))
            if validated is False:
                return self._send_error_json(
                    "Gemini did not accept this session: %s. Core "
                    "cookies were present, so this is a rejected or "
                    "rotated session, not a missing-cookie problem. "
                    "Refresh gemini.google.com in this browser (make "
                    "sure the account you want is the one showing), "
                    "then Import again; signing out and back in is "
                    "the last resort. Cookie names supplied (never "
                    "values): %s." % (detail, ", ".join(found_names)),
                    422, "cookie_invalid")
        identity = capture_cookies.cookie_identity(cookie)
        if identity:
            for account in load_accounts():
                existing = capture_cookies.cookie_identity(
                    account.get("cookie", "") or "")
                if (existing and existing == identity
                        and capture_cookies.normalise_auth_user(
                            account.get("auth_user")) == auth_user):
                    # Re-import is a REFRESH, not a no-op: store the
                    # newest set and heal every same-browser account.
                    fields = {"cookie": cookie}
                    if validated is True:
                        fields.update({"status": "active", "failures": 0,
                                       "cooldown_until": None,
                                       "last_error": ""})
                    _update_account(account["id"], **fields)
                    shared = _propagate_shared_cookie(
                        cookie, exclude_id=account["id"],
                        validated=validated)
                    account = next(a for a in load_accounts()
                                   if a["id"] == account["id"])
                    public = _public_account(account)
                    return self._send_json({
                        "ok": True,
                        "account_id": account["id"],
                        "label": account.get("label", ""),
                        "masked": public["cookie_preview"],
                        "validated": validated,
                        "already_exists": True, "refreshed": True,
                        "shared_accounts_refreshed": shared,
                        "auth_user": auth_user,
                        "account": public,
                    }, status=200)
        account = add_account(label, cookie=cookie, auth_user=auth_user or None)
        shared = _propagate_shared_cookie(cookie, exclude_id=account["id"],
                                          validated=validated)
        _detect_plan_soon(account["id"])
        _audit("account.capture", account_id=account["id"], source="extension")
        log("Captured cookies from browser extension (validated=%s)" % validated)
        return self._send_json({
            "ok": True,
            "account_id": account["id"],
            "label": account["label"],
            "masked": account["cookie_preview"],
            "validated": validated,
            "already_exists": False, "refreshed": False,
            "shared_accounts_refreshed": shared,
            "auth_user": auth_user,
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
            if cookie:
                problem = _bulk_import_error(cookie)
                if problem:
                    return self._send_error_json(problem, 400,
                                                 "incomplete_cookies")
            account = add_account(label, _minimal_cookie(cookie), cookie_file, auth_user)
            _detect_plan_soon(account["id"])
            return self._send_json(account, status=201)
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
                        account = add_account(label, _minimal_cookie(cookie))
                        _detect_plan_soon(account["id"])
                        created.append(account)
                    except Exception as exc:  # noqa: BLE001
                        errors.append({"line": lineno, "error": str(exc)})
                _audit("account.import", created=len(created), errors=len(errors),
                       format="text")
                return self._send_json({"created": created, "errors": errors}, status=201)
            entries = body.get("accounts") or []
            created, errors = [], []
            for entry in entries:
                try:
                    if entry.get("cookie"):
                        problem = _bulk_import_error(entry["cookie"])
                        if problem:
                            errors.append(problem)
                            continue
                    account = add_account(
                        entry.get("label", ""),
                        _minimal_cookie(entry.get("cookie", "") or ""),
                        entry.get("cookie_file"),
                        entry.get("auth_user"),
                    )
                    _detect_plan_soon(account["id"])
                    created.append(account)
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
            validated, _detail = _validate_account_cookies(
                account, force_plan=True)
            # Renew is the operator saying "look again": learned
            # paywall blocks are cleared and the plan re-detected.
            _update_account(account_id, capability_blocks={})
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
        if path.startswith("/admin/accounts/") and path.endswith("/plan"):
            if method != "PATCH":
                return self._send_error_json("Not found: %s" % path, 404,
                                             "not_found")
            account_id = path[len("/admin/accounts/"):-len("/plan")].strip("/")
            body = self._parse_body()
            override = str(body.get("plan_override") or "").strip().lower()
            if override not in ("auto", "free", "plus", "pro", "ultra"):
                return self._send_error_json(
                    "plan_override must be auto, free, plus, pro or ultra",
                    400, "invalid_request")
            # A manual change also clears learned paywall blocks: the
            # operator knows something detection did not.
            account = _update_account(account_id, plan_override=override,
                                      capability_blocks={})
            if not account:
                return self._send_error_json("Account not found", 404,
                                             "not_found")
            _audit("account.plan", account_id=account_id,
                   plan_override=override)
            return self._send_json(_public_account(account))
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

    # -- Image / video generation ------------------------------------------
    def _handle_plan(self):
        """GET /v1/plan: what the connected accounts can do, for clients
        that are not admin-authed (the web chat clamps its options with
        this). Counts and limits only — no account ids, no secrets."""
        accounts = load_accounts()
        healthy = _healthy_accounts(accounts)
        best = _best_plan(healthy)
        # Limits follow the best KNOWN plan; with only undetected plans
        # they stay permissive (attempts allowed, upstream decides),
        # and with nothing connected they are the free shape.
        basis = best or ("unknown" if healthy else "free")
        matrix = PLAN_CAPABILITIES[basis]
        caps = [_account_capabilities(a) for a in healthy]
        return self._send_json({
            "best_plan": best,
            "best_plan_label": PLAN_LABELS[best] if best else None,
            "plans": _plan_counts(healthy),
            "accounts_total": len(accounts),
            "accounts_healthy": len(healthy),
            "limits": {
                "max_images": max([c["max_images"] for c in caps],
                                  default=matrix["max_images"]),
                "max_video_seconds": max(
                    [c["max_video_seconds"] for c in caps],
                    default=matrix["max_video_seconds"]),
                "image_resolutions": list(matrix["image_resolutions"]),
                "video": any(c["video"] for c in caps) if caps
                         else bool(matrix["video"]),
                "nano_banana_pro": any(c["nano_banana_pro"] for c in caps)
                                   if caps else bool(matrix["nano_banana_pro"]),
                "pro_chat": any(c["pro_chat"] for c in caps) if caps
                            else bool(matrix["pro_chat"]),
            },
            "notes": (matrix["notes"] if healthy else
                      "No Gemini account is connected yet. Connect one in "
                      "the dashboard; its plan is detected automatically "
                      "where possible, and undetected accounts may still "
                      "attempt models while Gemini Web decides."),
        })

    def _media_body(self):
        """(body dict, multipart image files) for a generation POST."""
        content_type = self.headers.get("Content-Type", "")
        if content_type.lower().startswith("multipart/form-data"):
            fields, parts = _parse_multipart(self._read_body(), content_type)
            files = [(filename, mime, data)
                     for field, filename, mime, data in parts
                     if field in ("image", "image[]", "images", "images[]")]
            return fields, files
        return self._parse_body(), []

    def _handle_images(self, edit=False):
        body, files = self._media_body()
        name, cfg = _resolve_media_model(body.get("model"), "image")
        if edit and not (cfg.get("capabilities") or {}).get("edit"):
            raise ValueError(
                "%s is generation-only and cannot edit images; use "
                "nano-banana-3 for edits." % cfg.get("display_name", name))
        _ctx_set(request_user=body.get("user"), model=name)
        if not self._model_allowed(name):
            return
        _resolve_backend(body, name, cfg)
        opts = _validate_image_opts(body, cfg)
        inputs = _media_input_images(body, files) if (edit or files) else []
        if edit and not inputs:
            raise ValueError(
                "image edits need at least one input image: \"image\" or "
                "\"images\" (URL or data URL) in JSON, or an \"image\" "
                "file part in multipart/form-data")
        auto_fallback = _opt_bool(body.get("auto_fallback"),
                                  bool(CONFIG.get("auto_fallback", False)))
        name, cfg, opts, fallback, account_filter = _prepare_media_request(
            "image", name, cfg, opts, auto_fallback=auto_fallback, edit=edit)
        if fallback and not self._model_allowed(name):
            return
        _ctx_set(model=name)
        prompt = _image_generation_prompt(name, cfg, opts, edit=edit,
                                          input_count=len(inputs))
        media, _account = _run_media_generation(
            "image", name, cfg, prompt, inputs, account_filter,
            timeout=CONFIG.get("image_timeout_sec", 300),
            media_request=_media_tool_request("image", opts))
        # n sequential tool requests at most (one image each upstream):
        # fewer than n is reported as-is, never padded, and a failed
        # request is never silently retried at quota cost.
        items = []
        for url in media["urls"][:opts["n"]]:
            if opts["response_format"] == "b64_json":
                data, _mime = _download_generated_media(url)
                items.append({"b64_json": base64.b64encode(data).decode()})
            else:
                items.append({"url": url})
        for item in media["inline"]:
            if len(items) >= opts["n"]:
                break
            if opts["response_format"] == "b64_json":
                items.append({"b64_json": item["b64"]})
            else:
                items.append({"url": "data:%s;base64,%s"
                                     % (item["mime"], item["b64"])})
        response = {"created": int(time.time()), "model": name,
                    "backend": "gemini",
                    "data": items, "text": media["text"]}
        if media.get("partial_error"):
            response["partial_error"] = media["partial_error"]
        if fallback:
            response["fallback"] = fallback
        if len(items) < opts["n"]:
            response["note"] = (
                "Gemini returned %d image(s) of the %d requested "
                "(the Images tool makes one per request, and the run "
                "stopped at the first failure or repeat); the gateway "
                "returns what actually came back instead of spending "
                "more of the account's quota on silent retries."
                % (len(items), opts["n"]))
        return self._send_json(response)

    def _handle_videos_create(self):
        body, files = self._media_body()
        name, cfg = _resolve_media_model(body.get("model"), "video")
        _ctx_set(request_user=body.get("user"), model=name)
        if not self._model_allowed(name):
            return
        _resolve_backend(body, name, cfg)
        opts = _validate_video_opts(body, cfg)
        inputs = _media_input_images(
            body, files, keys=("image", "images", "reference_images"))
        if inputs and not (cfg.get("capabilities") or {}).get("image_input"):
            raise ValueError("%s does not take image inputs"
                             % cfg.get("display_name", name))
        auto_fallback = _opt_bool(body.get("auto_fallback"),
                                  bool(CONFIG.get("auto_fallback", False)))
        # Plan / account problems are answered NOW (403/503), not hidden
        # inside a job that was never going to run.
        name, cfg, opts, fallback, account_filter = _prepare_media_request(
            "video", name, cfg, opts, auto_fallback=auto_fallback)
        if fallback and not self._model_allowed(name):
            return
        _ctx_set(model=name)
        now = int(time.time())
        job = {
            "id": "vid_%s" % uuid.uuid4().hex[:24],
            "status": "queued", "model": name,
            "prompt": opts["prompt"],
            "options": {k: opts[k] for k in
                        ("duration", "aspect_ratio", "resolution", "audio")},
            "created_at": now, "updated_at": now,
            "data": [], "text": "", "error": None,
            "fallback": fallback,
        }
        _save_video_job(job)
        prompt = _video_generation_prompt(name, cfg, opts,
                                          input_count=len(inputs))
        worker = threading.Thread(
            target=_execute_video_job,
            args=(job["id"], name, cfg, prompt, inputs, account_filter),
            kwargs={"key_id": getattr(self, "_key_id", None),
                    "request_user": body.get("user"),
                    "media_request": _media_tool_request("video", opts)},
            daemon=True, name="video-%s" % job["id"])
        worker.start()
        if not _opt_bool(body.get("wait"), False):
            return self._send_json(_public_video_job(
                _get_video_job(job["id"]) or job), status=202)
        wait_timeout = _opt_int(body, "wait_timeout", None)
        if wait_timeout is None:
            wait_timeout = int(CONFIG.get("video_timeout_sec", 900))
        wait_timeout = max(1, min(wait_timeout, 1800))
        deadline = time.time() + wait_timeout
        while time.time() < deadline:
            current = _get_video_job(job["id"]) or job
            if current.get("status") in ("succeeded", "failed"):
                return self._send_json(_public_video_job(current))
            time.sleep(0.25)
        current = _public_video_job(_get_video_job(job["id"]) or job)
        current["note"] = ("Still %s after waiting %ds; poll "
                           "GET /v1/videos/%s."
                           % (current["status"], wait_timeout, job["id"]))
        return self._send_json(current)

    def _handle_video_get(self, job_id):
        job = _get_video_job(job_id)
        if job is None:
            return self._send_error_json(
                "Video job not found: %s (jobs are kept for %s day(s); "
                "any valid API key on this local gateway can read a job)"
                % (job_id, CONFIG.get("video_job_retention_days", 7)),
                404, "not_found")
        _ctx_set(model=job.get("model"))
        return self._send_json(_public_video_job(job))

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
        _ensure_chat_model(name, cfg)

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
        account = self._acquire_for_request(_chat_account_filter(cfg))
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
        _ensure_chat_model(name, cfg)
        if not self._model_allowed(model):
            return
        prompt, media = google_contents_to_prompt(body)
        prompt_tokens = _check_context(prompt, cfg)
        _ctx_set(model=name)
        account = self._acquire_for_request(_chat_account_filter(cfg))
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
    _recover_video_jobs()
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

_data_lock = threading.RLock()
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
        "plan": _effective_plan(account),
        "plan_detected": account.get("plan_detected") or "unknown",
        "plan_source": _plan_source(account),
        "plan_checked_at": account.get("plan_checked_at"),
        "plan_override": account.get("plan_override") or "auto",
        "capabilities": _account_capabilities(account),
        "capability_blocks": _account_blocks(account),
        "capabilities_confirmed": account.get("capabilities_confirmed") or {},
    }


def load_accounts():
    with _data_lock:
        return _json_load(_accounts_path(), [])


def save_accounts(accounts):
    with _data_lock:
        _json_save(_accounts_path(), accounts)


def _minimal_cookie(cookie):
    """Unvalidated manual/bulk input stores the proven minimal set."""
    if cookie and capture_cookies is not None:
        return capture_cookies.normalise_cookie_string(cookie)
    return cookie


def _bulk_import_error(cookie):
    """Validate one bulk-import cookie string. Returns an error string
    or None when the entry looks usable."""
    if not cookie:
        return "empty cookie string"
    if capture_cookies is not None:
        pairs = capture_cookies.parse_cookie_string(cookie)
        missing = [n for n in capture_cookies.CORE_COOKIES
                   if not pairs.get(n)]
        if missing:
            found = [n for n in capture_cookies.KNOWN_COOKIES
                     if pairs.get(n)]
            return ("core Gemini cookies missing: %s (found: %s). Only "
                    "__Secure-1PSID and SAPISID are required; modern "
                    "Google sessions often have no SID/HSID/APISID."
                    % (", ".join(missing), ", ".join(found) or "none"))
    elif "SAPISID=" not in cookie or "__Secure-1PSID=" not in cookie:
        return ("cookie string needs the core Gemini cookies "
                "__Secure-1PSID and SAPISID")
    return None


def _propagate_shared_cookie(cookie, exclude_id=None, validated=None):
    """Refresh every same-browser account with the newest cookie set.

    Accounts signed in to ONE browser profile share one cookie stack;
    /u/N/ is the only difference. So a re-import (or a validated
    keepalive) of any of them heals all of them: every stored account
    whose session identity (SAPISID hash) matches gets the new set.
    If Google rotated SAPISID itself the identity will not match and
    each account needs one fresh import -- the README says so.
    Returns how many other accounts were refreshed.
    """
    if not cookie or capture_cookies is None:
        return 0
    identity = capture_cookies.cookie_identity(cookie)
    if not identity:
        return 0
    refreshed = 0
    for account in load_accounts():
        if account["id"] == exclude_id or not (account.get("cookie") or ""):
            continue
        if capture_cookies.cookie_identity(account["cookie"]) != identity:
            continue
        fields = {"cookie": cookie}
        if validated is True and account.get("status") == "expired":
            fields.update({"status": "active", "failures": 0,
                           "cooldown_until": None, "last_error": ""})
        _update_account(account["id"], **fields)
        refreshed += 1
    return refreshed


def add_account(label, cookie="", cookie_file=None, auth_user=None):
    """Create an account. Returns the public (masked) record."""
    accounts = load_accounts()
    if cookie and capture_cookies is not None:
        cookie = capture_cookies.heal_cookie_string(cookie)
    if capture_cookies is not None:
        auth_user = capture_cookies.normalise_auth_user(auth_user) or None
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
        "plan_detected": "unknown",
        "plan_checked_at": None,
        "plan_override": "auto",
        "capability_blocks": {},
        "capabilities_confirmed": {},
    }
    accounts.append(account)
    save_accounts(accounts)
    _audit("account.add", account_id=account["id"], label=account["label"])
    return _public_account(account)


def _update_account(account_id, **fields):
    with _data_lock:  # read-modify-write must be atomic (plan threads)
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


def _acquire_account(timeout=None, account_filter=None):
    """Lease a healthy account AND a per-account concurrency slot.

    When every healthy account already runs account_max_concurrency
    upstream calls, wait up to account_queue_timeout_sec for a slot and
    then raise a clear 503 GatewayError rather than piling onto an
    account. Returns None in legacy/no-healthy-account mode (no slot).
    Every non-None return MUST be paired with _release_account().

    `account_filter` (plan-aware routing) maps an account to a tier
    number — lower is preferred, None means ineligible. Tiers are tried
    in order, with the configured round-robin/LRU/affinity strategy
    preserved inside each tier, and a busy preferred tier falls through
    to the next instead of queueing behind it.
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
            if account_filter is None:
                chosen = _pick_account(healthy, _busy_account_ids())
            else:
                tiers = {}
                for candidate in healthy:
                    tier = account_filter(candidate)
                    if tier is not None:
                        tiers.setdefault(tier, []).append(candidate)
                if not tiers:
                    raise GatewayError(
                        "No connected Gemini account is eligible for "
                        "this request right now (plan, learned paywall "
                        "block, cooldown or expiry). Check Accounts in "
                        "the dashboard, Renew an account, or set its "
                        "plan manually.",
                        status=503, code="no_eligible_account")
                healthy = [a for tier in sorted(tiers) for a in tiers[tier]]
                chosen = None
                for tier in sorted(tiers):
                    chosen = _pick_account(tiers[tier], _busy_account_ids())
                    if chosen is not None:
                        break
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


def _validate_account_cookies(account, force_plan=False):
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
    validated, detail, chosen = capture_cookies.resolve_validated_cookie(
        cookie, auth_user=_effective_auth_user(account) or None)
    now = int(time.time())
    # Persist the healed/chosen set: old large stacks self-repair,
    # and an extended set is kept only if it is what validated.
    fields = {"last_checked": now, "cookie": chosen}
    if validated is True:
        fields.update({"status": "active", "failures": 0,
                       "cooldown_until": None, "last_error": ""})
    elif validated is False:
        fields.update({"status": "expired",
                       "last_error": (detail or "validation failed")[:200]})
    _update_account(account["id"], **fields)
    if validated is True:
        _propagate_shared_cookie(chosen, exclude_id=account["id"],
                                 validated=True)
        # The session just proved itself signed in: the one moment plan
        # detection can read anything trustworthy. Best effort only.
        fresh = next((a for a in load_accounts()
                      if a["id"] == account["id"]), account)
        _detect_account_plan(fresh, force=force_plan)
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
        if key in ("account_max_concurrency", "attachment_max_bytes",
                   "image_timeout_sec", "video_timeout_sec",
                   "video_job_retention_days", "generated_media_max_bytes",
                   "plan_block_ttl_sec") \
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
    "image_timeout_sec", "video_timeout_sec", "video_poll_interval_sec",
    "video_job_retention_days",
    "generated_media_max_bytes", "plan_detection_enabled",
    "plan_try_unknown", "plan_block_ttl_sec", "auto_fallback",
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
                   "by_kind": {kind: len(_models_of_kind(kind))
                               for kind in ("chat", "image", "video")},
                   "default": CONFIG.get("default_model", DEFAULT_MODEL),
                   "default_image": DEFAULT_IMAGE_MODEL,
                   "default_video": DEFAULT_VIDEO_MODEL},
        "plans": {"counts": _plan_counts(_healthy_accounts(accounts)),
                  "best_plan": _best_plan(_healthy_accounts(accounts)),
                  "detection_enabled": bool(
                      CONFIG.get("plan_detection_enabled", True))},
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
        "Models by kind: %s | plans: %s (best %s, detection %s)" % (
            ", ".join("%s %d" % kv for kv in
                      (report["models"].get("by_kind") or {}).items()),
            ", ".join("%s %d" % kv for kv in
                      ((report.get("plans") or {}).get("counts") or {}).items()
                      if kv[1]) or "none connected",
            (report.get("plans") or {}).get("best_plan") or "unknown",
            "on" if (report.get("plans") or {}).get("detection_enabled")
            else "off"),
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
    if path.startswith("/v1/images"):
        return "images"
    if path.startswith("/v1/videos"):
        return "videos"
    if path == "/v1/plan":
        return "plan"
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
        "# TYPE gemini_web2api_models gauge",
        'gemini_web2api_models{kind="chat"} %d' % len(_models_of_kind("chat")),
        'gemini_web2api_models{kind="image"} %d' % len(_models_of_kind("image")),
        'gemini_web2api_models{kind="video"} %d' % len(_models_of_kind("video")),
        "# TYPE gemini_web2api_video_jobs gauge",
        "gemini_web2api_video_jobs %d" % len(_load_video_jobs()),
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
        "/v1/plan": {"get": op(
            "Connected Google AI plans + effective limits (counts only)",
            "openai")},
        "/v1/backends": {"get": op(
            "Generation backends: gemini (default) and flow (designed, "
            "not connected -- backend=flow is a clear 503)", "media")},
        "/v1/images/generations": {"post": op(
            "Generate images (Nano Banana 3 default; native Images tool, "
            "one request per image; plan-aware routing, "
            "403 plan_limit, opt-in auto_fallback always reported)",
            "media", body={"$ref": "#/components/schemas/ImageGenerationRequest"})},
        "/v1/images/edits": {"post": op(
            "Edit images (JSON image/images URLs or data URLs, or "
            "multipart/form-data with image file parts)",
            "media", body={"$ref": "#/components/schemas/ImageGenerationRequest"})},
        "/v1/videos/generations": {"post": op(
            "Generate a video job (Gemini Omni 1.2 Flash default; native "
            "Videos tool, submitted once and polled from history; 202, "
            "or wait:true to block until terminal)",
            "media", body={"$ref": "#/components/schemas/VideoGenerationRequest"})},
        "/v1/videos": {"post": op("Alias of /v1/videos/generations", "media",
                                  body=obj)},
        "/v1/videos/{id}": {"get": op(
            "One video job (queued/running/succeeded/failed)", "media",
            params=[path_param("id")])},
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
    paths["/admin/accounts/{id}/plan"] = {"patch": op(
        "Manual Google AI plan override (auto/free/plus/pro/ultra; "
        "clears learned paywall blocks)", "admin",
        body={"type": "object", "properties": {"plan_override": {
            "type": "string",
            "enum": ["auto", "free", "plus", "pro", "ultra"]}},
            "required": ["plan_override"]},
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
        "tags": [{"name": t} for t in ("meta", "openai", "media", "google", "skills", "admin")],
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
                "ImageGenerationRequest": {"type": "object", "properties": {
                    "model": {"type": "string", "example": DEFAULT_IMAGE_MODEL,
                              "description": "nano-banana-3 (default), nano-banana-pro, nano-banana-2.1, nano-banana-2, nano-banana-2-lite, nano-banana, imagen-4"},
                    "prompt": {"type": "string"},
                    "n": {"type": "integer", "default": 1,
                          "description": "Free up to 4, Google AI Pro/Ultra up to 10 (Nano Banana 3)"},
                    "aspect_ratio": {"type": "string",
                                     "enum": ["16:9", "4:3", "1:1", "3:4", "9:16"]},
                    "size": {"type": "string", "example": "1024x1024",
                             "description": "Mapped to the nearest aspect ratio"},
                    "resolution": {"type": "string",
                                   "description": "1K, 2K, 4K, 8K by model and plan"},
                    "response_format": {"type": "string",
                                        "enum": ["url", "b64_json"], "default": "url"},
                    "transparent_background": {"type": "boolean", "default": False},
                    "quality": {"type": "string"}, "style": {"type": "string"},
                    "image": {"type": "string",
                              "description": "Edits only: URL or data URL"},
                    "images": {"type": "array", "items": {"type": "string"}},
                    "backend": {"type": "string", "enum": ["gemini", "flow"],
                                "default": "gemini",
                                "description": "flow is designed, not connected (503 flow_not_connected); see /v1/backends"},
                    "auto_fallback": {"type": "boolean", "default": False,
                                      "description": "Substitute/clamp to the best connected plan; always reported in fallback"},
                    "user": {"type": "string"},
                }, "required": ["prompt"]},
                "VideoGenerationRequest": {"type": "object", "properties": {
                    "model": {"type": "string", "example": DEFAULT_VIDEO_MODEL,
                              "description": "gemini-omni-1.2-flash (default, paid plan), veo-3.1, veo-3.1-fast, veo-3.1-lite (Veo may not be reachable via Gemini Web cookies)"},
                    "prompt": {"type": "string"},
                    "duration": {"type": "integer",
                                 "description": "Seconds: Omni 3-10 (15 Ultra), Veo 8"},
                    "aspect_ratio": {"type": "string"},
                    "resolution": {"type": "string",
                                   "description": "720p, 1080p, 4K by model and plan"},
                    "image": {"type": "string"},
                    "images": {"type": "array", "items": {"type": "string"}},
                    "reference_images": {"type": "array",
                                         "items": {"type": "string"}},
                    "audio": {"type": "boolean", "default": True},
                    "wait": {"type": "boolean", "default": False},
                    "wait_timeout": {"type": "integer",
                                     "description": "Seconds, capped at 1800"},
                    "backend": {"type": "string", "enum": ["gemini", "flow"],
                                "default": "gemini",
                                "description": "flow is designed, not connected (503 flow_not_connected); see /v1/backends"},
                    "auto_fallback": {"type": "boolean", "default": False},
                    "user": {"type": "string"},
                }, "required": ["prompt"]},
                "VideoJob": {"type": "object", "properties": {
                    "id": {"type": "string", "example": "vid_..."},
                    "object": {"type": "string", "example": "video.job"},
                    "status": {"type": "string",
                               "enum": ["queued", "running", "succeeded", "failed"]},
                    "model": {"type": "string"}, "prompt": {"type": "string"},
                    "created_at": {"type": "integer"},
                    "updated_at": {"type": "integer"},
                    "data": {"type": "array", "items": obj},
                    "text": {"type": "string"},
                    "error": {"type": ["object", "null"]},
                    "fallback": {"type": "object"},
                }},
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
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gemweb2api — Dashboard</title>
<script>
(function(){try{var t=localStorage.getItem('gw2a_theme');if(t!=='light'&&t!=='dark'){t=(window.matchMedia&&window.matchMedia('(prefers-color-scheme: light)').matches)?'light':'dark';}document.documentElement.setAttribute('data-theme',t);}catch(e){}})();
</script>
<style>
:root{
  --bg:#07090f;--bg2:#0b0e17;--panel:rgba(255,255,255,.035);--panel-solid:#10141f;--panel2:rgba(255,255,255,.06);
  --border:rgba(255,255,255,.09);--border-strong:rgba(255,255,255,.16);--text:#eef1f8;--muted:#9aa5bb;--faint:#68738c;
  --accent:#5b8cff;--violet:#9b72f2;--teal:#2dd4bf;--green:#34d399;--red:#fb7185;--amber:#fbbf24;
  --grad:linear-gradient(135deg,#4f8cff,#9b72f2 55%,#2dd4bf);
  --shadow:0 18px 50px rgba(0,0,0,.45);--shadow-sm:0 6px 24px rgba(0,0,0,.30);--r:16px;--r-sm:11px;--code-bg:#0a0d16;
  --glow-a:rgba(79,140,255,.14);--glow-b:rgba(155,114,242,.11);--glow-c:rgba(45,212,191,.07);
  --side:rgba(13,17,28,.78);--top:rgba(7,9,15,.72);--code-text:#c9d4f2;
  --ease:cubic-bezier(.2,.7,.3,1);
}
[data-theme="light"]{
  --bg:#f4f6fb;--bg2:#eef1f8;--panel:rgba(255,255,255,.75);--panel-solid:#ffffff;--panel2:rgba(15,23,42,.05);
  --border:rgba(15,23,42,.10);--border-strong:rgba(15,23,42,.18);--text:#101627;--muted:#55617a;--faint:#8590a8;
  --accent:#3b6fe0;--violet:#7c4dff;--teal:#0d9488;--green:#059669;--red:#e11d48;--amber:#b45309;
  --shadow:0 18px 50px rgba(30,41,82,.13);--shadow-sm:0 6px 24px rgba(30,41,82,.09);--code-bg:#0d1220;
  --glow-a:rgba(79,140,255,.10);--glow-b:rgba(155,114,242,.08);--glow-c:rgba(45,212,191,.06);
  --side:rgba(255,255,255,.80);--top:rgba(244,246,251,.78);
}
*{box-sizing:border-box;margin:0;padding:0}
html{scrollbar-color:var(--border-strong) transparent}
body{background:var(--bg);color:var(--text);min-height:100vh;overflow-x:hidden;
  font:14px/1.55 "Segoe UI Variable Text","Segoe UI",-apple-system,BlinkMacSystemFont,Roboto,"Helvetica Neue",Arial,sans-serif;
  -webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility;transition:background .22s var(--ease),color .22s var(--ease)}
body::before{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
  background:
    radial-gradient(720px 460px at 6% -8%,var(--glow-a),transparent 65%),
    radial-gradient(680px 440px at 102% -6%,var(--glow-b),transparent 65%),
    radial-gradient(760px 500px at 55% 112%,var(--glow-c),transparent 68%)}
::selection{background:rgba(155,114,242,.35)}
::-webkit-scrollbar{width:9px;height:9px}
::-webkit-scrollbar-thumb{background:var(--border-strong);border-radius:99px;border:2px solid transparent;background-clip:padding-box}
::-webkit-scrollbar-track{background:transparent}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
button{font:inherit;color:inherit}
:focus-visible{outline:none;box-shadow:0 0 0 3px rgba(91,140,255,.35);border-radius:8px}
.mono{font-family:"Cascadia Code","Cascadia Mono",ui-monospace,Consolas,"SF Mono",Menlo,monospace;font-size:12.5px;word-break:break-all}
.ic{width:17px;height:17px;flex:none;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
.ic.sm{width:14px;height:14px}.ic.lg{width:20px;height:20px}
.eyebrow{font-size:11px;letter-spacing:.09em;text-transform:uppercase;color:var(--faint);font-weight:650}
h2{font-size:25px;line-height:1.15;letter-spacing:-.025em;font-weight:720}
h3{font-size:15.5px;letter-spacing:-.02em;font-weight:680}
.sub{color:var(--muted);font-size:13.5px;max-width:74ch}
.page-head{margin:4px 0 20px}
.page-head .sub{margin-top:6px}
.page-head-row{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;flex-wrap:wrap}

/* ---------- buttons / inputs / pills ---------- */
.btn{display:inline-flex;align-items:center;justify-content:center;gap:7px;background:var(--grad);color:#fff;border:1px solid transparent;
  border-radius:11px;padding:9px 16px;font-size:13.5px;font-weight:600;cursor:pointer;white-space:nowrap;
  box-shadow:0 8px 20px rgba(91,108,255,.28);transition:filter .18s var(--ease),transform .18s var(--ease),background .18s,border-color .18s,color .18s}
.btn:hover{filter:brightness(1.08);text-decoration:none}
.btn:active{transform:scale(.98)}
.btn.ghost{background:var(--panel2);color:var(--text);border-color:var(--border);box-shadow:none}
.btn.ghost:hover{border-color:var(--border-strong);filter:none;background:var(--panel2)}
.btn.danger{background:rgba(251,113,133,.10);color:var(--red);border-color:rgba(251,113,133,.32);box-shadow:none}
.btn.danger:hover{background:rgba(251,113,133,.17);filter:none}
.btn.danger-solid{background:linear-gradient(135deg,#f43f5e,#e11d48);color:#fff;border-color:transparent;box-shadow:0 8px 20px rgba(225,29,72,.30)}
.btn.small{padding:7px 11px;font-size:12.5px;border-radius:9px}
.btn[disabled]{opacity:.55;cursor:default;transform:none}
.icon-btn{display:inline-flex;align-items:center;justify-content:center;width:34px;height:34px;flex:none;border-radius:10px;
  background:var(--panel2);border:1px solid var(--border);color:var(--muted);cursor:pointer;transition:color .18s,border-color .18s,transform .18s var(--ease)}
.icon-btn:hover{color:var(--text);border-color:var(--border-strong)}
.icon-btn:active{transform:scale(.96)}
input,select,textarea{width:100%;background:var(--bg2);border:1px solid var(--border);color:var(--text);border-radius:11px;
  padding:10px 12px;font:inherit;font-size:13.5px;transition:border-color .18s,box-shadow .18s}
[data-theme="light"] input,[data-theme="light"] select,[data-theme="light"] textarea{background:rgba(255,255,255,.85)}
input::placeholder,textarea::placeholder{color:var(--faint)}
input:focus,select:focus,textarea:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px rgba(91,140,255,.22)}
select{appearance:none;-webkit-appearance:none;padding-right:34px;cursor:pointer;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='%239aa5bb' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E");
  background-repeat:no-repeat;background-position:right 11px center}
textarea{resize:vertical;line-height:1.55}
textarea.mono{font-size:12.5px}
label{display:block;color:var(--muted);font-size:12.5px;font-weight:600;margin:14px 0 6px}
label:first-child{margin-top:0}
input[type="checkbox"]{width:16px;height:16px;accent-color:var(--violet);cursor:pointer;padding:0}
input[type="file"]{padding:8px 10px;font-size:12.5px;color:var(--muted)}
.badge{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;font-size:11.5px;font-weight:600;
  border:1px solid var(--border);background:var(--panel2);color:var(--muted);white-space:nowrap;line-height:1.45}
.badge .dot{width:6px;height:6px;border-radius:99px;background:currentColor;flex:none}
.badge.green{background:rgba(52,211,153,.12);color:var(--green);border-color:rgba(52,211,153,.30)}
.badge.red{background:rgba(251,113,133,.12);color:var(--red);border-color:rgba(251,113,133,.30)}
.badge.amber{background:rgba(251,191,36,.12);color:var(--amber);border-color:rgba(251,191,36,.32)}
.badge.blue{background:rgba(91,140,255,.13);color:var(--accent);border-color:rgba(91,140,255,.32)}
.badge.violet{background:rgba(155,114,242,.13);color:var(--violet);border-color:rgba(155,114,242,.34)}
.badge.teal{background:rgba(45,212,191,.11);color:var(--teal);border-color:rgba(45,212,191,.30)}
.badge.grey{background:var(--panel2);color:var(--muted)}
.badge.method{font-family:"Cascadia Code",ui-monospace,Consolas,monospace;font-size:11px;letter-spacing:.02em}
.dot-live{width:8px;height:8px;border-radius:99px;background:var(--green);flex:none;box-shadow:0 0 0 3px rgba(52,211,153,.18)}
.dot-live.warn{background:var(--amber);box-shadow:0 0 0 3px rgba(251,191,36,.18)}
.dot-live.off{background:var(--faint);box-shadow:0 0 0 3px var(--panel2)}
.dot-live.bad{background:var(--red);box-shadow:0 0 0 3px rgba(251,113,133,.18)}
.notice{background:linear-gradient(90deg,rgba(79,140,255,.12),rgba(155,114,242,.08));border:1px solid rgba(91,140,255,.32);
  border-radius:13px;padding:13px 15px;margin-bottom:16px;font-size:13px;line-height:1.55}
.notice.warn{background:rgba(251,191,36,.09);border-color:rgba(251,191,36,.34)}
.toolbar{display:flex;gap:9px;align-items:center;margin-bottom:14px;flex-wrap:wrap}
.toolbar select,.toolbar input{width:auto}
.toolbar .grow{flex:1}
.search-wrap{position:relative;flex:1;min-width:190px;max-width:380px}
.search-wrap .ic{position:absolute;left:12px;top:50%;transform:translateY(-50%);color:var(--faint);pointer-events:none}
.search-wrap input{width:100%;padding-left:37px}
.check-line{display:inline-flex;align-items:center;gap:8px;margin:0;font-size:13px;color:var(--muted);cursor:pointer;font-weight:550}

/* ---------- cards / tables / code ---------- */
.card{background:var(--panel);border:1px solid var(--border);border-radius:var(--r);padding:20px;
  backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px)}
.card.pad0{padding:0;overflow:hidden}
.card-head{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:17px 20px 13px;flex-wrap:wrap}
.card-head h3{display:flex;align-items:center;gap:9px}
.card-head .sub{font-size:12.5px;margin-top:2px}
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:12px 14px;text-align:left;border-bottom:1px solid var(--border);font-size:13px;vertical-align:middle}
th{font-size:11px;letter-spacing:.09em;text-transform:uppercase;color:var(--faint);font-weight:650;white-space:nowrap;padding-top:10px;padding-bottom:10px}
tbody tr{transition:background .15s}
tbody tr:hover{background:var(--panel2)}
tbody tr:last-child td{border-bottom:none}
td.actions{white-space:nowrap;text-align:right}
td.actions .btn{margin-left:6px}
.empty{padding:38px 24px;text-align:center;color:var(--muted)}
.empty .empty-ic{width:46px;height:46px;margin:0 auto 13px;border-radius:14px;display:flex;align-items:center;justify-content:center;
  background:linear-gradient(135deg,rgba(79,140,255,.16),rgba(155,114,242,.14) 55%,rgba(45,212,191,.12));
  border:1px solid var(--border);color:var(--accent)}
.empty h3{color:var(--text);margin-bottom:5px}
.empty p{font-size:13px;max-width:46ch;margin:0 auto 15px}
pre.log{background:var(--code-bg);color:var(--code-text);border:1px solid var(--border);border-radius:13px;padding:16px 18px;
  overflow:auto;font-family:"Cascadia Code","Cascadia Mono",ui-monospace,Consolas,Menlo,monospace;font-size:12.5px;line-height:1.65;max-height:460px}
.code-block{position:relative;background:var(--code-bg);border:1px solid var(--border);border-radius:13px;overflow:hidden}
.code-block .code-bar{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:8px 10px 8px 15px;
  border-bottom:1px solid rgba(255,255,255,.08);color:#8590a8;font-size:11px;letter-spacing:.09em;text-transform:uppercase;font-weight:650}
.code-block pre{padding:15px 17px;overflow-x:auto;color:var(--code-text);
  font-family:"Cascadia Code","Cascadia Mono",ui-monospace,Consolas,Menlo,monospace;font-size:12.5px;line-height:1.7;white-space:pre}
.copy-btn{display:inline-flex;align-items:center;gap:6px;background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.13);
  color:#c9d4f2;border-radius:8px;padding:5px 10px;font-size:12px;font-weight:600;cursor:pointer;letter-spacing:0;text-transform:none;
  transition:background .15s,transform .15s var(--ease)}
.copy-btn:hover{background:rgba(255,255,255,.13)}
.copy-btn:active{transform:scale(.97)}
.form-row{display:grid;grid-template-columns:1fr 1fr;gap:6px 14px}
.form-actions{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin-top:16px}
.hint-text{color:var(--faint);font-size:12.5px;margin-top:8px}
details.fold{background:var(--panel);border:1px solid var(--border);border-radius:var(--r);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px)}
details.fold>summary{list-style:none;cursor:pointer;display:flex;align-items:center;gap:12px;padding:17px 20px;border-radius:var(--r)}
details.fold>summary::-webkit-details-marker{display:none}
details.fold>summary:hover{background:var(--panel2)}
details.fold>summary .chev{margin-left:auto;color:var(--faint);transition:transform .2s var(--ease)}
details.fold[open]>summary .chev{transform:rotate(180deg)}
details.fold .fold-body{padding:4px 20px 20px;border-top:1px solid var(--border)}
details.fold .fold-body>.sub{margin:12px 0 4px}
.tile-ic{width:36px;height:36px;flex:none;border-radius:11px;display:flex;align-items:center;justify-content:center;
  background:linear-gradient(135deg,rgba(79,140,255,.18),rgba(155,114,242,.15) 55%,rgba(45,212,191,.13));
  border:1px solid var(--border);color:var(--accent)}
.tile-ic.violet{color:var(--violet)}.tile-ic.teal{color:var(--teal)}
.tile-ic.green{color:var(--green)}.tile-ic.amber{color:var(--amber)}.tile-ic.red{color:var(--red)}

/* toggle switch */
.switch{position:relative;width:38px;height:22px;flex:none;border-radius:999px;border:1px solid var(--border-strong);
  background:var(--panel2);cursor:pointer;padding:0;transition:background .2s var(--ease),border-color .2s}
.switch::after{content:"";position:absolute;top:2px;left:2px;width:16px;height:16px;border-radius:99px;background:var(--muted);
  transition:transform .2s var(--ease),background .2s;box-shadow:0 2px 6px rgba(0,0,0,.25)}
.switch[aria-checked="true"]{background:var(--grad);border-color:transparent}
.switch[aria-checked="true"]::after{transform:translateX(16px);background:#fff}

/* ---------- app shell ---------- */
#app{position:relative;z-index:1}
.sidebar{position:fixed;left:0;top:0;bottom:0;width:248px;z-index:40;display:flex;flex-direction:column;
  background:var(--side);border-right:1px solid var(--border);backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);
  transition:transform .24s var(--ease)}
.brand{display:flex;align-items:center;gap:12px;padding:20px 18px 16px}
.logo-tile{width:40px;height:40px;flex:none;border-radius:13px;display:flex;align-items:center;justify-content:center;
  background:linear-gradient(150deg,rgba(79,140,255,.20),rgba(155,114,242,.16) 55%,rgba(45,212,191,.14));
  border:1px solid var(--border-strong);box-shadow:var(--shadow-sm),inset 0 1px 0 rgba(255,255,255,.14)}
.logo-tile svg{width:23px;height:23px}
.wordmark{font-size:16.5px;font-weight:730;letter-spacing:-.025em;line-height:1.1}
.wordmark .grad-text{background:var(--grad);-webkit-background-clip:text;background-clip:text;color:transparent}
.brand .tagline{font-size:11.5px;color:var(--faint);margin-top:2px;letter-spacing:.01em}
.sidebar nav{flex:1;overflow-y:auto;padding:6px 12px 14px}
.nav-group{font-size:10.5px;letter-spacing:.10em;text-transform:uppercase;color:var(--faint);font-weight:680;margin:17px 10px 7px}
.nav-group:first-child{margin-top:8px}
.nav-item{position:relative;display:flex;align-items:center;gap:11px;width:100%;text-align:left;background:none;border:none;
  color:var(--muted);padding:8.5px 11px;font-size:13.5px;font-weight:550;cursor:pointer;border-radius:10px;margin-bottom:2px;
  transition:background .16s,color .16s}
.nav-item .ic{color:var(--faint);transition:color .16s}
.nav-item:hover{background:var(--panel2);color:var(--text);text-decoration:none}
.nav-item:hover .ic{color:var(--muted)}
.nav-item.active{color:var(--text);font-weight:650;
  background:linear-gradient(90deg,rgba(79,140,255,.16),rgba(155,114,242,.10) 70%,rgba(45,212,191,.06))}
.nav-item.active .ic{color:var(--accent)}
.nav-item.active::before{content:"";position:absolute;left:-12px;top:50%;transform:translateY(-50%);width:3px;height:19px;
  border-radius:0 4px 4px 0;background:var(--grad)}
.nav-item .ext{margin-left:auto;color:var(--faint);width:13px;height:13px}
.nav-item .nav-count{margin-left:auto;font-size:11px;font-weight:650;color:var(--faint);background:var(--panel2);
  border:1px solid var(--border);padding:1px 7px;border-radius:999px;font-variant-numeric:tabular-nums}
.side-foot{border-top:1px solid var(--border);padding:14px 16px 16px;display:flex;flex-direction:column;gap:11px}
.status-pill{display:flex;align-items:center;gap:9px;background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:10px 12px;min-width:0}
.status-pill .sp-main{font-size:12.5px;font-weight:650;line-height:1.3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.status-pill .sp-sub{font-size:11.5px;color:var(--faint);line-height:1.35;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.side-foot-row{display:flex;align-items:center;gap:8px}
.side-foot-row .health{flex:1;min-width:0;font-size:12px;color:var(--muted);line-height:1.35}
.side-foot-row .health b{color:var(--text);font-weight:680}
#sideStatus{font-size:11px;color:var(--faint);line-height:1.45;word-break:break-word}
#sideStatus:empty{display:none}
.backdrop{position:fixed;inset:0;z-index:39;background:rgba(4,6,12,.55);backdrop-filter:blur(3px);-webkit-backdrop-filter:blur(3px);
  opacity:0;pointer-events:none;transition:opacity .22s var(--ease)}
.backdrop.show{opacity:1;pointer-events:auto}
.main{margin-left:248px;min-height:100vh;display:flex;flex-direction:column}
.topbar{position:sticky;top:0;z-index:30;display:flex;align-items:center;gap:12px;padding:12px 28px;
  background:var(--top);border-bottom:1px solid var(--border);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px)}
.crumb{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--faint);min-width:0;white-space:nowrap}
.crumb b{color:var(--text);font-weight:650}
.crumb .sep{color:var(--border-strong)}
.topbar .spacer{flex:1}
.base-chip{display:flex;align-items:center;gap:9px;background:var(--panel);border:1px solid var(--border);border-radius:11px;
  padding:5px 6px 5px 12px;min-width:0}
.base-chip .eyebrow{font-size:9.5px}
.base-chip .mono{color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:240px}
.base-chip .icon-btn{width:28px;height:28px;border-radius:8px}
#hamburger{display:none}
.content{width:100%;max-width:1180px;margin:0 auto;padding:26px 28px 64px}
.page{display:none}
.page.active{display:block;animation:pageIn .24s var(--ease)}
@keyframes pageIn{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.stack{display:flex;flex-direction:column;gap:16px}
.grid-2{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start}

/* ---------- overview ---------- */
.hero{position:relative;overflow:hidden;border-radius:20px;border:1px solid var(--border);padding:26px 28px;margin-bottom:16px;
  background:
    radial-gradient(560px 300px at 0% 0%,rgba(79,140,255,.20),transparent 65%),
    radial-gradient(520px 300px at 62% -30%,rgba(155,114,242,.18),transparent 65%),
    radial-gradient(460px 300px at 108% 120%,rgba(45,212,191,.14),transparent 65%),
    var(--panel)}
[data-theme="light"] .hero{background:
    radial-gradient(560px 300px at 0% 0%,rgba(79,140,255,.16),transparent 65%),
    radial-gradient(520px 300px at 62% -30%,rgba(155,114,242,.14),transparent 65%),
    radial-gradient(460px 300px at 108% 120%,rgba(45,212,191,.12),transparent 65%),
    rgba(255,255,255,.80)}
.hero .hero-spark{position:absolute;right:-26px;top:-34px;width:190px;height:190px;opacity:.13;pointer-events:none;transform:rotate(12deg)}
.hero h2{font-size:27px;max-width:22ch}
.hero .sub{margin-top:7px;position:relative}
.hero-meta{display:flex;gap:8px;flex-wrap:wrap;margin-top:17px;position:relative}
.hero-meta .badge{background:var(--panel);backdrop-filter:blur(6px)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(148px,1fr));gap:13px;margin-bottom:16px}
.stat{background:var(--panel);border:1px solid var(--border);border-radius:var(--r);padding:17px 18px 15px;min-width:0;
  backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);transition:border-color .18s,transform .18s var(--ease)}
.stat:hover{border-color:var(--border-strong);transform:translateY(-1px)}
.stat-top{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:12px}
.stat .label{font-size:11px;letter-spacing:.09em;text-transform:uppercase;color:var(--faint);font-weight:650}
.stat .tile-ic{width:31px;height:31px;border-radius:9px}
.stat .tile-ic .ic{width:16px;height:16px}
.stat .value{font-size:29px;font-weight:720;letter-spacing:-.03em;line-height:1.05;font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.stat .value .unit{font-size:14px;font-weight:600;color:var(--faint);letter-spacing:0;margin-left:3px}
.stat .hint{color:var(--muted);font-size:12px;margin-top:6px;line-height:1.45}
.quick{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:13px;margin-bottom:16px}
.quick-card{display:flex;align-items:center;gap:13px;text-align:left;background:var(--panel);border:1px solid var(--border);
  border-radius:var(--r);padding:15px 17px;cursor:pointer;color:var(--text);width:100%;
  backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);
  transition:border-color .18s,transform .18s var(--ease),box-shadow .18s}
.quick-card:hover{border-color:var(--border-strong);transform:translateY(-1px);box-shadow:var(--shadow-sm);text-decoration:none}
.quick-card:active{transform:scale(.99)}
.quick-card .q-title{font-size:13.5px;font-weight:660;letter-spacing:-.01em;line-height:1.3}
.quick-card .q-sub{font-size:12px;color:var(--faint);line-height:1.4;margin-top:1px}
.quick-card .q-arrow{margin-left:auto;color:var(--faint)}
.bar-list{padding:4px 20px 16px;display:flex;flex-direction:column}
.bar-row{padding:9px 0;border-bottom:1px solid var(--border)}
.bar-row:last-child{border-bottom:none}
.bar-top{display:flex;align-items:baseline;gap:10px;margin-bottom:7px;min-width:0}
.bar-name{font-size:13px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.bar-num{margin-left:auto;font-size:12.5px;color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
.bar-num b{color:var(--text);font-weight:680}
.bar-track{height:7px;border-radius:99px;background:var(--panel2);overflow:hidden}
.bar-fill{height:100%;border-radius:99px;background:var(--grad);min-width:7px;transition:width .5s var(--ease)}
.first-req{padding:22px}
.first-req .grid-fr{display:grid;grid-template-columns:minmax(200px,300px) 1fr;gap:22px;align-items:center}

/* ---------- accounts ---------- */
.connect{position:relative;overflow:hidden;padding:24px}
.connect::before{content:"";position:absolute;inset:0;pointer-events:none;
  background:radial-gradient(480px 240px at 0% 0%,rgba(79,140,255,.15),transparent 65%),
             radial-gradient(440px 240px at 105% 115%,rgba(45,212,191,.11),transparent 65%)}
.connect>*{position:relative}
.connect-grid{display:grid;grid-template-columns:1fr auto;gap:20px;align-items:center}
.connect-actions{display:flex;flex-direction:column;gap:9px;min-width:236px}
.connect-actions .btn{width:100%;padding:12px 18px}
.steps{display:flex;gap:8px;flex-wrap:wrap;margin-top:15px}
.step{display:inline-flex;align-items:center;gap:8px;font-size:12px;color:var(--muted);background:var(--panel);
  border:1px solid var(--border);border-radius:999px;padding:5px 12px 5px 6px}
.step b{width:19px;height:19px;border-radius:99px;background:var(--grad);color:#fff;font-size:11px;font-weight:700;
  display:inline-flex;align-items:center;justify-content:center;flex:none}
.account-list{display:flex;flex-direction:column;gap:12px}
.account{background:var(--panel);border:1px solid var(--border);border-radius:var(--r);padding:17px 19px;
  backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);transition:border-color .18s}
.account:hover{border-color:var(--border-strong)}
.account-top{display:flex;align-items:center;gap:13px;flex-wrap:wrap}
.avatar{width:40px;height:40px;flex:none;border-radius:13px;display:flex;align-items:center;justify-content:center;
  font-size:15px;font-weight:720;color:#fff;background:var(--grad);box-shadow:0 6px 16px rgba(91,108,255,.28);position:relative}
.avatar .dot-live{position:absolute;right:-2px;bottom:-2px;border:2px solid var(--bg);box-shadow:none;width:11px;height:11px}
.account-name{font-size:14.5px;font-weight:680;letter-spacing:-.015em;line-height:1.3;display:flex;align-items:center;gap:9px;flex-wrap:wrap}
.account-meta{font-size:12px;color:var(--faint);margin-top:2px;display:flex;gap:7px;flex-wrap:wrap;align-items:center}
.account-meta .mono{color:var(--muted);background:var(--panel2);border:1px solid var(--border);padding:1px 7px;border-radius:7px;font-size:11.5px}
.account-actions{margin-left:auto;display:flex;gap:7px;flex-wrap:wrap}
.account-stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(105px,1fr));gap:10px;margin-top:15px;
  padding-top:14px;border-top:1px solid var(--border)}
.mini .m-label{font-size:10.5px;letter-spacing:.09em;text-transform:uppercase;color:var(--faint);font-weight:650}
.mini .m-value{font-size:16.5px;font-weight:700;letter-spacing:-.02em;margin-top:3px;font-variant-numeric:tabular-nums;white-space:nowrap}
.mini .m-value.small{font-size:12.5px;font-weight:600;color:var(--muted);letter-spacing:0;white-space:normal;line-height:1.4}
.account-warn{display:flex;gap:9px;align-items:flex-start;margin-top:13px;font-size:12.5px;color:var(--amber);
  background:rgba(251,191,36,.08);border:1px solid rgba(251,191,36,.28);border-radius:11px;padding:10px 13px;line-height:1.5}
.account-warn .ic{margin-top:1px}

/* ---------- keys ---------- */
.key-reveal{border:1px solid rgba(52,211,153,.38);border-radius:var(--r);padding:18px 20px;margin-bottom:16px;
  background:linear-gradient(120deg,rgba(52,211,153,.10),rgba(79,140,255,.08) 60%,rgba(155,114,242,.08))}
.key-reveal .kr-top{display:flex;align-items:center;gap:11px;flex-wrap:wrap}
.key-reveal .kr-key{display:flex;align-items:center;gap:10px;margin-top:13px;background:var(--code-bg);
  border:1px solid var(--border);border-radius:12px;padding:8px 8px 8px 15px}
.key-reveal .kr-key .mono{flex:1;color:var(--code-text);font-size:13px;min-width:0}
.pill-row{display:flex;gap:5px;flex-wrap:wrap}
.security{border-color:rgba(251,191,36,.26)}
.security .tile-ic{color:var(--amber)}

/* ---------- models / skills ---------- */
.model-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(318px,1fr));gap:14px}
.model{position:relative;background:var(--panel);border:1px solid var(--border);border-radius:var(--r);padding:19px 20px;
  display:flex;flex-direction:column;gap:0;overflow:hidden;backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);
  transition:border-color .18s,transform .18s var(--ease),box-shadow .18s}
.model:hover{border-color:var(--border-strong);transform:translateY(-1px);box-shadow:var(--shadow-sm)}
.model.flagship::before{content:"";position:absolute;left:0;right:0;top:0;height:3px;background:var(--grad)}
.model.flagship{background:
  radial-gradient(340px 170px at 0% 0%,rgba(79,140,255,.12),transparent 68%),
  radial-gradient(320px 170px at 105% 0%,rgba(155,114,242,.11),transparent 68%),var(--panel)}
.model-top{display:flex;align-items:flex-start;gap:12px}
.model-id{font-family:"Cascadia Code",ui-monospace,Consolas,monospace;font-size:14px;font-weight:650;letter-spacing:-.01em;
  line-height:1.35;word-break:break-all}
.model-badges{display:flex;gap:6px;flex-wrap:wrap;margin-top:7px}
.model-desc{color:var(--muted);font-size:13px;line-height:1.55;margin-top:11px;flex:1}
.model-nums{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:16px;padding-top:14px;border-top:1px solid var(--border)}
.model-foot{display:flex;align-items:center;gap:8px;margin-top:15px;flex-wrap:wrap}
.model-foot .pill-row{flex:1}
.skill-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(318px,1fr));gap:14px}
.skill{background:var(--panel);border:1px solid var(--border);border-radius:var(--r);padding:19px 20px;display:flex;flex-direction:column;
  backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);transition:border-color .18s,transform .18s var(--ease)}
.skill:hover{border-color:var(--border-strong);transform:translateY(-1px)}
.skill.off{opacity:.72}
.skill-top{display:flex;align-items:center;gap:12px}
.skill-name{font-family:"Cascadia Code",ui-monospace,Consolas,monospace;font-size:13.5px;font-weight:650;word-break:break-all;line-height:1.35}
.skill-state{font-size:11.5px;color:var(--faint);margin-top:2px}
.skill-desc{color:var(--muted);font-size:13px;line-height:1.58;margin-top:12px;flex:1}
.skill-foot{display:flex;align-items:center;gap:8px;margin-top:16px;padding-top:14px;border-top:1px solid var(--border)}
#skillEditorContent{min-height:250px;background:var(--code-bg);color:var(--code-text);border-radius:13px;padding:15px 17px;line-height:1.7}
#skillEditorContent::placeholder{color:#5b657d}

/* ---------- diagnostics / config ---------- */
.check-list{display:grid;grid-template-columns:1fr 1fr;gap:0 26px;padding:6px 20px 14px}
.check{display:flex;gap:12px;align-items:flex-start;padding:12px 0;border-bottom:1px solid var(--border);min-width:0}
.check-ic{width:26px;height:26px;flex:none;border-radius:9px;display:flex;align-items:center;justify-content:center;border:1px solid var(--border)}
.check-ic .ic{width:14px;height:14px;stroke-width:2.2}
.check-ic.pass{background:rgba(52,211,153,.12);color:var(--green);border-color:rgba(52,211,153,.30)}
.check-ic.warn{background:rgba(251,191,36,.12);color:var(--amber);border-color:rgba(251,191,36,.32)}
.check-ic.fail{background:rgba(251,113,133,.12);color:var(--red);border-color:rgba(251,113,133,.30)}
.check-ic.info{background:rgba(91,140,255,.11);color:var(--accent);border-color:rgba(91,140,255,.28)}
.check-title{font-size:13.5px;font-weight:640;letter-spacing:-.01em;line-height:1.35}
.check-detail{font-size:12.5px;color:var(--muted);line-height:1.5;margin-top:2px;word-break:break-word}
.check-detail .mono{font-size:11.5px}
.diag-summary{display:flex;align-items:center;gap:13px;padding:17px 20px 13px;flex-wrap:wrap}
.section-title{display:flex;align-items:center;gap:12px;margin-bottom:6px}
.section-title .sub{font-size:12.5px;margin-top:1px}
.card .section-title{margin-bottom:14px}
.latency{font-variant-numeric:tabular-nums;white-space:nowrap}
.time-cell{color:var(--muted);white-space:nowrap;font-variant-numeric:tabular-nums}

/* ---------- login ---------- */
#login{position:relative;z-index:1;min-height:100vh;display:none;align-items:center;justify-content:center;padding:28px 18px}
.login-card{position:relative;width:100%;max-width:412px;border-radius:22px;padding:36px 34px 30px;overflow:hidden;
  background:var(--panel);border:1px solid var(--border-strong);box-shadow:var(--shadow);
  backdrop-filter:blur(20px);-webkit-backdrop-filter:blur(20px);animation:pageIn .3s var(--ease)}
.login-card::before{content:"";position:absolute;left:0;right:0;top:0;height:3px;background:var(--grad)}
.login-card::after{content:"";position:absolute;inset:0;pointer-events:none;
  background:radial-gradient(340px 200px at 50% -10%,rgba(155,114,242,.16),transparent 70%)}
.login-card>*{position:relative;z-index:1}
.login-brand{text-align:center;margin-bottom:26px}
.login-brand .logo-tile{width:58px;height:58px;border-radius:18px;margin:0 auto 16px}
.login-brand .logo-tile svg{width:34px;height:34px}
.login-brand .wordmark{font-size:24px}
.login-brand .tagline{color:var(--muted);font-size:13px;margin-top:6px}
.key-field{position:relative}
.key-field input{padding:12px 46px 12px 14px;font-family:"Cascadia Code",ui-monospace,Consolas,monospace;font-size:13px}
.key-field .icon-btn{position:absolute;right:6px;top:50%;transform:translateY(-50%);width:32px;height:32px;border:none;background:transparent}
.key-field .icon-btn:hover{background:var(--panel2)}
#login .btn.big{width:100%;padding:13px 18px;font-size:14px;border-radius:12px;margin-top:16px}
#loginError{display:none;gap:9px;align-items:flex-start;margin-top:14px;font-size:13px;line-height:1.5;color:var(--red);
  background:rgba(251,113,133,.09);border:1px solid rgba(251,113,133,.30);border-radius:11px;padding:11px 13px}
#loginError.show{display:flex}
.login-hint{margin-top:20px;padding-top:17px;border-top:1px solid var(--border);font-size:12.5px;color:var(--faint);line-height:1.65}
.login-hint .mono{color:var(--muted);background:var(--panel2);border:1px solid var(--border);padding:1px 6px;border-radius:6px;font-size:11.5px}
.login-theme{position:absolute;top:18px;right:18px;z-index:2}

/* ---------- toasts / modal / skeletons ---------- */
#toasts{position:fixed;right:20px;bottom:20px;z-index:80;display:flex;flex-direction:column;gap:10px;max-width:min(380px,calc(100vw - 40px))}
.toast{display:flex;gap:11px;align-items:flex-start;background:var(--panel-solid);border:1px solid var(--border-strong);
  border-radius:14px;padding:13px 15px;box-shadow:var(--shadow);font-size:13px;line-height:1.5;
  animation:toastIn .26s var(--ease)}
.toast.out{opacity:0;transform:translateY(6px);transition:opacity .2s,transform .2s var(--ease)}
.toast .check-ic{margin-top:1px}
.toast b{display:block;font-weight:660;letter-spacing:-.01em}
.toast span{color:var(--muted)}
@keyframes toastIn{from{opacity:0;transform:translateY(10px) scale(.98)}to{opacity:1;transform:none}}
.modal-back{position:fixed;inset:0;z-index:70;background:rgba(4,6,12,.58);backdrop-filter:blur(5px);-webkit-backdrop-filter:blur(5px);
  display:none;align-items:center;justify-content:center;padding:20px}
.modal-back.show{display:flex}
.modal{width:100%;max-width:420px;background:var(--panel-solid);border:1px solid var(--border-strong);border-radius:20px;
  padding:26px;box-shadow:var(--shadow);animation:modalIn .22s var(--ease)}
@keyframes modalIn{from{opacity:0;transform:scale(.96) translateY(8px)}to{opacity:1;transform:none}}
.modal .tile-ic{width:44px;height:44px;border-radius:14px;margin-bottom:15px}
.modal h3{font-size:17px;margin-bottom:7px}
.modal .sub{font-size:13.5px}
.modal-actions{display:flex;gap:9px;justify-content:flex-end;margin-top:22px;flex-wrap:wrap}
.skel{border-radius:var(--r);border:1px solid var(--border);background:var(--panel);padding:18px;overflow:hidden}
.skel .line{height:12px;border-radius:6px;margin-bottom:11px;
  background:linear-gradient(90deg,var(--panel2) 25%,var(--border) 50%,var(--panel2) 75%);
  background-size:200% 100%;animation:shimmer 1.3s infinite linear}
.skel .line:last-child{margin-bottom:0}
@keyframes shimmer{from{background-position:200% 0}to{background-position:-200% 0}}
.spinner{width:16px;height:16px;flex:none;border-radius:99px;border:2px solid var(--border-strong);
  border-top-color:var(--accent);animation:spin .7s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}

/* ---------- media models ---------- */
.tabs{display:inline-flex;gap:3px;background:var(--panel);border:1px solid var(--border);border-radius:13px;padding:4px;flex-wrap:wrap}
.tab{display:inline-flex;align-items:center;gap:7px;background:none;border:none;color:var(--muted);cursor:pointer;
  padding:7px 14px;border-radius:9px;font-size:13px;font-weight:600;transition:background .16s,color .16s}
.tab:hover{color:var(--text)}
.tab.active{color:var(--text);background:linear-gradient(90deg,rgba(79,140,255,.20),rgba(155,114,242,.15) 70%,rgba(45,212,191,.10));
  box-shadow:inset 0 0 0 1px var(--border)}
.tab .nav-count{font-size:10.5px;font-weight:680;color:var(--faint);background:var(--panel2);border:1px solid var(--border);
  padding:0 6px;border-radius:999px;font-variant-numeric:tabular-nums}
.kind-section{margin-bottom:28px}
.kind-head{display:flex;align-items:center;gap:13px;margin:4px 0 15px;flex-wrap:wrap}
.kind-head h3{font-size:17px}
.kind-head .sub{font-size:12.5px;margin-top:1px}
.kind-head .rule{flex:1;height:1px;background:var(--border);min-width:30px}
.model.hero-model{grid-column:span 2}
.model.hero-model .model-id{font-size:15.5px}
.model.hero-model .hero-name{font-size:20px;font-weight:730;letter-spacing:-.025em;line-height:1.15;margin-bottom:3px}
.model.hero-model .hero-name .grad-text{background:var(--grad);-webkit-background-clip:text;background-clip:text;color:transparent}
.model .model-name{font-size:14.5px;font-weight:690;letter-spacing:-.015em;line-height:1.3}
.model .model-id.sub-id{font-size:11.5px;color:var(--faint);font-weight:550;margin-top:2px}
.model .cap-note{font-size:12px;color:var(--faint);line-height:1.55;margin-top:10px}
.model .example{margin-top:13px}
.model .example pre{font-size:11.5px;line-height:1.6;padding:12px 14px}
.honest-note{display:flex;gap:13px;align-items:flex-start}
.honest-note p{color:var(--muted);font-size:13px;line-height:1.65}
.honest-note b{color:var(--text)}
@media (max-width:760px){.model.hero-model{grid-column:span 1}}

/* ---------- plans ---------- */
.badge.plan-pro,.badge.plan-ultra{background:var(--grad);color:#fff;border-color:transparent;
  box-shadow:0 4px 12px rgba(91,108,255,.30);font-weight:700}
.badge.plan-plus{background:rgba(91,140,255,.14);color:var(--accent);border-color:rgba(91,140,255,.36)}
.badge.plan-free{background:rgba(45,212,191,.11);color:var(--teal);border-color:rgba(45,212,191,.30)}
.badge.plan-unknown{background:var(--panel2);color:var(--faint)}
.badge.dim{opacity:.42;text-decoration:line-through;text-decoration-thickness:1px}
.plan-row{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:14px;padding-top:14px;border-top:1px solid var(--border)}
.plan-row .plan-meta{font-size:12px;color:var(--faint);line-height:1.45}
.plan-row select{width:auto;padding:7px 32px 7px 11px;font-size:12.5px;border-radius:9px}
.plan-row .spacer{flex:1}
.block-note{font-size:12px;color:var(--faint);line-height:1.55;margin-top:10px;display:flex;gap:7px;align-items:flex-start}
.block-note .ic{margin-top:2px;color:var(--amber)}
.model.locked{opacity:.86}
.model.locked .model-desc,.model.locked .model-nums{opacity:.62}
.lock-panel{display:flex;gap:10px;align-items:flex-start;margin-top:13px;font-size:12.5px;line-height:1.55;
  color:var(--amber);background:rgba(251,191,36,.08);border:1px solid rgba(251,191,36,.28);border-radius:11px;padding:10px 13px}
.lock-panel .ic{margin-top:1px}
.plan-hint{font-size:11.5px;color:var(--faint)}
.your-plan{font-size:12px;color:var(--teal);line-height:1.55;margin-top:9px;display:flex;gap:7px;align-items:flex-start}
.your-plan .ic{margin-top:2px}

/* ---------- responsive ---------- */
@media (max-width:1080px){
  .content{padding:24px 22px 56px}
  .grid-2{grid-template-columns:1fr}
  .check-list{grid-template-columns:1fr}
  .first-req .grid-fr{grid-template-columns:1fr}
}
@media (max-width:860px){
  .sidebar{transform:translateX(-102%);box-shadow:var(--shadow);width:262px}
  .sidebar.open{transform:none}
  .main{margin-left:0}
  #hamburger{display:inline-flex}
  .topbar{padding:11px 16px;gap:10px}
  .content{padding:20px 16px 52px}
  .crumb .crumb-root,.crumb .sep{display:none}
  .base-chip .eyebrow{display:none}
  .base-chip .mono{max-width:132px}
  .topbar .chat-btn span{display:none}
  .topbar .chat-btn{padding:9px 11px}
  h2{font-size:22px}.hero h2{font-size:23px}
  .hero{padding:22px 20px}
  .form-row{grid-template-columns:1fr}
  .connect-grid{grid-template-columns:1fr}
  .connect-actions{min-width:0}
  .model-grid,.skill-grid{grid-template-columns:1fr}
  .cards{grid-template-columns:repeat(auto-fit,minmax(146px,1fr))}
  .account-actions{margin-left:0;width:100%}
  .toolbar select,.toolbar input{flex:1;min-width:0}
  .search-wrap{max-width:none}
  .login-card{padding:30px 24px 26px}
  #toasts{right:14px;bottom:14px;left:14px;max-width:none}
  th,td{padding:11px 12px}
}
@media (prefers-reduced-motion: reduce){
  *,*::before,*::after{animation-duration:.001s!important;animation-iteration-count:1!important;transition-duration:.001s!important}
}
</style>
</head>
<body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <defs>
    <linearGradient id="gwGrad" x1="0" y1="0" x2="24" y2="24" gradientUnits="userSpaceOnUse"><stop stop-color="#4f8cff"/><stop offset=".55" stop-color="#9b72f2"/><stop offset="1" stop-color="#2dd4bf"/></linearGradient>
  </defs>
  <symbol id="i-spark" viewBox="0 0 24 24"><path d="M12 2c.7 5.8 4.2 9.3 10 10-5.8.7-9.3 4.2-10 10-.7-5.8-4.2-9.3-10-10C7.8 11.3 11.3 7.8 12 2z"/></symbol>
  <symbol id="i-grid" viewBox="0 0 24 24"><rect x="3.5" y="3.5" width="7" height="7" rx="2"/><rect x="13.5" y="3.5" width="7" height="7" rx="2"/><rect x="3.5" y="13.5" width="7" height="7" rx="2"/><rect x="13.5" y="13.5" width="7" height="7" rx="2"/></symbol>
  <symbol id="i-users" viewBox="0 0 24 24"><circle cx="9" cy="8" r="3.5"/><path d="M3 20c.6-3.2 2.9-5 6-5s5.4 1.8 6 5"/><path d="M16 5.2a3.5 3.5 0 0 1 0 5.9M18.5 15.3c1.4.8 2.3 2.3 2.6 4.7"/></symbol>
  <symbol id="i-key" viewBox="0 0 24 24"><circle cx="8" cy="15.5" r="4.5"/><path d="m11.2 12.3 8.3-8.3M16.5 7l3 3M13.8 9.7l2.2 2.2"/></symbol>
  <symbol id="i-cpu" viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2.5"/><rect x="9.5" y="9.5" width="5" height="5" rx="1.2"/><path d="M9 3v3M15 3v3M9 18v3M15 18v3M3 9h3M3 15h3M18 9h3M18 15h3"/></symbol>
  <symbol id="i-wand" viewBox="0 0 24 24"><path d="m5 19 9.5-9.5M14 4.5l.6 1.9 1.9.6-1.9.6L14 9.5l-.6-1.9-1.9-.6 1.9-.6zM19 10l.4 1.3 1.3.4-1.3.4L19 13.5l-.4-1.4-1.3-.4 1.3-.4zM8.5 3l.4 1.2 1.2.4-1.2.4L8.5 6.2 8.1 5 6.9 4.6l1.2-.4z"/></symbol>
  <symbol id="i-activity" viewBox="0 0 24 24"><path d="M3 12h4l2.5-6.5 4 13L16 12h5"/></symbol>
  <symbol id="i-pulse" viewBox="0 0 24 24"><path d="M12 20.5S4 15.6 4 9.8A4.6 4.6 0 0 1 12 6.6a4.6 4.6 0 0 1 8 3.2c0 5.8-8 10.7-8 10.7z"/><path d="M6.5 12h2.5l1.2-2.4 2 4.4 1.2-2h4.1"/></symbol>
  <symbol id="i-shield" viewBox="0 0 24 24"><path d="M12 3.5 5 6v5.5c0 4.4 2.9 7.4 7 9 4.1-1.6 7-4.6 7-9V6z"/><path d="m9 11.8 2.2 2.2 4-4.2"/></symbol>
  <symbol id="i-sliders" viewBox="0 0 24 24"><path d="M5 7h9M18 7h1M5 12h3M12 12h7M5 17h11M20 17h-1"/><circle cx="16" cy="7" r="2.2"/><circle cx="10" cy="12" r="2.2"/><circle cx="18" cy="17" r="2.2"/></symbol>
  <symbol id="i-chat" viewBox="0 0 24 24"><path d="M20.5 12a8.5 8.5 0 0 1-12.4 7.5L3.5 21l1.6-4.4A8.5 8.5 0 1 1 20.5 12z"/><path d="M8.5 11h.01M12 11h.01M15.5 11h.01"/></symbol>
  <symbol id="i-book" viewBox="0 0 24 24"><path d="M5 4.5A1.5 1.5 0 0 1 6.5 3H19v15H6.5A1.5 1.5 0 0 0 5 19.5z"/><path d="M5 19.5A1.5 1.5 0 0 1 6.5 18H19v3H6.5A1.5 1.5 0 0 1 5 19.5zM9 7.5h6"/></symbol>
  <symbol id="i-ext" viewBox="0 0 24 24"><path d="M7 17 17 7M9 7h8v8"/></symbol>
  <symbol id="i-arrow" viewBox="0 0 24 24"><path d="M5 12h14M14 6.5 19.5 12 14 17.5"/></symbol>
  <symbol id="i-copy" viewBox="0 0 24 24"><rect x="9" y="9" width="11.5" height="11.5" rx="2.5"/><path d="M5.5 15H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v.5"/></symbol>
  <symbol id="i-check" viewBox="0 0 24 24"><path d="m4.5 12.5 5 5 10-11"/></symbol>
  <symbol id="i-x" viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></symbol>
  <symbol id="i-alert" viewBox="0 0 24 24"><path d="M12 4 2.8 19.5h18.4z"/><path d="M12 10v4.5M12 17.2h.01"/></symbol>
  <symbol id="i-info" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v5.5M12 7.8h.01"/></symbol>
  <symbol id="i-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5 5l1.6 1.6M17.4 17.4 19 19M19 5l-1.6 1.6M6.6 17.4 5 19"/></symbol>
  <symbol id="i-moon" viewBox="0 0 24 24"><path d="M20 15.5A8.5 8.5 0 0 1 8.5 4a8.5 8.5 0 1 0 11.5 11.5z"/></symbol>
  <symbol id="i-logout" viewBox="0 0 24 24"><path d="M14 4h3.5A1.5 1.5 0 0 1 19 5.5v13a1.5 1.5 0 0 1-1.5 1.5H14M4 12h11M11.5 8l4 4-4 4"/></symbol>
  <symbol id="i-refresh" viewBox="0 0 24 24"><path d="M20 12a8 8 0 1 1-2.3-5.6M20.5 3.5v4.5H16"/></symbol>
  <symbol id="i-search" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="m20.5 20.5-4.6-4.6"/></symbol>
  <symbol id="i-download" viewBox="0 0 24 24"><path d="M12 3.5v11M7.5 10.5 12 15l4.5-4.5M4 19.5h16"/></symbol>
  <symbol id="i-upload" viewBox="0 0 24 24"><path d="M12 14.5v-11M7.5 8 12 3.5 16.5 8M4 19.5h16"/></symbol>
  <symbol id="i-plus" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></symbol>
  <symbol id="i-zap" viewBox="0 0 24 24"><path d="M13 2.5 4.5 13.5H11l-1 8 8.5-11H12z"/></symbol>
  <symbol id="i-clock" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v5.5l3.5 2"/></symbol>
  <symbol id="i-hash" viewBox="0 0 24 24"><path d="M9.5 3.5 7.5 20.5M16.5 3.5l-2 17M4 8.5h17M3 15.5h17"/></symbol>
  <symbol id="i-eye" viewBox="0 0 24 24"><path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z"/><circle cx="12" cy="12" r="3"/></symbol>
  <symbol id="i-eyeoff" viewBox="0 0 24 24"><path d="M4 4l16 16M10 6.2A9.6 9.6 0 0 1 12 6c6 0 9.5 6 9.5 6a17 17 0 0 1-3 3.6M6.6 8A16.4 16.4 0 0 0 2.5 12S6 18 12 18c1.3 0 2.5-.3 3.5-.7M9.9 9.9a3 3 0 0 0 4.2 4.2"/></symbol>
  <symbol id="i-menu" viewBox="0 0 24 24"><path d="M4 7h16M4 12h16M4 17h16"/></symbol>
  <symbol id="i-chev" viewBox="0 0 24 24"><path d="m6 9.5 6 6 6-6"/></symbol>
  <symbol id="i-trash" viewBox="0 0 24 24"><path d="M4 7h16M9.5 7V4.5A1.5 1.5 0 0 1 11 3h2a1.5 1.5 0 0 1 1.5 1.5V7M6.5 7l1 13h9l1-13M10 11.5v5M14 11.5v5"/></symbol>
  <symbol id="i-edit" viewBox="0 0 24 24"><path d="M15.5 4.5a2.1 2.1 0 0 1 3 3L8 18l-4.2 1.2L5 15z"/><path d="m13.5 6.5 3 3"/></symbol>
  <symbol id="i-cookie" viewBox="0 0 24 24"><path d="M20.5 12.5A8.5 8.5 0 1 1 11.5 3.5a3.2 3.2 0 0 0 3.7 3.7 3.2 3.2 0 0 0 5.3 5.3z"/><path d="M8.5 10h.01M13 15.5h.01M8 16h.01M15.5 11h.01"/></symbol>
  <symbol id="i-puzzle" viewBox="0 0 24 24"><path d="M9.5 4a2.3 2.3 0 0 1 4.4.8c.3.9 1.2 1.2 2 1.2H20v5.2a2.3 2.3 0 1 0 0 4.4V20h-4.4a2.3 2.3 0 1 1-4.4 0H6.5v-4.4a2.3 2.3 0 1 0 0-4.4V6h4.2c.8 0 1.4-.4 1.5-1.1A2.3 2.3 0 0 0 9.5 4z" transform="translate(-1.2 0)"/></symbol>
  <symbol id="i-terminal" viewBox="0 0 24 24"><rect x="3" y="4.5" width="18" height="15" rx="2.5"/><path d="m7 9 3 3-3 3M12.5 15.5H17"/></symbol>
  <symbol id="i-route" viewBox="0 0 24 24"><circle cx="6" cy="19" r="2.6"/><circle cx="18" cy="5" r="2.6"/><path d="M8.6 19H15a3.5 3.5 0 0 0 0-7H9a3.5 3.5 0 0 1 0-7h1.4"/></symbol>
  <symbol id="i-image" viewBox="0 0 24 24"><rect x="3" y="4.5" width="18" height="15" rx="2.5"/><circle cx="8.5" cy="9.5" r="1.6"/><path d="m4 17.5 5-5 3.5 3.5 3-3 4.5 4.5"/></symbol>
  <symbol id="i-video" viewBox="0 0 24 24"><rect x="3" y="5.5" width="13" height="13" rx="2.5"/><path d="m16 10.5 5-3v9l-5-3M9 9.8l4 2.2-4 2.2z"/></symbol>
  <symbol id="i-lock" viewBox="0 0 24 24"><rect x="5" y="10.5" width="14" height="9.5" rx="2.5"/><path d="M8.5 10.5V8a3.5 3.5 0 0 1 7 0v2.5M12 14.5v2"/></symbol>
  <symbol id="i-crown" viewBox="0 0 24 24"><path d="m4 17.5-1-9 5.5 4L12 5l3.5 7.5 5.5-4-1 9z"/><path d="M4.5 20.5h15"/></symbol>
  <symbol id="i-gauge" viewBox="0 0 24 24"><path d="M4 19a9.5 9.5 0 1 1 16 0"/><path d="m12 14.5 4-4.5"/><circle cx="12" cy="14.5" r="1.4"/></symbol>
</svg>

<!-- ================= login ================= -->
<div id="login">
  <button class="icon-btn login-theme" onclick="toggleTheme()" title="Switch theme" aria-label="Switch theme"><svg class="ic theme-ic"><use href="#i-sun"/></svg></button>
  <div class="login-card">
    <div class="login-brand">
      <div class="logo-tile"><svg viewBox="0 0 24 24" aria-hidden="true"><path fill="url(#gwGrad)" d="M12 2c.7 5.8 4.2 9.3 10 10-5.8.7-9.3 4.2-10 10-.7-5.8-4.2-9.3-10-10C7.8 11.3 11.3 7.8 12 2z"/></svg></div>
      <div class="wordmark">Gemweb<span class="grad-text">2api</span></div>
      <p class="tagline">Gemini Web, as an API</p>
    </div>
    <label for="adminKeyInput">Admin key</label>
    <div class="key-field">
      <input id="adminKeyInput" type="password" placeholder="Paste your admin key" autocomplete="off" spellcheck="false">
      <button class="icon-btn" type="button" id="loginEye" onclick="toggleKeyVisibility()" title="Show or hide the key" aria-label="Show or hide the key"><svg class="ic"><use href="#i-eye"/></svg></button>
    </div>
    <div id="loginError" role="alert"></div>
    <button class="btn big" onclick="doLogin()">Open dashboard<svg class="ic sm"><use href="#i-arrow"/></svg></button>
    <p class="login-hint">Your key is printed in the server terminal at startup as <span class="mono">Admin key: …</span> — on a fresh setup from the example config it is <span class="mono">sk-gemini</span> until you change it; otherwise the server generates one on first run. It is kept only in this browser.</p>
  </div>
</div>

<!-- ================= app ================= -->
<div id="app" style="display:none">
  <div class="backdrop" id="drawerBackdrop" onclick="closeDrawer()"></div>
  <aside class="sidebar" id="sidebar">
    <div class="brand">
      <div class="logo-tile"><svg viewBox="0 0 24 24" aria-hidden="true"><path fill="url(#gwGrad)" d="M12 2c.7 5.8 4.2 9.3 10 10-5.8.7-9.3 4.2-10 10-.7-5.8-4.2-9.3-10-10C7.8 11.3 11.3 7.8 12 2z"/></svg></div>
      <div>
        <div class="wordmark">Gemweb<span class="grad-text">2api</span></div>
        <div class="tagline">Gemini Web, as an API</div>
      </div>
    </div>
    <nav aria-label="Dashboard">
      <div class="nav-group">Workspace</div>
      <button class="nav-item active" data-page="overview" onclick="showPage('overview')"><svg class="ic"><use href="#i-grid"/></svg>Overview</button>
      <button class="nav-item" data-page="accounts" onclick="showPage('accounts')"><svg class="ic"><use href="#i-users"/></svg>Accounts<span class="nav-count" id="navAccountCount" style="display:none"></span></button>
      <button class="nav-item" data-page="keys" onclick="showPage('keys')"><svg class="ic"><use href="#i-key"/></svg>API Keys</button>
      <button class="nav-item" data-page="models" onclick="showPage('models')"><svg class="ic"><use href="#i-cpu"/></svg>Models<span class="nav-count" id="navModelCount" style="display:none"></span></button>
      <button class="nav-item" data-page="skills" onclick="showPage('skills')"><svg class="ic"><use href="#i-wand"/></svg>Skills</button>
      <div class="nav-group">Observe</div>
      <button class="nav-item" data-page="logs" onclick="showPage('logs')"><svg class="ic"><use href="#i-activity"/></svg>Request Log</button>
      <button class="nav-item" data-page="diagnostics" onclick="showPage('diagnostics')"><svg class="ic"><use href="#i-pulse"/></svg>Diagnostics</button>
      <button class="nav-item" data-page="audit" onclick="showPage('audit')"><svg class="ic"><use href="#i-shield"/></svg>Audit Log</button>
      <div class="nav-group">System</div>
      <button class="nav-item" data-page="config" onclick="showPage('config')"><svg class="ic"><use href="#i-sliders"/></svg>Config</button>
      <div class="nav-group">Open</div>
      <a class="nav-item" href="/chat"><svg class="ic"><use href="#i-chat"/></svg>Chat<svg class="ic ext"><use href="#i-ext"/></svg></a>
      <a class="nav-item" href="/docs"><svg class="ic"><use href="#i-book"/></svg>API Docs &amp; Playground<svg class="ic ext"><use href="#i-ext"/></svg></a>
    </nav>
    <div class="side-foot">
      <div class="status-pill" id="serverPill">
        <span class="dot-live off" id="serverDot"></span>
        <div style="min-width:0">
          <div class="sp-main" id="serverPillMain">Connecting…</div>
          <div class="sp-sub" id="serverPillSub">local gateway</div>
        </div>
      </div>
      <div class="side-foot-row">
        <div class="health" id="sideHealth">Accounts<br><b>—</b></div>
        <button class="icon-btn" onclick="toggleTheme()" title="Switch theme" aria-label="Switch theme"><svg class="ic theme-ic"><use href="#i-sun"/></svg></button>
        <button class="icon-btn" onclick="signOut()" title="Sign out" aria-label="Sign out"><svg class="ic"><use href="#i-logout"/></svg></button>
      </div>
      <div id="sideStatus"></div>
    </div>
  </aside>

  <div class="main">
    <header class="topbar">
      <button class="icon-btn" id="hamburger" onclick="openDrawer()" aria-label="Open navigation"><svg class="ic"><use href="#i-menu"/></svg></button>
      <div class="crumb"><span class="crumb-root">Gemweb2api</span><span class="sep">/</span><b id="crumbPage">Overview</b></div>
      <div class="spacer"></div>
      <div class="base-chip" title="OpenAI-compatible base URL">
        <span class="eyebrow">Base URL</span>
        <span class="mono" id="baseUrlText">/v1</span>
        <button class="icon-btn" onclick="copyBaseUrl(this)" title="Copy base URL" aria-label="Copy base URL"><svg class="ic sm"><use href="#i-copy"/></svg></button>
      </div>
      <a class="btn ghost chat-btn" href="/chat"><svg class="ic sm"><use href="#i-chat"/></svg><span>Open chat</span></a>
    </header>
    <div class="content">

    <!-- ============ overview ============ -->
    <section class="page active" id="page-overview">
      <div class="hero">
        <svg class="hero-spark" viewBox="0 0 24 24" aria-hidden="true"><path fill="url(#gwGrad)" d="M12 2c.7 5.8 4.2 9.3 10 10-5.8.7-9.3 4.2-10 10-.7-5.8-4.2-9.3-10-10C7.8 11.3 11.3 7.8 12 2z"/></svg>
        <div class="eyebrow" id="heroEyebrow">Overview</div>
        <h2 id="heroTitle" style="margin-top:8px">Your Gemini gateway</h2>
        <p class="sub" id="heroSub">One local, OpenAI-compatible endpoint in front of your signed-in Gemini accounts — requests, errors and latency at a glance.</p>
        <div class="hero-meta" id="heroMeta"></div>
      </div>
      <div class="notice" id="updateNotice" style="display:none"></div>
      <div class="notice" id="routingNotice" style="display:none"></div>
      <div class="toolbar">
        <select id="statWindow" onchange="loadOverview()" aria-label="Statistics window">
          <option value="1h">Last hour</option>
          <option value="24h" selected>Last 24 hours</option>
          <option value="7d">Last 7 days</option>
        </select>
        <button class="btn ghost" onclick="loadOverview()"><svg class="ic sm"><use href="#i-refresh"/></svg>Refresh</button>
        <span class="grow"></span>
        <span class="hint-text" id="overviewUpdated" style="margin:0"></span>
      </div>
      <div class="cards" id="statCards"></div>
      <div class="quick">
        <button class="quick-card" onclick="showPage('accounts')">
          <span class="tile-ic"><svg class="ic"><use href="#i-users"/></svg></span>
          <span><span class="q-title">Connect an account</span><div class="q-sub">Capture browser cookies in one click</div></span>
          <svg class="ic sm q-arrow"><use href="#i-arrow"/></svg>
        </button>
        <button class="quick-card" onclick="downloadExtension()">
          <span class="tile-ic violet"><svg class="ic"><use href="#i-puzzle"/></svg></span>
          <span><span class="q-title">Download extension</span><div class="q-sub">Import cookies from Chrome or Edge</div></span>
          <svg class="ic sm q-arrow"><use href="#i-download"/></svg>
        </button>
        <a class="quick-card" href="/chat">
          <span class="tile-ic teal"><svg class="ic"><use href="#i-chat"/></svg></span>
          <span><span class="q-title">Open chat</span><div class="q-sub">Try a model right in the browser</div></span>
          <svg class="ic sm q-arrow"><use href="#i-ext"/></svg>
        </a>
        <a class="quick-card" href="/chat#image">
          <span class="tile-ic violet"><svg class="ic"><use href="#i-image"/></svg></span>
          <span><span class="q-title">Create image</span><div class="q-sub">Nano Banana 3 — generate and edit</div></span>
          <svg class="ic sm q-arrow"><use href="#i-ext"/></svg>
        </a>
        <a class="quick-card" href="/chat#video">
          <span class="tile-ic teal"><svg class="ic"><use href="#i-video"/></svg></span>
          <span><span class="q-title">Create video</span><div class="q-sub">Gemini Omni 1.2 Flash, with audio</div></span>
          <svg class="ic sm q-arrow"><use href="#i-ext"/></svg>
        </a>
        <button class="quick-card" onclick="copyBaseUrl(this)">
          <span class="tile-ic"><svg class="ic"><use href="#i-terminal"/></svg></span>
          <span><span class="q-title">Copy base URL</span><div class="q-sub mono" id="quickBaseUrl">/v1</div></span>
          <svg class="ic sm q-arrow"><use href="#i-copy"/></svg>
        </button>
      </div>
      <div class="card first-req" id="firstRequest" style="display:none;margin-bottom:16px">
        <div class="grid-fr">
          <div>
            <div class="tile-ic" style="width:44px;height:44px;border-radius:14px;margin-bottom:14px"><svg class="ic lg"><use href="#i-zap"/></svg></div>
            <h3 style="font-size:17px">Send your first request</h3>
            <p class="sub" style="margin-top:6px">Nothing has hit the gateway in this window yet. Paste this into PowerShell — swap in an API key from the API Keys page — or just open the chat.</p>
            <div class="form-actions">
              <a class="btn small" href="/chat"><svg class="ic sm"><use href="#i-chat"/></svg>Open chat</a>
              <button class="btn ghost small" onclick="showPage('keys')"><svg class="ic sm"><use href="#i-key"/></svg>Create a key</button>
            </div>
          </div>
          <div class="code-block">
            <div class="code-bar"><span>PowerShell</span><button class="copy-btn" onclick="copyText(document.getElementById('firstRequestCode').textContent,this,'Snippet copied')"><svg class="ic sm"><use href="#i-copy"/></svg>Copy</button></div>
            <pre id="firstRequestCode"></pre>
          </div>
        </div>
      </div>
      <div class="grid-2">
        <div class="card pad0">
          <div class="card-head"><div><h3><span class="tile-ic" style="width:30px;height:30px;border-radius:9px"><svg class="ic sm"><use href="#i-cpu"/></svg></span>Requests by model</h3></div></div>
          <div class="bar-list" id="byModel"></div>
        </div>
        <div class="card pad0">
          <div class="card-head"><div><h3><span class="tile-ic violet" style="width:30px;height:30px;border-radius:9px"><svg class="ic sm"><use href="#i-users"/></svg></span>Requests by account</h3></div></div>
          <div class="bar-list" id="byAccount"></div>
        </div>
      </div>
    </section>

    <!-- ============ accounts ============ -->
    <section class="page" id="page-accounts">
      <div class="page-head">
        <div class="eyebrow">Workspace</div>
        <h2 style="margin-top:7px">Accounts</h2>
        <p class="sub">Each Gemini account has its own cookies. Requests rotate across healthy accounts; failed accounts cool down automatically. Cookies are stored locally and never shown in full.</p>
      </div>
      <div class="notice" id="accountNotice" style="display:none"></div>
      <div class="stack">
        <div class="card connect">
          <div class="connect-grid">
            <div>
              <div class="section-title" style="margin-bottom:4px">
                <span class="tile-ic" style="width:42px;height:42px;border-radius:13px"><svg class="ic lg"><use href="#i-cookie"/></svg></span>
                <div><h3 style="font-size:17px">Connect a Gemini account</h3>
                <p class="sub">No copy-paste, no DevTools.</p></div>
              </div>
              <p class="sub">Capture reads the signed-in Chrome / Edge / Brave profile on this machine. It only works when the server runs on the same computer as your browser, and the browser must be signed in to Google. On another machine, use the extension instead.</p>
              <div class="steps">
                <span class="step"><b>1</b>Sign in to gemini.google.com</span>
                <span class="step"><b>2</b>Capture cookies</span>
                <span class="step"><b>3</b>Send requests</span>
              </div>
            </div>
            <div class="connect-actions">
              <button class="btn" id="captureBtn" onclick="captureCookies()"><svg class="ic sm"><use href="#i-zap"/></svg>Capture cookies automatically</button>
              <button class="btn ghost" onclick="downloadExtension()"><svg class="ic sm"><use href="#i-download"/></svg>Download extension</button>
            </div>
          </div>
        </div>

        <div class="card" id="sameBrowserGuide">
          <div class="section-title" style="margin-bottom:4px">
            <span class="tile-ic teal"><svg class="ic"><use href="#i-users"/></svg></span>
            <div><h3>Add another account from the same browser</h3>
            <p class="sub" style="font-size:12.5px">Six Google accounts in one Brave/Chrome profile is fine — no fresh profiles, no signing out.</p></div>
          </div>
          <p class="sub">Google shares one cookie stack across every account signed in to a profile; the <span class="mono">/u/N/</span> index (auth user) is what tells them apart, and the gateway stores each index as its own account with its own plan. <b>1.</b> Open Gemini and switch to the account you want (top-right avatar — the URL becomes <span class="mono">/u/5/</span> etc.), or use a quick link below. <b>2.</b> Click the extension — it shows which account index the tab is. <b>3.</b> Label it and Import. Repeat per account. Re-importing any one of them later refreshes the shared cookies for all of them.</p>
          <div style="display:flex;flex-wrap:wrap;gap:7px;margin-top:10px"><a class="btn ghost small" href="https://gemini.google.com/u/0/app" target="_blank" rel="noopener">/u/0/</a><a class="btn ghost small" href="https://gemini.google.com/u/1/app" target="_blank" rel="noopener">/u/1/</a><a class="btn ghost small" href="https://gemini.google.com/u/2/app" target="_blank" rel="noopener">/u/2/</a><a class="btn ghost small" href="https://gemini.google.com/u/3/app" target="_blank" rel="noopener">/u/3/</a><a class="btn ghost small" href="https://gemini.google.com/u/4/app" target="_blank" rel="noopener">/u/4/</a><a class="btn ghost small" href="https://gemini.google.com/u/5/app" target="_blank" rel="noopener">/u/5/</a><a class="btn ghost small" href="https://gemini.google.com/u/6/app" target="_blank" rel="noopener">/u/6/</a><a class="btn ghost small" href="https://gemini.google.com/u/7/app" target="_blank" rel="noopener">/u/7/</a><a class="btn ghost small" href="https://gemini.google.com/u/8/app" target="_blank" rel="noopener">/u/8/</a><a class="btn ghost small" href="https://gemini.google.com/u/9/app" target="_blank" rel="noopener">/u/9/</a></div>
          <p class="sub" style="font-size:12.5px;margin-top:10px">/u/0/ is the default (first) account. An index you are not signed in to just bounces to sign-in — nothing breaks. Same-browser accounts share one Google session, so keep concurrency sensible: the per-account limit still applies to each index, but Google sees one browser.</p>
        </div>

        <div>
          <div class="toolbar" style="margin-bottom:11px">
            <h3>Account pool</h3>
            <span class="badge grey" id="accountPoolBadge" style="display:none"></span>
            <span class="grow"></span>
            <button class="btn ghost small" onclick="loadAccounts()"><svg class="ic sm"><use href="#i-refresh"/></svg>Refresh</button>
          </div>
          <div class="account-list" id="accountRows"></div>
        </div>

        <details class="fold" id="addAccountFold">
          <summary>
            <span class="tile-ic"><svg class="ic"><use href="#i-plus"/></svg></span>
            <span><h3>Add account manually</h3><p class="sub" style="font-size:12.5px">Paste a cookie string, or point at a cookie file on the server.</p></span>
            <svg class="ic chev"><use href="#i-chev"/></svg>
          </summary>
          <div class="fold-body">
            <div class="form-row" style="margin-top:14px">
              <div><label>Label</label><input id="accLabel" placeholder="e.g. Personal"></div>
              <div><label>Auth user index (optional)</label><input id="accAuthUser" placeholder="0, 1, 2…"></div>
            </div>
            <label>Cookie string (SAPISID=…; __Secure-1PSID=… — modern Google sessions are fine; old SID/HSID/APISID are optional)</label>
            <textarea id="accCookie" rows="3" class="mono" placeholder="Paste the gemini.google.com cookie string here" spellcheck="false"></textarea>
            <label>…or cookie file path on the server (optional)</label>
            <input id="accCookieFile" class="mono" placeholder="C:\Users\you\gemweb2api\cookie.txt" spellcheck="false">
            <div class="form-actions">
              <button class="btn" onclick="addAccount()"><svg class="ic sm"><use href="#i-plus"/></svg>Add account</button>
              <span class="hint-text" style="margin:0">Stored locally with restricted permissions; only a masked preview is ever shown.</span>
            </div>
          </div>
        </details>

        <details class="fold">
          <summary>
            <span class="tile-ic violet"><svg class="ic"><use href="#i-upload"/></svg></span>
            <span><h3>Bulk import</h3><p class="sub" style="font-size:12.5px">Several accounts at once, one per line.</p></span>
            <svg class="ic chev"><use href="#i-chev"/></svg>
          </summary>
          <div class="fold-body">
            <p class="sub">One account per line: <span class="mono">label | SAPISID=…; __Secure-1PSID=…; SSID=…</span> — the label (and the " | ") is optional.</p>
            <textarea id="bulkImport" rows="5" class="mono" placeholder="Personal | SAPISID=…; __Secure-1PSID=…; …&#10;SAPISID=…; __Secure-1PSID=…; …" spellcheck="false" style="margin-top:12px"></textarea>
            <div class="form-actions"><button class="btn" onclick="bulkImport()"><svg class="ic sm"><use href="#i-upload"/></svg>Import accounts</button></div>
          </div>
        </details>
      </div>
    </section>

    <!-- ============ skills ============ -->
    <section class="page" id="page-skills">
      <div class="page-head">
        <div class="page-head-row">
          <div>
            <div class="eyebrow">Workspace</div>
            <h2 style="margin-top:7px">Skills</h2>
            <p class="sub">Skills are extra function tools the model can call. Built-ins: <span class="mono">web-fetch</span> (fetch a public URL) and <span class="mono">delegate</span> (run subtasks as parallel subagents). Add your own by dropping a folder with a <span class="mono">SKILL.md</span> into the server's <span class="mono">skills/</span> directory, then Reload. A chat request opts out with <span class="mono">{"skills": false}</span>.</p>
          </div>
          <button class="btn ghost" onclick="reloadSkills()"><svg class="ic sm"><use href="#i-refresh"/></svg>Reload skills</button>
        </div>
      </div>
      <div class="stack">
        <div class="skill-grid" id="skillRows"></div>
        <div class="card" id="skillEditorCard">
          <div class="section-title">
            <span class="tile-ic violet"><svg class="ic"><use href="#i-edit"/></svg></span>
            <div><h3>View / edit skill</h3>
            <p class="sub">Instructions only — skill code is never executed.</p></div>
          </div>
          <p class="sub" style="font-size:13px">Editing a built-in (web-fetch, delegate) changes its description and instructions; its execution stays in the server. Skills travel in the secret-free settings export on the Config page.</p>
          <div class="form-row" style="margin-top:6px;align-items:end">
            <div><label>Skill name (slug, e.g. my-skill)</label><input id="skillEditorName" class="mono" placeholder="my-skill" spellcheck="false"></div>
            <div><label>&nbsp;</label><button class="btn ghost" onclick="newSkill()"><svg class="ic sm"><use href="#i-plus"/></svg>New skill template</button></div>
          </div>
          <label>SKILL.md</label>
          <textarea id="skillEditorContent" rows="12" class="mono" placeholder="Pick View / Edit above, or start a new skill." spellcheck="false"></textarea>
          <div class="form-actions">
            <button class="btn" onclick="saveSkill()"><svg class="ic sm"><use href="#i-check"/></svg>Save skill</button>
            <span class="sub" id="skillNotice" style="font-size:13px"></span>
          </div>
        </div>
      </div>
    </section>

    <!-- ============ api keys ============ -->
    <section class="page" id="page-keys">
      <div class="page-head">
        <div class="eyebrow">Workspace</div>
        <h2 style="margin-top:7px">API Keys</h2>
        <p class="sub">Keys are shown once when created — only a hash is stored. Use them as <span class="mono">Authorization: Bearer &lt;key&gt;</span> for /v1/*.</p>
      </div>
      <div id="keyNotice" style="display:none"></div>
      <div class="stack">
        <div class="card pad0">
          <div class="card-head">
            <div><h3><span class="tile-ic" style="width:30px;height:30px;border-radius:9px"><svg class="ic sm"><use href="#i-key"/></svg></span>Your keys</h3>
            <p class="sub">Config and admin keys are never limited and are not listed here.</p></div>
            <button class="btn ghost small" onclick="loadKeys()"><svg class="ic sm"><use href="#i-refresh"/></svg>Refresh</button>
          </div>
          <div class="table-wrap">
            <table><thead><tr><th>Name</th><th>Key</th><th>Requests</th><th>Last used</th><th>Controls</th><th>Status</th><th style="text-align:right">Actions</th></tr></thead><tbody id="keyRows"></tbody></table>
          </div>
        </div>

        <div class="card" id="keyFormCard">
          <div class="section-title">
            <span class="tile-ic"><svg class="ic"><use href="#i-plus"/></svg></span>
            <div><h3 id="keyFormTitle">Create key</h3>
            <p class="sub">Optional controls for dashboard keys — leave a field empty for no limit.</p></div>
          </div>
          <p class="sub" style="font-size:13px">Model allowlist is comma-separated; empty means every model.</p>
          <div class="form-row" style="margin-top:6px">
            <div><label>Name</label><input id="keyName" placeholder="e.g. cherry-studio"></div>
            <div><label>Allowed models (comma-separated, empty = all)</label><input id="keyModels" class="mono" placeholder="gemini-4-neon, gemini-3.8-flash" spellcheck="false"></div>
            <div><label>Requests per minute</label><input id="keyRpm" type="number" min="1" placeholder="unlimited"></div>
            <div><label>Daily request budget</label><input id="keyDaily" type="number" min="1" placeholder="unlimited"></div>
            <div><label>Expires at</label><input id="keyExpires" type="datetime-local"></div>
            <div><label>Enabled</label><select id="keyEnabled"><option value="true">Enabled</option><option value="false">Disabled</option></select></div>
          </div>
          <div class="form-actions">
            <button class="btn" id="keySaveBtn" onclick="createKey()">Create key</button>
            <button class="btn ghost" id="keyCancelBtn" style="display:none" onclick="cancelKeyEdit()">Cancel edit</button>
          </div>
        </div>

        <div class="card security">
          <div class="section-title">
            <span class="tile-ic"><svg class="ic"><use href="#i-shield"/></svg></span>
            <div><h3>Change admin key</h3>
            <p class="sub">Security — the key that unlocks this dashboard and /admin/*.</p></div>
          </div>
          <p class="sub" style="font-size:13px">Takes effect immediately and is saved so it survives restarts (config file when one is in use, otherwise the server's admin key file). You will be asked to log in again with the new key.</p>
          <div class="form-row" style="margin-top:6px">
            <div><label>New admin key</label>
              <div class="key-field">
                <input id="newAdminKey" type="password" placeholder="Enter a new admin key" autocomplete="off" spellcheck="false">
                <button class="icon-btn" type="button" onclick="toggleFieldVisibility('newAdminKey',this)" title="Show or hide" aria-label="Show or hide the new admin key"><svg class="ic"><use href="#i-eye"/></svg></button>
              </div>
            </div>
          </div>
          <div class="form-actions"><button class="btn ghost" onclick="changeAdminKey()"><svg class="ic sm"><use href="#i-key"/></svg>Change admin key</button></div>
        </div>
      </div>
    </section>

    <!-- ============ models ============ -->
    <section class="page" id="page-models">
      <div class="page-head">
        <div class="eyebrow">Workspace</div>
        <h2 style="margin-top:7px">Models</h2>
        <p class="sub">Chat with the full context window, images from Nano Banana, and video from Gemini Omni — one key, one base URL. Prompts are never truncated; oversize prompts fail with a clear error.</p>
      </div>
      <div class="card" style="padding:14px 16px;margin-bottom:16px;display:flex;align-items:center;gap:13px;flex-wrap:wrap">
        <span class="tile-ic teal"><svg class="ic"><use href="#i-terminal"/></svg></span>
        <div style="flex:1;min-width:180px">
          <div class="eyebrow">OpenAI-compatible base URL</div>
          <div class="mono" id="modelsBaseUrl" style="font-size:13.5px;margin-top:3px">/v1</div>
        </div>
        <button class="btn ghost small" onclick="copyBaseUrl(this)"><svg class="ic sm"><use href="#i-copy"/></svg>Copy base URL</button>
        <a class="btn ghost small" href="/docs"><svg class="ic sm"><use href="#i-book"/></svg>API docs</a>
      </div>
      <div class="toolbar">
        <div class="search-wrap">
          <svg class="ic sm"><use href="#i-search"/></svg>
          <input id="modelSearch" placeholder="Search models — neon, flash, image…" oninput="renderModels()" spellcheck="false">
        </div>
        <span class="badge grey" id="modelCountBadge" style="display:none"></span>
        <span class="grow"></span>
        <button class="btn ghost small" onclick="loadModels()"><svg class="ic sm"><use href="#i-refresh"/></svg>Refresh</button>
      </div>
      <div class="toolbar" style="margin-bottom:20px">
        <div class="tabs" id="modelTabs" role="tablist" aria-label="Model kind">
          <button class="tab active" data-kind="all" onclick="setModelKind('all')">All<span class="nav-count" id="tabCountAll"></span></button>
          <button class="tab" data-kind="chat" onclick="setModelKind('chat')"><svg class="ic sm"><use href="#i-chat"/></svg>Chat<span class="nav-count" id="tabCountChat"></span></button>
          <button class="tab" data-kind="image" onclick="setModelKind('image')"><svg class="ic sm"><use href="#i-image"/></svg>Image<span class="nav-count" id="tabCountImage"></span></button>
          <button class="tab" data-kind="video" onclick="setModelKind('video')"><svg class="ic sm"><use href="#i-video"/></svg>Video<span class="nav-count" id="tabCountVideo"></span></button>
        </div>
        <span class="grow"></span>
        <a class="btn ghost small" href="/chat#image"><svg class="ic sm"><use href="#i-image"/></svg>Create image</a>
        <a class="btn ghost small" href="/chat#video"><svg class="ic sm"><use href="#i-video"/></svg>Create video</a>
      </div>
      <div id="modelRows"></div>
      <div class="card honest-note">
        <span class="tile-ic amber"><svg class="ic"><use href="#i-info"/></svg></span>
        <div>
          <h3 style="margin-bottom:5px">What actually runs, honestly</h3>
          <p><b>Nano Banana 3</b> needs a signed-in Gemini account in the pool, and image limits, resolutions and counts vary by Google plan. <b>Gemini Omni video</b> needs a paid Google AI plan in the Gemini app. The <b>Veo 3.1</b> tiers live in Flow and the Gemini API and may not be reachable through Gemini Web cookies at all — if so, the gateway returns a clear error naming that, never a fabricated video. Live generation depends on your account and plan, so your own machine is the real test.</p>
        </div>
      </div>
    </section>

    <!-- ============ request log ============ -->
    <section class="page" id="page-logs">
      <div class="page-head">
        <div class="eyebrow">Observe</div>
        <h2 style="margin-top:7px">Request Log</h2>
        <p class="sub">Every /v1/* and /v1beta/* request, newest first.</p>
      </div>
      <div class="toolbar">
        <select id="logStatus" onchange="loadLogs()" aria-label="Filter by status">
          <option value="">All statuses</option><option value="2xx">2xx — success</option><option value="4xx">4xx — client error</option><option value="5xx">5xx — server error</option>
        </select>
        <div class="search-wrap">
          <svg class="ic sm"><use href="#i-search"/></svg>
          <input id="logPath" placeholder="Filter path…  e.g. chat/completions" oninput="loadLogs()" spellcheck="false">
        </div>
        <span class="grow"></span>
        <span class="hint-text" id="logCount" style="margin:0"></span>
        <button class="btn ghost small" onclick="loadLogs()"><svg class="ic sm"><use href="#i-refresh"/></svg>Refresh</button>
      </div>
      <div class="card pad0">
        <div class="table-wrap">
          <table><thead><tr><th>Time</th><th>Method</th><th>Path</th><th>Model</th><th>Account</th><th>Status</th><th style="text-align:right">Latency</th></tr></thead><tbody id="logRows"></tbody></table>
        </div>
      </div>
    </section>

    <!-- ============ diagnostics ============ -->
    <section class="page" id="page-diagnostics">
      <div class="page-head">
        <div class="eyebrow">Observe</div>
        <h2 style="margin-top:7px">Diagnostics</h2>
        <p class="sub">The same redacted report as <span class="mono">py -m gemini_web2api_extended doctor</span> — counts and booleans only, no cookies or key values, and browser cookie databases are never opened.</p>
      </div>
      <div class="toolbar">
        <button class="btn" id="diagRunBtn" onclick="loadDiagnostics()"><svg class="ic sm"><use href="#i-pulse"/></svg>Run diagnostics</button>
        <label class="check-line"><input type="checkbox" id="diagNetwork" checked> probe gemini.google.com</label>
      </div>
      <div class="notice warn" id="diagWarnings" style="display:none"></div>
      <div class="stack">
        <div class="card pad0" id="diagCard">
          <div class="diag-summary" id="diagSummary">
            <span class="tile-ic"><svg class="ic"><use href="#i-pulse"/></svg></span>
            <div><h3>Health checks</h3><p class="sub" style="font-size:12.5px">Config, storage, port, accounts, browsers and reachability.</p></div>
          </div>
          <div id="diagChecks"><div class="empty"><div class="empty-ic"><svg class="ic lg"><use href="#i-pulse"/></svg></div><h3>Not run yet</h3><p>Run diagnostics to check the whole setup in one pass.</p></div></div>
        </div>
        <details class="fold">
          <summary>
            <span class="tile-ic"><svg class="ic"><use href="#i-terminal"/></svg></span>
            <span><h3>Raw report</h3><p class="sub" style="font-size:12.5px">The exact redacted JSON — safe to paste into a bug report.</p></span>
            <svg class="ic chev"><use href="#i-chev"/></svg>
          </summary>
          <div class="fold-body">
            <div class="form-actions" style="margin:14px 0 12px">
              <button class="btn ghost small" onclick="copyText(document.getElementById('diagView').textContent,this,'Report copied')"><svg class="ic sm"><use href="#i-copy"/></svg>Copy JSON</button>
            </div>
            <pre class="log" id="diagView">Not run yet.</pre>
          </div>
        </details>
      </div>
    </section>

    <!-- ============ audit ============ -->
    <section class="page" id="page-audit">
      <div class="page-head">
        <div class="page-head-row">
          <div>
            <div class="eyebrow">Observe</div>
            <h2 style="margin-top:7px">Audit Log</h2>
            <p class="sub">Admin changes (accounts, keys, config field names, skills, imports), newest first. Values of secrets are never recorded.</p>
          </div>
          <button class="btn ghost" onclick="loadAudit()"><svg class="ic sm"><use href="#i-refresh"/></svg>Refresh</button>
        </div>
      </div>
      <div class="card pad0">
        <div class="table-wrap">
          <table><thead><tr><th>Time</th><th>Event</th><th>Detail</th></tr></thead><tbody id="auditRows"></tbody></table>
        </div>
      </div>
    </section>

    <!-- ============ config ============ -->
    <section class="page" id="page-config">
      <div class="page-head">
        <div class="eyebrow">System</div>
        <h2 style="margin-top:7px">Config</h2>
        <p class="sub">Runtime settings. Changes apply to new requests; restart to change host/port.</p>
      </div>
      <div class="stack">
        <div class="grid-2">
          <div class="card">
            <div class="section-title">
              <span class="tile-ic"><svg class="ic"><use href="#i-cpu"/></svg></span>
              <div><h3>General</h3><p class="sub">Defaults for requests that don't say otherwise.</p></div>
            </div>
            <label>Default model</label><input id="cfgDefaultModel" class="mono" spellcheck="false" placeholder="gemini-4-neon">
            <label>Temporary chats (don't save to account history)</label>
            <select id="cfgTemp"><option value="false">Off — normal chats</option><option value="true">On — temporary chats</option></select>
            <label>Check GitHub for a newer release (never auto-updates)</label>
            <select id="cfgUpdateCheck"><option value="false">Off</option><option value="true">On — notify only</option></select>
          </div>
          <div class="card">
            <div class="section-title">
              <span class="tile-ic violet"><svg class="ic"><use href="#i-route"/></svg></span>
              <div><h3>Account routing</h3><p class="sub">How requests spread across the pool.</p></div>
            </div>
            <label>Load-balancing strategy</label>
            <select id="cfgStrategy">
              <option value="round_robin">round_robin — take turns</option>
              <option value="lru">lru — least recently used</option>
              <option value="affinity">affinity (same key+user → same account)</option>
            </select>
            <div class="form-row">
              <div><label>Max concurrent per account (0 = unlimited)</label><input id="cfgConcurrency" type="number" min="0"></div>
              <div><label>Seconds to wait for a free account before 503</label><input id="cfgQueueTimeout" type="number" min="0"></div>
            </div>
            <p class="hint-text">Affinity keeps a conversation on one Google account, which usually means steadier context and fewer surprises.</p>
          </div>
        </div>
        <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
          <button class="btn" onclick="saveConfig()"><svg class="ic sm"><use href="#i-check"/></svg>Save config</button>
          <span class="hint-text" style="margin:0">Applies to new requests straight away — no restart needed for these fields.</span>
        </div>

        <div class="card">
          <div class="section-title">
            <span class="tile-ic teal"><svg class="ic"><use href="#i-terminal"/></svg></span>
            <div style="flex:1"><h3>Effective config</h3><p class="sub">Read-only, secrets redacted by the server.</p></div>
            <button class="btn ghost small" onclick="copyText(document.getElementById('configView').textContent,this,'Config copied')"><svg class="ic sm"><use href="#i-copy"/></svg>Copy JSON</button>
          </div>
          <pre class="log" id="configView">{}</pre>
          <p class="hint-text" style="margin-top:12px">Prometheus metrics: <span class="mono">GET /admin/metrics</span> with the admin key. OpenAPI: <a href="/openapi.json">/openapi.json</a>.</p>
        </div>

        <div class="card">
          <div class="section-title">
            <span class="tile-ic"><svg class="ic"><use href="#i-shield"/></svg></span>
            <div><h3>Settings export / import</h3><p class="sub">Move a setup between machines — without any secrets.</p></div>
          </div>
          <p class="sub" style="font-size:13px">Safe config, SKILL.md skills and presets only — never cookies, accounts, API keys, the admin key, or logs. There is deliberately no secret backup. IP allowlist / CORS origins are settings, so check them before importing someone else's bundle.</p>
          <div class="toolbar" style="margin:16px 0 0">
            <button class="btn ghost" onclick="exportSettings()"><svg class="ic sm"><use href="#i-download"/></svg>Export settings (JSON)</button>
            <input type="file" id="settingsFile" accept=".json,application/json" style="width:auto;flex:1;min-width:190px">
            <button class="btn" onclick="importSettings()"><svg class="ic sm"><use href="#i-upload"/></svg>Import settings</button>
          </div>
          <p class="sub" id="settingsNotice" style="margin-top:12px;font-size:13px"></p>
        </div>
      </div>
    </section>
    </div>
  </div>
</div>

<div id="toasts" aria-live="polite"></div>
<div class="modal-back" id="confirmBack" role="dialog" aria-modal="true" aria-labelledby="confirmTitle">
  <div class="modal">
    <span class="tile-ic red"><svg class="ic lg"><use href="#i-alert"/></svg></span>
    <h3 id="confirmTitle">Are you sure?</h3>
    <p class="sub" id="confirmBody"></p>
    <div class="modal-actions">
      <button class="btn ghost" id="confirmCancel">Cancel</button>
      <button class="btn danger-solid" id="confirmOk">Delete</button>
    </div>
  </div>
</div>

<script>
let ADMIN_KEY = localStorage.getItem('gw2a_admin_key') || '';
let STATUS = null, ACCOUNTS = [], MODELS_LIST = [], SKILLS_LIST = [];
const PAGE_TITLES = {overview:'Overview', accounts:'Accounts', keys:'API Keys', models:'Models',
  skills:'Skills', logs:'Request Log', diagnostics:'Diagnostics', audit:'Audit Log', config:'Config'};

function headers(){ return {'Authorization':'Bearer '+ADMIN_KEY,'Content-Type':'application/json'}; }
async function api(path, opts){
  const res = await fetch(path, Object.assign({headers: headers()}, opts||{}));
  if(res.status===401){ localStorage.removeItem('gw2a_admin_key'); showLogin('Admin key rejected — try again.'); throw new Error('unauthorized'); }
  return res.json();
}
function esc(s){ return String(s==null?'':s).replace(/[&<>"]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function icon(name, cls){ return '<svg class="ic'+(cls?' '+cls:'')+'" aria-hidden="true"><use href="#i-'+name+'"/></svg>'; }
function baseUrl(){ return location.origin + '/v1'; }
function num(n){ return Number(n||0).toLocaleString(); }
function fmtCompact(n){
  n = Number(n||0); if(!n) return '—';
  if(n >= 1000000){ const v = n/1000000; return (Math.round(v*100)/100).toString().replace(/\.0+$/,'') + 'M'; }
  if(n >= 1000){ const v = n/1000; return (Math.round(v*10)/10).toString().replace(/\.0$/,'') + 'K'; }
  return String(n);
}
function fmtTime(ts){ if(!ts) return '—'; return new Date(ts*1000).toLocaleString(); }
function fmtAgo(ts){
  if(!ts) return 'never';
  const s = Math.max(0, Date.now()/1000 - ts);
  if(s < 60) return 'just now';
  if(s < 3600) return Math.floor(s/60) + ' min ago';
  if(s < 86400) return Math.floor(s/3600) + ' h ago';
  if(s < 604800) return Math.floor(s/86400) + ' d ago';
  return new Date(ts*1000).toLocaleDateString();
}
function fmtUptime(s){
  s = Number(s||0);
  if(s < 3600) return Math.max(1, Math.floor(s/60)) + ' min';
  if(s < 86400) return (Math.floor(s/3600)) + ' h ' + Math.floor((s%3600)/60) + ' min';
  return Math.floor(s/86400) + ' d ' + Math.floor((s%86400)/3600) + ' h';
}
function badge(status){
  const map={active:'green',cooldown:'amber',disabled:'grey',error:'red',revoked:'red',expired:'amber'};
  return '<span class="badge '+(map[status]||'grey')+'"><span class="dot"></span>'+esc(status)+'</span>';
}
function skeletons(n, lines){
  let out = '';
  for(let i=0;i<n;i++){
    out += '<div class="skel">';
    for(let j=0;j<(lines||3);j++) out += '<div class="line" style="width:'+[46,78,62,88][j%4]+'%"></div>';
    out += '</div>';
  }
  return out;
}
function emptyState(ic, title, body, action){
  return '<div class="empty"><div class="empty-ic">'+icon(ic,'lg')+'</div><h3>'+esc(title)+'</h3><p>'+esc(body)+'</p>'+(action||'')+'</div>';
}

/* ---------- theme ---------- */
function applyThemeIcons(){
  const light = document.documentElement.getAttribute('data-theme') === 'light';
  document.querySelectorAll('.theme-ic use').forEach(u=>u.setAttribute('href', light ? '#i-moon' : '#i-sun'));
}
function toggleTheme(){
  const next = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', next);
  try{ localStorage.setItem('gw2a_theme', next); }catch(e){}
  applyThemeIcons();
}

/* ---------- toasts, copy, confirm ---------- */
function toast(title, body, kind){
  const kinds = {ok:['pass','check'], err:['fail','x'], warn:['warn','alert'], info:['info','info']};
  const k = kinds[kind||'ok'] || kinds.ok;
  const el = document.createElement('div');
  el.className = 'toast';
  el.innerHTML = '<span class="check-ic '+k[0]+'">'+icon(k[1])+'</span><div style="min-width:0"><b>'+esc(title)+'</b>'
    + (body ? '<span>'+esc(body)+'</span>' : '') + '</div>';
  document.getElementById('toasts').appendChild(el);
  setTimeout(()=>{ el.classList.add('out'); setTimeout(()=>el.remove(), 230); }, kind==='err' ? 5200 : 3400);
}
async function copyText(text, btn, label){
  try{
    if(navigator.clipboard && window.isSecureContext !== false) await navigator.clipboard.writeText(text);
    else{
      const ta = document.createElement('textarea');
      ta.value = text; ta.style.position='fixed'; ta.style.opacity='0';
      document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove();
    }
    toast(label || 'Copied to clipboard', String(text).length <= 64 ? text : '');
    if(btn){
      const old = btn.innerHTML;
      if(btn.classList.contains('icon-btn') || btn.classList.contains('copy-btn')){
        btn.innerHTML = icon('check','sm') + (btn.classList.contains('copy-btn') ? 'Copied' : '');
        setTimeout(()=>{ btn.innerHTML = old; }, 1600);
      }
    }
  }catch(e){ toast('Copy failed', 'Select the text and copy it manually.', 'err'); }
}
function copyBaseUrl(btn){ copyText(baseUrl(), btn, 'Base URL copied'); }
let _confirmResolve = null;
function confirmAction(title, body, okLabel){
  return new Promise(resolve=>{
    _confirmResolve = resolve;
    document.getElementById('confirmTitle').textContent = title;
    document.getElementById('confirmBody').textContent = body;
    document.getElementById('confirmOk').textContent = okLabel || 'Delete';
    document.getElementById('confirmBack').classList.add('show');
    document.getElementById('confirmCancel').focus();
  });
}
function closeConfirm(value){
  document.getElementById('confirmBack').classList.remove('show');
  if(_confirmResolve){ const r = _confirmResolve; _confirmResolve = null; r(value); }
}
document.getElementById('confirmOk').addEventListener('click', ()=>closeConfirm(true));
document.getElementById('confirmCancel').addEventListener('click', ()=>closeConfirm(false));
document.getElementById('confirmBack').addEventListener('click', e=>{ if(e.target.id==='confirmBack') closeConfirm(false); });
document.addEventListener('keydown', e=>{
  if(e.key === 'Escape'){ closeConfirm(false); closeDrawer(); }
  if(e.key === 'Enter' && document.activeElement && document.activeElement.id === 'adminKeyInput') doLogin();
});

/* Delegated actions for server-rendered rows: ids and names travel in
   escaped data attributes, never interpolated into inline JS. */
document.addEventListener('click', e=>{
  const t = e.target.closest('[data-act]'); if(!t) return;
  const id = t.dataset.id || '', act = t.dataset.act;
  if(act==='copy') copyText(t.dataset.copy || '', t, t.dataset.label || 'Copied to clipboard');
  else if(act==='renew-account') renewAccount(id);
  else if(act==='toggle-account') toggleAccount(id, t.dataset.val === 'true');
  else if(act==='delete-account') deleteAccount(id, t.dataset.name);
  else if(act==='edit-key') editKey(id);
  else if(act==='revoke-key') revokeKey(id, t.dataset.val === 'true');
  else if(act==='delete-key') deleteKey(id, t.dataset.name);
  else if(act==='view-skill') viewSkill(id);
  else if(act==='toggle-skill') toggleSkill(id, t.dataset.val === 'true');
  else if(act==='goto') showPage(id);
  else if(act==='copy-example'){ const m = MODELS_LIST.find(x=>x.id===id); if(m) copyText(modelExample(m), t, 'Example request copied'); }
});

document.addEventListener('change', e=>{
  const t = e.target.closest('[data-plan-for]'); if(!t) return;
  setPlanOverride(t.dataset.planFor, t.value, t);
});

/* ---------- shell ---------- */
function openDrawer(){
  document.getElementById('sidebar').classList.add('open');
  document.getElementById('drawerBackdrop').classList.add('show');
}
function closeDrawer(){
  document.getElementById('sidebar').classList.remove('open');
  document.getElementById('drawerBackdrop').classList.remove('show');
}
function showLogin(msg){
  document.getElementById('app').style.display='none';
  const login = document.getElementById('login');
  login.style.display='flex';
  const err = document.getElementById('loginError');
  if(msg){ err.innerHTML = icon('alert','sm') + '<span>'+esc(msg)+'</span>'; err.classList.add('show'); }
  else { err.classList.remove('show'); err.textContent=''; }
  setTimeout(()=>{ const i=document.getElementById('adminKeyInput'); if(i) i.focus(); }, 40);
}
function showApp(){
  document.getElementById('login').style.display='none';
  document.getElementById('app').style.display='block';
  ['baseUrlText','quickBaseUrl','modelsBaseUrl'].forEach(id=>{ const el=document.getElementById(id); if(el) el.textContent = baseUrl(); });
  document.getElementById('statCards').innerHTML = skeletons(6, 3);
  loadOverview(); loadAccounts(); loadSkills(); loadKeys(); loadModels(); loadLogs(); loadConfig(); loadStatus();
}
function signOut(){
  localStorage.removeItem('gw2a_admin_key');
  ADMIN_KEY = '';
  document.getElementById('adminKeyInput').value = '';
  showLogin();
  toast('Signed out', 'The admin key was removed from this browser.', 'info');
}
function toggleFieldVisibility(id, btn){
  const input = document.getElementById(id);
  const show = input.type === 'password';
  input.type = show ? 'text' : 'password';
  if(btn) btn.innerHTML = icon(show ? 'eyeoff' : 'eye');
  input.focus();
}
function toggleKeyVisibility(){ toggleFieldVisibility('adminKeyInput', document.getElementById('loginEye')); }
async function doLogin(){
  ADMIN_KEY = document.getElementById('adminKeyInput').value.trim();
  if(!ADMIN_KEY){ showLogin('Enter the admin key first — it is printed in the server terminal.'); return; }
  try{ await api('/admin/status'); localStorage.setItem('gw2a_admin_key', ADMIN_KEY); showApp(); }
  catch(e){ /* login error shown by api() */ }
}
function showPage(name){
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('active'));
  document.getElementById('page-'+name).classList.add('active');
  document.querySelectorAll('.sidebar .nav-item[data-page]').forEach(b=>b.classList.toggle('active', b.dataset.page===name));
  document.getElementById('crumbPage').textContent = PAGE_TITLES[name] || name;
  closeDrawer();
  window.scrollTo({top:0});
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
async function loadStatus(){
  try{
    const s = await api('/admin/status');
    STATUS = s;
    document.getElementById('sideStatus').textContent = 'v'+s.version+' · '+s.accounts+' account(s) · default '+s.default_model;
    document.getElementById('serverDot').className = 'dot-live' + (s.accounts && !s.healthy_accounts ? ' warn' : '');
    document.getElementById('serverPillMain').textContent = 'Gateway online';
    document.getElementById('serverPillSub').textContent = 'v'+s.version+' · '+location.host+' · up '+fmtUptime(s.uptime_sec);
    document.getElementById('sideHealth').innerHTML = 'Accounts healthy<br><b>'
      + esc(s.healthy_accounts)+'/'+esc(s.accounts)+'</b>'
      + (s.active_requests ? ' · '+esc(s.active_requests)+' in flight' : '');
    const nav = document.getElementById('navAccountCount');
    nav.style.display = s.accounts ? '' : 'none'; nav.textContent = s.accounts;
    return s;
  }catch(e){
    document.getElementById('serverDot').className = 'dot-live bad';
    document.getElementById('serverPillMain').textContent = 'Gateway unreachable';
    return null;
  }
}

/* ---------- overview ---------- */
function card(label, value, hint, ic, tone){
  return '<div class="stat"><div class="stat-top"><div class="label">'+esc(label)+'</div>'
    + (ic ? '<span class="tile-ic '+(tone||'')+'">'+icon(ic)+'</span>' : '') + '</div>'
    + '<div class="value">'+value+'</div><div class="hint">'+hint+'</div></div>';
}
function barRows(rows, nameOf, emptyTitle){
  if(!rows || !rows.length)
    return '<div class="empty" style="padding:26px 10px"><div class="empty-ic">'+icon('activity','lg')+'</div>'
      + '<h3>'+esc(emptyTitle)+'</h3><p>Requests will appear here as soon as the gateway serves one.</p></div>';
  const max = Math.max.apply(null, rows.map(r=>r.requests||0).concat([1]));
  const total = rows.reduce((a,r)=>a+(r.requests||0), 0) || 1;
  return rows.map(r=>{
    const name = nameOf(r);
    return '<div class="bar-row"><div class="bar-top"><span class="bar-name mono" title="'+esc(name)+'">'+esc(name)+'</span>'
      + '<span class="bar-num"><b>'+num(r.requests)+'</b> · '+Math.round((r.requests||0)/total*100)+'%</span></div>'
      + '<div class="bar-track"><div class="bar-fill" style="width:'+Math.max(2, Math.round((r.requests||0)/max*100))+'%"></div></div></div>';
  }).join('');
}
function firstRequestSnippet(model){
  return '$body = @{\n'
    + '  model    = "' + model + '"\n'
    + '  messages = @(@{ role = "user"; content = "Hello from PowerShell" })\n'
    + '} | ConvertTo-Json -Depth 5\n\n'
    + 'Invoke-RestMethod -Method Post `\n'
    + '  -Uri "' + baseUrl() + '/chat/completions" `\n'
    + '  -Headers @{ Authorization = "Bearer YOUR_API_KEY" } `\n'
    + '  -ContentType "application/json" -Body $body';
}
function renderHero(s){
  if(!s) return;
  const h = new Date().getHours();
  const greet = h < 5 ? 'Up late' : h < 12 ? 'Good morning' : h < 17 ? 'Good afternoon' : 'Good evening';
  document.getElementById('heroEyebrow').textContent = greet + ' · local gateway';
  document.getElementById('heroTitle').textContent = s.accounts
    ? (s.healthy_accounts ? 'Your Gemini gateway is online' : 'Gateway up — accounts need attention')
    : 'One account away from an API';
  document.getElementById('heroSub').textContent = s.accounts
    ? 'Chat, Nano Banana images and Omni video behind one OpenAI-compatible endpoint, served by '
      + s.healthy_accounts + ' of ' + s.accounts + ' healthy account(s) on this machine.'
    : 'Connect a signed-in Gemini account and this machine becomes an OpenAI-compatible API for chat, images and video.';
  const pills = [
    '<span class="badge green"><span class="dot"></span>online · v'+esc(s.version)+'</span>',
    '<span class="badge blue">'+icon('cpu','sm')+'default&nbsp;<span class="mono">'+esc(s.default_model)+'</span></span>',
    '<span class="badge violet">'+icon('route','sm')+esc(s.strategy || 'round_robin')+'</span>',
    '<span class="badge grey">'+icon('clock','sm')+'up '+esc(fmtUptime(s.uptime_sec))+'</span>'
  ];
  if(s.active_requests) pills.push('<span class="badge teal"><span class="dot"></span>'+esc(s.active_requests)+' in flight</span>');
  const planText = planSummaryText(s.plans);
  if(planText) pills.push('<span class="badge '+((s.best_plan==='pro'||s.best_plan==='ultra') ? 'violet' : 'grey')
    + '" title="Google AI plans across the connected accounts">'+icon('crown','sm')+esc(planText)
    + (s.best_plan ? ' · best ' + esc(PLAN_SHORT[s.best_plan] || s.best_plan) : '') + '</span>');
  document.getElementById('heroMeta').innerHTML = pills.join('');
}
async function loadOverview(){
  loadUpdateAndRouting();
  try{
    const w = document.getElementById('statWindow').value;
    const results = await Promise.all([
      api('/admin/stats?window='+w),
      api('/admin/accounts').catch(()=>null),
      MODELS_LIST.length ? Promise.resolve(null) : fetch('/v1/models', {headers: {'Authorization':'Bearer '+ADMIN_KEY}}).then(r=>r.json()).catch(()=>null)
    ]);
    const s = results[0];
    if(results[1]) ACCOUNTS = results[1];
    if(results[2] && results[2].data) MODELS_LIST = results[2].data;
    const st = STATUS || await loadStatus();
    renderHero(st);
    const tokens = ACCOUNTS.reduce((a,x)=>a+Number(x.tokens||0), 0);
    const kinds = {chat:0, image:0, video:0};
    MODELS_LIST.forEach(m=>{ kinds[m.kind || 'chat'] = (kinds[m.kind || 'chat']||0) + 1; });
    const windowLabel = {'1h':'in the last hour','24h':'in the last 24 hours','7d':'in the last 7 days'}[s.window] || ('in '+s.window);
    document.getElementById('statCards').innerHTML =
      card('Requests', num(s.total), esc(windowLabel) + (s.success!=null ? ' · '+num(s.success)+' succeeded' : ''), 'activity', '') +
      card('Errors', num(s.errors), (s.error_rate*100).toFixed(1)+'% error rate'
        + (s.total && !s.errors ? ' — clean window' : ''), 'alert', s.errors ? 'red' : 'green') +
      card('Avg latency', s.total ? num(Math.round(s.avg_latency_ms))+'<span class="unit">ms</span>' : '—',
        s.total ? 'slowest '+num(Math.round(s.max_latency_ms))+' ms' : 'no requests in this window', 'gauge', 'violet') +
      card('Tokens', tokens ? esc(fmtCompact(tokens)) : '0',
        tokens ? num(tokens)+' across all accounts, all time' : 'counted per account as replies land', 'hash', 'teal') +
      card('Accounts', st ? esc(st.healthy_accounts)+'<span class="unit">/ '+esc(st.accounts)+'</span>' : '—',
        st ? (st.accounts ? 'healthy · ' + esc(planSummaryText(st.plans) || (st.strategy||'round_robin') + ' routing')
                          : 'none yet — capture cookies to start') : 'status unavailable', 'users', '') +
      card('Models', MODELS_LIST.length ? num(MODELS_LIST.length) : '—',
        MODELS_LIST.length ? kinds.chat+' chat · '+kinds.image+' image · '+kinds.video+' video'
          + (st ? ' · '+esc(st.skills)+' skill(s) on' : '') : 'model list unavailable', 'cpu', 'violet');
    document.getElementById('byModel').innerHTML =
      barRows(s.by_model, r=>r.model || '(no model recorded)', 'No requests yet');
    const labels = {};
    ACCOUNTS.forEach(a=>{ labels[a.id] = a.label || a.id; });
    document.getElementById('byAccount').innerHTML =
      barRows(s.by_account, r=>labels[r.account_id] || r.account_id || 'default', 'No requests yet');
    const first = document.getElementById('firstRequest');
    first.style.display = s.total ? 'none' : 'block';
    if(!s.total) document.getElementById('firstRequestCode').textContent =
      firstRequestSnippet((st && st.default_model) || 'gemini-4-neon');
    document.getElementById('overviewUpdated').textContent =
      'Updated ' + new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit', second:'2-digit'});
  }catch(e){}
}
async function loadUpdateAndRouting(){
  try{
    const s = await loadStatus();
    if(s){
      const r = document.getElementById('routingNotice');
      r.style.display='block';
      r.innerHTML = '<b>Routing:</b> ' + esc(s.strategy) + ' · ' + esc(s.active_requests||0) + ' request(s) in flight · max '
        + esc(s.max_concurrency || '∞') + ' per account · ' + esc(s.healthy_accounts) + '/' + esc(s.accounts) + ' accounts healthy'
        + (planSummaryText(s.plans) ? ' · plans: ' + esc(planSummaryText(s.plans)) : '')
        + (s.accounts && !s.healthy_accounts ? ' — <a href="#" data-act="goto" data-id="accounts" onclick="return false">check the account pool</a>' : '')
        + (s.accounts && s.plans && !s.best_plan
            ? '<br><span style="color:var(--muted)">No Google AI plan detected yet, so nothing is locked — everything will simply be tried. <a href="#" data-act="goto" data-id="accounts" onclick="return false">Renew an account to re-detect, or set its plan manually</a> for accurate routing and limits.</span>' : '');
      renderHero(s);
    }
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

/* ---------- accounts ---------- */
function accountState(a){
  const cooling = a.cooldown_until && a.cooldown_until > Date.now()/1000;
  if(a.enabled === false) return {dot:'off', pill:badge('disabled')};
  if(cooling || a.status === 'cooldown'){
    const left = cooling ? ' · back in ' + Math.max(1, Math.ceil((a.cooldown_until - Date.now()/1000)/60)) + ' min' : '';
    return {dot:'warn', pill:'<span class="badge amber"><span class="dot"></span>cooldown'+esc(left)+'</span>'};
  }
  if(a.status === 'error') return {dot:'bad', pill:badge('error')};
  return {dot:'', pill:badge(a.status || 'active')};
}
async function loadAccounts(){
  const box = document.getElementById('accountRows');
  if(!box.innerHTML) box.innerHTML = skeletons(2, 3);
  try{
    const list = await api('/admin/accounts');
    ACCOUNTS = list;
    const pool = document.getElementById('accountPoolBadge');
    if(list.length){
      const healthy = list.filter(a=>a.enabled !== false && a.status !== 'cooldown' && a.status !== 'error'
        && !(a.cooldown_until && a.cooldown_until > Date.now()/1000)).length;
      pool.style.display=''; pool.className = 'badge ' + (healthy ? 'green' : 'amber');
      pool.innerHTML = '<span class="dot"></span>' + healthy + '/' + list.length + ' healthy';
    } else pool.style.display='none';
    box.innerHTML = list.map(a=>{
      const st = accountState(a);
      const initial = (a.label || 'G').trim().charAt(0).toUpperCase() || 'G';
      const errRate = a.requests ? Math.round(Number(a.errors||0)/Number(a.requests)*100) : 0;
      return '<article class="account">'
      + '<div class="account-top">'
      +   '<span class="avatar">'+esc(initial)+'<span class="dot-live '+st.dot+'"></span></span>'
      +   '<div style="min-width:0"><div class="account-name">'+esc(a.label || 'Unnamed account')+st.pill
      +     (a.active_requests ? '<span class="badge teal"><span class="dot"></span>'+esc(a.active_requests)+' in flight</span>' : '')+'</div>'
      +   '<div class="account-meta"><span class="mono" title="Masked cookie preview — the full cookie never leaves the server">'+esc(a.cookie_preview || 'cookie file')+'</span>'
      +     '<span title="Google account index in its browser profile (/u/N/). Same-browser accounts share cookies; this index routes chat, images, video and uploads.">Auth user '+esc((a.auth_user === '' || a.auth_user == null) ? '0 (default)' : a.auth_user)+'</span>'
      +     '<span>added '+esc(fmtAgo(a.created_at))+'</span></div></div>'
      +   '<div class="account-actions">'
      +     '<button class="btn ghost small" data-act="renew-account" data-id="'+esc(a.id)+'" title="Re-check the cookies, clear any cooldown, and re-detect the Google AI plan">'+icon('refresh','sm')+'Renew · re-detect plan</button>'
      +     '<button class="btn ghost small" data-act="toggle-account" data-id="'+esc(a.id)+'" data-val="'+(!a.enabled)+'">'+(a.enabled?'Disable':'Enable')+'</button>'
      +     '<button class="btn danger small" data-act="delete-account" data-id="'+esc(a.id)+'" data-name="'+esc(a.label||a.id)+'">'+icon('trash','sm')+'Delete</button>'
      +   '</div></div>'
      + '<div class="account-stats">'
      +   miniStat('Requests', num(a.requests))
      +   miniStat('Errors', num(a.errors) + (a.requests ? '<span style="color:var(--faint);font-size:12px;font-weight:600"> · '+errRate+'%</span>' : ''))
      +   miniStat('Tokens', a.tokens ? esc(fmtCompact(a.tokens)) : '0')
      +   miniStat('Active now', num(a.active_requests||0))
      +   miniStat('Failures', num(a.failures||0))
      +   '<div class="mini"><div class="m-label">Last used</div><div class="m-value small" title="'+esc(fmtTime(a.last_used))+'">'+esc(a.last_used ? fmtAgo(a.last_used) : 'never')+'</div></div>'
      + '</div>'
      + accountPlanHtml(a)
      + (a.last_error ? '<div class="account-warn">'+icon('alert','sm')+'<span><b>Last error:</b> '+esc(String(a.last_error).slice(0,240))+'</span></div>' : '')
      + '</article>';
    }).join('') || ('<div class="card pad0">' + emptyState('users', 'No accounts yet',
        'Capture cookies from your signed-in browser above, add one manually below, or set a global cookie file in config. The gateway needs at least one healthy account to answer.',
        '<button class="btn" onclick="captureCookies()">'+icon('zap','sm')+'Capture cookies automatically</button>') + '</div>');
  }catch(e){ box.innerHTML=''; }
}
function miniStat(label, value){
  return '<div class="mini"><div class="m-label">'+esc(label)+'</div><div class="m-value">'+value+'</div></div>';
}
function showAccountNotice(text){
  const n = document.getElementById('accountNotice');
  n.style.display='block'; n.textContent = text;
}
async function addAccount(){
  const body = {label: document.getElementById('accLabel').value.trim(),
    cookie: document.getElementById('accCookie').value.trim(),
    cookie_file: document.getElementById('accCookieFile').value.trim(),
    auth_user: document.getElementById('accAuthUser').value.trim()};
  if(!body.cookie && !body.cookie_file){ toast('Nothing to add', 'Provide a cookie string or a cookie file path.', 'warn'); return; }
  try{
    const res = await api('/admin/accounts', {method:'POST', body: JSON.stringify(body)});
    if(res.error){ showAccountNotice('Could not add the account: ' + res.error.message); toast('Account not added', res.error.message, 'err'); return; }
    showAccountNotice('Account added: '+res.label+' ('+res.id+')');
    toast('Account added', res.label + ' joined the pool.');
    document.getElementById('accCookie').value=''; loadAccounts(); loadStatus();
  }catch(e){ toast('Account not added', 'See the server log for details.', 'err'); }
}
async function renewAccount(id){
  try{
    const res = await api('/admin/accounts/'+encodeURIComponent(id)+'/renew', {method:'POST'});
    if(res && res.error) toast('Renew failed', res.error.message, 'err');
    else toast('Account renewed', 'Cookies re-checked, cooldown cleared, Google AI plan re-detected.');
  }catch(e){ toast('Renew failed', 'See the server log.', 'err'); }
  loadAccounts(); loadStatus(); loadModels();
}
async function downloadExtension(){
  try{
    const res = await fetch('/admin/extension.zip', {headers: {'Authorization':'Bearer '+ADMIN_KEY}});
    if(!res.ok){ toast('Extension download failed', 'HTTP '+res.status, 'err'); return; }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = 'gemini-web2api-extension.zip'; a.click();
    URL.revokeObjectURL(url);
    toast('Extension downloaded', 'Unzip it, then load it unpacked in chrome://extensions.');
  }catch(e){ toast('Extension download failed', 'The server did not answer.', 'err'); }
}
async function bulkImport(){
  const text = document.getElementById('bulkImport').value;
  if(!text.trim()){ toast('Nothing to import', 'Paste at least one account line first.', 'warn'); return; }
  const n = document.getElementById('accountNotice');
  try{
    const res = await fetch('/admin/accounts/import', {method:'POST', headers: headers(), body: JSON.stringify({text: text})}).then(r=>r.json());
    const errs = (res.errors||[]).map(e=>'Line '+e.line+': '+e.error).join('; ');
    n.style.display='block';
    n.textContent = 'Imported '+(res.created||[]).length+' account(s).' + (errs ? ' Errors — '+errs : '');
    toast('Imported '+(res.created||[]).length+' account(s)', errs ? 'Some lines failed — details at the top of the page.' : '', errs ? 'warn' : 'ok');
    document.getElementById('bulkImport').value='';
    loadAccounts(); loadStatus();
  }catch(e){ n.style.display='block'; n.textContent='Bulk import failed — see the server log.'; }
}
async function captureCookies(){
  const n = document.getElementById('accountNotice');
  const btn = document.getElementById('captureBtn');
  n.style.display='block'; n.textContent='Capturing cookies from your browser…';
  if(btn){ btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>Capturing…'; }
  try{
    const res = await api('/admin/capture-cookies', {method:'POST', body: JSON.stringify({})});
    if(res.account){
      const v = res.validated===true ? 'signed-in check passed' : res.validated===false ? 'signed-in check failed' : 'signed-in check unknown';
      n.textContent = (res.already_exists ? 'Account already in pool: ' : 'Account added: ')+res.account.label+' ('+res.source+') — '+v;
      toast(res.already_exists ? 'Already connected' : 'Account connected', res.account.label + ' · ' + v,
        res.validated===false ? 'warn' : 'ok');
      loadAccounts(); loadStatus();
    } else {
      const msg = (res.error && res.error.message) || res.error || 'no complete cookie set found';
      n.textContent = 'Capture failed: ' + msg;
      toast('Capture failed', String(msg), 'err');
    }
  }catch(e){ n.textContent='Capture failed — see the server log.'; toast('Capture failed', 'See the server log.', 'err'); }
  if(btn){ btn.disabled = false; btn.innerHTML = icon('zap','sm') + 'Capture cookies automatically'; }
}
async function toggleAccount(id, enabled){
  await api('/admin/accounts/'+encodeURIComponent(id), {method:'PATCH', body: JSON.stringify({enabled: enabled})});
  toast(enabled ? 'Account enabled' : 'Account disabled', enabled ? 'It can take requests again.' : 'It stays in the pool but takes no requests.', 'info');
  loadAccounts(); loadStatus();
}
async function deleteAccount(id, name){
  const ok = await confirmAction('Delete this account?',
    (name ? '"' + name + '" ' : 'This account ') + 'and its stored cookies will be removed from this machine. You can reconnect it later by capturing cookies again.', 'Delete account');
  if(!ok) return;
  await api('/admin/accounts/'+encodeURIComponent(id), {method:'DELETE'});
  toast('Account deleted', name || '');
  loadAccounts(); loadStatus();
}

/* ---------- api keys ---------- */
let loadedKeys = [], editingKeyId = null;
function keyControlsText(k){
  const bits = [];
  if(k.allowed_models && k.allowed_models.length) bits.push(k.allowed_models.join(', '));
  if(k.requests_per_minute) bits.push(k.requests_per_minute + '/min');
  if(k.daily_request_budget) bits.push(k.daily_request_budget + '/day');
  if(k.expires_at) bits.push('expires ' + fmtTime(k.expires_at));
  return bits.join(' · ') || 'unlimited';
}
function keyControlPills(k){
  const pills = [];
  if(k.allowed_models && k.allowed_models.length)
    pills.push('<span class="badge violet" title="'+esc(k.allowed_models.join(', '))+'">'+icon('cpu','sm')
      + (k.allowed_models.length === 1 ? esc(k.allowed_models[0]) : k.allowed_models.length + ' models') + '</span>');
  if(k.requests_per_minute) pills.push('<span class="badge blue">'+esc(k.requests_per_minute)+'/min</span>');
  if(k.daily_request_budget) pills.push('<span class="badge blue">'+esc(k.daily_request_budget)+'/day</span>');
  if(k.expires_at){
    const past = k.expires_at < Date.now()/1000;
    pills.push('<span class="badge '+(past?'red':'amber')+'" title="'+esc(fmtTime(k.expires_at))+'">'+icon('clock','sm')
      + (past ? 'expired' : 'expires ' + esc(new Date(k.expires_at*1000).toLocaleDateString())) + '</span>');
  }
  return pills.length ? '<span class="pill-row">'+pills.join('')+'</span>' : '<span class="badge grey">unlimited</span>';
}
async function loadKeys(){
  try{
    loadedKeys = await api('/admin/keys');
    document.getElementById('keyRows').innerHTML = loadedKeys.map(k=>
      '<tr><td><b style="font-weight:650">'+esc(k.name)+'</b></td>'
      + '<td><span class="mono" style="color:var(--muted);background:var(--panel2);border:1px solid var(--border);padding:2px 8px;border-radius:7px">'+esc(k.prefix)+'…</span></td>'
      + '<td>'+num(k.requests)+'</td>'
      + '<td class="time-cell" title="'+esc(fmtTime(k.last_used))+'">'+esc(k.last_used ? fmtAgo(k.last_used) : 'never')+'</td>'
      + '<td title="'+esc(keyControlsText(k))+'">'+keyControlPills(k)+'</td><td>'
      + (k.revoked ? badge('revoked') : (k.enabled===false ? badge('disabled')
          : (k.expires_at && k.expires_at < Date.now()/1000 ? badge('expired') : badge('active')))) + '</td>'
      + '<td class="actions">'
      + '<button class="btn ghost small" data-act="edit-key" data-id="'+esc(k.id)+'">'+icon('edit','sm')+'Controls</button>'
      + '<button class="btn ghost small" data-act="revoke-key" data-id="'+esc(k.id)+'" data-val="'+(!k.revoked)+'">'+(k.revoked?'Unrevoke':'Revoke')+'</button>'
      + '<button class="btn danger small" data-act="delete-key" data-id="'+esc(k.id)+'" data-name="'+esc(k.name||k.id)+'" aria-label="Delete key">'+icon('trash','sm')+'</button>'
      + '</td></tr>'
    ).join('') || ('<tr><td colspan="7" style="padding:0">' + emptyState('key', 'No keys yet',
        'Create one below for each app you point at the gateway — Cherry Studio, your editor, a script — so you can limit or revoke them separately.') + '</td></tr>');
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
  document.getElementById('keyFormCard').scrollIntoView({behavior:'smooth', block:'center'});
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
    const res = await api('/admin/keys/'+encodeURIComponent(editingKeyId), {method:'PATCH', body: JSON.stringify(body)});
    n.style.display='block'; n.className = 'notice' + (res.error ? ' warn' : '');
    n.textContent = res.error ? ('Could not save: ' + res.error.message) : 'Key controls saved.';
    if(res.error) toast('Could not save controls', res.error.message, 'err'); else toast('Key controls saved', body.name);
    if(!res.error) cancelKeyEdit();
    loadKeys(); return;
  }
  const res = await api('/admin/keys', {method:'POST', body: JSON.stringify(body)});
  n.style.display='block';
  if(res.error){
    n.className = 'notice warn';
    n.textContent = 'Could not create key: ' + res.error.message;
    toast('Key not created', res.error.message, 'err');
  } else {
    n.className = 'key-reveal';
    n.innerHTML = '<div class="kr-top"><span class="tile-ic green">'+icon('key')+'</span>'
      + '<div style="flex:1;min-width:200px"><h3>Key created — ' + esc(body.name) + '</h3>'
      + '<p class="sub" style="font-size:12.5px">Copy it now, it will not be shown again. Only a hash is stored, so nobody can recover it later.</p></div>'
      + '<span class="badge amber">'+icon('alert','sm')+'shown once</span></div>'
      + '<div class="kr-key"><span class="mono">'+esc(res.key)+'</span>'
      + '<button class="copy-btn" data-act="copy" data-label="API key copied" data-copy="'+esc(res.key)+'">'+icon('copy','sm')+'Copy key</button></div>'
      + '<p class="hint-text">Use it as <span class="mono">Authorization: Bearer &lt;key&gt;</span> against <span class="mono">'+esc(baseUrl())+'</span>. Lost it? Delete this key and make a new one.</p>';
    n.scrollIntoView({behavior:'smooth', block:'center'});
    toast('Key created', 'Copy it now — it is shown once.', 'warn');
  }
  loadKeys();
}
async function revokeKey(id, revoked){
  await api('/admin/keys/'+encodeURIComponent(id), {method:'PATCH', body: JSON.stringify({revoked: revoked})});
  toast(revoked ? 'Key revoked' : 'Key unrevoked', revoked ? 'Apps using it will get a clear 401.' : 'It works again.', 'info');
  loadKeys();
}
async function changeAdminKey(){
  const v = document.getElementById('newAdminKey').value.trim();
  if(!v){ toast('Nothing to change', 'Enter a new admin key first.', 'warn'); return; }
  const ok = await confirmAction('Change the admin key?',
    'The old key stops working immediately, including for the extension and any scripts that use it. You will log in again with the new key.', 'Change key');
  if(!ok) return;
  const res = await fetch('/admin/admin-key', {method:'POST', headers: headers(), body: JSON.stringify({admin_key: v})});
  if(res.status===401){ localStorage.removeItem('gw2a_admin_key'); ADMIN_KEY=''; showLogin('Admin key rejected — try again.'); return; }
  let data = {};
  try{ data = await res.json(); }catch(e){}
  if(!res.ok){ toast('Could not change the admin key', (data.error && data.error.message) || ('HTTP '+res.status), 'err'); return; }
  document.getElementById('newAdminKey').value='';
  localStorage.removeItem('gw2a_admin_key');
  ADMIN_KEY='';
  showLogin('Admin key changed. Enter the new admin key to continue.');
}
async function deleteKey(id, name){
  const ok = await confirmAction('Delete this key?',
    (name ? '"' + name + '" ' : 'This key ') + 'will stop working immediately and cannot be recovered — only its hash was ever stored. Apps using it will need a new key.', 'Delete key');
  if(!ok) return;
  await api('/admin/keys/'+encodeURIComponent(id), {method:'DELETE'});
  toast('Key deleted', name || '');
  if(editingKeyId === id) cancelKeyEdit();
  loadKeys();
}

/* ---------- skills ---------- */
async function loadSkills(){
  const box = document.getElementById('skillRows');
  if(!box.innerHTML) box.innerHTML = skeletons(3, 3);
  try{
    const list = await api('/admin/skills');
    SKILLS_LIST = list;
    box.innerHTML = list.map(s=>{
      const builtin = s.name === 'web-fetch' || s.name === 'delegate';
      return '<article class="skill'+(s.enabled?'':' off')+'">'
      + '<div class="skill-top"><span class="tile-ic '+(builtin?'violet':'teal')+'" style="width:42px;height:42px;border-radius:13px">'
      +   icon(s.name==='delegate' ? 'users' : s.name==='web-fetch' ? 'ext' : 'wand', 'lg') + '</span>'
      + '<div style="flex:1;min-width:0"><div class="skill-name">'+esc(s.name)+'</div>'
      + '<div class="skill-state">'+(builtin ? 'Built-in · ' : 'Your skill · ') + (s.enabled ? 'the model can call it' : 'switched off') + '</div></div>'
      + '<button class="switch" role="switch" aria-checked="'+!!s.enabled+'" aria-label="Enable '+esc(s.name)+'"'
      +   ' data-act="toggle-skill" data-id="'+esc(s.name)+'" data-val="'+(!s.enabled)+'"></button></div>'
      + '<p class="skill-desc">'+esc(s.description || 'No description in its SKILL.md yet — the model decides when to call a skill from that line, so it is worth adding one.')+'</p>'
      + '<div class="skill-foot">'+(s.enabled ? badge('active') : badge('disabled'))+'<span style="flex:1"></span>'
      + '<button class="btn ghost small" data-act="view-skill" data-id="'+esc(s.name)+'">'+icon('edit','sm')+'View / Edit</button></div>'
      + '</article>';
    }).join('') || ('<div class="card pad0" style="grid-column:1/-1">' + emptyState('wand', 'No skills loaded',
        'Drop a folder with a SKILL.md into the server skills/ directory, or write one in the editor below, then Reload skills.') + '</div>');
  }catch(e){ box.innerHTML=''; }
}
async function toggleSkill(name, enabled){
  await api('/admin/skills/'+encodeURIComponent(name), {method:'PATCH', body: JSON.stringify({enabled: enabled})});
  toast(enabled ? 'Skill on' : 'Skill off', name, 'info');
  loadSkills(); loadStatus();
}
async function reloadSkills(){
  await api('/admin/skills/reload', {method:'POST', body: JSON.stringify({})});
  await loadSkills();
  toast('Skills reloaded', SKILLS_LIST.length + ' skill(s) found on disk.');
}
async function viewSkill(name){
  try{
    const s = await api('/admin/skills/'+encodeURIComponent(name));
    document.getElementById('skillEditorName').value = s.name;
    document.getElementById('skillEditorContent').value = s.content || '';
    document.getElementById('skillNotice').textContent = s.builtin ? 'Built-in skill — instructions can be edited, execution stays in the server.' : '';
    document.getElementById('skillEditorCard').scrollIntoView({behavior:'smooth', block:'start'});
  }catch(e){ toast('Could not open that skill', name, 'err'); }
}
function newSkill(){
  const name = document.getElementById('skillEditorName').value.trim() || 'my-skill';
  document.getElementById('skillEditorName').value = name;
  document.getElementById('skillEditorContent').value =
    '---\nname: ' + name + '\ndescription: What this skill does, in one line.\n---\n\n'
    + 'You are a focused helper. Do exactly what the input asks and return only the result.\n';
  document.getElementById('skillEditorContent').focus();
}
async function saveSkill(){
  const name = document.getElementById('skillEditorName').value.trim();
  const content = document.getElementById('skillEditorContent').value;
  const n = document.getElementById('skillNotice');
  if(!name || !content.trim()){ n.textContent = 'Name and SKILL.md content are both needed.'; return; }
  const res = await fetch('/admin/skills/'+encodeURIComponent(name),
    {method:'PUT', headers: headers(), body: JSON.stringify({content: content})}).then(r=>r.json()).catch(()=>({}));
  n.textContent = res.error ? ('Could not save: ' + res.error.message) : ('Saved skill ' + name + '.');
  if(res.error) toast('Skill not saved', res.error.message, 'err'); else toast('Skill saved', name);
  loadSkills();
}

/* ---------- Google AI plans ---------- */
const PLAN_NAMES = {free:'Free', plus:'Google AI Plus', pro:'Google AI Pro', ultra:'Google AI Ultra',
  workspace:'Workspace', unknown:'Plan unknown'};
const PLAN_SHORT = {free:'Free', plus:'Plus', pro:'Pro', ultra:'Ultra', workspace:'Workspace', unknown:'Unknown'};
function planBadge(plan){
  const p = PLAN_SHORT[plan] ? plan : 'unknown';
  return '<span class="badge plan-'+p+'" title="Google AI plan: '+esc(PLAN_NAMES[p])+'">'
    + ((p==='pro'||p==='ultra') ? icon('crown','sm') : icon('spark','sm')) + esc(PLAN_NAMES[p]) + '</span>';
}
function planSummaryText(plans){
  if(!plans) return '';
  return ['ultra','pro','plus','free','workspace','unknown']
    .filter(p=>plans[p]).map(p=>plans[p]+' '+(p==='unknown' ? 'unknown' : PLAN_SHORT[p])).join(' · ');
}
function accountPlanHtml(a){
  if(a.plan === undefined && a.plan_override === undefined && !a.capabilities) return '';  /* older server */
  const plan = a.plan || 'unknown';
  const source = {detected:'detected automatically', manual:'set by you', learned:'learned from Google\u2019s replies',
    unknown:'not detected yet'}[a.plan_source] || '';
  const checked = a.plan_checked_at ? 'checked ' + fmtAgo(a.plan_checked_at) : 'never checked';
  const c = a.capabilities || null;
  let pills = '';
  if(c){
    const pill = (on, ic, label, extra) => '<span class="badge '+(on?'teal':'grey dim')+'" title="'+esc(label+(on?' available on this account':' not available on this plan'))+'">'
      + icon(ic,'sm') + esc(label + (on && extra ? ' ' + extra : '')) + '</span>';
    pills = '<span class="pill-row">'
      + pill(c.chat !== false, 'chat', 'Chat')
      + pill(!!c.images, 'image', 'Images', c.max_images ? '×'+c.max_images : '')
      + pill(!!c.video, 'video', 'Video', c.max_video_seconds ? c.max_video_seconds+'s' : '')
      + (c.nano_banana_pro ? '<span class="badge violet">'+icon('spark','sm')+'Nano Banana Pro</span>' : '')
      + '</span>';
  }
  const override = a.plan_override || 'auto';
  const opts = [['auto','Auto — detect'],['free','Free'],['plus','Google AI Plus'],['pro','Google AI Pro'],['ultra','Google AI Ultra']]
    .map(o=>'<option value="'+o[0]+'"'+(override===o[0]?' selected':'')+'>'+o[1]+'</option>').join('');
  const blocks = a.capability_blocks && typeof a.capability_blocks === 'object'
    ? Object.keys(a.capability_blocks) : [];
  return '<div class="plan-row">' + planBadge(plan) + pills
    + '<span class="plan-meta">' + esc([source, checked].filter(Boolean).join(' · '))
    + (plan === 'unknown' ? '<br>Renew to re-detect, or set the plan yourself — unknown accounts still get to try.' : '')
    + '</span><span class="spacer"></span>'
    + '<label class="plan-meta" style="margin:0">Plan</label>'
    + '<select data-plan-for="'+esc(a.id)+'" aria-label="Plan override for '+esc(a.label||a.id)+'" title="Manual plan override — Auto trusts detection">'+opts+'</select>'
    + '</div>'
    + (blocks.length ? '<div class="block-note">'+icon('lock','sm')+'<span>Google turned down '
        + blocks.map(b=>{
            const d = a.capability_blocks[b] || {};
            return '<b>'+esc(String(b).replace(/_/g,' '))+'</b>' + (d.at ? ' ('+esc(fmtAgo(d.at))+')' : '')
              + (d.reason ? ' — '+esc(String(d.reason).slice(0,140)) : '');
          }).join('; ')
        + '. Routing skips this account for that until a renew or plan change clears it.</span></div>' : '');
}
async function setPlanOverride(id, plan_override, select){
  if(select) select.disabled = true;
  try{
    const res = await api('/admin/accounts/'+encodeURIComponent(id)+'/plan',
      {method:'PATCH', body: JSON.stringify({plan_override: plan_override})});
    if(res && res.error){ toast('Plan not saved', res.error.message, 'err'); }
    else toast(plan_override === 'auto' ? 'Back to automatic detection' : 'Plan set to ' + (PLAN_NAMES[plan_override] || plan_override),
      plan_override === 'auto' ? 'Renew the account to re-detect now.' : 'Routing and model locks now use this plan. Google still has the final say.');
  }catch(e){ toast('Plan not saved', 'This server may predate plan detection — see the server log.', 'err'); }
  loadAccounts(); loadStatus(); loadModels();
}

/* ---------- models: chat / image / video ---------- */
let MODEL_KIND = 'all';
const KIND_META = {
  chat:{title:'Chat', ic:'chat', tone:'', sub:'OpenAI-compatible chat completions, tools and skills, full context window.', path:'/chat/completions'},
  image:{title:'Image', ic:'image', tone:'violet', sub:'Nano Banana generation and editing — POST /v1/images/generations and /v1/images/edits.', path:'/images/generations'},
  video:{title:'Video', ic:'video', tone:'teal', sub:'Gemini Omni and Veo — POST /v1/videos/generations, then poll the job.', path:'/videos/generations'}
};
function modelKind(m){ return (m.kind === 'image' || m.kind === 'video') ? m.kind : 'chat'; }
function isHeroModel(m){ return m.id === 'nano-banana-3' || m.id === 'gemini-omni-1.2-flash'; }
function setModelKind(kind){
  MODEL_KIND = kind;
  document.querySelectorAll('#modelTabs .tab').forEach(t=>t.classList.toggle('active', t.dataset.kind === kind));
  renderModels();
}
function modelExample(m){
  const kind = modelKind(m);
  const body = kind === 'image'
    ? '@{ model = "' + m.id + '"; prompt = "A glass greenhouse at golden hour, cinematic"; aspect_ratio = "16:9"; n = 1 }'
    : kind === 'video'
    ? '@{ model = "' + m.id + '"; prompt = "Waves rolling over black sand at dusk, slow push-in"; duration = 8; aspect_ratio = "16:9" }'
    : '@{ model = "' + m.id + '"; messages = @(@{ role = "user"; content = "Hello" }) }';
  return '$body = ' + body + ' | ConvertTo-Json -Depth 5\n'
    + 'Invoke-RestMethod -Method Post -Uri "' + baseUrl() + KIND_META[kind].path + '" `\n'
    + '  -Headers @{ Authorization = "Bearer YOUR_API_KEY" } -ContentType "application/json" -Body $body'
    + (mode === 'video' ? '\n# Returns a job — poll GET ' + baseUrl() + '/videos/{id} until status is "succeeded".' : '');
}
function capPills(m){
  const c = m.capabilities || {}, kind = modelKind(m), pills = [];
  const add = (tone, label, title) => pills.push('<span class="badge '+tone+'"'+(title?' title="'+esc(title)+'"':'')+'>'+esc(label)+'</span>');
  if(kind === 'chat'){
    if(c.tools || c.skills) add('violet', 'tools + skills');
    if(m.supports_image !== false) add('teal', 'image in');
    if(m.supports_video !== false) add('teal', 'video in');
    if(m.supports_pdf) add('blue', 'pdf');
    if(m.supports_audio) add('blue', 'audio');
    if(m.supports_files) add('blue', 'files');
  } else if(kind === 'image'){
    add('violet', 'generate');
    if(c.edit) add('violet', 'edit');
    if(c.aspect_ratios && c.aspect_ratios.length) add('grey', c.aspect_ratios.join(' · '), 'Aspect ratios');
    if(c.max_images) add('blue', 'up to ' + c.max_images + ' images');
    if(c.resolutions && c.resolutions.length) add('blue', c.resolutions.join(' / '));
    if(c.transparent_background) add('teal', 'transparent');
  } else {
    add('teal', 'generate');
    if(c.edit) add('teal', 'edit');
    if(c.durations && c.durations.length)
      add('blue', (Math.min.apply(null,c.durations) === Math.max.apply(null,c.durations)
        ? Math.max.apply(null,c.durations) + 's'
        : Math.min.apply(null,c.durations) + '–' + Math.max.apply(null,c.durations) + 's'), 'Durations: ' + c.durations.join(', ') + ' seconds');
    if(c.aspect_ratios && c.aspect_ratios.length) add('grey', c.aspect_ratios.join(' · '), 'Aspect ratios');
    if(c.resolutions && c.resolutions.length) add('blue', c.resolutions.join(' / '));
    if(c.audio) add('violet', 'native audio');
    if(c.image_input) add('teal', 'image in');
  }
  if(m.required_plan && m.required_plan !== 'free')
    pills.push('<span class="badge amber" title="Minimum known Google AI plan">'+icon('crown','sm')+esc(PLAN_NAMES[m.required_plan] || m.required_plan)+'</span>');
  else if(c.paid_plan)
    add('amber', typeof c.paid_plan === 'string' && c.paid_plan.length <= 34 ? c.paid_plan : 'paid plan',
        typeof c.paid_plan === 'string' ? c.paid_plan : 'Needs a paid Google AI plan');
  return pills.join('');
}
function modelNums(m){
  const c = m.capabilities || {}, kind = modelKind(m);
  const cell = (label, value, title) => '<div class="mini"><div class="m-label">'+esc(label)+'</div>'
    + '<div class="m-value" style="font-size:18px"'+(title?' title="'+esc(title)+'"':'')+'>'+value+'</div></div>';
  if(kind === 'chat' || m.context_window)
    return cell('Context', m.context_window ? esc(fmtCompact(m.context_window)) : '—',
              m.context_window ? num(m.context_window) + ' tokens' : '')
         + cell('Max output', m.max_output_tokens ? esc(fmtCompact(m.max_output_tokens)) : '—',
              m.max_output_tokens ? num(m.max_output_tokens) + ' tokens' : '');
  if(kind === 'image')
    return cell('Images at once', c.max_images ? esc(c.max_images) : '1', 'Plan limits can lower this')
         + cell('Resolution', c.resolutions && c.resolutions.length ? esc(c.resolutions[c.resolutions.length-1]) : '—',
              c.resolutions ? c.resolutions.join(', ') : '');
  return cell('Duration', c.durations && c.durations.length ? esc(Math.max.apply(null,c.durations))+'<span style="font-size:12px;color:var(--faint)"> s max</span>' : '—',
            c.durations ? c.durations.join(', ') + ' seconds' : '')
       + cell('Resolution', c.resolutions && c.resolutions.length ? esc(c.resolutions[c.resolutions.length-1]) : '—',
            c.resolutions ? c.resolutions.join(', ') : '');
}
function yourPlanLine(m){
  const best = STATUS && STATUS.best_plan;
  if(!best || !m.plan_limits || m.plan_limits[best] === undefined) return '';
  const l = m.plan_limits[best];
  if(!l) return '';
  const bits = [];
  if(l.max_images) bits.push('up to ' + l.max_images + ' images');
  if(l.max_video_seconds) bits.push('up to ' + l.max_video_seconds + 's of video');
  if(l.resolutions && l.resolutions.length) bits.push(l.resolutions.join(' / '));
  if(l.resolution) bits.push(String(l.resolution));
  if(!bits.length) return '';
  return '<div class="your-plan">'+icon('check','sm')+'<span>On your best connected plan ('+esc(PLAN_SHORT[best]||best)+'): '+esc(bits.join(' · '))+'.</span></div>';
}
function modelCard(m){
  const kind = modelKind(m), hero = isHeroModel(m);
  const flagship = hero || /^gemini-4/i.test(m.id);
  const locked = m.available === false;
  const unknownPlan = (m.available === null || m.available === undefined) && m.required_plan && m.required_plan !== 'free';
  const isDefault = m.default_for || (kind === 'chat' && STATUS && STATUS.default_model === m.id ? 'chat' : null);
  const name = m.display_name || m.id;
  const badges = [];
  if(hero) badges.push('<span class="badge plan-pro">'+icon('spark','sm')+'New</span>');
  else if(/^gemini-4/i.test(m.id)) badges.push('<span class="badge violet">'+icon('spark','sm')+'Gemini 4</span>');
  if(isDefault) badges.push('<span class="badge blue">'+icon('check','sm')+'default '+esc(isDefault)+'</span>');
  if(locked) badges.push('<span class="badge amber">'+icon('lock','sm')+'Locked</span>');
  else if(m.available === true) badges.push('<span class="badge green"><span class="dot"></span>Available</span>');
  const notes = (m.capabilities && m.capabilities.notes) || '';
  const tryHref = kind === 'image' ? '/chat#image' : kind === 'video' ? '/chat#video' : '/chat';
  return '<article class="model'+(flagship?' flagship':'')+(hero?' hero-model':'')+(locked?' locked':'')+'">'
    + '<div class="model-top"><span class="tile-ic '+KIND_META[kind].tone+'" style="width:42px;height:42px;border-radius:13px">'
    +   (hero ? '<svg viewBox="0 0 24 24" style="width:22px;height:22px"><path fill="url(#gwGrad)" d="M12 2c.7 5.8 4.2 9.3 10 10-5.8.7-9.3 4.2-10 10-.7-5.8-4.2-9.3-10-10C7.8 11.3 11.3 7.8 12 2z"/></svg>' : icon(KIND_META[kind].ic,'lg'))
    + '</span><div style="flex:1;min-width:0">'
    +   (hero ? '<div class="hero-name"><span class="grad-text">'+esc(name)+'</span></div>'
              : '<div class="model-name">'+esc(name)+'</div>')
    +   '<div class="model-id sub-id">'+esc(m.id)+'</div>'
    +   (badges.length ? '<div class="model-badges">'+badges.join('')+'</div>' : '')
    + '</div>'
    + '<button class="icon-btn" data-act="copy" data-label="Model id copied" data-copy="'+esc(m.id)+'" title="Copy model id" aria-label="Copy model id '+esc(m.id)+'">'+icon('copy','sm')+'</button>'
    + '</div>'
    + '<p class="model-desc">'+esc(m.description || '')+'</p>'
    + (locked ? '<div class="lock-panel">'+icon('lock','sm')+'<span>'+esc(m.lock_reason || ('Needs ' + (PLAN_NAMES[m.required_plan] || 'a higher Google AI plan') + ' — connect an account on that plan, or set a plan manually on the Accounts page if detection missed it.'))+'</span></div>' : '')
    + (notes && !locked ? '<p class="cap-note">'+esc(notes)+'</p>' : '')
    + yourPlanLine(m)
    + '<div class="model-nums">'+modelNums(m)+'</div>'
    + (hero ? '<div class="code-block example"><div class="code-bar"><span>PowerShell · POST /v1'+esc(KIND_META[kind].path)+'</span>'
        + '<button class="copy-btn" data-act="copy-example" data-id="'+esc(m.id)+'">'+icon('copy','sm')+'Copy</button></div>'
        + '<pre>'+esc(modelExample(m))+'</pre></div>' : '')
    + '<div class="model-foot"><span class="pill-row">'+capPills(m)+'</span></div>'
    + '<div class="model-foot" style="margin-top:11px">'
    +   (locked
          ? '<button class="btn ghost small" data-act="goto" data-id="accounts">'+icon('users','sm')+'Accounts &amp; plans</button>'
          : '<a class="btn '+(hero?'':'ghost ')+'small" href="'+tryHref+'">'+icon(KIND_META[kind].ic,'sm')
            + (kind==='image' ? 'Create image' : kind==='video' ? 'Create video' : 'Try in chat') + '</a>')
    +   '<button class="btn ghost small" data-act="copy-example" data-id="'+esc(m.id)+'">'+icon('terminal','sm')+'Example</button>'
    +   (unknownPlan ? '<span class="plan-hint">plan unknown — it will still be tried</span>' : '')
    + '</div></article>';
}
function renderModels(){
  const box = document.getElementById('modelRows');
  const q = (document.getElementById('modelSearch').value || '').trim().toLowerCase();
  const counts = {all:MODELS_LIST.length, chat:0, image:0, video:0};
  MODELS_LIST.forEach(m=>counts[modelKind(m)]++);
  [['tabCountAll','all'],['tabCountChat','chat'],['tabCountImage','image'],['tabCountVideo','video']].forEach(x=>{
    const el = document.getElementById(x[0]); if(el) el.textContent = counts[x[1]] || '';
  });
  const match = m => !q || [m.id, m.display_name, m.description, modelKind(m),
      m.capabilities && m.capabilities.notes, m.required_plan, m.lock_reason]
      .join(' ').toLowerCase().indexOf(q) >= 0;
  const weight = m => (isHeroModel(m) ? 0 : m.default_for ? 1 : /^gemini-4/i.test(m.id) ? 2 : 3);
  const kinds = MODEL_KIND === 'all' ? ['chat','image','video'] : [MODEL_KIND];
  let shown = 0, html = '';
  kinds.forEach(kind=>{
    const rows = MODELS_LIST.filter(m=>modelKind(m)===kind && match(m))
      .map((m,i)=>[m,i]).sort((a,b)=>weight(a[0])-weight(b[0]) || a[1]-b[1]).map(x=>x[0]);
    if(!rows.length) return;
    shown += rows.length;
    const meta = KIND_META[kind];
    html += '<div class="kind-section"><div class="kind-head">'
      + '<span class="tile-ic '+meta.tone+'" style="width:40px;height:40px;border-radius:13px">'+icon(meta.ic,'lg')+'</span>'
      + '<div><h3>'+esc(meta.title)+' <span style="color:var(--faint);font-weight:600;font-size:13px">'+rows.length+'</span></h3>'
      + '<p class="sub">'+esc(meta.sub)+'</p></div><span class="rule"></span></div>'
      + '<div class="model-grid">' + rows.map(modelCard).join('') + '</div></div>';
  });
  const badgeEl = document.getElementById('modelCountBadge');
  badgeEl.style.display = MODELS_LIST.length ? '' : 'none';
  badgeEl.textContent = shown + ' of ' + MODELS_LIST.length + ' models';
  const nav = document.getElementById('navModelCount');
  nav.style.display = MODELS_LIST.length ? '' : 'none'; nav.textContent = MODELS_LIST.length;
  box.innerHTML = html || ('<div class="card pad0" style="margin-bottom:16px">' + emptyState('search',
    MODELS_LIST.length ? 'No models match' : 'Model list unavailable',
    MODELS_LIST.length ? 'Nothing in chat, image or video matches that search. Try "nano", "omni", "flash" or clear the box.'
                       : 'The server did not return /v1/models just now — refresh in a moment.',
    MODELS_LIST.length ? '<button class="btn ghost" onclick="document.getElementById(\'modelSearch\').value=\'\';setModelKind(\'all\')">Clear search</button>' : '') + '</div>');
}
async function loadModels(){
  const box = document.getElementById('modelRows');
  if(!box.innerHTML) box.innerHTML = '<div class="model-grid">' + skeletons(6, 4) + '</div>';
  try{
    /* Authenticated, so the server can say what the connected plans unlock. */
    const res = await fetch('/v1/models', {headers: {'Authorization':'Bearer '+ADMIN_KEY}}).then(r=>r.json());
    MODELS_LIST = res.data || [];
    if(!STATUS) await loadStatus();
    renderModels();
  }catch(e){ if(!MODELS_LIST.length) box.innerHTML=''; renderModels(); }
}

/* ---------- request log / audit ---------- */
function statusPill(code){
  const n = Number(code||0);
  const tone = n >= 500 ? 'red' : n >= 400 ? 'amber' : n >= 300 ? 'blue' : n >= 200 ? 'green' : 'grey';
  return '<span class="badge '+tone+'"><span class="dot"></span>'+esc(code)+'</span>';
}
function methodPill(method){
  const tone = {GET:'blue', POST:'violet', PATCH:'amber', PUT:'amber', DELETE:'red'}[String(method||'').toUpperCase()] || 'grey';
  return '<span class="badge method '+tone+'">'+esc(method)+'</span>';
}
async function loadLogs(){
  try{
    const status = document.getElementById('logStatus').value;
    const path = document.getElementById('logPath').value;
    const q = new URLSearchParams({limit: 50});
    if(status) q.set('status', status);
    if(path) q.set('path', path);
    const rows = await api('/admin/requests?'+q.toString());
    const labels = {};
    ACCOUNTS.forEach(a=>{ labels[a.id] = a.label || a.id; });
    document.getElementById('logCount').textContent = rows.length ? rows.length + ' request(s)' : '';
    document.getElementById('logRows').innerHTML = rows.map(r=>
      '<tr><td class="time-cell" title="'+esc(fmtTime(r.ts))+'">'+esc(new Date(r.ts*1000).toLocaleTimeString())+'</td>'
      + '<td>'+methodPill(r.method)+'</td>'
      + '<td class="mono" style="color:var(--muted)">'+esc(r.path)+'</td>'
      + '<td>'+(r.model ? '<span class="mono">'+esc(r.model)+'</span>' : '<span style="color:var(--faint)">—</span>')+'</td>'
      + '<td style="color:var(--muted)">'+esc(labels[r.account_id] || r.account_id || '—')+'</td>'
      + '<td>'+statusPill(r.status)+'</td>'
      + '<td class="latency" style="text-align:right;color:'+(r.latency_ms > 30000 ? 'var(--amber)' : 'var(--muted)')+'">'
      +   (r.latency_ms >= 10000 ? (r.latency_ms/1000).toFixed(1)+' s' : num(Math.round(r.latency_ms))+' ms') + '</td></tr>'
    ).join('') || ('<tr><td colspan="7" style="padding:0">' + emptyState('activity',
        (status||path) ? 'Nothing matches those filters' : 'No requests logged yet',
        (status||path) ? 'Widen the status filter or clear the path box.'
                       : 'Send one from the chat, PowerShell, or any OpenAI-compatible app and it will land here with its model, account and latency.',
        (status||path) ? '' : '<a class="btn" href="/chat">'+icon('chat','sm')+'Open chat</a>') + '</td></tr>');
  }catch(e){}
}
async function loadAudit(){
  try{
    const rows = await api('/admin/audit?limit=100');
    document.getElementById('auditRows').innerHTML = rows.map(r=>{
      const detail = Object.assign({}, r); delete detail.ts; delete detail.event;
      const ev = String(r.event || '');
      const tone = /delete|revoke/i.test(ev) ? 'red' : /key|admin|plan/i.test(ev) ? 'amber'
        : /account|capture|import/i.test(ev) ? 'blue' : /skill/i.test(ev) ? 'violet' : 'grey';
      const bits = Object.keys(detail).map(k=>'<span style="color:var(--faint)">'+esc(k)+'</span> '
        + esc(typeof detail[k] === 'object' ? JSON.stringify(detail[k]) : String(detail[k]))).join(' &nbsp;·&nbsp; ');
      return '<tr><td class="time-cell" title="'+esc(fmtTime(r.ts))+'">'+esc(new Date(r.ts*1000).toLocaleString())+'</td>'
        + '<td><span class="badge method '+tone+'">'+esc(ev)+'</span></td>'
        + '<td class="mono" style="color:var(--muted)">'+(bits || '—')+'</td></tr>';
    }).join('') || ('<tr><td colspan="3" style="padding:0">' + emptyState('shield', 'No admin changes recorded yet',
        'Adding accounts, creating keys, changing config or plans — it all gets a line here, never with secret values.') + '</td></tr>');
  }catch(e){}
}

/* ---------- diagnostics ---------- */
function diagCheck(state, title, detail){
  const ic = {pass:'check', warn:'alert', fail:'x', info:'info'}[state] || 'info';
  return '<div class="check"><span class="check-ic '+state+'">'+icon(ic)+'</span>'
    + '<div style="min-width:0"><div class="check-title">'+esc(title)+'</div>'
    + '<div class="check-detail">'+detail+'</div></div></div>';
}
function renderDiagnostics(d){
  const checks = [];
  const c = d.config || {}, dd = d.data_dir || {}, port = d.port || {}, acc = d.accounts || {},
        br = d.browsers || {}, g = d.gemini || {}, ext = d.extension || {}, sec = d.security || {},
        sk = d.skills || {}, mo = d.models || {}, keys = d.api_keys || {}, py = d.python || {}, pl = d.platform || {};
  checks.push(diagCheck(c.valid === false ? 'fail' : c.present ? 'pass' : 'info',
    c.valid === false ? 'Config file is not valid JSON' : c.present ? 'Config loaded' : 'Running on defaults',
    (c.path ? '<span class="mono">'+esc(c.path)+'</span><br>' : '')
    + esc(c.valid === false ? (c.error || 'Defaults are in use until it parses again.')
        : c.present ? ((c.keys_present||[]).length + ' setting(s) set'
            + ((c.unknown_keys||[]).length ? ' · unknown keys: ' + c.unknown_keys.join(', ') : ''))
        : 'No config file found — everything can still be set from this dashboard.')));
  checks.push(diagCheck(dd.writable ? 'pass' : 'fail',
    dd.writable ? 'Data directory writable' : 'Data directory is not writable',
    '<span class="mono">'+esc(dd.path || '')+'</span>' + (dd.writable ? '<br>Accounts, keys, logs and video jobs live here.' : '<br>Nothing can be saved until this is fixed.')));
  checks.push(diagCheck(port.status === 'occupied' ? 'fail' : port.status === 'current_server' ? 'pass' : 'info',
    {current_server:'Port is this very server', occupied:'Configured port is taken by something else',
     free:'Configured port is free', ephemeral:'Ephemeral port'}[port.status] || 'Port',
    esc((port.host||'') + ':' + (port.configured_port||'—')
      + (port.current_server_port && port.current_server_port !== port.configured_port ? ' · currently serving on ' + port.current_server_port : '')
      + (port.detail ? ' · ' + port.detail : ''))));
  checks.push(g.checked === false
    ? diagCheck('info', 'Gemini not probed', 'You switched the network probe off for this run.')
    : diagCheck(g.reachable ? 'pass' : 'fail',
        g.reachable ? 'gemini.google.com reachable' : 'gemini.google.com unreachable',
        esc(g.reachable ? 'HTTP ' + g.http_status + ' in ' + g.latency_ms + ' ms, no cookies sent.'
                        : ((g.error||'Network error') + (g.detail ? ' — ' + g.detail : '') + ' Offline, proxy or firewall?'))));
  checks.push(diagCheck(acc.total ? (acc.healthy ? 'pass' : 'warn') : 'warn',
    acc.total ? acc.healthy + ' of ' + acc.total + ' account(s) healthy' : 'No Gemini account yet',
    esc(acc.total ? (acc.strategy||'round_robin') + ' routing · max ' + (acc.max_concurrency || '∞') + ' concurrent per account · '
                      + (acc.active_requests||0) + ' in flight now'
                      + (planSummaryText(acc.plans || (STATUS && STATUS.plans)) ? ' · plans: ' + planSummaryText(acc.plans || STATUS.plans) : '')
                  : 'Capture cookies on the Accounts page before chatting, generating images or video.')));
  const profiles = br.profiles || [];
  checks.push(diagCheck(!br.available ? 'warn' : profiles.length ? 'pass' : 'info',
    !br.available ? 'Browser capture unavailable' : profiles.length ? profiles.length + ' browser profile(s) found' : 'No browser profiles found',
    esc(!br.available ? 'The capture helper is missing — use the extension or paste cookies instead.'
        : profiles.length ? profiles.map(p=>(p.browser||'?') + (p.profile ? ' · ' + p.profile : '')).join('  |  ')
                          : 'Chrome, Edge or Brave on this machine would show up here. Cookie databases are never opened by diagnostics.')));
  checks.push(diagCheck(ext.present ? 'pass' : 'warn',
    ext.present ? 'Browser extension bundled' : 'Extension folder missing',
    esc(ext.present ? 'Downloadable from the Accounts page' + ((ext.icons_on_disk||[]).length ? ' · ' + ext.icons_on_disk.length + ' icon(s) on disk' : ' · icons generated on download')
                    : 'Cookie capture and manual paste still work.')));
  checks.push(diagCheck('info', (mo.total||0) + ' models · ' + (sk.enabled||0) + ' of ' + (sk.total||0) + ' skills on',
    'Default <span class="mono">'+esc(mo.default || '—')+'</span>'
    + ((sk.names||[]).length ? '<br>Skills: ' + esc(sk.names.join(', ')) : '')));
  checks.push(diagCheck(c.admin_key_configured || keys.stored || keys.config ? 'pass' : 'info',
    'Keys and access',
    esc((keys.stored||0) + ' dashboard key(s) · ' + (keys.config||0) + ' config key(s) · admin key '
      + (c.admin_key_configured ? 'set in config' : 'generated or from config keys')
      + ' · IP allowlist ' + (sec.ip_allowlist_entries ? sec.ip_allowlist_entries + ' entr(ies)' : 'off')
      + ' · CORS ' + (sec.cors_origins_configured ? sec.cors_origins_configured + ' origin(s)' : 'default')
      + ' · update check ' + (sec.update_check_enabled ? 'on (notify only)' : 'off')
      + (c.proxy_configured ? ' · proxy configured' : ''))));
  checks.push(diagCheck('info', 'Gemweb2api v' + (d.version || '?'),
    esc('Python ' + (py.version||'?') + ' (' + (py.implementation||'') + (py.executable ? ', ' + py.executable : '') + ') · '
      + [pl.system, pl.release, pl.machine].filter(Boolean).join(' ') + ' · up ' + fmtUptime(d.uptime_sec))));
  const warnings = d.warnings || [];
  document.getElementById('diagSummary').innerHTML =
    '<span class="tile-ic '+(d.ok && !warnings.length ? 'green' : 'amber')+'" style="width:42px;height:42px;border-radius:13px">'
    + icon(d.ok && !warnings.length ? 'check' : 'alert', 'lg') + '</span>'
    + '<div style="flex:1;min-width:200px"><h3>' + (d.ok && !warnings.length ? 'Everything looks healthy'
        : d.ok ? 'Running, with ' + warnings.length + ' thing(s) to look at' : 'Something needs fixing') + '</h3>'
    + '<p class="sub" style="font-size:12.5px">Config, storage, port, accounts, plans, browsers and reachability — redacted, counts and booleans only.</p></div>'
    + (d.ok ? '<span class="badge green"><span class="dot"></span>ok</span>' : '<span class="badge red"><span class="dot"></span>not ok</span>');
  document.getElementById('diagChecks').innerHTML = '<div class="check-list">' + checks.join('') + '</div>';
}
async function loadDiagnostics(){
  const network = document.getElementById('diagNetwork').checked;
  const btn = document.getElementById('diagRunBtn');
  document.getElementById('diagView').textContent = 'Running…';
  document.getElementById('diagChecks').innerHTML =
    '<div style="padding:8px 20px 18px"><div class="check-list" style="padding:0">' + skeletons(4, 2) + '</div></div>';
  if(btn){ btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>Running…'; }
  try{
    const d = await api('/admin/diagnostics' + (network ? '' : '?network=false'));
    document.getElementById('diagView').textContent = JSON.stringify(d, null, 2);
    const w = document.getElementById('diagWarnings');
    w.style.display = (d.warnings||[]).length ? 'block' : 'none';
    w.innerHTML = (d.warnings||[]).map(x=>'<div style="display:flex;gap:9px;align-items:flex-start;padding:2px 0">'
      + icon('alert','sm') + '<span>'+esc(x)+'</span></div>').join('');
    renderDiagnostics(d);
  }catch(e){
    document.getElementById('diagView').textContent = 'Diagnostics failed.';
    document.getElementById('diagChecks').innerHTML = emptyState('alert', 'Diagnostics failed',
      'The server did not answer the report request. Check the terminal it is running in, then try again.');
  }
  if(btn){ btn.disabled = false; btn.innerHTML = icon('pulse','sm') + 'Run diagnostics'; }
}

/* ---------- config / settings ---------- */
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
  try{
    const res = await api('/admin/config', {method:'PATCH', body: JSON.stringify(body)});
    if(res && res.error) toast('Config not saved', res.error.message, 'err');
    else toast('Config saved', 'New requests use it straight away.');
  }catch(e){ toast('Config not saved', 'See the server log.', 'err'); }
  loadConfig(); loadStatus();
}
async function exportSettings(){
  try{
    const res = await fetch('/admin/settings/export', {headers: {'Authorization':'Bearer '+ADMIN_KEY}});
    if(!res.ok){ toast('Export failed', 'HTTP '+res.status, 'err'); return; }
    const blob = await res.blob(); const url = URL.createObjectURL(blob);
    const a = document.createElement('a'); a.href = url;
    a.download = 'gemini-web2api-settings.json'; a.click(); URL.revokeObjectURL(url);
    toast('Settings exported', 'Config, skills and presets only — no cookies, no keys.');
  }catch(e){ toast('Export failed', 'The server did not answer.', 'err'); }
}
async function importSettings(){
  const f = document.getElementById('settingsFile').files[0];
  const n = document.getElementById('settingsNotice');
  if(!f){ n.textContent = 'Choose a settings JSON file first.'; return; }
  let bundle;
  try{ bundle = JSON.parse(await f.text()); }catch(e){ n.textContent = 'That file is not valid JSON.'; return; }
  const ok = await confirmAction('Import these settings?',
    'Safe config, skills and presets from "' + f.name + '" will replace the matching settings here. Accounts, cookies and keys are never part of a bundle — but check the IP allowlist and CORS origins if this came from someone else.', 'Import settings');
  if(!ok) return;
  const res = await fetch('/admin/settings/import',
    {method:'POST', headers: headers(), body: JSON.stringify(bundle)}).then(r=>r.json()).catch(()=>({}));
  n.textContent = res.error ? ('Import failed: ' + res.error.message)
    : ('Imported config fields: ' + (res.config_fields||[]).length + ', skills: ' + (res.skills||[]).join(', ') + ', presets: ' + res.presets + '.');
  if(res.error) toast('Import failed', res.error.message, 'err'); else toast('Settings imported', 'Config, skills and presets are in.');
  loadConfig(); loadSkills();
}

applyThemeIcons();
if(ADMIN_KEY){ showApp(); } else { showLogin(); }
</script>
</body>
</html>
"""


DOCS_HTML = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gemweb2api — API docs &amp; playground</title>
<script>(function(){try{var t=localStorage.getItem('gw2a_theme');if(t!=='light'&&t!=='dark'){t=(window.matchMedia&&window.matchMedia('(prefers-color-scheme: light)').matches)?'light':'dark';}document.documentElement.dataset.theme=t;}catch(e){document.documentElement.dataset.theme='dark';}})();</script>
<style>
:root{
  --bg:#07090f;--bg2:#0b0e17;--panel:rgba(255,255,255,.035);--panel-solid:#10141f;
  --panel2:rgba(255,255,255,.06);--border:rgba(255,255,255,.09);--border-strong:rgba(255,255,255,.16);
  --text:#eef1f8;--muted:#9aa5bb;--faint:#68738c;--accent:#5b8cff;--violet:#9b72f2;
  --teal:#2dd4bf;--green:#34d399;--red:#fb7185;--amber:#fbbf24;
  --grad:linear-gradient(135deg,#4f8cff,#9b72f2 55%,#2dd4bf);
  --shadow:0 18px 50px rgba(0,0,0,.45);--shadow-sm:0 6px 24px rgba(0,0,0,.30);
  --r:16px;--r-sm:11px;--code-bg:#0a0d16;
  --glow-a:rgba(79,140,255,.14);--glow-b:rgba(155,114,242,.11);--glow-c:rgba(45,212,191,.07);
  --ease:cubic-bezier(.2,.7,.3,1);
}
[data-theme="light"]{
  --bg:#f4f6fb;--bg2:#eef1f8;--panel:rgba(255,255,255,.75);--panel-solid:#ffffff;
  --panel2:rgba(15,23,42,.05);--border:rgba(15,23,42,.10);--border-strong:rgba(15,23,42,.18);
  --text:#101627;--muted:#55617a;--faint:#8590a8;--accent:#3b6fe0;--violet:#7c4dff;
  --teal:#0d9488;--green:#059669;--red:#e11d48;--amber:#b45309;
  --shadow:0 18px 50px rgba(30,41,82,.13);--shadow-sm:0 6px 24px rgba(30,41,82,.09);--code-bg:#0d1220;
  --glow-a:rgba(79,140,255,.10);--glow-b:rgba(155,114,242,.08);--glow-c:rgba(45,212,191,.05);
}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth;scroll-padding-top:28px}
body{
  background:var(--bg);color:var(--text);min-height:100vh;
  font:400 14px/1.55 "Segoe UI Variable Text","Segoe UI",-apple-system,BlinkMacSystemFont,Roboto,"Helvetica Neue",Arial,sans-serif;
  -webkit-font-smoothing:antialiased;overflow-x:hidden;
}
body::before{
  content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
  background:
    radial-gradient(720px 460px at 8% -8%,var(--glow-a),transparent 65%),
    radial-gradient(680px 440px at 96% -4%,var(--glow-b),transparent 65%),
    radial-gradient(760px 520px at 55% 112%,var(--glow-c),transparent 65%);
}
::selection{background:rgba(155,114,242,.35)}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline;text-underline-offset:3px}
button{font:inherit;cursor:pointer}
:focus-visible{outline:none;box-shadow:0 0 0 3px rgba(91,140,255,.35)}
.mono,code,pre{font-family:"Cascadia Code","Cascadia Mono",ui-monospace,Consolas,"SF Mono",Menlo,monospace}
::-webkit-scrollbar{width:9px;height:9px}
::-webkit-scrollbar-thumb{background:var(--border-strong);border-radius:99px;border:2px solid transparent;background-clip:padding-box}
::-webkit-scrollbar-track{background:transparent}

/* ---------- shell ---------- */
.shell{position:relative;z-index:1;display:grid;grid-template-columns:248px minmax(0,1fr);min-height:100vh}
.sidebar{
  position:sticky;top:0;height:100vh;display:flex;flex-direction:column;gap:6px;
  padding:22px 16px 16px;border-right:1px solid var(--border);
  background:var(--panel);backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);
}
.brand{display:flex;align-items:center;gap:11px;padding:2px 8px 18px;color:var(--text)}
.brand:hover{text-decoration:none}
.logo-tile{
  width:38px;height:38px;flex:0 0 38px;display:grid;place-items:center;border-radius:12px;
  background:var(--panel2);border:1px solid var(--border-strong);box-shadow:var(--shadow-sm);
}
.logo-tile svg{width:21px;height:21px;display:block}
.wordmark{font-size:16.5px;font-weight:720;letter-spacing:-.02em;line-height:1.1}
.wordmark .g{background:var(--grad);-webkit-background-clip:text;background-clip:text;color:transparent}
.tagline{display:block;font-size:11px;font-weight:500;color:var(--faint);letter-spacing:.01em;margin-top:2px}
.nav-label{font-size:11px;letter-spacing:.09em;text-transform:uppercase;color:var(--faint);font-weight:650;padding:14px 10px 6px}
.nav{display:flex;flex-direction:column;gap:2px}
.nav a{
  position:relative;display:flex;align-items:center;gap:10px;padding:8px 10px;border-radius:10px;
  font-size:13.5px;font-weight:550;color:var(--muted);transition:background 180ms var(--ease),color 180ms var(--ease);
}
.nav a:hover{background:var(--panel2);color:var(--text);text-decoration:none}
.nav a svg{width:17px;height:17px;flex:0 0 17px}
.nav a.active{background:linear-gradient(90deg,rgba(79,140,255,.16),rgba(155,114,242,.10));color:var(--text)}
.nav a.active::before{content:"";position:absolute;left:-16px;top:22%;height:56%;width:3px;border-radius:99px;background:var(--grad)}
.nav a .ext{margin-left:auto;width:13px;height:13px;color:var(--faint)}
.side-foot{margin-top:auto;display:flex;flex-direction:column;gap:10px;padding-top:16px}
.side-note{font-size:11.5px;line-height:1.5;color:var(--faint);padding:0 10px}
.theme-btn{
  display:flex;align-items:center;gap:9px;width:100%;padding:9px 11px;border-radius:var(--r-sm);
  background:var(--panel2);border:1px solid var(--border);color:var(--text);font-size:13px;font-weight:550;
  transition:border-color 180ms var(--ease),background 180ms var(--ease);
}
.theme-btn:hover{border-color:var(--border-strong)}
.theme-btn svg{width:16px;height:16px}
.theme-btn .sun{display:none}
[data-theme="dark"] .theme-btn .sun{display:block}
[data-theme="dark"] .theme-btn .moon{display:none}

main{min-width:0;padding:44px 40px 72px}
.wrap{max-width:980px;margin:0 auto;animation:rise 220ms var(--ease)}
@keyframes rise{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}

/* ---------- hero ---------- */
.eyebrow{display:inline-flex;align-items:center;gap:7px;font-size:11px;letter-spacing:.09em;text-transform:uppercase;font-weight:650;color:var(--faint)}
.eyebrow .dot{width:7px;height:7px;border-radius:99px;background:var(--green);box-shadow:0 0 0 3px rgba(52,211,153,.18)}
h1{font-size:clamp(30px,4.4vw,42px);line-height:1.08;font-weight:740;letter-spacing:-.03em;margin:12px 0 12px}
h1 .g{background:var(--grad);-webkit-background-clip:text;background-clip:text;color:transparent}
.lede{color:var(--muted);font-size:15px;line-height:1.65;max-width:700px}
.lede code{font-size:13px;color:var(--text);background:var(--panel2);border:1px solid var(--border);border-radius:6px;padding:1px 6px}
.hero-meta{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:20px 0 30px}
.url-chip{
  display:inline-flex;align-items:center;gap:10px;max-width:100%;
  background:var(--panel);border:1px solid var(--border);border-radius:999px;
  padding:6px 6px 6px 15px;backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
}
.url-chip .k{font-size:10.5px;letter-spacing:.09em;text-transform:uppercase;font-weight:650;color:var(--faint);flex:0 0 auto}
.url-chip .v{min-width:0;font-family:"Cascadia Code","Cascadia Mono",ui-monospace,Consolas,monospace;font-size:13px;color:var(--text);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pill{
  display:inline-flex;align-items:center;gap:6px;border-radius:999px;padding:4px 11px;
  font-size:11.5px;font-weight:600;border:1px solid var(--border);background:var(--panel2);color:var(--muted);
}
.pill.teal{color:var(--teal);background:rgba(45,212,191,.12);border-color:rgba(45,212,191,.28)}
.pill.violet{color:var(--violet);background:rgba(155,114,242,.13);border-color:rgba(155,114,242,.30)}

/* ---------- cards & forms ---------- */
section{scroll-margin-top:28px;margin-bottom:34px}
.sec-head{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:6px}
h2{font-size:19px;font-weight:700;letter-spacing:-.02em}
.sec-head .n{font-family:"Cascadia Code",ui-monospace,Consolas,monospace;font-size:12px;color:var(--faint)}
.sub{color:var(--muted);font-size:13.5px;line-height:1.6}
.sec-sub{color:var(--muted);font-size:13.5px;line-height:1.6;margin:2px 0 14px;max-width:760px}
.card{
  background:var(--panel);border:1px solid var(--border);border-radius:var(--r);
  padding:22px;box-shadow:var(--shadow-sm);
  backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
}
label{display:block;font-size:11px;letter-spacing:.09em;text-transform:uppercase;font-weight:650;color:var(--faint);margin:0 0 7px}
.field{margin-bottom:16px;min-width:0}
.field:last-child{margin-bottom:0}
.hint{font-size:12px;color:var(--faint);line-height:1.55;margin-top:7px}
input,select,textarea{
  width:100%;background:var(--bg2);border:1px solid var(--border);color:var(--text);
  border-radius:var(--r-sm);padding:10px 12px;font-size:13.5px;font-family:inherit;
  transition:border-color 170ms var(--ease),box-shadow 170ms var(--ease);
}
input.mono,textarea.mono{font-size:13px}
input::placeholder,textarea::placeholder{color:var(--faint)}
input:focus,select:focus,textarea:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px rgba(91,140,255,.22)}
select{
  appearance:none;-webkit-appearance:none;padding-right:36px;cursor:pointer;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='%239aa5bb' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E");
  background-repeat:no-repeat;background-position:right 12px center;
}
select option{background:var(--panel-solid);color:var(--text)}
textarea{resize:vertical;line-height:1.6;min-height:78px}
.row{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.input-wrap{display:flex;gap:8px}
.input-wrap input{flex:1;min-width:0}

.btn{
  display:inline-flex;align-items:center;justify-content:center;gap:8px;
  background:var(--grad);color:#fff;border:none;border-radius:var(--r-sm);
  padding:9px 16px;font-size:13.5px;font-weight:600;box-shadow:0 8px 20px rgba(91,108,255,.28);
  transition:filter 170ms var(--ease),transform 170ms var(--ease),opacity 170ms var(--ease);
}
.btn:hover:not(:disabled){filter:brightness(1.08)}
.btn:active:not(:disabled){transform:scale(.98)}
.btn svg{width:15px;height:15px}
.btn.ghost{background:var(--panel2);color:var(--text);border:1px solid var(--border);box-shadow:none}
.btn.ghost:hover:not(:disabled){border-color:var(--border-strong);filter:none}
.btn.small{padding:7px 11px;font-size:12.5px;border-radius:9px}
.btn:disabled{opacity:.5;cursor:default}
.icon-btn{
  display:inline-flex;align-items:center;gap:6px;flex:0 0 auto;
  background:var(--panel2);border:1px solid var(--border);color:var(--muted);
  border-radius:9px;padding:6px 10px;font-size:12px;font-weight:600;
  transition:color 160ms var(--ease),border-color 160ms var(--ease);
}
.icon-btn:hover{color:var(--text);border-color:var(--border-strong)}
.icon-btn svg{width:13.5px;height:13.5px}
.toolbar{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin:18px 0 18px}

/* auth card */
.auth-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.auth-note{
  display:flex;gap:11px;margin-top:18px;padding:13px 15px;border-radius:var(--r-sm);
  background:rgba(79,140,255,.08);border:1px solid rgba(79,140,255,.20);
  color:var(--muted);font-size:12.5px;line-height:1.6;
}
.auth-note svg{width:16px;height:16px;flex:0 0 16px;color:var(--accent);margin-top:1px}
.auth-note code{font-size:12px;color:var(--text)}

/* ---------- code blocks (dark in both themes) ---------- */
.code{border:1px solid var(--border);border-radius:13px;overflow:hidden;background:var(--code-bg);box-shadow:var(--shadow-sm)}
.code-head{
  display:flex;align-items:center;gap:10px;padding:8px 10px 8px 14px;
  background:rgba(255,255,255,.04);border-bottom:1px solid rgba(255,255,255,.08);
}
.dots{display:flex;gap:6px;flex:0 0 auto}
.dots i{width:9px;height:9px;border-radius:99px;display:block}
.dots i:nth-child(1){background:rgba(251,113,133,.75)}
.dots i:nth-child(2){background:rgba(251,191,36,.75)}
.dots i:nth-child(3){background:rgba(52,211,153,.75)}
.code-title{min-width:0;font-family:"Cascadia Code",ui-monospace,Consolas,monospace;font-size:12px;color:#8b96b0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.code-head .spacer{flex:1}
.code-head .icon-btn{background:rgba(255,255,255,.06);border-color:rgba(255,255,255,.12);color:#aab5cc}
.code-head .icon-btn:hover{color:#fff;border-color:rgba(255,255,255,.25)}
pre{
  padding:16px 18px;overflow:auto;font-size:12.8px;line-height:1.7;color:#d7def2;
  white-space:pre;max-height:440px;tab-size:2;
}
pre.wrap-text{white-space:pre-wrap;word-break:break-word}
.tok-str{color:#7ee8c7}
.tok-kw{color:#b79cff;font-weight:600}
.tok-com{color:#5d6a88;font-style:italic}
.tok-num{color:#ffc46b}
.tok-var{color:#7db4ff}
.tok-flag{color:#8fd8ff}
.err{color:#fb8fa3}
.ok{color:var(--green)}
.spinner{
  width:14px;height:14px;flex:0 0 14px;border-radius:99px;display:none;
  border:2px solid rgba(255,255,255,.18);border-top-color:#9b72f2;animation:spin .7s linear infinite;
}
.code.running .spinner{display:block}
.code.running{border-color:rgba(155,114,242,.45)}
@keyframes spin{to{transform:rotate(360deg)}}

#status{
  display:none;align-items:center;gap:7px;border-radius:999px;padding:5px 12px;
  font-family:"Cascadia Code",ui-monospace,Consolas,monospace;font-size:12px;font-weight:600;
  background:var(--panel2);border:1px solid var(--border);color:var(--muted);
  font-variant-numeric:tabular-nums;max-width:100%;overflow-wrap:anywhere;
}
#status:not(:empty){display:inline-flex}
#status::before{content:"";width:7px;height:7px;flex:0 0 7px;border-radius:99px;background:var(--faint)}
#status.running{color:var(--violet);background:rgba(155,114,242,.12);border-color:rgba(155,114,242,.30)}
#status.running::before{background:var(--violet);animation:pulse 1s ease-in-out infinite}
#status.done{color:var(--green);background:rgba(52,211,153,.11);border-color:rgba(52,211,153,.28)}
#status.done::before{background:var(--green)}
#status.failed{color:var(--red);background:rgba(251,113,133,.11);border-color:rgba(251,113,133,.30)}
#status.failed::before{background:var(--red)}
@keyframes pulse{50%{opacity:.3}}

/* tabs */
.tabs{
  display:inline-flex;flex-wrap:wrap;gap:3px;padding:4px;border-radius:13px;
  background:var(--panel2);border:1px solid var(--border);
}
.tabs button{
  border:1px solid transparent;background:transparent;color:var(--muted);
  border-radius:9px;padding:7px 14px;font-size:13px;font-weight:600;
  transition:color 160ms var(--ease),background 160ms var(--ease);
}
.tabs button:hover{color:var(--text)}
.tabs button[aria-selected="true"]{
  color:var(--text);background:var(--panel-solid);border-color:var(--border);box-shadow:var(--shadow-sm);
}
#copied{font-size:12.5px;color:var(--green);font-weight:600}

/* ---------- endpoints ---------- */
.ep-group{margin-bottom:22px}
.ep-group:last-child{margin-bottom:2px}
.ep-group h3{
  font-size:11px;letter-spacing:.09em;text-transform:uppercase;font-weight:650;color:var(--faint);
  display:flex;align-items:center;gap:9px;margin-bottom:10px;
}
.ep-group h3::after{content:"";flex:1;height:1px;background:var(--border)}
.ep{
  display:grid;grid-template-columns:82px minmax(180px,1.05fr) minmax(0,1.4fr) auto;
  gap:14px;align-items:center;padding:12px 14px;border:1px solid var(--border);
  border-radius:12px;background:var(--panel);margin-bottom:7px;
  transition:border-color 170ms var(--ease),transform 170ms var(--ease),background 170ms var(--ease);
}
.ep:hover{border-color:var(--border-strong);transform:translateY(-1px);background:var(--panel2)}
.ep .path{font-family:"Cascadia Code",ui-monospace,Consolas,monospace;font-size:13px;color:var(--text);overflow-wrap:anywhere}
.ep .what{color:var(--muted);font-size:13px;line-height:1.5}
.ep .icon-btn{opacity:0}
.ep:hover .icon-btn,.ep:focus-within .icon-btn{opacity:1}
.method{
  justify-self:start;font-family:"Cascadia Code",ui-monospace,Consolas,monospace;
  font-size:11px;font-weight:700;letter-spacing:.05em;border-radius:999px;padding:4px 10px;border:1px solid;
}
.m-get{color:var(--teal);background:rgba(45,212,191,.12);border-color:rgba(45,212,191,.32)}
.m-post{color:var(--violet);background:rgba(155,114,242,.14);border-color:rgba(155,114,242,.34)}
.m-put,.m-patch{color:var(--amber);background:rgba(251,191,36,.12);border-color:rgba(251,191,36,.32)}
.m-delete{color:var(--red);background:rgba(251,113,133,.12);border-color:rgba(251,113,133,.32)}
.m-other{color:var(--muted);background:var(--panel2);border-color:var(--border)}
.skeleton{color:var(--faint);font-size:13px;padding:18px 2px}

/* ---------- skills / guides ---------- */
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.tile{
  background:var(--panel);border:1px solid var(--border);border-radius:var(--r);padding:19px;
  display:flex;flex-direction:column;gap:9px;box-shadow:var(--shadow-sm);
  transition:border-color 180ms var(--ease),transform 180ms var(--ease);
}
.tile:hover{border-color:var(--border-strong);transform:translateY(-1px)}
.tile .ic{
  width:36px;height:36px;display:grid;place-items:center;border-radius:11px;
  background:linear-gradient(135deg,rgba(79,140,255,.18),rgba(155,114,242,.14) 55%,rgba(45,212,191,.14));
  border:1px solid var(--border);color:var(--text);
}
.tile .ic svg{width:18px;height:18px}
.tile h3{font-size:14.5px;font-weight:680;letter-spacing:-.01em}
.tile p{color:var(--muted);font-size:13px;line-height:1.62;flex:1}
.tile code,.guide code{
  font-size:12px;color:var(--text);background:var(--panel2);border:1px solid var(--border);
  border-radius:6px;padding:1px 6px;overflow-wrap:anywhere;
}
.tile .route{font-family:"Cascadia Code",ui-monospace,Consolas,monospace;font-size:12px;color:var(--faint);overflow-wrap:anywhere}
.tile .btn{align-self:flex-start;margin-top:4px}
.guide h3{font-size:15px;font-weight:680;letter-spacing:-.01em;margin-bottom:8px}
.guide p{color:var(--muted);font-size:13.5px;line-height:1.68}
footer{
  display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;
  border-top:1px solid var(--border);padding-top:20px;color:var(--faint);font-size:12.5px;
}


/* ---------- images, video & plans ---------- */
.subhead{font-size:15.5px;font-weight:700;letter-spacing:-.01em;margin:26px 0 6px}
.media-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:14px}
.media-hero{position:relative;overflow:hidden}
.media-hero::before{
  content:"";position:absolute;inset:0 0 auto 0;height:3px;background:var(--grad);opacity:.9;
}
.media-hero .model-id{
  font-family:"Cascadia Code",ui-monospace,Consolas,monospace;font-size:12.5px;color:var(--accent);
  overflow-wrap:anywhere;
}
.media-hero h3{font-size:17px}
.pills{display:flex;flex-wrap:wrap;gap:6px}
.pill.accent{color:var(--accent);background:rgba(79,140,255,.12);border-color:rgba(79,140,255,.30)}
.pill.amber{color:var(--amber);background:rgba(251,191,36,.11);border-color:rgba(251,191,36,.30)}
.model-rows{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:18px}
.model-rows h3{font-size:11px;letter-spacing:.09em;text-transform:uppercase;font-weight:650;color:var(--faint);margin-bottom:10px}
.model-line{
  display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;
  padding:8px 0;border-top:1px solid var(--border);font-size:12.5px;color:var(--muted);line-height:1.5;
}
.model-line:first-of-type{border-top:none;padding-top:0}
.model-line code{font-size:12px;color:var(--text);background:var(--panel2);border:1px solid var(--border);border-radius:6px;padding:1px 6px;white-space:nowrap}
.media-eps{margin:4px 0 18px}
.call-row{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
.call-row .k{font-size:10.5px;letter-spacing:.09em;text-transform:uppercase;font-weight:650;color:var(--faint)}
#mediaCopied{font-size:12.5px;color:var(--green);font-weight:600}
.media-notes{margin-top:14px}
.table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:var(--r);background:var(--panel);box-shadow:var(--shadow-sm)}
table.plans{border-collapse:collapse;width:100%;min-width:600px;font-size:13px}
table.plans th{
  text-align:left;font-size:11px;letter-spacing:.09em;text-transform:uppercase;font-weight:650;
  color:var(--faint);padding:12px 14px;border-bottom:1px solid var(--border);white-space:nowrap;
}
table.plans td{padding:12px 14px;border-bottom:1px solid var(--border);color:var(--muted);line-height:1.55;vertical-align:top}
table.plans tr:last-child td{border-bottom:none}
table.plans tbody tr:hover td{background:var(--panel2)}
table.plans td:first-child{color:var(--text);font-weight:650;white-space:nowrap}
.plan-examples{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:14px;align-items:start}
.plan-examples .cap{font-size:12px;color:var(--faint);line-height:1.55;margin-top:8px}
.limits-note{
  display:flex;gap:11px;margin-top:18px;padding:14px 16px;border-radius:var(--r-sm);
  background:rgba(251,191,36,.07);border:1px solid rgba(251,191,36,.24);
  color:var(--muted);font-size:12.5px;line-height:1.65;
}
.limits-note svg{width:16px;height:16px;flex:0 0 16px;color:var(--amber);margin-top:2px}
.limits-note strong{color:var(--text)}
.limits-note code{font-size:12px;color:var(--text)}
.output-media{
  display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;
  padding:14px;border-bottom:1px solid rgba(255,255,255,.08);background:rgba(255,255,255,.025);
}
.output-media:empty{display:none}
.output-media figure{margin:0;min-width:0}
.output-media img{
  display:block;width:100%;height:auto;max-height:360px;object-fit:contain;
  border-radius:10px;border:1px solid rgba(255,255,255,.14);background:rgba(255,255,255,.05);
}
.output-media figcaption{font-size:11.5px;color:#8b96b0;margin-top:6px}
.output-media a{color:#7db4ff}

/* ---------- responsive ---------- */
@media(max-width:1020px){
  main{padding:36px 28px 64px}
  .grid3{grid-template-columns:1fr 1fr}
  .plan-examples{grid-template-columns:1fr}
  .ep{grid-template-columns:78px minmax(0,1fr) auto}
  .ep .what{grid-column:2/3}
  .ep .icon-btn{grid-row:1;grid-column:3;opacity:1}
}
@media(max-width:780px){
  .shell{grid-template-columns:minmax(0,1fr)}
  .sidebar{
    position:sticky;top:0;height:auto;z-index:20;flex-direction:row;flex-wrap:wrap;align-items:center;
    gap:8px 14px;padding:12px 16px;border-right:none;border-bottom:1px solid var(--border);
    background:var(--panel-solid);
  }
  .brand{padding:0}
  .tagline{display:none}
  .nav-label,.side-note{display:none}
  .sidebar .nav{flex-direction:row;flex-wrap:nowrap;overflow-x:auto;order:3;width:100%;padding-bottom:2px;scrollbar-width:none}
  .sidebar .nav::-webkit-scrollbar{display:none}
  .nav a{white-space:nowrap;padding:7px 11px}
  .nav a.active::before{display:none}
  .nav a .ext{display:none}
  .side-foot{margin:0 0 0 auto;padding:0}
  .theme-btn{width:auto;padding:8px 11px}
  .theme-btn span{display:none}
  html{scroll-padding-top:118px}
  section{scroll-margin-top:118px}
  main{padding:28px 16px 56px}
  .card{padding:17px}
  .row,.auth-grid,.grid2,.grid3,.media-grid,.model-rows{grid-template-columns:1fr}
  .output-media{grid-template-columns:1fr}
  .ep{grid-template-columns:auto minmax(0,1fr) auto;gap:9px 11px;padding:12px}
  .ep .what{grid-column:1/-1}
  pre{padding:14px;font-size:12.3px}
  .toolbar .btn{flex:1 1 auto}
  #status{width:100%;justify-content:flex-start}
  .tabs{display:flex;width:100%}
  .tabs button{flex:1;padding:7px 6px}
  .code-note{display:none}
}
@media (prefers-reduced-motion: reduce){
  *,*::before,*::after{transition:none!important;animation:none!important}
  html{scroll-behavior:auto}
}
</style>
</head>
<body>
<div class="shell">

  <aside class="sidebar">
    <a class="brand" href="/dashboard" aria-label="Gemweb2api dashboard">
      <span class="logo-tile"><svg viewBox="0 0 24 24" aria-hidden="true"><defs><linearGradient id="gwGrad" x1="0" y1="0" x2="24" y2="24" gradientUnits="userSpaceOnUse"><stop stop-color="#4f8cff"/><stop offset=".55" stop-color="#9b72f2"/><stop offset="1" stop-color="#2dd4bf"/></linearGradient></defs><path fill="url(#gwGrad)" d="M12 2c.7 5.8 4.2 9.3 10 10-5.8.7-9.3 4.2-10 10-.7-5.8-4.2-9.3-10-10C7.8 11.3 11.3 7.8 12 2z"/></svg></span>
      <span><span class="wordmark">Gemweb<span class="g">2api</span></span><span class="tagline">Gemini Web, as an API</span></span>
    </a>

    <div class="nav-label">Console</div>
    <nav class="nav" aria-label="Console">
      <a href="/dashboard"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/></svg>Dashboard</a>
      <a href="/chat"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>Chat</a>
      <a href="/openapi.json"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H7a2 2 0 0 0-2 2v4a2 2 0 0 1-2 2 2 2 0 0 1 2 2v4a2 2 0 0 0 2 2h1"/><path d="M16 3h1a2 2 0 0 1 2 2v4a2 2 0 0 0 2 2 2 2 0 0 0-2 2v4a2 2 0 0 1-2 2h-1"/></svg>openapi.json<svg class="ext" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M7 17 17 7"/><path d="M8 7h9v9"/></svg></a>
    </nav>

    <div class="nav-label">API docs</div>
    <nav class="nav" id="sectionNav" aria-label="On this page">
      <a href="#quick-start" data-spy="quick-start"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2 3 14h7l-1 8 10-12h-7l1-8z"/></svg>Quick start</a>
      <a href="#playground" data-spy="playground"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="6 3 20 12 6 21 6 3"/></svg>Playground</a>
      <a href="#snippets" data-spy="snippets"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>Snippets</a>
      <a href="#media" data-spy="media"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21"/></svg>Create images &amp; video</a>
      <a href="#endpoints" data-spy="endpoints"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 6h16M4 12h16M4 18h16"/></svg>Endpoints</a>
      <a href="#skills" data-spy="skills"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2c.7 5.8 4.2 9.3 10 10-5.8.7-9.3 4.2-10 10-.7-5.8-4.2-9.3-10-10C7.8 11.3 11.3 7.8 12 2z"/></svg>Skills &amp; tools</a>
      <a href="#guides" data-spy="guides"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>Attachments &amp; limits</a>
    </nav>

    <div class="side-foot">
      <p class="side-note">Running locally on this machine. Keys stay in your browser; snippets only ever show a placeholder.</p>
      <button class="theme-btn" id="themeBtn" type="button" onclick="toggleTheme()" aria-label="Switch colour theme">
        <svg class="sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
        <svg class="moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
        <span id="themeLabel">Light theme</span>
      </button>
    </div>
  </aside>

  <main>
   <div class="wrap">
    <span class="eyebrow"><span class="dot"></span>Developer console · local server</span>
    <h1>Gemini Web,<br>as an <span class="g">OpenAI-compatible API</span></h1>
    <p class="lede">Point any OpenAI client at this machine and chat, stream, call tools and run
    skills through your own signed-in Gemini accounts. Try a live request in the playground below,
    copy a ready-made snippet, or read the machine-readable spec at
    <a href="/openapi.json"><code>/openapi.json</code></a>.</p>
    <div class="hero-meta">
      <span class="url-chip">
        <span class="k">Base URL</span>
        <span class="v" id="baseUrlChip">…/v1</span>
        <button class="icon-btn" type="button" onclick="copyBaseUrl(this)" aria-label="Copy base URL">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>Copy
        </button>
      </span>
      <span class="pill teal">streaming</span>
      <span class="pill violet">tool calling</span>
      <span class="pill">multi-account</span>
    </div>

    <section id="quick-start">
      <div class="sec-head"><span class="n">01</span><h2>Quick start &amp; authentication</h2></div>
      <p class="sec-sub">One base URL, one bearer key. Create client keys on the
      <a href="/dashboard">dashboard</a>, then send them as <span class="mono">Authorization: Bearer …</span>
      from any app that speaks the OpenAI API.</p>
      <div class="card">
        <div class="auth-grid">
          <div class="field" style="margin:0">
            <label for="baseUrl">Base URL for clients</label>
            <div class="input-wrap">
              <input id="baseUrl" class="mono" readonly>
              <button class="btn ghost small" type="button" onclick="copyBaseUrl(this)">Copy</button>
            </div>
            <p class="hint">Use this exact address as the <span class="mono">base_url</span> in OpenAI SDKs and tools.</p>
          </div>
          <div class="field" style="margin:0">
            <label for="apiKey">API key (browser only)</label>
            <input id="apiKey" type="password" placeholder="gw2a-… or sk-…" autocomplete="off">
            <p class="hint">Only needed if this server requires a key. Changing it reloads the model list.</p>
          </div>
        </div>
        <div class="auth-note">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-3.6 8-10V5l-8-3-8 3v7c0 6.4 8 10 8 10z"/><path d="m9 11.5 2 2 4-4.5"/></svg>
          <span>Your API key is kept only in this browser's localStorage — it is never sent anywhere
          except this server, and the copy-paste snippets below always show
          <code>YOUR_API_KEY</code>, never a real key.</span>
        </div>
      </div>
    </section>

    <section id="playground">
      <div class="sec-head"><span class="n">02</span><h2>Playground</h2></div>
      <p class="sec-sub">A real request against this server, not a mock. Pick a model and a call,
      then send it plain or with streaming to watch tokens arrive as they are generated.</p>
      <div class="card">
        <div class="row">
          <div class="field"><label for="modelSelect">Model</label>
            <select id="modelSelect"><option value="gemini-4-neon">gemini-4-neon</option></select></div>
          <div class="field"><label for="mode">Call</label>
            <select id="mode">
              <option value="chat">POST /v1/chat/completions</option>
              <option value="chat-tools">Chat + example tool (skills can join in)</option>
              <option value="image">POST /v1/images/generations (Nano Banana 3)</option>
              <option value="skill-web-fetch">POST /v1/skills/web-fetch</option>
              <option value="skill-delegate">POST /v1/skills/delegate</option>
              <option value="models">GET /v1/models</option>
              <option value="skills">GET /v1/skills</option>
            </select></div>
        </div>
        <div class="field" style="margin:0">
          <label for="prompt">Prompt / input</label>
          <textarea id="prompt" rows="3">Say hello in one short sentence.</textarea>
          <p class="hint">For delegate: one subtask per line. For web-fetch: a public URL.
          For images: describe the picture — Nano Banana 3 is used unless an image model is
          selected above, and the returned images render over the JSON. Video is snippet-only
          here; <a href="/chat">/chat</a> has the full progress UI.</p>
        </div>
        <div class="toolbar">
          <button class="btn" id="sendBtn" type="button" onclick="run(false)">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="m22 2-7 20-4-9-9-4z"/><path d="M22 2 11 13"/></svg>Send</button>
          <button class="btn ghost" id="streamBtn" type="button" onclick="run(true)">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12h4l3-8 4 16 3-8h6"/></svg>Send (streaming)</button>
          <span id="status" role="status" aria-live="polite"></span>
        </div>
        <label>Output</label>
        <div class="code" id="outputCode">
          <div class="code-head">
            <span class="dots"><i></i><i></i><i></i></span>
            <span class="code-title">response</span>
            <span class="spacer"></span>
            <span class="spinner" aria-hidden="true"></span>
            <button class="icon-btn" type="button" onclick="copyOutput(this)">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>Copy</button>
          </div>
          <div class="output-media" id="outputMedia"></div>
          <pre id="output" class="wrap-text" aria-live="polite">Nothing sent yet. Press Send and the raw response lands here.</pre>
        </div>
      </div>
    </section>

    <section id="snippets">
      <div class="sec-head"><span class="n">03</span><h2>Copy-paste snippets</h2></div>
      <p class="sec-sub">Correct address for this server and the model selected above, with a
      placeholder key. PowerShell first — paste it straight into a Windows terminal.</p>
      <div class="card">
        <div class="toolbar" style="margin-top:0">
          <div class="tabs" role="tablist" aria-label="Snippet language">
            <button type="button" role="tab" data-snip="powershell" aria-selected="true" onclick="showSnippet('powershell')">PowerShell</button>
            <button type="button" role="tab" data-snip="curl" aria-selected="false" onclick="showSnippet('curl')">curl</button>
            <button type="button" role="tab" data-snip="python" aria-selected="false" onclick="showSnippet('python')">Python</button>
            <button type="button" role="tab" data-snip="js" aria-selected="false" onclick="showSnippet('js')">JavaScript</button>
          </div>
          <span style="flex:1"></span>
          <span id="copied" role="status" aria-live="polite"></span>
          <button class="btn small" type="button" onclick="copySnippet()">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>Copy</button>
        </div>
        <div class="code">
          <div class="code-head">
            <span class="dots"><i></i><i></i><i></i></span>
            <span class="code-title" id="snippetTitle">request.ps1</span>
            <span class="spacer"></span>
            <span class="code-title code-note">YOUR_API_KEY stays a placeholder</span>
          </div>
          <pre id="snippet"></pre>
        </div>
      </div>
    </section>

    <section id="media">
      <div class="sec-head"><span class="n">04</span><h2>Create images &amp; video</h2></div>
      <p class="sec-sub">The same base URL and bearer key also create pictures and clips through
      your signed-in Gemini accounts — <strong>Nano Banana 3</strong> for image generation and
      edits, <strong>Gemini Omni 1.2 Flash</strong> for video jobs. Images come back in one
      OpenAI-shaped response; video is a job you create, then poll until it finishes.</p>

      <div class="media-grid">
        <article class="tile media-hero">
          <span class="ic"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21"/></svg></span>
          <h3>Nano Banana 3</h3>
          <span class="model-id">nano-banana-3 · default image model</span>
          <p>Google's best image model: precision object edits, layers, transparent backgrounds
          and character consistency, native 1K/2K with 4K/8K upscale, up to 4 images at once
          (10 on Pro/Ultra). Aspect ratios 16:9, 4:3, 1:1, 3:4 and 9:16; output carries SynthID.</p>
          <div class="pills"><span class="pill teal">generate</span><span class="pill violet">edit</span><span class="pill">transparent background</span><span class="pill">1K/2K · 4K/8K upscale</span><span class="pill">up to 4–10</span></div>
          <button class="btn ghost small" type="button" onclick="tryCall('image')">Try it in the playground</button>
        </article>
        <article class="tile media-hero">
          <span class="ic"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="6 3 20 12 6 21 6 3"/></svg></span>
          <h3>Gemini Omni 1.2 Flash</h3>
          <span class="model-id">gemini-omni-1.2-flash · default video model</span>
          <p>Gemini's video generation and editing model: 3–10 second clips (15 seconds on Ultra),
          from a prompt alone or guided by image and video inputs. Video in the Gemini app is a
          paid Google AI plan feature.</p>
          <div class="pills"><span class="pill teal">generate</span><span class="pill violet">edit</span><span class="pill">3–10s · 15s Ultra</span><span class="pill">image input</span><span class="pill amber">paid plan</span></div>
          <button class="btn ghost small" type="button" onclick="showMediaCall('video');document.getElementById('mediaSnippetCard').scrollIntoView({behavior:'smooth', block:'start'})">See the video snippet</button>
        </article>
      </div>

      <div class="model-rows">
        <div class="card">
          <h3>More image models</h3>
          <div class="model-line"><code>nano-banana-pro</code><span>Paid tier, the most control.</span></div>
          <div class="model-line"><code>nano-banana-2.1</code><span>Previous generation, refined.</span></div>
          <div class="model-line"><code>nano-banana-2</code><span>Fast, dependable everyday images.</span></div>
          <div class="model-line"><code>nano-banana-2-lite</code><span>The speed-first variant.</span></div>
          <div class="model-line"><code>nano-banana</code><span>The original (Gemini 2.5 Flash Image).</span></div>
          <div class="model-line"><code>imagen-4</code><span>Dedicated text-to-image.</span></div>
        </div>
        <div class="card">
          <h3>More video models</h3>
          <div class="model-line"><code>veo-3.1</code><span>8 seconds, native audio, up to 4K by tier.</span></div>
          <div class="model-line"><code>veo-3.1-fast</code><span>The quicker Veo 3.1 tier.</span></div>
          <div class="model-line"><code>veo-3.1-lite</code><span>The lightest Veo 3.1 tier, 720p and up.</span></div>
          <div class="model-line"><span><code>GET /v1/models</code> lists every model with its
          <code>kind</code>, capabilities, <code>required_plan</code> and whether it is
          <code>available</code> on your connected accounts. Aliases work too:
          <code>gemini-omni</code>, <code>veo</code>, <code>imagen</code>.</span></div>
        </div>
      </div>

      <div class="media-eps">
        <div class="ep"><span class="method m-post">POST</span><span class="path">/v1/images/generations</span><span class="what">Create images from a prompt — {model, prompt, n, aspect_ratio, response_format}.</span><button class="icon-btn" type="button" data-path="/v1/images/generations" onclick="copyText(this.dataset.path, this)" aria-label="Copy path /v1/images/generations">Copy</button></div>
        <div class="ep"><span class="method m-post">POST</span><span class="path">/v1/images/edits</span><span class="what">Edit one or more images (JSON URL / data URL, or multipart file parts).</span><button class="icon-btn" type="button" data-path="/v1/images/edits" onclick="copyText(this.dataset.path, this)" aria-label="Copy path /v1/images/edits">Copy</button></div>
        <div class="ep"><span class="method m-post">POST</span><span class="path">/v1/videos/generations</span><span class="what">Start a video job (202). Alias: POST /v1/videos. Or send "wait": true.</span><button class="icon-btn" type="button" data-path="/v1/videos/generations" onclick="copyText(this.dataset.path, this)" aria-label="Copy path /v1/videos/generations">Copy</button></div>
        <div class="ep"><span class="method m-get">GET</span><span class="path">/v1/videos/{id}</span><span class="what">Poll a video job: queued, running, succeeded (with data URLs) or failed.</span><button class="icon-btn" type="button" data-path="/v1/videos/{id}" onclick="copyText(this.dataset.path, this)" aria-label="Copy path /v1/videos/{id}">Copy</button></div>
        <div class="ep"><span class="method m-get">GET</span><span class="path">/v1/plan</span><span class="what">Best connected plan, account counts and the limits your clients should clamp to.</span><button class="icon-btn" type="button" data-path="/v1/plan" onclick="copyText(this.dataset.path, this)" aria-label="Copy path /v1/plan">Copy</button></div>
      </div>

      <div class="card" id="mediaSnippetCard">
        <div class="call-row">
          <span class="k">Call</span>
          <div class="tabs" role="tablist" aria-label="Media call">
            <button type="button" role="tab" data-media-call="image" aria-selected="true" onclick="showMediaCall('image')">Generate image</button>
            <button type="button" role="tab" data-media-call="edit" aria-selected="false" onclick="showMediaCall('edit')">Edit image</button>
            <button type="button" role="tab" data-media-call="video" aria-selected="false" onclick="showMediaCall('video')">Video job</button>
          </div>
        </div>
        <div class="toolbar" style="margin:0 0 14px">
          <div class="tabs" role="tablist" aria-label="Media snippet language">
            <button type="button" role="tab" data-media-snip="powershell" aria-selected="true" onclick="showMediaSnippet('powershell')">PowerShell</button>
            <button type="button" role="tab" data-media-snip="curl" aria-selected="false" onclick="showMediaSnippet('curl')">curl</button>
            <button type="button" role="tab" data-media-snip="python" aria-selected="false" onclick="showMediaSnippet('python')">Python</button>
            <button type="button" role="tab" data-media-snip="js" aria-selected="false" onclick="showMediaSnippet('js')">JavaScript</button>
          </div>
          <span style="flex:1"></span>
          <span id="mediaCopied" role="status" aria-live="polite"></span>
          <button class="btn small" type="button" onclick="copyMediaSnippet()">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>Copy</button>
        </div>
        <div class="code">
          <div class="code-head">
            <span class="dots"><i></i><i></i><i></i></span>
            <span class="code-title" id="mediaSnippetTitle">create-image.ps1</span>
            <span class="spacer"></span>
            <span class="code-title code-note">YOUR_API_KEY stays a placeholder</span>
          </div>
          <pre id="mediaSnippet"></pre>
        </div>
      </div>

      <div class="grid2 media-notes">
        <article class="tile guide">
          <h3>Images, in detail</h3>
          <p>Optional fields: <code>n</code>, <code>aspect_ratio</code> (or an OpenAI-style
          <code>size</code> such as <code>"1024x1024"</code>, mapped to an aspect),
          <code>resolution</code>, <code>quality</code>, <code>style</code>,
          <code>transparent_background</code>, <code>user</code> and
          <code>response_format</code> — <code>"url"</code> (default) or <code>"b64_json"</code>.
          You get <code>{created, model, data: [{url}], text}</code> back. Edits take
          <code>image</code> or <code>images</code> as public URLs or data URLs in JSON, or
          multipart file parts named <code>image</code>. Generated links can expire, so save
          anything you want to keep.</p>
        </article>
        <article class="tile guide">
          <h3>Video jobs, in detail</h3>
          <p>Optional fields: <code>duration</code> (seconds), <code>aspect_ratio</code>,
          <code>resolution</code>, <code>image</code> / <code>images</code> /
          <code>reference_images</code>, <code>audio</code> and <code>user</code>. By default you
          get <code>202 {id: "vid_…", status: "queued"}</code> and poll
          <code>GET /v1/videos/{id}</code> every few seconds; <code>"wait": true</code> blocks
          instead (with <code>wait_timeout</code>). Jobs are stored on this machine and visible
          to any valid key on this local gateway. The playground keeps video snippet-only —
          <a href="/chat">/chat</a> has the full progress UI, inline player and download.</p>
        </article>
      </div>

      <h3 class="subhead">Plans — detected automatically, per account</h3>
      <p class="sec-sub">Each connected Gemini account is checked for its Google AI plan —
      <strong>Free, Plus, Pro, Ultra</strong>, or <strong>Unknown</strong> when the evidence is
      not strong enough to call it. Detection is best effort and conservative: upsell text never
      promotes a Free account, a clear upstream paywall is remembered for that capability, and a
      success on a gated feature confirms it. Requests route to the lowest sufficient plan first,
      so a Pro account is not spent on work a Free one can do; Unknown accounts are still tried
      when no known-capable account exists, never locked out on a failed detection. If detection
      stays Unknown (or gets it wrong), set the plan by hand on the account card in the
      <a href="/dashboard">dashboard</a> — Auto, Free, Plus, Pro or Ultra — and Renew re-detects.</p>

      <div class="table-wrap">
        <table class="plans">
          <thead><tr><th>Plan</th><th>Chat</th><th>Images</th><th>Video</th></tr></thead>
          <tbody>
            <tr><td>Free</td><td>Standard models</td>
              <td>Nano Banana 3, up to 4 at once, 1K. No Nano Banana Pro.</td>
              <td>No Omni video.</td></tr>
            <tr><td>Plus</td><td>Higher limits</td>
              <td>Higher limits; Nano Banana Pro access may vary.</td>
              <td>Uncertain — may vary, so nothing is promised here.</td></tr>
            <tr><td>Pro</td><td>Pro chat models</td>
              <td>Nano Banana Pro, up to 10 at once, 2K (4K/8K upscale where the model supports it).</td>
              <td>Gemini Omni up to 10 seconds.</td></tr>
            <tr><td>Ultra</td><td>Highest limits</td>
              <td>Best tiers and resolutions.</td>
              <td>Gemini Omni up to 15 seconds.</td></tr>
            <tr><td>Unknown</td><td>Attempted, with a warning</td>
              <td>Attempted — never locked out on failed detection alone.</td>
              <td>Attempted; set the plan manually if you know it.</td></tr>
          </tbody>
        </table>
      </div>

      <div class="plan-examples">
        <div>
          <div class="code">
            <div class="code-head"><span class="dots"><i></i><i></i><i></i></span>
              <span class="code-title">GET /v1/plan · Authorization: Bearer YOUR_API_KEY</span></div>
<pre>{
  "best_plan": "pro",
  "plans": { "free": 1, "plus": 0, "pro": 1, "ultra": 0, "unknown": 0 },
  "accounts_total": 2,
  "accounts_healthy": 2,
  "limits": {
    "max_images": 10,
    "max_video_seconds": 10,
    "image_resolutions": ["1K", "2K"],
    "video": true,
    "nano_banana_pro": true
  }
}</pre>
          </div>
          <p class="cap">The shape — your values come from the accounts actually connected.
          <span class="mono">GET /v1/models</span> carries the per-model side:
          <span class="mono">required_plan</span>, <span class="mono">plan_limits</span>,
          <span class="mono">available</span> (null means unknown, not locked) and a plain
          <span class="mono">lock_reason</span> such as “Needs Google AI Pro — connected
          accounts: Free”.</p>
        </div>
        <div>
          <div class="code">
            <div class="code-head"><span class="dots"><i></i><i></i><i></i></span>
              <span class="code-title">auto_fallback · opt-in, never silent</span></div>
<pre># in the request body:
{ "model": "nano-banana-pro", "n": 10, "auto_fallback": true }

# added to the response when a substitution happened:
"fallback": {
  "requested_model": "nano-banana-pro",
  "used_model": "nano-banana-3",
  "reason": "Nano Banana Pro needs Google AI Pro",
  "clamped": { "n": 4 }
}</pre>
          </div>
          <p class="cap">Without <span class="mono">auto_fallback</span> (the default), a model or
          option over your best connected plan — too many images, too long a clip, too high a
          resolution — is a clear JSON error naming the limit and the plan it needs. With it, the
          best available model is substituted and options are clamped, and the response always
          reports exactly what changed.</p>
        </div>
      </div>

      <div class="limits-note">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 16v-5M12 8h.01"/></svg>
        <span><strong>The honest limits.</strong> Generation runs on your signed-in Gemini
        account, so it depends on that account being connected and healthy, and on its plan
        limits: Omni video needs a paid Google AI plan, and Veo lives in Flow and the Gemini API,
        so it may not be reachable through Gemini Web cookies at all. Plan detection reads
        upstream markers that Google can change at any time, and Google sets the real limits —
        the table above is the best-known map, upstream is the final judge. When something is not
        available you get a clear error naming the likely cause, never fake media: nothing here
        invents an image, a clip or a plan.</span>
      </div>
    </section>

    <section id="endpoints">
      <div class="sec-head"><span class="n">05</span><h2>Endpoint reference</h2></div>
      <p class="sec-sub">Live from <a href="/openapi.json">/openapi.json</a>, so it always matches
      the server you are running. Hover a row to copy its path.</p>
      <div id="endpointList"><p class="skeleton">Loading /openapi.json…</p></div>
    </section>

    <section id="skills">
      <div class="sec-head"><span class="n">06</span><h2>Skills &amp; tool calling</h2></div>
      <p class="sec-sub">Beyond plain chat, the gateway can fetch the web, fan work out to
      sub-agents, and hand the model your own functions. Each card loads the matching
      call into the playground.</p>
      <div class="grid3">
        <article class="tile">
          <span class="ic"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="5" r="3"/><circle cx="5" cy="19" r="3"/><circle cx="19" cy="19" r="3"/><path d="M12 8v4M12 12 6.5 16.5M12 12l5.5 4.5"/></svg></span>
          <h3>Delegate to sub-agents</h3>
          <span class="route">POST /v1/skills/delegate</span>
          <p>Send a list of subtasks and let several agents work them in parallel, then
          collect one combined answer. In the playground, write one subtask per line.</p>
          <button class="btn ghost small" type="button" onclick="tryCall('skill-delegate')">Try delegate</button>
        </article>
        <article class="tile">
          <span class="ic"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15.3 15.3 0 0 1 0 20 15.3 15.3 0 0 1 0-20z"/></svg></span>
          <h3>Fetch a web page</h3>
          <span class="route">POST /v1/skills/web-fetch</span>
          <p>Pull a public URL into clean text your prompts can use. Private and loopback
          addresses are refused, so the skill can never reach inside your network.</p>
          <button class="btn ghost small" type="button" onclick="tryCall('skill-web-fetch')">Try web-fetch</button>
        </article>
        <article class="tile">
          <span class="ic"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a4.5 4.5 0 0 0-6 6L3 18v3h3l5.7-5.7a4.5 4.5 0 0 0 6-6L14 13l-3-3 3.7-3.7z"/></svg></span>
          <h3>Your own tools</h3>
          <span class="route">POST /v1/chat/completions · tools</span>
          <p>Pass OpenAI-style <code>tools</code> and the model answers with
          <code>tool_calls</code> — skills can join in too. The playground ships a
          <code>get_weather</code> example; list everything with <code>GET /v1/skills</code>.</p>
          <button class="btn ghost small" type="button" onclick="tryCall('chat-tools')">Try tool calling</button>
        </article>
      </div>
    </section>

    <section id="guides">
      <div class="sec-head"><span class="n">07</span><h2>Attachments, keys &amp; routing</h2></div>
      <div class="grid2">
        <article class="tile guide">
          <h3>Attachments</h3>
          <p>Chat content parts accept <code>image_url</code>, <code>video_url</code>,
          <code>file</code> / <code>input_file</code> / <code>document</code> /
          <code>file_url</code> (PDF uploaded; txt/md/csv/json/code inlined into the prompt) and
          <code>input_audio</code> (mp3/wav/ogg/m4a), as base64 data URLs or public URLs.
          Private/loopback URLs are refused, and oversize or unsupported files get a clear 400.</p>
        </article>
        <article class="tile guide">
          <h3>Keys, limits, routing</h3>
          <p>Dashboard-created keys can carry a model allowlist, requests-per-minute, a daily budget and an
          expiry (403/429/401 with a JSON error). Send <code>"user": "someone"</code> and set the account
          strategy to <code>affinity</code> to keep one client on one Gemini account.</p>
        </article>
      </div>
    </section>

    <footer>
      <span>Gemweb2api — Gemini Web, as an API. This page talks only to your local server.</span>
      <span><a href="/dashboard">Dashboard</a> · <a href="/chat">Chat</a> · <a href="/openapi.json">openapi.json</a></span>
    </footer>
   </div>
  </main>
</div>

<script>
const KEY = 'gw2a_api_key';
const $ = (id) => document.getElementById(id);
const origin = location.origin;
let snippetKind = 'powershell';
$('apiKey').value = localStorage.getItem(KEY) || '';
$('baseUrl').value = origin + '/v1';
$('baseUrlChip').textContent = origin + '/v1';
$('apiKey').addEventListener('change', () => { localStorage.setItem(KEY, $('apiKey').value.trim()); loadModels(); });
$('modelSelect').addEventListener('change', () => showSnippet(snippetKind));
function esc(s){ return String(s==null?'':s).replace(/[&<>"]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function headers(){ const h = {'Content-Type':'application/json'}; const k = $('apiKey').value.trim(); if(k) h['Authorization'] = 'Bearer ' + k; return h; }

/* --- theme (shared 'gw2a_theme' key; head script applied it before paint) --- */
function syncThemeLabel(){
  $('themeLabel').textContent = document.documentElement.dataset.theme === 'light' ? 'Dark theme' : 'Light theme';
}
function toggleTheme(){
  const next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
  document.documentElement.dataset.theme = next;
  try{ localStorage.setItem('gw2a_theme', next); }catch(e){}
  syncThemeLabel();
}
syncThemeLabel();

/* --- small copy helpers (never copy a key: only the base URL, a path, or visible output) --- */
async function copyText(text, btn){
  try{
    await navigator.clipboard.writeText(text);
    if(btn){ const old = btn.innerHTML; btn.textContent = 'Copied'; setTimeout(() => { btn.innerHTML = old; }, 1400); }
  }catch(e){ if(btn) btn.textContent = 'Select it'; }
}
function copyBaseUrl(btn){ copyText($('baseUrl').value, btn); }
function copyOutput(btn){ copyText($('output').textContent, btn); }
function tryCall(mode){
  $('mode').value = mode;
  document.getElementById('playground').scrollIntoView({behavior:'smooth', block:'start'});
  $('prompt').focus({preventScroll:true});
}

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
function endpointGroup(path){
  if(path.indexOf('/v1/images') === 0 || path.indexOf('/v1/videos') === 0) return 'Images & video';
  if(path === '/v1/plan') return 'Chat & models';
  if(path.indexOf('/v1/skills') === 0) return 'Skills';
  if(path.indexOf('/v1/') === 0) return 'Chat & models';
  if(path.indexOf('/admin') === 0) return 'Admin';
  return 'Server & pages';
}
async function loadEndpoints(){
  try{
    const spec = await (await fetch('/openapi.json')).json();
    const order = ['Chat & models', 'Images & video', 'Skills', 'Admin', 'Server & pages'];
    const groups = {};
    Object.keys(spec.paths).sort().forEach(path=>{
      Object.keys(spec.paths[path]).forEach(method=>{
        const m = method.toUpperCase();
        const cls = ['GET','POST','PUT','PATCH','DELETE'].indexOf(m) >= 0 ? 'm-' + m.toLowerCase() : 'm-other';
        const row = '<div class="ep"><span class="method ' + cls + '">' + esc(m) + '</span>' +
          '<span class="path">' + esc(path) + '</span>' +
          '<span class="what">' + esc(spec.paths[path][method].summary||'') + '</span>' +
          '<button class="icon-btn" type="button" data-path="' + esc(path) + '" onclick="copyText(this.dataset.path, this)" aria-label="Copy path ' + esc(path) + '">Copy</button></div>';
        const g = endpointGroup(path);
        (groups[g] = groups[g] || []).push(row);
      });
    });
    $('endpointList').innerHTML = order.filter(g=>groups[g]).map(g=>
      '<div class="ep-group"><h3>' + esc(g) + '</h3>' + groups[g].join('') + '</div>').join('')
      || '<p class="skeleton">The spec lists no endpoints.</p>';
  }catch(e){ $('endpointList').innerHTML = '<p class="skeleton">Could not load /openapi.json.</p>'; }
}
const IMAGE_MODELS = ['nano-banana-3','nano-banana-pro','nano-banana-2.1','nano-banana-2',
  'nano-banana-2-lite','nano-banana','imagen-4'];
function requestFor(stream){
  const mode = $('mode').value, model = $('modelSelect').value, text = $('prompt').value.trim();
  if(mode === 'models') return {method:'GET', url:'/v1/models'};
  if(mode === 'skills') return {method:'GET', url:'/v1/skills'};
  if(mode === 'skill-web-fetch') return {method:'POST', url:'/v1/skills/web-fetch', body:{args:{url:text}}};
  if(mode === 'skill-delegate') return {method:'POST', url:'/v1/skills/delegate',
    body:{model:model, args:{subtasks:text.split('\n').filter(Boolean).map(t=>({task:t}))}}};
  if(mode === 'image') return {method:'POST', url:'/v1/images/generations', media:'image',
    body:{model: IMAGE_MODELS.indexOf(model) >= 0 ? model : 'nano-banana-3',
          prompt:text, n:1, response_format:'url'}};
  const body = {model:model, messages:[{role:'user', content:text}], stream:!!stream};
  if(mode === 'chat-tools') body.tools = [{type:'function', function:{name:'get_weather',
    description:'Get the weather for a city',
    parameters:{type:'object', properties:{city:{type:'string'}}, required:['city']}}}];
  return {method:'POST', url:'/v1/chat/completions', body:body, stream:!!stream};
}
async function run(stream){
  const req = requestFor(stream);
  $('output').textContent = '…';
  $('outputMedia').innerHTML = '';
  $('status').className = 'running';
  $('status').textContent = req.method + ' ' + req.url;
  $('outputCode').classList.add('running');
  $('sendBtn').disabled = $('streamBtn').disabled = true;
  const started = Date.now();
  try{
    const res = await fetch(req.url, {method:req.method, headers:headers(),
      body: req.body ? JSON.stringify(req.body) : undefined});
    $('status').className = res.ok ? 'done' : 'failed';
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
      $('status').innerHTML = req.method + ' ' + esc(req.url) + ' → HTTP ' + res.status +
        ' · streaming finished in ' + (Date.now()-started) + ' ms';
      return;
    }
    const text = await res.text();
    let parsed = null;
    try{ parsed = JSON.parse(text); $('output').textContent = JSON.stringify(parsed, null, 2); }
    catch(e){ $('output').textContent = text; }
    if(req.media === 'image' && res.ok && parsed) renderOutputImages(parsed);
    if(!res.ok) $('output').textContent = 'HTTP ' + res.status + '\n' + $('output').textContent;
  }catch(e){
    $('status').className = 'failed';
    $('status').textContent = req.method + ' ' + req.url + ' → failed';
    $('output').innerHTML = '<span class="err">Request failed: ' + esc(e && e.message ? e.message : e) + '</span>';
  }finally{
    $('sendBtn').disabled = $('streamBtn').disabled = false;
    $('outputCode').classList.remove('running');
  }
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

/* Safe, tiny syntax highlighter for our own generated snippets only.
   It tokenises the RAW text and esc()s every segment before wrapping it,
   so nothing unescaped can reach innerHTML, and stripping the spans
   gives back the snippet character-for-character (Copy stays exact).
   Comments are whole lines starting with # — deliberately no // rule,
   so http:// URLs are never mistaken for comments. */
function highlightCode(src){
  const re = /("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|(\$[A-Za-z_]\w*)|\b(Invoke-RestMethod|ConvertTo-Json|OpenAI|curl|from|import|const|let|await|new|return|true|false|null|print|fetch|console|JSON)\b|(\b\d+(?:\.\d+)?\b)|(\s-[A-Za-z][\w-]*)/g;
  return String(src).split('\n').map(line=>{
    if(/^\s*#/.test(line)) return '<span class="tok-com">' + esc(line) + '</span>';
    let out = '', last = 0, m;
    re.lastIndex = 0;
    while((m = re.exec(line)) !== null){
      out += esc(line.slice(last, m.index));
      const cls = m[1] ? 'tok-str' : m[2] ? 'tok-var' : m[3] ? 'tok-kw' : m[4] ? 'tok-num' : 'tok-flag';
      if(m[5]){ out += esc(m[0].charAt(0)) + '<span class="' + cls + '">' + esc(m[0].slice(1)) + '</span>'; }
      else out += '<span class="' + cls + '">' + esc(m[0]) + '</span>';
      last = m.index + m[0].length;
      if(m[0].length === 0) re.lastIndex++;
    }
    return out + esc(line.slice(last));
  }).join('\n');
}
const SNIPPET_FILES = {powershell:'request.ps1', curl:'request.sh', python:'request.py', js:'request.js'};
function showSnippet(kind){
  snippetKind = kind;
  $('snippet').innerHTML = highlightCode(snippets()[kind]);
  $('snippetTitle').textContent = SNIPPET_FILES[kind] || 'request';
  document.querySelectorAll('[data-snip]').forEach(b=>{
    b.setAttribute('aria-selected', b.dataset.snip === kind ? 'true' : 'false');
  });
  $('copied').textContent = '';
}
async function copySnippet(){
  try{ await navigator.clipboard.writeText($('snippet').textContent); $('copied').textContent = 'Copied.'; }
  catch(e){ $('copied').textContent = 'Copy blocked by the browser — select the text instead.'; }
}


/* --- playground image output: scheme-checked URLs only, everything esc()d.
   http/https and raster data:image URLs render; anything else (javascript:,
   data:text/html, SVG data URLs, quoted/whitespace tricks) is dropped and
   the raw JSON below still shows exactly what the server sent. --- */
function safeImageUrl(u){
  if(typeof u !== 'string') return '';
  u = u.trim();
  if(/^https?:\/\/[^\s"'<>]+$/i.test(u)) return u;
  if(/^data:image\/(png|jpe?g|gif|webp|avif);base64,[A-Za-z0-9+/=]+$/i.test(u)) return u;
  return '';
}
function renderOutputImages(j){
  const items = (j && Array.isArray(j.data)) ? j.data : [];
  const figs = [];
  items.forEach((item, i)=>{
    let url = item ? safeImageUrl(item.url) : '';
    if(!url && item && typeof item.b64_json === 'string' && /^[A-Za-z0-9+/=]+$/.test(item.b64_json.trim())){
      url = 'data:image/png;base64,' + item.b64_json.trim();
    }
    if(!url) return;
    const open = /^https?:/i.test(url)
      ? ' · <a href="' + esc(url) + '" target="_blank" rel="noopener noreferrer">open full size</a>' : '';
    figs.push('<figure><img src="' + esc(url) + '" alt="Generated image ' + (i+1) + '" loading="lazy">' +
      '<figcaption>Image ' + (i+1) + open + '</figcaption></figure>');
  });
  $('outputMedia').innerHTML = figs.join('');
}

/* --- image / video snippets: same pattern as the chat snippets above
   (this server's origin, YOUR_API_KEY placeholder, the safe highlighter,
   copy via textContent so what you paste is character-exact). --- */
let mediaSnippetKind = 'powershell';
let mediaSnippetCall = 'image';
function mediaSnippets(){
  const img = origin + '/v1/images/generations';
  const edit = origin + '/v1/images/edits';
  const vid = origin + '/v1/videos/generations';
  const prompt = 'A faceted glass fox in a neon city at dusk, cinematic light';
  return {
image: {
powershell: [
'$headers = @{ Authorization = "Bearer YOUR_API_KEY"; "Content-Type" = "application/json" }',
'$body = @{',
'  model = "nano-banana-3"',
'  prompt = "' + prompt + '"',
'  n = 2',
'  aspect_ratio = "16:9"',
'  response_format = "url"',
'} | ConvertTo-Json -Depth 5',
'$result = Invoke-RestMethod -Method Post -Uri "' + img + '" -Headers $headers -Body $body',
'$result.data | ForEach-Object { $_.url }',
'',
'# Nano Banana 3 is the default image model; omit model and you still get it.'].join('\n'),
curl: [
'curl ' + img + ' \\',
'  -H "Authorization: Bearer YOUR_API_KEY" \\',
'  -H "Content-Type: application/json" \\',
'  -d \'{"model":"nano-banana-3","prompt":"' + prompt + '","n":2,"aspect_ratio":"16:9","response_format":"url"}\'',
'',
'# -> {"created": ..., "model": "nano-banana-3", "data": [{"url": "..."}], "text": "..."}'].join('\n'),
python: [
'# pip install requests',
'import requests',
'',
'r = requests.post(',
'    "' + img + '",',
'    headers={"Authorization": "Bearer YOUR_API_KEY"},',
'    json={',
'        "model": "nano-banana-3",',
'        "prompt": "' + prompt + '",',
'        "n": 2,',
'        "aspect_ratio": "16:9",',
'        "response_format": "url",',
'    },',
'    timeout=300,',
')',
'r.raise_for_status()',
'print([item["url"] for item in r.json()["data"]])'].join('\n'),
js: [
'const res = await fetch("' + img + '", {',
'  method: "POST",',
'  headers: { "Authorization": "Bearer YOUR_API_KEY", "Content-Type": "application/json" },',
'  body: JSON.stringify({',
'    model: "nano-banana-3",',
'    prompt: "' + prompt + '",',
'    n: 2,',
'    aspect_ratio: "16:9",',
'    response_format: "url",',
'  }),',
'});',
'const data = await res.json();',
'if (!res.ok) throw new Error(data.error?.message || ("HTTP " + res.status));',
'console.log(data.data.map(item => item.url));'].join('\n')},
edit: {
powershell: [
'# image is a public URL or a data:image/png;base64,... string.',
'# Use images = @("...", "...") for several inputs; multipart file parts work too.',
'$headers = @{ Authorization = "Bearer YOUR_API_KEY"; "Content-Type" = "application/json" }',
'$body = @{',
'  model = "nano-banana-3"',
'  prompt = "Keep the fox exactly as it is, turn the sky into a violet aurora"',
'  image = "YOUR_IMAGE_URL_OR_DATA_URL"',
'  n = 1',
'  response_format = "url"',
'} | ConvertTo-Json -Depth 5',
'$result = Invoke-RestMethod -Method Post -Uri "' + edit + '" -Headers $headers -Body $body',
'$result.data | ForEach-Object { $_.url }'].join('\n'),
curl: [
'# image is a public URL or a data:image/png;base64,... string.',
'curl ' + edit + ' \\',
'  -H "Authorization: Bearer YOUR_API_KEY" \\',
'  -H "Content-Type: application/json" \\',
'  -d \'{"model":"nano-banana-3","prompt":"Keep the fox exactly as it is, turn the sky into a violet aurora","image":"YOUR_IMAGE_URL_OR_DATA_URL","n":1,"response_format":"url"}\''].join('\n'),
python: [
'# pip install requests',
'import requests',
'',
'r = requests.post(',
'    "' + edit + '",',
'    headers={"Authorization": "Bearer YOUR_API_KEY"},',
'    json={',
'        "model": "nano-banana-3",',
'        "prompt": "Keep the fox exactly as it is, turn the sky into a violet aurora",',
'        "image": "YOUR_IMAGE_URL_OR_DATA_URL",',
'        "n": 1,',
'        "response_format": "url",',
'    },',
'    timeout=300,',
')',
'r.raise_for_status()',
'print([item["url"] for item in r.json()["data"]])'].join('\n'),
js: [
'const res = await fetch("' + edit + '", {',
'  method: "POST",',
'  headers: { "Authorization": "Bearer YOUR_API_KEY", "Content-Type": "application/json" },',
'  body: JSON.stringify({',
'    model: "nano-banana-3",',
'    prompt: "Keep the fox exactly as it is, turn the sky into a violet aurora",',
'    image: "YOUR_IMAGE_URL_OR_DATA_URL",',
'    n: 1,',
'    response_format: "url",',
'  }),',
'});',
'const data = await res.json();',
'if (!res.ok) throw new Error(data.error?.message || ("HTTP " + res.status));',
'console.log(data.data.map(item => item.url));'].join('\n')},
video: {
powershell: [
'$headers = @{ Authorization = "Bearer YOUR_API_KEY"; "Content-Type" = "application/json" }',
'$body = @{',
'  model = "gemini-omni-1.2-flash"',
'  prompt = "A glass fox trotting through a neon city, rain reflections, slow dolly"',
'  duration = 8',
'  aspect_ratio = "16:9"',
'  audio = $true',
'} | ConvertTo-Json -Depth 5',
'$job = Invoke-RestMethod -Method Post -Uri "' + vid + '" -Headers $headers -Body $body',
'while ($job.status -in @("queued", "running")) {',
'  Start-Sleep -Seconds 5',
'  $job = Invoke-RestMethod -Method Get -Uri ("' + origin + '/v1/videos/" + $job.id) -Headers $headers',
'}',
'if ($job.status -eq "succeeded") { $job.data[0].url } else { $job.error.message }',
'',
'# Prefer one blocking call? Add wait = $true to the body instead of polling.'].join('\n'),
curl: [
'# 1. Create the job (202, with an id like vid_...)',
'curl ' + vid + ' \\',
'  -H "Authorization: Bearer YOUR_API_KEY" \\',
'  -H "Content-Type: application/json" \\',
'  -d \'{"model":"gemini-omni-1.2-flash","prompt":"A glass fox trotting through a neon city, rain reflections, slow dolly","duration":8,"aspect_ratio":"16:9","audio":true}\'',
'',
'# 2. Poll every few seconds until status is succeeded or failed',
'curl ' + origin + '/v1/videos/vid_YOUR_JOB_ID \\',
'  -H "Authorization: Bearer YOUR_API_KEY"',
'',
'# succeeded -> {"status": "succeeded", "data": [{"url": "..."}], "error": null}'].join('\n'),
python: [
'# pip install requests',
'import time',
'',
'import requests',
'',
'headers = {"Authorization": "Bearer YOUR_API_KEY"}',
'r = requests.post(',
'    "' + vid + '",',
'    headers=headers,',
'    json={',
'        "model": "gemini-omni-1.2-flash",',
'        "prompt": "A glass fox trotting through a neon city, rain reflections, slow dolly",',
'        "duration": 8,',
'        "aspect_ratio": "16:9",',
'        "audio": True,',
'    },',
'    timeout=60,',
')',
'r.raise_for_status()',
'job = r.json()',
'while job["status"] in ("queued", "running"):',
'    time.sleep(5)',
'    job = requests.get(',
'        "' + origin + '/v1/videos/" + job["id"], headers=headers, timeout=60',
'    ).json()',
'print(job["data"][0]["url"] if job["status"] == "succeeded" else job["error"])'].join('\n'),
js: [
'const headers = { "Authorization": "Bearer YOUR_API_KEY", "Content-Type": "application/json" };',
'const created = await fetch("' + vid + '", {',
'  method: "POST",',
'  headers,',
'  body: JSON.stringify({',
'    model: "gemini-omni-1.2-flash",',
'    prompt: "A glass fox trotting through a neon city, rain reflections, slow dolly",',
'    duration: 8,',
'    aspect_ratio: "16:9",',
'    audio: true,',
'  }),',
'});',
'let job = await created.json();',
'if (!created.ok) throw new Error(job.error?.message || ("HTTP " + created.status));',
'while (job.status === "queued" || job.status === "running") {',
'  await new Promise(resolve => setTimeout(resolve, 5000));',
'  job = await (await fetch("' + origin + '/v1/videos/" + job.id, { headers })).json();',
'}',
'console.log(job.status === "succeeded" ? job.data[0].url : job.error);'].join('\n')}};
}
const MEDIA_SNIPPET_NAMES = {image:'create-image', edit:'edit-image', video:'create-video'};
const MEDIA_SNIPPET_EXTS = {powershell:'.ps1', curl:'.sh', python:'.py', js:'.js'};
function renderMediaSnippet(){
  $('mediaSnippet').innerHTML = highlightCode(mediaSnippets()[mediaSnippetCall][mediaSnippetKind]);
  $('mediaSnippetTitle').textContent =
    (MEDIA_SNIPPET_NAMES[mediaSnippetCall] || 'media') + (MEDIA_SNIPPET_EXTS[mediaSnippetKind] || '');
  document.querySelectorAll('[data-media-snip]').forEach(b=>{
    b.setAttribute('aria-selected', b.dataset.mediaSnip === mediaSnippetKind ? 'true' : 'false');
  });
  document.querySelectorAll('[data-media-call]').forEach(b=>{
    b.setAttribute('aria-selected', b.dataset.mediaCall === mediaSnippetCall ? 'true' : 'false');
  });
  $('mediaCopied').textContent = '';
}
function showMediaSnippet(kind){ mediaSnippetKind = kind; renderMediaSnippet(); }
function showMediaCall(call){ mediaSnippetCall = call; renderMediaSnippet(); }
async function copyMediaSnippet(){
  try{ await navigator.clipboard.writeText($('mediaSnippet').textContent); $('mediaCopied').textContent = 'Copied.'; }
  catch(e){ $('mediaCopied').textContent = 'Copy blocked by the browser — select the text instead.'; }
}

/* sidebar scrollspy */
if('IntersectionObserver' in window){
  const links = {};
  document.querySelectorAll('[data-spy]').forEach(a=>{ links[a.dataset.spy] = a; });
  const spy = new IntersectionObserver(entries=>{
    entries.forEach(en=>{
      if(!en.isIntersecting) return;
      Object.keys(links).forEach(k=>links[k].classList.toggle('active', k === en.target.id));
    });
  }, {rootMargin:'-18% 0px -72% 0px'});
  Object.keys(links).forEach(id=>{ const s = document.getElementById(id); if(s) spy.observe(s); });
}
showSnippet('powershell');
renderMediaSnippet();
loadModels();
loadEndpoints();
</script>
</body>
</html>
"""


CHAT_HTML = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gemweb2api — Chat</title>
<link rel="manifest" href="/manifest.webmanifest">
<meta name="theme-color" content="#07090f">
<script>
/* Apply the stored (or system) theme before first paint — no flash. */
(function(){
  var t = null;
  try{ t = localStorage.getItem('gw2a_theme'); }catch(e){}
  if(t !== 'light' && t !== 'dark'){
    t = (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches) ? 'light' : 'dark';
  }
  document.documentElement.setAttribute('data-theme', t);
})();
</script>
<style>
:root{
  --bg:#07090f; --bg2:#0b0e17; --panel:rgba(255,255,255,.035); --panel-solid:#10141f;
  --panel2:rgba(255,255,255,.06); --border:rgba(255,255,255,.09); --border-strong:rgba(255,255,255,.16);
  --text:#eef1f8; --muted:#9aa5bb; --faint:#68738c; --accent:#5b8cff; --violet:#9b72f2;
  --teal:#2dd4bf; --green:#34d399; --red:#fb7185; --amber:#fbbf24;
  --grad:linear-gradient(135deg,#4f8cff,#9b72f2 55%,#2dd4bf);
  --shadow:0 18px 50px rgba(0,0,0,.45); --shadow-sm:0 6px 24px rgba(0,0,0,.30);
  --r:16px; --r-sm:11px; --code-bg:#0a0d16;
  --sidebar:rgba(10,13,22,.74); --glass:rgba(16,20,31,.78);
  --user-bg:linear-gradient(135deg,rgba(79,140,255,.22),rgba(155,114,242,.18));
  --user-border:rgba(120,150,255,.28);
  --glow-a:rgba(79,140,255,.13); --glow-b:rgba(155,114,242,.11); --glow-c:rgba(45,212,191,.07);
  --ring:rgba(91,140,255,.22);
  --ease:cubic-bezier(.2,.7,.3,1);
}
[data-theme="light"]{
  --bg:#f4f6fb; --bg2:#eef1f8; --panel:rgba(255,255,255,.75); --panel-solid:#ffffff;
  --panel2:rgba(15,23,42,.05); --border:rgba(15,23,42,.10); --border-strong:rgba(15,23,42,.18);
  --text:#101627; --muted:#55617a; --faint:#8590a8; --accent:#3b6fe0; --violet:#7c4dff;
  --teal:#0d9488; --green:#059669; --red:#e11d48; --amber:#b45309;
  --shadow:0 18px 50px rgba(30,41,82,.13); --shadow-sm:0 6px 24px rgba(30,41,82,.09);
  --code-bg:#0d1220;
  --sidebar:rgba(255,255,255,.68); --glass:rgba(255,255,255,.86);
  --user-bg:linear-gradient(135deg,rgba(79,140,255,.16),rgba(155,114,242,.13));
  --user-border:rgba(91,120,235,.24);
  --glow-a:rgba(79,140,255,.10); --glow-b:rgba(155,114,242,.08); --glow-c:rgba(45,212,191,.06);
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%}
body{
  background:var(--bg); color:var(--text); display:flex; overflow:hidden;
  font:14px/1.55 "Segoe UI Variable Text","Segoe UI",-apple-system,BlinkMacSystemFont,Roboto,"Helvetica Neue",Arial,sans-serif;
  -webkit-font-smoothing:antialiased;
}
body::before{
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
  background:
    radial-gradient(720px 460px at 12% -8%, var(--glow-a), transparent 65%),
    radial-gradient(680px 440px at 92% -6%, var(--glow-b), transparent 65%),
    radial-gradient(760px 500px at 55% 112%, var(--glow-c), transparent 65%);
}
::selection{background:rgba(155,114,242,.35)}
*::-webkit-scrollbar{width:9px;height:9px}
*::-webkit-scrollbar-thumb{background:var(--border-strong);border-radius:99px;border:2px solid transparent;background-clip:content-box}
*::-webkit-scrollbar-track{background:transparent}
*{scrollbar-width:thin;scrollbar-color:var(--border-strong) transparent}
.mono{font-family:"Cascadia Code","Cascadia Mono",ui-monospace,Consolas,"SF Mono",Menlo,monospace}
.grad-text{background:var(--grad);-webkit-background-clip:text;background-clip:text;color:transparent}
.label-caps{font-size:11px;letter-spacing:.09em;text-transform:uppercase;color:var(--faint);font-weight:650}
button{font:inherit;cursor:pointer;color:inherit;background:none;border:none}
button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible,[tabindex]:focus-visible{
  outline:2px solid var(--accent);outline-offset:2px}
svg.ic{width:17px;height:17px;flex:none;stroke:currentColor;fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
.btn-primary{
  background:var(--grad);color:#fff;border-radius:var(--r-sm);padding:9px 16px;font-weight:600;
  box-shadow:0 8px 20px rgba(91,108,255,.28);display:inline-flex;align-items:center;gap:8px;
  transition:filter 180ms var(--ease),transform 180ms var(--ease),opacity 180ms var(--ease)}
.btn-primary:hover{filter:brightness(1.08)} .btn-primary:active{transform:scale(.98)}
.ghost{
  background:var(--panel2);border:1px solid var(--border);color:var(--text);border-radius:var(--r-sm);
  padding:7px 11px;font-size:12.5px;font-weight:550;display:inline-flex;align-items:center;gap:7px;
  justify-content:center;text-decoration:none;white-space:nowrap;
  transition:border-color 180ms var(--ease),background 180ms var(--ease),transform 180ms var(--ease)}
.ghost:hover{border-color:var(--border-strong)} .ghost:active{transform:scale(.98)}
.ghost svg.ic{width:14px;height:14px}
.ghost.danger{color:var(--red);border-color:rgba(251,113,133,.30);background:rgba(251,113,133,.08)}
.icon-btn{
  width:36px;height:36px;flex:none;display:inline-flex;align-items:center;justify-content:center;
  border-radius:11px;color:var(--muted);border:1px solid transparent;
  transition:background 180ms var(--ease),color 180ms var(--ease),border-color 180ms var(--ease)}
.icon-btn:hover{background:var(--panel2);color:var(--text);border-color:var(--border)}
input,select,textarea{
  background:var(--bg2);border:1px solid var(--border);color:var(--text);border-radius:var(--r-sm);
  padding:10px 12px;font:inherit;font-size:13.5px;outline:none;min-width:0;
  transition:border-color 180ms var(--ease),box-shadow 180ms var(--ease)}
input::placeholder,textarea::placeholder{color:var(--faint)}
input:focus,select:focus,textarea:focus{border-color:var(--accent);box-shadow:0 0 0 3px var(--ring)}
select{
  appearance:none;-webkit-appearance:none;padding-right:34px;cursor:pointer;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='%239aa5bb' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E");
  background-repeat:no-repeat;background-position:right 11px center}
select option{background:var(--panel-solid);color:var(--text)}

/* ---------- sidebar ---------- */
#sidebar{
  width:248px;flex:none;z-index:40;display:flex;flex-direction:column;min-height:0;
  background:var(--sidebar);border-right:1px solid var(--border);
  backdrop-filter:blur(20px) saturate(1.3);-webkit-backdrop-filter:blur(20px) saturate(1.3)}
.side-top{padding:18px 16px 12px;display:flex;flex-direction:column;gap:14px}
.logo-row{display:flex;align-items:center;gap:11px;padding:2px 4px}
.logo-tile{
  width:36px;height:36px;flex:none;border-radius:11px;display:grid;place-items:center;
  background:var(--panel2);border:1px solid var(--border-strong);box-shadow:var(--shadow-sm)}
.logo-tile svg{width:21px;height:21px}
.wordmark{font-size:16.5px;font-weight:730;letter-spacing:-.02em;line-height:1.1}
.logo-sub{font-size:11px;color:var(--faint);margin-top:1px}
#newChatBtn{width:100%;justify-content:center;padding:11px 16px;border-radius:13px;font-size:13.5px}
.search-wrap{position:relative}
.search-wrap svg.ic{position:absolute;left:11px;top:50%;transform:translateY(-50%);width:15px;height:15px;color:var(--faint);pointer-events:none}
#chatSearch{width:100%;padding:9px 44px 9px 34px;border-radius:12px;background:var(--panel2);font-size:13px}
.search-wrap kbd{
  position:absolute;right:9px;top:50%;transform:translateY(-50%);font:10.5px/1 inherit;color:var(--faint);
  border:1px solid var(--border);border-radius:6px;padding:3px 5px;background:var(--panel)}
#convList{flex:1;overflow-y:auto;padding:4px 10px 10px;min-height:90px}
.conv-group{padding:12px 8px 5px}
.conv{
  position:relative;display:flex;align-items:center;gap:6px;padding:8px 8px 8px 12px;border-radius:10px;
  cursor:pointer;color:var(--muted);transition:background 160ms var(--ease),color 160ms var(--ease)}
.conv:hover{background:var(--panel2);color:var(--text)}
.conv.active{
  color:var(--text);
  background:linear-gradient(90deg,rgba(79,140,255,.16),rgba(155,114,242,.10) 70%,rgba(45,212,191,.06))}
.conv.active::before{
  content:"";position:absolute;left:0;top:9px;bottom:9px;width:3px;border-radius:99px;background:var(--grad)}
.conv-main{flex:1;min-width:0}
.conv-title{font-size:13.5px;font-weight:550;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.conv-meta{font-size:11px;color:var(--faint);margin-top:1px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.conv-del{
  width:27px;height:27px;flex:none;display:grid;place-items:center;border-radius:8px;color:var(--faint);
  opacity:0;transition:opacity 160ms var(--ease),background 160ms var(--ease),color 160ms var(--ease)}
.conv:hover .conv-del,.conv:focus-within .conv-del{opacity:1}
.conv-del:hover{background:rgba(251,113,133,.14);color:var(--red)}
.conv-del svg.ic{width:14px;height:14px}
.conv-empty{color:var(--faint);font-size:12.5px;text-align:center;padding:22px 14px;line-height:1.6}
#chatTools{padding:10px 14px 12px;border-top:1px solid var(--border)}
#chatTools .label-caps{display:block;padding:0 2px 8px}
.tools-grid{display:grid;grid-template-columns:1fr 1fr;gap:7px}
.tools-grid .ghost{padding:7px 8px;font-size:12px}
.side-foot{padding:12px 14px 14px;border-top:1px solid var(--border);display:flex;flex-direction:column;gap:9px}
.key-row{position:relative}
#apiKey{width:100%;padding:9px 36px 9px 11px;font-size:12.5px;background:var(--panel2)}
#keyEye{position:absolute;right:3px;top:50%;transform:translateY(-50%);width:30px;height:30px}
#keyEye svg.ic{width:15px;height:15px}
.key-note{font-size:11px;color:var(--faint);padding:0 2px}
.side-nav{display:flex;gap:7px}
.side-nav a,.side-nav button{flex:1}
#themeBtn .ic-sun,#themeBtn .ic-moon{width:14px;height:14px}
[data-theme="dark"] #themeBtn .ic-moon{display:none}
[data-theme="light"] #themeBtn .ic-sun{display:none}
#backdrop{position:fixed;inset:0;z-index:35;background:rgba(4,6,12,.55);backdrop-filter:blur(3px);
  opacity:0;pointer-events:none;transition:opacity 200ms var(--ease)}

/* ---------- main / top bar ---------- */
main{flex:1;min-width:0;display:flex;flex-direction:column;position:relative;z-index:1}
#topbar{
  display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:12px 20px;
  border-bottom:1px solid var(--border);background:var(--panel);
  backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);position:relative;z-index:20}
#menuBtn{display:none}
.model-wrap{display:flex;align-items:center;gap:9px;min-width:0}
.model-spark{width:19px;height:19px;flex:none}
#modelSelect{
  font-size:14px;font-weight:650;letter-spacing:-.01em;padding:8px 34px 8px 12px;border-radius:12px;
  background-color:var(--panel2);max-width:250px}
.base-chip{
  display:none;align-items:center;gap:4px;max-width:330px;padding:4px 4px 4px 12px;border-radius:999px;
  background:var(--panel2);border:1px solid var(--border);color:var(--muted)}
.base-chip.show{display:inline-flex}
#modelBase{font-size:11.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.base-chip .icon-btn{width:27px;height:27px;border-radius:999px}
.base-chip .icon-btn svg.ic{width:13px;height:13px}
.top-spacer{flex:1}
.token-pill{
  display:none;align-items:center;gap:9px;padding:6px 12px;border-radius:999px;
  background:var(--panel2);border:1px solid var(--border);color:var(--muted);font-size:11.5px;
  font-variant-numeric:tabular-nums;white-space:nowrap}
.token-pill.show{display:inline-flex}
.token-track{width:54px;height:4px;border-radius:99px;background:var(--border);overflow:hidden;flex:none}
#tokenFill{height:100%;width:0;border-radius:99px;background:var(--grad);transition:width 300ms var(--ease)}
#systemBtn{position:relative;padding:8px 13px;border-radius:12px;font-size:13px}
#systemDot{width:7px;height:7px;border-radius:99px;background:var(--grad);display:none;flex:none}
#systemPanel{
  position:absolute;top:calc(100% + 10px);right:18px;width:min(430px,calc(100vw - 32px));z-index:30;
  background:var(--glass);border:1px solid var(--border-strong);border-radius:20px;box-shadow:var(--shadow);
  backdrop-filter:blur(22px) saturate(1.3);-webkit-backdrop-filter:blur(22px) saturate(1.3);
  padding:18px;display:none}
#systemPanel.open{display:block;animation:pop 200ms var(--ease)}
@keyframes pop{from{opacity:0;transform:translateY(-6px) scale(.985)}to{opacity:1;transform:none}}
#systemPanel h2{font-size:14.5px;font-weight:700;letter-spacing:-.02em;display:flex;align-items:center;gap:8px}
#systemPanel .panel-sub{color:var(--muted);font-size:12.5px;margin:3px 0 14px}
.panel-row{display:flex;gap:7px;flex-wrap:wrap;align-items:center;margin-bottom:12px}
#presetSelect{flex:1;min-width:150px;padding:8px 34px 8px 11px;font-size:13px}
#systemPrompt{width:100%;resize:vertical;min-height:84px;line-height:1.55;margin-top:6px}
.shortcut-note{color:var(--faint);font-size:11.5px;line-height:1.7;margin-top:12px}
.shortcut-note kbd{border:1px solid var(--border);border-bottom-width:2px;border-radius:5px;padding:0 5px;
  background:var(--panel2);color:var(--muted);font:10.5px/1.6 inherit}
#hint{
  display:none;width:min(780px,calc(100% - 48px));margin:16px auto 0;padding:13px 16px;border-radius:var(--r);
  background:linear-gradient(135deg,rgba(251,191,36,.10),rgba(155,114,242,.07));
  border:1px solid rgba(251,191,36,.32);font-size:13px;color:var(--text);
  align-items:flex-start;gap:11px;line-height:1.6}
#hint.show{display:flex}
#hint svg.ic{color:var(--amber);margin-top:2px}
#hint a{color:var(--accent);font-weight:600;text-decoration:none}
#hint a:hover{text-decoration:underline}

/* ---------- messages ---------- */
#messages{flex:1;overflow-y:auto;padding:30px 24px 18px;display:flex;flex-direction:column;gap:30px;scroll-behavior:auto}
#messages>*{width:100%;max-width:780px;margin:0 auto;flex:none}
.msg{animation:rise 220ms var(--ease)}
@keyframes rise{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.msg.user{display:flex;flex-direction:column;align-items:flex-end}
.user-bubble{
  max-width:78%;padding:12px 17px;border-radius:20px 20px 6px 20px;
  background:var(--user-bg);border:1px solid var(--user-border);
  font-size:15px;line-height:1.65;white-space:pre-wrap;word-break:break-word;box-shadow:var(--shadow-sm)}
.attach-tag{
  display:inline-flex;align-items:center;gap:6px;margin-top:9px;padding:4px 10px;border-radius:999px;
  background:var(--panel2);border:1px solid var(--border-strong);font-size:11.5px;color:var(--muted);
  white-space:normal;word-break:break-all}
.attach-tag svg.ic{width:12px;height:12px}
.msg.assistant{display:flex;gap:14px;align-items:flex-start}
.avatar{
  width:30px;height:30px;flex:none;border-radius:10px;display:grid;place-items:center;margin-top:1px;
  background:var(--panel2);border:1px solid var(--border)}
.avatar svg{width:17px;height:17px}
.msg-body{flex:1;min-width:0}
.msg .actions{display:flex;gap:3px;margin-top:8px;opacity:0;transition:opacity 160ms var(--ease)}
.msg:hover .actions,.msg:focus-within .actions{opacity:1}
@media(hover:none){.msg .actions{opacity:.75}}
.msg .actions button{
  display:inline-flex;align-items:center;gap:6px;padding:5px 9px;border-radius:8px;
  color:var(--faint);font-size:11.5px;font-weight:550;transition:background 160ms var(--ease),color 160ms var(--ease)}
.msg .actions button:hover{background:var(--panel2);color:var(--text)}
.msg .actions svg.ic{width:13px;height:13px}
.msg.error{
  display:flex;gap:12px;align-items:flex-start;padding:14px 16px;border-radius:var(--r);
  background:rgba(251,113,133,.08);border:1px solid rgba(251,113,133,.32);font-size:13.5px;line-height:1.6}
.msg.error svg.ic{color:var(--red);margin-top:2px}
.msg.error .err-title{font-weight:700;color:var(--red);font-size:12px;letter-spacing:.06em;text-transform:uppercase;margin-bottom:2px}
.empty{color:var(--muted);text-align:center;padding:48px 20px;font-size:14px}

/* markdown */
.md{font-size:15px;line-height:1.68;word-break:break-word}
.md>*+*{margin-top:14px}
.md h1,.md h2,.md h3,.md h4,.md h5,.md h6{letter-spacing:-.02em;line-height:1.3;font-weight:720}
.md h1{font-size:23px}.md h2{font-size:19.5px}.md h3{font-size:16.5px}.md h4,.md h5,.md h6{font-size:15px}
.md>*+h1,.md>*+h2,.md>*+h3{margin-top:26px}
.md ul,.md ol{padding-left:24px;display:flex;flex-direction:column;gap:6px}
.md li::marker{color:var(--violet);font-weight:650}
.md a{color:var(--accent);text-decoration:none;border-bottom:1px solid rgba(91,140,255,.35)}
.md a:hover{border-bottom-color:var(--accent)}
.md strong{font-weight:700}
.md hr{border:none;height:1px;background:linear-gradient(90deg,transparent,var(--border-strong),transparent)}
.md blockquote{
  padding:4px 0 4px 16px;color:var(--muted);border-left:3px solid transparent;
  border-image:var(--grad) 1}
.md code.inline{
  font-family:"Cascadia Code","Cascadia Mono",ui-monospace,Consolas,Menlo,monospace;font-size:12.8px;
  background:rgba(155,114,242,.13);border:1px solid rgba(155,114,242,.22);color:var(--text);
  padding:1.5px 6px;border-radius:7px;word-break:break-all}
.table-scroll{overflow-x:auto;border:1px solid var(--border);border-radius:var(--r-sm);background:var(--panel)}
.md table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
.md th{font-size:11px;letter-spacing:.09em;text-transform:uppercase;color:var(--faint);font-weight:650;
  text-align:left;padding:11px 14px;border-bottom:1px solid var(--border-strong);white-space:nowrap}
.md td{padding:10px 14px;border-bottom:1px solid var(--border);vertical-align:top}
.md tr:last-child td{border-bottom:none}
.md tbody tr:hover{background:var(--panel2)}
.codeblock{border-radius:14px;overflow:hidden;border:1px solid rgba(255,255,255,.10);background:var(--code-bg);box-shadow:var(--shadow-sm)}
.code-head{
  display:flex;align-items:center;justify-content:space-between;padding:7px 8px 7px 15px;
  background:rgba(255,255,255,.045);border-bottom:1px solid rgba(255,255,255,.08)}
.code-lang{font-size:11px;letter-spacing:.09em;text-transform:uppercase;color:#8b96b5;font-weight:650;
  display:inline-flex;align-items:center;gap:8px}
.code-lang::before{content:"";width:7px;height:7px;border-radius:99px;background:var(--grad)}
.code-copy{display:inline-flex;align-items:center;gap:6px;color:#9aa5bb;font-size:11.5px;font-weight:550;
  padding:5px 9px;border-radius:8px;transition:background 160ms var(--ease),color 160ms var(--ease)}
.code-copy:hover{background:rgba(255,255,255,.08);color:#eef1f8}
.code-copy svg.ic{width:13px;height:13px}
.codeblock pre{overflow-x:auto;padding:15px 17px}
.codeblock code{
  font-family:"Cascadia Code","Cascadia Mono",ui-monospace,Consolas,"SF Mono",Menlo,monospace;
  font-size:13px;line-height:1.65;color:#d7e0f5;white-space:pre}

/* streaming */
.typing{display:flex;align-items:center;gap:11px;padding:6px 0;color:var(--muted);font-size:13px}
.typing .spark-spin{width:19px;height:19px;animation:sparkPulse 1.3s var(--ease) infinite}
@keyframes sparkPulse{0%,100%{transform:scale(.82) rotate(0deg);opacity:.55}50%{transform:scale(1.08) rotate(22deg);opacity:1}}
.dots{display:inline-flex;gap:4px}
.dots i{width:6px;height:6px;border-radius:99px;background:var(--grad);animation:dotBounce 1.2s var(--ease) infinite}
.dots i:nth-child(2){animation-delay:.15s}.dots i:nth-child(3){animation-delay:.3s}
@keyframes dotBounce{0%,60%,100%{transform:translateY(0);opacity:.45}30%{transform:translateY(-4px);opacity:1}}
.stream-cursor{
  display:inline-block;width:8px;height:17px;margin-left:4px;vertical-align:-3px;border-radius:3px;
  background:var(--grad);animation:blink 900ms steps(1) infinite}
@keyframes blink{0%,55%{opacity:1}56%,100%{opacity:0}}

/* ---------- welcome ---------- */
.welcome{padding:5vh 0 10px;animation:rise 300ms var(--ease)}
.welcome-spark{width:58px;height:58px;margin-bottom:22px;filter:drop-shadow(0 10px 26px rgba(124,110,246,.45))}
.welcome h2{font-size:clamp(30px,4.6vw,42px);line-height:1.12;letter-spacing:-.035em;font-weight:740}
.welcome .lede{color:var(--muted);font-size:15px;margin-top:12px;max-width:560px;line-height:1.65}
.model-hint{
  display:inline-flex;align-items:center;gap:8px;margin-top:16px;padding:5px 12px 5px 9px;border-radius:999px;
  background:var(--panel2);border:1px solid var(--border);color:var(--muted);font-size:12px}
.model-hint .dot{width:7px;height:7px;border-radius:99px;background:var(--green);box-shadow:0 0 0 3px rgba(52,211,153,.18)}
.model-hint b{color:var(--text);font-weight:650}
.suggestions{display:grid;grid-template-columns:repeat(3,1fr);gap:11px;margin-top:34px}
.suggestion{
  text-align:left;padding:16px;border-radius:var(--r);background:var(--panel);border:1px solid var(--border);
  backdrop-filter:blur(10px);display:flex;flex-direction:column;gap:9px;min-height:118px;
  transition:border-color 180ms var(--ease),transform 180ms var(--ease),background 180ms var(--ease)}
.suggestion:hover{border-color:var(--border-strong);transform:translateY(-2px);background:var(--panel2)}
.suggestion:active{transform:scale(.99)}
.sug-ic{width:32px;height:32px;border-radius:10px;display:grid;place-items:center;flex:none}
.sug-ic svg.ic{width:16px;height:16px}
.sug-ic.blue{background:rgba(79,140,255,.14);color:var(--accent);border:1px solid rgba(79,140,255,.26)}
.sug-ic.violet{background:rgba(155,114,242,.14);color:var(--violet);border:1px solid rgba(155,114,242,.28)}
.sug-ic.teal{background:rgba(45,212,191,.12);color:var(--teal);border:1px solid rgba(45,212,191,.26)}
.sug-title{font-size:13.5px;font-weight:680;letter-spacing:-.01em}
.sug-text{font-size:12.5px;color:var(--muted);line-height:1.55}

/* ---------- composer ---------- */
#composerWrap{padding:6px 24px 14px;position:relative;z-index:10}
.composer-inner{max-width:780px;margin:0 auto}
#attachRow{margin-bottom:0}
#attachChip.show{margin-bottom:9px}
#attachChip{
  display:none;align-items:center;gap:11px;padding:8px 8px 8px 9px;border-radius:14px;max-width:100%;
  background:var(--glass);border:1px solid var(--border-strong);box-shadow:var(--shadow-sm);
  backdrop-filter:blur(16px);animation:rise 200ms var(--ease)}
#attachChip.show{display:inline-flex}
#attachThumb{width:38px;height:38px;flex:none;border-radius:10px;display:grid;place-items:center;overflow:hidden;
  background:linear-gradient(135deg,rgba(79,140,255,.16),rgba(155,114,242,.16));color:var(--violet);
  border:1px solid var(--border)}
#attachThumb img{width:100%;height:100%;object-fit:cover;display:block}
#attachName{font-size:12.5px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:420px}
.attach-kind{font-size:11px;color:var(--faint)}
#attachRemove{width:28px;height:28px;border-radius:9px}
#urlPanel{
  display:none;gap:8px;align-items:center;padding:9px;border-radius:16px;margin-bottom:9px;
  background:var(--glass);border:1px solid var(--border-strong);box-shadow:var(--shadow-sm);backdrop-filter:blur(16px)}
#urlPanel.open{display:flex;animation:rise 200ms var(--ease)}
#urlPanel svg.ic{color:var(--faint);margin-left:6px}
#attachUrl{flex:1;background:var(--panel2);font-size:13px}
#composer{
  background:var(--glass);border:1px solid var(--border-strong);border-radius:26px;box-shadow:var(--shadow);
  backdrop-filter:blur(22px) saturate(1.3);-webkit-backdrop-filter:blur(22px) saturate(1.3);
  padding:10px 10px 8px;transition:border-color 200ms var(--ease),box-shadow 200ms var(--ease)}
#composer:focus-within{
  border-color:rgba(110,140,255,.55);
  box-shadow:var(--shadow),0 0 0 3px var(--ring),0 12px 44px rgba(99,102,241,.16)}
#input{
  width:100%;border:none;background:transparent;resize:none;padding:8px 10px 4px;
  font-size:15px;line-height:1.6;max-height:208px;overflow-y:auto;box-shadow:none}
#input:focus{box-shadow:none;border:none}
.composer-bar{display:flex;align-items:center;gap:4px;padding-top:4px}
.composer-bar .icon-btn{border-radius:999px;width:37px;height:37px}
.composer-bar .icon-btn.on{background:linear-gradient(135deg,rgba(79,140,255,.18),rgba(155,114,242,.16));color:var(--text);border-color:var(--border-strong)}
.attach-hint{font-size:11.5px;color:var(--faint);margin-left:6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#sendBtn{
  margin-left:auto;width:39px;height:39px;flex:none;border-radius:999px;background:var(--grad);color:#fff;
  display:grid;place-items:center;box-shadow:0 8px 20px rgba(91,108,255,.35);
  transition:filter 180ms var(--ease),transform 180ms var(--ease),opacity 180ms var(--ease),background 180ms var(--ease)}
#sendBtn svg.ic{width:18px;height:18px;stroke-width:2.2}
#sendBtn:hover:not(:disabled){filter:brightness(1.1);transform:translateY(-1px)}
#sendBtn:active:not(:disabled){transform:scale(.94)}
#sendBtn:disabled{background:var(--panel2);color:var(--faint);box-shadow:none;cursor:default;border:1px solid var(--border)}
.composer-note{text-align:center;color:var(--faint);font-size:11.5px;margin-top:10px;line-height:1.6}
.composer-note kbd{border:1px solid var(--border);border-bottom-width:2px;border-radius:5px;padding:0 5px;
  background:var(--panel2);color:var(--muted);font:10.5px/1.6 inherit}
#toast{
  position:fixed;right:20px;bottom:20px;z-index:60;display:flex;align-items:center;gap:9px;
  padding:11px 15px;border-radius:13px;background:var(--glass);border:1px solid var(--border-strong);
  box-shadow:var(--shadow);backdrop-filter:blur(18px);font-size:13px;font-weight:550;
  opacity:0;transform:translateY(8px);pointer-events:none;transition:opacity 200ms var(--ease),transform 200ms var(--ease)}
#toast.show{opacity:1;transform:none}
#toast svg.ic{color:var(--green);width:15px;height:15px}

/* ---------- modes, media, plan ---------- */
#planPill{display:none;align-items:center;gap:7px;width:fit-content;padding:4px 11px 4px 8px;border-radius:999px;
  font-size:11.5px;font-weight:650;background:var(--panel2);border:1px solid var(--border);color:var(--muted)}
#planPill.show{display:inline-flex}
#planPill svg{width:13px;height:13px}
#planPill.paid{background:linear-gradient(135deg,rgba(79,140,255,.20),rgba(155,114,242,.18) 60%,rgba(45,212,191,.14));
  border-color:rgba(140,130,250,.42);color:var(--text)}
#modeBar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px}
.segmented{display:inline-flex;gap:3px;padding:4px;border-radius:999px;background:var(--glass);
  border:1px solid var(--border-strong);box-shadow:var(--shadow-sm);backdrop-filter:blur(16px)}
.segmented button{display:inline-flex;align-items:center;gap:7px;padding:7px 14px;border-radius:999px;
  font-size:12.5px;font-weight:620;color:var(--muted);white-space:nowrap;
  transition:background 180ms var(--ease),color 180ms var(--ease),box-shadow 180ms var(--ease)}
.segmented button svg.ic{width:15px;height:15px}
.segmented button:hover{color:var(--text)}
.segmented button[aria-pressed="true"]{background:var(--grad);color:#fff;box-shadow:0 6px 16px rgba(91,108,255,.32)}
#modeNote{font-size:11.5px;color:var(--faint);min-width:0}
body[data-mode="image"] #systemBtn,body[data-mode="video"] #systemBtn{display:none}
#mediaOptions{display:none;margin-bottom:10px;padding:14px 16px;border-radius:18px;background:var(--glass);
  border:1px solid var(--border);box-shadow:var(--shadow-sm);backdrop-filter:blur(18px)}
#mediaOptions.show{display:block;animation:rise 200ms var(--ease)}
.opt-row{display:flex;flex-wrap:wrap;gap:14px 20px;align-items:flex-end}
.opt-group{display:flex;flex-direction:column;gap:7px}
.opt-group>.label-caps{font-size:10.5px}
.chip-row{display:flex;gap:6px;flex-wrap:wrap}
.aspect-chip{display:flex;flex-direction:column;align-items:center;gap:5px;padding:7px 9px 5px;border-radius:11px;
  border:1px solid var(--border);background:var(--panel2);color:var(--muted);font-size:10.5px;font-weight:620;
  font-variant-numeric:tabular-nums;transition:border-color 160ms var(--ease),color 160ms var(--ease),background 160ms var(--ease)}
.aspect-chip:hover{color:var(--text);border-color:var(--border-strong)}
.aspect-chip .rect{border:1.8px solid currentColor;border-radius:3.5px;display:block}
.aspect-chip[aria-pressed="true"]{color:var(--text);border-color:rgba(130,135,250,.65);
  background:linear-gradient(135deg,rgba(79,140,255,.18),rgba(155,114,242,.15))}
.pill-chip{padding:7px 12px;border-radius:999px;border:1px solid var(--border);background:var(--panel2);
  color:var(--muted);font-size:12px;font-weight:620;font-variant-numeric:tabular-nums;
  transition:border-color 160ms var(--ease),color 160ms var(--ease),background 160ms var(--ease)}
.pill-chip:hover{color:var(--text)}
.pill-chip[aria-pressed="true"]{color:var(--text);border-color:rgba(130,135,250,.65);
  background:linear-gradient(135deg,rgba(79,140,255,.18),rgba(155,114,242,.15))}
.opt-select{padding:8px 32px 8px 11px;font-size:12.5px;border-radius:11px;background-color:var(--panel2)}
.switch-row{display:inline-flex;align-items:center;gap:9px;cursor:pointer;font-size:12.5px;font-weight:580;color:var(--muted);padding:6px 0}
.switch-row:hover{color:var(--text)}
.switch{position:relative;width:36px;height:20px;flex:none}
.switch input{position:absolute;opacity:0;width:100%;height:100%;margin:0;cursor:pointer}
.switch .track{position:absolute;inset:0;border-radius:999px;background:var(--border-strong);transition:background 180ms var(--ease);pointer-events:none}
.switch .track::after{content:"";position:absolute;top:2.5px;left:3px;width:15px;height:15px;border-radius:99px;
  background:#fff;box-shadow:0 2px 6px rgba(0,0,0,.30);transition:transform 180ms var(--ease)}
.switch input:checked+.track{background:var(--grad)}
.switch input:checked+.track::after{transform:translateX(15px)}
.switch input:focus-visible+.track{outline:2px solid var(--accent);outline-offset:2px}
.switch input:disabled+.track{opacity:.4}
.opt-note{font-size:11.5px;color:var(--faint);line-height:1.65;margin-top:11px}
.opt-note b{color:var(--muted);font-weight:650}
.opt-note .plan-note{color:var(--violet);font-weight:620}
#mediaLocked{display:none;padding:26px 28px;border-radius:22px;background:var(--glass);border:1px solid var(--border-strong);
  box-shadow:var(--shadow);backdrop-filter:blur(20px);text-align:left}
#mediaLocked.show{display:block;animation:rise 220ms var(--ease)}
.locked-ic{width:46px;height:46px;border-radius:14px;display:grid;place-items:center;margin-bottom:14px;
  background:linear-gradient(135deg,rgba(79,140,255,.16),rgba(155,114,242,.16));border:1px solid var(--border-strong);color:var(--violet)}
.locked-ic svg.ic{width:20px;height:20px}
#mediaLocked h2{font-size:18px;letter-spacing:-.02em;font-weight:720}
#mediaLocked p{color:var(--muted);font-size:13.5px;line-height:1.7;margin:8px 0 16px;max-width:560px}
.locked-actions{display:flex;gap:8px;flex-wrap:wrap}
.gallery{display:grid;grid-template-columns:1fr;gap:12px;margin-top:4px}
.gallery.multi{grid-template-columns:1fr 1fr}
.media-card{border-radius:18px;overflow:hidden;border:1px solid var(--border-strong);background:var(--panel-solid);box-shadow:var(--shadow-sm)}
.media-card img{display:block;width:100%;height:auto;max-height:560px;object-fit:contain;background:
  repeating-conic-gradient(rgba(140,150,180,.10) 0% 25%,transparent 0% 50%) 0 0/18px 18px}
.media-card video{display:block;width:100%;max-height:560px;background:#000}
.media-bar{display:flex;align-items:center;gap:3px;flex-wrap:wrap;padding:7px 9px;border-top:1px solid var(--border)}
.media-bar button{display:inline-flex;align-items:center;gap:6px;padding:6px 10px;border-radius:9px;
  color:var(--muted);font-size:12px;font-weight:580;transition:background 160ms var(--ease),color 160ms var(--ease)}
.media-bar button:hover{background:var(--panel2);color:var(--text)}
.media-bar svg.ic{width:14px;height:14px}
.media-meta{font-size:11.5px;color:var(--faint);margin-top:9px;line-height:1.6}
.fallback-note{display:flex;gap:10px;align-items:flex-start;padding:11px 14px;border-radius:13px;margin-bottom:12px;
  background:linear-gradient(135deg,rgba(251,191,36,.10),rgba(155,114,242,.08));
  border:1px solid rgba(251,191,36,.30);font-size:12.5px;line-height:1.65;color:var(--text)}
.fallback-note svg.ic{color:var(--amber);margin-top:2px;width:15px;height:15px}
.shimmer{border-radius:18px;border:1px solid var(--border);position:relative;overflow:hidden;
  background:linear-gradient(135deg,rgba(79,140,255,.10),rgba(155,114,242,.10) 55%,rgba(45,212,191,.08));
  display:grid;place-items:center;min-height:180px}
.shimmer::after{content:"";position:absolute;inset:0;
  background:linear-gradient(105deg,transparent 35%,rgba(255,255,255,.13) 50%,transparent 65%);
  background-size:220% 100%;animation:shimmerSweep 1.6s var(--ease) infinite}
@keyframes shimmerSweep{from{background-position:130% 0}to{background-position:-90% 0}}
.shimmer .spark-spin{width:34px;height:34px;animation:sparkPulse 1.3s var(--ease) infinite}
.job-card{border-radius:18px;border:1px solid var(--border-strong);background:var(--glass);box-shadow:var(--shadow-sm);
  padding:18px 20px;overflow:hidden;position:relative}
.job-card::before{content:"";position:absolute;inset:0;pointer-events:none;
  background:linear-gradient(115deg,rgba(79,140,255,.12),rgba(155,114,242,.12) 45%,rgba(45,212,191,.10) 70%,rgba(79,140,255,.12));
  background-size:240% 240%;animation:jobFlow 5s var(--ease) infinite}
@keyframes jobFlow{0%,100%{background-position:0% 40%}50%{background-position:100% 60%}}
.job-card>*{position:relative}
.job-head{display:flex;align-items:center;gap:12px}
.job-head .spark-spin{width:24px;height:24px;animation:sparkPulse 1.3s var(--ease) infinite}
.job-title{font-size:14.5px;font-weight:700;letter-spacing:-.01em}
.job-sub{font-size:12px;color:var(--muted);margin-top:1px;font-variant-numeric:tabular-nums}
.job-status{margin-left:auto;padding:4px 11px;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:.05em;
  text-transform:uppercase;background:rgba(155,114,242,.16);border:1px solid rgba(155,114,242,.36);color:var(--text);white-space:nowrap}
.job-track{height:5px;border-radius:99px;background:var(--border);overflow:hidden;margin-top:15px}
.job-track i{display:block;height:100%;width:38%;border-radius:99px;background:var(--grad);animation:jobSlide 1.8s var(--ease) infinite}
@keyframes jobSlide{0%{transform:translateX(-110%)}100%{transform:translateX(285%)}}
.job-prompt{color:var(--muted);font-size:12.5px;line-height:1.65;margin-top:12px}
.req-tag{display:inline-flex;align-items:center;gap:6px;margin-bottom:7px;padding:3px 10px;border-radius:999px;
  background:linear-gradient(135deg,rgba(79,140,255,.16),rgba(155,114,242,.14));
  border:1px solid rgba(130,135,250,.35);font-size:11px;font-weight:650;color:var(--text)}
.req-tag svg.ic{width:12px;height:12px}

@media(max-width:1120px){ .base-chip{max-width:220px} .attach-hint{display:none} }
@media(max-width:860px){
  #sidebar{position:fixed;top:0;bottom:0;left:0;width:278px;transform:translateX(-104%);
    transition:transform 240ms var(--ease);box-shadow:var(--shadow)}
  body.nav-open #sidebar{transform:none}
  body.nav-open #backdrop{opacity:1;pointer-events:auto}
  #menuBtn{display:inline-flex}
  .suggestions{grid-template-columns:1fr 1fr}
}
@media(max-width:640px){
  #topbar{padding:10px 12px;gap:8px}
  #modelSelect{max-width:172px;font-size:13px}
  .model-spark{display:none}
  .base-chip{order:5;max-width:100%}
  .token-pill{order:6}
  #systemBtn .sys-label{display:none}
  #messages{padding:20px 15px 12px;gap:24px}
  .user-bubble{max-width:92%}
  .msg.assistant{gap:10px}
  .avatar{width:26px;height:26px;border-radius:8px}
  .welcome{padding-top:3vh}
  .suggestions{grid-template-columns:1fr;gap:9px;margin-top:26px}
  .suggestion{min-height:0;flex-direction:row;align-items:flex-start;padding:14px}
  #composerWrap{padding:4px 12px 10px}
  .composer-note .wide-only{display:none}
  #hint{width:calc(100% - 24px)}
  #attachName{max-width:200px}
  .segmented{width:100%}
  .segmented button{flex:1;justify-content:center;padding:8px 6px;font-size:12px}
  #modeNote{display:none}
  .gallery.multi{grid-template-columns:1fr}
  #mediaOptions{padding:12px 13px}
  .opt-row{gap:12px 16px}
  .job-status{display:none}
}
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{animation-duration:.001ms!important;animation-iteration-count:1!important;transition-duration:.001ms!important}
}
</style>
</head>
<body data-mode="chat">
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
<linearGradient id="gwGrad" x1="0" y1="0" x2="24" y2="24" gradientUnits="userSpaceOnUse"><stop stop-color="#4f8cff"/><stop offset=".55" stop-color="#9b72f2"/><stop offset="1" stop-color="#2dd4bf"/></linearGradient>
</defs></svg>

<aside id="sidebar" aria-label="Conversations">
  <div class="side-top">
    <div class="logo-row">
      <div class="logo-tile"><svg viewBox="0 0 24 24" aria-hidden="true"><path fill="url(#gwGrad)" d="M12 2c.7 5.8 4.2 9.3 10 10-5.8.7-9.3 4.2-10 10-.7-5.8-4.2-9.3-10-10C7.8 11.3 11.3 7.8 12 2z"/></svg></div>
      <div>
        <div class="wordmark">Gemweb<span class="grad-text">2api</span></div>
        <div class="logo-sub">Gemini Web, as an API</div>
      </div>
    </div>
    <span id="planPill" title=""></span>
    <button id="newChatBtn" class="btn-primary" onclick="newChat()">
      <svg class="ic" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>New chat
    </button>
    <div class="search-wrap">
      <svg class="ic" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>
      <input id="chatSearch" type="search" placeholder="Search chats…" aria-label="Search this conversation and your chat history">
      <kbd>Ctrl K</kbd>
    </div>
  </div>

  <nav id="convList" aria-label="Chat history"></nav>

  <div id="chatTools">
    <span class="label-caps">Conversation</span>
    <div class="tools-grid">
      <button class="ghost" onclick="regenerate()" title="Drop the last reply and ask again (Ctrl+Shift+R)">
        <svg class="ic" viewBox="0 0 24 24"><path d="M21 12a9 9 0 1 1-2.6-6.4"/><path d="M21 3v6h-6"/></svg>Regenerate</button>
      <button class="ghost" onclick="editLast()" title="Put your last message back in the box">
        <svg class="ic" viewBox="0 0 24 24"><path d="M17 3a2.8 2.8 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/></svg>Edit last</button>
      <button class="ghost" onclick="exportChat()" title="Download this conversation as JSON">
        <svg class="ic" viewBox="0 0 24 24"><path d="M12 3v12"/><path d="m7 10 5 5 5-5"/><path d="M4 21h16"/></svg>Export</button>
      <label class="ghost" title="Import a conversation JSON file" style="cursor:pointer">
        <svg class="ic" viewBox="0 0 24 24"><path d="M12 15V3"/><path d="m7 8 5-5 5 5"/><path d="M4 21h16"/></svg>Import
        <input id="importFile" type="file" accept=".json,application/json" style="display:none"></label>
      <button class="ghost danger" onclick="clearChat()" title="Clear this conversation" style="grid-column:1/-1">
        <svg class="ic" viewBox="0 0 24 24"><path d="M4 7h16M9 7V4h6v3m-8 0 1 13h8l1-13"/></svg>Clear conversation</button>
    </div>
  </div>

  <div class="side-foot">
    <label class="label-caps" for="apiKey">API key</label>
    <div class="key-row">
      <input id="apiKey" type="password" placeholder="gw2a-… (optional if auth is off)" autocomplete="off">
      <button id="keyEye" class="icon-btn" onclick="toggleKeyVisibility()" aria-label="Show or hide the API key" title="Show or hide the API key">
        <svg class="ic" viewBox="0 0 24 24"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>
      </button>
    </div>
    <p class="key-note">Saved only in this browser.</p>
    <div class="side-nav">
      <a class="ghost" href="/dashboard" title="Gateway dashboard">
        <svg class="ic" viewBox="0 0 24 24"><rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="8" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/><rect x="13" y="13" width="8" height="8" rx="2"/></svg>Dashboard</a>
      <a class="ghost" href="/docs" title="API documentation">
        <svg class="ic" viewBox="0 0 24 24"><path d="m8 8-4 4 4 4m8-8 4 4-4 4M13 4l-2 16"/></svg>Docs</a>
    </div>
    <button class="ghost" id="themeBtn" onclick="toggleTheme()" aria-label="Toggle light or dark theme">
      <svg class="ic ic-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
      <svg class="ic ic-moon" viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3 7 7 0 0 0 21 12.8Z"/></svg>
      <span id="themeLabel">Light</span>&nbsp;theme
    </button>
  </div>
</aside>
<div id="backdrop" onclick="closeDrawer()"></div>

<main>
  <header id="topbar">
    <button id="menuBtn" class="icon-btn" onclick="openDrawer()" aria-label="Open chat history">
      <svg class="ic" viewBox="0 0 24 24"><path d="M4 6h16M4 12h16M4 18h16"/></svg>
    </button>
    <div class="model-wrap">
      <svg class="model-spark" viewBox="0 0 24 24" aria-hidden="true"><path fill="url(#gwGrad)" d="M12 2c.7 5.8 4.2 9.3 10 10-5.8.7-9.3 4.2-10 10-.7-5.8-4.2-9.3-10-10C7.8 11.3 11.3 7.8 12 2z"/></svg>
      <label for="modelSelect" class="label-caps" style="position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)">Model</label>
      <select id="modelSelect" aria-label="Model"><option value="gemini-4-neon">gemini-4-neon</option></select>
    </div>
    <span class="base-chip" id="baseChip">
      <span id="modelBase" class="mono"></span>
      <button class="icon-btn" onclick="copyModelBase()" aria-label="Copy the model base URL" title="Copy base URL">
        <svg class="ic" viewBox="0 0 24 24"><rect x="9" y="9" width="12" height="12" rx="2.5"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
      </button>
    </span>
    <span class="top-spacer"></span>
    <span class="token-pill" id="tokenPill">
      <span class="token-track"><span id="tokenFill" style="display:block"></span></span>
      <span id="tokenEstimate" role="status"></span>
    </span>
    <button id="systemBtn" class="ghost" onclick="toggleSystemPanel(event)" aria-haspopup="true" aria-expanded="false" title="System prompt and presets">
      <svg class="ic" viewBox="0 0 24 24"><path d="M4 7h10M18 7h2M4 17h4m4 0h8"/><circle cx="16" cy="7" r="2.4"/><circle cx="10" cy="17" r="2.4"/></svg>
      <span class="sys-label">System prompt</span><span id="systemDot"></span>
    </button>

    <section id="systemPanel" aria-label="System prompt and presets">
      <h2>System prompt <span class="grad-text">&amp; presets</span></h2>
      <p class="panel-sub">Sent with every message in this browser. Leave it empty for plain Gemini.</p>
      <div class="panel-row">
        <label for="presetSelect" class="label-caps">Preset</label>
        <select id="presetSelect"></select>
        <button class="ghost" onclick="applyPreset()">Use</button>
      </div>
      <div class="panel-row" style="margin-top:-4px">
        <button class="ghost" onclick="savePreset()">
          <svg class="ic" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>Save current as preset</button>
        <button class="ghost danger" onclick="deletePreset()">Delete preset</button>
      </div>
      <label for="systemPrompt" class="label-caps">System prompt</label>
      <textarea id="systemPrompt" rows="4" placeholder="e.g. You are a terse senior engineer. Answer with code first."></textarea>
      <p class="shortcut-note">
        <kbd>Enter</kbd> send · <kbd>Shift</kbd>+<kbd>Enter</kbd> new line · <kbd>Ctrl</kbd>+<kbd>Enter</kbd> send ·
        <kbd>Ctrl</kbd>+<kbd>K</kbd> or <kbd>Ctrl</kbd>+<kbd>/</kbd> search · <kbd>Esc</kbd> close / clear search ·
        <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>R</kbd> regenerate.<br>
        Attach images, video, PDF, audio, or text/code files from the composer below.
      </p>
    </section>
  </header>

  <div id="hint">
    <svg class="ic" viewBox="0 0 24 24"><circle cx="8" cy="15" r="4.5"/><path d="m11.2 11.8 8.3-8.3M16 7l3 3m-6.5.5 2.5 2.5"/></svg>
    <p><b>No API key set.</b> If this server has API keys configured, create one on the
    <a href="/dashboard">dashboard under API Keys</a>, paste it into the sidebar, and it will be saved in this browser.
    If auth is off, you can just start chatting.</p>
  </div>

  <div id="messages" aria-live="polite" aria-label="Conversation"></div>

  <div id="composerWrap">
    <div class="composer-inner">
      <div id="modeBar">
        <div class="segmented" role="group" aria-label="Mode">
          <button id="modeChat" onclick="setMode('chat')" aria-pressed="true">
            <svg class="ic" viewBox="0 0 24 24"><path d="M21 11.5a8.5 8.5 0 0 1-8.5 8.5c-1.5 0-3-.4-4.2-1.1L3 20l1.1-5.3A8.5 8.5 0 1 1 21 11.5Z"/></svg>Chat</button>
          <button id="modeImage" onclick="setMode('image')" aria-pressed="false">
            <svg class="ic" viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="1.8"/><path d="m5 19 5.5-5.5 3 3L17 13l3 3"/></svg>Create image</button>
          <button id="modeVideo" onclick="setMode('video')" aria-pressed="false">
            <svg class="ic" viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="3.5"/><path d="m10.5 9.5 5 2.5-5 2.5Z"/></svg>Create video</button>
        </div>
        <span id="modeNote"></span>
      </div>
      <section id="mediaOptions" aria-label="Generation options"></section>
      <section id="mediaLocked" aria-label="Video needs a paid plan"></section>
      <div id="attachRow">
        <div id="urlPanel">
          <svg class="ic" viewBox="0 0 24 24"><path d="M10 14a5 5 0 0 0 7.1 0l2.4-2.4a5 5 0 0 0-7.1-7.1L11 5.9"/><path d="M14 10a5 5 0 0 0-7.1 0L4.5 12.4a5 5 0 0 0 7.1 7.1L13 18.1"/></svg>
          <input id="attachUrl" placeholder="Paste a public image, video, PDF, audio or text URL…" aria-label="Attachment URL">
          <button class="ghost" onclick="closeUrlPanel()">Done</button>
        </div>
        <div id="attachChip">
          <span id="attachThumb"></span>
          <span style="min-width:0">
            <span id="attachName" style="display:block"></span>
            <span class="attach-kind" id="attachKind"></span>
          </span>
          <button id="attachRemove" class="icon-btn" onclick="clearAttachment()" aria-label="Remove attachment" title="Remove attachment">
            <svg class="ic" viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg>
          </button>
        </div>
        <input type="file" id="attachFile" accept="image/*,video/*,audio/*,.pdf,.txt,.md,.csv,.json,.xml,.html,.yaml,.yml,.toml,.py,.js,.ts,.java,.c,.cpp,.css,.sh,.ps1,.sql,.log" style="display:none" aria-label="Attach a file">
      </div>

      <div id="composer">
        <textarea id="input" rows="1" placeholder="Ask Gemini…" aria-label="Message"></textarea>
        <div class="composer-bar">
          <button class="icon-btn" id="attachBtn" onclick="document.getElementById('attachFile').click()" aria-label="Attach a file" title="Attach an image, video, PDF, audio or text/code file">
            <svg class="ic" viewBox="0 0 24 24"><path d="m20.5 11.5-8.6 8.6a5 5 0 0 1-7.1-7.1l9-9a3.4 3.4 0 0 1 4.8 4.8l-8.8 8.8a1.7 1.7 0 0 1-2.4-2.4l7.9-7.9"/></svg>
          </button>
          <button class="icon-btn" id="urlBtn" onclick="toggleUrlPanel()" aria-label="Attach from a URL" title="Attach from a public URL">
            <svg class="ic" viewBox="0 0 24 24"><path d="M10 14a5 5 0 0 0 7.1 0l2.4-2.4a5 5 0 0 0-7.1-7.1L11 5.9"/><path d="M14 10a5 5 0 0 0-7.1 0L4.5 12.4a5 5 0 0 0 7.1 7.1L13 18.1"/></svg>
          </button>
          <span class="attach-hint">Images · video · PDF · audio · code</span>
          <button id="sendBtn" onclick="send()" aria-label="Send" title="Send (Enter)" disabled>
            <svg class="ic" viewBox="0 0 24 24"><path d="M12 19V5m-6.5 6.5L12 5l6.5 6.5"/></svg>
          </button>
        </div>
      </div>
      <p class="composer-note"><kbd>Enter</kbd> to send · <kbd>Shift</kbd>+<kbd>Enter</kbd> for a new line<span class="wide-only"> · <kbd>Ctrl</kbd>+<kbd>K</kbd> search · <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>R</kbd> regenerate</span> — Gemini can make mistakes, check important answers.</p>
    </div>
  </div>
</main>
<div id="toast" role="status"><svg class="ic" viewBox="0 0 24 24"><path d="m4.5 12.5 5 5 10-11"/></svg><span id="toastText"></span></div>
<script>
const KEY = 'gw2a_api_key', HIST = 'gw2a_chat_history';
const CONVS = 'gw2a_chat_conversations', ACTIVE = 'gw2a_chat_active';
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
if(!Array.isArray(history)) history = [];
keyInput.value = localStorage.getItem(KEY) || '';
let streaming = false;
let thumbUrl = null;

/* Inline stroke icons (24 viewBox, 1.8 stroke) + the gradient spark. */
function ic(paths){ return '<svg class="ic" viewBox="0 0 24 24" aria-hidden="true">' + paths + '</svg>'; }
function spark(cls){
  return '<svg class="' + (cls || '') + '" viewBox="0 0 24 24" aria-hidden="true">'
    + '<path fill="url(#gwGrad)" d="M12 2c.7 5.8 4.2 9.3 10 10-5.8.7-9.3 4.2-10 10-.7-5.8-4.2-9.3-10-10C7.8 11.3 11.3 7.8 12 2z"/></svg>';
}
const ICONS = {
  copy: ic('<rect x="9" y="9" width="12" height="12" rx="2.5"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>'),
  redo: ic('<path d="M21 12a9 9 0 1 1-2.6-6.4"/><path d="M21 3v6h-6"/>'),
  pencil: ic('<path d="M17 3a2.8 2.8 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/>'),
  trash: ic('<path d="M4 7h16M9 7V4h6v3m-8 0 1 13h8l1-13"/>'),
  clip: ic('<path d="m20.5 11.5-8.6 8.6a5 5 0 0 1-7.1-7.1l9-9a3.4 3.4 0 0 1 4.8 4.8l-8.8 8.8a1.7 1.7 0 0 1-2.4-2.4l7.9-7.9"/>'),
  file: ic('<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8Z"/><path d="M14 3v5h5"/>'),
  link: ic('<path d="M10 14a5 5 0 0 0 7.1 0l2.4-2.4a5 5 0 0 0-7.1-7.1L11 5.9"/><path d="M14 10a5 5 0 0 0-7.1 0L4.5 12.4a5 5 0 0 0 7.1 7.1L13 18.1"/>'),
  alert: ic('<path d="M12 3 2.5 20h19Z"/><path d="M12 9.5V14m0 3.2v.3"/>'),
  bulb: ic('<path d="M9 18h6m-5 3h4M12 3a6 6 0 0 0-3.6 10.8c.6.5 1 1.3 1.1 2.2h5c.1-.9.5-1.7 1.1-2.2A6 6 0 0 0 12 3Z"/>'),
  code: ic('<path d="m8 8-4 4 4 4m8-8 4 4-4 4M13 4l-2 16"/>'),
  globe: ic('<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.7 3.8 9S14.5 18.4 12 21c-2.5-2.6-3.8-5.7-3.8-9S9.5 5.6 12 3Z"/>'),
  chart: ic('<path d="M4 20V10m6 10V4m6 16v-8m4 8H2"/>'),
  lang: ic('<path d="M4 5h9M8.5 3v2c0 4-2.4 7.6-5.5 9.5M6 9.5c1.2 2.6 3.6 4.9 6.5 6M13 21l4.5-10L22 21m-7.5-3.5h6"/>'),
  image: ic('<rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="1.8"/><path d="m5 19 5.5-5.5 3 3L17 13l3 3"/>'),
  video: ic('<rect x="3" y="5" width="18" height="14" rx="3.5"/><path d="m10.5 9.5 5 2.5-5 2.5Z"/>'),
  download: ic('<path d="M12 3v12"/><path d="m7 10 5 5 5-5"/><path d="M4 21h16"/>'),
  lock: ic('<rect x="5" y="11" width="14" height="9.5" rx="2.5"/><path d="M8 11V8a4 4 0 0 1 8 0v3m-4 4.5v2"/>'),
  wand: ic('<path d="m5 19 11.5-11.5M14 4l.7 1.8L16.5 6.5l-1.8.7L14 9l-.7-1.8L11.5 6.5l1.8-.7ZM19 11l.5 1.3L20.8 13l-1.3.5L19 14.8l-.5-1.3L17.2 13l1.3-.5Z"/>'),
  team: ic('<circle cx="9" cy="8" r="3.2"/><path d="M3.5 20c.6-3.2 2.8-5 5.5-5s4.9 1.8 5.5 5M16 5.4a3.2 3.2 0 0 1 0 5.7M17.5 15.3c1.7.7 2.7 2.3 3 4.7"/>')
};

function esc(s){ return String(s==null?'':s).replace(/[&<>"]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function refreshHint(){ hintEl.classList.toggle('show', !keyInput.value.trim()); }
keyInput.addEventListener('change', ()=>{ localStorage.setItem(KEY, keyInput.value.trim()); refreshHint(); loadModels(); });
function toggleKeyVisibility(){ keyInput.type = keyInput.type === 'password' ? 'text' : 'password'; keyInput.focus(); }
function headers(){ const h = {'Content-Type':'application/json'}; const k = keyInput.value.trim(); if(k) h['Authorization'] = 'Bearer '+k; return h; }
let toastTimer = null;
function toast(text){
  const t = document.getElementById('toast');
  document.getElementById('toastText').textContent = text;
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(()=>t.classList.remove('show'), 1900);
}

/* ---------- conversations ----------
   gw2a_chat_history stays exactly what it always was — the current
   conversation, capped at 50 messages — so nothing downstream changes.
   The sidebar list is an extra local index of past conversations that
   the current one is mirrored into on every save. */
let conversations = [];
let activeId = null;
function newConvId(){ return 'c' + Date.now().toString(36) + Math.random().toString(36).slice(2, 8); }
function cleanRows(rows){
  return (Array.isArray(rows) ? rows : [])
    .filter(m=>m && (m.role==='user' || m.role==='assistant') && typeof m.content === 'string');
}
function convTitle(rows){
  const first = rows.find(m=>m.role === 'user') || rows[0];
  if(!first) return 'New chat';
  const t = String(first.content || '').replace(/\n\[Attached [^\]]*\]$/, '').replace(/\s+/g, ' ').trim();
  return t ? t.slice(0, 80) : 'New chat';
}
(function loadConversations(){
  try{ conversations = JSON.parse(localStorage.getItem(CONVS) || '[]'); }catch(e){ conversations = []; }
  if(!Array.isArray(conversations)) conversations = [];
  conversations = conversations
    .filter(c=>c && Array.isArray(c.history) && c.history.length)
    .map(c=>({
      id: String(c.id || '').replace(/[^A-Za-z0-9_-]/g, '') || newConvId(),
      title: String(c.title || convTitle(cleanRows(c.history))),
      updated: Number(c.updated) || Date.now(),
      history: cleanRows(c.history).slice(-50)
    }))
    .filter(c=>c.history.length)
    .sort((a,b)=>b.updated - a.updated).slice(0, 60);
  const stored = localStorage.getItem(ACTIVE) || '';
  const found = conversations.find(c=>c.id === stored);
  if(found){ activeId = found.id; history = found.history.slice(); }
  else if(history.length && !stored){
    /* First run of the new UI (or a cleared index): adopt the existing
       gw2a_chat_history as the current conversation instead of losing it. */
    activeId = newConvId();
    conversations.unshift({id:activeId, title:convTitle(history), updated:Date.now(), history:history.slice(-50)});
  } else if(!history.length){ activeId = null; }
})();
function persistConversations(){
  try{
    localStorage.setItem(CONVS, JSON.stringify(conversations.slice(0, 60)));
    localStorage.setItem(ACTIVE, activeId || '');
  }catch(e){ /* storage full: gw2a_chat_history still carries the current chat */ }
}
function saveHistory(){
  try{ localStorage.setItem(HIST, JSON.stringify(history.slice(-50))); }catch(e){}
  if(history.length){
    if(!activeId) activeId = newConvId();
    const rows = history.slice(-50);
    const existing = conversations.find(c=>c.id === activeId);
    if(existing){ existing.title = convTitle(rows); existing.updated = Date.now(); existing.history = rows; }
    else conversations.unshift({id:activeId, title:convTitle(rows), updated:Date.now(), history:rows});
    conversations.sort((a,b)=>b.updated - a.updated);
    conversations = conversations.slice(0, 60);
  } else if(activeId){
    conversations = conversations.filter(c=>c.id !== activeId);
    activeId = null;
  }
  persistConversations();
}
function newChat(){
  if(streaming) return;
  if(history.length){ saveHistory(); history = []; }
  activeId = null;
  try{ localStorage.setItem(HIST, '[]'); }catch(e){}
  persistConversations();
  document.getElementById('chatSearch').value = '';
  clearAttachment(); render(); closeDrawer(); input.focus();
}
function selectConversation(id){
  if(streaming || id === activeId){ closeDrawer(); return; }
  if(history.length) saveHistory();
  const c = conversations.find(x=>x.id === id);
  if(!c) return;
  activeId = c.id; history = c.history.slice();
  try{ localStorage.setItem(HIST, JSON.stringify(history.slice(-50))); }catch(e){}
  persistConversations();
  document.getElementById('chatSearch').value = '';
  clearAttachment(); render(); closeDrawer();
}
function deleteConversation(id, event){
  if(event) event.stopPropagation();
  if(streaming && id === activeId) return;
  const c = conversations.find(x=>x.id === id);
  if(!c || !confirm('Delete this conversation?\n\n' + c.title)) return;
  conversations = conversations.filter(x=>x.id !== id);
  if(id === activeId){
    activeId = null; history = [];
    try{ localStorage.setItem(HIST, '[]'); }catch(e){}
  }
  persistConversations(); render();
}
function convWhen(ts){
  const d = new Date(ts), now = new Date();
  const day = x=>new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const diff = Math.round((day(now) - day(d)) / 86400000);
  if(diff <= 0) return d.toLocaleTimeString([], {hour:'numeric', minute:'2-digit'});
  if(diff === 1) return 'Yesterday';
  if(diff < 7) return d.toLocaleDateString([], {weekday:'long'});
  return d.toLocaleDateString([], {day:'numeric', month:'short', year: d.getFullYear() === now.getFullYear() ? undefined : 'numeric'});
}
function convGroup(ts){
  const d = new Date(ts), now = new Date();
  const day = x=>new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const diff = Math.round((day(now) - day(d)) / 86400000);
  return diff <= 0 ? 'Today' : diff === 1 ? 'Yesterday' : diff < 7 ? 'This week' : 'Earlier';
}
function renderSidebar(){
  const list = document.getElementById('convList');
  const q = (document.getElementById('chatSearch').value || '').trim().toLowerCase();
  const shown = conversations.filter(c=>!q
    || c.title.toLowerCase().includes(q)
    || c.history.some(m=>String(m.content || '').toLowerCase().includes(q)));
  if(!shown.length){
    list.innerHTML = '<p class="conv-empty">' + (q
      ? 'No chats match that search.'
      : 'No conversations yet.<br>Your chats will live here, in this browser.') + '</p>';
    return;
  }
  let html = '', group = null;
  for(const c of shown){
    const g = convGroup(c.updated);
    if(g !== group){ group = g; html += '<div class="conv-group label-caps">' + esc(g) + '</div>'; }
    const n = c.history.length;
    html += '<div class="conv' + (c.id === activeId ? ' active' : '') + '" role="button" tabindex="0"'
      + ' aria-current="' + (c.id === activeId ? 'true' : 'false') + '"'
      + ' onclick="selectConversation(\'' + c.id + '\')"'
      + ' onkeydown="if(event.key===\'Enter\'||event.key===\' \'){event.preventDefault();selectConversation(\'' + c.id + '\')}"'
      + ' title="' + esc(c.title) + '">'
      + '<span class="conv-main"><span class="conv-title" style="display:block">' + esc(c.title) + '</span>'
      + '<span class="conv-meta" style="display:block">' + esc(convWhen(c.updated)) + ' · ' + n + (n === 1 ? ' message' : ' messages') + '</span></span>'
      + '<button class="conv-del" onclick="deleteConversation(\'' + c.id + '\', event)" aria-label="Delete this conversation" title="Delete chat">'
      + ICONS.trash + '</button></div>';
  }
  list.innerHTML = html;
}
function openDrawer(){ document.body.classList.add('nav-open'); }
function closeDrawer(){ document.body.classList.remove('nav-open'); }

/* ---------- markdown (XSS-safe) ----------
   Every character of model/user text is escaped FIRST; the formatters
   below only ever run over escaped text and only emit tags they build
   themselves. Links are limited to http(s)/mailto, code is never
   re-processed, and no raw HTML from a reply can reach the page. */
function mdInline(escaped){
  /* Split out `code spans` so emphasis/link rules cannot touch them. */
  return escaped.split(/(`[^`\n]+`)/g).map(part=>{
    if(part.length > 1 && part.startsWith('`') && part.endsWith('`')){
      return '<code class="inline">' + part.slice(1, -1) + '</code>';
    }
    return part
      .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+|mailto:[^\s)]+)\)/g,
        '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
      .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
      .replace(/__([^_\n]+)__/g, '<strong>$1</strong>')
      .replace(/~~([^~\n]+)~~/g, '<del>$1</del>')
      .replace(/(^|[^*\w])\*([^*\n]+)\*/g, '$1<em>$2</em>')
      .replace(/(^|[^_\w])_([^_\n]+)_/g, '$1<em>$2</em>');
  }).join('');
}
function codeBlock(lang, code){
  const label = String(lang || '').replace(/[^A-Za-z0-9+#.\-]/g, '').slice(0, 24) || 'code';
  return '<div class="codeblock"><div class="code-head"><span class="code-lang">' + esc(label) + '</span>'
    + '<button class="code-copy" onclick="copyCode(this)" aria-label="Copy this code block">' + ICONS.copy + 'Copy</button></div>'
    + '<pre><code>' + esc(code.replace(/\n$/, '')) + '</code></pre></div>';
}
function isTableRow(line){ return /^\s*\|.*\|\s*$/.test(line); }
function tableCells(line){
  return line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c=>c.trim());
}
function mdToHtml(src){
  const lines = String(src == null ? '' : src).replace(/\r\n?/g, '\n').split('\n');
  const out = [];
  let i = 0;
  const blank = l=>!String(l || '').trim();
  while(i < lines.length){
    const line = lines[i];
    if(blank(line)){ i++; continue; }

    const fence = line.match(/^\s*```+\s*([A-Za-z0-9+#.\-]*)\s*$/);
    if(fence){
      const buf = []; i++;
      while(i < lines.length && !/^\s*```+\s*$/.test(lines[i])){ buf.push(lines[i]); i++; }
      i++; /* closing fence, or end of a still-streaming block */
      out.push(codeBlock(fence[1], buf.join('\n')));
      continue;
    }
    const head = line.match(/^(#{1,6})\s+(.*)$/);
    if(head){
      const n = head[1].length;
      out.push('<h' + n + '>' + mdInline(esc(head[2].trim())) + '</h' + n + '>');
      i++; continue;
    }
    if(/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)){ out.push('<hr>'); i++; continue; }

    if(isTableRow(line) && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])
        && lines[i + 1].includes('-')){
      const headCells = tableCells(line);
      i += 2;
      const rows = [];
      while(i < lines.length && isTableRow(lines[i])){ rows.push(tableCells(lines[i])); i++; }
      out.push('<div class="table-scroll"><table><thead><tr>'
        + headCells.map(c=>'<th>' + mdInline(esc(c)) + '</th>').join('')
        + '</tr></thead><tbody>'
        + rows.map(r=>'<tr>' + headCells.map((_, k)=>'<td>' + mdInline(esc(r[k] == null ? '' : r[k])) + '</td>').join('') + '</tr>').join('')
        + '</tbody></table></div>');
      continue;
    }
    if(/^\s*>\s?/.test(line)){
      const buf = [];
      while(i < lines.length && /^\s*>\s?/.test(lines[i])){ buf.push(lines[i].replace(/^\s*>\s?/, '')); i++; }
      out.push('<blockquote>' + buf.filter(l=>l.trim()).map(l=>'<p>' + mdInline(esc(l.trim())) + '</p>').join('') + '</blockquote>');
      continue;
    }
    const ulItem = l=>l.match(/^\s*[-*+]\s+(.*)$/);
    const olItem = l=>l.match(/^\s*\d+[.)]\s+(.*)$/);
    if(ulItem(line) || olItem(line)){
      const ordered = !!olItem(line);
      const match = ordered ? olItem : ulItem;
      const items = [];
      while(i < lines.length){
        const m = match(lines[i]);
        if(m){ items.push(m[1]); i++; continue; }
        /* a wrapped continuation line belonging to the last item */
        if(items.length && /^\s{2,}\S/.test(lines[i]) && !blank(lines[i])){
          items[items.length - 1] += ' ' + lines[i].trim(); i++; continue;
        }
        break;
      }
      const tag = ordered ? 'ol' : 'ul';
      out.push('<' + tag + '>' + items.map(t=>'<li>' + mdInline(esc(t.trim())) + '</li>').join('') + '</' + tag + '>');
      continue;
    }
    const buf = [line.trim()]; i++;
    while(i < lines.length && !blank(lines[i])
        && !/^\s*```/.test(lines[i]) && !/^#{1,6}\s+/.test(lines[i])
        && !/^\s*>\s?/.test(lines[i]) && !ulItem(lines[i]) && !olItem(lines[i])
        && !isTableRow(lines[i]) && !/^\s*([-*_])(\s*\1){2,}\s*$/.test(lines[i])){
      buf.push(lines[i].trim()); i++;
    }
    out.push('<p>' + buf.map(l=>mdInline(esc(l))).join('<br>') + '</p>');
  }
  return out.join('');
}
async function copyCode(btn){
  const block = btn.closest('.codeblock');
  const code = block ? block.querySelector('code') : null;
  try{ await navigator.clipboard.writeText(code ? code.textContent : ''); toast('Code copied'); }
  catch(e){ showError('Copy was blocked by the browser.'); }
}

/* ---------- modes, models & plan ----------
   One conversation, three modes. The picker is filtered by the "kind"
   field from /v1/models; /v1/plan (when it answers) clamps the options
   to the best connected Google AI plan. Unknown plan never locks
   anything out — attempts go through and Gemini has the final say. */
let mode = 'chat';
let allModels = [];
let planInfo = null;
const MODE_DEFAULTS = {chat:'gemini-4-neon', image:'nano-banana-3', video:'gemini-omni-1.2-flash'};
const MODEL_ORDER = {
  chat: PREFERRED,
  image: ['nano-banana-3','nano-banana-pro','nano-banana-2.1','nano-banana-2','nano-banana-2-lite','nano-banana','imagen-4'],
  video: ['gemini-omni-1.2-flash','veo-3.1','veo-3.1-fast','veo-3.1-lite']
};
let selectedModelByMode = {chat:'gemini-4-neon', image:'nano-banana-3', video:'gemini-omni-1.2-flash'};
const IMAGE_ASPECTS = ['16:9','4:3','1:1','3:4','9:16'];
function fbModel(id, kind, display, caps, required){
  return {id:id, kind:kind, display_name:display, capabilities:caps || {},
    required_plan:required || 'free', available:null, lock_reason:null,
    default_for: MODE_DEFAULTS[kind] === id ? kind : null, base_url:''};
}
const FALLBACK_MODELS = PREFERRED.map(id=>fbModel(id, 'chat', id, {chat:true})).concat([
  fbModel('nano-banana-3','image','Nano Banana 3',
    {generate:true, edit:true, aspect_ratios:IMAGE_ASPECTS, max_images:10, resolutions:['1K','2K','4K','8K'], transparent_background:true,
     notes:'Precision edits, layers, transparent backgrounds and character consistency. SynthID watermark.'}),
  fbModel('nano-banana-pro','image','Nano Banana Pro',
    {generate:true, edit:true, aspect_ratios:IMAGE_ASPECTS, max_images:10, resolutions:['1K','2K','4K'], transparent_background:true,
     notes:'The most control — needs a paid Google AI plan.'}, 'pro'),
  fbModel('nano-banana-2.1','image','Nano Banana 2.1',
    {generate:true, edit:true, aspect_ratios:IMAGE_ASPECTS, max_images:4, resolutions:['1K','2K'], transparent_background:false}),
  fbModel('nano-banana-2','image','Nano Banana 2',
    {generate:true, edit:true, aspect_ratios:IMAGE_ASPECTS, max_images:4, resolutions:['1K','2K'], transparent_background:false}),
  fbModel('nano-banana-2-lite','image','Nano Banana 2 Lite',
    {generate:true, edit:true, aspect_ratios:IMAGE_ASPECTS, max_images:4, resolutions:['1K'], transparent_background:false, notes:'Built for speed.'}),
  fbModel('nano-banana','image','Nano Banana',
    {generate:true, edit:true, aspect_ratios:IMAGE_ASPECTS, max_images:4, resolutions:['1K'], transparent_background:false}),
  fbModel('imagen-4','image','Imagen 4',
    {generate:true, edit:false, aspect_ratios:IMAGE_ASPECTS, max_images:4, resolutions:['1K','2K'], transparent_background:false,
     notes:'Dedicated text-to-image.'}),
  fbModel('gemini-omni-1.2-flash','video','Gemini Omni 1.2 Flash',
    {generate:true, edit:true, aspect_ratios:['16:9','9:16','1:1'], durations:[3,5,8,10,15], resolutions:['720p','1080p'],
     audio:true, image_input:true, notes:'Video in the Gemini app — needs a paid Google AI plan. Plus may vary.'}, 'pro'),
  fbModel('veo-3.1','video','Veo 3.1',
    {generate:true, edit:false, aspect_ratios:['16:9','9:16'], durations:[8], resolutions:['720p','1080p','4K'], audio:true, image_input:true,
     notes:'Veo lives in Flow and the Gemini API — it may not be reachable through Gemini Web cookies.'}, 'pro'),
  fbModel('veo-3.1-fast','video','Veo 3.1 Fast',
    {generate:true, edit:false, aspect_ratios:['16:9','9:16'], durations:[8], resolutions:['720p','1080p'], audio:true, image_input:true,
     notes:'Veo lives in Flow and the Gemini API — it may not be reachable through Gemini Web cookies.'}, 'pro'),
  fbModel('veo-3.1-lite','video','Veo 3.1 Lite',
    {generate:true, edit:false, aspect_ratios:['16:9','9:16'], durations:[8], resolutions:['720p'], audio:true, image_input:true,
     notes:'Veo lives in Flow and the Gemini API — it may not be reachable through Gemini Web cookies.'}, 'pro')
]);
let mediaOpts = {
  image: {aspect:'16:9', count:1, resolution:'', transparent:false},
  video: {aspect:'16:9', duration:8, resolution:'', audio:true},
  auto_fallback: false
};
try{
  const saved = JSON.parse(localStorage.getItem('gw2a_media_options') || 'null');
  if(saved && typeof saved === 'object'){
    if(saved.image) mediaOpts.image = Object.assign(mediaOpts.image, saved.image);
    if(saved.video) mediaOpts.video = Object.assign(mediaOpts.video, saved.video);
    mediaOpts.auto_fallback = !!saved.auto_fallback;
  }
}catch(e){}
function saveMediaOpts(){ try{ localStorage.setItem('gw2a_media_options', JSON.stringify(mediaOpts)); }catch(e){} }
function bestPlan(){ return planInfo && planInfo.best_plan ? String(planInfo.best_plan) : null; }
function planKnown(){ const p = bestPlan(); return !!p && p !== 'unknown'; }
function planLimits(){ return (planInfo && planInfo.limits) || {}; }
function planLabel(p){
  return {free:'Free', plus:'Google AI Plus', pro:'Google AI Pro', ultra:'Google AI Ultra',
    workspace:'Workspace', unknown:'Plan unknown'}[p] || p;
}
function modelKind(entry){
  if(entry.kind === 'image' || entry.kind === 'video' || entry.kind === 'chat') return entry.kind;
  if(MODEL_ORDER.image.includes(entry.id)) return 'image';
  if(MODEL_ORDER.video.includes(entry.id)) return 'video';
  return 'chat';
}
function modelsFor(kind){
  const order = MODEL_ORDER[kind] || [];
  return allModels.filter(m=>modelKind(m) === kind).sort((a,b)=>{
    const ia = order.indexOf(a.id), ib = order.indexOf(b.id);
    if(ia >= 0 || ib >= 0) return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
    return String(a.id).localeCompare(String(b.id));
  });
}
function currentModel(){
  return allModels.find(m=>m.id === modelSelect.value)
    || {id:modelSelect.value, kind:mode, capabilities:{}};
}
function modelCaps(){ return currentModel().capabilities || {}; }
function modelPlanLimits(){
  const e = currentModel();
  return (planKnown() && e.plan_limits && e.plan_limits[bestPlan()]) || null;
}
function shortLockReason(entry){
  const raw = String(entry.lock_reason || '').trim();
  if(raw) return raw.split(' — ')[0].split(' - ')[0];
  const need = entry.required_plan && entry.required_plan !== 'free' ? entry.required_plan : 'pro';
  return 'Needs ' + planLabel(need);
}
function renderModelOptions(){
  const rows = modelsFor(mode);
  if(!rows.length) return;
  modelSelect.innerHTML = rows.map(m=>{
    const locked = m.available === false;   /* null/undefined = unknown: stays selectable */
    const name = m.display_name || m.id;
    return '<option value="' + esc(m.id) + '"' + (locked ? ' disabled' : '')
      + ' title="' + esc(locked ? (m.lock_reason || shortLockReason(m)) : m.id) + '">'
      + esc(locked ? (name + '  ·  ' + shortLockReason(m)) : name) + '</option>';
  }).join('');
  const wanted = rows.find(m=>m.id === selectedModelByMode[mode] && m.available !== false);
  const dflt = rows.find(m=>m.default_for === mode && m.available !== false)
    || rows.find(m=>m.id === MODE_DEFAULTS[mode] && m.available !== false)
    || rows.find(m=>m.available !== false) || rows[0];
  modelSelect.value = (wanted || dflt).id;
  selectedModelByMode[mode] = modelSelect.value;
  modelSelect.title = modelSelect.value;
}
function renderPlanPill(){
  const pill = document.getElementById('planPill');
  const p = bestPlan();
  if(!p){ pill.className = ''; pill.style.display = 'none'; return; }
  pill.style.display = '';
  pill.className = 'show' + ((p === 'pro' || p === 'ultra' || p === 'plus') ? ' paid' : '');
  const total = planInfo.accounts_total, healthy = planInfo.accounts_healthy;
  pill.innerHTML = spark() + '<span>' + esc(planLabel(p)) + '</span>';
  pill.title = p === 'unknown'
    ? 'The connected account plan could not be detected yet — everything stays attemptable. Set it manually in the dashboard if you like.'
    : ('Best connected plan: ' + planLabel(p)
       + (total != null ? ' · ' + healthy + ' of ' + total + ' accounts healthy' : ''));
}
async function loadPlan(){
  try{
    const r = await fetch('/v1/plan', {headers: headers()});
    planInfo = r.ok ? await r.json() : null;
  }catch(e){ planInfo = null; }   /* degrade: unknown plan, no lockout */
  renderPlanPill();
}
function videoLocked(){
  return mode === 'video' && planKnown() && bestPlan() === 'free' && planLimits().video === false;
}
function setMode(next, keepHash){
  if(!MODE_DEFAULTS[next] || streaming) return;
  mode = next;
  document.body.setAttribute('data-mode', mode);
  document.getElementById('modeChat').setAttribute('aria-pressed', mode === 'chat' ? 'true' : 'false');
  document.getElementById('modeImage').setAttribute('aria-pressed', mode === 'image' ? 'true' : 'false');
  document.getElementById('modeVideo').setAttribute('aria-pressed', mode === 'video' ? 'true' : 'false');
  if(!keepHash){
    try{ window.history.replaceState(null, '', mode === 'chat' ? location.pathname + location.search : '#' + mode); }catch(e){}
  }
  if(mode !== 'chat') closeSystemPanel();
  renderModelOptions();
  refreshModelBase();
  renderMediaOptions();
  syncModeUI();
  render();
}
function syncModeUI(){
  const locked = videoLocked();
  const card = document.getElementById('mediaLocked');
  card.classList.toggle('show', locked);
  if(locked){
    card.innerHTML = '<div class="locked-ic">' + ICONS.lock + '</div>'
      + '<h2>Video needs a paid Google AI plan</h2>'
      + '<p>The connected account is on the <b>Free</b> plan, and Gemini Omni video generation is a paid-plan '
      + 'feature — so there is no point pretending a composer here would work. Connect a Google AI Pro or Ultra '
      + 'account in the dashboard (or correct the plan there if detection got it wrong) and this unlocks itself: '
      + 'Omni up to 10 seconds on Pro, 15 on Ultra.</p>'
      + '<div class="locked-actions"><a class="btn-primary" href="/dashboard" style="text-decoration:none">Open the dashboard</a>'
      + '<button class="ghost" onclick="setMode(\'image\')">' + ICONS.image + 'Create image instead</button>'
      + '<button class="ghost" onclick="setMode(\'chat\')">Back to chat</button></div>';
  }
  document.getElementById('composer').style.display = locked ? 'none' : '';
  document.getElementById('attachRow').style.display = locked ? 'none' : '';
  const note = document.querySelector('.composer-note');
  if(note) note.style.display = locked ? 'none' : '';
  if(locked) document.getElementById('mediaOptions').classList.remove('show');
  const hasAttach = !!((attachFile.files && attachFile.files[0]) || attachUrl.value.trim());
  input.placeholder = mode === 'image'
    ? (hasAttach ? 'Describe the edit — what should change?' : 'Describe an image to create…')
    : mode === 'video'
      ? (hasAttach ? 'Describe the video — your image is the starting frame…' : 'Describe a video to create…')
      : 'Ask Gemini…';
  const hint = document.querySelector('.attach-hint');
  if(hint) hint.textContent = mode === 'image' ? 'Attach an image to edit it'
    : mode === 'video' ? 'Attach a reference image (optional)'
    : 'Images · video · PDF · audio · code';
  document.getElementById('modeNote').textContent = mode === 'image'
    ? 'Nano Banana, through your Gemini account'
    : mode === 'video' ? 'Omni video — jobs keep running if you reload' : '';
}

/* ----- generation options, clamped to the connected plan ----- */
function safeAspects(list){
  const rows = (Array.isArray(list) ? list : []).filter(a=>/^\d{1,2}:\d{1,2}$/.test(String(a)));
  return rows.length ? rows : IMAGE_ASPECTS.slice();
}
function safeResolutions(list){
  return (Array.isArray(list) ? list : [])
    .map(r=>String(r)).filter(r=>/^[A-Za-z0-9 ._-]{1,16}$/.test(r));
}
function maxImages(){
  const pl = modelPlanLimits();
  if(pl && Number(pl.max_images)) return Number(pl.max_images);
  if(planKnown() && Number(planLimits().max_images)) return Number(planLimits().max_images);
  return 10;   /* unknown plan: allow the attempt, the server names the real limit */
}
function imageResolutions(){
  const pl = modelPlanLimits();
  if(pl && safeResolutions(pl.resolutions).length) return safeResolutions(pl.resolutions);
  if(planKnown() && safeResolutions(planLimits().image_resolutions).length){
    return safeResolutions(planLimits().image_resolutions);
  }
  const caps = safeResolutions(modelCaps().resolutions);
  return caps.length ? caps : ['1K','2K','4K'];
}
function videoDurations(){
  let rows = (Array.isArray(modelCaps().durations) ? modelCaps().durations : [3,5,8,10,15])
    .map(Number).filter(n=>Number.isFinite(n) && n > 0 && n <= 60);
  if(!rows.length) rows = [8];
  const pl = modelPlanLimits();
  const cap = (pl && Number(pl.max_video_seconds))
    || (planKnown() && Number(planLimits().max_video_seconds)) || null;
  if(cap){
    const within = rows.filter(n=>n <= cap);
    rows = within.length ? within : [cap];
    if(!rows.includes(cap) && modelCaps().durations == null) rows.push(cap);
  }
  return Array.from(new Set(rows)).sort((a,b)=>a-b);
}
function aspectChips(kind){
  const opts = mediaOpts[kind];
  const aspects = safeAspects(modelCaps().aspect_ratios);
  if(!aspects.includes(opts.aspect)) opts.aspect = aspects.includes('16:9') ? '16:9' : aspects[0];
  return '<div class="opt-group"><span class="label-caps">Aspect ratio</span><div class="chip-row">'
    + aspects.map(a=>{
        const p = a.split(':').map(Number);
        let w = 22, h = Math.round(22 * p[1] / p[0]);
        if(h > 19){ h = 19; w = Math.max(8, Math.round(19 * p[0] / p[1])); }
        return '<button class="aspect-chip" aria-pressed="' + (opts.aspect === a) + '"'
          + ' onclick="setMediaAspect(\'' + kind + '\',\'' + a + '\')" title="' + a + '">'
          + '<span class="rect" style="width:' + w + 'px;height:' + Math.max(7, h) + 'px"></span>' + a + '</button>';
      }).join('')
    + '</div></div>';
}
function switchHtml(label, checked, handler, disabled, title){
  return '<label class="switch-row"' + (title ? ' title="' + esc(title) + '"' : '') + '>'
    + '<span class="switch"><input type="checkbox"' + (checked ? ' checked' : '')
    + (disabled ? ' disabled' : '') + ' onchange="' + handler + '"><span class="track"></span></span>'
    + esc(label) + '</label>';
}
function resolutionSelect(kind, rows){
  const opts = mediaOpts[kind];
  if(opts.resolution && !rows.includes(opts.resolution)) opts.resolution = '';
  return '<div class="opt-group"><span class="label-caps">Resolution</span>'
    + '<select class="opt-select" aria-label="Resolution" onchange="setMediaResolution(\'' + kind + '\', this.value)">'
    + '<option value=""' + (!opts.resolution ? ' selected' : '') + '>Auto</option>'
    + rows.map(r=>'<option value="' + esc(r) + '"' + (opts.resolution === r ? ' selected' : '') + '>' + esc(r) + '</option>').join('')
    + '</select></div>';
}
function planOptionNote(){
  const p = bestPlan();
  if(!planKnown()){
    return '<span class="plan-note">Plan not detected yet</span> — nothing is locked here; if Gemini refuses, '
      + 'the error will say exactly what plan it needs. You can also set the plan manually in the dashboard.';
  }
  if(mode === 'image'){
    const res = imageResolutions();
    if(p === 'free') return '<span class="plan-note">Free plan:</span> up to ' + maxImages() + ' images at '
      + esc(res[res.length - 1] || '1K') + '. Ten at once, 2K and Nano Banana Pro need Google AI Pro.';
    return '<span class="plan-note">' + esc(planLabel(p)) + ' connected:</span> up to ' + maxImages()
      + ' images at once' + (res.includes('2K') ? ', 2K unlocked' : '')
      + (planLimits().nano_banana_pro ? ', Nano Banana Pro available' : '') + '.';
  }
  const d = videoDurations();
  return '<span class="plan-note">' + esc(planLabel(p)) + ' connected:</span> video up to '
    + d[d.length - 1] + ' seconds' + (p === 'pro' ? ' (Ultra stretches Omni to 15)' : '') + '.';
}
function renderMediaOptions(){
  const panel = document.getElementById('mediaOptions');
  if(mode === 'chat' || videoLocked()){ panel.classList.remove('show'); panel.innerHTML = ''; return; }
  const caps = modelCaps();
  let html = '<div class="opt-row">' + aspectChips(mode);
  if(mode === 'image'){
    const max = maxImages();
    mediaOpts.image.count = Math.min(Math.max(1, Number(mediaOpts.image.count) || 1), max);
    const counts = [];
    for(let n = 1; n <= max; n++) counts.push(n);
    html += '<div class="opt-group"><span class="label-caps">Images</span>'
      + '<select class="opt-select" aria-label="How many images" onchange="setImageCount(this.value)">'
      + counts.map(n=>'<option value="' + n + '"' + (mediaOpts.image.count === n ? ' selected' : '') + '>'
          + n + (n === max && max > 1 ? ' (max)' : '') + '</option>').join('')
      + '</select></div>'
      + resolutionSelect('image', imageResolutions())
      + '<div class="opt-group"><span class="label-caps">Background</span>'
      + switchHtml('Transparent', mediaOpts.image.transparent && caps.transparent_background !== false,
          'setTransparent(this.checked)', caps.transparent_background === false,
          caps.transparent_background === false ? 'This model does not do transparent backgrounds' : 'Cut-out with no background')
      + '</div>';
  } else {
    const durations = videoDurations();
    if(!durations.includes(Number(mediaOpts.video.duration))){
      mediaOpts.video.duration = durations.filter(d=>d <= 8).pop() || durations[0];
    }
    const pl = modelPlanLimits();
    const res = safeResolutions((pl && pl.resolutions) || caps.resolutions);
    html += '<div class="opt-group"><span class="label-caps">Duration</span><div class="chip-row">'
      + durations.map(d=>'<button class="pill-chip" aria-pressed="' + (Number(mediaOpts.video.duration) === d) + '"'
          + ' onclick="setVideoDuration(' + d + ')">' + d + 's</button>').join('')
      + '</div></div>'
      + (res.length ? resolutionSelect('video', res) : '')
      + (caps.audio === false ? '' : '<div class="opt-group"><span class="label-caps">Sound</span>'
          + switchHtml('Native audio', mediaOpts.video.audio, 'setVideoAudio(this.checked)', false, '')
          + '</div>');
  }
  html += '<div class="opt-group"><span class="label-caps">If locked</span>'
    + switchHtml('Use best available model', mediaOpts.auto_fallback, 'setAutoFallback(this.checked)', false,
        'auto_fallback: if this model or these options exceed the connected plan, substitute the best available and say so')
    + '</div></div>';
  html += '<p class="opt-note">' + planOptionNote()
    + (caps.notes ? ' <b>' + esc(currentModel().display_name || currentModel().id) + ':</b> ' + esc(caps.notes) : '')
    + (kind === 'video'
        ? '<br>Native Videos tool: orientation is exact, but Gemini decides the final clip (about 10s, 1280x720 or 720x1280, with audio) — duration/resolution are asks, not slots. The job polls the saved conversation and never resubmits. '
        : '<br>Native Images tool: aspect buttons are exact and one image is made per request (n sends that many). Google picks the sub-model behind the tool. ')
    + 'Generation runs through your signed-in Gemini account — the first run on your own setup is the real test. '
    + 'Media links can expire, so download the keepers.</p>';
  panel.innerHTML = html;
  panel.classList.add('show');
  saveMediaOpts();
}
function setMediaAspect(kind, value){ mediaOpts[kind].aspect = value; saveMediaOpts(); renderMediaOptions(); }
function setMediaResolution(kind, value){ mediaOpts[kind].resolution = value; saveMediaOpts(); }
function setImageCount(value){ mediaOpts.image.count = Number(value) || 1; saveMediaOpts(); }
function setTransparent(on){ mediaOpts.image.transparent = !!on; saveMediaOpts(); }
function setVideoDuration(n){ mediaOpts.video.duration = Number(n); saveMediaOpts(); renderMediaOptions(); }
function setVideoAudio(on){ mediaOpts.video.audio = !!on; saveMediaOpts(); }
function setAutoFallback(on){ mediaOpts.auto_fallback = !!on; saveMediaOpts(); }

/* ---------- generated media: rendering, actions, jobs ---------- */
function safeMediaUrl(u){
  const s = String(u == null ? '' : u).trim();
  if(/^https?:\/\//i.test(s)) return s;
  if(/^data:(image|video)\//i.test(s)) return s;
  if(/^\/(?!\/)/.test(s)) return location.origin + s;   /* same-origin gateway media */
  return null;
}
function mediaUrls(media){
  return (Array.isArray(media && media.urls) ? media.urls : []).map(safeMediaUrl).filter(Boolean);
}
function fallbackHtml(media){
  const f = media && media.fallback;
  if(!f) return '';
  const clamped = f.clamped && Object.keys(f.clamped).length
    ? ' Options clamped: ' + Object.keys(f.clamped).map(k=>k + ' → ' + f.clamped[k]).join(', ') + '.' : '';
  return '<div class="fallback-note">' + ICONS.alert + '<div><b>Best available model used.</b> '
    + 'You asked for <b>' + esc(f.requested_model || media.requested_model || '—') + '</b>, this ran on <b>'
    + esc(f.used_model || media.model || '—') + '</b>'
    + (f.reason ? ' — ' + esc(f.reason) : '') + '.' + esc(clamped) + '</div></div>';
}
function mediaMetaLine(media){
  const bits = [media.model, media.aspect_ratio,
    media.kind === 'video' && media.duration ? media.duration + 's' : '',
    media.resolution || '', media.transparent_background ? 'transparent' : '',
    media.edited ? 'edited from your image' : ''].filter(Boolean);
  return '<p class="media-meta">' + esc(bits.join(' · '))
    + (bits.length ? ' · ' : '') + 'links can expire — download anything you want to keep.</p>';
}
function mediaErrorHtml(m, i){
  const media = m.media;
  return '<div class="msg error" style="width:auto;max-width:none;margin:0">' + ICONS.alert
    + '<div style="flex:1"><div class="err-title">' + (media.kind === 'video' ? 'Video' : 'Image') + ' generation failed</div>'
    + esc(media.error || 'The gateway did not say why.')
    + '<div style="margin-top:11px;display:flex;gap:8px;flex-wrap:wrap">'
    + '<button class="ghost" onclick="regenerateMedia(' + i + ')">' + ICONS.redo + 'Try again</button>'
    + '<a class="ghost" href="/dashboard">Check accounts &amp; plan</a></div></div></div>';
}
function jobCardHtml(m, i){
  const media = m.media;
  const since = Number(media.created_ms) || Date.now();
  return '<div class="job-card" id="job-' + esc(String(media.job_id || i).replace(/[^A-Za-z0-9_-]/g, '')) + '">'
    + '<div class="job-head">' + spark('spark-spin')
    + '<div><div class="job-title">' + (media.status === 'queued' ? 'Your video is queued' : 'Creating your video…') + '</div>'
    + '<div class="job-sub">' + esc(media.model || '') + (media.duration ? ' · ' + media.duration + 's' : '')
    + (media.aspect_ratio ? ' · ' + esc(media.aspect_ratio) : '')
    + ' · <span data-job-since="' + since + '">0:00</span> elapsed</div></div>'
    + '<span class="job-status">' + esc(media.status || 'running') + '</span></div>'
    + '<div class="job-track"><i></i></div>'
    + '<p class="job-prompt">' + esc(media.prompt || '') + '</p>'
    + '<p class="media-meta">Job <span class="mono">' + esc(media.job_id || '') + '</span> — checked every 5 seconds, '
    + 'and it keeps running if you reload or switch chats.'
    + (media.poll_note ? '<br><b>' + esc(media.poll_note) + '</b>' : '') + '</p>'
    + (media.poll_note ? '<div style="margin-top:10px"><button class="ghost" onclick="resumeVideoJob(' + i + ')">'
        + ICONS.redo + 'Check again</button></div>' : '')
    + '</div>';
}
function mediaMessageHtml(m, i){
  const media = m.media || {};
  if(media.status === 'failed') return fallbackHtml(media) + mediaErrorHtml(m, i);
  if(media.kind === 'video' && (media.status === 'queued' || media.status === 'running')){
    return fallbackHtml(media) + jobCardHtml(m, i);
  }
  const urls = mediaUrls(media);
  let html = fallbackHtml(media);
  if(media.text) html += '<div class="md" style="margin-bottom:12px">' + mdToHtml(media.text) + '</div>';
  if(!urls.length){
    return html + '<div class="msg error" style="width:auto;max-width:none;margin:0">' + ICONS.alert
      + '<div><div class="err-title">Media link unavailable</div>This result has no usable link any more — '
      + 'generated links expire. Regenerate it below.</div></div>'
      + '<div style="margin-top:10px"><button class="ghost" onclick="regenerateMedia(' + i + ')">'
      + ICONS.redo + 'Regenerate</button></div>';
  }
  if(media.kind === 'video'){
    html += urls.map((u, k)=>
      '<div class="media-card"><video controls preload="metadata" src="' + esc(u) + '"></video>'
      + '<div class="media-bar">'
      + '<button onclick="downloadMedia(' + i + ',' + k + ')">' + ICONS.download + 'Download</button>'
      + '<button onclick="copyMediaLink(' + i + ',' + k + ')">' + ICONS.link + 'Copy link</button>'
      + '<button onclick="regenerateMedia(' + i + ')">' + ICONS.redo + 'Regenerate</button>'
      + '</div></div>').join('');
  } else {
    html += '<div class="gallery' + (urls.length > 1 ? ' multi' : '') + '">'
      + urls.map((u, k)=>
        '<figure class="media-card"><img alt="' + esc('Generated image: ' + String(media.prompt || '').slice(0, 120))
        + '" loading="lazy" src="' + esc(u) + '">'
        + '<figcaption class="media-bar">'
        + '<button onclick="downloadMedia(' + i + ',' + k + ')">' + ICONS.download + 'Download</button>'
        + '<button onclick="copyMediaLink(' + i + ',' + k + ')">' + ICONS.link + 'Copy link</button>'
        + '<button onclick="editGeneratedImage(' + i + ',' + k + ')">' + ICONS.wand + 'Edit</button>'
        + '<button onclick="regenerateMedia(' + i + ')">' + ICONS.redo + 'Regenerate</button>'
        + '</figcaption></figure>').join('')
      + '</div>';
  }
  return html + mediaMetaLine(media);
}
function mediaUrlAt(i, k){
  const m = history[i];
  return m && m.media ? mediaUrls(m.media)[k] : null;
}
async function copyMediaLink(i, k){
  const url = mediaUrlAt(i, k);
  if(!url) return;
  try{ await navigator.clipboard.writeText(url); toast('Link copied — it may expire'); }
  catch(e){ showError('Copy was blocked by the browser.'); }
}
async function downloadMedia(i, k){
  const url = mediaUrlAt(i, k);
  const m = history[i];
  if(!url || !m) return;
  const kind = (m.media && m.media.kind) || 'image';
  const ext = (url.split('?')[0].match(/\.(png|jpe?g|webp|gif|mp4|webm|mov)$/i) || [])[1]
    || (kind === 'video' ? 'mp4' : 'png');
  try{
    const r = await fetch(url);
    if(!r.ok) throw new Error('HTTP ' + r.status);
    const blob = await r.blob();
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'gemweb2api-' + kind + '-' + new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-') + '.' + ext;
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href), 4000);
    toast('Download started');
  }catch(e){
    /* Cross-origin media often refuses fetch; opening it still lets the
       browser save it with Ctrl+S / right-click. */
    window.open(url, '_blank', 'noopener');
    toast('Opened the file — save it from there');
  }
}
function editGeneratedImage(i, k){
  const url = mediaUrlAt(i, k);
  if(!url || streaming) return;
  setMode('image');
  attachFile.value = '';
  attachUrl.value = url;
  refreshUrlChip();
  syncModeUI();
  input.placeholder = 'Describe the edit — what should change?';
  input.focus();
  toast('Image loaded — describe the edit');
}
function regenerateMedia(i){
  const m = history[i];
  if(!m || !m.media || streaming) return;
  const media = m.media;
  setMode(media.kind === 'video' ? 'video' : 'image');
  if(media.model && modelsFor(mode).some(x=>x.id === media.model && x.available !== false)){
    selectedModelByMode[mode] = media.model;
    renderModelOptions(); refreshModelBase();
  }
  if(mode === 'image'){
    if(media.aspect_ratio) mediaOpts.image.aspect = media.aspect_ratio;
    if(media.count) mediaOpts.image.count = media.count;
    mediaOpts.image.resolution = media.resolution || '';
    mediaOpts.image.transparent = !!media.transparent_background;
  } else {
    if(media.aspect_ratio) mediaOpts.video.aspect = media.aspect_ratio;
    if(media.duration) mediaOpts.video.duration = media.duration;
    mediaOpts.video.resolution = media.resolution || '';
    if(media.audio != null) mediaOpts.video.audio = !!media.audio;
  }
  renderMediaOptions();
  clearAttachment();
  if(media.source_url){ attachUrl.value = media.source_url; refreshUrlChip(); }
  syncModeUI();
  input.value = media.prompt || '';
  autoGrow(); syncComposer();
  send();
}
function resumeVideoJob(i){
  const m = history[i];
  if(m && m.media && m.media.job_id){
    m.media.poll_note = '';
    saveHistory(); render();
    pollVideoJob(m.media.job_id);
  }
}

async function mediaApi(path, body){
  const res = await fetch(path, {method:'POST', headers: headers(), body: JSON.stringify(body)});
  let j = null;
  try{ j = await res.json(); }catch(e){}
  if(!res.ok){
    const detail = (j && j.error && j.error.message)
      || (j && typeof j.detail === 'string' && j.detail)
      || (j && j.message) || res.statusText || ('HTTP ' + res.status);
    throw new Error(detail + ' (HTTP ' + res.status + ')'
      + (keyInput.value.trim() ? '' : ' — no API key set; add one in the sidebar if auth is on.'));
  }
  return j || {};
}
async function getMediaAttachment(){
  const file = attachFile.files && attachFile.files[0];
  const url = attachUrl.value.trim();
  if(file){
    if(!(file.type || '').startsWith('image/')){
      return {error:'In ' + (mode === 'image' ? 'Create image' : 'Create video') + ' mode the attachment has to be an image — '
        + file.name + ' is not one. Switch to Chat to ask about PDFs, audio or code.'};
    }
    return {value: await readFileAsDataURL(file), label:'Attached image: ' + file.name, source_url:''};
  }
  if(url) return {value:url, label:'Attached image URL: ' + url, source_url: /^https?:\/\//i.test(url) ? url : ''};
  return null;
}
function pushMediaFailure(kind, prompt, opts, model, message, sourceUrl){
  history.push({role:'assistant',
    content: (kind === 'video' ? 'Video' : 'Image') + ' generation failed: ' + message,
    media: Object.assign({kind:kind, status:'failed', prompt:prompt, model:model,
      urls:[], error:message, source_url:sourceUrl || ''}, opts)});
  saveHistory(); render();
}
async function sendMedia(){
  if(streaming || videoLocked()) return;
  const prompt = input.value.trim();
  if(!prompt) return;
  let attachment = null;
  try{ attachment = await getMediaAttachment(); }
  catch(e){ showError('Could not read the attached image — ' + (e && e.message ? e.message : e)); return; }
  if(attachment && attachment.error){ showError(attachment.error); return; }
  const kind = mode;
  const model = modelSelect.value;
  const opts = kind === 'image'
    ? {aspect_ratio:mediaOpts.image.aspect, count:mediaOpts.image.count,
       resolution:mediaOpts.image.resolution || '', transparent_background:!!mediaOpts.image.transparent}
    : {aspect_ratio:mediaOpts.video.aspect, duration:Number(mediaOpts.video.duration),
       resolution:mediaOpts.video.resolution || '', audio:!!mediaOpts.video.audio};
  history.push({role:'user',
    content: attachment ? (prompt + '\n[' + attachment.label + ']') : prompt,
    media_request: Object.assign({kind:kind, model:model, edited:!!attachment}, opts)});
  input.value = '';
  clearAttachment();
  document.getElementById('chatSearch').value = '';
  render(); saveHistory(); renderSidebar();
  autoGrow(); syncComposer();
  if(kind === 'image') await generateImages(prompt, attachment, opts, model);
  else await startVideoJob(prompt, attachment, opts, model);
}
async function generateImages(prompt, attachment, opts, model){
  streaming = true; syncComposer();
  const bubble = document.createElement('div');
  bubble.className = 'msg assistant streaming';
  const ratio = String(opts.aspect_ratio || '1:1').replace(':', ' / ');
  bubble.innerHTML = '<div class="avatar">' + spark() + '</div><div class="msg-body">'
    + '<div class="typing" role="status"><span>' + (attachment ? 'Editing your image' : 'Creating your image')
    + (opts.count > 1 ? 's' : '') + ' with ' + esc(model) + '</span><span class="dots"><i></i><i></i><i></i></span></div>'
    + '<div class="gallery' + (opts.count > 1 ? ' multi' : '') + '" style="margin-top:12px">'
    + Array.from({length: Math.min(opts.count, 4)}, ()=>
        '<div class="shimmer" style="aspect-ratio:' + esc(ratio) + '">' + spark('spark-spin') + '</div>').join('')
    + '</div></div>';
  messagesEl.appendChild(bubble);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  try{
    const body = {model:model, prompt:prompt, n:opts.count, aspect_ratio:opts.aspect_ratio,
      response_format:'url', transparent_background:opts.transparent_background,
      auto_fallback:!!mediaOpts.auto_fallback};
    if(opts.resolution) body.resolution = opts.resolution;
    if(attachment) body.images = [attachment.value];
    const j = await mediaApi(attachment ? '/v1/images/edits' : '/v1/images/generations', body);
    const urls = (Array.isArray(j.data) ? j.data : []).map(d=>
      safeMediaUrl(d && d.url) || (d && d.b64_json ? 'data:image/png;base64,' + d.b64_json : null)).filter(Boolean);
    bubble.remove();
    if(!urls.length){
      throw new Error((j.text ? String(j.text) + ' ' : '')
        + 'No image came back. The signed-in account may have hit its image limit, or this model needs a paid plan — check Accounts in the dashboard.');
    }
    const used = j.model || model;
    history.push({role:'assistant',
      content: ((j.text ? String(j.text) + '\n\n' : '')
        + 'Generated ' + urls.length + (urls.length === 1 ? ' image' : ' images') + ' with ' + used + ' for: ' + prompt
        + '\n' + urls.filter(u=>/^https?:/i.test(u)).join('\n')).trim(),
      media: Object.assign({kind:'image', status:'succeeded', prompt:prompt, model:used,
        requested_model:model, urls:urls, text:String(j.text || ''), edited:!!attachment,
        source_url: attachment ? attachment.source_url : '', fallback:j.fallback || null,
        created_ms:Date.now()}, opts)});
    saveHistory(); render();
  }catch(e){
    bubble.remove();
    pushMediaFailure('image', prompt, opts, model,
      String(e && e.message ? e.message : e), attachment ? attachment.source_url : '');
  }finally{
    streaming = false; syncComposer(); input.focus();
  }
}
async function startVideoJob(prompt, attachment, opts, model){
  streaming = true; syncComposer();
  try{
    const body = {model:model, prompt:prompt, duration:opts.duration, aspect_ratio:opts.aspect_ratio,
      audio:opts.audio, wait:false, auto_fallback:!!mediaOpts.auto_fallback};
    if(opts.resolution) body.resolution = opts.resolution;
    if(attachment) body.image = attachment.value;
    const job = await mediaApi('/v1/videos/generations', body);
    if(!job.id && !(Array.isArray(job.data) && job.data.length)){
      throw new Error('The gateway did not return a video job id.');
    }
    const media = Object.assign({kind:'video', status:job.status || 'queued', prompt:prompt,
      model:job.model || model, requested_model:model, job_id:job.id || '', urls:[],
      text:String(job.text || ''), error:'', edited:!!attachment,
      source_url: attachment ? attachment.source_url : '', fallback:job.fallback || null,
      created_ms: epochMs(job.created_at)}, opts);
    history.push({role:'assistant', content:'Creating a video with ' + media.model + ' for: ' + prompt,
      media:media});
    saveHistory(); render();
    if(job.id && (media.status === 'queued' || media.status === 'running')) pollVideoJob(job.id);
    else if(job.id) applyVideoJob(job);
  }catch(e){
    pushMediaFailure('video', prompt, opts, model,
      String(e && e.message ? e.message : e), attachment ? attachment.source_url : '');
  }finally{
    streaming = false; syncComposer(); input.focus();
  }
}
function epochMs(value){
  const n = Number(value);
  if(!n) return Date.now();
  return n < 100000000000 ? n * 1000 : n;   /* epoch seconds or milliseconds */
}
function findJobMessage(jobId){
  const here = history.find(m=>m.media && m.media.job_id === jobId);
  if(here) return {message:here, current:true};
  for(const c of conversations){
    const m = c.history.find(x=>x.media && x.media.job_id === jobId);
    if(m) return {message:m, current:false};
  }
  return null;
}
function applyVideoJob(job){
  const found = findJobMessage(job.id);
  if(!found) return true;
  const m = found.message, media = m.media;
  const before = media.status;
  media.status = job.status || media.status;
  if(job.model) media.model = job.model;
  if(job.fallback) media.fallback = job.fallback;
  if(job.text != null) media.text = String(job.text || '');
  if(media.status === 'succeeded'){
    media.urls = (Array.isArray(job.data) ? job.data : []).map(d=>safeMediaUrl(d && d.url)).filter(Boolean);
    media.poll_note = '';
    m.content = ((media.text ? media.text + '\n\n' : '')
      + 'Generated a video with ' + media.model + ' for: ' + media.prompt
      + '\n' + media.urls.join('\n')).trim();
    if(!media.urls.length){
      media.status = 'failed';
      media.error = 'The job finished but returned no video link. Try again — if it repeats, check the account in the dashboard.';
    }
  } else if(media.status === 'failed'){
    media.error = (job.error && job.error.message) || job.message
      || 'Video generation failed upstream. Omni needs a paid Google AI plan, and Veo may not be reachable through Gemini Web.';
    media.poll_note = '';
    m.content = 'Video generation failed: ' + media.error;
  }
  if(found.current) saveHistory(); else persistConversations();
  const terminal = media.status === 'succeeded' || media.status === 'failed';
  if(found.current && !streaming && (terminal || before !== media.status)) render();
  if(terminal && media.status === 'succeeded') toast('Your video is ready');
  return terminal;
}
const activePolls = {};
function ensureVideoPolls(){
  history.forEach(m=>{
    if(m.media && m.media.kind === 'video' && m.media.job_id
        && (m.media.status === 'queued' || m.media.status === 'running') && !m.media.poll_note){
      pollVideoJob(m.media.job_id);
    }
  });
}
async function pollVideoJob(jobId){
  if(!jobId || activePolls[jobId]) return;
  activePolls[jobId] = true;
  const started = Date.now();
  let failures = 0, first = true;
  try{
    while(Date.now() - started < 20 * 60 * 1000){
      if(!first) await new Promise(r=>setTimeout(r, 5000));
      first = false;
      let job = null;
      try{
        const res = await fetch('/v1/videos/' + encodeURIComponent(jobId), {headers: headers()});
        if(res.status === 404){
          applyVideoJob({id:jobId, status:'failed',
            error:{message:'This video job is no longer on the gateway (it may have been cleaned up, or the server restarted with a fresh data folder).'}});
          return;
        }
        if(!res.ok) throw new Error('HTTP ' + res.status);
        job = await res.json();
        failures = 0;
      }catch(e){
        failures++;
        if(failures >= 6){
          const found = findJobMessage(jobId);
          if(found){
            found.message.media.poll_note = 'Could not reach the gateway to check this job — is the server still running?';
            if(found.current){ saveHistory(); if(!streaming) render(); } else persistConversations();
          }
          return;
        }
        continue;
      }
      if(applyVideoJob(job)) return;
    }
    const found = findJobMessage(jobId);
    if(found && (found.message.media.status === 'queued' || found.message.media.status === 'running')){
      found.message.media.poll_note = 'Still running after 20 minutes of checking. The job itself is not cancelled — check again whenever.';
      if(found.current){ saveHistory(); if(!streaming) render(); } else persistConversations();
    }
  }finally{
    delete activePolls[jobId];
  }
}
setInterval(()=>{
  document.querySelectorAll('[data-job-since]').forEach(el=>{
    const secs = Math.max(0, Math.floor((Date.now() - Number(el.getAttribute('data-job-since'))) / 1000));
    el.textContent = Math.floor(secs / 60) + ':' + String(secs % 60).padStart(2, '0');
  });
}, 1000);

/* ---------- welcome / messages ---------- */
const SUGGESTIONS = [
  {icon:'bulb', tone:'blue', title:'Explain something', text:'A hard idea, made simple — with one good example.',
   prompt:'Explain how large language models actually predict the next token, simply, with one concrete example and one common misconception.', send:true},
  {icon:'code', tone:'violet', title:'Write code', text:'A working script first, then the trade-offs.',
   prompt:'Write a small Python script that watches a folder on Windows and renames new screenshots by date. Code first, then how to run it.', send:true},
  {icon:'globe', tone:'teal', title:'Summarise a URL', text:'Paste a link and get the points that matter.',
   prompt:'Use your skills to fetch and summarise this URL — key points, numbers and anything surprising: ', send:false},
  {icon:'image', tone:'violet', title:'Create an image', text:'Nano Banana 3 — posters, products, transparent cut-outs.',
   mode:'image', prompt:'A cinematic product photo of a faceted glass crystal wearing sunglasses on a dark desk, blue to violet to teal rim light, shallow depth of field', send:false},
  {icon:'video', tone:'teal', title:'Create a video', text:'Gemini Omni, with sound — describe the shot.',
   mode:'video', prompt:'Slow drone push-in over a monsoon-soaked Mumbai street at dusk, neon reflections in the puddles, a train crossing a bridge in the distance, natural city audio', send:false},
  {icon:'team', tone:'violet', title:'Delegate research', text:'Split a big question across subagents.',
   prompt:'Delegate this to subagents and bring me one clear answer with sources: what is the best way to run a local LLM on a phone in 2026?', send:true}
];
function welcomeHtml(){
  const copy = {
    chat: {h:'How can <span class="grad-text">Gemini</span> help?',
      lede:'Ask anything — replies stream in live, through your own Gemweb2api gateway. Attach images, video, PDFs, audio or code, or let the model reach for its skills.',
      verb:'Chatting with', tail:' · 1,048,576-token context'},
    image: {h:'What will you <span class="grad-text">create</span>?',
      lede:'Describe it and Nano Banana paints it — or attach an image and say what should change. Precision edits, transparent backgrounds, up to ten at once on Pro.',
      verb:'Creating with', tail:''},
    video: {h:'Lights, camera, <span class="grad-text">Gemini</span>.',
      lede:'Describe the shot — movement, light, sound — and Omni renders it in the background. Add a reference image if you know how it should start.',
      verb:'Filming with', tail:''}
  }[mode];
  return '<section class="welcome">'
    + spark('welcome-spark')
    + '<h2>' + copy.h + '</h2>'
    + '<p class="lede">' + copy.lede + '</p>'
    + '<span class="model-hint"><span class="dot"></span>' + copy.verb + ' <b id="welcomeModel">'
    + esc(modelSelect.value || MODE_DEFAULTS[mode]) + '</b>' + copy.tail + '</span>'
    + '<div class="suggestions">'
    + SUGGESTIONS.map((s, i)=>
        '<button class="suggestion" onclick="useSuggestion(' + i + ')">'
        + '<span class="sug-ic ' + s.tone + '">' + ICONS[s.icon] + '</span>'
        + '<span><span class="sug-title" style="display:block">' + esc(s.title) + '</span>'
        + '<span class="sug-text" style="display:block;margin-top:3px">' + esc(s.text) + '</span></span></button>'
      ).join('')
    + '</div></section>';
}
function useSuggestion(i){
  const s = SUGGESTIONS[i];
  if(!s || streaming) return;
  if(s.mode && s.mode !== mode) setMode(s.mode);
  else if(!s.mode && mode !== 'chat') setMode('chat');
  if(videoLocked()) return;
  input.value = s.prompt;
  autoGrow(); syncComposer(); input.focus();
  if(s.send) send();
  else input.setSelectionRange(input.value.length, input.value.length);
}
function messageActions(m, i, lastUser, lastAssistant){
  let html = '<div class="actions">'
    + '<button onclick="copyMessage(' + i + ')" aria-label="Copy this message">' + ICONS.copy + 'Copy</button>';
  if(m.role === 'assistant' && i === lastAssistant && !m.media){
    html += '<button onclick="regenerate()" aria-label="Regenerate this reply">' + ICONS.redo + 'Regenerate</button>';
  }
  if(m.role === 'user' && i === lastUser){
    html += '<button onclick="editLast()" aria-label="Edit this message">' + ICONS.pencil + 'Edit</button>';
  }
  return html + '</div>';
}
function messageHtml(m, i, lastUser, lastAssistant){
  if(m.role === 'user'){
    const raw = String(m.content || '');
    const tag = raw.match(/\n\[(Attached [^\]]*)\]$/);
    const text = tag ? raw.slice(0, tag.index) : raw;
    const req = m.media_request;
    const reqTag = req ? '<span class="req-tag" style="display:flex;width:fit-content">'
      + (req.kind === 'video' ? ICONS.video + 'Create video' : ICONS.image + (req.edited ? 'Edit image' : 'Create image'))
      + esc([req.model, req.aspect_ratio, req.kind === 'video' && req.duration ? req.duration + 's' : '',
             req.kind === 'image' && req.count > 1 ? req.count + ' images' : '', req.resolution || '']
            .filter(Boolean).map(x=>' · ' + x).join('')) + '</span>' : '';
    return '<div class="msg user"><div class="user-bubble">' + reqTag + esc(text)
      + (tag ? '<span class="attach-tag" style="display:flex;width:fit-content">' + ICONS.clip + esc(tag[1]) + '</span>' : '')
      + '</div>' + messageActions(m, i, lastUser, lastAssistant) + '</div>';
  }
  return '<div class="msg assistant"><div class="avatar">' + spark() + '</div>'
    + '<div class="msg-body">' + (m.media ? mediaMessageHtml(m, i)
        : '<div class="md">' + mdToHtml(m.content) + '</div>')
    + messageActions(m, i, lastUser, lastAssistant) + '</div></div>';
}
function render(){
  const q = (document.getElementById('chatSearch').value || '').trim().toLowerCase();
  const chars = history.reduce((n,m)=>n + String(m.content||'').length, 0)
    + (document.getElementById('systemPrompt').value || '').length;
  const tokens = Math.max(0, Math.round(chars / 4));
  const pct = tokens / 10485.76;
  const pill = document.getElementById('tokenPill');
  pill.classList.toggle('show', !!history.length && mode === 'chat');
  pill.title = history.length
    ? ('About ' + tokens.toLocaleString() + ' tokens of 1,048,576 (' + pct.toFixed(1) + '% of the context window), system prompt included')
    : '';
  document.getElementById('tokenEstimate').textContent = history.length
    ? ('~' + tokens.toLocaleString() + ' tokens · ' + pct.toFixed(1) + '%') : '';
  document.getElementById('tokenFill').style.width =
    (history.length ? Math.min(100, Math.max(pct, 2)) : 0) + '%';
  renderSidebar();
  if(!history.length){ messagesEl.innerHTML = welcomeHtml(); return; }
  let lastUser = -1, lastAssistant = -1;
  history.forEach((m, i)=>{ if(m.role === 'user') lastUser = i; if(m.role === 'assistant') lastAssistant = i; });
  const shown = history.map((m,i)=>({m:m, i:i}))
    .filter(x=>!q || String(x.m.content||'').toLowerCase().includes(q));
  messagesEl.innerHTML = shown.length
    ? shown.map(x=>messageHtml(x.m, x.i, lastUser, lastAssistant)).join('')
    : '<div class="empty">No messages in this conversation match that search.<br><span style="color:var(--faint);font-size:12.5px">Matching chats are still listed in the sidebar — press Esc to clear.</span></div>';
  if(!q) messagesEl.scrollTop = messagesEl.scrollHeight;
  ensureVideoPolls();
}
async function copyMessage(i){
  try{ await navigator.clipboard.writeText(String((history[i]||{}).content || '')); toast('Message copied'); }
  catch(e){ showError('Copy was blocked by the browser.'); }
}
function regenerate(){
  if(streaming) return;
  const tail = history[history.length - 1];
  if(tail && tail.media && tail.media.status !== 'queued' && tail.media.status !== 'running'){
    regenerateMedia(history.length - 1); return;
  }
  while(history.length && history[history.length-1].role === 'assistant') history.pop();
  const last = history.pop();
  if(!last || last.role !== 'user'){ if(last) history.push(last); return; }
  saveHistory(); render();
  input.value = String(last.content || '').replace(/\n\[Attached [^\]]*\]$/, '');
  autoGrow(); syncComposer();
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
  input.value = text; autoGrow(); syncComposer(); input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
}
function exportChat(){
  const bundle = {format:'gemini-web2api-chat', format_version:1,
    exported_at:new Date().toISOString(), model:modelSelect.value,
    system_prompt:document.getElementById('systemPrompt').value, history:history};
  const url = URL.createObjectURL(new Blob([JSON.stringify(bundle, null, 2)], {type:'application/json'}));
  const a = document.createElement('a'); a.href = url;
  a.download = 'gemini-web2api-chat.json'; a.click(); URL.revokeObjectURL(url);
  toast('Conversation exported');
}
async function importChat(file){
  try{
    const data = JSON.parse(await file.text());
    const rows = Array.isArray(data) ? data : data.history;
    if(!Array.isArray(rows)) throw new Error('no history list in that file');
    if(history.length) saveHistory();
    activeId = null; /* an import lands as its own chat, never over the open one */
    history = rows.filter(m=>m && (m.role==='user' || m.role==='assistant')
      && typeof m.content === 'string')
      .map(m=>({role:m.role, content:m.content,
        media: (m.media && typeof m.media === 'object') ? m.media : undefined,
        media_request: (m.media_request && typeof m.media_request === 'object') ? m.media_request : undefined}))
      .slice(-200);
    if(data.system_prompt) setSystemPrompt(String(data.system_prompt));
    saveHistory(); render(); closeDrawer(); toast('Conversation imported');
  }catch(e){ showError('Could not import that chat — ' + (e && e.message ? e.message : e)); }
}

/* ---------- system prompt, presets, theme ---------- */
function refreshSystemDot(){
  document.getElementById('systemDot').style.display =
    document.getElementById('systemPrompt').value.trim() ? 'block' : 'none';
}
function setSystemPrompt(text){
  document.getElementById('systemPrompt').value = text;
  localStorage.setItem('gw2a_system_prompt', text);
  refreshSystemDot();
}
function toggleSystemPanel(event){
  if(event) event.stopPropagation();
  const p = document.getElementById('systemPanel');
  const open = p.classList.toggle('open');
  document.getElementById('systemBtn').setAttribute('aria-expanded', open ? 'true' : 'false');
  if(open) document.getElementById('systemPrompt').focus();
}
function closeSystemPanel(){
  document.getElementById('systemPanel').classList.remove('open');
  document.getElementById('systemBtn').setAttribute('aria-expanded', 'false');
}
document.addEventListener('click', (e)=>{
  const p = document.getElementById('systemPanel');
  if(p.classList.contains('open') && !p.contains(e.target)) closeSystemPanel();
});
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
  const select = document.getElementById('presetSelect');
  const keep = select.value; /* rebuilding the options must not reset the choice */
  select.innerHTML = all.map((p,i)=>'<option value="'+i+'">'+esc(p.name)+'</option>').join('');
  if(keep !== '' && Number(keep) < all.length) select.value = keep;
  return all;
}
function applyPreset(){
  const p = refreshPresets()[Number(document.getElementById('presetSelect').value)];
  if(p){ setSystemPrompt(p.system_prompt || ''); render(); toast('Preset applied: ' + p.name); }
}
function savePreset(){
  const name = prompt('Preset name?'); if(!name) return;
  const rows = userPresets().filter(p=>p.name !== name);
  rows.push({name:name.slice(0,80), system_prompt:document.getElementById('systemPrompt').value});
  localStorage.setItem('gw2a_presets', JSON.stringify(rows.slice(-50)));
  refreshPresets();
  document.getElementById('presetSelect').value = String(BUILTIN_PRESETS.length + rows.slice(-50).length - 1);
  toast('Preset saved');
}
function deletePreset(){
  const all = refreshPresets();
  const p = all[Number(document.getElementById('presetSelect').value)];
  if(!p || BUILTIN_PRESETS.some(b=>b.name===p.name)){ toast('Built-in presets stay put'); return; }
  localStorage.setItem('gw2a_presets', JSON.stringify(userPresets().filter(x=>x.name!==p.name)));
  document.getElementById('presetSelect').value = '0';
  refreshPresets(); toast('Preset deleted');
}
function applyTheme(theme){
  document.documentElement.setAttribute('data-theme', theme);
  document.getElementById('themeLabel').textContent = theme === 'light' ? 'Dark' : 'Light';
  localStorage.setItem('gw2a_theme', theme);
}
function toggleTheme(){
  applyTheme(document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light');
}
function clearChat(){
  if(streaming || !history.length) return;
  if(!confirm('Clear this conversation?')) return;
  history = []; saveHistory(); render(); closeDrawer(); input.focus();
}

/* ---------- composer & attachments ---------- */
function autoGrow(){
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 208) + 'px';
  input.style.overflowY = input.scrollHeight > 208 ? 'auto' : 'hidden';
}
function syncComposer(){ sendBtn.disabled = streaming || !input.value.trim(); }
input.addEventListener('input', ()=>{ autoGrow(); syncComposer(); });
function fileKindLabel(name, type){
  const n = String(name || '').toLowerCase();
  if(String(type || '').startsWith('image/')) return 'Image';
  if(String(type || '').startsWith('video/') || isVideoTarget(n)) return 'Video';
  if(String(type || '').startsWith('audio/')) return 'Audio';
  if(n.endsWith('.pdf')) return 'PDF document';
  return 'Text / code file';
}
function showAttachChip(name, kind, thumbHtml){
  document.getElementById('attachThumb').innerHTML = thumbHtml;
  attachName.textContent = name;
  attachName.title = name;
  document.getElementById('attachKind').textContent = kind + ' · sent with your next message';
  document.getElementById('attachChip').classList.add('show');
}
function hideAttachChip(){
  document.getElementById('attachChip').classList.remove('show');
  document.getElementById('attachThumb').innerHTML = '';
  attachName.textContent = '';
  if(thumbUrl){ URL.revokeObjectURL(thumbUrl); thumbUrl = null; }
}
function clearAttachment(){
  attachFile.value = ''; attachUrl.value = '';
  hideAttachChip(); closeUrlPanel();
  document.getElementById('attachBtn').classList.remove('on');
  syncModeUI();
}
function toggleUrlPanel(){
  const p = document.getElementById('urlPanel');
  const open = p.classList.toggle('open');
  document.getElementById('urlBtn').classList.toggle('on', open || !!attachUrl.value.trim());
  if(open) attachUrl.focus();
}
function closeUrlPanel(){
  document.getElementById('urlPanel').classList.remove('open');
  document.getElementById('urlBtn').classList.toggle('on', !!attachUrl.value.trim());
}
attachFile.addEventListener('change', ()=>{
  const f = attachFile.files && attachFile.files[0];
  if(!f){ hideAttachChip(); return; }
  attachUrl.value = ''; closeUrlPanel();
  hideAttachChip();
  let thumb = ICONS.file;
  if((f.type || '').startsWith('image/')){
    thumbUrl = URL.createObjectURL(f);
    thumb = '<img alt="" src="' + thumbUrl + '">';
  }
  const size = f.size > 1048576 ? (f.size / 1048576).toFixed(1) + ' MB'
    : f.size > 1024 ? Math.round(f.size / 1024) + ' KB' : f.size + ' B';
  showAttachChip(f.name, fileKindLabel(f.name, f.type) + ' · ' + size, thumb);
  document.getElementById('attachBtn').classList.add('on');
  syncModeUI();
  input.focus();
});
function refreshUrlChip(){
  const url = attachUrl.value.trim();
  if(url){ attachFile.value = ''; document.getElementById('attachBtn').classList.remove('on'); }
  if(!url){ hideAttachChip(); return; }
  let name = url;
  try{ name = decodeURIComponent(url.split('?')[0].split('/').filter(Boolean).pop() || url); }catch(e){}
  showAttachChip(name, fileKindLabel(url.split('?')[0], '') + ' from a URL', ICONS.link);
}
attachUrl.addEventListener('input', ()=>{ refreshUrlChip(); syncModeUI(); });
attachUrl.addEventListener('keydown', (e)=>{
  if(e.key === 'Enter'){ e.preventDefault(); closeUrlPanel(); input.focus(); }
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
  let rows = [];
  const planPromise = loadPlan();   /* /v1/plan, in parallel; failure = unknown */
  try{
    const r = await fetch('/v1/models', {headers: headers()});
    if(r.ok){ const j = await r.json(); rows = (j.data || []).filter(m=>m && m.id); }
  }catch(e){ /* offline / unauthorised: fall back to the known registry */ }
  await planPromise;
  if(!rows.length) rows = FALLBACK_MODELS.slice();
  /* An older gateway may not list media kinds yet — keep the modes usable
     with the known registry; the endpoints will answer honestly. */
  ['chat','image','video'].forEach(kind=>{
    if(!rows.some(m=>modelKind(m) === kind)){
      rows = rows.concat(FALLBACK_MODELS.filter(m=>m.kind === kind));
    }
  });
  allModels = rows;
  modelBaseUrls = {};
  rows.forEach(m=>{ if(m.base_url) modelBaseUrls[m.id] = m.base_url; });
  renderModelOptions();
  refreshModelBase();
  renderMediaOptions();
  syncModeUI();
}
function refreshModelBase(){
  const base = modelBaseUrls[modelSelect.value] || '';
  modelBaseEl.textContent = base;
  const chip = document.getElementById('baseChip');
  chip.classList.toggle('show', !!base);
  chip.title = base ? ('Base URL: ' + base + '  ·  model: ' + modelSelect.value) : '';
  const hint = document.getElementById('welcomeModel');
  if(hint) hint.textContent = modelSelect.value;
}
async function copyModelBase(){
  const base = modelBaseUrls[modelSelect.value] || modelBaseEl.textContent;
  if(!base) return;
  try{ await navigator.clipboard.writeText(base); toast('Base URL copied'); }
  catch(e){ showError('Copy was blocked by the browser.'); }
}
modelSelect.addEventListener('change', ()=>{
  selectedModelByMode[mode] = modelSelect.value;
  modelSelect.title = modelSelect.value;
  refreshModelBase();
  renderMediaOptions();
});
function showError(text){
  const welcome = messagesEl.querySelector('.welcome');
  if(welcome && history.length) welcome.remove();
  const div = document.createElement('div');
  div.className = 'msg error';
  div.setAttribute('role', 'alert');
  div.innerHTML = ICONS.alert + '<div><div class="err-title">Something went wrong</div>' + esc(text) + '</div>';
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}
function withStreamCursor(html){
  const cursor = '<span class="stream-cursor" aria-hidden="true"></span>';
  /* Keep the cursor on the last text line rather than under the block. */
  return /<\/(p|li|h[1-6]|td)>$/.test(html)
    ? html.replace(/<\/(p|li|h[1-6]|td)>$/, cursor + '</$1>')
    : html + cursor;
}
async function send(){
  if(streaming) return;
  if(mode !== 'chat') return sendMedia();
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
  clearAttachment();
  document.getElementById('chatSearch').value = '';
  render(); saveHistory(); renderSidebar();
  streaming = true; autoGrow(); syncComposer();
  const bubble = document.createElement('div');
  bubble.className = 'msg assistant streaming';
  bubble.innerHTML = '<div class="avatar">' + spark() + '</div><div class="msg-body">'
    + '<div class="typing" role="status" aria-label="Gemini is thinking">' + spark('spark-spin')
    + '<span>Gemini is thinking</span><span class="dots"><i></i><i></i><i></i></span></div>'
    + '<div class="md" style="display:none"></div></div>';
  messagesEl.appendChild(bubble);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  const typing = bubble.querySelector('.typing');
  const body = bubble.querySelector('.md');
  let full = '';
  let frame = null;
  function paint(){
    frame = null;
    if(typing) typing.remove();
    body.style.display = '';
    body.innerHTML = withStreamCursor(mdToHtml(full));
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }
  try{
    const res = await fetch('/v1/chat/completions', {
      method:'POST', headers: headers(),
      body: JSON.stringify({model: modelSelect.value,
        messages: (document.getElementById('systemPrompt').value.trim()
          ? [{role:'system', content: document.getElementById('systemPrompt').value.trim()}] : [])
          .concat(history.slice(0, -1).map(m=>({role:m.role, content:m.content})), [userMsg]), stream: true}),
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
          if(d && d.content){
            full += d.content;
            /* Markdown re-render, at most once per animation frame. */
            if(!frame) frame = requestAnimationFrame(paint);
          }
        }
      }
    }
    if(frame) cancelAnimationFrame(frame);
    bubble.remove();
    if(full){ history.push({role:'assistant', content:full}); saveHistory(); }
    render();
  }catch(e){
    if(frame) cancelAnimationFrame(frame);
    bubble.remove();
    if(full){ history.push({role:'assistant', content:full}); saveHistory(); render(); }
    showError('Could not get a reply — ' + (e && e.message ? e.message : e) +
      (keyInput.value.trim() ? '' : ' (No API key set — add one in the sidebar.)'));
  }finally{
    streaming = false; syncComposer(); input.focus();
  }
}
input.addEventListener('keydown', (e)=>{ if(e.key === 'Enter' && !e.shiftKey){ e.preventDefault(); send(); } });
document.getElementById('chatSearch').addEventListener('input', render);
document.getElementById('systemPrompt').value = localStorage.getItem('gw2a_system_prompt') || '';
document.getElementById('systemPrompt').addEventListener('change', (e)=>{ setSystemPrompt(e.target.value); render(); });
document.getElementById('systemPrompt').addEventListener('input', refreshSystemDot);
document.getElementById('importFile').addEventListener('change', (e)=>{
  if(e.target.files[0]) importChat(e.target.files[0]); e.target.value = ''; });
document.addEventListener('keydown', (e)=>{
  if((e.ctrlKey || e.metaKey) && (e.key === '/' || e.key.toLowerCase() === 'k')){
    e.preventDefault(); openDrawer(); document.getElementById('chatSearch').focus();
    document.getElementById('chatSearch').select();
  }
  else if((e.ctrlKey || e.metaKey) && e.key === 'Enter'){ e.preventDefault(); send(); }
  else if((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 'r'){ e.preventDefault(); regenerate(); }
  else if(e.key === 'Escape'){
    closeSystemPanel(); closeUrlPanel(); closeDrawer();
    const s = document.getElementById('chatSearch');
    if(s.value){ s.value = ''; render(); }
  }
});
applyTheme(document.documentElement.getAttribute('data-theme')
  || localStorage.getItem('gw2a_theme')
  || (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'));
refreshPresets();
refreshSystemDot();
if('serviceWorker' in navigator){ navigator.serviceWorker.register('/sw.js').catch(()=>{}); }
refreshHint();
allModels = FALLBACK_MODELS.slice();
document.body.setAttribute('data-mode', 'chat');
const startHash = String(location.hash || '').replace('#', '').toLowerCase();
if(startHash === 'image' || startHash === 'video') setMode(startHash, true);
else { renderModelOptions(); render(); }
window.addEventListener('hashchange', ()=>{
  const h = String(location.hash || '').replace('#', '').toLowerCase();
  if(h === 'image' || h === 'video' || h === 'chat') setMode(h, true);
});
autoGrow();
syncComposer();
loadModels().then(()=>{ if(!history.length) render(); });
</script>
</body>
</html>
"""



# ---------------------------------------------------------------------------
# Spatial 3D glass layer (dashboard / chat / docs)
#
# Design system derived 2026-12-11 from the MIT-licensed UI/UX Pro Max
# skill data (nextlevelbuilder/ui-ux-pro-max-skill), read as text only:
#   * Product rows: "AI/Chatbot Platform" (AI-Native UI + Glassmorphism),
#     "Developer Tool / IDE" and "API Developer Portal" (dark, fast,
#     keyboard-first, copy-paste clarity) -- so depth serves the console,
#     never the other way round.
#   * Styles: "Spatial UI (VisionOS)" (frosted panels, depth layers,
#     dynamic lighting, gaze-hover), "Dimensional Layering" (4-level
#     elevation, translateZ, spatial hierarchy), "Glassmorphism"
#     (backdrop blur, translucent face, light-source reflection) and a
#     restrained slice of "3D & Hyperrealism" / "Tactile Digital"
#     (multi-layer realistic shadows, physics-ish press). That style row
#     warns against full hyperrealism on data tables/forms and low-end
#     devices, so tables, logs and code stay calm and flat-readable.
#   * "Aurora UI" mesh ambience behind the glass (slow, decorative layer
#     only), "Modern Dark" ambient blobs + expo-out easing.
#   * Palette: AI/Chatbot row (#7C3AED violet, #A78BFA, #0891B2 cyan)
#     reconciled with the existing Gemini blue->violet->teal brand.
#   * Typography: "Tech Startup" / "Developer Mono" intent (geometric
#     sans + precise mono) mapped to offline system fonts -- Segoe UI
#     Variable + Cascadia Code. No webfonts, no CDNs, no GSAP/Three.js:
#     the skill's motion presets (hover tilt 200-300ms power2.out,
#     complex 3D tilt with clamped pull, subtle parallax on decorative
#     layers only) are reimplemented in vanilla CSS/JS below.
#   * UX rules applied: Excessive Motion (1-2 key motions per view),
#     Reduced Motion, Hover vs Tap (tilt is decoration, never the only
#     way to reach an action), Continuous Animation kept near-still,
#     WCAG AA contrast, visible focus, >=44px touch targets on coarse
#     pointers, no emoji icons, no layout-shifting press states.
# One shared block is injected into all three pages so the console,
# chat and docs are literally the same material.
# ---------------------------------------------------------------------------

_SPATIAL_3D_CSS = r"""
/* ===== Spatial 3D glass (UI/UX Pro Max: Spatial UI + Dimensional
   Layering + Glassmorphism). Light comes from the top-left everywhere,
   like a real room: bright top edge, shaded bottom edge, contact
   shadow under every slab, specular glare that follows the cursor. */
:root{
  --z1:0 1px 1px rgba(0,0,0,.28),0 4px 10px -4px rgba(0,0,0,.38);
  --z2:0 1px 1px rgba(0,0,0,.30),0 8px 18px -8px rgba(0,0,0,.48),0 24px 44px -20px rgba(0,0,0,.55);
  --z3:0 2px 2px rgba(0,0,0,.32),0 14px 28px -10px rgba(0,0,0,.55),0 42px 76px -28px rgba(0,0,0,.68);
  --z4:0 2px 3px rgba(0,0,0,.36),0 22px 44px -12px rgba(0,0,0,.62),0 70px 130px -36px rgba(0,0,0,.78);
  --glass-edge:inset 0 1px 0 rgba(255,255,255,.22),inset 1px 0 0 rgba(255,255,255,.07),
    inset -1px 0 0 rgba(255,255,255,.03),inset 0 -1px 0 rgba(0,0,0,.42),
    inset 0 14px 22px -18px rgba(255,255,255,.20),inset 0 -22px 30px -24px rgba(0,0,0,.55);
  --glass-face:linear-gradient(150deg,rgba(255,255,255,.105) 0%,rgba(255,255,255,.045) 34%,
    rgba(255,255,255,.012) 58%,rgba(124,58,237,.045) 82%,rgba(8,145,178,.05) 100%);
  --glass-base:rgba(17,22,36,.66);
  --glass-line:rgba(255,255,255,.14);
  --sheen:rgba(255,255,255,.20); --glare-core:rgba(255,255,255,.30);
  --glare-halo:rgba(167,139,250,.16); --well:rgba(3,5,11,.55);
  --well-edge:inset 0 2px 5px rgba(0,0,0,.55),inset 0 -1px 0 rgba(255,255,255,.09),inset 1px 0 3px rgba(0,0,0,.30);
  --expo:cubic-bezier(.16,1,.3,1); --spring:cubic-bezier(.34,1.35,.5,1);
  --par-x:0px; --par-y:0px;
}
[data-theme="light"]{
  --z1:0 1px 1px rgba(30,41,82,.10),0 4px 10px -4px rgba(30,41,82,.14);
  --z2:0 1px 1px rgba(30,41,82,.10),0 8px 18px -8px rgba(30,41,82,.18),0 24px 44px -20px rgba(30,41,82,.22);
  --z3:0 2px 2px rgba(30,41,82,.11),0 14px 28px -10px rgba(30,41,82,.20),0 42px 76px -28px rgba(30,41,82,.28);
  --z4:0 2px 3px rgba(30,41,82,.12),0 22px 44px -12px rgba(30,41,82,.24),0 70px 130px -36px rgba(30,41,82,.34);
  --glass-edge:inset 0 1px 0 rgba(255,255,255,.95),inset 1px 0 0 rgba(255,255,255,.65),
    inset -1px 0 0 rgba(30,41,82,.05),inset 0 -1px 0 rgba(30,41,82,.14),
    inset 0 14px 22px -18px rgba(255,255,255,.9),inset 0 -22px 30px -24px rgba(30,41,82,.16);
  --glass-face:linear-gradient(150deg,rgba(255,255,255,.92) 0%,rgba(255,255,255,.68) 38%,
    rgba(238,242,255,.58) 68%,rgba(224,231,255,.62) 100%);
  --glass-base:rgba(255,255,255,.55); --glass-line:rgba(30,41,82,.13);
  --sheen:rgba(255,255,255,.75); --glare-core:rgba(255,255,255,.85);
  --glare-halo:rgba(124,58,237,.10); --well:rgba(226,232,246,.75);
  --well-edge:inset 0 2px 5px rgba(30,41,82,.16),inset 0 -1px 0 rgba(255,255,255,.95),inset 1px 0 3px rgba(30,41,82,.08);
}
/* Ambient room: aurora orbs with real falloff + a floor glow, so the
   backdrop blur has something physical to blur. Decorative layer only
   (skill parallax rule); drifts a few px opposite the cursor. */
body::after{content:"";position:fixed;inset:-70px;z-index:0;pointer-events:none;
  background:
    radial-gradient(340px 340px at 16% 12%,rgba(79,140,255,.30),rgba(79,140,255,.10) 46%,transparent 72%),
    radial-gradient(400px 400px at 86% 6%,rgba(124,58,237,.30),rgba(155,114,242,.11) 48%,transparent 74%),
    radial-gradient(360px 300px at 72% 92%,rgba(8,145,178,.24),rgba(45,212,191,.08) 50%,transparent 74%),
    radial-gradient(240px 200px at 34% 86%,rgba(167,139,250,.16),transparent 72%),
    radial-gradient(120% 46% at 50% 118%,rgba(91,108,255,.13),transparent 70%);
  transform:translate3d(var(--par-x),var(--par-y),0) scale(1.03);
  transition:transform .9s var(--expo)}
[data-theme="light"] body::after{opacity:.62}
/* The glass slab itself: translucent face, thickness edges, layered
   contact/ambient/key shadows. Blur stays modest (14px) and only on
   real panels -- Windows laptops, not showroom hardware. */
.card,details.fold,.stat,.quick-card,.account,.model,.skill,.tile,.hero,
.login-card,.suggestion,.job-card,#composer,.modal,.toast,#toast{
  background-image:var(--glass-face);background-color:var(--glass-base);
  border:1px solid var(--glass-line);
  box-shadow:var(--z2),var(--glass-edge);
  backdrop-filter:blur(14px) saturate(150%);-webkit-backdrop-filter:blur(14px) saturate(150%)}
.hero,.login-card,.modal{box-shadow:var(--z4),var(--glass-edge);border-radius:22px}
#composer{box-shadow:var(--z3),var(--glass-edge)}
.card.pad0,.code-block,.codeblock,pre.log{box-shadow:var(--z2),inset 0 1px 0 rgba(255,255,255,.10),inset 0 -1px 0 rgba(0,0,0,.4)}
/* Data stays readable: tables/logs/code get elevation, never tilt. */
.sidebar,#sidebar{
  background-image:linear-gradient(168deg,rgba(255,255,255,.075),rgba(255,255,255,.015) 42%,rgba(124,58,237,.05));
  box-shadow:18px 0 44px -24px rgba(0,0,0,.62),inset -1px 0 0 rgba(255,255,255,.10),inset 0 1px 0 rgba(255,255,255,.14);
  backdrop-filter:blur(20px) saturate(160%);-webkit-backdrop-filter:blur(20px) saturate(160%)}
.topbar,#topbar{
  background-image:linear-gradient(180deg,rgba(255,255,255,.07),rgba(255,255,255,.01));
  box-shadow:0 14px 34px -22px rgba(0,0,0,.65),inset 0 1px 0 rgba(255,255,255,.13),inset 0 -1px 0 rgba(0,0,0,.28);
  backdrop-filter:blur(18px) saturate(155%);-webkit-backdrop-filter:blur(18px) saturate(155%)}
/* Cursor-tracked tilt targets. Perspective lives in the JS transform
   so grids never need a shared 3D context (no clipping surprises). */
.gw-tilt{position:relative;transform-style:preserve-3d;
  transition:transform .55s var(--spring),box-shadow .35s var(--expo)}
.gw-tilt.gw-live{transition:transform .12s ease-out,box-shadow .25s var(--expo);will-change:transform;
  box-shadow:var(--z3),var(--glass-edge)}
.gw-glare{position:absolute;inset:0;border-radius:inherit;pointer-events:none;z-index:4;opacity:0;
  background:
    radial-gradient(300px 300px at var(--gx,50%) var(--gy,0%),var(--glare-core),var(--glare-halo) 42%,transparent 72%),
    linear-gradient(115deg,transparent 34%,var(--sheen) 49%,transparent 63%);
  background-size:auto,260% 260%;background-position:0 0,var(--gx,50%) var(--gy,50%);
  mix-blend-mode:screen;transition:opacity .3s var(--expo)}
[data-theme="light"] .gw-glare{mix-blend-mode:soft-light}
.gw-tilt.gw-live .gw-glare{opacity:1}
/* Inner depth: icons and headline numbers sit proud of the glass. */
.gw-tilt .tile-ic,.gw-tilt .sug-ic,.gw-tilt .empty-ic{transform:translateZ(22px)}
.gw-tilt .value,.gw-tilt .model-name,.gw-tilt .account-name,.gw-tilt .q-title{transform:translateZ(14px)}
.tile-ic,.sug-ic,.empty-ic,.check-ic{
  background-image:linear-gradient(150deg,rgba(255,255,255,.26),rgba(255,255,255,.05) 46%,rgba(0,0,0,.14));
  box-shadow:var(--z1),inset 0 1px 0 rgba(255,255,255,.38),inset 0 -2px 4px rgba(0,0,0,.22)}
/* The spark, as a cut-glass object: faceted tile, specular streak,
   soft cast shadow, gentle float (stilled by reduced motion). */
.logo-tile{position:relative;overflow:hidden;border-radius:14px;
  background:linear-gradient(150deg,rgba(147,183,255,.42) 0%,rgba(79,140,255,.24) 30%,
    rgba(124,58,237,.30) 58%,rgba(8,145,178,.34) 100%);
  border:1px solid rgba(255,255,255,.34);
  box-shadow:0 3px 5px rgba(0,0,0,.34),0 12px 24px -8px rgba(79,90,255,.55),
    inset 0 1px 0 rgba(255,255,255,.65),inset 1px 0 0 rgba(255,255,255,.22),
    inset 0 -3px 6px rgba(10,8,40,.42),inset -2px 0 5px rgba(10,8,40,.18);
  animation:gw-float 6s ease-in-out infinite}
.logo-tile::after{content:"";position:absolute;inset:0;pointer-events:none;
  background:linear-gradient(122deg,rgba(255,255,255,.55) 0%,rgba(255,255,255,.14) 30%,transparent 52%),
    linear-gradient(0deg,transparent 62%,rgba(255,255,255,.10))}
.logo-tile svg{position:relative;z-index:1;
  filter:drop-shadow(0 1px 1px rgba(255,255,255,.45)) drop-shadow(0 3px 4px rgba(12,8,50,.55))}
@keyframes gw-float{0%,100%{transform:translateY(0) rotate(-1deg)}50%{transform:translateY(-2.5px) rotate(1.2deg)}}
.hero-spark,.welcome-spark,.model-spark{
  filter:drop-shadow(0 2px 2px rgba(255,255,255,.25)) drop-shadow(0 14px 22px rgba(99,80,255,.5));
  animation:gw-float 7s ease-in-out infinite}
/* Physical buttons: raised cap, lit top, shaded underside, coloured
   cast shadow; press collapses the shadow like a real key. No layout
   bounds ever change (skill: stable interaction states). */
.btn,.btn-primary{
  background-image:linear-gradient(180deg,rgba(255,255,255,.34),rgba(255,255,255,.06) 46%,rgba(0,0,0,.16)),
    linear-gradient(135deg,#4f8cff,#7c3aed 55%,#0d9488);
  border:1px solid rgba(255,255,255,.30);text-shadow:0 1px 2px rgba(10,8,50,.35);
  box-shadow:0 2px 3px rgba(0,0,0,.32),0 12px 24px -8px rgba(99,80,255,.62),
    inset 0 1px 0 rgba(255,255,255,.55),inset 0 -2px 4px rgba(10,8,50,.34);
  transition:filter .18s var(--expo),transform .16s var(--expo),box-shadow .18s var(--expo),background .18s,border-color .18s,color .18s}
.btn:hover,.btn-primary:hover{transform:translateY(-1.5px);
  box-shadow:0 3px 4px rgba(0,0,0,.30),0 18px 34px -10px rgba(99,80,255,.72),
    inset 0 1px 0 rgba(255,255,255,.62),inset 0 -2px 4px rgba(10,8,50,.30)}
.btn:active,.btn-primary:active{transform:translateY(1px) scale(.985);
  box-shadow:0 1px 2px rgba(0,0,0,.36),0 5px 12px -6px rgba(99,80,255,.55),
    inset 0 2px 6px rgba(10,8,50,.38),inset 0 -1px 0 rgba(255,255,255,.22)}
.btn.ghost,.btn.danger,.icon-btn,.theme-btn{
  background-image:linear-gradient(180deg,rgba(255,255,255,.13),rgba(255,255,255,.03) 48%,rgba(0,0,0,.10));
  box-shadow:var(--z1),inset 0 1px 0 rgba(255,255,255,.22),inset 0 -1px 0 rgba(0,0,0,.28);text-shadow:none}
.btn.ghost:active,.icon-btn:active{transform:translateY(1px) scale(.97);
  box-shadow:inset 0 2px 6px rgba(0,0,0,.34),inset 0 -1px 0 rgba(255,255,255,.12)}
#sendBtn{box-shadow:0 2px 3px rgba(0,0,0,.34),0 12px 26px -8px rgba(99,80,255,.75),
  inset 0 1px 0 rgba(255,255,255,.6),inset 0 -3px 6px rgba(10,8,50,.38)}
/* Wells, not boxes: inputs are carved in; focus lights the rim. */
input,select,textarea{background-color:var(--well);box-shadow:var(--well-edge)}
input:focus,select:focus,textarea:focus{
  box-shadow:var(--well-edge),0 0 0 3px rgba(91,140,255,.30),0 0 22px -6px rgba(124,58,237,.55)}
.badge,.pill,.pill-chip,.base-chip,.status-pill,.token-pill,.aspect-chip,.url-chip,.req-tag,.attach-tag{
  background-image:linear-gradient(180deg,rgba(255,255,255,.16),rgba(255,255,255,.02) 52%,rgba(0,0,0,.10));
  box-shadow:0 2px 5px -2px rgba(0,0,0,.4),inset 0 1px 0 rgba(255,255,255,.26),inset 0 -1px 0 rgba(0,0,0,.22)}
.switch{box-shadow:inset 0 2px 5px rgba(0,0,0,.48),inset 0 -1px 0 rgba(255,255,255,.14),0 1px 0 rgba(255,255,255,.08)}
.switch::after{background:linear-gradient(160deg,#ffffff,#c3cbe0 58%,#8d99b5);
  box-shadow:0 2px 5px rgba(0,0,0,.5),inset 0 1px 0 #fff,inset 0 -2px 3px rgba(30,41,82,.35)}
.nav-item,.conv{transition:background .18s,color .18s,transform .2s var(--expo),box-shadow .2s var(--expo)}
.nav-item:hover,.conv:hover{transform:translateX(2px)}
.nav-item.active,.conv.active{
  box-shadow:var(--z1),inset 0 1px 0 rgba(255,255,255,.24),inset 0 -1px 0 rgba(0,0,0,.26)}
.tabs,.segmented{box-shadow:var(--well-edge)}
.tabs button.active,.tabs .tab.active,.segmented button.on,.segmented .on{
  box-shadow:0 3px 8px -2px rgba(0,0,0,.5),inset 0 1px 0 rgba(255,255,255,.34),inset 0 -2px 4px rgba(0,0,0,.20)}
.bar-track,.token-track,.job-track,.track{box-shadow:inset 0 2px 5px rgba(0,0,0,.5),inset 0 -1px 0 rgba(255,255,255,.10)}
.bar-fill{box-shadow:inset 0 1px 0 rgba(255,255,255,.55),0 0 14px -2px rgba(124,58,237,.75)}
/* Chat: bubbles float, generated media sits in a device-like frame. */
.user-bubble{
  background-image:linear-gradient(150deg,rgba(255,255,255,.20),rgba(255,255,255,.03) 44%,rgba(0,0,0,.10)),
    linear-gradient(135deg,rgba(79,140,255,.34),rgba(124,58,237,.30));
  box-shadow:var(--z2),inset 0 1px 0 rgba(255,255,255,.38),inset 0 -2px 5px rgba(10,8,50,.28)}
.media-card{position:relative;border-radius:20px;padding:6px;
  background:linear-gradient(160deg,rgba(255,255,255,.22),rgba(255,255,255,.05) 40%,rgba(0,0,0,.22)),var(--glass-base);
  border:1px solid var(--glass-line);box-shadow:var(--z3),var(--glass-edge)}
.media-card img,.media-card video{border-radius:15px;
  box-shadow:inset 0 0 0 1px rgba(255,255,255,.16),0 1px 0 rgba(255,255,255,.18)}
.avatar{box-shadow:var(--z1),inset 0 1px 0 rgba(255,255,255,.45),inset 0 -2px 4px rgba(10,8,50,.30)}
/* Entrances with depth, toasts that arrive in the room. */
@keyframes gw-rise{from{opacity:0;transform:perspective(1100px) translateY(14px) rotateX(4deg)}
  to{opacity:1;transform:perspective(1100px) translateY(0) rotateX(0)}}
.page,.welcome,.login-card{animation:gw-rise .5s var(--expo)}
@keyframes gw-toast{from{opacity:0;transform:perspective(800px) translateY(16px) rotateX(-9deg) scale(.97)}
  to{opacity:1;transform:perspective(800px) translateY(0) rotateX(0) scale(1)}}
.toast{animation:gw-toast .42s var(--spring)}
.skel,.skeleton,.shimmer{position:relative;overflow:hidden}
.gw-fx-btn{display:inline-flex;align-items:center;gap:7px;margin-top:10px;padding:7px 12px;
  border-radius:999px;border:1px solid var(--glass-line);color:var(--muted);cursor:pointer;
  font:inherit;font-size:12px;font-weight:620;
  background-image:linear-gradient(180deg,rgba(255,255,255,.14),rgba(255,255,255,.02) 52%,rgba(0,0,0,.10));
  background-color:var(--panel2);
  box-shadow:var(--z1),inset 0 1px 0 rgba(255,255,255,.24),inset 0 -1px 0 rgba(0,0,0,.24)}
.gw-fx-btn:hover{color:var(--text)}
.gw-fx-btn .gw-fx-dot{width:7px;height:7px;border-radius:99px;background:var(--teal);
  box-shadow:0 0 8px rgba(45,212,191,.9),inset 0 1px 0 rgba(255,255,255,.8)}
.gw-fx-btn[aria-pressed="false"] .gw-fx-dot{background:var(--faint);box-shadow:none}
/* Reduced effects (toggle or OS): same materials, no motion, cheaper
   blur. Functionality is identical either way. */
html[data-effects="reduced"] body::after{transition:none;transform:none}
html[data-effects="reduced"] .logo-tile,html[data-effects="reduced"] .hero-spark,
html[data-effects="reduced"] .welcome-spark,html[data-effects="reduced"] .model-spark,
html[data-effects="reduced"] .page,html[data-effects="reduced"] .welcome,
html[data-effects="reduced"] .login-card,html[data-effects="reduced"] .toast{animation:none}
html[data-effects="reduced"] .card,html[data-effects="reduced"] .stat,
html[data-effects="reduced"] .model,html[data-effects="reduced"] .account,
html[data-effects="reduced"] .skill,html[data-effects="reduced"] .tile{
  backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px)}
@media (pointer:coarse){
  .btn,.icon-btn,.nav-item,.gw-fx-btn{min-height:44px}
  .icon-btn{min-width:44px}
  .btn.small{min-height:40px}
}
@media (max-width:820px){
  body::after{inset:-30px}
  .card,.stat,.model,.account,.skill,.tile,.suggestion{
    backdrop-filter:blur(8px) saturate(140%);-webkit-backdrop-filter:blur(8px) saturate(140%)}
}
@media (prefers-reduced-motion:reduce){
  body::after{transition:none;transform:none}
  .logo-tile,.hero-spark,.welcome-spark,.model-spark,.page,.welcome,.login-card,.toast{animation:none}
  .gw-tilt,.btn,.btn-primary,.nav-item,.conv{transition:none}
}
"""

_SPATIAL_3D_JS = r"""
<script>
/* Spatial 3D glass behaviour -- vanilla reimplementation of the
   UI/UX Pro Max motion presets (hover card tilt 200-300ms power2.out;
   complex 3D tilt with clamped pull + cleanup; subtle parallax on the
   decorative layer only). No GSAP, no network, transform/opacity only.
   Tilt is pure decoration: touch, small screens, reduced motion and
   the user's own Effects toggle all switch it off, and every control
   stays exactly where the layout put it. */
(function(){
  "use strict";
  var root=document.documentElement;
  var mq=function(q){return window.matchMedia&&window.matchMedia(q).matches;};
  var stored=null; try{stored=localStorage.getItem("gw2a_effects");}catch(e){}
  var reduced = stored==="reduced" || (stored!=="full" && mq("(prefers-reduced-motion: reduce)"));
  root.setAttribute("data-effects", reduced?"reduced":"full");

  /* Effects toggle in the sidebar foot (all three pages have one). */
  function addToggle(){
    var host=document.querySelector(".side-foot");
    if(!host||document.getElementById("gwFxBtn"))return;
    var b=document.createElement("button");
    b.type="button"; b.id="gwFxBtn"; b.className="gw-fx-btn";
    b.setAttribute("aria-label","Toggle 3D glass effects");
    function paint(){
      b.setAttribute("aria-pressed", reduced?"false":"true");
      b.innerHTML='<span class="gw-fx-dot" aria-hidden="true"></span>'+(reduced?"3D effects off":"3D effects on");
    }
    b.addEventListener("click",function(){
      reduced=!reduced;
      root.setAttribute("data-effects", reduced?"reduced":"full");
      try{localStorage.setItem("gw2a_effects", reduced?"reduced":"full");}catch(e){}
      if(reduced) resetAll();
      paint();
    });
    paint(); host.appendChild(b);
  }

  var fine = mq("(pointer: fine)") && mq("(hover: hover)");
  var SELECTOR=".stat,.quick-card,.account,.model,.skill,.tile,.suggestion,"
    +".media-card,.job-card,.hero,.login-card";
  var live=null, frame=0, pending=null;

  function eligible(el){
    if(reduced||!fine||window.innerWidth<860) return false;
    if(el.closest("table")||el.querySelector("table")) return false; /* data stays still */
    return true;
  }
  function glare(el){
    var g=el.querySelector(":scope > .gw-glare");
    if(!g){g=document.createElement("span");g.className="gw-glare";
      g.setAttribute("aria-hidden","true");el.appendChild(g);}
    return g;
  }
  function reset(el){
    if(!el) return;
    el.classList.remove("gw-live"); el.style.transform="";
    if(live===el) live=null;
  }
  function resetAll(){
    var all=document.querySelectorAll(".gw-tilt.gw-live");
    for(var i=0;i<all.length;i++) reset(all[i]);
    root.style.setProperty("--par-x","0px"); root.style.setProperty("--par-y","0px");
  }
  function apply(){
    frame=0;
    if(!pending) return;
    var p=pending; pending=null;
    var el=p.el, r=el.getBoundingClientRect();
    if(!r.width||!r.height) return;
    var x=(p.cx-r.left)/r.width, y=(p.cy-r.top)/r.height;
    x=Math.max(0,Math.min(1,x)); y=Math.max(0,Math.min(1,y));
    /* Clamped pull (skill rule): big slabs tilt less than small cards,
       and nothing ever leaves its own hit box. */
    var size=Math.max(r.width,r.height);
    var max=size>620?2.4:size>380?4.2:6.5;
    var rx=((0.5-y)*2*max).toFixed(2), ry=((x-0.5)*2*max).toFixed(2);
    el.style.transform="perspective(1050px) rotateX("+rx+"deg) rotateY("+ry
      +"deg) translateY(-4px) translateZ(6px) scale(1.012)";
    el.style.setProperty("--gx",(x*100).toFixed(1)+"%");
    el.style.setProperty("--gy",(y*100).toFixed(1)+"%");
  }
  /* One delegated listener set for the whole page, so cards rendered
     later (accounts, models, gallery) just work -- and there is
     exactly one cleanup path. */
  document.addEventListener("pointermove",function(e){
    if(e.pointerType&&e.pointerType!=="mouse") return;
    if(!reduced&&fine&&window.innerWidth>=860){
      var px=((e.clientX/window.innerWidth)-0.5)*-16;
      var py=((e.clientY/window.innerHeight)-0.5)*-12;
      root.style.setProperty("--par-x",px.toFixed(1)+"px");
      root.style.setProperty("--par-y",py.toFixed(1)+"px");
    }
    var el=e.target&&e.target.closest?e.target.closest(SELECTOR):null;
    /* closest() already gives the innermost card */
    if(live&&live!==el) reset(live);
    if(!el||!eligible(el)) return;
    /* Never tilt while the user is typing, selecting or dragging a
       control inside the card. */
    if(e.buttons) return;
    var a=document.activeElement;
    if(a&&el.contains(a)&&/INPUT|SELECT|TEXTAREA/.test(a.tagName)) {reset(el);return;}
    if(!el.classList.contains("gw-tilt")) el.classList.add("gw-tilt");
    glare(el); el.classList.add("gw-live"); live=el;
    pending={el:el,cx:e.clientX,cy:e.clientY};
    if(!frame) frame=requestAnimationFrame(apply);
  },{passive:true});
  root.addEventListener("pointerleave",function(){reset(live);});
  window.addEventListener("blur",resetAll);
  window.addEventListener("resize",resetAll,{passive:true});
  if(document.readyState==="loading") document.addEventListener("DOMContentLoaded",addToggle);
  else addToggle();
})();
</script>
"""


def _with_spatial_3d(page):
    """Inject the shared spatial-glass CSS/JS into one embedded page."""
    page = page.replace("</style>", _SPATIAL_3D_CSS + "</style>", 1)
    return page.replace("</body>", _SPATIAL_3D_JS + "</body>", 1)


DASHBOARD_HTML = _with_spatial_3d(DASHBOARD_HTML)
DOCS_HTML = _with_spatial_3d(DOCS_HTML)
CHAT_HTML = _with_spatial_3d(CHAT_HTML)


if __name__ == "__main__":
    main()
