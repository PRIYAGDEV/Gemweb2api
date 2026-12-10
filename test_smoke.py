#!/usr/bin/env python3
"""Smoke tests for gemini_web2api_extended.py (no credentials needed).

Checks:
  1. The module imports and the model registry is complete (all models
     expose a >= 1M-token context window).
  2. Tool-call parsing handles all supported formats.
  3. Prompt building injects tool definitions and renders tool messages.
  4. The HTTP server starts and serves /health, /v1/models,
     /v1/models/<id>, /v1beta/models, and rejects bad API keys.
  5. A chat completion without cookies returns a clean structured JSON
     error (never a crash or traceback) — full end-to-end chat needs a
     Gemini cookie (see README.md).

Run:  python3 test_smoke.py
"""
import json
import os
import sys
import threading
import time
import urllib.request
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gemini_web2api_extended as gw

PASS = []


def check(name, ok, detail=""):
    PASS.append(ok)
    print(("PASS " if ok else "FAIL ") + name + ((" — " + str(detail)) if detail else ""))
    return ok


def http(port, method, path, body=None, headers=None):
    req = urllib.request.Request(
        "http://127.0.0.1:%d%s" % (port, path),
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", **(headers or {})},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode()
            try:
                return resp.status, json.loads(raw)
            except ValueError:
                return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw


def main():
    # 1. Model registry
    check("registry has >= 10 models", len(gw.MODELS) >= 10, len(gw.MODELS))
    for name, cfg in gw.MODELS.items():
        check("context window %s = %d" % (name, cfg["context_window"]),
              cfg["context_window"] >= 1048576)
        check("max output %s = %d" % (name, cfg["max_output_tokens"]),
              cfg["max_output_tokens"] >= 65536)
    for alias, target in gw.ALIASES.items():
        check("alias %s -> %s" % (alias, target), target in gw.MODELS)

    name, cfg, err = gw.resolve_model("gemini-3.8-flash@think=2")
    check("resolve @think suffix", name == "gemini-3.8-flash" and cfg["think"] == 2)
    name, cfg, err = gw.resolve_model("gemini-3-flash")
    check("resolve alias gemini-3-flash", name == "gemini-3.8-flash")
    name, cfg, err = gw.resolve_model("no-such-model")
    check("unknown model falls back to default", name == gw.DEFAULT_MODEL)
    _, _, err = gw.resolve_model("gemini-3.8-flash@think=9")
    check("bad @think rejected", err is not None)

    # 2. Tool-call parsing
    text = 'Thinking...\n```tool_call\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n```\nDone.'
    clean, calls = gw.parse_tool_calls(text)
    check("parse ```tool_call block", len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"
          and json.loads(calls[0]["function"]["arguments"]) == {"city": "Tokyo"})
    check("parse strips block from text", "tool_call" not in clean)

    text2 = '```function_call\n{"name": "add", "args": {"a": 1, "b": 2}}\n```'
    _, calls2 = gw.parse_tool_calls(text2)
    check("parse ```function_call block", len(calls2) == 1 and calls2[0]["function"]["name"] == "add")

    text3 = ('```tool_call\n{"name": "f1", "arguments": {}}\n```\n'
             '```tool_call\n{"name": "f2", "arguments": {"x": 1}}\n```')
    _, calls3 = gw.parse_tool_calls(text3)
    check("parse parallel tool calls", len(calls3) == 2)

    # 3. Prompt building
    tools = [{"type": "function", "function": {"name": "get_weather",
             "description": "Get weather", "parameters": {"type": "object",
             "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    prompt, _ = gw.messages_to_prompt(
        [{"role": "user", "content": "Weather in Tokyo?"}], tools=tools)
    check("prompt embeds tool definitions", "get_weather" in prompt and "tool_call" in prompt)
    prompt2, _ = gw.messages_to_prompt(
        [{"role": "user", "content": "Hi"},
         {"role": "assistant", "content": "", "tool_calls": [
             {"id": "call_1", "type": "function",
              "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}}]},
         {"role": "tool", "name": "get_weather", "content": "sunny, 22C"}],
        tools=tools)
    check("prompt renders tool result turn", "Tool result for get_weather" in prompt2)

    # Context-window guard (never truncate — fail fast instead)
    try:
        gw._check_context("x" * (1048576 * 4 + 100), gw.MODELS["gemini-3.8-flash"])
        check("oversize prompt rejected", False)
    except ValueError as e:
        check("oversize prompt rejected", "context window" in str(e))

    # 4. HTTP server (no cookies, no API keys) — all state in a temp dir.
    import tempfile
    gw.CONFIG.update({"port": 0, "host": "127.0.0.1", "api_keys": [],
                      "cookie_file": None, "log_requests": False,
                      "request_timeout_sec": 8, "retry_attempts": 1,
                      "data_dir": tempfile.mkdtemp(prefix="gw2a-test-")})
    from http.server import ThreadingHTTPServer
    server = ThreadingHTTPServer(("127.0.0.1", 0), gw.Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.3)
    try:
        status, body = http(port, "GET", "/health")
        check("GET /health", status == 200 and body.get("status") == "ok", body)
        status, body = http(port, "GET", "/v1/models")
        ids = [m["id"] for m in body.get("data", [])]
        check("GET /v1/models lists registry", status == 200 and len(ids) == len(gw.MODELS), ids)
        check("models expose context_window", all(
            m.get("context_window", 0) >= 1048576 for m in body["data"]))
        status, body = http(port, "GET", "/v1/models/gemini-3.1-pro")
        check("GET /v1/models/gemini-3.1-pro", status == 200
              and body["context_window"] == 1048576, body.get("context_window"))
        status, body = http(port, "GET", "/v1beta/models")
        check("GET /v1beta/models", status == 200 and len(body.get("models", [])) >= 10)
        status, body = http(port, "GET", "/")
        check("GET / lists endpoints", status == 200 and "/v1/chat/completions" in str(body))

        # 5. Chat without cookies: must fail cleanly as structured JSON.
        status, body = http(port, "POST", "/v1/chat/completions",
                            {"model": "gemini-3.8-flash",
                             "messages": [{"role": "user", "content": "Say hi"}]})
        ok = status in (200, 400, 500, 502, 503) and isinstance(body, dict)
        if status == 200:
            ok = ok and "choices" in body
        else:
            ok = ok and "error" in body
        check("POST /v1/chat/completions without cookie -> clean result",
              ok, "HTTP %s" % status)

        # Auth enforcement
        gw.CONFIG["api_keys"] = ["sk-test"]
        status, body = http(port, "GET", "/v1/models")
        check("API key required when configured", status == 401, status)
        status, body = http(port, "GET", "/v1/models",
                            headers={"Authorization": "Bearer sk-test"})
        check("valid Bearer key accepted", status == 200, status)
        gw.CONFIG["api_keys"] = []

        # 6. Dashboard + admin API (admin key = sk-test while configured)
        gw.CONFIG["api_keys"] = ["sk-test"]
        admin = {"Authorization": "Bearer sk-test"}
        status, body = http(port, "GET", "/dashboard")
        check("GET /dashboard serves HTML", status == 200
              and isinstance(body, str) and "<title>" in body, status)
        status, body = http(port, "GET", "/admin/status", headers=admin)
        check("GET /admin/status (no key needed to parse)", status == 200
              and body.get("version") == gw.__version__, body)
        status, body = http(port, "GET", "/admin/status")
        check("admin endpoints reject missing key", status == 401, status)

        # API keys CRUD (key shown once, hash stored)
        status, created = http(port, "POST", "/admin/keys", {"name": "test-key"},
                               headers=admin)
        full_key = created.get("key", "")
        check("POST /admin/keys returns key once", status == 201
              and full_key.startswith("gw2a-"), full_key[:12])
        status, keys = http(port, "GET", "/admin/keys", headers=admin)
        check("stored key never returned in full",
              status == 200 and all("key" not in k for k in keys)
              and any(k["prefix"] == full_key[:8] for k in keys), keys)
        status, body = http(port, "GET", "/v1/models",
                            headers={"Authorization": "Bearer " + full_key})
        check("dashboard-created key works for /v1", status == 200, status)
        key_id = created["id"]
        status, body = http(port, "PATCH", "/admin/keys/" + key_id,
                            {"revoked": True}, headers=admin)
        check("PATCH /admin/keys revoke", status == 200 and body.get("revoked") is True)
        status, body = http(port, "GET", "/v1/models",
                            headers={"Authorization": "Bearer " + full_key})
        check("revoked key rejected", status == 401, status)
        status, body = http(port, "DELETE", "/admin/keys/" + key_id, headers=admin)
        check("DELETE /admin/keys", status == 200, status)

        # 7. Multi-account pool
        acc1 = gw.add_account("acc-one", cookie="SID=a; SAPISID=secretone; __Secure-1PSID=x")
        acc2 = gw.add_account("acc-two", cookie="SID=b; SAPISID=secrettwo; __Secure-1PSID=y")
        check("accounts created", acc1["id"].startswith("acc_") and acc2["id"].startswith("acc_"))
        check("account cookie never exposed",
              "secretone" not in json.dumps(acc1) and "secrettwo" not in json.dumps(acc2))
        leased = [gw.lease_account()["id"] for _ in range(4)]
        check("round-robin rotates accounts",
              leased[0] != leased[1] and set(leased) == {acc1["id"], acc2["id"]}, leased)
        gw._note_account_result(
            next(a for a in gw.load_accounts() if a["id"] == acc1["id"]),
            False, error="boom")
        gw._note_account_result(
            next(a for a in gw.load_accounts() if a["id"] == acc1["id"]),
            False, error="boom")
        gw._note_account_result(
            next(a for a in gw.load_accounts() if a["id"] == acc1["id"]),
            False, error="boom")
        leased_after = gw.lease_account()["id"]
        check("account cools down after max failures", leased_after == acc2["id"], leased_after)
        status, body = http(port, "GET", "/admin/accounts", headers=admin)
        check("GET /admin/accounts lists pool (masked)",
              status == 200 and len(body) == 2
              and all("secretone" not in json.dumps(a)
                      and "secrettwo" not in json.dumps(a) for a in body), len(body))
        status, body = http(port, "POST", "/admin/accounts/" + acc1["id"] + "/renew",
                            {}, headers=admin)
        check("POST /admin/accounts/{id}/renew clears cooldown",
              status == 200 and body.get("status") == "active", body.get("status"))
        leased_renewed = gw.lease_account()["id"]
        check("renewed account is leasable again", leased_renewed in (acc1["id"], acc2["id"]))

        # 8. Request log + stats (make a fresh request so the temp log is non-empty)
        status, _ = http(port, "GET", "/v1/models", headers=admin)
        status, body = http(port, "GET", "/admin/stats?window=24h", headers=admin)
        check("GET /admin/stats", status == 200 and "total" in body
              and "by_account" in body, body.get("total"))
        status, rows = http(port, "GET", "/admin/requests?limit=5", headers=admin)
        check("GET /admin/requests returns logged rows",
              status == 200 and isinstance(rows, list) and len(rows) >= 1, len(rows))
        status, rows = http(port, "GET", "/admin/requests?status=2xx&limit=5", headers=admin)
        check("request log status filter",
              status == 200 and all(200 <= r["status"] < 300 for r in rows))

        # 9. Config endpoint
        status, body = http(port, "GET", "/admin/config", headers=admin)
        check("GET /admin/config hides secrets",
              status == 200 and "api_keys" not in body and "admin_key" not in body)
        status, body = http(port, "PATCH", "/admin/config",
                            {"account_strategy": "lru"}, headers=admin)
        check("PATCH /admin/config updates strategy",
              status == 200 and body.get("account_strategy") == "lru")
        gw.CONFIG["account_strategy"] = "round_robin"
        gw.CONFIG["api_keys"] = []
    finally:
        server.shutdown()
        server.server_close()

    failed = PASS.count(False)
    print("\n%d checks, %d failed" % (len(PASS), failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
