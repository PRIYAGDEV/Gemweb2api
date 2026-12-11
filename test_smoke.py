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
import http.client
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error
import zipfile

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
        if cfg.get("kind", "chat") != "chat":
            continue  # generation models: null context, checked later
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
    # Plan detection must never fetch a real page in tests; the media
    # section overrides this seam with fixtures where it matters.
    gw._fetch_account_app_page = lambda account, timeout=15: ""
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
            m.get("context_window", 0) >= 1048576 for m in body["data"]
            if m.get("kind", "chat") == "chat")
            and all(m.get("context_window") is None for m in body["data"]
                    if m.get("kind") in ("image", "video")))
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
        # Renew now live re-validates: mock the check so the fake
        # cookies count as a live session.
        _orig_v = gw.capture_cookies.validate_cookie_string
        gw.capture_cookies.validate_cookie_string = lambda s, timeout=15: (True, "ok")
        try:
            status, body = http(port, "POST", "/admin/accounts/" + acc1["id"] + "/renew",
                                {}, headers=admin)
        finally:
            gw.capture_cookies.validate_cookie_string = _orig_v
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

        # 10. Automatic cookie capture (capture_cookies.py)
        import capture_cookies as cc
        import base64
        import shutil
        vals = {"SID": "a", "HSID": "b", "SSID": "c", "APISID": "d",
                "SAPISID": "secretvalue123", "__Secure-1PSID": "e"}
        built = cc.build_cookie_string(vals)
        check("cookie string build/parse round-trip",
              cc.parse_cookie_string(built) == vals, built)
        check("cookie string JSON form parses",
              cc.parse_cookie_string('{"cookie": "%s"}' % built) == vals)
        check("masked preview hides full SAPISID",
              "secretvalue123" not in cc.mask_cookie_string(built)
              and "secret" in cc.mask_cookie_string(built))
        # AES against published vectors (no browser needed)
        fips_key = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
        fips_pt = bytes.fromhex("00112233445566778899aabbccddeeff")
        check("AES-128 matches FIPS-197 vector",
              cc._aes_encrypt_block(fips_key, fips_pt).hex()
              == "69c4e0d86a7b0430d8cdb78070b4c55a")
        check("AES-128 decrypt inverts encrypt",
              cc._aes_decrypt_block(fips_key, cc._aes_encrypt_block(fips_key, fips_pt)) == fips_pt)
        check("AES-GCM decrypts NIST test case 2",
              cc._aes_gcm_decrypt(bytes(16), bytes(12),
                                  bytes.fromhex("0388dace60b6a392f328c2b971b2fe78"),
                                  bytes.fromhex("ab6e47d42cec13bdf53a67b21257bddf"))
              == bytes(16))
        try:
            cc._aes_gcm_decrypt(bytes(16), bytes(12),
                                bytes.fromhex("0388dace60b6a392f328c2b971b2fe78"),
                                b"\x00" * 16)
            check("AES-GCM rejects a bad tag", False)
        except cc.CaptureError:
            check("AES-GCM rejects a bad tag", True)
        if shutil.which("openssl"):
            key16 = bytes(range(16))
            enc = subprocess.run(
                ["openssl", "enc", "-aes-128-cbc", "-K", key16.hex(),
                 "-iv", (b" " * 16).hex()],
                input=b"SAPISID=abc123; test!", capture_output=True)
            check("AES-CBC decrypts openssl output",
                  cc._aes_cbc_decrypt(key16, b" " * 16, enc.stdout)
                  == b"SAPISID=abc123; test!")
        else:
            check("AES-CBC decrypts openssl output (openssl missing, skipped)", True)
        # Synthetic Chrome profile end-to-end (temp dir only, no real browser)
        import sqlite3
        fake_home = tempfile.mkdtemp(prefix="gw2a-fakechrome-")
        fake_ud = os.path.join(fake_home, "User Data")
        fake_prof = os.path.join(fake_ud, "Default")
        os.makedirs(fake_prof)
        fake_key = bytes(range(32))
        with open(os.path.join(fake_ud, "Local State"), "w") as f:
            json.dump({"os_crypt": {"encrypted_key":
                                    base64.b64encode(fake_key).decode()}}, f)

        def _gcm_encrypt(key, nonce, pt):
            h = int.from_bytes(cc._aes_encrypt_block(key, b"\0" * 16), "big")
            j0 = nonce + b"\0\0\0\x01"
            ct, ctr = bytearray(), int.from_bytes(j0, "big")
            for i in range(0, len(pt), 16):
                ctr += 1
                ks = cc._aes_encrypt_block(key, ctr.to_bytes(16, "big"))
                chunk = pt[i:i + 16]
                ct += bytes(a ^ b for a, b in zip(chunk, ks))
            padded = bytes(ct) + b"\0" * ((16 - len(ct) % 16) % 16)
            lens = (0).to_bytes(8, "big") + (len(ct) * 8).to_bytes(8, "big")
            s = cc._ghash(h, padded + lens)
            tag = bytes(a ^ b for a, b in zip(cc._aes_encrypt_block(key, j0),
                                              s.to_bytes(16, "big")))
            return b"v10" + nonce + bytes(ct) + tag

        conn = sqlite3.connect(os.path.join(fake_prof, "Cookies"))
        conn.execute("CREATE TABLE cookies (host_key TEXT, name TEXT, encrypted_value BLOB)")
        for i, (cname, cval) in enumerate(vals.items()):
            conn.execute("INSERT INTO cookies VALUES (?, ?, ?)",
                         (".google.com", cname,
                          _gcm_encrypt(fake_key, bytes([i]) * 12, cval.encode())))
        conn.commit()
        conn.close()
        orig_dirs = cc._user_data_dirs
        cc._user_data_dirs = lambda: [("Chrome", fake_ud)]
        try:
            fake_results = cc.capture_all(validate=False)
        finally:
            cc._user_data_dirs = orig_dirs
        check("synthetic profile captures the legacy six cookies",
              len(fake_results) == 1
              and fake_results[0]["found"] == [n for n in cc.SESSION_COOKIES
                                               if n in vals]
              and fake_results[0]["missing"] == []
              and fake_results[0]["cookie"] == built, fake_results)
        check("capture public result hides cookie values",
              "secretvalue123" not in json.dumps(cc.public_result(fake_results[0])))
        # Endpoint: mock the capture, never touch a real browser profile
        fake_capture = [{
            "browser": "Chrome", "profile": "Default", "path": "/tmp/fake",
            "found": [n for n in cc.SESSION_COOKIES if n in vals],
            "missing": [],
            "cookie": built, "validated": True,
            "validation_detail": "app page loaded as signed-in", "error": None,
        }]
        orig_capture = gw.capture_cookies.capture_all
        gw.capture_cookies.capture_all = lambda validate=True: fake_capture
        try:
            status, body = http(port, "POST", "/admin/capture-cookies", {}, headers=admin)
            check("POST /admin/capture-cookies adds account",
                  status == 201 and body.get("account", {}).get("label") == "Chrome (Default)"
                  and body.get("validated") is True, status)
            check("capture response never contains cookie values",
                  "secretvalue123" not in json.dumps(body))
            acc_id = body["account"]["id"]
            status, body = http(port, "POST", "/admin/capture-cookies", {}, headers=admin)
            check("capture de-duplicates an existing account",
                  status == 200 and body.get("already_exists") is True
                  and body["account"]["id"] == acc_id, status)
            gw.capture_cookies.capture_all = lambda validate=True: []
            status, body = http(port, "POST", "/admin/capture-cookies", {}, headers=admin)
            check("capture with no profiles returns 422", status == 422, status)
        finally:
            gw.capture_cookies.capture_all = orig_capture
        status, body = http(port, "POST", "/admin/capture-cookies", {})
        check("capture endpoint requires admin key", status == 401, status)
        status, body = http(port, "GET", "/dashboard")
        check("dashboard has capture button",
              status == 200 and "Capture cookies automatically" in body, status)

        # 11. Extension capture (cookie in body), extension.zip, CORS
        def raw_req(method, path, headers=None, body=None):
            import http.client as _hc
            conn = _hc.HTTPConnection("127.0.0.1", port, timeout=30)
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            conn.close()
            return resp.status, hdrs, data

        ext_vals = {"SID": "e1", "HSID": "e2", "SSID": "e3", "APISID": "e4",
                    "SAPISID": "extsecret456", "__Secure-1PSID": "e6"}
        ext_cookie = cc.build_cookie_string(ext_vals)
        orig_validate = cc.validate_cookie_string
        cc.validate_cookie_string = lambda s, timeout=15: (True, "app page loaded as signed-in")
        try:
            _, before = http(port, "GET", "/admin/accounts", headers=admin)
            status, body = http(port, "POST", "/admin/capture-cookies",
                                {"cookie": ext_cookie, "label": "Ext test",
                                 "source": "extension"}, headers=admin)
            check("extension capture creates account",
                  status == 201 and body.get("ok") is True
                  and body.get("label") == "Ext test"
                  and body.get("validated") is True
                  and body.get("already_exists") is False
                  and body.get("account_id"), body)
            check("extension capture masks cookie",
                  "extsecret456" not in json.dumps(body)
                  and "extsec" in (body.get("masked") or ""), body.get("masked"))
            ext_id = body.get("account_id")
            status, body = http(port, "POST", "/admin/capture-cookies",
                                {"cookie": ext_cookie, "label": "Ext test"},
                                headers=admin)
            check("extension capture dedupes by SAPISID",
                  status == 200 and body.get("already_exists") is True
                  and body.get("account_id") == ext_id, body)
            _, after = http(port, "GET", "/admin/accounts", headers=admin)
            check("dedupe adds no duplicate account", len(after) == len(before) + 1,
                  (len(before), len(after)))
            status, body = http(port, "POST", "/admin/capture-cookies",
                                {"cookie": "SID=a; HSID=b"}, headers=admin)
            check("extension capture rejects incomplete cookies",
                  status == 400 and "missing" in json.dumps(body).lower(), body)
            status, body = http(port, "POST", "/admin/capture-cookies",
                                {"cookie": ext_cookie}, headers={})
            check("extension capture requires admin key", status == 401, status)
            status, body = http(port, "POST", "/admin/capture-cookies",
                                {"cookie": ext_cookie},
                                headers={"Authorization": "Bearer wrong-key"})
            check("extension capture rejects bad admin key", status == 401, status)
            cc.validate_cookie_string = lambda s, timeout=15: (
                False, "app page loaded but no signed-in session found")
            bad_vals = dict(ext_vals, SAPISID="badsecret789")
            status, body = http(port, "POST", "/admin/capture-cookies",
                                {"cookie": cc.build_cookie_string(bad_vals)},
                                headers=admin)
            check("extension capture rejects failed validation",
                  status == 422 and "badsecret789" not in json.dumps(body), body)
        finally:
            cc.validate_cookie_string = orig_validate

        status, hdrs, data = raw_req(
            "GET", "/admin/extension.zip",
            {"Authorization": "Bearer sk-test"})
        try:
            names = zipfile.ZipFile(io.BytesIO(data)).namelist()
        except zipfile.BadZipFile:
            names = []
        check("GET /admin/extension.zip returns valid zip",
              status == 200 and "manifest.json" in names
              and "popup.js" in names and "popup.html" in names, names)
        check("extension.zip has download headers",
              hdrs.get("content-type") == "application/zip"
              and "gemini-web2api-extension.zip" in hdrs.get("content-disposition", ""),
              hdrs)
        status, hdrs, _ = raw_req("GET", "/admin/extension.zip")
        check("extension.zip requires admin key", status == 401, status)
        status, hdrs, _ = raw_req(
            "OPTIONS", "/admin/capture-cookies",
            {"Origin": "chrome-extension://fakeid123",
             "Access-Control-Request-Method": "POST",
             "Access-Control-Request-Headers": "authorization, content-type"})
        check("OPTIONS preflight reflects chrome-extension origin",
              status == 204
              and hdrs.get("access-control-allow-origin") == "chrome-extension://fakeid123"
              and "Authorization" in hdrs.get("access-control-allow-headers", "")
              and "POST" in hdrs.get("access-control-allow-methods", ""), hdrs)
        status, hdrs, _ = raw_req(
            "OPTIONS", "/admin/capture-cookies",
            {"Origin": "https://example.com"})
        check("OPTIONS preflight falls back to * for web origins",
              hdrs.get("access-control-allow-origin") == "*", hdrs)
        status, hdrs, _ = raw_req(
            "GET", "/admin/status",
            {"Authorization": "Bearer sk-test",
             "Origin": "chrome-extension://fakeid123"})
        check("JSON responses reflect extension origin",
              hdrs.get("access-control-allow-origin") == "chrome-extension://fakeid123",
              hdrs)
        status, body = http(port, "GET", "/dashboard")
        check("dashboard has extension download + bulk import",
              status == 200 and "Download extension" in body
              and "Bulk import" in body and "bulkImport" in body, status)

        # 12. Bulk import lines, keepalive/renew, SSRF, auto admin key,
        #     first-chunk-before-200 + SSE heartbeat
        def bulk_cookie(sapisid):
            return cc.build_cookie_string(
                {"SID": "b1", "HSID": "b2", "SSID": "b3", "APISID": "b4",
                 "SAPISID": sapisid, "__Secure-1PSID": "b6"})

        status, body = http(port, "POST", "/admin/accounts/import",
                            {"text": "Bulk one | %s\nSID=x; HSID=y\n" % bulk_cookie("bulksecret1")},
                            headers=admin)
        check("bulk import text creates + per-line errors",
              status == 201 and len(body.get("created", [])) == 1
              and len(body.get("errors", [])) == 1
              and body["errors"][0].get("line") == 2, body)
        status, body = http(port, "POST", "/admin/accounts/import",
                            {"text": bulk_cookie("bulksecret2")}, headers=admin)
        check("bulk import accepts a bare cookie line",
              status == 201 and len(body.get("created", [])) == 1
              and body.get("errors") == [], body)
        status, body = http(port, "POST", "/admin/accounts/import",
                            {"accounts": [{"label": "Json one",
                                          "cookie": bulk_cookie("bulksecret3")}]},
                            headers=admin)
        check("bulk import JSON format still works",
              status == 201 and len(body.get("created", [])) == 1, body)

        ka = gw.add_account("ka-test", cookie=bulk_cookie("kasecret"))
        ka_id = ka["id"]
        orig_validate = cc.validate_cookie_string
        cc.validate_cookie_string = lambda s, timeout=15: (
            False, "app page loaded but no signed-in session found")
        try:
            status, body = http(port, "POST", "/admin/accounts/" + ka_id + "/renew",
                                {}, headers=admin)
            check("renew with failed validation marks expired",
                  status == 200 and body.get("status") == "expired", body.get("status"))
            healthy_ids = [a["id"] for a in gw._healthy_accounts(gw.load_accounts())]
            check("expired account is not leased", ka_id not in healthy_ids, healthy_ids)
            gw._update_account(ka_id, status="active")
            before_status = {a["id"]: a.get("status") for a in gw.load_accounts()}
            results = gw._keepalive_once()
            row = next(r for r in results if r["account_id"] == ka_id)
            check("keepalive re-validates and expires dead cookies",
                  row["validated"] is False, row)
            acc = next(a for a in gw.load_accounts() if a["id"] == ka_id)
            check("keepalive sets last_checked",
                  acc.get("last_checked") is not None, acc.get("last_checked"))
            for aid, st in before_status.items():
                gw._update_account(aid, status=st)
        finally:
            cc.validate_cookie_string = orig_validate
        cc.validate_cookie_string = lambda s, timeout=15: (
            None, "validation request failed")
        try:
            status, body = http(port, "POST", "/admin/accounts/" + ka_id + "/renew",
                                {}, headers=admin)
            check("renew with inconclusive validation keeps status",
                  status == 200 and body.get("status") == "active", body.get("status"))
        finally:
            cc.validate_cookie_string = orig_validate

        for bad_url in ("http://127.0.0.1/", "http://169.254.169.254/",
                        "http://localhost/admin", "ftp://example.com/x"):
            try:
                gw._assert_public_url(bad_url)
                check("SSRF guard rejects %s" % bad_url, False)
            except ValueError:
                check("SSRF guard rejects %s" % bad_url, True)
        try:
            gw._fetch_image_bytes("http://127.0.0.1/x")
            check("image fetch rejects private URL", False)
        except ValueError:
            check("image fetch rejects private URL", True)

        key_path = os.path.join(gw.CONFIG["data_dir"], "admin_key")
        keys_path = gw._keys_path()
        saved_keys_bytes = (open(keys_path, "rb").read()
                            if os.path.exists(keys_path) else None)
        saved_admin, saved_keys = gw.CONFIG.get("admin_key"), gw.CONFIG.get("api_keys")
        gw.CONFIG["admin_key"] = None
        gw.CONFIG["api_keys"] = []
        try:
            # Regression: a stored client key must not suppress admin-key
            # generation, because client keys cannot unlock /admin/*.
            gw._json_save(keys_path, [{"id": "client-only", "name": "client",
                                       "hash": "not-an-admin-key"}])
            check("admin key file absent before generation",
                  not os.path.exists(key_path))
            gen = gw._ensure_admin_key()
            check("auto admin key generated",
                  bool(gen) and gen.startswith("gw2a-admin-"), (gen or "")[:14])
            # POSIX modes are not meaningful on Windows (a 0600 file
            # reports 0o666 there), so only the mode half is skipped on
            # nt; existence and content are checked everywhere.
            with open(key_path) as f:
                saved_key = f.read().strip()
            check("auto admin key saved 0600" if os.name != "nt"
                  else "auto admin key saved (mode check skipped on Windows)",
                  os.path.exists(key_path) and saved_key == gen
                  and (os.name == "nt"
                       or (os.stat(key_path).st_mode & 0o777) == 0o600))
            check("admin key file fallback works", gw._admin_key() == gen)
            check("existing admin key reused silently",
                  gw._ensure_admin_key() == gen)
            status, body = http(port, "GET", "/admin/status")
            check("admin endpoints reject missing key with no keys configured",
                  status == 401, status)
            status, body = http(port, "GET", "/admin/status",
                                headers={"Authorization": "Bearer " + gen})
            check("generated admin key authorizes admin", status == 200, status)
        finally:
            gw.CONFIG["admin_key"] = saved_admin
            gw.CONFIG["api_keys"] = saved_keys
            try:
                os.unlink(key_path)
            except OSError:
                pass
            if saved_keys_bytes is None:
                try:
                    os.unlink(keys_path)
                except OSError:
                    pass
            else:
                with open(keys_path, "wb") as f:
                    f.write(saved_keys_bytes)

        def raw_sse(path, payload, headers=None):
            """POST and read SSE lines until [DONE] (no Content-Length
            on streams, so read line-by-line, not to EOF)."""
            import http.client as _hc
            conn = _hc.HTTPConnection("127.0.0.1", port, timeout=30)
            conn.request("POST", path, body=json.dumps(payload),
                         headers={"Content-Type": "application/json",
                                  **(headers or {})})
            resp = conn.getresponse()
            lines = []
            try:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    lines.append(line.decode("utf-8", "replace"))
                    if "[DONE]" in lines[-1]:
                        break
            finally:
                conn.close()
            return resp.status, "".join(lines)

        orig_gen_stream = gw.generate_stream

        def fake_stream(prompt, mode_id, think_mode, file_refs=None, extra_fields=None):
            yield "Hello "
            yield "world"
        gw.generate_stream = fake_stream
        try:
            status, sse = raw_sse("/v1/chat/completions",
                                  {"model": "gemini-3.8-flash",
                                   "messages": [{"role": "user", "content": "Hi"}],
                                   "stream": True}, headers=admin)
            check("streaming returns SSE with first chunk",
                  status == 200 and "Hello" in sse and "data: [DONE]" in sse,
                  sse[:200])
        finally:
            gw.generate_stream = orig_gen_stream

        def failing_stream(prompt, mode_id, think_mode, file_refs=None, extra_fields=None):
            raise RuntimeError("upstream down")
            yield "never"
        gw.generate_stream = failing_stream
        try:
            status, body = http(port, "POST", "/v1/chat/completions",
                                {"model": "gemini-3.8-flash",
                                 "messages": [{"role": "user", "content": "Hi"}],
                                 "stream": True}, headers=admin)
            check("stream failure before first chunk is a JSON error, not a dead 200",
                  status == 502 and isinstance(body, dict) and "error" in body,
                  (status, body))
        finally:
            gw.generate_stream = orig_gen_stream

        gw.CONFIG["stream_heartbeat_interval"] = 0.05

        def slow_stream(prompt, mode_id, think_mode, file_refs=None, extra_fields=None):
            time.sleep(0.3)
            yield "slow hello"
        gw.generate_stream = slow_stream
        try:
            status, sse = raw_sse("/v1/chat/completions",
                                  {"model": "gemini-3.8-flash",
                                   "messages": [{"role": "user", "content": "Hi"}],
                                   "stream": True}, headers=admin)
            check("heartbeat emits keepalive while awaiting first token",
                  status == 200 and ": keepalive" in sse and "slow hello" in sse,
                  sse[:200])
        finally:
            gw.generate_stream = orig_gen_stream
            gw.CONFIG["stream_heartbeat_interval"] = 0

        # 13. Skills system
        import tempfile as _tf
        skills_tmp = _tf.mkdtemp(prefix="gw2a-skills-")
        os.makedirs(os.path.join(skills_tmp, "echo-skill"))
        with open(os.path.join(skills_tmp, "echo-skill", "SKILL.md"), "w") as f:
            f.write("---\nname: echo-skill\ndescription: Echoes its input back.\n"
                    "---\n\nRepeat the input back exactly.\n")
        os.makedirs(os.path.join(skills_tmp, "bad-skill"))
        with open(os.path.join(skills_tmp, "bad-skill", "SKILL.md"), "w") as f:
            f.write("No frontmatter here.\n")
        os.makedirs(os.path.join(skills_tmp, "empty-folder"))
        gw.load_skills(skills_tmp)
        names = [s["name"] for s in gw.list_skills()]
        check("skills loader loads valid SKILL.md",
              "echo-skill" in names and "web-fetch" in names
              and "delegate" in names, names)
        check("skills loader ignores invalid SKILL.md",
              "bad-skill" not in names, names)
        check("skill defaults parameters schema",
              gw.SKILLS["echo-skill"]["parameters"]["properties"].get("input") is not None)
        outside = _tf.mkdtemp(prefix="gw2a-skills-out-")
        os.makedirs(os.path.join(outside, "evil"))
        with open(os.path.join(outside, "evil", "SKILL.md"), "w") as f:
            f.write("---\nname: evil-skill\ndescription: Should not load.\n"
                    "---\n\nx\n")
        try:
            os.symlink(os.path.join(outside, "evil"),
                       os.path.join(skills_tmp, "link-skill"),
                       target_is_directory=True)
            symlink_ok = True
        except (OSError, NotImplementedError):
            symlink_ok = False  # e.g. Windows without Developer Mode
        gw.load_skills(skills_tmp)
        if symlink_ok:
            check("skills loader rejects escaping symlink",
                  "evil-skill" not in [s["name"] for s in gw.list_skills()])
        else:
            check("skills loader rejects escaping symlink "
                  "(skipped: symlinks unavailable on this machine)", True)
        client_tools = [{"type": "function", "function": {
            "name": "get_weather", "description": "d",
            "parameters": {"type": "object", "properties": {}}}}]
        merged = gw._merge_skill_tools(client_tools)
        mnames = [t["function"]["name"] for t in merged]
        check("tool injection appends skills",
              "echo-skill" in mnames and "web-fetch" in mnames
              and "get_weather" in mnames, mnames)
        check("skills opt-out disables injection",
              gw._skills_request_active(client_tools, skills_opt=False) is False)
        check("no skills without client tools",
              gw._skills_request_active(None) is False)
        clash = [{"type": "function", "function": {
            "name": "echo-skill", "description": "client one",
            "parameters": {"type": "object", "properties": {}}}}]
        merged2 = gw._merge_skill_tools(clash)
        check("client tool wins on name collision",
              len([t for t in merged2 if t["function"]["name"] == "echo-skill"]) == 1
              and merged2[0]["function"]["description"] == "client one")

        calls_log = []
        script = [
            ("", [{"id": "call_1", "type": "function", "function": {
                "name": "echo-skill", "arguments": '{"input": "hi there"}'}}]),
            ("echoed: hi there", []),
            ("final answer", []),
        ]
        orig_run = gw._run_chat

        def fake_run(model_name, messages, tools=None, tool_choice=None,
                     stream=False, max_tokens=None):
            calls_log.append(list(messages))
            text, tcalls = script.pop(0)
            return text, tcalls, 10, model_name, {"context_window": 1048576}
        gw._run_chat = fake_run
        try:
            clean, calls, _pt, _n, _c = gw._run_chat_with_skills(
                "gemini-3.8-flash", [{"role": "user", "content": "use echo"}],
                tools=client_tools, tool_choice=None)
            check("skill tool loop executes skill and continues",
                  clean == "final answer" and calls == [], (clean, calls))
            tool_msgs = [m for m in calls_log[-1] if m.get("role") == "tool"]
            check("skill result fed back as tool message",
                  len(tool_msgs) == 1 and "echoed: hi there" in tool_msgs[0]["content"],
                  tool_msgs)

            script2 = [("hmm", [{"id": "call_9", "type": "function", "function": {
                "name": "get_weather", "arguments": '{"city": "Tokyo"}'}}])]

            def fake_run2(model_name, messages, tools=None, tool_choice=None,
                          stream=False, max_tokens=None):
                text, tcalls = script2.pop(0)
                return text, tcalls, 10, model_name, {"context_window": 1048576}
            gw._run_chat = fake_run2
            clean, calls, _pt, _n, _c = gw._run_chat_with_skills(
                "gemini-3.8-flash", [{"role": "user", "content": "weather"}],
                tools=client_tools, tool_choice=None)
            check("client tool calls returned to client",
                  len(calls) == 1 and calls[0]["function"]["name"] == "get_weather",
                  calls)
        finally:
            gw._run_chat = orig_run

        def fake_run_del(model_name, messages, tools=None, tool_choice=None,
                         stream=False, max_tokens=None):
            task = messages[-1]["content"]
            if "fail" in task:
                raise RuntimeError("boom")
            return "result for " + task, [], 10, model_name, {"context_window": 1048576}
        gw._run_chat = fake_run_del
        try:
            out = gw._execute_skill(
                "delegate",
                {"function": {"name": "delegate", "arguments": json.dumps(
                    {"subtasks": [{"task": "do one"}, {"task": "please fail"},
                                  {"task": "do three"}]})}},
                "gemini-3.8-flash")
            parsed = json.loads(out)
            check("delegate runs subtasks in parallel with per-subtask errors",
                  len(parsed["subtasks"]) == 3
                  and parsed["subtasks"][0].get("result", "").startswith("result for")
                  and "boom" in parsed["subtasks"][1].get("error", "")
                  and parsed["subtasks"][2].get("result"), parsed)
        finally:
            gw._run_chat = orig_run

        res = gw._execute_skill(
            "web-fetch",
            {"function": {"name": "web-fetch",
                          "arguments": '{"url": "http://127.0.0.1/"}'}},
            "gemini-3.8-flash")
        check("web-fetch rejects loopback URL",
              res.startswith("Error:") and "public" in res, res)
        res = gw._execute_skill(
            "web-fetch",
            {"function": {"name": "web-fetch", "arguments":
                          '{"url": "http://169.254.169.254/latest/meta-data/"}'}},
            "gemini-3.8-flash")
        check("web-fetch rejects link-local URL", res.startswith("Error:"), res)
        orig_getaddrinfo = socket.getaddrinfo
        socket.getaddrinfo = lambda *a, **k: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
        orig_opener = gw._opener

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, n=-1):
                return b"hello public world"
        gw._opener = lambda: type(
            "O", (), {"open": lambda self, req, timeout=30: FakeResp()})()
        try:
            res = gw._execute_skill(
                "web-fetch",
                {"function": {"name": "web-fetch",
                              "arguments": '{"url": "https://example.com/"}'}},
                "gemini-3.8-flash")
            check("web-fetch returns public URL text",
                  res == "hello public world", res)
        finally:
            socket.getaddrinfo = orig_getaddrinfo
            gw._opener = orig_opener

        status, body = http(port, "POST", "/admin/skills/reload", {}, headers=admin)
        check("POST /admin/skills/reload lists skills",
              status == 200 and isinstance(body, list)
              and any(s["name"] == "delegate" for s in body), body)
        gw.load_skills(skills_tmp)
        status, body = http(port, "GET", "/admin/skills", headers=admin)
        check("GET /admin/skills lists registry",
              status == 200 and any(s["name"] == "echo-skill" for s in body), body)
        status, body = http(port, "PATCH", "/admin/skills/echo-skill",
                            {"enabled": False}, headers=admin)
        check("PATCH /admin/skills toggles enabled",
              status == 200 and body.get("enabled") is False, body)
        status, body = http(port, "GET", "/admin/skills", headers=admin)
        check("disabled skill stays disabled in list",
              status == 200
              and next(s for s in body if s["name"] == "echo-skill")["enabled"] is False,
              body)
        status, body = http(port, "PATCH", "/admin/skills/echo-skill",
                            {"enabled": True}, headers=admin)
        check("skill can be re-enabled",
              status == 200 and body.get("enabled") is True, body)
        status, body = http(port, "PATCH", "/admin/skills/no-such-skill",
                            {"enabled": False}, headers=admin)
        check("PATCH unknown skill is 404", status == 404, status)
        status, body = http(port, "GET", "/dashboard")
        check("dashboard has Skills tab",
              status == 200 and "page-skills" in body and "Reload skills" in body,
              status)
        gw.load_skills()  # restore registry from the real skills/ dir

        # 14. Image/video input on every model + per-model base URLs
        saved_host, saved_port = gw.CONFIG.get("host"), gw.CONFIG.get("port")
        gw.CONFIG["host"] = "0.0.0.0"
        gw.CONFIG["port"] = 8081
        try:
            status, body = http(port, "GET", "/v1/models", headers=admin)
            check("chat models expose image+video input, all a localhost base_url",
                  status == 200 and len(body.get("data", [])) == len(gw.MODELS)
                  and all(m.get("supports_image") is True
                          and m.get("supports_video") is True
                          for m in body["data"] if m.get("kind") == "chat")
                  and all(m.get("base_url") == "http://localhost:8081/v1"
                          for m in body["data"]), status)
            status, body = http(port, "GET", "/v1/models/gemini-4-carbon", headers=admin)
            check("gemini-4-carbon exposes capabilities + base_url",
                  status == 200 and body.get("supports_video") is True
                  and body.get("base_url") == "http://localhost:8081/v1", body)
            gw.CONFIG["public_base_url"] = "https://example.com/gw/"
            status, body = http(port, "GET", "/v1/models/gemini-4-neon", headers=admin)
            check("public_base_url overrides base_url",
                  status == 200 and body.get("base_url") == "https://example.com/gw/v1",
                  body)
        finally:
            gw.CONFIG["public_base_url"] = None
            gw.CONFIG["host"] = saved_host
            gw.CONFIG["port"] = saved_port

        import base64 as _b64
        tiny_mp4 = _b64.b64encode(b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00").decode()
        prompt, media = gw.messages_to_prompt([{"role": "user", "content": [
            {"type": "text", "text": "What is in this video?"},
            {"type": "video_url",
             "video_url": {"url": "data:video/mp4;base64," + tiny_mp4}}]}])
        check("video data URL parses to a video media item",
              len(media) == 1 and media[0][2] == "video"
              and media[0][1] == "video/mp4" and "[Video attached]" in prompt,
              (prompt, media))
        prompt, media = gw.messages_to_prompt([{"role": "user", "content": [
            {"type": "text", "text": "Describe this clip"},
            {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}}]}])
        check("remote video URL becomes a video media item",
              len(media) == 1 and media[0][2] == "video"
              and media[0][0] == "url:https://example.com/clip.mp4", media)
        prompt, media = gw.messages_to_prompt([{"role": "user", "content": [
            {"type": "text", "text": "Look"},
            {"type": "image_url", "image_url": {"url": "https://example.com/pic.png"}}]}])
        check("remote image URL still becomes an image media item",
              len(media) == 1 and media[0][2] == "image"
              and media[0][0] == "url:https://example.com/pic.png", media)
        try:
            gw.messages_to_prompt([{"role": "user", "content": [
                {"type": "video_url",
                 "video_url": {"url": "data:video/xyz;base64,AAAA"}}]}])
            check("unsupported video format rejected", False)
        except ValueError as e:
            check("unsupported video format rejected",
                  "Unsupported video format" in str(e), str(e))
        saved_max = gw.VIDEO_MAX_BYTES
        gw.VIDEO_MAX_BYTES = 10
        try:
            gw._check_video_bytes(b"x" * 11, "video/mp4")
            check("oversize video rejected", False)
        except ValueError as e:
            check("oversize video rejected", "too large" in str(e), str(e))
        finally:
            gw.VIDEO_MAX_BYTES = saved_max

        fetch_calls, upload_calls = [], []

        def fake_fetch_url(url, max_bytes=None):
            fetch_calls.append(url)
            if url.endswith(".mp4"):
                return b"\x00\x00\x00\x18ftypisom", "video/mp4"
            return b"\x89PNG\r\n\x1a\nfake", "image/png"
        orig_fetch_url = gw._fetch_url_bytes
        gw._fetch_url_bytes = fake_fetch_url
        orig_upload = gw.upload_media
        gw.upload_media = lambda data, filename="media", mime_type=None: (
            upload_calls.append(mime_type) or "/fake-ref")
        orig_generate = gw.generate
        gw.generate = lambda *a, **k: "saw it"
        try:
            status, body = http(port, "POST", "/v1/chat/completions",
                                {"model": "gemini-4-neon", "messages": [
                                    {"role": "user", "content": [
                                        {"type": "text", "text": "Describe both"},
                                        {"type": "image_url", "image_url": {"url": "https://example.com/pic.png"}},
                                        {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}}]}]},
                                headers=admin)
            check("remote image+video URLs resolve end to end (mocked upload)",
                  status == 200
                  and body.get("choices", [{}])[0].get("message", {}).get("content") == "saw it"
                  and "https://example.com/pic.png" in fetch_calls
                  and "https://example.com/clip.mp4" in fetch_calls
                  and "video/mp4" in upload_calls,
                  (status, body, fetch_calls, upload_calls))
        finally:
            gw._fetch_url_bytes = orig_fetch_url
            gw.upload_media = orig_upload
            gw.generate = orig_generate

        seen_prompts = []
        gw.upload_media = lambda data, filename="media", mime_type=None: "/fake-ref2"

        def cap_generate(prompt, *a, **k):
            seen_prompts.append(prompt)
            return "carbon saw it"
        gw.generate = cap_generate
        try:
            status, body = http(port, "POST", "/v1/chat/completions",
                                {"model": "gemini-4-carbon", "messages": [
                                    {"role": "user", "content": [
                                        {"type": "text", "text": "Summarize"},
                                        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + tiny_mp4}}]}]},
                                headers=admin)
            check("video input path works for gemini-4-carbon",
                  status == 200 and body.get("model") == "gemini-4-carbon"
                  and seen_prompts and "[Video attached]" in seen_prompts[0],
                  (status, body, seen_prompts))
        finally:
            gw.upload_media = orig_upload
            gw.generate = orig_generate

        status, body = http(port, "POST", "/v1/chat/completions",
                            {"model": "gemini-4-neon", "messages": [
                                {"role": "user", "content": [
                                    {"type": "text", "text": "x"},
                                    {"type": "image_url", "image_url": {"url": "http://127.0.0.1/pic.png"}}]}]},
                            headers=admin)
        check("SSRF-blocked image URL is a 400",
              status == 400 and "public" in json.dumps(body), (status, body))
        status, body = http(port, "POST", "/v1/chat/completions",
                            {"model": "gemini-4-neon", "messages": [
                                {"role": "user", "content": [
                                    {"type": "text", "text": "x"},
                                    {"type": "video_url", "video_url": {"url": "http://127.0.0.1/clip.mp4"}}]}]},
                            headers=admin)
        check("SSRF-blocked video URL is a 400",
              status == 400 and "public" in json.dumps(body), (status, body))
        status, body = http(port, "POST", "/v1/chat/completions",
                            {"model": "gemini-4-neon", "messages": [
                                {"role": "user", "content": [
                                    {"type": "text", "text": "x"},
                                    {"type": "video_url", "video_url": {"url": "data:video/xyz;base64,AAAA"}}]}]},
                            headers=admin)
        check("unsupported video format via API is a 400",
              status == 400 and "Unsupported video format" in json.dumps(body),
              (status, body))

        # 15. Chat UI, display host, change admin key, module launch
        check("display host maps bind-all to localhost",
              gw._display_host("0.0.0.0") == "localhost"
              and gw._display_host("::") == "localhost"
              and gw._display_host("127.0.0.1") == "127.0.0.1"
              and gw._display_host("192.168.1.5") == "192.168.1.5")
        status, body = http(port, "GET", "/chat")
        check("GET /chat serves the chat page without auth",
              status == 200 and isinstance(body, str)
              and 'id="modelSelect"' in body and 'id="input"' in body
              and "Send" in body and 'id="attachFile"' in body
              and 'id="attachUrl"' in body and "modelBase" in body, status)
        status, body = http(port, "GET", "/dashboard")
        check("dashboard links to /chat and has change-admin-key UI",
              status == 200 and 'href="/chat"' in body
              and "Change admin key" in body and "newAdminKey" in body, status)
        status, body = http(port, "POST", "/admin/admin-key",
                            {"admin_key": ""}, headers=admin)
        check("change admin key rejects empty key", status == 400, status)
        status, body = http(port, "POST", "/admin/admin-key",
                            {"admin_key": "new-admin-key-123"})
        check("change admin key requires admin auth", status == 401, status)
        status, body = http(port, "POST", "/admin/admin-key",
                            {"admin_key": "new-admin-key-123"},
                            headers={"Authorization": "Bearer wrong"})
        check("change admin key rejects wrong key", status == 401, status)
        key_file = os.path.join(gw.CONFIG["data_dir"], "admin_key")
        saved_cfg_admin = gw.CONFIG.get("admin_key")
        try:
            status, body = http(port, "POST", "/admin/admin-key",
                                {"admin_key": "new-admin-key-123"}, headers=admin)
            check("change admin key succeeds and persists to key file",
                  status == 200 and body.get("ok") is True
                  and body.get("stored") == "admin_key_file"
                  and os.path.exists(key_file), body)
            status, body = http(port, "GET", "/admin/status",
                                headers={"Authorization": "Bearer sk-test"})
            check("old admin key rejected after change", status == 401, status)
            status, body = http(port, "GET", "/admin/status",
                                headers={"Authorization": "Bearer new-admin-key-123"})
            check("new admin key accepted after change", status == 200, status)
            cfg_tmp = os.path.join(_tf.mkdtemp(prefix="gw2a-cfg-"), "config.json")
            with open(cfg_tmp, "w") as f:
                json.dump({"port": 8081, "admin_key": None, "api_keys": []}, f)
            gw.CONFIG_PATH = cfg_tmp
            new_admin = {"Authorization": "Bearer new-admin-key-123"}
            status, body = http(port, "POST", "/admin/admin-key",
                                {"admin_key": "cfg-admin-key-9"}, headers=new_admin)
            with open(cfg_tmp) as f:
                stored_cfg = json.load(f)
            check("change admin key persists to config file when one is in use",
                  status == 200 and body.get("stored") == "config"
                  and stored_cfg.get("admin_key") == "cfg-admin-key-9",
                  (status, body, stored_cfg))
        finally:
            gw.CONFIG_PATH = None
            gw.CONFIG["admin_key"] = saved_cfg_admin
            try:
                os.unlink(key_file)
            except OSError:
                pass

        proj = os.path.dirname(os.path.abspath(__file__))
        ver = subprocess.run(
            [sys.executable, "-m", "gemini_web2api_extended", "--version"],
            cwd=proj, capture_output=True, text=True, timeout=30)
        check("python -m module --version works",
              ver.returncode == 0
              and "gemini-web2api extended" in (ver.stdout + ver.stderr),
              (ver.returncode, ver.stdout, ver.stderr))
        mod_tmp = _tf.mkdtemp(prefix="gw2a-mod-")
        mod_cfg = os.path.join(mod_tmp, "config.json")
        with open(mod_cfg, "w") as f:
            json.dump({"port": 18099, "host": "0.0.0.0",
                       "data_dir": os.path.join(mod_tmp, "data"),
                       "log_requests": True}, f)
        proc = subprocess.Popen(
            [sys.executable, "-m", "gemini_web2api_extended", "--config", mod_cfg],
            cwd=proj, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.time() + 30
            up = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    s2, _b2 = http(18099, "GET", "/health")
                    if s2 == 200:
                        up = True
                        break
                except Exception:
                    time.sleep(0.3)
            check("module launch serves /health on scratch port", up)
            s2, b2 = http(18099, "GET", "/chat")
            check("module launch serves /chat",
                  s2 == 200 and isinstance(b2, str) and "modelSelect" in b2, s2)
        finally:
            proc.terminate()
            try:
                out, err = proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, err = proc.communicate(timeout=10)
        combined = (out or "") + (err or "")
        check("startup banner shows localhost Admin key, never 0.0.0.0",
              "Admin key:" in combined
              and "http://localhost:18099" in combined
              and "0.0.0.0" not in combined, combined[:500])
        # 16. Doctor/diagnostics, icons, OpenAPI/docs, update check,
        #     skill endpoint, key controls, affinity + concurrency,
        #     metrics/audit, IP/CORS, skill editor, settings, attachments.
        #     Fresh temp data dir so counts and pools are deterministic.
        #     All fake cookies/keys here are short placeholders.
        gw.CONFIG.update({"data_dir": _tf.mkdtemp(prefix="gw2a-test2-"),
                          "api_keys": ["sk-test"], "admin_key": None,
                          "account_strategy": "round_robin",
                          "account_max_concurrency": 4,
                          "account_queue_timeout_sec": 30,
                          "ip_allowlist": [], "cors_origins": [],
                          "update_check_enabled": False, "port": 0})
        gw._account_active.clear()
        gw._key_usage.clear()
        gw.load_skills()

        status, diag = http(port, "GET", "/admin/diagnostics?network=false",
                            headers=admin)
        check("diagnostics report shape", status == 200
              and diag["python"]["version"] and diag["data_dir"]["writable"] is True
              and diag["accounts"]["total"] == 0 and diag["models"]["total"] == len(gw.MODELS)
              and diag["gemini"] == {"checked": False} and diag["warnings"],
              (status, diag.get("warnings")))
        check("diagnostics are secret-free",
              "sk-test" not in json.dumps(diag)
              and all(set(p) == {"browser", "profile"}
                      for p in diag["browsers"]["profiles"]))
        status, _ = http(port, "GET", "/admin/diagnostics?network=false")
        check("diagnostics require admin key", status == 401, status)
        gw.CONFIG["port"] = port
        check("port status recognises the current server",
              gw._port_status(current_port=port)["status"] == "current_server")
        blocker = socket.socket()
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        gw.CONFIG.update({"host": "127.0.0.1", "port": blocker.getsockname()[1]})
        check("port status sees an occupied port",
              gw._port_status()["status"] == "occupied")
        blocker.close()
        check("port status sees a free port", gw._port_status()["status"] == "free")
        gw.CONFIG["port"] = 0
        bad_cfg = os.path.join(_tf.mkdtemp(prefix="gw2a-badcfg-"), "config.json")
        with open(bad_cfg, "w") as f:
            f.write("{not json")
        gw.CONFIG_PATH = bad_cfg
        try:
            check("diagnostics flag invalid config without crashing",
                  gw._diagnostics(check_network=False)["config"]["valid"] is False)
        finally:
            gw.CONFIG_PATH = None

        doc_tmp = _tf.mkdtemp(prefix="gw2a-doctor-")
        doc_cfg = os.path.join(doc_tmp, "config.json")
        with open(doc_cfg, "w") as f:
            json.dump({"port": 0, "host": "127.0.0.1", "api_keys": ["sk-fake"],
                       "data_dir": os.path.join(doc_tmp, "data")}, f)
        doc = subprocess.run(
            [sys.executable, "-m", "gemini_web2api_extended", "doctor",
             "--offline", "--json", "--config", doc_cfg],
            cwd=proj, capture_output=True, text=True, timeout=60)
        try:
            doc_json = json.loads(doc.stdout)
        except ValueError:
            doc_json = {}
        check("doctor --offline --json works and hides keys",
              doc.returncode == 0 and doc_json.get("ok") is True
              and "sk-fake" not in doc.stdout, (doc.returncode, doc.stdout[:300], doc.stderr[:200]))
        doc2 = subprocess.run(
            [sys.executable, "-m", "gemini_web2api_extended", "--doctor",
             "--no-network", "--config", doc_cfg],
            cwd=proj, capture_output=True, text=True, timeout=60)
        check("doctor plain text (--doctor) works",
              doc2.returncode == 0 and "Doctor: OK" in doc2.stdout
              and "Browser profiles" in doc2.stdout, doc2.stdout[:300])

        png = gw._png_icon(48)
        check("generated PNG icon is a real 48x48 PNG",
              png.startswith(b"\x89PNG\r\n\x1a\n")
              and int.from_bytes(png[16:20], "big") == 48
              and int.from_bytes(png[20:24], "big") == 48)
        ext_tmp = _tf.mkdtemp(prefix="gw2a-ext-")
        with open(os.path.join(ext_tmp, "manifest.json"), "w") as f:
            json.dump({"manifest_version": 3, "name": "x", "version": "1",
                       "action": {"default_popup": "popup.html"}}, f)
        with open(os.path.join(ext_tmp, "popup.html"), "w") as f:
            f.write("<html></html>")
        zf = zipfile.ZipFile(io.BytesIO(gw._extension_zip_bytes(ext_tmp, port=port)))
        zmanifest = json.loads(zf.read("manifest.json"))
        check("text-only clone gets generated extension icons + manifest refs",
              all("icons/icon%d.png" % n in zf.namelist() for n in (16, 48, 128))
              and zf.read("icons/icon128.png").startswith(b"\x89PNG")
              and zmanifest["icons"]["128"] == "icons/icon128.png"
              and "http://localhost:%d/*" % port in zmanifest["host_permissions"]
              and "http://127.0.0.1:%d/*" % port in zmanifest["host_permissions"]
              and not os.path.exists(os.path.join(ext_tmp, "icons")),
              zf.namelist())
        os.makedirs(os.path.join(ext_tmp, "icons"))
        with open(os.path.join(ext_tmp, "icons", "icon16.png"), "wb") as f:
            f.write(b"user-icon-bytes")
        zf2 = zipfile.ZipFile(io.BytesIO(gw._extension_zip_bytes(ext_tmp)))
        check("existing user icons are kept, missing ones generated",
              zf2.read("icons/icon16.png") == b"user-icon-bytes"
              and zf2.read("icons/icon48.png").startswith(b"\x89PNG"))

        for spec_path in ("/openapi.json", "/v1/openapi.json"):
            status, spec = http(port, "GET", spec_path)
            check("GET %s describes the surface" % spec_path,
                  status == 200 and spec["openapi"].startswith("3.")
                  and "/v1/chat/completions" in spec["paths"]
                  and "/v1/skills/{name}" in spec["paths"]
                  and "/admin/diagnostics" in spec["paths"]
                  and "sk-test" not in json.dumps(spec), status)
        status, body = http(port, "GET", "/docs")
        check("GET /docs playground (PowerShell first, placeholder keys)",
              status == 200 and "PowerShell" in body and "YOUR_API_KEY" in body
              and "sk-test" not in body and "/v1/skills/delegate" in body
              and "streaming" in body, status)
        status, body = http(port, "GET", "/playground")
        check("GET /playground alias", status == 200 and "playground" in body, status)
        status, body = http(port, "GET", "/manifest.webmanifest")
        check("PWA manifest", status == 200 and body.get("start_url") == "/chat", body)
        status, body = http(port, "GET", "/sw.js")
        check("service worker never touches /v1 or /admin",
              status == 200 and "startsWith('/v1')" in body
              and "startsWith('/admin')" in body, status)
        status, hdrs, data = raw_req("GET", "/icon-192.png")
        check("generated PWA icon served", status == 200
              and data.startswith(b"\x89PNG") and hdrs.get("content-type") == "image/png")

        class _FakeResp:
            status = 200
            def __init__(self, payload): self._payload = payload
            def read(self, n=-1): return self._payload
            def __enter__(self): return self
            def __exit__(self, *a): return False

        orig_opener2 = gw._opener
        gw._opener = lambda: (_ for _ in ()).throw(AssertionError("network touched"))
        try:
            status, body = http(port, "GET", "/admin/update-check", headers=admin)
            check("update check off by default and touches no network",
                  status == 200 and body["enabled"] is False
                  and body["update_available"] is None, body)
        finally:
            gw._opener = orig_opener2
        release = json.dumps({"tag_name": "v9.9.9",
                              "html_url": "https://example.com/r"}).encode()
        gw.CONFIG["update_check_enabled"] = True
        gw._opener = lambda: type("O", (), {"open": lambda self, req, timeout=None: _FakeResp(release)})()
        try:
            body = gw._update_check()
            check("update check sees a newer release (mocked GitHub)",
                  body["update_available"] is True and body["latest_version"] == "9.9.9", body)
            gw._update_cache.update({"ts": 0, "repo": None, "result": None})
            gw._opener = lambda: type("O", (), {"open": lambda self, req, timeout=None: (_ for _ in ()).throw(OSError("offline"))})()
            body = gw._update_check()
            check("update check is quiet offline",
                  body["update_available"] is None and "GitHub" in body["detail"], body)
        finally:
            gw._opener = orig_opener2
            gw.CONFIG["update_check_enabled"] = False

        # Skill execution endpoint (MCP/CLI shape: args + input together)
        status, body = http(port, "GET", "/v1/skills", headers=admin)
        check("GET /v1/skills lists enabled skills", status == 200
              and {"delegate", "web-fetch"} <= {s["name"] for s in body["data"]}, body)
        status, _ = http(port, "GET", "/v1/skills")
        check("skill endpoint requires auth", status == 401, status)
        status, body = http(port, "POST", "/v1/skills/web-fetch",
                            {"args": {"url": "http://127.0.0.1/secret"}}, headers=admin)
        check("web-fetch skill stays SSRF-guarded over HTTP",
              status == 200 and body["ok"] is False and body["result"].startswith("Error:"), body)
        orig_generate2 = gw.generate
        gw.generate = lambda *a, **k: "sub result"
        try:
            subtasks = [{"task": "one"}, {"task": "two"}]
            status, body = http(port, "POST", "/v1/skills/delegate",
                                {"args": {"subtasks": subtasks},
                                 "input": json.dumps(subtasks)}, headers=admin)
            check("delegate skill endpoint (args.subtasks + input, mocked model)",
                  status == 200 and body["ok"] is True and body["skill"] == "delegate"
                  and "sub result" in body["result"], (status, body))
        finally:
            gw.generate = orig_generate2
        status, _ = http(port, "POST", "/v1/skills/nope", {"input": "x"}, headers=admin)
        check("unknown skill is 404", status == 404, status)
        http(port, "PATCH", "/admin/skills/web-fetch", {"enabled": False}, headers=admin)
        status, _ = http(port, "POST", "/v1/skills/web-fetch",
                         {"args": {"url": "https://example.com"}}, headers=admin)
        check("disabled skill cannot be run directly", status == 403, status)
        http(port, "PATCH", "/admin/skills/web-fetch", {"enabled": True}, headers=admin)

        # Per-key controls
        status, limited = http(port, "POST", "/admin/keys",
                               {"name": "limited", "allowed_models": ["gemini-4-neon"]},
                               headers=admin)
        limited_h = {"Authorization": "Bearer " + limited["key"]}
        check("key created with model allowlist", status == 201
              and limited["allowed_models"] == ["gemini-4-neon"], limited.get("allowed_models"))
        status, body = http(port, "GET", "/v1/models", headers=limited_h)
        check("allowlist filters /v1/models",
              [m["id"] for m in body["data"]] == ["gemini-4-neon"], body)
        gw.generate = lambda *a, **k: "ok reply"
        try:
            status, body = http(port, "POST", "/v1/chat/completions",
                                {"model": "gemini-4-carbon",
                                 "messages": [{"role": "user", "content": "hi"}]},
                                headers=limited_h)
            check("allowlist blocks other models with 403", status == 403
                  and body["error"]["code"] == "model_not_allowed", (status, body))
            status, body = http(port, "POST", "/v1/chat/completions",
                                {"model": "gemini-4-neon",
                                 "messages": [{"role": "user",
                                               "content": "PROMPTMARKERXYZ"}]},
                                headers=limited_h)
            check("allowlisted model still works", status == 200, status)
            status, _ = http(port, "POST", "/v1/responses",
                             {"model": "gemini-4-carbon", "input": "hi"},
                             headers=limited_h)
            check("allowlist applies to /v1/responses", status == 403, status)
            status, _ = http(port, "POST",
                             "/v1beta/models/gemini-4-carbon:generateContent",
                             {"contents": [{"parts": [{"text": "hi"}]}]},
                             headers=limited_h)
            check("allowlist applies to Google-native", status == 403, status)
            status, _ = http(port, "POST", "/v1/skills/delegate",
                             {"model": "gemini-4-carbon",
                              "args": {"subtasks": [{"task": "x"}]}}, headers=limited_h)
            check("allowlist applies to skills", status == 403, status)
            status, _ = http(port, "POST", "/v1/chat/completions",
                             {"model": "gemini-4-carbon",
                              "messages": [{"role": "user", "content": "hi"}]},
                             headers=admin)
            check("config/admin keys bypass stored-key limits", status == 200, status)
        finally:
            gw.generate = orig_generate2
        status, body = http(port, "PATCH", "/admin/keys/" + limited["id"],
                            {"allowed_models": [], "requests_per_minute": None},
                            headers=admin)
        check("key controls editable", status == 200 and body["allowed_models"] == [], body)
        status, body = http(port, "POST", "/admin/keys",
                            {"name": "bad", "allowed_models": ["no-such-model"]},
                            headers=admin)
        check("unknown allowlist model is a 400", status == 400, (status, body))
        _, rpm_key = http(port, "POST", "/admin/keys",
                          {"name": "rpm", "requests_per_minute": 2}, headers=admin)
        rpm_h = {"Authorization": "Bearer " + rpm_key["key"]}
        codes = [http(port, "GET", "/v1/models", headers=rpm_h)[0] for _ in range(3)]
        check("requests_per_minute enforced with 429", codes == [200, 200, 429], codes)
        _, daily_key = http(port, "POST", "/admin/keys",
                            {"name": "daily", "daily_request_budget": 1}, headers=admin)
        daily_h = {"Authorization": "Bearer " + daily_key["key"]}
        first = http(port, "GET", "/v1/models", headers=daily_h)[0]
        status, body = http(port, "GET", "/v1/models", headers=daily_h)
        check("daily budget enforced with 429", first == 200 and status == 429
              and body["error"]["code"] == "daily_budget_exceeded", (first, status, body))
        _, old_key = http(port, "POST", "/admin/keys",
                          {"name": "old", "expires_at": "2020-01-01"}, headers=admin)
        status, body = http(port, "GET", "/v1/models",
                            headers={"Authorization": "Bearer " + old_key["key"]})
        check("expired key is a clear 401", status == 401
              and "expired" in body["error"]["message"], (status, body))
        _, off_key = http(port, "POST", "/admin/keys",
                          {"name": "off", "enabled": False}, headers=admin)
        status, body = http(port, "GET", "/v1/models",
                            headers={"Authorization": "Bearer " + off_key["key"]})
        check("disabled key is a clear 401", status == 401
              and "disabled" in body["error"]["message"], (status, body))

        # Attachments: PDF/audio uploaded, text-like inlined
        import base64 as _b642
        def _data_url(mime, raw):
            return "data:%s;base64,%s" % (mime, _b642.b64encode(raw).decode())
        prompt, media = gw.messages_to_prompt([{"role": "user", "content": [
            {"type": "text", "text": "Review this"},
            {"type": "file", "file": {"filename": "app.py",
             "file_data": _data_url("text/x-python", b"print('hi')\n")}}]}])
        check("text/code attachment inlined into the prompt",
              media == [] and "print('hi')" in prompt and "app.py" in prompt, prompt)
        prompt, media = gw.messages_to_prompt([{"role": "user", "content": [
            {"type": "input_file", "filename": "report.pdf",
             "file_data": _data_url("application/pdf", b"%PDF-1.4 fake")},
            {"type": "input_audio",
             "input_audio": {"data": _b642.b64encode(b"ID3fake").decode(),
                             "format": "mp3"}},
            {"type": "document", "source": {"type": "base64",
             "media_type": "application/pdf",
             "data": _b642.b64encode(b"%PDF-1.4 two").decode()}}]}])
        check("PDF + audio parts become upload media",
              [m[2] for m in media] == ["document", "audio", "document"]
              and media[1][1] == "audio/mpeg" and "report.pdf" in prompt, media)
        for bad_part, label in (
                ({"type": "file", "file": {"filename": "x.exe",
                  "file_data": _data_url("application/octet-stream", b"MZ")}},
                 "unsupported attachment type"),
                ({"type": "file", "file": {"filename": "x.pdf",
                  "file_data": _data_url("application/pdf", b"not a pdf")}},
                 "fake PDF")):
            try:
                gw.messages_to_prompt([{"role": "user", "content": [bad_part]}])
                check("%s rejected" % label, False)
            except ValueError:
                check("%s rejected" % label, True)
        saved_text_max = gw.TEXT_ATTACHMENT_MAX_BYTES
        gw.TEXT_ATTACHMENT_MAX_BYTES = 8
        try:
            gw.messages_to_prompt([{"role": "user", "content": [
                {"type": "file", "file": {"filename": "big.txt",
                 "file_data": _data_url("text/plain", b"x" * 9)}}]}])
            check("oversize text attachment rejected", False)
        except ValueError as e:
            check("oversize text attachment rejected", "too large" in str(e), str(e))
        finally:
            gw.TEXT_ATTACHMENT_MAX_BYTES = saved_text_max

        upload_mimes, seen = [], []
        orig_upload2, orig_fetch2 = gw.upload_media, gw._fetch_url_bytes
        gw.upload_media = lambda data, filename="media", mime_type=None: (
            upload_mimes.append(mime_type) or "/fake-ref")
        gw.generate = lambda prompt, *a, **k: (seen.append(prompt) or "read it")
        gw._fetch_url_bytes = lambda url, max_bytes=None: (
            (b"remote notes body", "text/plain") if url.endswith(".txt")
            else (b"%PDF-1.4 remote", "application/pdf"))
        try:
            status, body = http(port, "POST", "/v1/chat/completions",
                                {"model": "gemini-4-neon", "messages": [
                                    {"role": "user", "content": [
                                        {"type": "text", "text": "Summarise"},
                                        {"type": "input_file", "filename": "r.pdf",
                                         "file_data": _data_url("application/pdf", b"%PDF-1.4 x")},
                                        {"type": "file_url",
                                         "file_url": {"url": "https://example.com/notes.txt"},
                                         "filename": "notes.txt"},
                                        {"type": "input_file",
                                         "file_url": "https://example.com/remote.pdf"}]}]},
                                headers=admin)
            check("PDF/audio upload + remote text inline end to end (mocked)",
                  status == 200 and upload_mimes.count("application/pdf") == 2
                  and seen and "remote notes body" in seen[0],
                  (status, upload_mimes, seen[:1]))
            status, body = http(port, "POST", "/v1/responses",
                                {"model": "gemini-4-neon", "input": [
                                    {"type": "message", "role": "user", "content": [
                                        {"type": "input_text", "text": "Read"},
                                        {"type": "input_file", "filename": "a.md",
                                         "file_data": _data_url("text/markdown", b"# Title")}]}]},
                                headers=admin)
            check("Responses input_file text inlined",
                  status == 200 and "# Title" in seen[-1], (status, seen[-1:]))
            status, body = http(port, "POST",
                                "/v1beta/models/gemini-4-neon:generateContent",
                                {"contents": [{"parts": [
                                    {"text": "Read"},
                                    {"inlineData": {"mimeType": "application/pdf",
                                     "data": _b642.b64encode(b"%PDF-1.4 g").decode()}}]}]},
                                headers=admin)
            check("Google-native inlineData PDF uploaded",
                  status == 200 and upload_mimes[-1] == "application/pdf", (status, body))
        finally:
            gw.upload_media, gw._fetch_url_bytes = orig_upload2, orig_fetch2
            gw.generate = orig_generate2
        status, body = http(port, "POST", "/v1/chat/completions",
                            {"model": "gemini-4-neon", "messages": [
                                {"role": "user", "content": [
                                    {"type": "file_url",
                                     "file_url": {"url": "http://127.0.0.1/x.pdf"}}]}]},
                            headers=admin)
        check("SSRF-blocked PDF URL is a 400", status == 400
              and "public" in json.dumps(body), (status, body))
        status, body = http(port, "GET", "/v1/models/gemini-4-neon", headers=admin)
        check("models advertise file/PDF/audio support",
              body["supports_files"] and body["supports_pdf"] and body["supports_audio"], body)

        # Affinity + per-account concurrency
        pool = [gw.add_account("pool-%d" % i, cookie="SID=a; SAPISID=short%d" % i)
                for i in range(3)]
        gw.CONFIG["account_strategy"] = "affinity"
        gw._ctx_set(key_id="key_x", request_user="ted")
        picks = [gw.lease_account()["id"] for _ in range(3)]
        check("affinity keeps one caller on one account",
              len(set(picks)) == 1, picks)
        gw._account_active[picks[0]] = 4
        check("affinity falls back when the preferred account is busy",
              gw.lease_account()["id"] != picks[0])
        gw._account_active.clear()
        gw._ctx_set(key_id=None, request_user=None)
        gw.CONFIG.update({"account_strategy": "round_robin",
                          "account_max_concurrency": 1,
                          "account_queue_timeout_sec": 0.2})
        held = [gw._acquire_account() for _ in range(3)]
        check("concurrency slots spread across the pool",
              len({a["id"] for a in held}) == 3, [a["id"] for a in held])
        try:
            gw._acquire_account()
            check("busy pool raises a clear 503", False)
        except gw.GatewayError as e:
            check("busy pool raises a clear 503",
                  e.status == 503 and e.code == "account_pool_busy", e.message)
        status, body = http(port, "POST", "/v1/chat/completions",
                            {"model": "gemini-4-neon",
                             "messages": [{"role": "user", "content": "hi"}]},
                            headers=admin)
        check("busy pool over HTTP is 503, not a pile-up",
              status == 503 and body["error"]["code"] == "account_pool_busy",
              (status, body))
        gw._release_account(held[0])
        again = gw._acquire_account()
        check("released slot can be taken again", again["id"] == held[0]["id"])
        for account in held[1:] + [again]:
            gw._release_account(account)
        check("all slots released", gw._account_active == {}, gw._account_active)
        gw.CONFIG.update({"account_max_concurrency": 4,
                          "account_queue_timeout_sec": 30})

        orig_stream = gw.generate_stream
        gw.generate_stream = lambda *a, **k: iter(["hel", "lo"])
        try:
            status, body = http(port, "POST", "/v1/chat/completions",
                                {"model": "gemini-4-neon", "stream": True,
                                 "messages": [{"role": "user", "content": "hi"}]},
                                headers=admin)
            for _ in range(40):  # server thread releases just after [DONE]
                if gw._account_active == {}:
                    break
                time.sleep(0.05)
            check("streaming releases its account slot",
                  status == 200 and gw._account_active == {}, (status, gw._account_active))
            def _boom_stream(*a, **k):
                raise RuntimeError("upstream down")
                yield  # pragma: no cover
            gw.generate_stream = _boom_stream
            status, body = http(port, "POST", "/v1/chat/completions",
                                {"model": "gemini-4-neon", "stream": True,
                                 "messages": [{"role": "user", "content": "hi"}]},
                                headers=admin)
            check("failed stream still releases its slot",
                  status in (502, 500) and gw._account_active == {},
                  (status, gw._account_active))
        finally:
            gw.generate_stream = orig_stream
        gw.generate = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down"))
        try:
            http(port, "POST", "/v1/chat/completions",
                 {"model": "gemini-4-neon",
                  "messages": [{"role": "user", "content": "hi"}]}, headers=admin)
            check("failover errors never leak slots", gw._account_active == {},
                  gw._account_active)
        finally:
            gw.generate = orig_generate2
        status, body = http(port, "GET", "/admin/status", headers=admin)
        check("status shows strategy + active counts",
              body["strategy"] == "round_robin" and body["active_requests"] == 0
              and body["max_concurrency"] == 4, body)
        status, body = http(port, "GET", "/admin/accounts", headers=admin)
        check("accounts show active_requests",
              all("active_requests" in a for a in body), body[:1])

        # Metrics + audit (aggregates/redacted only)
        http(port, "PATCH", "/admin/config", {"account_strategy": "affinity"},
             headers=admin)
        http(port, "PATCH", "/admin/config", {"account_strategy": "round_robin"},
             headers=admin)
        status, metrics = http(port, "GET", "/admin/metrics", headers=admin)
        check("Prometheus metrics, no prompts or secrets",
              status == 200 and "gemini_web2api_requests_total" in metrics
              and "gemini_web2api_accounts" in metrics
              and "PROMPTMARKERXYZ" not in metrics and "sk-test" not in metrics
              and "short0" not in metrics, str(metrics)[:300])
        status, _ = http(port, "GET", "/admin/metrics")
        check("metrics require admin key", status == 401, status)
        status, audit = http(port, "GET", "/admin/audit?limit=100", headers=admin)
        events = {r["event"] for r in audit}
        check("audit log records admin changes, redacted",
              status == 200 and {"account.add", "key.create", "config.update",
                                 "skill.toggle"} <= events
              and "sk-test" not in json.dumps(audit)
              and "short0" not in json.dumps(audit)
              and "PROMPTMARKERXYZ" not in json.dumps(audit), events)

        # IP allowlist + CORS
        check("IP allowlist CIDR logic",
              gw._ip_allowed("127.0.0.1") is True)
        gw.CONFIG["ip_allowlist"] = ["10.0.0.0/8"]
        status, _ = http(port, "GET", "/health")
        check("IP allowlist blocks other clients", status == 403, status)
        gw.CONFIG["ip_allowlist"] = ["127.0.0.0/8"]
        status, _ = http(port, "GET", "/health")
        check("IP allowlist admits listed CIDR", status == 200, status)
        gw.CONFIG["ip_allowlist"] = []
        status, body = http(port, "PATCH", "/admin/config",
                            {"ip_allowlist": ["not-an-ip"]}, headers=admin)
        check("invalid IP allowlist entry is a 400", status == 400, (status, body))
        gw.CONFIG["cors_origins"] = ["https://app.example"]
        try:
            _, hdrs, _ = raw_req("OPTIONS", "/v1/chat/completions",
                                 {"Origin": "https://evil.example"})
            check("configured CORS refuses unlisted origins",
                  "access-control-allow-origin" not in hdrs, hdrs)
            _, hdrs, _ = raw_req("OPTIONS", "/v1/chat/completions",
                                 {"Origin": "https://app.example"})
            check("configured CORS reflects listed origin",
                  hdrs.get("access-control-allow-origin") == "https://app.example", hdrs)
            _, hdrs, _ = raw_req("OPTIONS", "/admin/capture-cookies",
                                 {"Origin": "chrome-extension://fakeid"})
            check("extension origin still works with CORS configured",
                  hdrs.get("access-control-allow-origin") == "chrome-extension://fakeid", hdrs)
            _, hdrs, _ = raw_req("OPTIONS", "/v1/chat/completions",
                                 {"Origin": "http://localhost:3000"})
            check("localhost tools still work with CORS configured",
                  hdrs.get("access-control-allow-origin") == "http://localhost:3000", hdrs)
        finally:
            gw.CONFIG["cors_origins"] = []

        # Skill editor, presets, secret-free settings round-trip
        skills_tmp2 = _tf.mkdtemp(prefix="gw2a-skills2-")
        orig_skills_dir = gw._skills_dir
        gw._skills_dir = lambda: skills_tmp2
        gw.load_skills()
        try:
            skill_md = ("---\nname: note-skill\ndescription: Takes notes.\n---\n\n"
                        "Turn the input into tidy notes.\n")
            status, body = http(port, "POST", "/admin/skills",
                                {"name": "note-skill", "content": skill_md},
                                headers=admin)
            check("skill created through the editor API",
                  status == 201 and body["name"] == "note-skill", (status, body))
            status, _ = http(port, "POST", "/admin/skills",
                             {"name": "note-skill", "content": skill_md}, headers=admin)
            check("duplicate skill create is 409", status == 409, status)
            status, body = http(port, "GET", "/admin/skills/note-skill", headers=admin)
            check("skill content viewable", status == 200
                  and "tidy notes" in body["content"], body)
            status, body = http(port, "PUT", "/admin/skills/note-skill",
                                {"content": skill_md.replace("Takes notes.",
                                                             "Takes great notes.")},
                                headers=admin)
            check("skill edited", status == 200
                  and body["description"] == "Takes great notes.", body)
            status, _ = http(port, "PUT", "/admin/skills/note-skill",
                             {"content": "no frontmatter"}, headers=admin)
            check("invalid SKILL.md is a 400", status == 400, status)
            for bad_name, bad_content, label in (
                    ("../evil", skill_md, "path-escaping skill name"),
                    ("note-skill", skill_md.replace("note-skill", "other"),
                     "frontmatter name mismatch"),
                    ("note-skill", skill_md + "x" * 70000, "oversize skill")):
                try:
                    gw._save_skill_content(bad_name, bad_content)
                    check("%s rejected" % label, False)
                except ValueError:
                    check("%s rejected" % label, True)
            gw.generate = lambda *a, **k: "noted"
            try:
                status, body = http(port, "POST", "/v1/skills/note-skill",
                                    {"input": "buy milk"}, headers=admin)
                check("custom skill runs through /v1/skills/{name}",
                      status == 200 and body["result"] == "noted", body)
            finally:
                gw.generate = orig_generate2
            status, body = http(port, "POST", "/admin/presets",
                                {"presets": [{"name": "Terse",
                                              "system_prompt": "Be brief."}]},
                                headers=admin)
            check("server-side presets saved", status == 200 and len(body) == 1, body)
            status, bundle = http(port, "GET", "/admin/settings/export", headers=admin)
            dumped = json.dumps(bundle)
            check("settings export has skills+presets and zero secrets",
                  status == 200 and "note-skill" in bundle["skills"]
                  and bundle["presets"] and "accounts" not in bundle
                  and "sk-test" not in dumped and "short0" not in dumped
                  and "hash" not in dumped and "admin_key" not in bundle["config"]
                  and "proxy" not in bundle["config"], list(bundle))
            bundle["config"].update({"default_model": "gemini-3.8-flash",
                                     "api_keys": ["sk-evil"], "admin_key": "evil",
                                     "proxy": "http://evil"})
            bundle["skills"]["imported-skill"] = (
                "---\nname: imported-skill\ndescription: Imported.\n---\n\nDo it.\n")
            status, body = http(port, "POST", "/admin/settings/import", bundle,
                                headers=admin)
            check("settings import applies safe fields only",
                  status == 200 and gw.CONFIG["default_model"] == "gemini-3.8-flash"
                  and gw.CONFIG["api_keys"] == ["sk-test"]
                  and not gw.CONFIG.get("proxy")
                  and "imported-skill" in gw.SKILLS, (status, body))
            gw.CONFIG["default_model"] = gw.DEFAULT_MODEL
            status, _ = http(port, "POST", "/admin/settings/import",
                             {"skills": {"../evil": skill_md}}, headers=admin)
            check("settings import rejects escaping skill names", status == 400, status)
        finally:
            gw._skills_dir = orig_skills_dir
            gw.load_skills()

        status, body = http(port, "GET", "/chat")
        check("chat UX: presets/search/export/theme/PWA/files",
              status == 200 and all(x in body for x in (
                  "systemPrompt", "presetSelect", "chatSearch", "exportChat",
                  "importChat", "regenerate", "editLast", "tokenEstimate",
                  "toggleTheme", "serviceWorker", "manifest.webmanifest",
                  ".pdf", "input_file" if False else "file_url")), status)
        status, body = http(port, "GET", "/dashboard")
        check("dashboard: diagnostics/audit/docs/controls/editor/settings",
              status == 200 and all(x in body for x in (
                  "page-diagnostics", "page-audit", 'href="/docs"', "keyModels",
                  "keyRpm", "skillEditorContent", "exportSettings",
                  "importSettings", "affinity", "updateNotice")), status)
        check("dashboard GUI: shell/plans/media models",
              status == 200 and all(x in body for x in (
                  "Nano Banana", "Create image", "Create video",
                  "Google AI Pro", "plan_override", "/chat#image",
                  "/chat#video", "gw2a_theme", "data-theme")), status)
        status, body = http(port, "GET", "/chat")
        check("chat GUI: modes/media/plan",
              status == 200 and all(x in body for x in (
                  "Create image", "Create video", "/v1/images/generations",
                  "/v1/videos/generations", "nano-banana-3", "/v1/plan",
                  "auto_fallback", "data-theme")), status)
        status, body = http(port, "GET", "/docs")
        check("docs GUI: media/plans snippets",
              status == 200 and all(x in body for x in (
                  "nano-banana-3", "/v1/images/generations",
                  "/v1/videos/generations", "Nano Banana", "/v1/plan",
                  "auto_fallback")), status)

        # Spatial 3D glass (UI/UX Pro Max): same material on all three
        # pages, cursor tilt + glare, effects toggle, reduced motion,
        # and still fully offline (no CDN script/style/font anywhere).
        for _path in ("/dashboard", "/chat", "/docs"):
            status, body = http(port, "GET", _path)
            check("spatial 3D glass on %s" % _path,
                  status == 200 and all(x in body for x in (
                      "Spatial 3D glass", "--glass-edge", "--z4:",
                      "gw-tilt", "gw-glare", "perspective(1050px)",
                      "requestAnimationFrame", "gw2a_effects",
                      'data-effects', "prefers-reduced-motion",
                      "pointer:coarse", "backdrop-filter:blur(14px)",
                      "gw-float"))
                  and 'src="http' not in body and "cdn" not in body.lower()
                  and "fonts.googleapis" not in body
                  and "gsap" not in body.lower().replace(
                      "no gsap", "").replace("gsap, no network", ""),
                  (status, _path))
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "extension", "popup.html"),
                  encoding="utf-8") as _f:
            _popup = _f.read()
        check("extension popup: spatial glass, contract intact",
              all(x in _popup for x in (
                  "Spatial 3D glass, popup edition", "gw-float",
                  'id="connectBtn"', 'id="openDashBtn"', 'id="status"',
                  'id="serverUrl"', 'id="adminKey"', 'id="labelInput"',
                  'src="popup.js"', "prefers-reduced-motion"))
              and "<script>" not in _popup, len(_popup))

        # 20. Image / video generation, Google AI plans, modern cookies.
        # Fresh data dir so account plans are exactly what this section
        # sets up; upstream is mocked at gw._media_upstream (the single
        # seam), uploads/downloads/validation at their seams too.
        gw.CONFIG["data_dir"] = tempfile.mkdtemp(prefix="gw2a-media-")
        gw.CONFIG["api_keys"] = ["sk-test"]
        gw._account_active.clear()

        def media_raw(text, extra=""):
            inner = ["p" * 200, None, None, None, [["rc_1", [text]]]]
            line = json.dumps([["wrb.fr", None, json.dumps(inner)]])
            return ")]}'\n" + line + "\n" + extra

        IMG1 = "https://lh3.googleusercontent.com/gg-dl/AbC123token"
        IMG2 = "https://lh3.googleusercontent.com/gg-dl/XyZ789token"
        VID = ("https://contribution.usercontent.google.com/download"
               "?c=tok123&filename=video.mp4")
        upstream_replies, upstream_calls = [], []
        orig_media_upstream = gw._media_upstream
        orig_download = gw._download_generated_media
        orig_upload_media = gw.upload_media

        def fake_upstream(prompt, cfg, file_refs=None, timeout=None,
                          media_request=None):
            upstream_calls.append({
                "prompt": prompt, "refs": file_refs,
                "media_request": media_request,
                "account_id": getattr(gw._request_ctx, "account_id", None)})
            return upstream_replies.pop(0) if upstream_replies else \
                media_raw("I could not make that.")

        gw._media_upstream = fake_upstream
        gw.upload_media = lambda data, filename="media", mime_type=None: \
            "/fake-ref/%d" % len(data)
        try:
            # Registry shape with nothing connected: never locked.
            status, body = http(port, "GET", "/v1/models", headers=admin)
            by_id = {m["id"]: m for m in body["data"]}
            check("registry kinds + defaults",
                  by_id["nano-banana-3"]["kind"] == "image"
                  and by_id["nano-banana-3"]["default_for"] == "image"
                  and by_id["gemini-omni-1.2-flash"]["default_for"] == "video"
                  and by_id["gemini-4-neon"]["default_for"] == "chat"
                  and by_id["gemini-4-neon"]["display_name"] == "Gemini 4 Neon"
                  and sum(1 for m in body["data"] if m["kind"] == "image") == 7
                  and sum(1 for m in body["data"] if m["kind"] == "video") == 4,
                  sorted(by_id))
            nb3 = by_id["nano-banana-3"]
            check("Nano Banana 3 capabilities + null context",
                  nb3["context_window"] is None
                  and nb3["capabilities"]["transparent_background"] is True
                  and nb3["capabilities"]["max_images"] == 10
                  and nb3["capabilities"]["resolutions"] == ["1K", "2K", "4K", "8K"]
                  and nb3["plan_limits"]["free"]["max_images"] == 4
                  and nb3["plan_limits"]["pro"]["max_images"] == 10
                  and nb3["available"] is None, nb3)
            check("Veo honesty + Omni plan in models",
                  "may not be reachable" in
                  by_id["veo-3.1"]["capabilities"]["notes"].lower()
                  and by_id["gemini-omni-1.2-flash"]["required_plan"] == "pro"
                  and by_id["gemini-omni-1.2-flash"]["plan_limits"]["free"] is None
                  and by_id["gemini-omni-1.2-flash"]["plan_limits"]["ultra"]
                      ["max_video_seconds"] == 15
                  and by_id["nano-banana-pro"]["required_plan"] == "pro")
            status, body = http(port, "GET", "/v1/models/nano-banana-3",
                                headers=admin)
            check("GET /v1/models/nano-banana-3",
                  status == 200 and body["kind"] == "image", body.get("kind"))
            status, body = http(port, "GET", "/v1beta/models", headers=admin)
            beta = {m["name"]: m for m in body["models"]}
            check("v1beta lists media with kind, not fake generateContent",
                  beta["models/nano-banana-3"]["kind"] == "image"
                  and beta["models/nano-banana-3"]["supportedGenerationMethods"]
                      == ["generateImages"]
                  and beta["models/gemini-4-neon"]["inputTokenLimit"] == 1048576)
            status, body = http(port, "GET", "/v1/plan", headers=admin)
            check("/v1/plan with no accounts",
                  status == 200 and body["best_plan"] is None
                  and body["accounts_healthy"] == 0
                  and body["limits"]["max_images"] == 4, body)
            status, body = http(port, "POST", "/v1/images/generations",
                                {"prompt": "a panda"}, headers=admin)
            check("image with no account is a clear 503",
                  status == 503 and body["error"]["code"] == "no_healthy_account"
                  and "dashboard" in body["error"]["message"], (status, body))
            status, body = http(port, "POST", "/v1/videos/generations",
                                {"prompt": "waves"}, headers=admin)
            check("video with no account is a clear 503",
                  status == 503 and "paid Google AI plan" in body["error"]["message"],
                  (status, body))
            status, body = http(port, "POST", "/v1/images/generations",
                                {"prompt": "x"})
            check("image endpoint requires auth", status == 401, status)
            for payload, path, label in (
                    ({"model": "no-such-image", "prompt": "x"},
                     "/v1/images/generations", "unknown media model 400 lists valid"),
                    ({"model": "gemini-4-neon", "prompt": "x"},
                     "/v1/images/generations", "chat model on image endpoint 400"),
                    ({"model": "gemini-omni-1.2-flash", "prompt": "x"},
                     "/v1/images/generations", "video model on image endpoint 400"),
                    ({"model": "nano-banana-3", "prompt": "x"},
                     "/v1/videos/generations", "image model on video endpoint 400"),
                    ({}, "/v1/images/generations", "missing prompt 400"),
                    ({"prompt": "x", "n": 99}, "/v1/images/generations", "n over model max 400"),
                    ({"prompt": "x", "aspect_ratio": "7:5"},
                     "/v1/images/generations", "bad aspect 400"),
                    ({"prompt": "x", "response_format": "tiff"},
                     "/v1/images/generations", "bad response_format 400"),
                    ({"prompt": "x", "duration": 99},
                     "/v1/videos/generations", "bad duration 400"),
                    ({"prompt": "x", "model": "imagen-4", "image": "data:image/png;base64,iVBORw0KGgo="},
                     "/v1/images/edits", "imagen edit 400")):
                status, body = http(port, "POST", path, payload, headers=admin)
                check(label, status == 400 and body.get("error"), (status, body))
            status, body = http(port, "POST", "/v1/images/generations",
                                {"model": "no-such-image", "prompt": "x"},
                                headers=admin)
            check("unknown media error names nano-banana-3",
                  "nano-banana-3" in body["error"]["message"], body)
            status, body = http(port, "POST", "/v1/chat/completions",
                                {"model": "nano-banana-3",
                                 "messages": [{"role": "user", "content": "hi"}]},
                                headers=admin)
            check("media model in chat is a clear 400, not a fallback",
                  status == 400
                  and "/v1/images/generations" in body["error"]["message"],
                  (status, body))
            name, _c, _e = gw.resolve_model("totally-unknown-chat-id")
            check("unknown CHAT model still falls back (unchanged)",
                  name == gw.DEFAULT_MODEL)

            # Plan detection fixtures: structured evidence only.
            def detect(html):
                return gw._detect_plan_from_html(html)
            check("detect free/pro/ultra/plus from structured markers",
                  detect('{"SNlM0e":"t","subscriptionTier":"FREE"}') == "free"
                  and detect('{"SNlM0e":"t","currentPlan":"GOOGLE_AI_PRO"}') == "pro"
                  and detect('{"SNlM0e":"t","isUltraSubscriber":true}') == "ultra"
                  and detect('{"SNlM0e":"t"} Your current plan is Google AI Plus') == "plus")
            check("upsell banners never classify free as pro",
                  detect('{"SNlM0e":"t","upsellPlan":"GOOGLE_AI_PRO",'
                         '"availablePlans":"PRO","pricingTier":"ULTRA"} '
                         'Upgrade to Google AI Pro for Nano Banana Pro! '
                         'Google AI Ultra available now.') == "unknown")
            check("weak/signed-out/conflicting evidence is unknown",
                  detect('{"SNlM0e":"t"}') == "unknown"
                  and detect('{"currentPlan":"GOOGLE_AI_PRO"}') == "unknown"
                  and detect('{"SNlM0e":"t","subscriptionTier":"FREE",'
                             '"currentPlan":"GOOGLE_AI_PRO"}') == "unknown")

            # Ted's exact Brave case: SSID + SAPISID + __Secure-1PSID
            # (+ modern stack), no SID/HSID/APISID. Must connect.
            modern_vals = {"SSID": "m1", "SAPISID": "modernsecret1",
                           "__Secure-1PSID": "m3", "__Secure-1PSIDTS": "m4",
                           "__Secure-1PSIDCC": "m5", "SIDCC": "m6",
                           "__Secure-3PSID": "m7"}
            modern_cookie = cc.build_cookie_string(modern_vals)
            check("cookie string defaults to proven minimal set",
                  cc.parse_cookie_string(modern_cookie) == {
                      k: modern_vals[k]
                      for k in ("SSID", "SAPISID", "__Secure-1PSID")}
                  and modern_cookie.index("SAPISID=") < modern_cookie.index("__Secure-1PSID="),
                  modern_cookie)

            # Ted live 2026-12-11: the full 13-name stack got HTTP 302,
            # SSID+SAPISID+1PSID worked. Mocked upstream rejects any
            # extra, accepts minimal; import must still connect and
            # store ONLY the minimal set.
            ted_vals = {"SSID": "t1", "SAPISID": "tedsecret1",
                        "__Secure-1PSID": "t3", "__Secure-1PSIDTS": "t4",
                        "__Secure-1PSIDCC": "t5", "__Secure-1PAPISID": "t6",
                        "__Secure-3PSID": "t7", "__Secure-3PSIDTS": "t8",
                        "__Secure-3PSIDCC": "t9", "__Secure-3PAPISID": "t10",
                        "__Host-1PLSID": "t11", "__Host-3PLSID": "t12"}
            ted_stack = "; ".join("%s=%s" % kv for kv in ted_vals.items())
            _sent = []
            def _picky(cookie_str, timeout=15, auth_user=None):
                _sent.append((cookie_str, auth_user))
                names = set(cc.parse_cookie_string(cookie_str))
                if names - set(cc.MINIMAL_COOKIES):
                    return False, "gemini.google.com returned HTTP 302"
                return True, "app page loaded as signed-in"
            cc.validate_cookie_string = _picky
            try:
                status, body = http(port, "POST", "/admin/capture-cookies",
                                    {"cookie": ted_stack, "label": "Ted stack",
                                     "source": "extension"}, headers=admin)
                _stored = next(a for a in gw.load_accounts()
                               if a["id"] == body.get("account_id"))
                check("Ted 13-cookie stack connects on minimal set",
                      status == 201
                      and set(cc.parse_cookie_string(_stored["cookie"]))
                      == {"SSID", "SAPISID", "__Secure-1PSID"}
                      and all("__Host-" not in c and "3P" not in c
                              for c, _a in _sent),
                      (status, body, _sent))
                # /u/5/ same shared cookies = separate account record,
                # validated with that authuser.
                status, body5 = http(port, "POST", "/admin/capture-cookies",
                                     {"cookie": ted_stack, "label": "Second",
                                      "source": "extension",
                                      "auth_user": "5"}, headers=admin)
                check("authuser /u/5/ is separate, validated as 5",
                      status == 201 and body5.get("account_id") != body.get("account_id")
                      and _sent[-1][1] == "5"
                      and next(a for a in gw.load_accounts()
                               if a["id"] == body5["account_id"])["auth_user"] == "5",
                      (status, body5, _sent[-1]))
                # Extended fallback: minimal rejected, 1P extras accepted
                def _needs_extras(cookie_str, timeout=15, auth_user=None):
                    if "__Secure-1PSIDTS" in cookie_str:
                        return True, "app page loaded as signed-in"
                    return False, "gemini.google.com returned HTTP 302"
                cc.validate_cookie_string = _needs_extras
                _v, _d, _chosen = cc.resolve_validated_cookie(ted_stack)
                check("1P extras only as fallback, chosen set stored",
                      _v is True and "__Secure-1PSIDTS" in _chosen
                      and "__Host-" not in _chosen and "3PSID" not in _chosen,
                      (_v, _d, _chosen))
            finally:
                cc.validate_cookie_string = orig_validate
            check("legacy six and modern three unchanged; stack heals",
                  cc.normalise_cookie_string(
                      "SID=a; HSID=b; SSID=c; APISID=d; SAPISID=e; "
                      "__Secure-1PSID=f")
                  == "SID=a; HSID=b; SSID=c; APISID=d; SAPISID=e; "
                     "__Secure-1PSID=f"
                  and cc.heal_cookie_string(ted_stack)
                  == "SSID=t1; SAPISID=tedsecret1; __Secure-1PSID=t3"
                  and cc._redirect_label(
                      "https://accounts.google.com/ServiceLogin?token=SECRET")
                  == "accounts.google.com/ServiceLogin")
            # Stored large stack heals on upstream use
            gw._ctx_set(account={"id": "acc_heal", "cookie": ted_stack,
                                 "auth_user": "5"})
            try:
                _c, _sap = gw.load_cookie()
                check("stored large stack heals; authuser prefix/header",
                      set(cc.parse_cookie_string(_c))
                      == {"SSID", "SAPISID", "__Secure-1PSID"}
                      and gw._account_prefix() == "/u/5"
                      and gw._gemini_headers().get("X-Goog-AuthUser") == "5",
                      _c)
            finally:
                gw._ctx_set(account=None)
            # Do not pollute the plan tests below with unknown accounts.
            for _a in list(gw.load_accounts()):
                if _a.get("label") in ("Ted stack", "Second"):
                    gw.delete_account(_a["id"])
            check("cookie identity falls back to 1PSID hash",
                  cc.cookie_identity("__Secure-1PSID=abc").startswith("__Secure-1PSID:")
                  and "abc" not in cc.cookie_identity("__Secure-1PSID=abc")
                  and cc.cookie_identity("SID=x") is None)
            cc.validate_cookie_string = lambda s, timeout=15: (True, "signed in")
            try:
                status, body = http(port, "POST", "/admin/capture-cookies",
                                    {"cookie": modern_cookie,
                                     "label": "Brave modern",
                                     "source": "extension"}, headers=admin)
                check("modern-only Brave session connects (no SID/HSID/APISID)",
                      status == 201 and body.get("ok") is True
                      and "modernsecret1" not in json.dumps(body), (status, body))
                modern_id = body["account_id"]
                status, body = http(port, "POST", "/admin/capture-cookies",
                                    {"cookie": modern_cookie}, headers=admin)
                check("modern session dedupes",
                      status == 200 and body.get("already_exists") is True
                      and body.get("account_id") == modern_id, body)
                status, body = http(port, "POST", "/admin/capture-cookies",
                                    {"cookie": "SSID=m1; SAPISID=onlysecret"},
                                    headers=admin)
                check("missing core cookie rejected with names, no values",
                      status == 400 and "__Secure-1PSID" in body["error"]["message"]
                      and "onlysecret" not in json.dumps(body), body)
                cc.validate_cookie_string = lambda s, timeout=15: (
                    False, "app page loaded but no signed-in session found")
                status, body = http(
                    port, "POST", "/admin/capture-cookies",
                    {"cookie": cc.build_cookie_string(
                        dict(modern_vals, SAPISID="rejectedsecret"))},
                    headers=admin)
                check("upstream rejection lists cookie NAMES only",
                      status == 422 and "SAPISID" in body["error"]["message"]
                      and "rejectedsecret" not in json.dumps(body), body)
            finally:
                cc.validate_cookie_string = orig_validate
            # capture_all: a modern profile is complete
            _orig_find, _orig_read = cc.find_browser_profiles, cc.read_profile_cookies
            cc.find_browser_profiles = lambda: [{
                "browser": "Brave", "profile": "Default",
                "profile_dir": "/tmp/fake-brave", "cookies_db": "/tmp/x",
                "local_state": "/tmp/y"}]
            cc.read_profile_cookies = lambda profile: (dict(modern_vals), [])
            try:
                captured = cc.capture_all(validate=False)
            finally:
                cc.find_browser_profiles, cc.read_profile_cookies = _orig_find, _orig_read
            check("capture_all treats a modern profile as complete",
                  captured[0]["missing"] == [] and captured[0]["cookie"]
                  and "__Secure-1PSIDTS" in captured[0]["found"], captured)

            # Free-plan behaviour (manual override on the modern account)
            status, body = http(port, "PATCH",
                                "/admin/accounts/%s/plan" % modern_id,
                                {"plan_override": "free"}, headers=admin)
            check("manual plan override + account plan fields",
                  status == 200 and body["plan"] == "free"
                  and body["plan_source"] == "manual"
                  and body["capabilities"]["max_images"] == 4
                  and body["capabilities"]["video"] is False
                  and body["capability_blocks"] == {}, body)
            status, body = http(port, "PATCH",
                                "/admin/accounts/%s/plan" % modern_id,
                                {"plan_override": "platinum"}, headers=admin)
            check("bad plan override is a 400", status == 400, status)
            status, body = http(port, "GET", "/v1/models", headers=admin)
            by_id = {m["id"]: m for m in body["data"]}
            check("free account: NB3 available, Pro/Omni locked with reason",
                  by_id["nano-banana-3"]["available"] is True
                  and by_id["nano-banana-pro"]["available"] is False
                  and "Google AI Pro" in by_id["nano-banana-pro"]["lock_reason"]
                  and by_id["gemini-omni-1.2-flash"]["available"] is False
                  and by_id["gemini-3-pro"]["available"] is True,  # chat never hard-gated
                  by_id["nano-banana-pro"]["lock_reason"])
            status, body = http(port, "GET", "/v1/plan", headers=admin)
            check("/v1/plan free limits",
                  body["best_plan"] == "free" and body["limits"]["video"] is False
                  and body["limits"]["image_resolutions"] == ["1K"], body)

            upstream_replies.append(media_raw(
                "Here are your pandas! http://googleusercontent.com/image_generation_content/0",
                extra=json.dumps({"x": [
                    IMG1 + "=s256", IMG1 + "=s2048", IMG2,
                    "https://lh3.googleusercontent.com/a/avatar123",
                    "https://example.com/stock.jpg"]})))
            status, body = http(port, "POST", "/v1/images/generations",
                                {"prompt": "red pandas", "n": 2,
                                 "aspect_ratio": "16:9"}, headers=admin)
            check("image generation: dedup, full-size wins, text kept",
                  status == 200 and body["model"] == "nano-banana-3"
                  and [d["url"] for d in body["data"]] == [IMG1 + "=s2048", IMG2]
                  and body["text"].startswith("Here are your pandas")
                  and "image_generation_content" not in body["text"],
                  (status, body))
            check("tool-mode prompt is clean; options ride in slots",
                  upstream_calls[-1]["prompt"] == "red pandas"
                  and upstream_calls[-1]["media_request"]["kind"] == "image"
                  and upstream_calls[-1]["media_request"]["aspect_ratio"]
                      == "16:9"
                  and upstream_calls[-1]["media_request"]["n"] == 2)
            upstream_replies.append(media_raw("one", extra=IMG1))
            status, body = http(port, "POST", "/v1/images/generations",
                                {"prompt": "x", "n": 4, "size": "1792x1024"},
                                headers=admin)
            check("fewer images than n returned honestly with a note",
                  status == 200 and len(body["data"]) == 1
                  and "1 image(s) of the 4" in body.get("note", "")
                  and upstream_calls[-1]["media_request"]["aspect_ratio"]
                      == "16:9"
                  and body.get("partial_error"), body)
            gw._download_generated_media = lambda url, max_bytes=None: \
                (b"\x89PNG\r\n\x1a\nfake", "image/png")
            upstream_replies.append(media_raw("done", extra=IMG1))
            status, body = http(port, "POST", "/v1/images/generations",
                                {"prompt": "x", "response_format": "b64_json"},
                                headers=admin)
            gw._download_generated_media = orig_download
            check("b64_json via mocked Google download",
                  status == 200 and body["data"][0]["b64_json"]
                  == base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode(), body)
            for bad in ("https://evil.example/x.png",
                        "https://127.0.0.1/x.png",
                        "http://lh3.googleusercontent.com/gg-dl/x",
                        "https://googleusercontent.com.evil.example/x"):
                try:
                    orig_download(bad)
                    check("media download allowlist rejects %s" % bad, False)
                except ValueError:
                    check("media download allowlist rejects %s" % bad, True)
            inline = gw._extract_generated_media(
                media_raw("hi", extra="data:image/png;base64," + "QUJD" * 40),
                "image")
            check("inline base64 media extracted", len(inline["inline"]) == 1)
            png_url = "data:image/png;base64," + base64.b64encode(
                b"\x89PNG\r\n\x1a\ninput").decode()
            upstream_replies.append(media_raw("edited", extra=IMG2))
            status, body = http(port, "POST", "/v1/images/edits",
                                {"prompt": "make it sunset", "image": png_url},
                                headers=admin)
            check("image edit JSON uploads the input and returns media",
                  status == 200 and body["data"][0]["url"] == IMG2
                  and upstream_calls[-1]["refs"]
                  and "Edit the attached" in upstream_calls[-1]["prompt"],
                  (status, body))
            boundary = "gw2atestboundary"
            mp = b""
            for field, value in (("prompt", "add a hat"), ("n", "1"),
                                 ("aspect_ratio", "1:1")):
                mp += ("--%s\r\nContent-Disposition: form-data; name=\"%s\""
                       "\r\n\r\n%s\r\n" % (boundary, field, value)).encode()
            mp += ("--%s\r\nContent-Disposition: form-data; name=\"image\"; "
                   "filename=\"in.png\"\r\nContent-Type: image/png\r\n\r\n"
                   % boundary).encode() + b"\x89PNG\r\n\x1a\nmultipart" + \
                ("\r\n--%s--\r\n" % boundary).encode()
            upstream_replies.append(media_raw("hatted", extra=IMG1))
            status, _h, data = raw_req(
                "POST", "/v1/images/edits",
                headers={"Authorization": "Bearer sk-test",
                         "Content-Type": "multipart/form-data; boundary=%s"
                                         % boundary},
                body=mp)
            check("image edit multipart/form-data",
                  status == 200
                  and json.loads(data)["data"][0]["url"] == IMG1
                  and upstream_calls[-1]["refs"], (status, data[:200]))
            upstream_replies.append(media_raw("I can't generate that image."))
            status, body = http(port, "POST", "/v1/images/generations",
                                {"prompt": "x"}, headers=admin)
            check("text-only upstream is a clear 502, never fake media",
                  status == 502 and body["error"]["code"] == "upstream_no_media"
                  and "can't generate" in body["error"]["message"], body)
            for payload, path, label, needle in (
                    ({"prompt": "x", "n": 10}, "/v1/images/generations",
                     "free n=10 plan_limit", "4 images"),
                    ({"prompt": "x", "resolution": "2K"},
                     "/v1/images/generations", "free 2K plan_limit", "Google AI Pro"),
                    ({"prompt": "x", "model": "nano-banana-pro"},
                     "/v1/images/generations", "free NB Pro plan_limit", "Nano Banana Pro"),
                    ({"prompt": "x"}, "/v1/videos/generations",
                     "free Omni plan_limit", "Google AI Pro"),
                    ({"prompt": "x", "auto_fallback": True},
                     "/v1/videos/generations",
                     "no video fallback exists on free", "Google AI Pro")):
                status, body = http(port, "POST", path, payload, headers=admin)
                check(label, status == 403
                      and body["error"]["code"] == "plan_limit"
                      and needle in body["error"]["message"], (status, body))
            upstream_replies.append(media_raw("fallback ok", extra=IMG1))
            status, body = http(port, "POST", "/v1/images/generations",
                                {"prompt": "x", "model": "nano-banana-pro",
                                 "n": 10, "resolution": "2K",
                                 "auto_fallback": True}, headers=admin)
            check("auto_fallback substitutes + clamps, always reported",
                  status == 200 and body["model"] == "nano-banana-3"
                  and body["fallback"]["requested_model"] == "nano-banana-pro"
                  and body["fallback"]["clamped"]["n"]["used"] == 4
                  and body["fallback"]["clamped"]["resolution"]["used"] == "1K",
                  (status, body))

            # Per-key allowlist applies to media models too
            _s, media_key = http(port, "POST", "/admin/keys",
                                 {"name": "chat-only",
                                  "allowed_models": ["gemini-4-neon"]},
                                 headers=admin)
            status, body = http(
                port, "POST", "/v1/images/generations", {"prompt": "x"},
                headers={"Authorization": "Bearer " + media_key["key"]})
            check("key allowlist blocks media model with 403",
                  status == 403
                  and body["error"]["code"] == "model_not_allowed", body)

            # Pro account: routing prefers the lowest sufficient plan
            pro = gw.add_account("pro acc", cookie=cc.build_cookie_string(
                dict(modern_vals, SAPISID="prosecret9")))
            http(port, "PATCH", "/admin/accounts/%s/plan" % pro["id"],
                 {"plan_override": "pro"}, headers=admin)
            upstream_replies.append(media_raw("small", extra=IMG1))
            http(port, "POST", "/v1/images/generations", {"prompt": "x"},
                 headers=admin)
            check("lowest sufficient plan: free runs a plain image",
                  upstream_calls[-1]["account_id"] == modern_id,
                  upstream_calls[-1]["account_id"])
            upstream_replies.append(media_raw("big", extra=IMG1))
            http(port, "POST", "/v1/images/generations",
                 {"prompt": "x", "n": 10, "resolution": "2K"}, headers=admin)
            check("pro account runs n=10 2K",
                  upstream_calls[-1]["account_id"] == pro["id"])
            upstream_replies.append(media_raw("pro image", extra=IMG2))
            status, body = http(port, "POST", "/v1/images/generations",
                                {"prompt": "x", "model": "nano-banana-pro"},
                                headers=admin)
            pro_now = next(a for a in gw.load_accounts() if a["id"] == pro["id"])
            check("NB Pro success confirms the capability",
                  status == 200
                  and "nano_banana_pro" in pro_now["capabilities_confirmed"],
                  pro_now.get("capabilities_confirmed"))
            status, body = http(port, "GET", "/admin/status", headers=admin)
            check("admin status plans + best_plan",
                  body["plans"]["free"] == 1 and body["plans"]["pro"] == 1
                  and body["best_plan"] == "pro"
                  and body["models"]["image"] == 7, body)

            # Video jobs: lifecycle, alias, wait, failure, pending
            upstream_replies.append(media_raw(
                "Your video is ready",
                extra=json.dumps({"thumb": "https://lh3.googleusercontent.com/gg/thumb",
                                  "v": VID.replace("=", "\\u003d").replace("&", "\\u0026")})))
            status, job = http(port, "POST", "/v1/videos/generations",
                               {"prompt": "waves at dawn", "duration": 8,
                                "aspect_ratio": "16:9"}, headers=admin)
            check("video job created 202",
                  status == 202 and job["id"].startswith("vid_")
                  and job["status"] in ("queued", "running", "succeeded"),
                  (status, job))
            for _ in range(60):
                _s, job = http(port, "GET", "/v1/videos/" + job["id"],
                               headers=admin)
                if job["status"] in ("succeeded", "failed"):
                    break
                time.sleep(0.1)
            check("video job succeeds with the download URL, not the thumbnail",
                  job["status"] == "succeeded"
                  and job["data"] == [{"url": VID}]
                  and job["error"] is None, job)
            check("video lease released after the upstream call",
                  gw._account_active == {}, gw._account_active)
            jobs_text = open(gw._video_jobs_path(), encoding="utf-8").read()
            check("job store has no cookies or keys",
                  "prosecret9" not in jobs_text
                  and "modernsecret1" not in jobs_text
                  and "sk-test" not in jobs_text)
            status, _b = http(port, "GET", "/v1/videos/vid_nope", headers=admin)
            check("unknown video job 404", status == 404, status)
            upstream_replies.append(media_raw("ready", extra=VID))
            status, job = http(port, "POST", "/v1/videos",
                               {"prompt": "x", "wait": True}, headers=admin)
            check("POST /v1/videos alias + wait:true",
                  status == 200 and job["status"] == "succeeded", job)
            status, body = http(port, "POST", "/v1/videos/generations",
                                {"prompt": "x", "duration": 15}, headers=admin)
            check("15s on Pro is a plan_limit naming Ultra",
                  status == 403 and "Ultra" in body["error"]["message"], body)
            upstream_replies.append(media_raw("clamped", extra=VID))
            status, job = http(port, "POST", "/v1/videos/generations",
                               {"prompt": "x", "duration": 15,
                                "auto_fallback": True, "wait": True},
                               headers=admin)
            check("video auto_fallback clamps 15s -> 10s, reported",
                  status == 200 and job["status"] == "succeeded"
                  and job["fallback"]["clamped"]["duration"] == {
                      "requested": 15, "used": 10}, job)
            upstream_replies.append(media_raw("No video for you today."))
            status, job = http(port, "POST", "/v1/videos/generations",
                               {"prompt": "x", "wait": True}, headers=admin)
            check("text-only video job fails cleanly",
                  job["status"] == "failed"
                  and job["error"]["code"] == "upstream_no_media", job)
            upstream_replies.append(media_raw(
                "I'm generating your video. This could take a few minutes, "
                "so check back to see when your video is ready."))
            status, job = http(port, "POST", "/v1/videos/generations",
                               {"prompt": "x", "wait": True}, headers=admin)
            check("async pending video reported honestly",
                  job["status"] == "failed"
                  and job["error"]["code"] == "upstream_pending"
                  and "gemini.google.com" in job["error"]["message"], job)

            # Learned paywall: Veo blocked, then Renew clears + detects
            upstream_replies.append(media_raw(
                "Veo is only available with a Google AI Pro subscription. "
                "Upgrade to Google AI Pro to continue."))
            status, job = http(port, "POST", "/v1/videos/generations",
                               {"prompt": "x", "model": "veo-3.1",
                                "wait": True}, headers=admin)
            pro_now = next(a for a in gw.load_accounts() if a["id"] == pro["id"])
            check("clear paywall learned as a capability block",
                  job["error"]["code"] == "upstream_paywall"
                  and "veo_video" in pro_now["capability_blocks"], job)
            status, body = http(port, "POST", "/v1/videos/generations",
                                {"prompt": "x", "model": "veo-3.1"},
                                headers=admin)
            check("blocked capability refused locally with the reason",
                  status == 403
                  and body["error"]["code"] == "capability_blocked", body)
            cc.validate_cookie_string = lambda s, timeout=15: (True, "signed in")
            _orig_fetch_page = gw._fetch_account_app_page
            gw._fetch_account_app_page = lambda account, timeout=15: \
                '{"SNlM0e":"t","currentPlan":"GOOGLE_AI_PRO"} Upgrade to Ultra!'
            try:
                status, body = http(
                    port, "POST", "/admin/accounts/%s/renew" % pro["id"], {},
                    headers=admin)
            finally:
                cc.validate_cookie_string = orig_validate
                gw._fetch_account_app_page = _orig_fetch_page
            check("renew clears blocks and re-detects the plan",
                  status == 200 and body["capability_blocks"] == {}
                  and body["plan_detected"] == "pro"
                  and body["plan_checked_at"], body)
            status, body = http(port, "PATCH",
                                "/admin/accounts/%s/plan" % pro["id"],
                                {"plan_override": "free"}, headers=admin)
            check("manual override wins over detected pro",
                  body["plan"] == "free" and body["plan_source"] == "manual"
                  and body["plan_detected"] == "pro", body)
            status, body = http(port, "PATCH",
                                "/admin/accounts/%s/plan" % pro["id"],
                                {"plan_override": "auto"}, headers=admin)
            check("auto returns to the detected plan",
                  body["plan"] == "pro" and body["plan_source"] == "detected",
                  body)
            # Restart recovery
            gw._save_video_job({"id": "vid_restart", "status": "running",
                                "model": "gemini-omni-1.2-flash",
                                "prompt": "x", "created_at": int(time.time()),
                                "updated_at": int(time.time()), "data": [],
                                "text": "", "error": None, "fallback": None})
            gw._recover_video_jobs()
            recovered = gw._get_video_job("vid_restart")
            check("interrupted job fails clearly on restart, never re-runs",
                  recovered["status"] == "failed"
                  and recovered["error"]["code"] == "server_restarted",
                  recovered)
            status, spec = http(port, "GET", "/openapi.json")
            check("OpenAPI has media + plan paths and schemas",
                  all(p in spec["paths"] for p in (
                      "/v1/images/generations", "/v1/images/edits",
                      "/v1/videos/generations", "/v1/videos/{id}",
                      "/v1/plan", "/admin/accounts/{id}/plan"))
                  and "VideoJob" in spec["components"]["schemas"])
            status, diag = http(port, "GET",
                                "/admin/diagnostics?network=false",
                                headers=admin)
            check("diagnostics model kinds + plans",
                  diag["models"]["by_kind"]["image"] == 7
                  and diag["plans"]["best_plan"] == "pro", diag.get("plans"))

            # Unknown plan: attempts allowed, never locked on a guess
            gw.CONFIG["data_dir"] = tempfile.mkdtemp(prefix="gw2a-unknown-")
            unknown = gw.add_account("unknown acc",
                                     cookie=cc.build_cookie_string(
                                         dict(modern_vals,
                                              SAPISID="unknownsecret")))
            status, body = http(port, "GET", "/v1/models", headers=admin)
            by_id = {m["id"]: m for m in body["data"]}
            check("unknown plan models are null-available, not locked",
                  by_id["gemini-omni-1.2-flash"]["available"] is None
                  and by_id["nano-banana-pro"]["lock_reason"] is None)
            gw.CONFIG["plan_try_unknown"] = False
            status, body = http(port, "POST", "/v1/videos/generations",
                                {"prompt": "x"}, headers=admin)
            gw.CONFIG["plan_try_unknown"] = True
            check("plan_try_unknown=false refuses with the override hint",
                  status == 403
                  and "dashboard (Accounts -> Plan)" in body["error"]["message"],
                  body)
            upstream_replies.append(media_raw("unknown but works", extra=VID))
            status, job = http(port, "POST", "/v1/videos/generations",
                               {"prompt": "x", "wait": True}, headers=admin)
            check("unknown plan may attempt Omni; success is learned",
                  job["status"] == "succeeded"
                  and "omni_video" in next(
                      a for a in gw.load_accounts()
                      if a["id"] == unknown["id"])["capabilities_confirmed"],
                  job)
            # Bulk + manual modern cookies
            status, body = http(
                port, "POST", "/admin/accounts/import",
                {"text": "Bulk modern | %s\nSSID=x; SAPISID=bulksecretx\n"
                         % cc.build_cookie_string(
                             dict(modern_vals, SAPISID="bulkmodern1"))},
                headers=admin)
            check("bulk import accepts modern, rejects missing core by name",
                  status == 201 and len(body["created"]) == 1
                  and len(body["errors"]) == 1
                  and "__Secure-1PSID" in body["errors"][0]["error"]
                  and "bulksecretx" not in json.dumps(body), body)
            status, body = http(
                port, "POST", "/admin/accounts",
                {"label": "Manual modern",
                 "cookie": cc.build_cookie_string(
                     dict(modern_vals, SAPISID="manualmodern1"))},
                headers=admin)
            check("manual add accepts a modern session",
                  status == 201 and body["plan"] == "unknown", (status, body))
            status, body = http(port, "POST", "/admin/accounts",
                                {"label": "bad", "cookie": "SID=a; HSID=b"},
                                headers=admin)
            check("manual add rejects missing core clearly",
                  status == 400
                  and "__Secure-1PSID" in body["error"]["message"], body)

            # 21. Native tool mode, punt fix, video polling, one-browser
            # multi-account, Flow backend honesty. Fresh pool: default
            # Free + /u/5/ Pro sharing ONE cookie stack (Ted's Brave).
            gw.CONFIG["data_dir"] = tempfile.mkdtemp(prefix="gw2a-tool-")
            gw.CONFIG["plan_detection_enabled"] = False
            gw.CONFIG["video_poll_interval_sec"] = 0
            gw._account_active.clear()
            import urllib.parse as _up

            def _decode_payload(body):
                return json.loads(json.loads(
                    dict(_up.parse_qsl(body))["f.req"])[1])

            _img = _decode_payload(gw._build_payload(
                "a cat", 1, 4, media_request=gw._media_tool_request(
                    "image", {"aspect_ratio": "16:9", "n": 1})))
            check("image tool slots exact (49/55/message[9][6]/turn)",
                  _img[49] == 14 and _img[55] == [[63, 65]]
                  and _img[0][9][6] == [None, [None, "16:9", 2, 1]]
                  and _img[17] == [[0]] and _img[0][0] == "a cat", _img[55])
            check("image aspect option ids 59-63",
                  all(_decode_payload(gw._build_payload(
                          "x", 1, 4, media_request=gw._media_tool_request(
                              "image", {"aspect_ratio": a})))[55]
                      == [[i, 65]]
                      for a, i in (("9:16", 59), ("3:4", 60), ("1:1", 61),
                                   ("4:3", 62), ("16:9", 63))))
            gw.CONFIG["temporary_chats"] = True
            try:
                _vid = _decode_payload(gw._build_payload(
                    "waves", 1, 4, media_request=gw._media_tool_request(
                        "video", {"aspect_ratio": "9:16", "duration": 3})))
                _land = _decode_payload(gw._build_payload(
                    "waves", 1, 4, media_request=gw._media_tool_request(
                        "video", {"aspect_ratio": "1:1", "duration": 8})))
                _chat = _decode_payload(gw._build_payload("hi", 1, 4))
            finally:
                gw.CONFIG["temporary_chats"] = False
            check("video portrait slots + saved despite temporary_chats",
                  _vid[49] == 11 and _vid[55] == [[17]] and _vid[54] == []
                  and _vid[0][9][6] == [[None, None, None, 2]]
                  and _vid[41] == [2] and _vid[45] is None
                  and _vid[17] == [[0]], _vid[55])
            check("video 1:1 runs landscape tool (enum 1); chat untouched",
                  _land[55] == [[16]]
                  and _land[0][9][6] == [[None, None, None, 1]]
                  and _chat[49] is None and _chat[55] is None
                  and _chat[17] == [[4]] and _chat[41] == [1])
            _edit = _decode_payload(gw._build_payload(
                "edit it", 1, 4, file_refs=["/ref/1"],
                media_request=gw._media_tool_request(
                    "image", {"aspect_ratio": "1:1"})))
            check("image edit keeps upload refs + tool slots",
                  _edit[0][3] == [[None, None, "/ref/1"]]
                  and _edit[49] == 14 and _edit[55] == [[61, 65]])
            check("transparent wording + clean prompts + placeholder strip",
                  "real alpha channel" in gw._image_generation_prompt(
                      "nano-banana-3", gw.MODELS["nano-banana-3"],
                      {"prompt": "a sticker", "n": 1,
                       "transparent_background": True})
                  and "Requirements" not in gw._video_generation_prompt(
                      "gemini-omni-1.2-flash", {},
                      {"prompt": "waves", "duration": 3,
                       "aspect_ratio": "1:1", "resolution": "720p",
                       "audio": True})
                  and "Square 1:1" in gw._video_generation_prompt(
                      "x", {}, {"prompt": "w", "duration": 3,
                                "aspect_ratio": "1:1", "audio": True})
                  and gw._clean_text("Done _1132 <StyleElicitation />")
                  == "Done")

            _shared = cc.build_cookie_string(
                {"SSID": "s1", "SAPISID": "sharedsecret1",
                 "__Secure-1PSID": "p1"})
            _s, _main = http(port, "POST", "/admin/capture-cookies",
                             {"cookie": _shared, "label": "Main",
                              "source": "extension", "validate": False},
                             headers=admin)
            _s, _five = http(port, "POST", "/admin/capture-cookies",
                             {"cookie": _shared, "label": "Account 5",
                              "source": "extension", "validate": False,
                              "auth_user": "5"}, headers=admin)
            gw._update_account(_main["account_id"], plan_override="free")
            gw._update_account(_five["account_id"], plan_override="pro")
            check("same cookies, two accounts, two plans",
                  _main["account_id"] != _five["account_id"]
                  and len(gw.load_accounts()) == 2
                  and _five["auth_user"] == "5", (_main, _five))

            # Referer + authuser through the real _media_upstream seam
            _posted = []
            _orig_post = gw._post_stream
            class _Resp:
                def read(self):
                    return media_raw("ok", extra=IMG1).encode()
            gw._post_stream = lambda body, timeout, referer_path="/app": (
                _posted.append((body, referer_path)), _Resp())[1]
            gw._ctx_set(account=next(a for a in gw.load_accounts()
                                     if a["id"] == _five["account_id"]))
            try:
                orig_media_upstream(
                    "waves", gw.MODELS["gemini-omni-1.2-flash"],
                    media_request=gw._media_tool_request(
                        "video", {"aspect_ratio": "9:16"}))
                _headers = gw._gemini_headers(referer_path="/videos")
                check("video Referer /u/5/videos + authuser header + slots",
                      _posted[-1][1] == "/videos"
                      and _headers["Referer"].endswith("/u/5/videos")
                      and _headers["X-Goog-AuthUser"] == "5"
                      and _decode_payload(_posted[-1][0])[49] == 11,
                      _headers.get("Referer"))
                check("stream URL carries /u/5/",
                      "/u/5/_/BardChatUi/" in gw._stream_url())
            finally:
                gw._post_stream = _orig_post
                gw._ctx_set(account=None)

            # Ted's exact live punt: Pro account, never a block
            _punt = ("To create videos, [upgrade to a Google AI plan]"
                     "(https://one.google.com/ai?utm_source=gemini"
                     "&utm_campaign=gemini_upsell_video_punt).")
            upstream_replies.append(media_raw(_punt))
            status, job = http(port, "POST", "/v1/videos/generations",
                               {"prompt": "waves", "duration": 3,
                                "aspect_ratio": "9:16",
                                "resolution": "720p", "wait": True},
                               headers=admin)
            _five_now = next(a for a in gw.load_accounts()
                             if a["id"] == _five["account_id"])
            check("live punt = upstream_punt, Pro /u/5/ picked, no block",
                  job["status"] == "failed"
                  and job["error"]["code"] == "upstream_punt"
                  and "NOT a verdict" in job["error"]["message"]
                  and upstream_calls[-1]["account_id"] == _five["account_id"]
                  and not _five_now.get("capability_blocks"), job)
            check("old punt blocks heal; real paywall blocks stay",
                  gw._account_blocks({"capability_blocks": {
                      "omni_video": {"at": int(time.time()),
                                     "reason": _punt},
                      "veo_video": {"at": int(time.time()),
                                    "reason": "only available with Pro"}}})
                  .keys() == {"veo_video"})

            # Video polling: submit once, hNvQHb pending -> done
            def media_raw_conv(text, conv="c_0123456789abcdef"):
                inner = ["p" * 200, [conv, "r_0123456789abcdef"], None,
                         None, [["rc_1", [text]]]]
                return ")]}'\n" + json.dumps(
                    [["wrb.fr", None, json.dumps(inner)]]) + "\n"
            check("conversation id structured + regex fallback",
                  gw._conversation_id_from_raw(media_raw_conv("x"))
                  == "c_0123456789abcdef"
                  and gw._conversation_id_from_raw('zz "c_fedcba9876543210"')
                  == "c_fedcba9876543210"
                  and gw._conversation_id_from_raw("nothing") is None)
            _poll_bodies = ["still rendering, no card yet",
                            'batchexecute junk "'
                            + VID.replace("=", "\\u003d").replace(
                                "&", "\\u0026") + '" thumb '
                            "https://lh3.googleusercontent.com/gg/thumb"]
            _poll_calls = []
            _orig_read_conv = gw._read_conversation_raw
            gw._read_conversation_raw = lambda cid, timeout=30: (
                _poll_calls.append(cid), _poll_bodies.pop(0))[1]
            _calls_before = len(upstream_calls)
            try:
                upstream_replies.append(media_raw_conv(
                    "I'm generating your video. Check back soon."))
                status, job = http(port, "POST", "/v1/videos/generations",
                                   {"prompt": "waves", "wait": True},
                                   headers=admin)
            finally:
                gw._read_conversation_raw = _orig_read_conv
            check("video submitted ONCE, polled pending->done, MP4 wins",
                  job["status"] == "succeeded"
                  and job["data"] == [{"url": VID}]
                  and len(upstream_calls) == _calls_before + 1
                  and _poll_calls == ["c_0123456789abcdef"] * 2, job)
            gw._read_conversation_raw = lambda cid, timeout=30: "pending"
            try:
                _found, _polls, _err = gw._poll_video_conversation(
                    "c_0123456789abcdef", 0, interval=0)
            finally:
                gw._read_conversation_raw = _orig_read_conv
            check("poll timeout is bounded, no resubmit seam touched",
                  _found is None and _polls == 1)

            # hNvQHb request shape, auth-user aware (no network)
            _orig_tokens, _orig_opener = gw._page_tokens, gw._opener
            _requests = []
            class _FakeOpener:
                def __init__(self, body=b"ok", headers=None):
                    self.body, self.headers = body, headers or {}
                def open(self, req, timeout=None):
                    _requests.append(req)
                    outer = self
                    class _R:
                        headers = outer.headers
                        def read(self, n=-1):
                            body, outer.body = outer.body, b""
                            return body
                        def __enter__(self):
                            return self
                        def __exit__(self, *a):
                            return False
                    return _R()
            gw._page_tokens = lambda force=False: {
                "at": "ATTOKEN", "f_sid": "SID123", "bl": "boq_test_1"}
            gw._opener = lambda extra_handlers=None: _FakeOpener(b"history")
            gw._ctx_set(account=next(a for a in gw.load_accounts()
                                     if a["id"] == _five["account_id"]))
            try:
                gw._read_conversation_raw("c_0123456789abcdef")
                _req = _requests[-1]
                _form = dict(_up.parse_qsl(_req.data.decode()))
                _args = json.loads(json.loads(_form["f.req"])[0][0][1])
                check("hNvQHb /u/5/ batchexecute, captured args, tokens",
                      "/u/5/_/BardChatUi/data/batchexecute?" in _req.full_url
                      and "rpcids=hNvQHb" in _req.full_url
                      and "f.sid=SID123" in _req.full_url
                      and "bl=boq_test_1" in _req.full_url
                      and _args == ["c_0123456789abcdef", 10, None, 1,
                                    [1], [4], None, 1]
                      and _form["at"] == "ATTOKEN"
                      and _req.headers.get("X-goog-authuser") == "5"
                      and _req.headers.get("X-same-domain") == "1",
                      _req.full_url)
                # Session-bound video download: cookies + authuser
                _orig_assert = gw._assert_public_url
                gw._assert_public_url = lambda url: url
                gw._opener = lambda extra_handlers=None: _FakeOpener(
                    b"\x00\x00\x00\x18ftypmp42", {"Content-Type": "video/mp4"})
                try:
                    _data, _mime = orig_download(VID)
                finally:
                    gw._assert_public_url = _orig_assert
                check("video download carries session + authuser=5",
                      "authuser=5" in _requests[-1].full_url
                      and "SAPISID=sharedsecret1"
                      in _requests[-1].headers.get("Cookie", "")
                      and _requests[-1].headers.get("X-goog-authuser")
                      == "5", _requests[-1].full_url)
                # Upload legs carry the auth user too
                _uploads = [_FakeOpener(b"", {"X-Goog-Upload-URL":
                                              "https://up.example/x"}),
                            _FakeOpener(b"/ref/9")]
                gw._opener = lambda extra_handlers=None: _uploads.pop(0)
                _ref = orig_upload_media(b"\x89PNG\r\n\x1a\nx",
                                         mime_type="image/png")
                check("upload start+finalize carry X-Goog-AuthUser 5",
                      _ref == "/ref/9" and all(
                          r.headers.get("X-goog-authuser") == "5"
                          for r in _requests[-2:]))
            finally:
                gw._page_tokens, gw._opener = _orig_tokens, _orig_opener
                gw._ctx_set(account=None)

            # Page tokens cached per account+authuser, not one slot
            gw._page_tokens_cache.clear()
            _fetches = []
            def _token_opener(extra_handlers=None):
                class _O:
                    def open(self, req, timeout=None):
                        _fetches.append(req.full_url)
                        who = "five" if "/u/5/" in req.full_url else "main"
                        html = ('{"SNlM0e":"at-%s","FdrFJe":"sid-%s",'
                                '"cfb2h":"boq_x","qKIAYe":"push",'
                                '"Ylro7b":"pctx"}' % (who, who)).encode()
                        class _R:
                            def read(self):
                                return html
                        return _R()
                return _O()
            gw._opener = _token_opener
            try:
                _seen = []
                for _acc in (_main, _five, _main):
                    gw._ctx_set(account=next(
                        a for a in gw.load_accounts()
                        if a["id"] == _acc["account_id"]))
                    _seen.append(gw._page_tokens()["at"])
                check("page tokens per authuser; cache does not evict",
                      _seen == ["at-main", "at-five", "at-main"]
                      and len(_fetches) == 2, (_seen, _fetches))
            finally:
                gw._opener = _orig_opener
                gw._ctx_set(account=None)
                gw._page_tokens_cache.clear()

            # Sequential n, 1053, Flow honesty
            for _u in (IMG1, IMG2, IMG1 + "third"):
                upstream_replies.append(media_raw("one", extra=_u))
            _calls_before = len(upstream_calls)
            status, body = http(port, "POST", "/v1/images/generations",
                                {"prompt": "cats", "n": 3}, headers=admin)
            check("n=3 is 3 sequential tool requests, 3 images",
                  status == 200 and len(body["data"]) == 3
                  and len(upstream_calls) == _calls_before + 3, body)
            upstream_replies.append("BardErrorInfo [1053]")
            status, job = http(port, "POST", "/v1/videos/generations",
                               {"prompt": "x", "wait": True}, headers=admin)
            check("1053 = clear protocol error + capture helper, no block",
                  job["error"]["code"] == "upstream_protocol_error"
                  and "capture_protocol.py" in job["error"]["message"]
                  and not next(a for a in gw.load_accounts()
                               if a["id"] == _five["account_id"])
                      .get("capability_blocks"), job)
            status, body = http(port, "GET", "/v1/backends", headers=admin)
            check("/v1/backends: gemini default, flow designed-not-connected",
                  body["default"] == "gemini"
                  and body["backends"]["flow"]["connected"] is False
                  and body["backends"]["flow"]["models"]["veo-3.1"]
                      == "Veo 3.1 Quality"
                  and "credits" in body["backends"]["flow"]["notes"], body)
            status, body = http(port, "GET", "/v1/models/veo-3.1",
                                headers=admin)
            check("model backend fields; Veo still gemini-default",
                  body["backend"] == "gemini"
                  and body["backends"] == ["gemini", "flow"]
                  and body["flow_model"] == "Veo 3.1 Quality", body)
            status, body = http(port, "POST", "/v1/videos/generations",
                                {"prompt": "x", "model": "veo-3.1",
                                 "backend": "flow"}, headers=admin)
            check("backend=flow is a clear 503, never fake media",
                  status == 503
                  and body["error"]["code"] == "flow_not_connected"
                  and "reCAPTCHA" in body["error"]["message"], body)
            status, body = http(port, "POST", "/v1/images/generations",
                                {"prompt": "x", "backend": "nope"},
                                headers=admin)
            check("unknown backend 400", status == 400, body)
            upstream_replies.append(media_raw("veo via gemini", extra=VID))
            status, job = http(port, "POST", "/v1/videos/generations",
                               {"prompt": "x", "model": "veo-3.1",
                                "wait": True}, headers=admin)
            check("Veo id still works on default Gemini backend",
                  job["status"] == "succeeded", job)

            # Cookie refresh healing across the shared profile
            _rotated = cc.build_cookie_string(
                {"SSID": "s2-new", "SAPISID": "sharedsecret1",
                 "__Secure-1PSID": "p2-new"})
            status, body = http(port, "POST", "/admin/capture-cookies",
                                {"cookie": _rotated, "label": "Account 5",
                                 "source": "extension", "validate": False,
                                 "auth_user": "5"}, headers=admin)
            _cookies = {a["id"]: a["cookie"] for a in gw.load_accounts()}
            check("re-import /u/5/ refreshes shared cookies for main too",
                  body["refreshed"] is True
                  and body["shared_accounts_refreshed"] == 1
                  and "s2-new" in _cookies[_main["account_id"]]
                  and "s2-new" in _cookies[_five["account_id"]], body)
            status, dash = http(port, "GET", "/dashboard")
            check("dashboard same-browser guide + /u/0../u/9/ + Auth user",
                  "sameBrowserGuide" in dash
                  and "Add another account from the same browser" in dash
                  and "gemini.google.com/u/0/app" in dash
                  and "gemini.google.com/u/9/app" in dash
                  and "Auth user " in dash)
            gw.CONFIG["plan_detection_enabled"] = True
        finally:
            gw._media_upstream = orig_media_upstream
            gw._download_generated_media = orig_download
            gw.upload_media = orig_upload_media

        gw.CONFIG["api_keys"] = []
    finally:
        server.shutdown()
        server.server_close()

    failed = PASS.count(False)
    print("\n%d checks, %d failed" % (len(PASS), failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
