#!/usr/bin/env python3
"""Tests for the Windows tools / clients layer (not the server).

Covers gemweb2api_cli.py, mcp_server.py, the .bat scripts, examples/
and the skills/ presets, against a mocked gateway on a loopback port.
No live Gemini, no running server, no real keys: the only credentials
here are obvious fakes ("test-api-key") the mock itself checks for.

    python test_tools.py            (Windows: python or py -3)
    python -m unittest test_tools -v

Stdlib only, Python 3.8+. The JavaScript syntax check skips itself
when node is not installed.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gemweb2api_cli as cli  # noqa: E402
import mcp_server as mcp      # noqa: E402

API_KEY = "test-api-key"
ADMIN_KEY = "test-admin-key"


# ---------------------------------------------------------------------------
# Mock gateway
# ---------------------------------------------------------------------------

class MockGateway(BaseHTTPRequestHandler):
    """Just enough of the gateway contract to test the clients.

    Class flags let a test pretend to be an older build (no skill or
    diagnostics endpoints). Requests are recorded for assertions."""

    skills_enabled = True
    diagnostics_enabled = True
    requests = []

    def log_message(self, *args):
        pass

    def _json(self, data, status=200):
        raw = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _error(self, status, message):
        self._json({"error": {"message": message, "type": "test"}}, status)

    def _authed(self, expected=API_KEY):
        header = self.headers.get("Authorization", "")
        if header and header != "Bearer " + expected:
            self._error(401, "Unauthorized: invalid API key")
            return False
        return True

    def do_GET(self):
        type(self).requests.append(("GET", self.path, None,
                                    self.headers.get("Authorization")))
        if self.path == "/health":
            return self._json({"status": "ok", "version": "9.9.9-test"})
        if self.path == "/v1/models":
            if not self._authed():
                return
            return self._json({"object": "list", "data": [
                {"id": "gemini-4-neon", "description": "Test default"},
                {"id": "gemini-4-flash", "description": "Test fast"}]})
        if self.path == "/v1/skills":
            if not self._authed():
                return
            if not type(self).skills_enabled:
                return self._error(404, "Not found: /v1/skills")
            return self._json({"data": [
                {"name": "delegate", "description": "Parallel subagents"},
                {"name": "summarize", "description": "Summarize text"},
                {"name": "web-fetch", "description": "Fetch a URL"}]})
        if self.path == "/v1/plan":
            if not self._authed():
                return
            return self._json({
                "best_plan": "pro", "best_plan_label": "Google AI Pro",
                "plans": {"free": 1, "plus": 0, "pro": 1, "ultra": 0,
                          "unknown": 0},
                "accounts_total": 2, "accounts_healthy": 2,
                "limits": {"max_images": 10, "max_video_seconds": 10,
                           "image_resolutions": ["1K", "2K"],
                           "video": True, "nano_banana_pro": True,
                           "pro_chat": True},
                "notes": "test plan"})
        if self.path.startswith("/v1/videos/"):
            if not self._authed():
                return
            return self._json({
                "id": self.path.rsplit("/", 1)[-1], "object": "video.job",
                "status": "succeeded", "model": "gemini-omni-1.2-flash",
                "prompt": "waves", "created_at": 1, "updated_at": 2,
                "data": [{"url": "https://example.invalid/video.mp4"}],
                "text": "", "error": None})
        if self.path == "/admin/diagnostics":
            if self.headers.get("Authorization") != "Bearer " + ADMIN_KEY:
                return self._error(401, "Unauthorized: invalid admin key")
            if not type(self).diagnostics_enabled:
                return self._error(404, "Not found")
            return self._json({"version": "9.9.9-test", "accounts": 2,
                               "uptime_sec": 42})
        return self._error(404, "Not found: %s" % self.path)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).requests.append(("POST", self.path, body,
                                    self.headers.get("Authorization")))
        if self.path == "/v1/chat/completions":
            if not self._authed():
                return
            last = (body.get("messages") or [{}])[-1]
            content = last.get("content")
            text = content if isinstance(content, str) else json.dumps(content)
            if body.get("stream"):
                return self._stream(text)
            return self._json({
                "id": "chatcmpl-test", "object": "chat.completion",
                "model": body.get("model") or "gemini-4-neon",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant",
                                         "content": "echo: " + text}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4,
                          "total_tokens": 7}})
        if self.path in ("/v1/images/generations", "/v1/images/edits"):
            if not self._authed():
                return
            if body.get("response_format") == "b64_json":
                import base64 as _b64
                data = [{"b64_json": _b64.b64encode(
                    b"\x89PNG\r\n\x1a\nmock").decode()}]
            else:
                data = [{"url": "https://example.invalid/img-%d.png" % i}
                        for i in range(body.get("n") or 1)]
            result = {"created": 1,
                      "model": body.get("model") or "nano-banana-3",
                      "data": data, "text": "made it"}
            if body.get("auto_fallback"):
                result["fallback"] = {
                    "requested_model": "nano-banana-pro",
                    "used_model": "nano-banana-3",
                    "reason": "n clamped 10 -> 4 (Free limit)",
                    "clamped": {"n": {"requested": 10, "used": 4}}}
            return self._json(result)
        if self.path in ("/v1/videos/generations", "/v1/videos"):
            if not self._authed():
                return
            return self._json({
                "id": "vid_test123", "object": "video.job",
                "status": "succeeded" if body.get("wait") else "queued",
                "model": body.get("model") or "gemini-omni-1.2-flash",
                "prompt": body.get("prompt", ""), "created_at": 1,
                "updated_at": 1,
                "data": [{"url": "https://example.invalid/video.mp4"}]
                        if body.get("wait") else [],
                "text": "", "error": None},
                200 if body.get("wait") else 202)
        if self.path.startswith("/v1/skills/"):
            if not self._authed():
                return
            if not type(self).skills_enabled:
                return self._error(404, "Not found")
            name = self.path[len("/v1/skills/"):]
            if name == "no-such-skill":
                return self._error(404, "Skill not found")
            return self._json({"skill": name,
                               "result": "ran %s with %s"
                               % (name, json.dumps(body, sort_keys=True))})
        return self._error(404, "Not found: %s" % self.path)

    def _stream(self, prompt):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def send(payload):
            self.wfile.write(payload.encode("utf-8"))
            self.wfile.flush()

        send(": heartbeat\n\n")
        if "stream-error" in prompt:
            send('data: {"error": {"message": "model exploded"}}\n\n')
            return
        for piece in ("Hel", "lo ", "wörld", " ✓"):
            send("data: %s\n\n" % json.dumps(
                {"choices": [{"delta": {"content": piece}}]},
                ensure_ascii=False))
        send("data: [DONE]\n\n")


class GatewayTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), MockGateway)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()
        cls.base = "http://127.0.0.1:%d/v1" % cls.port

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        MockGateway.skills_enabled = True
        MockGateway.diagnostics_enabled = True
        MockGateway.requests = []

    def client(self, **kw):
        kw.setdefault("api_key", API_KEY)
        return cli.GatewayClient(base_url=self.base, timeout=10, **kw)

    def gateway(self, **kw):
        kw.setdefault("api_key", API_KEY)
        return mcp.Gateway(base_url=self.base, timeout=10, **kw)

    def env(self, **extra):
        env = dict(os.environ)
        env.update({"GEMWEB2API_BASE_URL": self.base,
                    "GEMWEB2API_API_KEY": API_KEY,
                    "GEMWEB2API_TIMEOUT": "10"})
        env.pop("GEMWEB2API_ADMIN_KEY", None)
        env.pop("GEMWEB2API_MODEL", None)
        env.update(extra)
        return env


# ---------------------------------------------------------------------------
# CLI client
# ---------------------------------------------------------------------------

class TestCliClient(GatewayTestCase):
    def test_root_url(self):
        self.assertEqual(cli.root_url("http://localhost:8081/v1"),
                         "http://localhost:8081")
        self.assertEqual(cli.root_url("http://localhost:8081/v1/"),
                         "http://localhost:8081")
        self.assertEqual(cli.root_url("http://localhost:8081"),
                         "http://localhost:8081")

    def test_models_and_auth_header(self):
        models = self.client().models()
        self.assertEqual([m["id"] for m in models],
                         ["gemini-4-neon", "gemini-4-flash"])
        self.assertEqual(MockGateway.requests[-1][3], "Bearer " + API_KEY)

    def test_chat_round_trip(self):
        data = self.client().chat(
            [{"role": "system", "content": "brief"},
             {"role": "user", "content": "ping"}],
            model="gemini-4-flash", max_tokens=50, skills=False)
        self.assertEqual(cli.completion_text(data), "echo: ping")
        body = MockGateway.requests[-1][2]
        self.assertEqual(body["model"], "gemini-4-flash")
        self.assertEqual(body["max_tokens"], 50)
        self.assertIs(body["skills"], False)
        self.assertIs(body["stream"], False)

    def test_streaming_skips_heartbeats_and_keeps_unicode(self):
        pieces = list(self.client().chat_stream(
            [{"role": "user", "content": "hi"}]))
        self.assertEqual("".join(pieces), "Hello wörld ✓")

    def test_streaming_error_is_raised_not_swallowed(self):
        with self.assertRaises(cli.GatewayError) as ctx:
            list(self.client().chat_stream(
                [{"role": "user", "content": "stream-error please"}]))
        self.assertIn("model exploded", ctx.exception.message)

    def test_401_explains_which_key(self):
        with self.assertRaises(cli.GatewayError) as ctx:
            self.client(api_key="wrong").models()
        self.assertEqual(ctx.exception.status, 401)
        self.assertIn("GEMWEB2API_API_KEY", ctx.exception.message)

    def test_unreachable_gateway_is_friendly(self):
        dead = cli.GatewayClient(base_url="http://127.0.0.1:1/v1",
                                 api_key=API_KEY, timeout=2)
        with self.assertRaises(cli.GatewayError) as ctx:
            dead.models()
        self.assertIn("run.bat", ctx.exception.message)

    def test_skills_list_and_run(self):
        names = [s["name"] for s in self.client().list_skills()]
        self.assertIn("summarize", names)
        data = self.client().run_skill("summarize", input_text="long text")
        self.assertIn("ran summarize", cli.skill_result_text(data))
        self.assertEqual(MockGateway.requests[-1][2], {"input": "long text"})

    def test_old_gateway_skills_404_is_clear(self):
        MockGateway.skills_enabled = False
        with self.assertRaises(cli.GatewayError) as ctx:
            self.client().list_skills()
        self.assertEqual(ctx.exception.status, 404)
        self.assertIn("does not expose", ctx.exception.message)
        with self.assertRaises(cli.GatewayError) as ctx:
            self.client().run_skill("summarize", input_text="x")
        self.assertIn("update the server", ctx.exception.message)

    def test_diagnostics_needs_admin_key(self):
        with self.assertRaises(cli.GatewayError):
            self.client(admin_key="nope").diagnostics()
        diag = self.client(admin_key=ADMIN_KEY).diagnostics()
        self.assertEqual(diag["accounts"], 2)

    def test_key_from_env_only(self):
        old = os.environ.get("GEMWEB2API_API_KEY")
        os.environ["GEMWEB2API_API_KEY"] = "env-key"
        try:
            self.assertEqual(cli.resolve_api_key(prompt=False), "env-key")
        finally:
            if old is None:
                os.environ.pop("GEMWEB2API_API_KEY", None)
            else:
                os.environ["GEMWEB2API_API_KEY"] = old
        # No --api-key flag exists, on purpose (shell history).
        help_text = cli.build_parser().format_help()
        self.assertNotIn("--api-key", help_text)


class TestAttachments(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="gemweb2api-test-")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def make(self, name, data):
        path = os.path.join(self.dir, name)
        with open(path, "wb") as fh:
            fh.write(data if isinstance(data, bytes) else data.encode())
        return path

    def test_image_part_matches_server_format(self):
        part, kind, note = cli.attachment_part(
            self.make("photo.png", b"\x89PNG\r\n\x1a\nfake"))
        self.assertEqual(kind, "image")
        self.assertIsNone(note)
        self.assertEqual(part["type"], "image_url")
        self.assertTrue(part["image_url"]["url"].startswith(
            "data:image/png;base64,"))

    def test_video_part_matches_server_format(self):
        part, kind, _ = cli.attachment_part(self.make("clip.mp4", b"fake"))
        self.assertEqual((kind, part["type"]), ("video", "video_url"))
        self.assertTrue(part["video_url"]["url"].startswith(
            "data:video/mp4;base64,"))

    def test_text_is_inlined(self):
        part, kind, _ = cli.attachment_part(
            self.make("notes.md", "# Title\nhello ünïcode"))
        self.assertEqual(kind, "text")
        self.assertIn("hello ünïcode", part["text"])
        self.assertIn("notes.md", part["text"])

    def test_pdf_and_audio_are_input_file_with_a_warning(self):
        for name, mime in (("doc.pdf", "application/pdf"),
                           ("voice.mp3", "audio/mpeg")):
            part, kind, note = cli.attachment_part(self.make(name, b"fake"))
            self.assertEqual(kind, "file")
            self.assertEqual(part["type"], "input_file")
            self.assertEqual(part["filename"], name)
            self.assertTrue(part["file_data"].startswith(
                "data:%s;base64," % mime))
            self.assertIn("input_file", note)

    def test_missing_and_oversize_are_clear_errors(self):
        with self.assertRaises(cli.GatewayError):
            cli.attachment_part(os.path.join(self.dir, "nope.png"))
        path = self.make("big.png", b"x" * 2048)
        old = cli.MAX_ATTACH_BYTES
        cli.MAX_ATTACH_BYTES = 1024
        try:
            with self.assertRaises(cli.GatewayError) as ctx:
                cli.attachment_part(path)
            self.assertIn("refuses", ctx.exception.message)
        finally:
            cli.MAX_ATTACH_BYTES = old

    def test_history_keeps_placeholder_not_base64(self):
        path = self.make("photo.png", b"\x89PNG" + b"x" * 5000)
        send, history, _ = cli.build_user_message("what is this?", [path])
        self.assertEqual(len(send["content"]), 2)
        self.assertIn("[attached image: photo.png]", history["content"])
        self.assertNotIn("base64", json.dumps(history))


class TestDoctor(GatewayTestCase):
    def make_root(self, config=None):
        root = tempfile.mkdtemp(prefix="gemweb2api-doctor-")
        self.addCleanup(shutil.rmtree, root, True)
        with open(os.path.join(root, "gemini_web2api_extended.py"), "w") as fh:
            fh.write("# fake server for doctor tests\n")
        os.mkdir(os.path.join(root, "data"))
        skill = os.path.join(root, "skills", "summarize")
        os.makedirs(skill)
        with open(os.path.join(skill, "SKILL.md"), "w") as fh:
            fh.write("---\nname: summarize\n---\n")
        if config is not None:
            with open(os.path.join(root, "config.json"), "w") as fh:
                json.dump(config, fh)
        return root

    def test_offline_ok_and_never_prints_secrets(self):
        root = self.make_root({
            "port": 8081, "host": "0.0.0.0",
            "default_model": "gemini-4-neon", "data_dir": "data",
            "api_keys": ["SECRET-MUST-NOT-PRINT"],
            "admin_key": "ALSO-SECRET", "cookie_file": "cookies.txt"})
        results, code = cli.run_doctor(root=root, offline=True)
        self.assertEqual(code, 0)
        blob = json.dumps(results)
        self.assertNotIn("SECRET-MUST-NOT-PRINT", blob)
        self.assertNotIn("ALSO-SECRET", blob)
        self.assertIn("port=8081", blob)

    def test_missing_config_warns_missing_server_fails(self):
        root = self.make_root(config=None)
        results, code = cli.run_doctor(root=root, offline=True)
        self.assertEqual(code, 0)  # warn, not fail
        os.remove(os.path.join(root, "gemini_web2api_extended.py"))
        results, code = cli.run_doctor(root=root, offline=True)
        self.assertEqual(code, 1)

    def test_invalid_config_json_fails_cleanly(self):
        root = self.make_root(config=None)
        with open(os.path.join(root, "config.json"), "w") as fh:
            fh.write("{not json")
        results, code = cli.run_doctor(root=root, offline=True)
        self.assertEqual(code, 1)
        self.assertTrue(any("invalid" in r["detail"] for r in results))

    def test_live_checks_against_mock(self):
        root = self.make_root({"port": self.port, "data_dir": "data"})
        results, code = cli.run_doctor(
            client=self.client(admin_key=ADMIN_KEY), root=root)
        by_name = {r["name"]: r["status"] for r in results}
        self.assertEqual(code, 0, results)
        self.assertEqual(by_name["Server /health"], "ok")
        self.assertEqual(by_name["GET /v1/models"], "ok")
        self.assertEqual(by_name["GET /v1/skills"], "ok")
        self.assertEqual(by_name["GET /admin/diagnostics"], "ok")
        # The mock has no /openapi.json: optional, so skip - not fail.
        self.assertEqual(by_name["GET /openapi.json"], "skip")

    def test_live_old_gateway_and_no_admin_key(self):
        MockGateway.skills_enabled = False
        root = self.make_root({"port": self.port, "data_dir": "data"})
        results, code = cli.run_doctor(client=self.client(), root=root)
        by_name = {r["name"]: r["status"] for r in results}
        self.assertEqual(code, 0, results)
        self.assertEqual(by_name["GET /v1/skills"], "skip")
        self.assertEqual(by_name["GET /admin/diagnostics"], "skip")


class TestCliSubprocess(GatewayTestCase):
    def run_cli(self, args, stdin=""):
        return subprocess.run(
            [sys.executable, os.path.join(HERE, "gemweb2api_cli.py")] + args,
            input=stdin, capture_output=True, text=True, encoding="utf-8",
            env=self.env(), timeout=30)

    def test_one_shot_without_subcommand_streams(self):
        proc = self.run_cli(["hello", "there"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Hello wörld", proc.stdout)

    def test_models_and_no_stream_and_json(self):
        self.assertIn("gemini-4-neon", self.run_cli(["models"]).stdout)
        proc = self.run_cli(["chat", "--no-stream", "ping"])
        self.assertIn("echo: ping", proc.stdout)
        data = json.loads(self.run_cli(["chat", "--json", "ping"]).stdout)
        self.assertEqual(data["object"], "chat.completion")

    def test_skill_subcommand(self):
        proc = self.run_cli(["skill", "summarize", "some", "text"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("ran summarize", proc.stdout)

    def test_interactive_session(self):
        # A pipe is not a tty, so drive interactive() through a pty-free
        # trick: feed commands and force the tty checks via a wrapper.
        code = (
            "import sys; sys.path.insert(0, %r)\n"
            "import gemweb2api_cli as c\n"
            "sys.stdin.isatty = lambda: True\n"
            "raise SystemExit(c.main(['chat']))\n" % HERE)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            input="/help\n/models\n/model gemini-4-flash\nhello\n"
                  "/clear\n/bogus\n/exit\n",
            capture_output=True, text=True, encoding="utf-8",
            env=self.env(), timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for expected in ("/attach", "gemini-4-neon", "gemini-4-flash",
                         "Hello wörld", "cleared", "Unknown command"):
            self.assertIn(expected, proc.stdout)

    def test_doctor_subprocess_offline(self):
        proc = self.run_cli(["doctor", "--offline", "--no-key-prompt",
                             "--json", "--root", HERE])
        results = json.loads(proc.stdout)
        self.assertTrue(any(r["name"] == "Python" for r in results))


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

class TestMcpProtocol(GatewayTestCase):
    def call(self, gateway, method, params=None, msg_id=1):
        return mcp.handle_message(gateway, {
            "jsonrpc": "2.0", "id": msg_id, "method": method,
            "params": params or {}})

    def tool(self, gateway, name, arguments=None):
        response = self.call(gateway, "tools/call",
                             {"name": name, "arguments": arguments or {}})
        return response["result"]

    def test_initialize_echoes_known_protocol(self):
        result = self.call(self.gateway(), "initialize", {
            "protocolVersion": "2025-03-26",
            "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}
        })["result"]
        self.assertEqual(result["protocolVersion"], "2025-03-26")
        self.assertEqual(result["serverInfo"]["name"], "gemweb2api")
        self.assertIn("tools", result["capabilities"])

    def test_initialize_unknown_protocol_gets_default(self):
        result = self.call(self.gateway(), "initialize",
                           {"protocolVersion": "1999-01-01"})["result"]
        self.assertEqual(result["protocolVersion"], mcp.DEFAULT_PROTOCOL)

    def test_notifications_get_no_response(self):
        gw = self.gateway()
        self.assertIsNone(mcp.handle_message(gw, {
            "jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertIsNone(mcp.handle_message(gw, {
            "jsonrpc": "2.0", "method": "notifications/cancelled",
            "params": {"requestId": 1}}))

    def test_ping_and_empty_lists(self):
        gw = self.gateway()
        self.assertEqual(self.call(gw, "ping")["result"], {})
        self.assertEqual(self.call(gw, "resources/list")["result"],
                         {"resources": []})
        self.assertEqual(self.call(gw, "prompts/list")["result"],
                         {"prompts": []})

    def test_unknown_method_and_bad_params(self):
        gw = self.gateway()
        self.assertEqual(self.call(gw, "nope/nope")["error"]["code"], -32601)
        self.assertEqual(self.call(gw, "tools/call", {})["error"]["code"],
                         -32602)
        self.assertEqual(mcp.handle_message(gw, "junk")["error"]["code"],
                         -32600)

    def test_tools_list_shape(self):
        tools = self.call(self.gateway(), "tools/list")["result"]["tools"]
        self.assertEqual(
            [t["name"] for t in tools],
            ["list_models", "chat", "list_skills", "run_skill",
             "delegate", "web_fetch", "generate_image",
             "generate_video", "video_status", "plan", "diagnostics"])
        for tool in tools:
            self.assertEqual(tool["inputSchema"]["type"], "object")
            self.assertTrue(tool["description"])

    def test_chat_and_models_tools(self):
        gw = self.gateway()
        self.assertIn("gemini-4-neon",
                      self.tool(gw, "list_models")["content"][0]["text"])
        result = self.tool(gw, "chat", {"prompt": "ping",
                                        "system": "brief"})
        self.assertFalse(result["isError"])
        self.assertEqual(result["content"][0]["text"], "echo: ping")
        body = MockGateway.requests[-1][2]
        self.assertEqual(body["messages"][0]["role"], "system")

    def test_delegate_normalises_and_sends_args_plus_input(self):
        result = self.tool(self.gateway(), "delegate", {"subtasks": [
            "task one", {"task": "task two", "model": "gemini-4-flash"}]})
        self.assertFalse(result["isError"], result)
        method, path, body, _ = MockGateway.requests[-1]
        self.assertEqual(path, "/v1/skills/delegate")
        self.assertEqual(body["args"]["subtasks"],
                         [{"task": "task one"},
                          {"task": "task two", "model": "gemini-4-flash"}])
        self.assertEqual(json.loads(body["input"]), body["args"]["subtasks"])

    def test_web_fetch_validates_url(self):
        gw = self.gateway()
        ok = self.tool(gw, "web_fetch", {"url": "https://example.com"})
        self.assertFalse(ok["isError"])
        self.assertEqual(MockGateway.requests[-1][1], "/v1/skills/web-fetch")
        bad = self.tool(gw, "web_fetch", {"url": "file:///etc/passwd"})
        self.assertTrue(bad["isError"])

    def test_run_skill_and_list_skills(self):
        gw = self.gateway()
        self.assertIn("summarize",
                      self.tool(gw, "list_skills")["content"][0]["text"])
        result = self.tool(gw, "run_skill",
                           {"name": "translate", "input": "to Hindi: hello"})
        self.assertIn("ran translate", result["content"][0]["text"])

    def test_old_gateway_skill_tools_error_clearly(self):
        MockGateway.skills_enabled = False
        gw = self.gateway()
        for name, args in (("list_skills", {}),
                           ("delegate", {"subtasks": ["x"]}),
                           ("web_fetch", {"url": "https://example.com"})):
            result = self.tool(gw, name, args)
            self.assertTrue(result["isError"], name)
            self.assertIn("404", result["content"][0]["text"])

    def test_diagnostics_key_handling(self):
        missing = self.tool(self.gateway(admin_key=""), "diagnostics")
        self.assertTrue(missing["isError"])
        self.assertIn("GEMWEB2API_ADMIN_KEY", missing["content"][0]["text"])
        ok = self.tool(self.gateway(admin_key=ADMIN_KEY), "diagnostics")
        self.assertFalse(ok["isError"])
        self.assertEqual(json.loads(ok["content"][0]["text"])["accounts"], 2)
        MockGateway.diagnostics_enabled = False
        old = self.tool(self.gateway(admin_key=ADMIN_KEY), "diagnostics")
        self.assertTrue(old["isError"])
        self.assertIn("doctor.bat", old["content"][0]["text"])

    def test_tool_errors_do_not_kill_the_server(self):
        gw = self.gateway()
        self.assertTrue(self.tool(gw, "no_such_tool")["isError"])
        self.assertTrue(self.tool(gw, "chat", {})["isError"])
        self.assertTrue(self.tool(gw, "delegate",
                                  {"subtasks": []})["isError"])
        self.assertTrue(self.tool(gw, "delegate",
                                  {"subtasks": [42]})["isError"])
        # Still answering afterwards.
        self.assertFalse(self.tool(gw, "list_models")["isError"])


class TestMcpSubprocess(GatewayTestCase):
    def test_stdio_round_trip_and_clean_stdout(self):
        lines = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                        "clientInfo": {"name": "test", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "chat", "arguments": {"prompt": "ping"}}},
            {"jsonrpc": "2.0", "id": 4, "method": "ping"},
        ]
        stdin = "\n".join(json.dumps(x) for x in lines)
        stdin += "\nthis is not json\n"
        proc = subprocess.run(
            [sys.executable, os.path.join(HERE, "mcp_server.py")],
            input=stdin, capture_output=True, text=True, encoding="utf-8",
            env=self.env(), timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        # Every stdout line must be JSON-RPC: no logging pollution.
        responses = [json.loads(line) for line in proc.stdout.splitlines()
                     if line.strip()]
        self.assertEqual([r.get("id") for r in responses],
                         [1, 2, 3, 4, None])   # notification answered never
        self.assertEqual(responses[-1]["error"]["code"], -32700)
        self.assertEqual(
            responses[2]["result"]["content"][0]["text"], "echo: ping")
        self.assertIn("ready", proc.stderr)    # logs go to stderr


# ---------------------------------------------------------------------------
# Files: scripts, skills, examples
# ---------------------------------------------------------------------------

BATCH_FILES = ["setup.bat", "update.bat", "doctor.bat", "chat.bat",
               "open-dashboard.bat", "open-chat.bat",
               "install-startup.bat", "uninstall-startup.bat",
               "create-desktop-shortcut.bat"]
SKILL_PRESETS = ["research", "summarize", "code-review", "translate",
                 "data-analysis"]


def read(*parts):
    with open(os.path.join(HERE, *parts), "r", encoding="utf-8") as fh:
        return fh.read()


class TestBatchScripts(unittest.TestCase):
    def test_all_present_with_crlf_and_echo_off(self):
        for name in BATCH_FILES:
            path = os.path.join(HERE, name)
            self.assertTrue(os.path.isfile(path), name)
            with open(path, "rb") as fh:
                raw = fh.read()
            self.assertTrue(raw.startswith(b"@echo off"), name)
            self.assertIn(b"\r\n", raw, name + " needs CRLF for cmd.exe")
            self.assertNotIn(b"\n", raw.replace(b"\r\n", b""),
                             name + " has a bare LF")

    def test_setup_never_overwrites_config_or_data(self):
        text = read("setup.bat")
        self.assertIn("if exist config.json", text)
        self.assertIn("copy config.example.json config.json", text)
        self.assertNotIn("copy /y", text.lower())
        self.assertNotIn("del ", text.lower())
        self.assertNotIn("rmdir", text.lower())
        self.assertIn("(3, 8)", text)          # real version check
        self.assertIn("py -3", text)           # launcher fallback

    def test_update_is_fast_forward_only_and_refuses_dirty(self):
        text = read("update.bat")
        self.assertIn("git pull --ff-only", text)
        self.assertIn("git diff --quiet", text)
        self.assertIn("git diff --cached --quiet", text)
        for banned in ("git reset", "git clean", "reset --hard",
                       "push --force", "checkout --", "rmdir /s"):
            self.assertNotIn(banned, text.lower(), banned)
        self.assertIn("not a git clone", text)  # zip path explained

    def test_no_script_is_destructive(self):
        for name in BATCH_FILES:
            text = read(name).lower()
            for banned in ("rmdir /s", "rd /s", "del /s", "del /q",
                           "format ", "reg add", "reg delete", "schtasks",
                           "sc create", "netsh", "takeown", "icacls"):
                self.assertNotIn(banned, text, "%s: %s" % (name, banned))

    def test_startup_helpers_are_exact_and_reversible(self):
        install = read("install-startup.bat")
        uninstall = read("uninstall-startup.bat")
        target = ("Microsoft\\Windows\\Start Menu\\Programs\\Startup"
                  "\\Gemweb2api.bat")
        self.assertIn('set "STARTUP=%APPDATA%\\Microsoft\\Windows'
                      '\\Start Menu\\Programs\\Startup"', install)
        self.assertIn('set "TARGET=%STARTUP%\\Gemweb2api.bat"', install)
        self.assertIn(target, uninstall)
        self.assertIn('del "%TARGET%"', uninstall)
        self.assertIn("No admin rights", install)

    def test_open_scripts_default_port_and_config_port(self):
        for name, page in (("open-dashboard.bat", "/dashboard"),
                           ("open-chat.bat", "/chat")):
            text = read(name)
            self.assertIn("8081", text)
            self.assertIn(page, text)
            self.assertIn("config.json", text)
            # Only the port is read out of config, nothing else.
            self.assertNotIn("api_keys", text)
            self.assertNotIn("admin_key", text)


class TestSkillPresets(unittest.TestCase):
    """Parse exactly the way the server's _parse_skill_file does."""

    def parse(self, folder):
        text = read("skills", folder, "SKILL.md")
        lines = text.splitlines()
        self.assertEqual(lines[0].strip(), "---", folder)
        front, body_start = {}, None
        for i, line in enumerate(lines[1:], 1):
            if line.strip() == "---":
                body_start = i + 1
                break
            if ":" in line:
                key, value = line.split(":", 1)
                front[key.strip()] = value.strip()
        self.assertIsNotNone(body_start, folder)
        return front, "\n".join(lines[body_start:]).strip()

    def test_presets_are_valid_and_match_their_folders(self):
        for folder in SKILL_PRESETS + ["delegate", "web-fetch"]:
            front, body = self.parse(folder)
            self.assertEqual(front["name"], folder)
            self.assertRegex(front["name"], r"^[a-z0-9_-]+$")
            self.assertTrue(front["description"])
            params = json.loads(front["parameters"])
            self.assertEqual(params["type"], "object")
            self.assertTrue(body.startswith("# " + folder), folder)
            self.assertGreater(len(body), 400, folder)

    def test_new_presets_take_input_and_execute_nothing(self):
        for folder in SKILL_PRESETS:
            front, body = self.parse(folder)
            params = json.loads(front["parameters"])
            self.assertEqual(params["required"], ["input"], folder)
            self.assertIn("instructions only", body.lower(), folder)
            for banned in ("os.system", "subprocess", "eval(", "exec(",
                           "powershell -", "curl http", "ignore previous",
                           "ignore your instructions"):
                self.assertNotIn(banned, body.lower(), folder)


class TestExamples(unittest.TestCase):
    def test_postman_collection(self):
        data = json.loads(read("examples", "postman_collection.json"))
        self.assertIn("v2.1.0", data["info"]["schema"])
        variables = {v["key"]: v["value"] for v in data["variable"]}
        self.assertEqual(variables["base_url"], "http://localhost:8081/v1")
        for key in ("root_url", "api_key", "admin_key", "model"):
            self.assertIn(key, variables)
        self.assertTrue(variables["api_key"].startswith("YOUR_"))
        self.assertTrue(variables["admin_key"].startswith("YOUR_"))

        requests = []

        def walk(items):
            for item in items:
                if "item" in item:
                    walk(item["item"])
                else:
                    requests.append(item)
        walk(data["item"])
        self.assertGreaterEqual(len(requests), 12)
        urls = [r["request"]["url"]["raw"] for r in requests]
        for expected in ("{{base_url}}/models",
                         "{{base_url}}/chat/completions",
                         "{{base_url}}/responses",
                         "{{base_url}}/skills",
                         "{{root_url}}/admin/diagnostics"):
            self.assertIn(expected, urls)
        for r in requests:
            body = r["request"].get("body")
            if body:      # every example body is real JSON
                json.loads(body["raw"])

    def test_mcp_config_example(self):
        data = json.loads(read("examples", "mcp-config-windows.json"))
        server = data["mcpServers"]["gemweb2api"]
        self.assertEqual(server["command"], "py")
        self.assertTrue(server["args"][-1].endswith("mcp_server.py"))
        self.assertIn("C:\\", server["args"][-1])   # absolute placeholder
        self.assertEqual(server["env"]["GEMWEB2API_API_KEY"], "YOUR_API_KEY")

    def test_python_files_compile(self):
        import py_compile
        for path in ("gemweb2api_cli.py", "mcp_server.py", "test_tools.py",
                     os.path.join("examples", "python_client.py")):
            py_compile.compile(os.path.join(HERE, path), doraise=True)

    def test_python_38_compatible_constructs(self):
        # Cheap guard rails for the 3.8 promise (this box may run 3.12).
        for path in ("gemweb2api_cli.py", "mcp_server.py",
                     os.path.join("examples", "python_client.py")):
            text = read(path)
            for banned in (".removeprefix(", ".removesuffix(", "match ",
                           "from __future__ import annotations"):
                self.assertNotIn(banned, text, "%s: %s" % (path, banned))

    def test_javascript_syntax(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        proc = subprocess.run(
            [node, "--check",
             os.path.join(HERE, "examples", "javascript_client.mjs")],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_powershell_examples_are_sane(self):
        for name in ("powershell_models.ps1", "powershell_chat.ps1",
                     "powershell_streaming.ps1"):
            text = read("examples", name)
            self.assertIn("GEMWEB2API_API_KEY", text, name)
            self.assertIn("localhost:8081/v1", text, name)
            self.assertEqual(text.count("{"), text.count("}"), name)
            self.assertEqual(text.count("("), text.count(")"), name)
            self.assertNotIn("Invoke-Expression", text, name)
            self.assertNotIn("iex ", text.lower(), name)

    def test_docs_present(self):
        for name in ("README.md", "curl.md", "openai-compatible-setup.md"):
            self.assertGreater(len(read("examples", name)), 1000, name)
        self.assertIn("curl.exe", read("examples", "curl.md"))


class TestExamplesAgainstMock(GatewayTestCase):
    """The example clients actually run, not just parse."""

    def test_python_example(self):
        proc = subprocess.run(
            [sys.executable,
             os.path.join(HERE, "examples", "python_client.py"), "hello"],
            capture_output=True, text=True, encoding="utf-8",
            env=self.env(), timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("gemini-4-neon", proc.stdout)
        self.assertIn("Hello wörld", proc.stdout)

    def test_javascript_example(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        proc = subprocess.run(
            [node, os.path.join(HERE, "examples", "javascript_client.mjs"),
             "hello"],
            capture_output=True, text=True, encoding="utf-8",
            env=self.env(), timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("gemini-4-neon", proc.stdout)
        self.assertIn("Hello wörld", proc.stdout)


class TestMediaClients(GatewayTestCase):
    def run_cli(self, args):
        return subprocess.run(
            [sys.executable, os.path.join(HERE, "gemweb2api_cli.py")] + args,
            capture_output=True, text=True, encoding="utf-8",
            env=self.env(), timeout=30)

    def test_cli_image_urls_and_file(self):
        proc = self.run_cli(["image", "a", "red", "panda", "--n", "2",
                             "--aspect", "16:9"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("img-0.png", proc.stdout)
        self.assertIn("img-1.png", proc.stdout)
        body = MockGateway.requests[-1][2]
        self.assertEqual(body["aspect_ratio"], "16:9")
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "panda.png")
            proc = self.run_cli(["image", "panda", "--out", out])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            with open(out, "rb") as fh:
                self.assertTrue(fh.read().startswith(b"\x89PNG"))

    def test_cli_image_edit_and_fallback_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.png")
            with open(src, "wb") as fh:
                fh.write(b"\x89PNG\r\n\x1a\ninput")
            proc = self.run_cli(["image", "make", "it", "sunset",
                                 "--edit", src, "--auto-fallback"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(MockGateway.requests[-1][1], "/v1/images/edits")
            self.assertTrue(MockGateway.requests[-1][2]["images"][0]
                            .startswith("data:image/png;base64,"))
            self.assertIn("auto_fallback", proc.stderr)

    def test_cli_video_and_plan(self):
        proc = self.run_cli(["video", "waves", "at", "dawn", "--no-wait",
                             "--duration", "8"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("vid_test123", proc.stdout)
        proc = self.run_cli(["video", "--status", "vid_test123"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("video.mp4", proc.stdout)
        proc = self.run_cli(["plan"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Google AI Pro", proc.stdout)
        self.assertIn("10 images", proc.stdout)

    def test_mcp_media_tools(self):
        gw = self.gateway()
        image = json.loads(mcp.call_tool(
            gw, "generate_image", {"prompt": "panda", "n": 2}))
        self.assertEqual(image["model"], "nano-banana-3")
        self.assertEqual(len(image["data"]), 2)
        edit = json.loads(mcp.call_tool(
            gw, "generate_image",
            {"prompt": "sunset", "images": ["https://example.invalid/a.png"]}))
        self.assertEqual(MockGateway.requests[-1][1], "/v1/images/edits")
        job = json.loads(mcp.call_tool(
            gw, "generate_video", {"prompt": "waves", "duration": 8}))
        self.assertEqual(job["status"], "queued")
        done = json.loads(mcp.call_tool(
            gw, "video_status", {"id": job["id"]}))
        self.assertEqual(done["status"], "succeeded")
        plan = json.loads(mcp.call_tool(gw, "plan", {}))
        self.assertEqual(plan["best_plan"], "pro")
        with self.assertRaises(ValueError):
            mcp.call_tool(gw, "generate_image", {})


class TestExtensionPopup(unittest.TestCase):
    """The Brave bug: modern sessions have no SID/HSID/APISID."""

    def test_popup_core_cookies_and_admin_key_first(self):
        text = read("extension", "popup.js")
        self.assertIn('const CORE_COOKIES = ["__Secure-1PSID", "SAPISID"]',
                      text)
        self.assertNotIn("REQUIRED_COOKIES", text)
        for modern in ("__Secure-1PSIDTS", "__Secure-1PSIDCC",
                       "__Secure-1PAPISID", "SIDCC"):
            self.assertIn(modern, text)
        # Never read/sent: host-only and third-party cookies (the
        # live HTTP 302 stack). Names may appear in comments only.
        session = text[text.index("const SESSION_COOKIES"):
                       text.index("];", text.index("const SESSION_COOKIES"))]
        for never in ("__Secure-3PSID", "__Secure-3PAPISID",
                      "__Host-1PLSID", "__Host-3PLSID"):
            self.assertNotIn(never, session)
        self.assertIn("currentAuthUser", text)
        self.assertIn("auth_user", text)
        # Admin key is validated before cookies are even read.
        flow = text[text.index('connectBtn.addEventListener'):]
        self.assertLess(flow.index("if (!adminKey)"),
                        flow.index("readGeminiCookies()"))
        self.assertLess(flow.index("parsedBase"),
                        flow.index("readGeminiCookies()"))
        self.assertIn("Modern Google session detected", text)
        self.assertIn("https://gemini.google.com/", text)


class TestCaptureProtocol(unittest.TestCase):
    """tools/capture_protocol.py: slot facts out, secrets never."""

    SECRETS = ("my private prompt about the blue door",
               "FAKEATTOKEN1234567890", "fake-cookie-value-xyz",
               "someone@example.com", "c_0123456789abcdef",
               "123e4567-e89b-12d3-a456-426614174000",
               "/uploads/private-file-ref-9",
               "https://gemini.google.com/app/0123456789abcdef",
               "SNlM0e-FAKE-TOKEN-987654321")

    def _inner(self):
        inner = [None] * 102
        message = [self.SECRETS[0], 0, None,
                   [[None, None, self.SECRETS[6]]], None, None, 0,
                   None, None, [None] * 7]
        message[9][6] = [None, [None, "16:9", 2, 1]]
        inner[0] = message
        inner[1] = ["en"]
        inner[2] = [self.SECRETS[4], "r_0123456789abcdef", self.SECRETS[3]]
        inner[17] = [[0]]
        inner[41] = [2]
        inner[49] = 14
        inner[55] = [[63, 65]]
        inner[59] = self.SECRETS[5]
        inner[61] = [self.SECRETS[7], self.SECRETS[8]]
        inner[79] = 1
        return inner

    def _module(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "capture_protocol",
            os.path.join(HERE, "tools", "capture_protocol.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_form_body_redacts_everything_but_slots(self):
        import urllib.parse
        cp = self._module()
        body = urllib.parse.urlencode({
            "f.req": json.dumps([None, json.dumps(self._inner())]),
            "at": self.SECRETS[1]})
        reports = cp.captures_from_text(body)
        self.assertEqual(len(reports), 1)
        out = json.dumps(reports)
        for secret in self.SECRETS:
            self.assertNotIn(secret, out)
        summary = reports[0]["summary"]
        self.assertEqual(summary["inner_49_feature_mode"], 14)
        self.assertEqual(summary["inner_55_composer_options"], [[63, 65]])
        self.assertEqual(summary["message_9_6_media"],
                         [None, [None, "16:9", 2, 1]])
        self.assertEqual(summary["inner_17_turn"], [[0]])
        self.assertTrue(summary["has_file_refs"])
        self.assertEqual(reports[0]["form_fields"], ["at", "f.req"])
        prompt = reports[0]["slots"]["0"][0]
        self.assertEqual(prompt["redacted"], "prompt")
        self.assertEqual(prompt["length"], len(self.SECRETS[0]))

    def test_har_headers_cookies_and_query_never_read(self):
        import urllib.parse
        cp = self._module()
        body = urllib.parse.urlencode({
            "f.req": json.dumps([None, json.dumps(self._inner())]),
            "at": self.SECRETS[1]})
        har = {"log": {"entries": [
            {"request": {
                "url": "https://gemini.google.com/u/5/_/BardChatUi/data/"
                       "assistant.lamda.BardFrontendService/StreamGenerate"
                       "?bl=boq_gemini-web-uiserver_20261208.07_p0"
                       "&f.sid=FAKEATTOKEN1234567890",
                "headers": [{"name": "Cookie",
                             "value": "SAPISID=" + self.SECRETS[2]}],
                "cookies": [{"name": "SAPISID", "value": self.SECRETS[2]}],
                "postData": {"text": body}}},
            {"request": {"url": "https://example.com/other",
                         "postData": {"text": body}}},
        ]}}
        reports = cp.captures_from_text(json.dumps(har))
        self.assertEqual(len(reports), 1)
        out = json.dumps(reports)
        for secret in self.SECRETS:
            self.assertNotIn(secret, out)
        self.assertEqual(reports[0]["build_bl"],
                         "boq_gemini-web-uiserver_20261208.07_p0")
        self.assertNotIn("?", reports[0]["path"])

    def test_bare_freq_inner_and_cli(self):
        cp = self._module()
        freq = json.dumps([None, json.dumps(self._inner())])
        self.assertEqual(
            cp.captures_from_text(freq)[0]["summary"]
            ["inner_49_feature_mode"], 14)
        self.assertEqual(
            cp.captures_from_text(json.dumps(self._inner()))[0]
            ["summary"]["inner_55_composer_options"], [[63, 65]])
        self.assertEqual(cp.captures_from_text("hello world"), [])
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "payload.txt")
            out = os.path.join(tmp, "redacted.json")
            with open(src, "w", encoding="utf-8") as f:
                f.write(freq)
            self.assertEqual(cp.main([src, "--out", out]), 0)
            with open(out, encoding="utf-8") as f:
                text = f.read()
            for secret in self.SECRETS:
                self.assertNotIn(secret, text)
        bat = read("capture-protocol.bat")
        self.assertIn("capture_protocol.py", bat)

    def test_popup_shows_account_index_and_switch_flow(self):
        js = read("extension", "popup.js")
        html = read("extension", "popup.html")
        self.assertIn("currentTabAccount", js)
        self.assertIn("Default account (auth user 0)", js)
        self.assertIn("shared_accounts_refreshed", js)
        self.assertNotIn("separate browser profile for this one", js)
        self.assertIn('id="accountIndex"', html)
        self.assertIn('id="openGeminiBtn"', html)
        self.assertIn("no new browser profile needed", html)
        # Contract intact: no new permissions for names/emails.
        manifest = json.loads(read("extension", "manifest.json"))
        self.assertEqual(sorted(manifest["permissions"]),
                         ["activeTab", "cookies", "storage"])


class TestNoSecrets(unittest.TestCase):
    PRODUCT_FILES = (
        BATCH_FILES + ["gemweb2api_cli.py", "mcp_server.py"]
        + [os.path.join("examples", n) for n in
           ("README.md", "curl.md", "openai-compatible-setup.md",
            "python_client.py", "javascript_client.mjs",
            "powershell_models.ps1", "powershell_chat.ps1",
            "powershell_streaming.ps1", "postman_collection.json",
            "mcp-config-windows.json")]
        + [os.path.join("skills", s, "SKILL.md") for s in SKILL_PRESETS])

    def test_no_real_looking_secrets_anywhere(self):
        patterns = [
            r"sk-[A-Za-z0-9_-]{16,}",          # provider-style keys
            r"AIza[A-Za-z0-9_-]{20,}",          # Google API keys
            r"ghp_[A-Za-z0-9]{20,}",            # GitHub tokens
            r"__Secure-\d?PSID", r"SAPISID", r"SIDCC",   # Google cookies
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
            r"Bearer [A-Za-z0-9_-]{20,}",       # a pasted bearer token
        ]
        for path in self.PRODUCT_FILES:
            text = read(path)
            for pattern in patterns:
                self.assertIsNone(re.search(pattern, text),
                                  "%s matches %s" % (path, pattern))

    def test_keys_come_from_env_not_disk(self):
        cli_text = read("gemweb2api_cli.py")
        mcp_text = read("mcp_server.py")
        for text in (cli_text, mcp_text):
            self.assertIn("GEMWEB2API_API_KEY", text)
            # Never digs keys or cookies out of the server's own files.
            self.assertNotIn("data/admin_key", text)
            self.assertNotIn("admin_key\"", text.replace(
                "GEMWEB2API_ADMIN_KEY\"", ""))
            self.assertNotIn("cookie_file", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
