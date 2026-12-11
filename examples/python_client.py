#!/usr/bin/env python3
"""Gemweb2api from Python, standard library only (3.8+).

No pip install, no openai package - just urllib against the gateway's
OpenAI-style endpoints. If you already use the `openai` package, you
do not need this file at all: point its base_url at
http://localhost:8081/v1 and give it your gateway key.

Windows (PowerShell):
    $env:GEMWEB2API_API_KEY = "the key from your config.json"
    python examples\\python_client.py "Explain MCP in two lines"

cmd.exe:
    set GEMWEB2API_API_KEY=the key from your config.json
    python examples\\python_client.py

Optional: GEMWEB2API_BASE_URL (default http://localhost:8081/v1),
GEMWEB2API_MODEL (default: the gateway's default model).
The key is read from the environment only - never hard-code a real
key in a file you might share or commit.
"""

import json
import os
import sys
import urllib.error
import urllib.request

BASE_URL = os.environ.get("GEMWEB2API_BASE_URL",
                          "http://localhost:8081/v1").rstrip("/")
API_KEY = os.environ.get("GEMWEB2API_API_KEY", "")
MODEL = os.environ.get("GEMWEB2API_MODEL")  # None = gateway default


def _request(method, path, body=None, timeout=300):
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = "Bearer " + API_KEY
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(BASE_URL + path, data=data,
                                 headers=headers, method=method)
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise SystemExit("Gateway said HTTP %s: %s"
                         % (exc.code, exc.read().decode("utf-8", "replace")))
    except urllib.error.URLError as exc:
        raise SystemExit("Cannot reach %s (%s). Is the server running? "
                         "Start it with run.bat." % (BASE_URL, exc.reason))


def list_models():
    with _request("GET", "/models", timeout=30) as resp:
        return [m["id"] for m in json.load(resp).get("data", [])]


def chat(prompt, system=None, model=MODEL):
    """One request, whole answer back as a string."""
    messages = ([{"role": "system", "content": system}] if system else [])
    messages.append({"role": "user", "content": prompt})
    body = {"messages": messages}
    if model:
        body["model"] = model
    with _request("POST", "/chat/completions", body) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"]["content"] or ""


def chat_stream(prompt, system=None, model=MODEL):
    """Yield the answer piece by piece (Server-Sent Events)."""
    messages = ([{"role": "system", "content": system}] if system else [])
    messages.append({"role": "user", "content": prompt})
    body = {"messages": messages, "stream": True}
    if model:
        body["model"] = model
    with _request("POST", "/chat/completions", body) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue              # blank lines and heartbeats
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("error"):
                raise SystemExit("Gateway error: %s" % chunk["error"])
            for choice in chunk.get("choices") or []:
                text = (choice.get("delta") or {}).get("content")
                if text:
                    yield text


def run_skill(name, input_text):
    """POST /v1/skills/{name} - 404 only on older servers."""
    with _request("POST", "/skills/" + name, {"input": input_text}) as resp:
        return json.load(resp)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    prompt = " ".join(sys.argv[1:]) or "Say hello in one short sentence."
    print("Models:", ", ".join(list_models()[:5]), "...\n")
    print("Streaming answer to: %s\n" % prompt)
    for piece in chat_stream(prompt):
        sys.stdout.write(piece)
        sys.stdout.flush()
    print()
