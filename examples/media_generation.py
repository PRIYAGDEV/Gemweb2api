#!/usr/bin/env python3
"""Image + video generation against a running Gemweb2api gateway.

Windows first:
    $env:GEMWEB2API_API_KEY = "YOUR_API_KEY"
    py examples\\media_generation.py "a red panda astronaut"
    py examples\\media_generation.py --video "waves at dawn" --duration 8
    py examples\\media_generation.py --plan

Stdlib only. Video needs a paid Google AI plan on the connected
account; over-limit requests come back as a clear plan_limit error,
or pass --auto-fallback to use the best model/limits your plan can do
(the substitution is always reported). Generated URLs can be
short-lived or session-bound, so download them promptly.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("GEMWEB2API_BASE_URL",
                      "http://localhost:8081/v1").rstrip("/")


def call(method, path, body=None, timeout=600):
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("GEMWEB2API_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail)["error"]["message"]
        except Exception:
            pass
        sys.exit("HTTP %d: %s" % (exc.code, detail))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="*")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--duration", type=int, default=8)
    parser.add_argument("--aspect", default="16:9")
    parser.add_argument("--auto-fallback", action="store_true")
    args = parser.parse_args()

    plan = call("GET", "/plan", timeout=30)
    print("Best connected plan: %s, limits: %s"
          % (plan.get("best_plan") or "unknown", plan.get("limits")))
    if args.plan:
        return 0
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        parser.error("give a prompt, or --plan")

    if args.video:
        body = {"prompt": prompt, "duration": args.duration,
                "aspect_ratio": args.aspect,
                "auto_fallback": args.auto_fallback}
        if args.model:
            body["model"] = args.model
        job = call("POST", "/videos/generations", body, timeout=60)
        print("Job %s: %s" % (job["id"], job["status"]))
        while job["status"] in ("queued", "running"):
            time.sleep(5)
            job = call("GET", "/videos/" + job["id"], timeout=30)
            print(" ", job["status"], "...")
        if job.get("fallback"):
            print("Fallback:", job["fallback"]["reason"])
        if job["status"] != "succeeded":
            print("Failed:", (job.get("error") or {}).get("message"))
            return 1
        for item in job["data"]:
            print(item["url"])
        return 0

    body = {"prompt": prompt, "n": args.n, "aspect_ratio": args.aspect,
            "auto_fallback": args.auto_fallback}
    if args.model:
        body["model"] = args.model
    result = call("POST", "/images/generations", body)
    if result.get("fallback"):
        print("Fallback:", result["fallback"]["reason"])
    if result.get("note"):
        print(result["note"])
    for item in result["data"]:
        print(item.get("url") or "(base64 image)")
    if result.get("text"):
        print(result["text"], file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
