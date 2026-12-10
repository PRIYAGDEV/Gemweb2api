#!/bin/bash
# Launch gemini-web2api extended. Stdlib only — no pip install needed.
set -e
cd "$(dirname "$0")"
if [ ! -f config.json ] && [ -f config.example.json ]; then
  cp config.example.json config.json
  echo "Created config.json from config.example.json — edit it to add your cookie file / API keys."
fi
exec python3 gemini_web2api_extended.py "$@"
