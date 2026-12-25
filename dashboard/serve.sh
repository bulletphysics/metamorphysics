#!/usr/bin/env bash
# Preview the dashboard locally: ./serve.sh [port]  ->  http://localhost:8000
cd "$(dirname "$0")/site" && echo "http://localhost:${1:-8000}" && exec python3 -m http.server "${1:-8000}"
