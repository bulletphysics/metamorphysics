#!/usr/bin/env bash
# Usage: PUBLISH_TARGET=user@host:/var/www/html/dashboard ./publish.sh
# Pulls runs already on the server (so runs from other machines are kept), rebuilds
# index.json over the union, then pushes everything. Nothing is deleted remotely.
set -euo pipefail
: "${PUBLISH_TARGET:?set PUBLISH_TARGET=user@host:/path/to/docroot/dashboard}"
cd "$(dirname "$0")"
mkdir -p site/data/runs
rsync -az --ignore-existing "$PUBLISH_TARGET/data/runs/" site/data/runs/ || true
python3 run_benchmarks.py --reindex
rsync -avz site/ "$PUBLISH_TARGET/"
