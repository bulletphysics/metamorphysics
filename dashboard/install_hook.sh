#!/usr/bin/env bash
# Installs a git post-commit hook that benchmarks every new commit in the background
# (log: dashboard/hook.log). Remove it by deleting .git/hooks/post-commit.
set -euo pipefail
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cat > "$root/.git/hooks/post-commit" <<HOOK
#!/usr/bin/env bash
cd "$root/dashboard" && nohup python3 run_benchmarks.py --if-new --repeat 3 >> hook.log 2>&1 &
HOOK
chmod +x "$root/.git/hooks/post-commit"
echo "installed $root/.git/hooks/post-commit"
