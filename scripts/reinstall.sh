#!/usr/bin/env bash
# Reinstall mobilerun with a local mobilerun-core checkout into a dev venv.
#
#   scripts/reinstall.sh                        # .venv, core from ../mobilerun-core
#   scripts/reinstall.sh .venv ~/code/mobilerun-core
#
# Core is installed as a normal package built from the working tree, including
# uncommitted changes (your core checkout stays untouched). It overrides the
# mobilerun-core version pin in pyproject.toml, so a local 2.x core works.
# mobilerun is installed editable with the sandbox + dev extras.
set -euo pipefail

cd "$(dirname "$0")/.."
venv="${1:-.venv}"
core="${2:-../mobilerun-core}"

command -v uv >/dev/null || { echo "uv not found: brew install uv" >&2; exit 1; }
[ -f "$core/pyproject.toml" ] || { echo "core checkout not found: $core" >&2; exit 1; }
core="$(cd "$core" && pwd)"

if [ ! -x "$venv/bin/python" ]; then
  echo "creating $venv (Python 3.13)"
  uv venv --python 3.13 "$venv"
fi
py="$venv/bin/python"

if [ -f .gitmodules ] && [ -z "$(ls -A skills 2>/dev/null)" ]; then
  echo "initialising submodules"
  git submodule update --init
fi

echo "uninstalling mobilerun + mobilerun-core"
uv pip uninstall --python "$py" mobilerun mobilerun-core 2>/dev/null || true

branch="$(git -C "$core" branch --show-current 2>/dev/null || echo '?')"
commit="$(git -C "$core" log -1 --format='%h %s' 2>/dev/null || echo '?')"
dirty="$(git -C "$core" status --short 2>/dev/null | wc -l | tr -d ' ')"
echo "installing core from $core  [$branch @ $commit, $dirty uncommitted files]"

# Point every mobilerun-core requirement at the local checkout, keeping the [local] extra.
override="$(mktemp)"
trap 'rm -f "$override"' EXIT
echo "mobilerun-core[local] @ file://$core" >"$override"

# Fresh build of the core working tree (no stale uv build cache) + editable mobilerun.
uv pip install --python "$py" --override "$override" \
  --reinstall-package mobilerun-core --refresh-package mobilerun-core --no-cache \
  -e ".[sandbox,dev]"

"$py" - <<'PY'
import importlib.metadata as md
import mobilerun, mobilerun_core
print("mobilerun      ->", mobilerun.__file__)
print("mobilerun_core ->", mobilerun_core.__file__, md.version("mobilerun-core"))
PY
echo "done. In VS Code: 'Python: Select Interpreter' -> $venv/bin/python"
