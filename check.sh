#!/usr/bin/env bash
set -euo pipefail
if [[ $# -gt 0 ]]; then
    if [[ $# != 2 || $1 != --mixtral ]]; then
        echo "Usage: ./check.sh [--mixtral LOCAL_TINYMOE_MODEL]" >&2
        exit 2
    fi
    set -- --mixtral "$(realpath "$2")"
fi
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0
bash skills/pli-custom-quant/tests/run_all.sh "$@"
./install.sh --self-test
python3 - <<'PY'
import json, pathlib, re
for path in [*pathlib.Path('.').glob('*.md'), *pathlib.Path('skills').rglob('*.md')]:
    for link in re.findall(r'\]\(([^)]+)\)', path.read_text()):
        if not link.startswith(('https://', '#')):
            assert (path.parent/link.split('#')[0]).exists(), (path,link)
for path in [pathlib.Path('.claude-plugin/plugin.json'), *pathlib.Path('skills').rglob('*.json')]:
    json.loads(path.read_text())
print('Local links, JSON and installations passed')
PY
