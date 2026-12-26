#!/usr/bin/env bash
# Same destinations as PLI Volta Builder. Install only this skill and keep local changes intact.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1-} == --self-test ]]; then
    work=$(mktemp -d)
    trap 'python3 -c "import shutil,sys;shutil.rmtree(sys.argv[1])" "$work"' EXIT
    export CLAUDE_CONFIG_DIR="$work/claude" CODEX_HOME="$work/codex"
    ./install.sh --both
    ./install.sh --both --check
    for a in claude codex; do
        diff -r -x __pycache__ -x '*.pyc' -x .pli-custom-quant-install skills/pli-custom-quant "$work/$a/skills/pli-custom-quant"
    done
    printf 'local edit\n' >> "$work/codex/skills/pli-custom-quant/SKILL.md"
    if ./install.sh --both >"$work/log" 2>&1; then exit 1; fi
    grep -q 'local changes' "$work/log"
    grep -q 'local edit' "$work/codex/skills/pli-custom-quant/SKILL.md"
    echo 'Installer checks passed'
    exit 0
fi
python3 - "$@" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse, hashlib, os, shutil

p = argparse.ArgumentParser(description="Install PLI Custom Quant for Claude Code and Codex")
p.add_argument("--both", action="store_true")
p.add_argument("--claude", action="store_true")
p.add_argument("--codex", action="store_true")
p.add_argument("--check", action="store_true", help="compare only, default both")
a = p.parse_args()
if not (a.both or a.claude or a.codex or a.check):
    p.error("say --both, --claude, --codex or --check")
name = "pli-custom-quant"
src = Path("skills")/name
mark = "." + name + "-install"
if not (src/"SKILL.md").is_file():
    raise SystemExit("missing source skill")
targets = set()
both = a.both or not (a.claude or a.codex)
for use, var, folder in [(both or a.claude,"CLAUDE_CONFIG_DIR",".claude"),(both or a.codex,"CODEX_HOME",".codex")]:
    if use:
        targets.add(Path(os.environ.get(var) or Path.home()/folder).resolve()/"skills"/name)

def fingerprint(base):
    h = hashlib.sha256()
    for f in sorted(base.rglob("*")):
        if f.is_symlink():
            raise SystemExit(f"refusing a symlink in {base}")
        if f == base/mark or "__pycache__" in f.parts or f.suffix==".pyc" or f.is_dir():
            continue
        if not f.is_file():
            raise SystemExit(f"unexpected entry in {base}")
        h.update(f.relative_to(base).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()

expected = fingerprint(src)
changes = []
for t in sorted(targets):
    if t.is_symlink() or (t.exists() and (not t.is_dir() or not (t/mark).is_file())):
        raise SystemExit(f"unmanaged destination {t}")
    if t.exists():
        actual = fingerprint(t)
        if actual != (t/mark).read_text().strip():
            raise SystemExit(f"local changes in {t}, move the folder aside before reinstalling")
        if actual == expected:
            print("Verified", t, expected)
            continue
    if a.check:
        raise SystemExit(f"missing or different copy at {t}")
    changes.append(t)
for t in changes:
    t.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=t.parent) as tmp:
        new = Path(tmp)/name
        old = Path(tmp)/"old"
        shutil.copytree(src, new, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if fingerprint(new) != expected:
            raise SystemExit("copy failed verification")
        (new/mark).write_text(expected+"\n")
        if t.exists():
            t.rename(old)
        try:
            new.rename(t)
        finally:
            if not t.exists() and old.exists():
                old.rename(t)
    print("Installed", t, expected)
PY
