#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
trap 'python3 -c "import shutil,sys;shutil.rmtree(sys.argv[1])" "$work"' EXIT
for tool in adapters allocate calibrate layer machine pack precision quality quant; do python3 "scripts/$tool.py" --self-test; done
python3 scripts/machine.py budget templates/shared-memory.json > "$work/shared"
grep -q '"fits": true' "$work/shared"
if python3 -c 'import torch, transformers, safetensors' 2>"$work/error"; then
    (cd tests && python3 -W ignore -m unittest test_requant)
else
    echo "NOT RUN: the tests of requant.py. $(tail -n 1 "$work/error"). python3 -m pip install -r requirements-models.txt" >&2
fi
python3 scripts/quant.py run toy "$work/moe" --budget 26000 --bits 3,4,5,8 --worker 0/2 --save-rows
test ! -e "$work/moe/pack/manifest.json"
python3 scripts/quant.py run toy "$work/moe" --budget 26000 --bits 3,4,5,8
python3 scripts/quant.py run dense-toy "$work/dense" --budget 9800 --bits 3,4,8,9
python3 scripts/quant.py verify "$work/moe/pack"
python3 scripts/quant.py run toy "$work/moe" --budget 26000 --bits 3,4,5,8
python3 - "$work" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for name, count, fixed, budget in [('moe',8,9216,26000), ('dense',2,8192,9800)]:
    pack = root/name/'pack'
    m = json.loads((pack/'manifest.json').read_text())
    assert m['fixed_bytes']==fixed and len(m['records'])==count
    size = fixed
    for item in m['records']:
        data = (pack/item['file']).read_bytes()
        assert hashlib.sha256(data).hexdigest()==item['sha256']
        # Each toy matrix is 32 x 32. One factor byte and four power bytes per row.
        assert len(data)==(3 if name=='moe' else 1)*(128*item['bits']+160)
        size += len(data)
    assert size==m['weight_bytes']<=budget
    report = json.loads((root/name/'report.json').read_text())
    assert set(report['by_kind'])=={'verse','prose'} and report['floor']
    assert set(report['mean'])=={'agreement','clear_miss','kl'}
    assert 0 < report['mean']['kl'] and 0 <= report['mean']['clear_miss'] <= 1-report['mean']['agreement']+1e-10
    if name=='moe':
        assert len({r['bits'] for r in m['records']})>1
        (pack/m['records'][0]['file']).write_bytes(b'!')
PY
if python3 scripts/quant.py verify "$work/moe/pack" >"$work/error" 2>&1; then exit 1; fi
grep -i checksum "$work/error"
if python3 scripts/quant.py run toy "$work/short" --budget 22271 >"$work/error" 2>&1; then exit 1; fi
grep -i infeasible "$work/error"
proof=(python3 scripts/quant.py run toy "$work/proof" --bits 3,4,5,8 --budget 26000)
receipt=$("${proof[@]}" --register templates/rule.json)
test ! -e "$work/proof/report.json"
test "$receipt" = "$(python3 scripts/quality.py "$work/proof" --rule templates/rule.json --register)"
status=0
"${proof[@]}" --check "$receipt-changed" 2>"$work/error" || status=$?
test "$status" = 3
grep -i inconclusive "$work/error"
test ! -e "$work/proof/report.json"
status=0
"${proof[@]}" --check "$receipt" || status=$?
test "$status" = 3
grep -q 'prose has too few texts' "$work/proof/report.json"
grep -q 'verse has too few texts' "$work/proof/report.json"
echo "CPU acceptance passed for both toy models, restart, damaged pack and impossible budget"
if [[ $# -eq 0 ]]; then exit 0; fi
[[ $# == 2 && $1 == --mixtral ]]
model=$2
(
    cd "$model"
    echo 'c67371ef508c3f071a4dc598fe263aa3058c02af631bd5c2dfedb1dae2387ee3  model.safetensors' | sha256sum -c -
)
python3 scripts/quant.py run mixtral "$work/live" --checkpoint "$model" --bits 3,4,8 --budget 2500000 --save-rows
python3 scripts/quant.py verify "$work/live/pack"
python3 - "$work/live" <<'PY'
from pathlib import Path
import sys, json
import numpy as np
root = Path(sys.argv[1])
manifest = json.loads((root/"pack/manifest.json").read_text())
# TinyMoE has three layers, four experts per layer and two selections per row.
assert len(manifest["records"]) == 12
assert len({r["bits"] for r in manifest["records"]}) > 1
fixed = 4 * (1952128 - 12 * 3 * 128 * 352)
assert fixed == manifest["fixed_bytes"]
size = fixed
for record in manifest["records"]:
    expected = 3*128*352*record["bits"]//8 + 3*128*352//32 + 4*(352+352+128)
    assert (root/"pack"/record["file"]).stat().st_size == expected
    size += expected
assert size == manifest["weight_bytes"] <= 2500000
for layer in range(3):
    for split in ("fit", "judge"):
        for kind in ("prose", "verse"):
            with np.load(root/"rows"/f"L{layer:02d}-{kind}.{split}.npz") as rows:
                n = len(rows["x"])
                assert n and rows["ids"].shape == (n, 2)
                assert (rows["ids"][:,0] != rows["ids"][:,1]).all()
                np.testing.assert_allclose(rows["weights"].sum(1), 1., atol=2e-7)
                hits = np.bincount(rows["ids"].ravel(), minlength=4)
                for e in range(4):
                    receipt = root/"candidates"/f"L{layer:04d}-E{e:04d}-4.json"
                    assert json.loads(receipt.read_text())[split][kind]["hits"] == hits[e]
r = json.loads((root/"report.json").read_text())
assert all(row["texts"] == 2 and row["ci95"] for row in r["by_kind"].values())
assert r["mean"]["kl"] > 0 and 0 < r["mean"]["agreement"] < 1
print("Verified trained Mixtral routes and records")
PY
python3 scripts/quant.py bundle "$model" "$work/live/pack" "$work/bundle"
python3 scripts/quant.py expand "$work/bundle" "$work/expanded"
PYTHONPATH="scripts${PYTHONPATH:+:$PYTHONPATH}" python3 - "$model" "$work" <<'PY'
from pathlib import Path
import sys, numpy as np
from adapters import Mixtral
from pack import verify
from calibrate import SAMPLE, read
base, root = map(Path, sys.argv[1:])
a = Mixtral(base)
verify(root/"live/pack", a)
b = Mixtral(root/"expanded")
assert sum(f.stat().st_size for f in (root/"bundle").rglob("*") if f.is_file()) < 7808512
for name, weight in a.model.state_dict().items():
    np.testing.assert_array_equal(weight.numpy(), b.model.state_dict()[name].numpy())
for doc in read(SAMPLE):
    np.testing.assert_array_equal(a.run(doc.text), b.run(doc.text))
print("Expanded Mixtral reproduces every weight and every logit on all eight texts")
PY
