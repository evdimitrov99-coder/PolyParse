"""an item flagged arch_not_drawn is scored on the structure only, in its own summary row."""
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_flagged_item_scores_structure_only(tmp_path):
    man = tmp_path / "m.csv"
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "gold_smiles", "category", "architecture", "arch_not_drawn"])
        w.writerow(["A", "OCC(O)CO", "polymer", "dendritic_hyperbranched", "true"])
        w.writerow(["B", "*CC(*)c1ccccc1 |Sg:n:1,2,4,5,6,7,8,9:n:ht:::|", "polymer", "homopolymer", ""])
    runs = tmp_path / "runs"
    runs.mkdir()
    with open(runs / "m1.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(dict(id="A", smiles="OCC(O)CO")) + "\n")
        f.write(json.dumps(dict(id="B", smiles="*CC(*)c1ccccc1 |Sg:n:1,2,4,5,6,7,8,9:n:ht:::|")) + "\n")
    subprocess.run([sys.executable, "-m", "polymer_eval.evaluate", "--manifest", str(man), "--runs", str(runs)],
                   cwd=ROOT, check=True, capture_output=True)
    rows = {r["id"]: r for r in csv.DictReader(open(runs / "scores.csv", encoding="utf-8"))}
    assert rows["A"]["category"] == "polymer_arch_not_drawn"
    assert rows["A"]["exact"] == "True" and rows["A"]["architecture"] == "" and rows["A"]["polymer_full"] == ""
    assert rows["B"]["category"] == "polymer" and rows["B"]["polymer_full"] == "True"


def test_block_and_random_are_one_class():
    sys.path.insert(0, str(ROOT))
    from polymer_eval.score import score
    from runners.vlm import to_cxsmiles
    blk = to_cxsmiles("*{CC(c1ccccc1)}n{CC(C(=O)OC)}m*")
    s = score(blk, blk, "polymer", "random_alternating")
    assert s["architecture"] is True
    s = score(blk, "*CC(*)c1ccccc1 |Sg:n:1,2,3,4,5,6,7,8:n:ht:::|", "polymer", "block")
    assert s["architecture"] is False  # a homopolymer is still not a copolymer
