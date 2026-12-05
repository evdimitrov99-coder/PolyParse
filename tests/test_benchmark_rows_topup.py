"""benchmark_rows with the Part A top-up: every crop screened "polymer" must be a top-up item of the
run's manifest (and the reverse), else the run is refused with the ids; a complete run gives the cell-weighted row."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "polymer_eval" / "benchmark_rows.py"


def _tree(tmp_path, n_poly_screened=3, n_topup_items=3, extra_unscreened=False, unscored=()):
    """A throwaway repo: modeling/polymer_eval/benchmark_rows.py, data/benchmark/manifest.parquet, a run, a screen."""
    root = tmp_path / "repo"
    (root / "modeling" / "polymer_eval").mkdir(parents=True)
    (root / "data" / "benchmark").mkdir(parents=True)
    shutil.copy(SRC, root / "modeling" / "polymer_eval" / "benchmark_rows.py")
    (root / "modeling" / "polymer_eval" / "__init__.py").write_text("", encoding="utf-8")
    man, scores = [], []
    for i in range(6):  # original items, two cells
        iid, lc = f"BM-{i + 1:04d}", ("mdpi" if i % 2 else "paywalled")
        man.append(dict(item_id=iid, publisher="MDPI" if lc == "mdpi" else "X", doi="10.3390/a" if lc == "mdpi" else "10.1/a",
                        stratum="caption_block", public=lc == "mdpi", topup=False, licence_class=lc, screen_id=""))
        scores.append(dict(model="m", id=iid, category="polymer" if i < 4 else "small", polymer_full="True",
                           core="True", exact="True"))
    for k in range(n_topup_items):  # top-up items in the run, from the first screened crops
        iid = f"BM-{401 + k:04d}"
        man.append(dict(item_id=iid, publisher="X", doi=f"10.2/{k}", stratum="caption_block", public=False, topup=True,
                        licence_class="paywalled", screen_id=f"PT-{k + 1:04d}"))
        if iid not in unscored:
            scores.append(dict(model="m", id=iid, category="polymer", polymer_full="False", core="True", exact="False"))
    if extra_unscreened:  # a top-up item whose crop was not screened polymer
        man.append(dict(item_id="BM-0499", publisher="X", doi="10.2/x", stratum="caption_block", public=False, topup=True,
                        licence_class="paywalled", screen_id="PT-0010"))
        scores.append(dict(model="m", id="BM-0499", category="polymer", polymer_full="False", core="True", exact="False"))
    pd.DataFrame(man).to_parquet(root / "data" / "benchmark" / "manifest.parquet")
    sd = tmp_path / "screen"
    sd.mkdir()
    pd.DataFrame({"screen_id": [f"PT-{k + 1:04d}" for k in range(10)], "stratum": "caption_block",
                  "licence_class": "paywalled"}).to_parquet(sd / "screen_manifest.parquet")
    with open(sd / "decisions.jsonl", "w", encoding="utf-8") as f:
        for k in range(10):
            f.write(json.dumps({"event": "tag", "screen_id": f"PT-{k + 1:04d}",
                                "tag": "polymer" if k < n_poly_screened else "not_polymer"}) + "\n")
    (tmp_path / "cell.json").write_text(json.dumps({"caption_block": {"mdpi": 10, "other_ccby": 0, "paywalled": 90}}),
                                        encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame(scores).to_csv(run / "scores.csv", index=False)
    (run / "scores.meta.json").write_text(json.dumps({"variant": "open-ch3-ends on"}), encoding="utf-8")
    pd.DataFrame({"id": [m["item_id"] for m in man]}).to_csv(tmp_path / "man.csv", index=False)
    (tmp_path / "sel.json").write_text(json.dumps({"pool_by_stratum": {"caption_block": 100}}), encoding="utf-8")
    cmd = [sys.executable, "-m", "polymer_eval.benchmark_rows", "--scores", str(run / "scores.csv"),
           "--manifest", str(tmp_path / "man.csv"), "--report", str(tmp_path / "sel.json"),
           "--variant", "open-ch3-ends on", "--cell-pool", str(tmp_path / "cell.json"), "--topup-screen", str(sd),
           "--bench-meta", str(root / "data" / "benchmark" / "manifest.parquet")]
    return subprocess.run(cmd, cwd=root / "modeling", capture_output=True, text=True), run


def test_complete_topup_gives_the_cell_row(tmp_path):
    r, run = _tree(tmp_path)
    assert r.returncode == 0, r.stderr
    rows = pd.read_csv(run / "benchmark_rows.csv")
    assert "weighted by cell (stratum x source group; ratio estimator)" in set(rows.row)
    assert "unweighted, every item counts 1" in set(rows.row)


def test_screened_polymer_missing_from_the_run_is_refused(tmp_path):
    r, _ = _tree(tmp_path, n_poly_screened=4, n_topup_items=3)  # PT-0004 screened polymer, no BM item
    assert r.returncode != 0 and "PT-0004" in (r.stderr + r.stdout)


def test_topup_item_not_screened_polymer_is_refused(tmp_path):
    r, _ = _tree(tmp_path, extra_unscreened=True)  # BM-0499 from PT-0010, screened not_polymer
    assert r.returncode != 0 and "BM-0499" in (r.stderr + r.stdout)


def test_topup_item_without_a_scores_row_is_refused(tmp_path):
    r, _ = _tree(tmp_path, unscored=("BM-0402",))  # in the manifest, screened polymer, but the model has no row
    assert r.returncode != 0 and "BM-0402" in (r.stderr + r.stdout) and "no scores row" in (r.stderr + r.stdout)
