"""The headline is unweighted, every item counts 1. The math on a toy table, and the row in a full benchmark_rows
run (the toy tree)."""
import importlib.util
from pathlib import Path

import pandas as pd

from polymer_eval import benchmark_rows as BR


def _row(cat, full="", core="", capped="", exact=""):
    return dict(category=cat, polymer_full=full, core=core, core_capped=capped, exact=exact)


def _toy():
    rows = []
    for i in range(10):  # 10 polymers: 4 fully right, 7 core, 8 core_capped; the last one has empty cells
        e = i == 9
        rows.append(_row("polymer", "" if e else str(i < 4), "" if e else str(i < 7), "" if e else str(i < 8), "" if e else "False"))
    rows += [_row("small", exact=str(i < 3)) for i in range(5)]  # 5 small, 3 exact
    rows.append(_row("markush", exact="True"))  # neither polymer nor small: not in the row
    return rows


def test_each_item_counts_one():
    r = BR.unweighted_row(_toy())
    assert (r["k_polymer_full"], r["n_polymer"], r["polymer_full"]) == (4, 10, 0.4)
    assert (r["k_core_strict"], r["core_strict"]) == (7, 0.7)
    assert (r["k_core_capped"], r["core_capped"]) == (8, 0.8)
    assert (r["k_small_exact"], r["n_small"], r["small_exact"]) == (3, 5, 0.6)


def test_no_weights_order_and_cells_do_not_matter():
    a = BR.unweighted_row(_toy())
    b = BR.unweighted_row(list(reversed(_toy())))
    assert {k: a[k] for k in a if not k.startswith(("ci95", "wilson"))} == {k: b[k] for k in b if not k.startswith(("ci95", "wilson"))}


def test_wilson_known_values():
    lo, hi = BR.wilson(4, 10)
    assert (round(lo, 3), round(hi, 3)) == (0.168, 0.687)
    lo, hi = BR.wilson(0, 10)
    assert lo == 0.0 and round(hi, 3) == 0.278
    assert BR.wilson(0, 0) is None
    assert BR.unweighted_row(_toy())["wilson95_polymer_full"] == "0.168-0.687"


def test_bootstrap_is_seeded_and_brackets_the_rate():
    v = [1] * 4 + [0] * 6
    assert BR.boot_ci(v) == BR.boot_ci(v)
    lo, hi = BR.boot_ci(v)
    assert lo < 0.4 < hi
    assert BR.boot_ci([1] * 5) == (1.0, 1.0)
    assert BR.boot_ci([]) is None


def test_headline_row_in_a_full_run(tmp_path):
    spec = importlib.util.spec_from_file_location("topup", Path(__file__).with_name("test_benchmark_rows_topup.py"))
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    r, run = T._tree(tmp_path)  # 4 original polymers fully right, 3 top-up polymers wrong, 2 small exact
    assert r.returncode == 0, r.stderr
    rows = pd.read_csv(run / "benchmark_rows.csv")
    h = rows[rows.row == BR.HEADLINE_54].iloc[0]
    assert (h.k_polymer_full, h.n_polymer, h.polymer_full) == (4, 7, round(4 / 7, 4))
    assert (h.k_core_strict, h.core_strict) == (7, 1.0)
    assert (h.k_small_exact, h.n_small) == (2, 2)
    assert BR.WEIGHTED_36 in set(rows.row)  # the weighted estimator stays, for the record
    assert rows.row.iloc[0] == BR.HEADLINE_54  # the headline is the first row of the model
