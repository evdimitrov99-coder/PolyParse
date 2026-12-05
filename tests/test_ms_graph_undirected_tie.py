"""ms_graph UNDIRECTED_TIE: a bracket mark with no inside direction that _repair leaves
undecided takes the side that closes a lone bracket; when the side is unclear nothing changes. Default OFF."""
import json
from pathlib import Path

import pytest

import train.ms_graph as mg

NAMES = ["", "single", "double", "triple", "aromatic", "solid wedge", "dashed wedge", "bracket in", "bracket out", "bracket shared"]
FX = json.loads((Path(__file__).parent / "ms_graph_tie_2c00023_si_fs6_1.json").read_text(encoding="utf-8"))


def _decode(symbols, bonds, coords=None):
    n = len(symbols)
    e = [[0] * n for _ in range(n)]
    for u, v, name in bonds:
        t = NAMES.index(name)
        e[u][v], e[v][u] = t, (11 - t if t > 4 else t)
    return mg.to_cxsmiles(symbols, e, coords)


@pytest.fixture
def tie():
    old = mg.UNDIRECTED_TIE
    yield mg.set_undirected_tie
    mg.set_undirected_tie(old)


def test_default_off():
    import os
    if os.environ.get("MS_UNDIRECTED_TIE") is None:
        assert mg.UNDIRECTED_TIE is False


def test_2c00023_si_fs6_1(tie):
    g = FX["graph"]
    tie(False)
    off = _decode(g["symbols"], g["bonds"], g["coords"])
    assert off == FX["cx_off"]                      # flag OFF: the stored reading, byte for byte
    tie(True)
    on = _decode(g["symbols"], g["bonds"], g["coords"])
    assert on == FX["cx_on"] and on != off
    # OFF: the inner unit ran over the whole drawing (second Sgroup holds 50 atoms); ON: two closed units
    sg = lambda cx: [len(p.split(":")[1].split(",")) for p in cx.split("|")[1].split("Sg:")[1:]]
    assert max(sg(off)) > 40 and max(sg(on)) < 40


def test_unclear_stays_unchanged(tie, monkeypatch):
    # C0 [a] C1 [b] C2 [c] C3: a points into C1, c into C2, b has no direction and both sides touch two marks (a tie).
    # a and c already share one unit (C1-C2), so no bracket is alone: b's side is unclear and it stays dropped.
    symbols = ["C", "[Bkt]", "C", "[Bkt]", "C", "[Bkt]", "C"]
    bonds = [(0, 1, "single"), (1, 2, "solid wedge"), (2, 3, "single"), (3, 4, "single"), (5, 4, "solid wedge"), (5, 6, "single")]
    seen = []
    real = mg._repair

    def spy(crossing, undirected, *a):
        real(crossing, undirected, *a)
        seen.append(([x for x, _, _ in undirected], set(crossing)))
    monkeypatch.setattr(mg, "_repair", spy)
    tie(False)
    off = _decode(symbols, bonds)
    tie(True)
    on = _decode(symbols, bonds)
    assert on == off
    assert seen[1][0] == [3] and 3 not in seen[1][1]  # the tie path ran and left mark b undecided
