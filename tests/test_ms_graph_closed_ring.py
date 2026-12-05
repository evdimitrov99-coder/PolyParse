"""ms_graph CLOSED_RING: a cyclic polymer drawn as a ring line around one bracket is labelled with the two
open ends '*' bonded to each other; read back with the flag on, the two end atoms are joined and the stars dropped (the unit
closed into a ring, the bracket over all of it). With the flag off nothing changes."""
import json
from pathlib import Path

import pytest
from rdkit import Chem

import train.ms_graph as mg

HERE = Path(__file__).parent
FX = json.loads((HERE / "ms_graph_closed_ring_V2Y-281-0000000.json").read_text(encoding="utf-8"))
TIE = json.loads((HERE / "ms_graph_tie_2c00023_si_fs6_1.json").read_text(encoding="utf-8"))
NAMES = ["", "single", "double", "triple", "aromatic", "solid wedge", "dashed wedge", "bracket in", "bracket out", "bracket shared"]


def _matrix(n, edges):
    e = [[0] * n for _ in range(n)]
    for u, v, t in edges:
        t = NAMES.index(t) if isinstance(t, str) else t
        e[u][v], e[v][u] = t, (11 - t if t > 4 else t)
    return e


@pytest.fixture
def ring():
    old = mg.CLOSED_RING
    def _set(on):
        mg.CLOSED_RING = bool(on)
    yield _set
    mg.CLOSED_RING = old


def _plain(cx):
    return Chem.MolToSmiles(Chem.MolFromSmiles(cx.split(" |")[0]))


def test_default_off():
    import os
    if os.environ.get("MS_CLOSED_RING") is None:
        assert mg.CLOSED_RING is False


def test_generator_ring_line(ring):
    sy, e = FX["symbols"], _matrix(len(FX["symbols"]), FX["edges"])
    ring(False)
    assert mg.to_cxsmiles(sy, e, FX["coords"]) == FX["cx_off"]      # OFF: the two stars stay, bonded to each other
    ring(True)
    on = mg.to_cxsmiles(sy, e, FX["coords"])
    assert on == FX["cx_on"]
    assert "*" not in on.split(" |")[0]
    assert _plain(on) == _plain(FX["gold"])                         # ON: the unit closed into the gold's ring


def test_no_star_star_bond_unchanged(ring):
    g = TIE["graph"]
    e = _matrix(len(g["symbols"]), g["bonds"])
    ring(False)
    off = mg.to_cxsmiles(g["symbols"], e, g["coords"])
    ring(True)
    assert mg.to_cxsmiles(g["symbols"], e, g["coords"]) == off


# ms_graph CLOSED_RUN: the ring line read as ONE bare '*' (or a run of them) closes the unit too,
# only when the star(s) are the unit's only outside neighbour; default OFF
RUN = json.loads((HERE / "ms_graph_closed_run_V2Z-282-0000004.json").read_text(encoding="utf-8"))


@pytest.fixture
def ringrun():
    old = (mg.CLOSED_RING, mg.CLOSED_RUN)
    def _set(ring, run):
        mg.CLOSED_RING, mg.CLOSED_RUN = bool(ring), bool(run)
    yield _set
    mg.CLOSED_RING, mg.CLOSED_RUN = old


def test_closed_run_default_off():
    import os
    if os.environ.get("MS_CLOSED_RUN") is None:
        assert mg.CLOSED_RUN is False


def test_closed_run_single_star(ringrun):
    g = RUN["graph"]
    e = _matrix(len(g["symbols"]), g["bonds"])
    ringrun(True, False)
    assert mg.to_cxsmiles(g["symbols"], e, g["coords"]) == RUN["cx_off"]   # OFF: the ring goes through a '*'
    ringrun(True, True)
    on = mg.to_cxsmiles(g["symbols"], e, g["coords"])
    assert on == RUN["cx_on"] and "*" not in on.split(" |")[0]
    assert _plain(on) == _plain(RUN["gold"])


def test_closed_run_needs_closed_ring(ringrun):
    g = RUN["graph"]
    e = _matrix(len(g["symbols"]), g["bonds"])
    ringrun(False, True)
    assert mg.to_cxsmiles(g["symbols"], e, g["coords"]) == RUN["cx_off"]
