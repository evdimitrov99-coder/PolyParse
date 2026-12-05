"""MolScribe labels (synth/ms_label.py) read back by train/ms_graph.py give the image's own polymer:
a model that reproduced the label perfectly would score full marks (dendrimers drawn without
brackets aside)."""
import random

import numpy as np

from polymer_eval.score import score
from synth import generate as G
from synth.ms_label import _ATOM, _TOKENS
from train.ms_graph import to_cxsmiles


def _matrix(ms):
    symbols = [t for t in _TOKENS.findall(ms["smiles"]) if _ATOM.match(t)]
    e = np.zeros((len(symbols), len(symbols)), dtype=int)
    for u, v, t in ms["edges"]:
        e[u, v], e[v, u] = t, (11 - t if t > 4 else t)
    return symbols, e


def test_round_trip():
    rng = random.Random(5)
    n_ok = 0
    for _ in range(30):
        img, cx, arch, meta, style = G.sample_any(rng, 0.45)
        ms = G.molscribe_label(style.pop("_graph", None), img.size)
        if "smiles" not in ms:
            continue
        assert len(ms["coords"]) == len(_matrix(ms)[0])
        assert all(0 <= x <= 1 and 0 <= y <= 1 for x, y in ms["coords"])
        s = score(cx, to_cxsmiles(*_matrix(ms), ms["coords"]), "polymer", arch)
        assert s["core"], (cx, ms["smiles"])
        if meta.get("subtype") != "dendrimer":
            assert s["sru"] and s["architecture"], (arch, cx, ms["smiles"])
        n_ok += 1
    assert n_ok >= 20


def test_brackets_and_word():
    # *-[CH2-CH(Ph)]-[CH2-CH(CO2Me)]-* statistical: two units sharing a bond, 'co' between them
    symbols = ["*", "[Bkt]", "C", "C", "C", "[Bkt]", "[Bkt]", "C", "C", "C", "[Bkt]", "*", "[co]"]
    e = np.zeros((13, 13), dtype=int)
    for u, v in [(0, 1), (2, 3), (3, 4), (7, 8), (8, 9), (5, 6), (10, 11)]:
        e[u, v] = e[v, u] = 1
    for b, inside in [(1, 2), (5, 4), (6, 7), (10, 9)]:
        e[b, inside], e[inside, b] = 5, 6
    e[1, 2] = 5
    e[4, 5], e[5, 4] = 6, 5
    cx = to_cxsmiles(symbols, e)
    assert cx.count("Sg:n") == 2 and "Sg:ran" in cx, cx


def test_bracket_on_double_bond_round_trips():
    """A ROMP chain end (=*): the bracket sits on a double bond; token mode keeps the order."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from train.polymerlit_labels import label_cx
    from train.ms_graph import to_cxsmiles
    from synth.ms_label import _TOKENS, _ATOM
    from polymer_eval import score
    cx = "*=CC1CC(C=*)C2C(=O)N(CCN)C(=O)C12 |Sg:n:1,2,3,4,5,7,8,9,10,11,12,13,14,15,16:n:ht:::|"
    ms = label_cx(cx)
    sym = [t for t in _TOKENS.findall(ms["smiles"]) if _ATOM.match(t)]
    E = [[0] * len(sym) for _ in sym]
    for a, b, t in ms["edges"]:
        E[a][b], E[b][a] = t, {5: 6, 6: 5}.get(t, t)
    s = score(cx, to_cxsmiles(sym, E, None), "polymer", "homopolymer")
    assert s["exact"] and s["polymer_full"]
