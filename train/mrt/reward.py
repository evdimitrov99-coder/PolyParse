"""Reward of a reading against its label, for reward-based fine-tuning (mrt_train.py). Five parts, sum between 0 and 1:
  0.40 completely correct (polymer: repeat units, end groups and architecture; small molecule: exact match)
  0.25 similarity of atoms and bonds (polymer_eval.graded: mean of the atom F1 and the bond F1)
  0.20 attachment points of the repeat units (F1 of the atoms where the chain leaves a unit, and of the open ends)
  0.10 brackets and unit borders (scorer level "sru"; only for a reading with the right molecule)
  0.05 chemically valid
reward(gold_row, reading_cxsmiles) -> (total, parts). The levels come from dev_score.score_dev with its rules on (a generic
R group at a chain end is an open end, the repeat units of a network are trimmed to the main chain, onium text groups; open
chain ends drawn as carbons are read as open ends). REWARD_ARCH_BY_STRUCTURE=1: the architecture is compared on two axes
(topology, homopolymer or copolymer) with the gold structure; REWARD_DATIVE_SINGLE=1: dative bonds count as single bonds.
Both are set by mrt_train.py from its options. header() is the record of the scorer in use."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev_score as DS  # noqa: E402  (pins the scorer at import)
import scorer_pin as SP  # noqa: E402
import r_end  # noqa: E402
from rdkit import Chem  # noqa: E402
from polymer_eval.graded import graded  # noqa: E402
from polymer_eval import polymer as P  # noqa: E402

W = dict(exact=0.40, atoms=0.25, attach=0.20, brackets=0.10, valid=0.05)
# --arch_by_structure (mrt_train): the architecture part of polymer_full compares the reading's (topology, homo|copolymer)
# with those of the gold structure (arch2axis.py), not with the labeled class, so every label can earn the full reward. Read once from the environment (set by mrt_train before its pool starts). Default off.
import os as _os
ARCH_BY_STRUCTURE = _os.environ.get("REWARD_ARCH_BY_STRUCTURE", "0") == "1"
# --dative_single (mrt_train): DATIVE_AS_SINGLE in the reward
# (dative bonds of gold and reading count as single; a single-bonded metal ligand over its
# valence is sanitized as dative). Read once from the environment (set by mrt_train before its pool starts). Default off.
DATIVE_SINGLE = _os.environ.get("REWARD_DATIVE_SINGLE", "0") == "1"
_ready = False


def install():
    global _ready
    if not _ready:
        DS.set_onium(True)          # ONIUM on, labels installed before any scoring; NET_CUT / R_END_BROAD stay off
        P.OPEN_CH3_ENDS = True
        if DATIVE_SINGLE:
            assert DS.set_dative_single(True)
        _ready = True


def header():
    install()
    return SP.header("reward") + " | dev rules: broad (r_end v2.1, every item), net_cut (forgiving), onium" +         f" | arch_by_structure {ARCH_BY_STRUCTURE} | dative_single {DS.DEV_FLAGS['dative_single']}"


def _attach(cx):
    """Multiset of (element, degree, aromatic, charge, ring) of atoms inside a unit on a crossing bond, plus atoms
    bonded to a free open end outside all units."""
    try:
        m = P._mol(cx)
    except Exception:
        m = None
    if m is None:
        return None
    units = [set(g.GetAtoms()) for g in Chem.GetMolSubstanceGroups(m) if g.HasProp("TYPE") and g.GetProp("TYPE") == "SRU"]
    key = lambda a: (a.GetSymbol() if a.GetAtomicNum() else "R", a.GetDegree(), a.GetIsAromatic(), a.GetFormalCharge(), a.IsInRing())
    out = Counter()
    for u in units:
        for b in m.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if (i in u) != (j in u):
                out[("x",) + key(m.GetAtomWithIdx(i if i in u else j))] += 1
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0 and a.GetDegree() == 1 and not any(a.GetIdx() in u for u in units):
            out[("e",) + key(a.GetNeighbors()[0])] += 1
    return out


def _f1(g, p):
    if g is None or p is None:
        return 0.0
    if not g and not p:
        return 1.0
    return 2 * sum((g & p).values()) / (sum(g.values()) + sum(p.values()))


def reward(g, cx, alts=()):
    install()
    parts = dict(exact=0.0, atoms=0.0, attach=0.0, brackets=0.0, valid=0.0)
    if not cx:
        return 0.0, parts
    try:
        s, _ = DS.score_dev(g, cx, list(alts), broad=True, net_cut=True)
    except Exception:
        s = {}
    poly = g.get("category") == "polymer"
    if ARCH_BY_STRUCTURE and poly and s:
        import arch2axis as A2
        ok = A2.arch_ok(g["gold_smiles"], cx, by_structure=True)
        if ok is False and g.get("architecture") == "network":   # net_cut forgives -> trimmed gold vs trimmed reading
            import net_cut as NC
            try:
                ok = A2.arch_ok(NC.apply(g["gold_smiles"])[0], NC.apply(cx)[0], by_structure=True)
            except Exception:
                pass
        s = A2.apply(s, ok)
    parts["valid"] = float(bool(s.get("valid")))
    parts["exact"] = float(bool(s.get("polymer_full") if poly else s.get("exact")))
    r_end.install("broad")
    try:
        try:
            gr = graded(g["gold_smiles"], cx, True)
            parts["atoms"] = 0.5 * ((gr["atom_f1"] or 0) + (gr["bond_f1"] or 0))
        except Exception:
            pass
        if poly:
            parts["attach"] = _f1(_attach(g["gold_smiles"]), _attach(cx))
            parts["brackets"] = float(bool(s.get("exact")) and s.get("sru") is not False and bool(s.get("core", True)))
        else:  # small molecule: no units; attachment and brackets count as right when the molecule is right
            parts["attach"] = parts["brackets"] = parts["exact"]
    finally:
        r_end.uninstall()
    if parts["exact"]:
        parts.update(atoms=1.0, attach=1.0, brackets=1.0, valid=1.0)
    return sum(W[k] * v for k, v in parts.items()), parts
