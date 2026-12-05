"""A generic R group at a chain end counts as an open end.

Wraps polymer_eval.polymer._mark_r_groups: abbreviations are expanded first (RO, RS, RCO ... become atom + R), then a dummy
atom that the scorer counts as a generic R group (a label R, R1, R', Ar, X, Y, Z, Hal ..., a molfile R#, or a bare numbered
attachment point), bonded once and outside every repeat unit, becomes a plain open end '*' before scoring, in the gold and in
the reading. Strict: only next to an atom inside a repeat unit. Broad: any such atom of a polymer."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]   # the repository root
sys.path.insert(0, str(ROOT))
from rdkit import Chem  # noqa: E402
import polymer_eval.polymer as P  # noqa: E402

VERSION = "v2.1"
_ORIG = P._mark_r_groups
STATS = {"converted": 0, "mols": 0}
MODE = {"m": None}


def scorer_generic(a):
    """The test _mark_r_groups applies before it sets an atom to [1*] (a generic R group)."""
    if not P._r_label(a):
        return False
    lab = P._label(a)
    if lab is None:
        return a.GetIsotope() < 100
    return bool(lab == "R" or P.GENERIC.match(lab) or a.HasProp("_MolFileRLabel"))


def r_end_atoms(m, mode):
    srus = [g for g in Chem.GetMolSubstanceGroups(m) if g.HasProp("TYPE") and g.GetProp("TYPE") == "SRU"]
    if not srus:
        return []
    inside = set().union(*[set(g.GetAtoms()) for g in srus])
    out = []
    for a in m.GetAtoms():
        if a.GetAtomicNum() != 0 or a.GetDegree() != 1 or a.GetIdx() in inside:
            continue
        if not scorer_generic(a):
            continue
        nb = a.GetNeighbors()[0].GetIdx()
        if mode == "broad" or nb in inside:
            out.append(a.GetIdx())
    return out


def _wrapped(m):
    if m is not None and MODE["m"]:
        m = P._expand_superatoms(m)
        idx = r_end_atoms(m, MODE["m"])
        if idx:
            rw = Chem.RWMol(m)
            for i in idx:
                x = rw.GetAtomWithIdx(i)
                for p in ("molFileAlias", "dummyLabel", "atomLabel", "_MolFileRLabel"):
                    if x.HasProp(p):
                        x.ClearProp(p)
                x.SetIsotope(0)
            m = rw.GetMol()
            STATS["converted"] += len(idx)
            STATS["mols"] += 1
    return _ORIG(m)


def install(mode):
    MODE["m"] = mode
    P._mark_r_groups = _wrapped


def uninstall():
    MODE["m"] = None
    P._mark_r_groups = _ORIG
