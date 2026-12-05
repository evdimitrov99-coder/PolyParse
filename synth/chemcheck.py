"""Chemical plausibility of the bonds that join building blocks (unit-unit, unit-end group,
unit-core, unit-side chain). Inside a block the chemistry is taken from the library as written;
only the junctions are new, and random joining can make bonds no real polymer has
(O-O and O-S in star polymers).

A junction is refused when
  - both atoms are heteroatoms (O-O peroxide, O-S, O-N, N-N, S-S, O-Br ...), except Si-O, P-O, P-N;
  - a carbonyl/thiocarbonyl carbon meets carbon or H (a ketone or aldehyde made at the joint:
    polyester and polyamide chains end and join through O or N), another carbonyl carbon, a halogen
    (acyl halide), an azide, a maleimide N, a nitroxide O (TEMPO) or a thiocarbonylthio S (RAFT);
  - a TEMPO nitroxide or a RAFT thiocarbonylthio end is not on an sp3 carbon (they only sit on
    the alkyl chain end of a radical polymerisation);
  - a halogen end group is not on carbon.
"""
from __future__ import annotations

from rdkit import Chem

ALLOWED_HETERO = ({"Si", "O"}, {"P", "O"}, {"P", "N"})
HALOGENS = {"F", "Cl", "Br", "I"}
METALS = {"Cu", "Zn", "Fe", "Ru", "Co", "Ni", "Pt", "Pd", "Ag", "Eu", "Tb", "Zr", "Ti"}


def _carbonyl(a) -> bool:
    return a.GetSymbol() == "C" and any(
        b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetSymbol() in ("O", "S") for b in a.GetBonds())


def _kind(a) -> str | None:
    s = a.GetSymbol()
    nbs = list(a.GetNeighbors())
    if s == "N" and any(n.GetSymbol() == "N" and n.GetFormalCharge() > 0 for n in nbs):
        return "azide"
    if s == "N" and a.IsInRing() and sum(_carbonyl(n) for n in nbs) >= 2:
        return "imide"
    if s == "O" and any(n.GetSymbol() == "N" for n in nbs):
        return "nitroxide"
    if s == "S" and any(n.GetSymbol() == "C" and any(b.GetBondType() == Chem.BondType.DOUBLE and
                                                     b.GetOtherAtom(n).GetSymbol() == "S" for b in n.GetBonds())
                        for n in nbs):
        return "thiocarbonylthio"
    return None


def _sp3_carbon(a) -> bool:
    return a.GetSymbol() == "C" and not a.GetIsAromatic() and a.GetHybridization() == Chem.HybridizationType.SP3


def junction_problem(m, i: int, j: int) -> str | None:
    """Why the bond i-j (a junction between two building blocks) is implausible, or None."""
    a, b = m.GetAtomWithIdx(i), m.GetAtomWithIdx(j)
    if 0 in (a.GetAtomicNum(), b.GetAtomicNum()):
        return None  # an open chain end
    if 1 in (a.GetAtomicNum(), b.GetAtomicNum()):
        x = b if a.GetAtomicNum() == 1 else a
        return "aldehyde at a joint" if _carbonyl(x) else None  # an H end group
    ea, eb = a.GetSymbol(), b.GetSymbol()
    metal = {ea, eb} & METALS
    if metal and ({ea, eb} - metal) <= {"N", "O", "S", "P", "C"}:
        return None  # coordination to a metal centre
    if ea != "C" and eb != "C" and {ea, eb} not in ALLOWED_HETERO:
        return f"{ea}-{eb} bond"
    for x, y in ((a, b), (b, a)):
        if _carbonyl(x):
            if _carbonyl(y):
                return "1,2-dicarbonyl"
            if y.GetSymbol() == "C" or y.GetAtomicNum() == 1:
                # a ketone or aldehyde made at the joint: polyester/polyamide chains end and join through
                # O or N (ester, acid, amide), not C(=O)-CH3 or C(=O)-H
                return "ketone/aldehyde at a joint"
            if y.GetSymbol() in HALOGENS:
                return "acyl halide"
            if _kind(y) in ("azide", "imide", "nitroxide", "thiocarbonylthio"):
                return f"acyl {_kind(y)}"
        if _kind(x) in ("nitroxide", "thiocarbonylthio") and not _sp3_carbon(y):
            return f"{_kind(x)} not on an sp3 carbon"
        if x.GetSymbol() in HALOGENS and y.GetSymbol() != "C":
            return "halogen on a heteroatom"
    return None


def junction_score(m, i: int, j: int) -> int:
    """How typical a (plausible) junction is in real polymers, used to choose which way round a unit
    is joined: ester/amide/carbamate joints (macroinitiator ring-opening, coupling) score highest,
    C-C, ether, amine and thioether joints are ordinary, a ketone or aldehyde made at the joint is
    rare (PEG-O-C(=O)-PCL, not PEG-CH2-C(=O)-PCL or PEG-O-CH2-PCL)."""
    a, b = m.GetAtomWithIdx(i), m.GetAtomWithIdx(j)
    for x, y in ((a, b), (b, a)):
        if _carbonyl(x):
            if y.GetSymbol() in ("O", "N"):
                return 2
            if y.GetAtomicNum() == 1:
                return -1
            return -2
    return 1


def best_orientation_score(m, bonds) -> int:
    return sum(junction_score(m, i, j) for i, j in bonds)


def check_junctions(m, bonds) -> None:
    """Raise ValueError on the first implausible junction (the generator then skips the sample)."""
    for i, j in bonds:
        why = junction_problem(m, i, j)
        if why:
            raise ValueError(f"implausible junction: {why}")


def tag_junctions(m, prop: str = "tag"):
    """Bonds between atoms that came from different building blocks (atoms carry `prop`)."""
    out = []
    for b in m.GetBonds():
        x, y = b.GetBeginAtom(), b.GetEndAtom()
        if x.HasProp(prop) and y.HasProp(prop) and x.GetProp(prop) != y.GetProp(prop):
            out.append((x.GetIdx(), y.GetIdx()))
    return out
