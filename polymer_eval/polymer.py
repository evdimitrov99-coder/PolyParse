"""Polymer-aware reading and comparison of OCSR outputs.

A structure string (SMILES, CXSMILES with SRU/COP Sgroups, or SMILES whose chain
ends are drawn as `*`) is split into:
  - repeat units (SRUs), each a SMILES with `*` at the bracket-crossing bonds,
  - end groups (fragments outside every SRU bracket), with `*` where they attach,
  - the "core": every real atom with all `*` removed (brackets ignored).

Two repeat units are the same polymer when they differ only by frame shift
(*OCC* = *CCO*), direction, or by writing the unit two or more times (*CC* =
*CCCC*). This is checked by comparing frame-shift-invariant keys of k copies, with k chosen so both sides have
the same size (see frame_key).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from math import gcd

import re

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
_KEEP_H = Chem.SmilesParserParams()
_KEEP_H.removeHs = False

POLYMER_SG_TYPES = {"SRU", "COP", "MON", "MER", "GRA", "CRO", "ANY"}
MAX_UNIT_ATOMS = 120  # repeat units whose common multiple is larger are not compared


@dataclass
class Polymer:
    ok: bool
    srus: list[str] = field(default_factory=list)       # canonical, with *
    end_groups: list[str] = field(default_factory=list)  # canonical, with *
    core: str | None = None                              # canonical, no *
    copolymer_type: str | None = None                    # ran / alt / blk from a COP Sgroup
    sru_atoms: list[frozenset] = field(default_factory=list)  # atoms of each SRU (nesting = graft)
    junctions: list[int] = field(default_factory=list)  # per piece outside the brackets: SRUs bonded to it
    n_stars: int = 0
    cyclic: bool = False  # brackets only on ring bonds and no open chain end: a cyclic polymer
    # tadpole / cyclic brush: a top-level bracket with a variable label (n, x ...; a fixed count is a
    # core) closes a macrocycle through its crossing bonds (a ring inside a unit never crosses its bracket), and
    # everything else is linear: tails or side chains (no bracket with 3+ crossing bonds, no other top-level bracket
    # crossing a ring bond). Crosslinks, AB2 branching and fixed-count cores keep their old class.
    cyclic_backbone: bool = False
    closed: bool = False  # a bracket closed onto itself (a ring line around the bracket, the unit closed into a ring)
    core_closed: frozenset = frozenset()  # the unit's head-to-tail dimer closed into a ring (frame-free core), per pair of ends
    closed_src: object = field(default=None, compare=False, repr=False)  # the molecule closed_cores_of works on (lazy)
    sru_labels: list[str] = field(default_factory=list)  # the count written at each bracket (n, x, 1-x, 10 ...)
    sru_open: list[int] = field(default_factory=list)    # crossing bonds of each SRU that end in an open '*'
    sru_methylene: list[bool] = field(default_factory=list)  # the SRU is a (CH2)k spacer run
    sru_rungs: list[int] = field(default_factory=list)   # crossing bonds that are ring bonds into another SRU (ladder rungs)
    sru_pendant: list[bool] = field(default_factory=list)  # nested inside another SRU, off that SRU's backbone (a side chain)
    error: str | None = None


_ENTITIES = (("&amp;#39;", "'"), ("&amp;apos;", "'"), ("&#39;", "'"), ("&apos;", "'"), ("′", "'"),
             ("″", "''"), ("’", "'"))


def _unescape(s: str) -> str:
    """Escaped apostrophes and unicode primes in labels (R&#39;, R′, R″) become ',
    before RDKit splits the $...$ labels on ';' and before the R regex is applied."""
    for a, b in _ENTITIES:
        s = s.replace(a, b)
    return s


def _mol(s: str):
    if not s or not isinstance(s, str):
        return None
    s = _unescape(s.strip())
    m = Chem.MolFromSmiles(s, _KEEP_H)  # an explicit H end group can close an SRU bracket
    if m is None and " |" in s:  # a broken extension block should not hide a readable SMILES
        m = Chem.MolFromSmiles(s.split(" |")[0], _KEEP_H)
    return _mark_r_groups(_ionic(_text_charge(_normalise_output(m)))) if m is not None else None


IONIC_METALS = {"Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba"}


def _normalise_output(m):
    """General output rules (from PolymerScribe's molfiles, applied to every model and gold):
    a dummy atom whose molfile alias is '*', or whose label is MarkushGlyph's "_AP", is a plain open end '*' (not an R
    group); a GEN Sgroup that crosses bonds
    (a bracket written without a subscript) is an SRU with an empty label."""
    star_alias = [a for a in m.GetAtoms() if a.GetAtomicNum() == 0 and a.HasProp("molFileAlias")
                  and a.GetProp("molFileAlias").strip() == "*"
                  and not (a.HasProp("atomLabel") and a.GetProp("atomLabel") not in ("", "*"))
                  and (not a.HasProp("dummyLabel") or a.GetProp("dummyLabel") in ("", "*", "R"))]
    # MarkushGlyph's documented token for a bare attachment point: "_AP" is an open end '*', not an R group
    star_alias += [a for a in m.GetAtoms() if a.GetAtomicNum() == 0 and a not in star_alias
                   and any(a.HasProp(p_) and a.GetProp(p_).strip() == "_AP" for p_ in ("atomLabel", "dummyLabel"))]
    groups = list(Chem.GetMolSubstanceGroups(m))
    gen = []
    for k, g in enumerate(groups):
        if g.GetProp("TYPE") == "GEN":
            at = set(g.GetAtoms())
            if at and any((b.GetBeginAtomIdx() in at) != (b.GetEndAtomIdx() in at) for b in m.GetBonds()):
                gen.append(k)
    if not star_alias and not gen:
        return m
    rw = Chem.RWMol(m)
    for a in star_alias:
        x = rw.GetAtomWithIdx(a.GetIdx())
        for prop in ("molFileAlias", "dummyLabel", "atomLabel", "_MolFileRLabel"):
            if x.HasProp(prop):
                x.ClearProp(prop)
        x.SetIsotope(0)
    if gen:
        Chem.ClearMolSubstanceGroups(rw)
        for k, g in enumerate(groups):
            if k in gen:
                n = Chem.CreateMolSubstanceGroup(rw, "SRU")
                for i in g.GetAtoms():
                    n.AddAtomWithIdx(i)
                for i in g.GetBonds():
                    n.AddBondWithIdx(i)
                n.SetProp("LABEL", "")
                n.SetProp("CONNECT", "ht")
            else:
                Chem.AddMolSubstanceGroup(rw, g)
    return rw.GetMol()


def _ionic(m):
    """An alkali/alkaline-earth metal bonded to O, N or S written as the ion pair (COONa = COO- Na+),
    so both ways of drawing a salt compare equal."""
    pairs = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()
             if {b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()} & IONIC_METALS
             and {b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()} & {"O", "N", "S"}
             and b.GetBondType() == Chem.BondType.SINGLE]
    if not pairs:
        return m
    rw = Chem.RWMol(m)
    for i, j in pairs:
        metal, het = (i, j) if rw.GetAtomWithIdx(i).GetSymbol() in IONIC_METALS else (j, i)
        rw.RemoveBond(i, j)
        for k, dq in ((metal, 1), (het, -1)):
            a = rw.GetAtomWithIdx(k)
            a.SetFormalCharge(a.GetFormalCharge() + dq)
            a.SetNoImplicit(True)
            a.SetNumExplicitHs(0)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return m
    return out


_G = re.compile(r"<g>(.*?)</g>", re.DOTALL)


def _from_esmiles(s: str):
    """MolParser E-SMILES 2.0 (`SMILES<sep>...`) -> mol with SRU Sgroups.
    A local repeat `<g>[INNER:OUTER]:...:|Sg:n|</g>` is the atoms reached from the inner
    ports without crossing a port bond; a top-level `|Sg:n|` makes every real atom the SRU."""
    smi, _, ext = _unescape(s).partition("<sep>")
    m = Chem.MolFromSmiles(smi.strip(), _KEEP_H)
    if m is None:
        return None
    # <a>i:label</a> atom labels (SO2Cl, R ...) go through the same abbreviation / R-group
    # path as CXSMILES labels, instead of staying bare open ends
    for i, lab in re.findall(r"<a>\s*(\d+)\s*:\s*([^<]*?)\s*</a>", ext):
        i = int(i)
        if i < m.GetNumAtoms() and m.GetAtomWithIdx(i).GetAtomicNum() == 0 and lab:
            m.GetAtomWithIdx(i).SetProp("dummyLabel", lab)
    groups = []
    for body in _G.findall(ext):
        ports = [(int(i), int(o)) for i, o in re.findall(r"\[(\d+):(\d+)\]", body)]
        label = re.search(r"\|Sg:([^|]*)\|", body)
        if not ports or any(max(i, o) >= m.GetNumAtoms() for i, o in ports):
            continue
        cut = {frozenset(p) for p in ports}
        seen, todo = {i for i, _ in ports}, [i for i, _ in ports]
        while todo:
            a = todo.pop()
            for nb in m.GetAtomWithIdx(a).GetNeighbors():
                j = nb.GetIdx()
                if j not in seen and frozenset((a, j)) not in cut:
                    seen.add(j)
                    todo.append(j)
        groups.append((seen, label.group(1) if label else "n"))
    top = re.search(r"\|Sg:([^|]*)\|", _G.sub("", ext))
    if top and not groups:
        atoms = {a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() != 0 or a.HasProp("dummyLabel")}
        # With one open end and the whole drawing as one unit, the
        # chain's other end is the unlabelled, non-aromatic degree-1 carbon farthest from that end; if it is the only
        # one at that distance it is left out of the unit, and the open-ch3-ends rule then reads it. Variant on only.
        if OPEN_CH3_ENDS:
            stars = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0 and not a.GetIsotope() and a.GetDegree() == 1
                     and (not a.HasProp("dummyLabel") or a.GetProp("dummyLabel") in ("", "*"))]
            if len(stars) == 1:
                dist = Chem.GetDistanceMatrix(m)[stars[0]]
                cands = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 6 and not a.GetIsAromatic()
                         and a.GetDegree() == 1 and not a.HasProp("dummyLabel") and not a.HasProp("atomLabel")
                         and dist[a.GetIdx()] < 1e6]
                if cands:
                    far = max(dist[c] for c in cands)
                    top_c = [c for c in cands if dist[c] == far]
                    if len(top_c) == 1:
                        atoms.discard(top_c[0])
        groups.append((atoms, top.group(1)))
    rw = Chem.RWMol(m)
    for atoms, label in groups:
        g = Chem.CreateMolSubstanceGroup(rw, "SRU")
        for i in sorted(atoms):
            g.AddAtomWithIdx(i)
        g.SetProp("LABEL", label)
    return _mark_r_groups(_ionic(_text_charge(_normalise_output(rw.GetMol()))))


def _canon(m) -> str | None:
    """Canonical SMILES without stereo; isotopes stay, because an R group is kept as [1*]."""
    try:
        h = Chem.Mol(m)
        # without its brackets: RDKit keeps an H that is on a bracket's crossing bond, and which bond it
        # records as the crossing one depends on the atom order in the CXSMILES
        Chem.ClearMolSubstanceGroups(h)
        h = Chem.RemoveHs(h, sanitize=False)
        Chem.RemoveStereochemistry(h)
        return Chem.MolToSmiles(h)
    except Exception:
        return None


def _r_label(atom) -> bool:
    """A dummy atom that stands for a substituent (R, R1, Ar, X ... from an atom label, an isotope
    [k*] or a molfile R#), not for a chain end or bracket."""
    if atom.GetAtomicNum() != 0:
        return False
    if atom.GetIsotope():
        return True
    for prop in ("atomLabel", "dummyLabel", "_MolFileRLabel"):
        if atom.HasProp(prop) and atom.GetProp(prop) not in ("", "*"):
            return True
    return False


# abbreviations models write as atom labels ($NO2$, $Ph$, $C8H17$ ...): expanded before scoring,
# so that a correct reading is not counted wrong; only generic labels (R, R1, X, Ar ...) stay R groups
SUPERATOMS = {
    "Me": "C", "Et": "CC", "Pr": "CCC", "nPr": "CCC", "iPr": "C(C)C", "Bu": "CCCC", "nBu": "CCCC",
    "iBu": "CC(C)C", "sBu": "C(C)CC", "tBu": "C(C)(C)C", "t-Bu": "C(C)(C)C", "Ph": "c1ccccc1", "Bn": "Cc1ccccc1",
    "Bz": "C(=O)c1ccccc1", "Ac": "C(C)=O", "OAc": "OC(C)=O", "OMe": "OC", "MeO": "OC", "OEt": "OCC", "EtO": "OCC",
    "OPh": "Oc1ccccc1", "OBn": "OCc1ccccc1", "OH": "O", "HO": "O", "NH2": "N", "H2N": "N", "NHAc": "NC(C)=O",
    "NO2": "[N+](=O)[O-]", "O2N": "[N+](=O)[O-]", "CN": "C#N", "NC": "C#N", "CF3": "C(F)(F)F", "F3C": "C(F)(F)F",
    "COOH": "C(=O)O", "CO2H": "C(=O)O", "HOOC": "C(=O)O", "COOMe": "C(=O)OC", "CO2Me": "C(=O)OC",
    "MeO2C": "C(=O)OC", "CO2Et": "C(=O)OCC", "COOEt": "C(=O)OCC", "EtO2C": "C(=O)OCC", "CHO": "C=O",
    "SO3H": "S(=O)(=O)O", "Ts": "S(=O)(=O)c1ccc(C)cc1", "Boc": "C(=O)OC(C)(C)C",
    "TMS": "[Si](C)(C)C", "TBS": "[Si](C)(C)C(C)(C)C", "N3": "N=[N+]=[N-]", "SH": "S", "SMe": "SC",
    "NMe2": "N(C)C", "Me2N": "N(C)C", "NEt2": "N(CC)CC", "Py": "c1ccncc1",
    "OCH3": "OC", "H3CO": "OC", "CH3O": "OC", "CH3": "C", "H3C": "C",
    "C6H5": "c1ccccc1", "H5C6": "c1ccccc1", "C6H11": "C1CCCCC1", "Cy": "C1CCCCC1", "Ms": "S(C)(=O)=O",
    "Tf": "S(=O)(=O)C(F)(F)F", "OTs": "OS(=O)(=O)c1ccc(C)cc1", "OTf": "OS(=O)(=O)C(F)(F)F", "Fmoc": "C(=O)OCC1c2ccccc2-c2ccccc21",
    "Cbz": "C(=O)OCc1ccccc1", "CH2OH": "CO", "HOCH2": "CO", "COCH3": "C(C)=O", "SCH3": "SC", "N(CH3)2": "N(C)C",
    "(CH3)2N": "N(C)C", "C2H5": "CC", "H5C2": "CC", "OC2H5": "OCC", "C2H5O": "OCC", "CO2CH3": "C(=O)OC", "COOCH3": "C(=O)OC",
    "CH3OOC": "C(=O)OC", "COOC2H5": "C(=O)OCC", "CO2C2H5": "C(=O)OCC", "NHCH3": "NC", "OCOCH3": "OC(C)=O",
    # audit of the second-stage model's dev readings: labels it writes that were left unexpanded
    "SiMe3": "[Si](C)(C)C", "Me3Si": "[Si](C)(C)C", "Si(CH3)3": "[Si](C)(C)C", "OTMS": "O[Si](C)(C)C",
    "TMSO": "O[Si](C)(C)C", "OSiMe3": "O[Si](C)(C)C", "SO2Cl": "S(=O)(=O)Cl", "ClO2S": "S(=O)(=O)Cl",
    "SO2C1": "S(=O)(=O)Cl", "SO2NH2": "S(=O)(=O)N", "CH2CF3": "CC(F)(F)F", "CF3CH2": "CC(F)(F)F",
    "OCF3": "OC(F)(F)F", "C6F5": "c1c(F)c(F)c(F)c(F)c1F", "CH2Cl": "CCl", "ClCH2": "CCl", "CH2Br": "CBr",
    "BrCH2": "CBr", "CONH2": "C(N)=O", "H2NOC": "C(N)=O", "NHBoc": "NC(=O)OC(C)(C)C",
    "BocHN": "NC(=O)OC(C)(C)C", "PO3H2": "P(=O)(O)O", "H2O3P": "P(=O)(O)O",
    # isocyanate written as a label
    "NCO": "N=C=O", "OCN": "N=C=O",
    # written right to left, as on the left side of a drawing (AcO)
    "AcO": "OC(C)=O", "AcNH": "NC(C)=O", "AcHN": "NC(C)=O", "BzO": "OC(=O)c1ccccc1", "OBz": "OC(=O)c1ccccc1",
    "PhO": "Oc1ccccc1", "BnO": "OCc1ccccc1", "TsO": "OS(=O)(=O)c1ccc(C)cc1", "MsO": "OS(C)(=O)=O",
    "OMs": "OS(C)(=O)=O", "TfO": "OS(=O)(=O)C(F)(F)F", "BocNH": "NC(=O)OC(C)(C)C", "MeS": "SC", "PhS": "Sc1ccccc1",
    "SPh": "Sc1ccccc1", "Ph3P": "P(c1ccccc1)(c1ccccc1)c1ccccc1", "PPh3": "P(c1ccccc1)(c1ccccc1)c1ccccc1",
    # salts written as text are recorded covalent; the scorer compares salts as ion pairs
    "SO3Na": "S(=O)(=O)O[Na]", "NaO3S": "S(=O)(=O)O[Na]", "SO3K": "S(=O)(=O)O[K]", "KO3S": "S(=O)(=O)O[K]",
    "COONa": "C(=O)O[Na]", "NaOOC": "C(=O)O[Na]", "CO2Na": "C(=O)O[Na]", "ONa": "O[Na]", "NaO": "O[Na]",
    "COOK": "C(=O)O[K]", "CO2K": "C(=O)O[K]", "SO3Li": "S(=O)(=O)O[Li]", "COOLi": "C(=O)O[Li]", "CO2Li": "C(=O)O[Li]",
}
# a heteroatom with a generic group written as one label (OR, RO, SR, NHR, COOR ...): heteroatom + R ([1*])
for _g in ("R", "R1", "R2", "R3", "R'", "Ar"):
    SUPERATOMS.update({f"O{_g}": "O[1*]", f"{_g}O": "O[1*]", f"S{_g}": "S[1*]", f"{_g}S": "S[1*]",
                       f"NH{_g}": "N[1*]", f"{_g}HN": "N[1*]", f"N{_g}2": "N([1*])[1*]", f"{_g}2N": "N([1*])[1*]",
                       f"COO{_g}": "C(=O)O[1*]", f"CO2{_g}": "C(=O)O[1*]", f"{_g}OOC": "C(=O)O[1*]",
                       f"{_g}O2C": "C(=O)O[1*]", f"OCO{_g}": "OC(=O)[1*]"})
for _k in range(1, 21):  # alkyls and alkoxys written as formulas: C8H17, OC6H13, C12H25O ...
    SUPERATOMS[f"C{_k}H{2 * _k + 1}"] = "C" * _k
    SUPERATOMS[f"OC{_k}H{2 * _k + 1}"] = "O" + "C" * _k
    SUPERATOMS[f"C{_k}H{2 * _k + 1}O"] = "O" + "C" * _k
    # written right to left (H17C8, H17C8O) and with n- (n-C10H21: the '-' is dropped when reading labels)
    SUPERATOMS[f"H{2 * _k + 1}C{_k}"] = "C" * _k
    SUPERATOMS[f"H{2 * _k + 1}C{_k}O"] = "O" + "C" * _k
    SUPERATOMS[f"nC{_k}H{2 * _k + 1}"] = "C" * _k
    SUPERATOMS[f"OnC{_k}H{2 * _k + 1}"] = "O" + "C" * _k
    # alkyls written with a CH2 run: CH2(CH2)9CH3, (CH2)11CH3, CH3(CH2)10CH2 (polysorbate in dev2)
    SUPERATOMS[f"CH2(CH2){_k}CH3"] = "C" * (_k + 2)
    SUPERATOMS[f"(CH2){_k}CH3"] = "C" * (_k + 1)
    SUPERATOMS[f"CH3(CH2){_k}CH2"] = "C" * (_k + 2)
    SUPERATOMS[f"CH3(CH2){_k}"] = "C" * (_k + 1)
    SUPERATOMS[f"H3C(H2C){_k}"] = "C" * (_k + 1)
    SUPERATOMS[f"H3C(CH2){_k}"] = "C" * (_k + 1)
    SUPERATOMS[f"H3C(H2C){_k}H2C"] = "C" * (_k + 2)
# more labels that the models write
SUPERATOMS.update({
    "CH2N3": "CN=[N+]=[N-]", "CH2OR": "CO[1*]", "CH2Ph": "Cc1ccccc1", "PhCH2": "Cc1ccccc1", "NHCOCH3": "NC(C)=O",
    "CH3CONH": "NC(C)=O", "OCOCH2Ph": "OC(=O)Cc1ccccc1", "NHBOC": "NC(=O)OC(C)(C)C", "OBoc": "OC(=O)OC(C)(C)C",
    "BocO": "OC(=O)OC(C)(C)C", "OtBu": "OC(C)(C)C", "tBuO": "OC(C)(C)C", "CO2tBu": "C(=O)OC(C)(C)C",
    "COOtBu": "C(=O)OC(C)(C)C", "tBuO2C": "C(=O)OC(C)(C)C", "tBuOOC": "C(=O)OC(C)(C)C", "Me3SiO": "O[Si](C)(C)C",
    "C6F13": "C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "C4F9": "C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "C8F17": "C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "C2F5": "C(F)(F)C(F)(F)F",
    "P(O)(OEt)2": "P(=O)(OCC)OCC", "PO(OEt)2": "P(=O)(OCC)OCC", "(EtO)2P(O)": "P(=O)(OCC)OCC",
    "PPh2": "P(c1ccccc1)c1ccccc1", "Ph2P": "P(c1ccccc1)c1ccccc1", "P(Bu)2": "P(CCCC)CCCC", "(Bu)2P": "P(CCCC)CCCC",
    "PBu2": "P(CCCC)CCCC", "P(tBu)2": "P(C(C)(C)C)C(C)(C)C", "MeOOC": "C(=O)OC", "CH3S": "SC", "HO3S": "S(=O)(=O)O",
    "SO3Na+": "S(=O)(=O)O[Na]", "NHSO2F": "NS(=O)(=O)F", "OTos": "OS(=O)(=O)c1ccc(C)cc1",
    "Mes": "c1c(C)cc(C)cc1C", "TRIP": "c1c(C(C)C)cc(C(C)C)cc1C(C)C", "TRiP": "c1c(C(C)C)cc(C(C)C)cc1C(C)C",
    "Trip": "c1c(C(C)C)cc(C(C)C)cc1C(C)C", "OHC": "C=O", "KO": "O[K]", "OK": "O[K]",
    "SG1": "ON(C(C)(C)C)C(C(C)(C)C)P(=O)(OCC)OCC", "TEMPO": "ON1C(C)(C)CCCC1(C)C",  # NMP nitroxides as written
    "AIBN": "C(C)(C)C#N", "CPDB": "SC(=S)c1ccccc1", "DDMAT": "SC(=S)SCCCCCCCCCCCC",  # initiator / RAFT end fragments
    # prefixed alkyl formulas (the '-' is dropped when reading labels): i-C3H7, sec-C4H9, t-C4H9 ...
    "iC3H7": "C(C)C", "isoC3H7": "C(C)C", "isoC4H9": "CC(C)C", "nPrO": "OCCC", "iPrO": "OC(C)C", "OiPr": "OC(C)C", "iC4H9": "CC(C)C", "secC4H9": "C(C)CC", "sC4H9": "C(C)CC",
    "tC4H9": "C(C)(C)C", "tertC4H9": "C(C)(C)C", "Ot-Bu": "OC(C)(C)C", "OtC4H9": "OC(C)(C)C", "tC5H11": "C(C)(C)CC",
    "Me3C": "C(C)(C)C", "(CH3)3C": "C(C)(C)C", "C(CH3)3": "C(C)(C)C", "iBuO": "OCC(C)C",
    "HOCH2CH2O": "OCCO", "OCH2CH2N3": "OCCN=[N+]=[N-]", "OCH2CH2CH2CH3": "OCCCC", "N2+": "[N+]#N",
})
# sulfate / sulfonate family with charges, PCy3, TFSI, 9-BBN
SUPERATOMS.update({
    "OSO3-": "OS(=O)(=O)[O-]", "-O3SO": "OS(=O)(=O)[O-]", "OSO3H": "OS(=O)(=O)O", "HO3SO": "OS(=O)(=O)O",
    "OSO3Na": "OS(=O)(=O)O[Na]", "NaO3SO": "OS(=O)(=O)O[Na]", "OSO3K": "OS(=O)(=O)O[K]", "KO3SO": "OS(=O)(=O)O[K]",
    "SO3-": "S(=O)(=O)[O-]", "-O3S": "S(=O)(=O)[O-]", "COO-": "C(=O)[O-]", "-OOC": "C(=O)[O-]", "CO2-": "C(=O)[O-]",
    "SO3-Na+": "S(=O)(=O)O[Na]", "OSO3-Na+": "OS(=O)(=O)O[Na]",
    "PCy3": "P(C1CCCCC1)(C1CCCCC1)C1CCCCC1", "Cy3P": "P(C1CCCCC1)(C1CCCCC1)C1CCCCC1",
    "TFSI": "N(S(=O)(=O)C(F)(F)F)S(=O)(=O)C(F)(F)F", "NTf2": "N(S(=O)(=O)C(F)(F)F)S(=O)(=O)C(F)(F)F",
    "Tf2N": "N(S(=O)(=O)C(F)(F)F)S(=O)(=O)C(F)(F)F", "9BBN": "B1C2CCCC1CCC2", "BBN": "B1C2CCCC1CCC2",
})
# a carbon written with its halogens, any number of bonds (CF2, CF, CHF, F2C, CCl2 ... in perfluorinated chains):
# the carbon keeps every bond, the halogens hang on it
_CENTER = re.compile(r"^(?:C(H\d?)?(F|Cl)(\d?)|(F|Cl)(\d?)C(H\d?)?|C(H\d?)?)$")


def center_smiles(label: str):
    m = _CENTER.match(label or "")
    if not m or label in ("C", "CH", "CH2", "CH3"):
        return None
    hal, k = (m.group(2), m.group(3)) if m.group(2) else (m.group(4), m.group(5))
    if not hal:
        return None
    return "C" + f"({hal})" * int(k or 1)


# labels that stand for a piece of the chain itself (two bonds): the group and the atom that takes the second bond
LINKERS = {
    "CF2": ("C(F)F", 0), "F2C": ("C(F)F", 0), "EO": ("CCO", 2), "OE": ("OCC", 2), "C2H4O": ("CCO", 2),
    "CH2CH2O": ("CCO", 2), "OCH2CH2": ("OCC", 2), "OCH2CH2CH2": ("OCCC", 3), "CH2CH2OCH2": ("CCOC", 3),
    "O(CH2)4O": ("OCCCCO", 5), "O(CH2)4": ("OCCCC", 4), "(CH2)4O": ("CCCCO", 4), "CH2": ("C", 0),
    "CH2CH2": ("CC", 1), "CO": ("C=O", 0), "COO": ("C(=O)O", 2), "OCO": ("OC(=O)", 1), "CONH": ("C(=O)N", 2),
    "NHCO": ("NC(=O)", 1), "SO2": ("S(=O)=O", 0), "C(CH3)2": ("C(C)C", 0), "CMe2": ("C(C)C", 0),
    # written right to left
    "OOC": ("OC(=O)", 1), "O2C": ("OC(=O)", 1), "CO2": ("C(=O)O", 2), "HNOC": ("NC(=O)", 1), "OCHN": ("C(=O)N", 2),
    "OCNH": ("C(=O)N", 2), "OCONH": ("OC(=O)N", 3), "NHCOO": ("NC(=O)O", 3), "HNCOO": ("NC(=O)O", 3),
    "OOCHN": ("OC(=O)N", 3), "OCH2": ("OC", 1), "CH2O": ("CO", 1),
    # a carbon with two generic groups in the chain
    "CR2": ("C([1*])[1*]", 0), "R2C": ("C([1*])[1*]", 0),
}
_PLAIN = re.compile(r"<[^>]+>|[\[\]_{}$^]")


def _label(atom):
    # a molfile alias (PolymerScribe writes its abbreviations this way: dummyLabel R + molFileAlias OCH3) is the label
    # when no atom label is set and the dummy label is empty, '*' or 'R'
    if atom.GetAtomicNum() == 0 and atom.HasProp("molFileAlias") and atom.GetProp("molFileAlias").strip()             and not (atom.HasProp("atomLabel") and atom.GetProp("atomLabel") not in ("", "*"))             and (not atom.HasProp("dummyLabel") or atom.GetProp("dummyLabel") in ("", "*", "R")):
        raw = _unescape(_PLAIN.sub("", atom.GetProp("molFileAlias").strip()))
        return raw if raw in SUPERATOMS else raw.replace("-", "")
    for prop in ("atomLabel", "dummyLabel", "_MolFileRLabel"):
        if atom.HasProp(prop) and atom.GetProp(prop) not in ("", "*"):
            if prop == "_MolFileRLabel":
                return "R"
            raw = _unescape(_PLAIN.sub("", atom.GetProp(prop)))
            # a charge sign is part of the label when the signed form is known (OSO3-,
            # SO3-, COO-); otherwise '-' is a hyphen (n-C10H21, t-Bu) and is dropped as before
            return raw if raw in SUPERATOMS else raw.replace("-", "")
    return None


_PT = Chem.GetPeriodicTable()
_ORGANIC = {"B", "C", "N", "O", "P", "S", "F", "Cl", "Br", "I"}


def _element_label(lab):
    """An element symbol used as a label (Cl, Br, Si, Se ...) is that atom.
    R with one lowercase letter (Ra, Rb, Rf, Re, Rh ...) is a generic group, not an element."""
    if lab and TEXT_GROUPS and re.fullmatch(r"R[a-z]", lab):
        return None
    if not lab or not re.fullmatch(r"[A-Z][a-z]?", lab) or lab in ("R", "X", "Y", "Z", "D", "T", "L", "M", "A", "E", "G", "Q", "J"):
        return None
    try:
        if _PT.GetAtomicNumber(lab) <= 0:
            return None
    except Exception:
        return None
    return lab if lab in _ORGANIC else f"[{lab}]"


# single letters that are also elements but usually variables in a scheme (W next to R / Y / Z, B next to A, V):
# an element only when no other variable letter is drawn
# or the atom is a centre with three or more bonds
_AMBIGUOUS = {"B", "V", "W", "U", "Y"}
_VARIABLE = re.compile(r"^[A-Z]\d?'*$")


def _element_here(m, a):
    lab = _label(a)
    el = _element_label(lab)
    if not el or lab not in _AMBIGUOUS:
        return el
    if a.GetDegree() >= 3:
        return el
    others = [_label(b) for b in m.GetAtoms() if b.GetIdx() != a.GetIdx() and b.GetAtomicNum() == 0 and _label(b)]
    return None if any(_VARIABLE.match(o) or GENERIC.match(o) for o in others) else el


_ONIUM_KEYS = None  # the SUPERATOMS keys onium.install() added (None = not installed)


def _onium_sync():
    """With ONIUM on, onium.install() adds its labels to SUPERATOMS once, only keys not there yet (before any text
    group is registered); with ONIUM off exactly those keys are removed again."""
    global _ONIUM_KEYS
    if ONIUM and _ONIUM_KEYS is None:
        from . import onium
        before = set(SUPERATOMS)
        onium.install()
        _ONIUM_KEYS = sorted(set(SUPERATOMS) - before)
    elif not ONIUM and _ONIUM_KEYS is not None:
        for k in _ONIUM_KEYS:
            SUPERATOMS.pop(k, None)
        _ONIUM_KEYS = None


_ABBREV_KEYS = None  # the SUPERATOMS keys ABBREV_NBOC added (None = not added)


def _abbrev_sync():
    """With ABBREV_NBOC on, NBoc / NBOC are added to SUPERATOMS (only keys
    not there yet); off removes exactly those keys again."""
    global _ABBREV_KEYS
    if ABBREV_NBOC and _ABBREV_KEYS is None:
        _ABBREV_KEYS = [k for k in ABBREV_53 if k not in SUPERATOMS]
        for k in _ABBREV_KEYS:
            SUPERATOMS[k] = ABBREV_53[k]
    elif not ABBREV_NBOC and _ABBREV_KEYS is not None:
        for k in _ABBREV_KEYS:
            SUPERATOMS.pop(k, None)
        _ABBREV_KEYS = None


_ABBREV55_KEYS = None  # the SUPERATOMS keys ABBREV_SIOSI added (None = not added)


def _abbrev55_sync():
    """With ABBREV_SIOSI on, the Si(OSiMe3)3 spellings are added to SUPERATOMS (only keys not there yet);
    off removes exactly those keys again. Misreadings (Si(OMe3)3 ...) are not added."""
    global _ABBREV55_KEYS
    if ABBREV_SIOSI and _ABBREV55_KEYS is None:
        _ABBREV55_KEYS = [k for k in ABBREV_55 if k not in SUPERATOMS]
        for k in _ABBREV55_KEYS:
            SUPERATOMS[k] = ABBREV_55[k]
    elif not ABBREV_SIOSI and _ABBREV55_KEYS is not None:
        for k in _ABBREV55_KEYS:
            SUPERATOMS.pop(k, None)
        _ABBREV55_KEYS = None


def _label_prop(atom):
    """The property _label reads the text label from (same precedence), or None."""
    if atom.GetAtomicNum() == 0 and atom.HasProp("molFileAlias") and atom.GetProp("molFileAlias").strip()             and not (atom.HasProp("atomLabel") and atom.GetProp("atomLabel") not in ("", "*"))             and (not atom.HasProp("dummyLabel") or atom.GetProp("dummyLabel") in ("", "*", "R")):
        return "molFileAlias"
    for prop in ("atomLabel", "dummyLabel"):
        if atom.HasProp(prop) and atom.GetProp(prop) not in ("", "*"):
            return prop
    return None


_SIGNS = {"-": -1, "−": -1, "⁻": -1, "+": 1, "⁺": 1}  # -, unicode minus, superscript minus / plus


def _text_charge(m):
    """A dummy atom whose text label is a generic group (R, R1, X, Y, Z, Ar, Hal, or a single capital
    letter A, B ... with digit / primes) followed by a trailing '-' or '+' (X-, A-, Y+, R+) gets formal charge -1 / +1, as if
    written [*-] / [*+], and the sign leaves the label (the R rule then handles it as before). An atom that already carries
    a formal charge keeps it (no double count). A label that is a known signed text group (SO3-, COO-, OSO3- ...) is left to
    the abbreviations. Gold and reading alike.
    A stem that is not GENERIC but is an element or a text group (K+, N+,
    H+, N3+) is left alone, sign and all, since the expansion would drop the charge; the sign may also be the unicode minus
    U+2212 or a superscript minus / plus. Known limit (N3): a trailing bond dash after a generic label ("R-") reads as a
    charge; no benchmark string has one."""
    if not TEXT_CHARGE or m is None:
        return m
    for a in m.GetAtoms():
        if a.GetAtomicNum() != 0:
            continue
        prop = _label_prop(a)
        if prop is None:
            continue
        raw = _unescape(_PLAIN.sub("", a.GetProp(prop).strip()))
        if len(raw) < 2 or raw[-1] not in _SIGNS or raw in SUPERATOMS:
            continue
        stem = raw[:-1]
        if not (GENERIC.match(stem) or _VARIABLE.match(stem)):
            continue
        # fix F1: an element or a text group (K+, N+, H+, N3+) is not a generic dummy; its expansion would lose the charge
        if not GENERIC.match(stem) and (stem in SUPERATOMS or stem in LINKERS or _element_label(stem) or center_smiles(stem)):
            continue
        if a.GetFormalCharge() == 0:
            a.SetFormalCharge(_SIGNS[raw[-1]])
        a.SetProp(prop, stem)
    return m


def _register_text_groups(m):
    """A label that is not in SUPERATOMS / LINKERS but is a condensed formula
    (condensed.resolve) is added to them, so the expansion below treats it like a listed abbreviation."""
    from . import condensed
    for a in m.GetAtoms():
        if a.GetAtomicNum() != 0:
            continue
        lab = _label(a)
        if not lab or lab in SUPERATOMS or lab in LINKERS or center_smiles(lab) or _element_label(lab) or lab in NAMED:
            continue
        if GENERIC.match(lab) and not condensed.hetero(lab):  # R, R4, Ar ... stay generic; R4O, RO2C are read
            continue
        r = condensed.resolve(lab)
        if r is None:
            continue
        if r[0] == "T":
            SUPERATOMS[lab] = r[1]
        else:
            LINKERS[lab] = r[1]


def _expand_superatoms(m):
    """Replace dummy atoms labelled with a known abbreviation by the group itself."""
    _onium_sync()
    _abbrev_sync()
    _abbrev55_sync()
    if TEXT_GROUPS:
        _register_text_groups(m)
    todo = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0
            and (_label(a) in SUPERATOMS or (_label(a) in LINKERS and a.GetDegree() == 2)
                 or (center_smiles(_label(a)) and a.GetDegree() >= 1) or _element_here(m, a))]
    elements = {i: _element_here(m, m.GetAtomWithIdx(i)) for i in todo}
    if not todo:
        return m
    # in place: the labelled atom becomes the group's first atom and keeps its bonds, so a bracket
    # crossing bond next to it (an end group written as NCO, Ph ... right after a bracket) and the unit it
    # belongs to survive; the group's other atoms join every unit that held the label
    rw = Chem.RWMol(m)
    for i in todo:
        a = rw.GetAtomWithIdx(i)
        lab = _label(a)
        element = lab not in SUPERATOMS and lab not in LINKERS and center_smiles(lab) is None and elements[i]
        centre = (lab not in SUPERATOMS and center_smiles(lab) is not None) or bool(element)  # keeps every bond
        linker = not centre and lab in LINKERS and a.GetDegree() == 2
        frag = Chem.MolFromSmiles(element if element else center_smiles(lab) if centre else LINKERS[lab][0] if linker
                                  else SUPERATOMS[lab])
        nbs = sorted(n.GetIdx() for n in a.GetNeighbors())
        if linker and rw.GetNumConformers():  # the label reads left to right: the left neighbour takes the head
            pos = rw.GetConformer().GetPositions()
            if abs(pos[nbs[0]][0] - pos[nbs[1]][0]) > 1e-6 or abs(pos[nbs[0]][1] - pos[nbs[1]][1]) > 1e-6:
                nbs.sort(key=lambda n: pos[n][0])
        second = None
        if linker:  # the second bond moves to the group's tail atom
            b2 = rw.GetBondBetweenAtoms(i, nbs[1])
            second = (nbs[1], b2.GetBondType())
            rw.RemoveBond(i, nbs[1])
        elif not centre:
            for n in nbs[1:]:  # a label drawn with two bonds keeps only the first, as before
                rw.RemoveBond(i, n)
        f0 = frag.GetAtomWithIdx(0)
        for prop in ("atomLabel", "dummyLabel", "_MolFileRLabel", "molFileAlias"):
            if a.HasProp(prop):
                a.ClearProp(prop)
        a.SetAtomicNum(f0.GetAtomicNum())
        a.SetIsotope(0)
        a.SetFormalCharge(f0.GetFormalCharge())
        a.SetIsAromatic(False)
        a.SetNoImplicit(False)
        idx = {0: i}
        for fa in frag.GetAtoms():
            if fa.GetIdx():
                idx[fa.GetIdx()] = rw.AddAtom(Chem.Atom(fa))  # a copy: keeps an R group's isotope ([1*] in OR, COOR ...)
        for fb in frag.GetBonds():
            bt = fb.GetBondType()
            rw.AddBond(idx[fb.GetBeginAtomIdx()], idx[fb.GetEndAtomIdx()], bt)
        if second is not None:
            rw.AddBond(idx[LINKERS[lab][1]], second[0], second[1])
        for k, g in enumerate(Chem.GetMolSubstanceGroups(rw)):
            if i in list(g.GetAtoms()):
                sg = Chem.GetMolSubstanceGroupWithIdx(rw, k)
                for j in list(idx.values())[1:]:
                    sg.AddAtomWithIdx(j)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return m
    return out


# the letter or number of a substituent is not scored; R, R1, R', RF, Rz, Ra ...
# are all the same generic group (so is an unlabelled [k*] below 100)
GENERIC = re.compile(r"^(R[A-Za-z0-9']{0,3}|Ar\d?'?|X\d?|Y|Z|Hal)$")
# named pseudo-atoms (a block or group drawn as text) keep their identity: a stable isotope per name
NAMED = {"PEO": "PEG"}
_NAMED_ISO: dict = {}


def _named_isotope(label: str) -> int:
    label = NAMED.get(label, label)
    if label not in _NAMED_ISO:
        _NAMED_ISO[label] = 100 + sum(ord(c) * (i + 1) for i, c in enumerate(label)) % 800
    return _NAMED_ISO[label]


def _mark_r_groups(m):
    """Abbreviations expanded; a generic label (R, R1, R', Ar, X, Y, Z, Hal) becomes [1*], so R groups
    compare equal whatever their number; any other label (PEG, PS ...) becomes a [k*] of its own, so
    PEG does not match PS; molfile R# atoms stay R groups."""
    m = _expand_superatoms(m)
    for a in m.GetAtoms():
        if not _r_label(a):
            continue
        lab = _label(a)
        if lab is None:  # an isotope only: [k*] from [*:k] (a numbered R group) becomes R; a named one (>= 100) stays
            if a.GetIsotope() < 100:
                a.SetIsotope(1)
            continue
        if lab == "R" or GENERIC.match(lab) or a.HasProp("_MolFileRLabel"):
            a.SetIsotope(1)
        else:
            a.SetIsotope(_named_isotope(lab))
    return m


def _is_star(atom) -> bool:
    return atom.GetAtomicNum() == 0 and not atom.GetIsotope()


def expand_fixed_counts(m, max_k: int = 20, small: bool = False):
    """A bracket with a number inside a repeat unit, such as (CH2)6 or (OCH2CH2)4, is that many copies
    of its unit: written out, so gold and answers compare equal whichever way they store it (the gold
    keeps the bracket, scoring expands it)."""
    groups = list(Chem.GetMolSubstanceGroups(m))
    todo = []
    for gi, g in enumerate(groups):
        lab = g.GetProp("LABEL") if g.HasProp("LABEL") else ""
        if g.GetProp("TYPE") != "SRU" or not lab.isdigit() or not 2 <= int(lab) <= max_k:
            continue
        U = {i for i in g.GetAtoms() if not _is_star(m.GetAtomWithIdx(i))}
        # only a bracket inside another unit's bracket, or a (CH2)k run: a number on an outer bracket
        # is the degree of polymerisation ([...]20), not a fixed count
        nested = any(h is not g and h.GetProp("TYPE") == "SRU" and U < set(h.GetAtoms()) for h in groups)
        methylene = all(m.GetAtomWithIdx(i).GetSymbol() == "C" and not m.GetAtomWithIdx(i).GetIsAromatic()
                        and m.GetAtomWithIdx(i).GetTotalNumHs() == 2 for i in U)  # a (CH2)k run anywhere
        # a (CF2)k run too, its F drawn inside the bracket
        cs = [i for i in U if m.GetAtomWithIdx(i).GetSymbol() == "C"]
        fluoro = bool(cs) and all(
            (a := m.GetAtomWithIdx(i)).GetSymbol() == "F" and a.GetDegree() == 1 and a.GetNeighbors()[0].GetIdx() in U
            or a.GetSymbol() == "C" and not a.GetIsAromatic()
            and a.GetTotalNumHs() + sum(1 for n in a.GetNeighbors() if n.GetSymbol() == "F") == 2
            for i in U)
        methylene = methylene or fluoro
        # small molecules only: a lone numbered bracket with no open end anywhere,
        # CH3-(OCH2CH2)3-OH, is a fixed count; for polymers the labels write fixed-count end groups out
        lone = (FIXED_COUNT_SMALL and small and not nested and not methylene
                # every other bracket numbered too (BM-0283: two fixed counts in one small molecule)
                and all((h.GetProp("LABEL") if h.HasProp("LABEL") else "").strip().isdigit()
                        for h in groups if h is not g and h.GetProp("TYPE") == "SRU")
                and not any(_is_star(a) for a in m.GetAtoms()))
        if not (nested or methylene or lone):
            continue
        cross = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) if b.GetBeginAtomIdx() in U else (b.GetEndAtomIdx(), b.GetBeginAtomIdx())
                 for b in m.GetBonds() if (b.GetBeginAtomIdx() in U) != (b.GetEndAtomIdx() in U)]
        if len(cross) == 2:
            todo.append((gi, U, cross, int(lab)))
    if not todo:
        return m
    rw = Chem.RWMol(m)
    kept = []  # (type, atoms, props) of the groups that stay
    extra = {}  # unit atom -> its copies
    applied = []
    for gi, U, ((u1, o1), (u2, o2)), k in todo:
        if rw.GetBondBetweenAtoms(u2, o2) is None or rw.GetBondBetweenAtoms(u1, o1) is None:
            continue  # its bonds were changed by another numbered bracket: leave this one as it is
        applied.append(gi)
        bt_tail = rw.GetBondBetweenAtoms(u2, o2).GetBondType()
        bt_link = rw.GetBondBetweenAtoms(u1, o1).GetBondType()
        rw.RemoveBond(u2, o2)
        tail = u2
        for _ in range(k - 1):
            amap = {}
            for i in sorted(U):
                amap[i] = rw.AddAtom(Chem.Atom(rw.GetAtomWithIdx(i)))
                extra.setdefault(i, []).append(amap[i])
            for b in m.GetBonds():
                i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                if i in U and j in U:
                    rw.AddBond(amap[i], amap[j], b.GetBondType())
            rw.AddBond(tail, amap[u1], bt_link)
            tail = amap[u2]
        rw.AddBond(tail, o2, bt_tail)
    done = set(applied)
    for gi, g in enumerate(groups):
        if gi in done:
            continue
        atoms = set(g.GetAtoms())
        atoms |= {c for i in list(atoms) for c in extra.get(i, [])}
        kept.append((g.GetProp("TYPE"), atoms, {p: g.GetProp(p) for p in ("LABEL", "CONNECT", "SUBTYPE") if g.HasProp(p)}))
    Chem.ClearMolSubstanceGroups(rw)
    for typ, atoms, props in kept:
        g = Chem.CreateMolSubstanceGroup(rw, typ)
        for a in sorted(atoms):
            g.AddAtomWithIdx(a)
        for key, val in props.items():
            g.SetProp(key, val)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return m
    return out


TEXT_GROUPS = True  # condensed text formulas read by rule (polymer_eval.condensed); False = the old lists only
NET_CUT = True  # network gold: every SRU of gold, alts and reading trimmed to its main chain, forgiving (evaluate.score_item)
R_END_BROAD = True  # a generic R (R, Ar, X, Y, Z, Hal, bare [k*]) outside every SRU is an open end (r_end, in score_item; polymer items only)
ONIUM = True  # charged text groups with a counter-ion (SR2Cl, NMe3Cl, PPh3Br ...) read as the onium group and its anion
DATIVE_AS_SINGLE = True  # a dative (metal donor) bond is a single bond, gold and reading (dative_single, installed in score.score)
ABBREV_NBOC = True  # NBoc / NBOC = NHBoc (added to SUPERATOMS in _expand_superatoms, only where the key is not there yet)
ARCH_2AXIS = True  # the architecture level is topology x homo|copolymer (arch2axis), replacing the single verdict
ABBREV_53 = {"NBoc": "NC(=O)OC(C)(C)C", "NBOC": "NC(=O)OC(C)(C)C"}
ABBREV_SIOSI = True  # the text group Si(OSiMe3)3, tris(trimethylsiloxy)silyl, and its spellings (ABBREV_55, added like ABBREV_53)
TEXT_CHARGE = True  # a generic dummy whose text label ends in - / + (X-, A-, Y+, R+) carries charge -1 / +1, like [*-] / [*+]
# (item 1)
FULL_NEEDS_CORE = True  # polymer_full also requires core = True, in every scoring and after every forgiving merge
_SI3 = "[Si](O[Si](C)(C)C)(O[Si](C)(C)C)O[Si](C)(C)C"
ABBREV_55 = {k: _SI3 for k in ("Si(OSiMe3)3", "(Me3SiO)3Si", "Si(OTMS)3", "(TMSO)3Si", "Si(OSi(CH3)3)3", "((CH3)3SiO)3Si",
                               "Si(OSiMe₃)₃", "(Me₃SiO)₃Si", "Si(OTMS)₃", "(TMSO)₃Si")}
OPEN_CH3_ENDS = False  # set by evaluate --open-ch3-ends (PolymerLit writes open chain ends as carbons)
FIXED_COUNT_SMALL = True  # expand_fixed_counts(small=True): a small molecule's lone numbered bracket is written out
EARLY_NETWORK = True  # the network rule R2 is checked before the composition rule R1 (architecture_of)
CLOSED_RING = True  # a cyclic polymer written as its unit closed into a ring
CYCLIC_BACKBONE = True  # a tadpole (ring + linear tail) and a cyclic brush are architecture cyclic
# the ring a cyclic backbone closes through a bracket is a macrocycle: a bracket drawn across a small ring (3-6 atoms,
# e.g. through a cyclobutane or a benzene) is a drawing or reading artefact, not a cyclic chain (dev readings)
CYCLIC_MIN_RING = 7
# ... except the paper style of a small cyclic chain: the unit's own ring closed by ONE drawn CH2 / CH outside every
# bracket (cyclic PS, PMMA, PDMS, PEG, PLA drawn as a 3-5 ring)
CYCLIC_ONE_CH2 = True


def main_chain_ch3_ends(m):
    """A bare carbon (no other neighbour) just outside a main-chain bracket read as an open end '*':
    PolymerLit's molfiles (and PolymerScribe) write the continuing chain as a carbon, while by our
    rule a free line after a main-chain bracket is an open end. Used only for that dataset."""
    groups = [g for g in Chem.GetMolSubstanceGroups(m) if g.GetProp("TYPE") == "SRU"]
    sets = [set(g.GetAtoms()) for g in groups]
    top = [x for x in sets if not any(x < y for y in sets)]
    change = set()
    for U in top:
        for i in U:
            for nb in m.GetAtomWithIdx(i).GetNeighbors():
                if (nb.GetIdx() not in U and nb.GetSymbol() == "C" and nb.GetDegree() == 1 and not nb.GetIsAromatic()
                        and not nb.HasProp("atomLabel") and not any(nb.GetIdx() in y for y in sets)):
                    change.add(nb.GetIdx())
    if not change:
        return m
    rw = Chem.RWMol(m)
    for i in change:
        a = rw.GetAtomWithIdx(i)
        a.SetAtomicNum(0)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out


def end_group_count_ends(m):
    """A free line after a fixed-count bracket in an end group (S-(CH2)11- at the end of a RAFT agent) is a CH3,
    as after a side chain's bracket. Only for a numbered bracket outside
    every other unit, next to exactly one free line, when another unit (the polymer's own) exists apart from it."""
    groups = [g for g in Chem.GetMolSubstanceGroups(m) if g.GetProp("TYPE") == "SRU"]
    sets = [{i for i in g.GetAtoms() if not _is_star(m.GetAtomWithIdx(i))} for g in groups]
    change = []
    for k, g in enumerate(groups):
        lab = g.GetProp("LABEL").strip() if g.HasProp("LABEL") else ""
        if not re.fullmatch(r"\d+", lab) or any(j != k and sets[k] <= o for j, o in enumerate(sets)):
            continue
        if not any(j != k and not (o & sets[k]) for j, o in enumerate(sets)):
            continue
        free = {nb.GetIdx() for i in sets[k] for nb in m.GetAtomWithIdx(i).GetNeighbors()
                if _is_star(nb) and nb.GetDegree() == 1}
        # a counted block whose other side goes straight into another unit is a main-chain block (*-[PEG]45-[PS]n-):
        # its free line stays open
        others = {nb.GetIdx() for i in sets[k] for nb in m.GetAtomWithIdx(i).GetNeighbors()
                  if nb.GetIdx() not in sets[k] and not _is_star(nb)}
        if any(o_ in st for o_ in others for j, st in enumerate(sets) if j != k):
            continue
        # only an alkyl or fluoroalkyl spacer ((CH2)11, (CF2)7): a counted polymer block such as (OCH2CH2)113 at a
        # chain end keeps its free line open (main chain)
        outside = [n for i in sets[k] for n in m.GetAtomWithIdx(i).GetNeighbors()
                   if n.GetIdx() not in sets[k] and n.GetSymbol() not in ("F", "H")]
        spacer = (all(m.GetAtomWithIdx(i).GetSymbol() in ("C", "F") and not m.GetAtomWithIdx(i).GetIsAromatic()
                      for i in sets[k]) and len(outside) == 2)  # only its two chain bonds leave it: CH2 / CF2 units
        fluoro = any(m.GetAtomWithIdx(i).GetSymbol() == "F" or any(n.GetSymbol() == "F" for n in m.GetAtomWithIdx(i).GetNeighbors())
                     for i in sets[k])
        if len(free) == 1 and spacer:
            change += [(i, fluoro) for i in free]  # a perfluoro spacer ends in CF3
    if not change:
        return m
    rw = Chem.RWMol(m)
    for i, fl in change:
        rw.GetAtomWithIdx(i).SetAtomicNum(6)
        rw.GetAtomWithIdx(i).SetNoImplicit(False)
        if fl:
            for _ in range(3):
                f = rw.AddAtom(Chem.Atom(9))
                rw.AddBond(i, f, Chem.BondType.SINGLE)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return m
    return out


def side_chain_ends(m):
    """A free line after the bracket of a side chain (a unit nested inside
    another unit's bracket) is a CH3 end, not an open chain end; on the main chain it stays open.
    Such a '*' becomes C and joins the enclosing unit."""
    groups = [g for g in Chem.GetMolSubstanceGroups(m) if g.GetProp("TYPE") == "SRU"]
    sets = [{i for i in g.GetAtoms() if not _is_star(m.GetAtomWithIdx(i))} for g in groups]
    change = {}
    for k, inner in enumerate(sets):
        outer = [j for j, o in enumerate(sets) if j != k and inner < o]
        if not outer:
            continue
        host = min(outer, key=lambda j: len(sets[j]))
        # the host's own chain ends: when it has no more than two free lines, the inner unit sits on the main
        # chain ([ (A)x (B)y ]n, outer bracket on the same bonds as the inner ones) and its free lines stay open
        # (such statistical copolymers were read as grafts)
        # the host's other ways out: with two or more besides this free line (its main chain runs elsewhere), the
        # free line is a side-chain end (CH3); otherwise the inner unit sits on the main chain ([ (A)x (B)y ]n:
        # outer bracket on the same bonds as the inner ones) and the line stays open (as in an
        # end-capped comb whose main chain ends in end groups, not lines)
        outs = {nb.GetIdx() for i in sets[host] for nb in m.GetAtomWithIdx(i).GetNeighbors() if nb.GetIdx() not in sets[host]}
        for i in inner:
            for nb in m.GetAtomWithIdx(i).GetNeighbors():
                if _is_star(nb) and nb.GetIdx() not in inner and nb.GetDegree() == 1 and len(outs - {nb.GetIdx()}) >= 2:
                    change[nb.GetIdx()] = host
    if not change:
        return m
    rw = Chem.RWMol(m)
    for i, host in change.items():
        rw.GetAtomWithIdx(i).SetAtomicNum(6)
        rw.GetAtomWithIdx(i).SetNoImplicit(False)
        g = Chem.GetMolSubstanceGroupWithIdx(rw, [k for k, x in enumerate(Chem.GetMolSubstanceGroups(m))
                                                   if x.GetProp("TYPE") == "SRU"][host])
        if i not in list(g.GetAtoms()):
            g.AddAtomWithIdx(i)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return m
    return out


def _submol(m, keep: set[int], cut_bonds: list[tuple[int, int, Chem.BondType]]):
    """Atoms `keep`, plus a new `*` on the kept side of every cut bond."""
    rw = Chem.RWMol(m)
    for a, _b, bt in cut_bonds:
        d = rw.AddAtom(Chem.Atom(0))
        rw.AddBond(a, d, bt)
    keep = set(keep) | set(range(m.GetNumAtoms(), rw.GetNumAtoms()))
    for i in sorted(set(range(rw.GetNumAtoms())) - keep, reverse=True):
        rw.RemoveAtom(i)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        out.UpdatePropertyCache(strict=False)
    return out


def strip_stars(m):
    """Remove every `*` (attachment points and brackets); the open valence becomes H."""
    rw = Chem.RWMol(m)
    for i in sorted((a.GetIdx() for a in m.GetAtoms() if _is_star(a)), reverse=True):
        for nb in rw.GetAtomWithIdx(i).GetNeighbors():
            if nb.GetIsAromatic() and nb.GetAtomicNum() == 7:
                nb.SetNumExplicitHs(nb.GetNumExplicitHs() + 1)
            elif nb.GetNoImplicit() and nb.GetAtomicNum() != 0:  # a real atom; an R group or * label stays bare
                # a bracket atom ([C@H], [C@@H], [NH] ...) keeps its written
                # H count and gets no implicit H, so removing its * left a radical ([CH] instead of CH2): the open
                # valence becomes H here too, as for every other atom (no level scores stereo)
                bond = rw.GetBondBetweenAtoms(i, nb.GetIdx())
                nb.SetNumExplicitHs(nb.GetNumExplicitHs() + int(round(bond.GetBondTypeAsDouble())))
        rw.RemoveAtom(i)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        out.UpdatePropertyCache(strict=False)
    return out


def merge_duplicate_sgroups(m):
    """Byte-identical duplicate Sgroups (same type, same
    atoms, same label) count once, in gold and readings alike."""
    groups = list(Chem.GetMolSubstanceGroups(m))
    seen, keep = set(), []
    for g in groups:
        k = (g.GetProp("TYPE"), tuple(sorted(g.GetAtoms())), g.GetProp("LABEL") if g.HasProp("LABEL") else "",
             g.GetProp("SUBTYPE") if g.HasProp("SUBTYPE") else "")
        if k in seen:
            continue
        seen.add(k)
        keep.append(g)
    if len(keep) == len(groups):
        return m
    out = Chem.Mol(m)
    Chem.ClearMolSubstanceGroups(out)
    for g in keep:
        Chem.AddMolSubstanceGroup(out, g)
    return out


def drop_redundant_outer(m):
    """An outer bracket that encloses exactly two or more inner brackets and
    nothing else ([ (A)x (B)y ]n) adds nothing to the chemistry and is left out, in gold and answers alike."""
    sgs = list(Chem.GetMolSubstanceGroups(m))
    srus = [g for g in sgs if g.GetProp("TYPE") == "SRU"]
    if len(srus) < 3:
        return m
    sets = [{i for i in g.GetAtoms() if not _is_star(m.GetAtomWithIdx(i))} for g in srus]
    drop = set()
    for k, s_ in enumerate(sets):
        inner = [t for j, t in enumerate(sets) if j != k and t < s_]
        # only a bracket not itself inside another and not partly overlapping one (an odd drawing: left as is)
        top = not any(s_ < t or (s_ & t and not t <= s_) for j, t in enumerate(sets) if j != k)
        kids = [t for t in inner if not any(t < u for u in inner)]
        # each direct inner unit must be a plain chain link (two bonds out); a unit with a third bond (a graft
        # site, benchmark BA-0099) means the outer bracket holds a branched repeat and stays
        links = all(sum(1 for b in m.GetBonds() if (b.GetBeginAtomIdx() in t) != (b.GetEndAtomIdx() in t)) == 2
                    for t in kids)
        if top and len(kids) >= 2 and links and set().union(*inner) == s_:
            drop.add(k)
    if not drop:
        return m
    out = Chem.Mol(m)
    Chem.ClearMolSubstanceGroups(out)
    gone = {id(srus[k]) for k in drop}
    for g in sgs:
        if id(g) not in gone:
            Chem.AddMolSubstanceGroup(out, g)
    return out


def open_closed_ring(m):
    """A cyclic polymer drawn as a ring line around ONE bracket is
    written as the unit closed into a ring, with the bracket (a variable label) over every atom of that ring and no crossing
    bond. It is opened at one ring bond into the ordinary unit with two `*` ends; returns (mol, True) when done. Only a
    single non-aromatic bond of the biggest ring is cut, and only a ring of 7+ atoms (CYCLIC_MIN_RING) or of 5-6 atoms
    with a heteroatom (BA-0182's lactide); cyclohexanol and cyclohexane wrapped whole in "n" are not opened.
    Known limit: a macrocycle wholly inside one letter-labelled bracket with no crossing bond is opened even when it
    is a small molecule (18-crown-6 in "n"); no benchmark gold has that form."""
    if any(_is_star(a) for a in m.GetAtoms()):
        return m, False
    sgs = [g for g in Chem.GetMolSubstanceGroups(m) if g.GetProp("TYPE") in POLYMER_SG_TYPES and g.GetProp("TYPE") != "COP"]
    if len(sgs) < 1:
        return m, False
    for g in sgs:
        atoms = set(g.GetAtoms())
        lab = g.GetProp("LABEL") if g.HasProp("LABEL") else "n"
        if not re.search(r"[A-Za-z]", lab):
            continue
        if any((b.GetBeginAtomIdx() in atoms) != (b.GetEndAtomIdx() in atoms) for b in m.GetBonds()):
            continue  # it has crossing bonds: an ordinary bracket
        ri = m.GetRingInfo()
        rings = [r for r in ri.BondRings() if all(m.GetBondWithIdx(b).GetBeginAtomIdx() in atoms for b in r)]
        if not rings:
            continue
        inr = {b for r in rings for b in r}
        cand = [b for b in inr if not m.GetBondWithIdx(b).GetIsAromatic()
                and m.GetBondWithIdx(b).GetBondType() == Chem.BondType.SINGLE]
        if not cand:
            continue
        small = lambda b: min(len(r) for r in ri.BondRings() if b in r)  # cut a bond of the macrocycle only
        best = max(small(b) for b in cand)
        if best < max(len(r) for r in ri.BondRings()):
            continue  # the cut ring must be the biggest ring: a closed backbone, not a small ring of a molecule in brackets
        def _het(b):  # the smallest ring holding bond b has an atom that is neither C nor a dummy
            r = min((r for r in ri.BondRings() if b in r), key=len)
            ats = {m.GetBondWithIdx(x).GetBeginAtomIdx() for x in r} | {m.GetBondWithIdx(x).GetEndAtomIdx() for x in r}
            return any(m.GetAtomWithIdx(a).GetAtomicNum() not in (0, 6) for a in ats)
        # a macrocycle (CYCLIC_MIN_RING, 7+ atoms), or a 5-6 ring with a heteroatom (a lactide / lactone dimer such as
        # BA-0182); a 3-6 all-carbon ring in a bracket (cyclohexanol, cyclohexane) is a small molecule, not a closed chain
        if best < CYCLIC_MIN_RING and not (best >= 5 and any(_het(b) for b in cand if small(b) == best)):
            continue
        cand = [b for b in cand if small(b) == best]
        bd = m.GetBondWithIdx(min(cand))
        i, j = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        rw = Chem.RWMol(m)
        rw.RemoveBond(i, j)
        for a in (i, j):
            d = rw.AddAtom(Chem.Atom(0))
            rw.AddBond(a, d, Chem.BondType.SINGLE)
        out = rw.GetMol()
        try:
            Chem.SanitizeMol(out)
        except Exception:
            out.UpdatePropertyCache(strict=False)
        return out, True
    return m, False


def close_unit(sru_smiles):
    """The head-to-tail dimer of a two-`*` unit closed into a ring (frame- and direction-free)."""
    mm = _mol(sru_smiles) if isinstance(sru_smiles, str) else sru_smiles
    if mm is None:
        return None
    d = _copies(mm, 2)
    if d is None:
        return None
    st = [a.GetIdx() for a in d.GetAtoms() if _is_star(a)]
    if len(st) != 2:
        return None
    nb = [d.GetAtomWithIdx(x).GetNeighbors()[0].GetIdx() for x in st]
    rw = Chem.RWMol(d)
    rw.AddBond(nb[0], nb[1], Chem.BondType.SINGLE)
    for x in sorted(st, reverse=True):
        rw.RemoveAtom(x)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return None
    return _canon(strip_stars(out))


def closed_cores(m):
    """Every way to close the drawing through two of its `*` ends (any other `*` becomes H, as in `core`)."""
    from itertools import combinations
    st = [a.GetIdx() for a in m.GetAtoms() if _is_star(a) and a.GetDegree() == 1]
    if len(st) < 2 or len(st) > 4:
        return frozenset()
    out = set()
    for pair in combinations(st, 2):
        mm = m
        if len(st) > 2:  # an extra `*` becomes H, as strip_stars does for `core`
            rw = Chem.RWMol(m)
            for x in set(st) - set(pair):
                rw.GetAtomWithIdx(x).SetAtomicNum(1)
            mm = rw.GetMol()
            try:
                mm = Chem.RemoveHs(mm)
            except Exception:
                continue
        try:
            c = close_unit(mm)
        except Exception:
            c = None
        if c:
            out.add(c)
    return frozenset(out)


def closed_cores_of(p):
    """p.core_closed, made on first use (only a closed-ring gold needs it, for itself and its
    reading); building it for every reading nearly hung SanitizeMol on large fused polyimides."""
    if p.closed_src is not None:
        try:
            p.core_closed = closed_cores(p.closed_src)
        except Exception:
            p.core_closed = frozenset()
        p.closed_src = None
    return p.core_closed


def read(s: str, star_ends_are_sru: bool = True) -> Polymer:
    m = _from_esmiles(s) if isinstance(s, str) and "<sep>" in s else _mol(s)
    if m is None:
        return Polymer(ok=False, error="unreadable")
    try:
        m = side_chain_ends(expand_fixed_counts(end_group_count_ends(drop_redundant_outer(merge_duplicate_sgroups(m)))))
        if OPEN_CH3_ENDS:
            m = main_chain_ch3_ends(m)
    except Exception:  # an odd Sgroup (unreadable label ...): compare as written
        pass
    core_written = _canon(strip_stars(m))  # core is taken from the structure as written
    closed = False
    if CLOSED_RING:
        try:
            m, closed = open_closed_ring(m)
        except Exception:
            closed = False
    stars = [a.GetIdx() for a in m.GetAtoms() if _is_star(a)]
    p = Polymer(ok=True, n_stars=len(stars), core=core_written)

    sgs = [g for g in Chem.GetMolSubstanceGroups(m) if g.GetProp("TYPE") in POLYMER_SG_TYPES]
    in_sru: set[int] = set()
    cuts: list[list] = []
    ring_closed: list[bool] = []  # per SRU: 2+ crossing bonds, all ring bonds of a macrocycle (CYCLIC_MIN_RING / ONE_CH2)
    # a lone counter-ion (Na+, Cl- ...) outside every bracket goes with the unit that holds the opposite
    # charge, as a salt drawn inside the brackets does
    grouped = {i for g in sgs if g.GetProp("TYPE") != "COP" for i in g.GetAtoms()}
    # whole ion fragments (Cl-, Na+, also BF4-, PF6-, TFSI-: synthetic salts), not only single atoms
    ions = [fr for fr in Chem.GetMolFrags(m) if len(fr) <= 25 and not set(fr) & grouped
            and sum(m.GetAtomWithIdx(i).GetFormalCharge() for i in fr)
            and not any(_is_star(m.GetAtomWithIdx(i)) for i in fr)]
    qof = lambda fr: sum(m.GetAtomWithIdx(i).GetFormalCharge() for i in fr)
    for g in sgs:
        if g.GetProp("TYPE") == "COP" and g.HasProp("SUBTYPE"):
            p.copolymer_type = {"RAN": "ran", "ALT": "alt", "BLO": "blk"}.get(g.GetProp("SUBTYPE"), g.GetProp("SUBTYPE").lower())
        if g.GetProp("TYPE") == "COP":
            continue
        # MolParser lists the bracket `*` atoms inside the group; keep only real atoms.
        atoms = {i for i in g.GetAtoms() if not _is_star(m.GetAtomWithIdx(i))}
        if not atoms:
            continue
        net = sum(m.GetAtomWithIdx(i).GetFormalCharge() for i in atoms)
        for ion in list(ions):
            # only a counter-ion of a charged unit: the unit's net charge is opposite (a neutral or zwitterionic
            # unit next to a charged dye or ionic liquid keeps it apart)
            if net * qof(ion) < 0:
                net += qof(ion)
                atoms |= set(ion)
                ions.remove(ion)
        cut = []
        for b in m.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if (i in atoms) != (j in atoms):
                a, o = (i, j) if i in atoms else (j, i)
                cut.append((a, o, b.GetBondType()))
        p.srus.append(_canon(_submol(m, atoms, cut)))
        p.sru_atoms.append(frozenset(atoms))
        try:
            p.sru_labels.append(g.GetProp("LABEL") if g.HasProp("LABEL") else "n")
        except Exception:
            p.sru_labels.append("n")
        p.sru_open.append(sum(1 for _, o, _ in cut if _is_star(m.GetAtomWithIdx(o))))
        p.sru_methylene.append(all(m.GetAtomWithIdx(i).GetSymbol() == "C" and not m.GetAtomWithIdx(i).GetIsAromatic()
                                   and m.GetAtomWithIdx(i).GetTotalNumHs() == 2 for i in atoms))
        cuts.append(cut)
        ring_only = bool(cut) and all(m.GetBondBetweenAtoms(a, o).IsInRing() for a, o, _ in cut)
        p.cyclic = (p.cyclic or len(p.sru_atoms) == 1) and ring_only and not stars
        spacer = all(m.GetAtomWithIdx(i).GetSymbol() == "C" and not m.GetAtomWithIdx(i).GetIsAromatic()
                     and m.GetAtomWithIdx(i).GetTotalNumHs() == 2 for i in atoms)  # a (CH2)k count, not a unit
        ring_closed.append(len(cut) >= 2 and ring_only and not spacer)  # ring size checked after the loop
        in_sru |= atoms

    all_br = set().union(*p.sru_atoms) if p.sru_atoms else set()

    def _macro(a, o):  # the smallest ring through a crossing bond is a macrocycle, or a unit closed by one CH2 / CH
        bi = m.GetBondBetweenAtoms(a, o).GetIdx()
        ring = min((r for r in m.GetRingInfo().BondRings() if bi in r), key=len)
        if len(ring) >= CYCLIC_MIN_RING:
            return True
        atoms_r = {x for b_ in ring for x in (m.GetBondWithIdx(b_).GetBeginAtomIdx(), m.GetBondWithIdx(b_).GetEndAtomIdx())}
        out = [x for x in atoms_r if x not in all_br]
        if not (CYCLIC_ONE_CH2 and len(out) == 1):
            return False
        at = m.GetAtomWithIdx(out[0])
        return (at.GetSymbol() == "C" and not at.GetIsAromatic() and at.GetTotalNumHs() >= 1
                and at.GetHybridization() == Chem.HybridizationType.SP3)
    ring_closed = [rc and all(_macro(a, o) for a, o, _ in cut) for rc, cut in zip(ring_closed, cuts)]
    top_level = [not any(atoms < b for b in p.sru_atoms) for atoms in p.sru_atoms]
    variable = [bool(re.search(r"[A-Za-z]", lab)) for lab in p.sru_labels]
    linear_rest = all(len(cut) <= 2 for cut in cuts) and all(
        rc or not top or sp or not any(m.GetBondBetweenAtoms(a, o).IsInRing() for a, o, _ in cut)
        for rc, top, sp, cut in zip(ring_closed, top_level, p.sru_methylene, cuts))
    p.cyclic_backbone = linear_rest and any(rc and top and var for rc, top, var in zip(ring_closed, top_level, variable))
    for k, atoms in enumerate(p.sru_atoms):
        others = set().union(*(b for b in p.sru_atoms if b is not atoms and not (b < atoms or atoms < b))) if len(p.sru_atoms) > 1 else set()
        p.sru_rungs.append(sum(1 for a, o, _ in cuts[k] if o in others and m.GetBondBetweenAtoms(a, o).IsInRing()))
        parents = [j for j, b in enumerate(p.sru_atoms) if atoms < b]
        if not parents:
            p.sru_pendant.append(False)
            continue
        par = min(parents, key=lambda j: len(p.sru_atoms[j]))
        p.sru_pendant.append(not (_backbone(m, p.sru_atoms[par], cuts[par]) & atoms))

    if not p.srus and star_ends_are_sru and stars:
        # No bracket information: a drawing with `*` chain ends is one repeat unit.
        p.srus.append(_canon(m))
        p.closed_src = m  # closed cores made lazily (closed_cores_of)
        return p

    if in_sru:
        rest = {a.GetIdx() for a in m.GetAtoms() if a.GetIdx() not in in_sru and not _is_star(a)}
        top = [s_ for s_ in p.sru_atoms if not any(s_ < t for t in p.sru_atoms)]
        for comp in _components(m, rest):  # a core joining 3+ brackets = a star centre / branch point
            p.junctions.append(sum(1 for s_ in top if any(m.GetBondBetweenAtoms(a, b) is not None
                                                          for a in comp for b in s_)))
        if rest:
            # cut on a Kekulé copy. A macrocycle that RDKit perceives as
            # aromatic as a whole (BA-0062: aryl-C#C-aryl ring closed through drawn units outside the bracket) left
            # aromatic flags on the opened chain ("cc" for C#C), which neither sanitises nor parses back, so even the
            # gold failed its own end groups. Rings that stay whole are aromatic again after sanitising.
            frag = Chem.RWMol(m)
            try:
                Chem.Kekulize(frag, clearAromaticFlags=True)
            except Exception:
                frag = Chem.RWMol(m)
            cut = []
            for b in frag.GetBonds():
                i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                if (i in rest) != (j in rest) and (i in in_sru or j in in_sru):
                    a, o = (i, j) if i in rest else (j, i)
                    cut.append((a, o, b.GetBondType()))
            sub = _submol(frag, rest, cut)
            for f in Chem.GetMolFrags(sub, asMols=True, sanitizeFrags=False):
                p.end_groups.append(_canon(f))
    p.closed = closed
    if closed:
        p.cyclic = True
    p.closed_src = m  # closed cores made lazily (closed_cores_of)
    keep = [k for k, x in enumerate(p.srus) if x]
    for name in ("srus", "sru_atoms", "sru_labels", "sru_open", "sru_methylene", "sru_rungs", "sru_pendant"):
        v = getattr(p, name)
        if len(v) == len(p.srus):
            setattr(p, name, [v[k] for k in keep])
    p.end_groups = sorted(e for e in p.end_groups if e)
    return p


def _backbone(m, atoms, cut) -> set[int]:
    """Atoms of a bracketed unit on the shortest paths (inside the unit) between its crossing atoms."""
    ends = sorted({a for a, _, _ in cut})
    out = set(ends)
    for x in range(len(ends)):
        for y in range(x + 1, len(ends)):
            prev = {ends[x]: None}
            todo = [ends[x]]
            while todo and ends[y] not in prev:
                nxt = []
                for u in todo:
                    for nb in m.GetAtomWithIdx(u).GetNeighbors():
                        v = nb.GetIdx()
                        if v in atoms and v not in prev:
                            prev[v] = u
                            nxt.append(v)
                todo = nxt
            v = ends[y] if ends[y] in prev else None
            while v is not None:
                out.add(v)
                v = prev[v]
    return out


# ---------------------------------------------------------------------------
# repeat-unit identity

def _copies(sru, k: int):
    """k head-to-tail copies of a two-`*` repeat unit, as one longer unit (outer `*` kept)."""
    stars = [a.GetIdx() for a in sru.GetAtoms() if _is_star(a)]
    if len(stars) != 2 or any(sru.GetAtomWithIdx(s).GetDegree() != 1 for s in stars):
        return None
    if k == 1:
        return sru
    n = sru.GetNumAtoms()
    nb = [sru.GetAtomWithIdx(s).GetNeighbors()[0].GetIdx() for s in stars]
    bt = sru.GetBondBetweenAtoms(stars[1], nb[1]).GetBondType()
    rw = Chem.RWMol()
    for _ in range(k):
        rw.InsertMol(sru)
    drop = []
    for c in range(k - 1):
        rw.AddBond(c * n + nb[1], (c + 1) * n + nb[0], bt)
        drop += [c * n + stars[1], (c + 1) * n + stars[0]]
    for i in sorted(drop, reverse=True):
        rw.RemoveAtom(i)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return None
    return out


def frame_key(sru) -> str | None:
    """The same key for every frame shift and direction of a two-`*` repeat unit:
    in a dimer, cut one backbone bond and the bond one period further, and keep
    the smallest canonical SMILES of the piece in between."""
    dimer = _copies(sru, 2)
    if dimer is None:
        return None
    n = sum(1 for a in sru.GetAtoms() if not _is_star(a))
    stars = [a.GetIdx() for a in dimer.GetAtoms() if _is_star(a)]
    path = list(Chem.GetShortestPath(dimer, stars[0], stars[1]))
    period = (len(path) - 2) // 2
    bonds = [dimer.GetBondBetweenAtoms(path[i], path[i + 1]) for i in range(len(path) - 1)]
    keys = []
    for i in range(period + 1):
        b1, b2 = bonds[i], bonds[i + period]
        if b1.IsInRing() or b2.IsInRing() or b1.GetIdx() == b2.GetIdx():  # period 0: no frame to cut (crash)
            continue
        cut = Chem.FragmentOnBonds(dimer, [b1.GetIdx(), b2.GetIdx()], dummyLabels=[(0, 0), (0, 0)])
        for frag_atoms in Chem.GetMolFrags(cut):
            if path[i + 1] in frag_atoms:
                if sum(1 for j in frag_atoms if not _is_star(cut.GetAtomWithIdx(j))) == n:
                    keys.append(Chem.MolFragmentToSmiles(cut, frag_atoms, isomericSmiles=False))
                break
    return min(keys) if keys else None


def same_sru(a: str, b: str) -> bool:
    if a == b:
        return True
    ma, mb = _mol(a), _mol(b)
    if ma is None or mb is None:
        return False
    na = sum(1 for x in ma.GetAtoms() if not _is_star(x))
    nb = sum(1 for x in mb.GetAtoms() if not _is_star(x))
    if not na or not nb:
        return False
    lcm = na * nb // gcd(na, nb)
    if lcm > MAX_UNIT_ATOMS:
        return False
    ca, cb = _copies(ma, lcm // na), _copies(mb, lcm // nb)
    if ca is None or cb is None:  # not a simple two-ended unit (network, R groups): plain comparison
        return _canon(ma) == _canon(mb)
    ka, kb = frame_key(ca), frame_key(cb)
    return ka is not None and ka == kb


def same_sru_set(gold: list[str], pred: list[str]) -> bool:
    if len(gold) != len(pred):
        return False
    left = list(pred)
    for g in gold:
        hit = next((i for i, p in enumerate(left) if same_sru(g, p)), None)
        if hit is None:
            return False
        left.pop(hit)
    return True


ARCHITECTURES = ("homopolymer", "block", "random_alternating", "graft_comb", "star",
                 "dendritic_hyperbranched", "network", "cyclic")


def _components(m, atoms):
    atoms, out = set(atoms), []
    while atoms:
        seed = atoms.pop()
        comp, todo = {seed}, [seed]
        while todo:
            a = todo.pop()
            for nb in m.GetAtomWithIdx(a).GetNeighbors():
                j = nb.GetIdx()
                if j in atoms:
                    atoms.discard(j)
                    comp.add(j)
                    todo.append(j)
        out.append(comp)
    return out


def _n_ends(sru: str) -> int:
    m = _mol(sru)
    return sum(1 for a in m.GetAtoms() if _is_star(a)) if m is not None else 0


_FRACTION = re.compile(r"^\s*\d*\.?\d+\s*-\s*[A-Za-z]")  # 1-x, 1-x-y, 0.10-x
_DECIMAL = re.compile(r"^\s*0?\.\d+\s*$")


def _composition(labels: list[str]) -> set[int]:
    """Units whose counts give a composition, not chain lengths: a complement such as x / 1-x
    (p / 1-p, x / y / 1-x-y, 0.10-x), decimal fractions that add up to 1 or percentages that add up
    to 100. Empty if none."""
    frac = [k for k, x in enumerate(labels) if _FRACTION.match(x)]
    names = {v for k in frac for v in re.findall(r"[A-Za-z]+", labels[k])}
    out = set(frac) | {k for k, x in enumerate(labels) if x.strip() in names}
    pct = [k for k, x in enumerate(labels) if re.fullmatch(r"\s*\d+(\.\d+)?\s*%\s*", x)]
    if len(pct) >= 2 and abs(sum(float(labels[k].strip().rstrip("%")) for k in pct) - 100) <= 3:
        out |= set(pct)  # 70% / 30%
    dec = [k for k, x in enumerate(labels) if _DECIMAL.match(x)]
    if len(dec) >= 2 and abs(sum(float(labels[k]) for k in dec) - 1) <= 0.03:
        out |= set(dec)
    elif out:
        out |= set(dec)  # 0.10-x, x, 0.49, 0.41
    return out if len(out) >= 2 else set()


def architecture_of(p: Polymer) -> str | None:
    """Architecture class as far as one structure string shows it.

    In order:
    cyclic: every bracket sits on a ring bond and there is no open chain end; also (CYCLIC_BACKBONE) any
    top-level bracket whose two or more crossing bonds are all ring bonds (the backbone closes a ring through the unit):
    a tadpole (ring + linear tail) and a cyclic brush (ring with bracketed side chains) are cyclic.
    dendritic_hyperbranched also when a bracket's label says so ("hb", "hyperbranched").
    A nested bracket around one CH2 ((CH2)k) is a spacer length, not a unit, and is left out (R4).
    random_alternating: a COP ran/alt group; counts that give a composition (x / 1-x, fractions
    adding to 1, percentages adding to 100) or one outer bracket around two or more different units on its backbone,
    when no other independent unit is present (R1).
    network: a unit with four chain ends (crossings into another unit through a ring are ladder
    rungs, not ends; a lone unit with four open ends is a double-strand ladder, R3), or two or more
    three-ended units joined by a piece outside the brackets (R2).
    dendritic_hyperbranched: a three-ended (AB2) unit.
    graft_comb: a bracketed side chain (a bracket nested off its parent's backbone), whatever the
    backbone, or two branch points; star: one piece joining three or more brackets, or three or more equal
    brackets (also miktoarm and block-arm stars); otherwise equal brackets = homopolymer and
    different ones = block. A bracket nested on its parent's backbone is a sequence, not a graft.
    A dendrimer drawn in full has no brackets: not predicted."""
    if not p.ok or not p.srus:
        return None
    if p.cyclic or (CYCLIC_BACKBONE and p.cyclic_backbone):
        # a cyclic backbone wins over graft / star / block (tadpole, cyclic brush, cyclic block)
        return "cyclic"
    n = len(p.srus)
    full = len(p.sru_labels) == n and len(p.sru_pendant) == n
    sets = p.sru_atoms if len(p.sru_atoms) == n else [frozenset([-1 - i]) for i in range(n)]  # no bracket groups
    inside = lambda i, j: sets[i] < sets[j]
    keep = [i for i in range(n) if not (full and p.sru_methylene[i] and len(sets[i]) == 1 and any(inside(i, j) for j in range(n)))]
    if full and any(re.search(r"(?i)\bhb\b|hyperbranch", x) for x in p.sru_labels):  # "n, hb" under the bracket
        return "dendritic_hyperbranched"
    # R2 before R1 (a bridge between separately bracketed chains is a network,
    # whatever composition labels x / 1-x the brackets carry; WR-0049)
    if EARLY_NETWORK and full and any(j >= 2 for j in p.junctions) and \
            sum(1 for i in keep if _n_ends(p.srus[i]) - p.sru_rungs[i] >= 3) >= 2:
        return "network"
    if full:  # R1
        comp = {keep[k] for k in _composition([p.sru_labels[i] for i in keep])}
        if comp and all(i in comp or any(inside(c, i) for c in comp) or any(inside(i, j) for j in keep) for i in keep):
            return "random_alternating"
        for w in keep:
            kids = [i for i in keep if inside(i, w) and not p.sru_pendant[i]]
            if (len(kids) >= 2 and not all(same_sru(p.srus[kids[0]], p.srus[k]) for k in kids[1:])
                    and all(i == w or i in kids or inside(i, w) for i in keep)):
                return "random_alternating"
    if p.copolymer_type in ("ran", "alt", "stat"):
        return "random_alternating"
    # a bracket with one bond out and a number of 3 or more (R( arm )4: four arms on a core) is a star.
    # Guards (benchmark BM-0156, a DP label 240 on a diblock's end unit): an arm count is 3-12 and the arm holds
    # its own bracketed unit
    if full and any(re.fullmatch(r"\d+", p.sru_labels[i].strip()) and 3 <= int(p.sru_labels[i]) <= 12
                    and _n_ends(p.srus[i]) == 1 and any(inside(j, i) for j in keep if j != i) for i in keep):
        return "star"
    ends = {i: _n_ends(p.srus[i]) - (p.sru_rungs[i] if full else 0) for i in keep}
    if full and len(keep) == 1 and ends[keep[0]] == 4 and p.sru_open[keep[0]] == 4:  # R3: ladder
        ends[keep[0]] = 2
    if any(e >= 4 for e in ends.values()):
        return "network"
    three = [i for i in keep if ends[i] == 3]
    if len(three) >= 2 and any(j >= 2 for j in p.junctions):  # R2
        return "network"
    pendant = [i for i in keep if (p.sru_pendant[i] if full else any(inside(i, j) for j in keep))]
    nested = any(inside(i, j) for i in keep for j in keep)
    if three and not nested:
        return "dendritic_hyperbranched"
    top = [i for i in keep if not any(inside(i, j) for j in keep)]
    same_top = all(same_sru(p.srus[top[0]], p.srus[x]) for x in top[1:])
    branch_points = sum(1 for j in p.junctions if j >= 3)
    if pendant or branch_points >= 2:
        return "graft_comb"
    if branch_points == 1:
        return "star"
    if same_top:
        return "star" if len(top) >= 3 else "homopolymer"
    return "block"


def core_capped(gold_core: str, pred_core: str, max_extra: int = 2) -> bool:
    """Gold core found inside the prediction, with at most `max_extra` extra heavy atoms
    (the usual failure: the model caps the chain ends with CH3 instead of brackets)."""
    g, q = _mol(gold_core), _mol(pred_core)
    if g is None or q is None:
        return False
    extra = q.GetNumHeavyAtoms() - g.GetNumHeavyAtoms()
    return 0 <= extra <= max_extra and q.HasSubstructMatch(g)


def counts(xs) -> Counter:
    return Counter(xs)
