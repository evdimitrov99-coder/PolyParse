"""Chemical sense of an answer, without the gold: flags that mark it as suspect.

check(cxsmiles, graph=None) -> list of flags (empty = nothing found). Flags:
  unreadable      RDKit cannot read the answer at all
  valence         an atom with more bonds than it can have (pentavalent C, divalent F ...)
  peroxide        O-O single bond outside a ring (rare in polymers, common misreading)
  halogen_bridge  a halogen bonded to two atoms
  fragments       more than one organic piece (counter-ions of one atom do not count)
  charge          net charge left over with no counter-ion drawn
  radical         an atom with an unpaired electron
  lone_bracket    a repeat unit with a single bracket (needs two, or more for a branch)
  bracket_dropped a bracket the read-back could not place (graph only)
  count_unused    more counts written than repeat units (graph only)
  no_unit_open    open chain ends but no repeat unit
"""
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HALOGENS = {"F", "Cl", "Br", "I"}


def _mol(s):
    ps = Chem.SmilesParserParams()
    ps.removeHs = False
    ps.sanitize = False
    m = Chem.MolFromSmiles(s, ps)
    return m


def check(cxsmiles: str | None, graph: dict | None = None) -> list[str]:
    flags = []
    m = _mol(cxsmiles) if cxsmiles else None
    if m is None:
        return ["unreadable"]
    try:
        Chem.SanitizeMol(Chem.Mol(m))
    except Exception:
        flags.append("valence")
    m.UpdatePropertyCache(strict=False)
    for b in m.GetBonds():
        a, c = b.GetBeginAtom(), b.GetEndAtom()
        if b.GetBondType() == Chem.BondType.SINGLE and a.GetSymbol() == "O" and c.GetSymbol() == "O" and not b.IsInRing():
            flags.append("peroxide")
            break
    if any(a.GetSymbol() in HALOGENS and a.GetDegree() > 1 for a in m.GetAtoms()):
        flags.append("halogen_bridge")
    frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
    organic = [f for f in frags if f.GetNumAtoms() > 1 or f.GetAtomWithIdx(0).GetFormalCharge() == 0
               and f.GetAtomWithIdx(0).GetAtomicNum() != 0]
    if len(organic) > 1:
        flags.append("fragments")
    q = sum(a.GetFormalCharge() for a in m.GetAtoms())
    ions = [f for f in frags if f.GetNumAtoms() == 1 and f.GetAtomWithIdx(0).GetFormalCharge()]
    if q != 0 and not ions:
        flags.append("charge")
    if any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):
        flags.append("radical")
    srus = [g for g in Chem.GetMolSubstanceGroups(m) if g.GetProp("TYPE") == "SRU"]
    for g in srus:
        U = set(g.GetAtoms())
        cross = sum(1 for b in m.GetBonds() if (b.GetBeginAtomIdx() in U) != (b.GetEndAtomIdx() in U))
        if cross == 1:
            flags.append("lone_bracket")
            break
    stars = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 0 and not a.GetIsotope() and not a.HasProp("atomLabel"))
    if stars and not srus:
        flags.append("no_unit_open")
    if graph:
        sym = graph.get("symbols", [])
        nb = {i: 0 for i, s in enumerate(sym) if s == "[Bkt]"}
        for u, v, _ in graph.get("bonds", []):
            for x in (u, v):
                if x in nb:
                    nb[x] += 1
        if any(k < 2 for k in nb.values()):
            flags.append("bracket_dropped")
        counts = sum(1 for s in sym if s.startswith("[^"))
        if counts > max(len(srus), 1) and srus:
            flags.append("count_unused")
    return flags
