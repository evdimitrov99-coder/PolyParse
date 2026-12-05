"""Structure keys: is a new training structure the same as a structure of an evaluation set?

key_set(smiles) -> set of (key_type, sha1 hex) for one structure (SMILES or CXSMILES):
  full      canonical SMILES without stereo, CX extension dropped (brackets ignored), * atoms kept
  nostar    the same after deleting every * (dummy) atom
  ik14      first block of the InChIKey of the nostar molecule (connectivity; stable across RDKit versions)
  frag_nostar / frag_ik14   the same two for every fragment with 10 or more heavy atoms (drawings of several parts)
skel_keys(smiles) -> weaker keys: the whole skeleton (largest fragment, uncharged) and each bracketed repeat unit alone.
The generator (gen2/gen.py, --leak-root this folder, --leak-keys a csv with a sha1 column) drops every structure that has
a key in the csv.
"""
import hashlib

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def _h(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _mol(smiles: str):
    s = (smiles or "").strip()
    if not s:
        return None
    m = Chem.MolFromSmiles(s)
    if m is None:
        ps = Chem.SmilesParserParams()
        ps.sanitize = False
        m = Chem.MolFromSmiles(s, ps)
        if m is None:
            return None
        try:
            m.UpdatePropertyCache(strict=False)
        except Exception:
            pass
    return m


def _nostar(m):
    rw = Chem.RWMol(m)
    for a in sorted((a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0), reverse=True):
        rw.RemoveAtom(a)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        try:
            out.UpdatePropertyCache(strict=False)
        except Exception:
            pass
    return out


def _can(m):
    try:
        m = Chem.Mol(m)
        Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(m, isomericSmiles=False)
    except Exception:
        return None


def _ik14(m):
    try:
        k = Chem.MolToInchiKey(m)
        return k.split("-")[0] if k else None
    except Exception:
        return None


def key_set(smiles: str) -> set:
    m = _mol(smiles)
    if m is None:
        return set()
    keys = set()
    c = _can(m)
    if c:
        keys.add(("full", _h(c)))
    ns = _nostar(m)
    c = _can(ns)
    if c:
        keys.add(("nostar", _h(c)))
    k = _ik14(ns)
    if k:
        keys.add(("ik14", _h(k)))
    try:
        frags = Chem.GetMolFrags(ns, asMols=True, sanitizeFrags=False)
    except Exception:
        frags = ()
    if len(frags) > 1:
        for f in frags:
            if f.GetNumHeavyAtoms() >= 10:
                c = _can(f)
                if c:
                    keys.add(("frag_nostar", _h(c)))
                k = _ik14(f)
                if k:
                    keys.add(("frag_ik14", _h(k)))
    return keys


# --- skeleton keys
# skel: whole structure, * -> H (dummy atoms deleted), charges neutralised, stereo dropped, largest fragment,
#       InChIKey first block. sru: the same on the atoms of each SRU bracket (Sg type SRU) alone.
def _uncharge(m):
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        return rdMolStandardize.Uncharger().uncharge(m)
    except Exception:
        return m


def _largest(m):
    try:
        fr = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
        return max(fr, key=lambda f: f.GetNumHeavyAtoms()) if fr else m
    except Exception:
        return m


def _skel14(m):
    if m is None or m.GetNumAtoms() == 0:
        return None
    m = _uncharge(_largest(_nostar(m)))
    try:
        m = Chem.Mol(m)
        Chem.RemoveStereochemistry(m)
    except Exception:
        pass
    return _ik14(m)


def skel_keys(smiles: str) -> set:
    """{("skel", sha1)} plus {("sru", sha1, n_heavy)} for every SRU bracket"""
    m = _mol(smiles)
    if m is None:
        return set()
    out = set()
    k = _skel14(m)
    if k:
        out.add(("skel", _h(k), m.GetNumHeavyAtoms()))
    try:
        sgs = list(Chem.GetMolSubstanceGroups(m))
    except Exception:
        sgs = []
    for sg in sgs:
        try:
            if sg.GetProp("TYPE") != "SRU":
                continue
            keep = set(sg.GetAtoms())
        except Exception:
            continue
        rw = Chem.RWMol(m)
        for a in sorted((a.GetIdx() for a in rw.GetAtoms() if a.GetIdx() not in keep), reverse=True):
            rw.RemoveAtom(a)
        sub = rw.GetMol()
        try:
            Chem.SanitizeMol(sub)
        except Exception:
            try:
                sub.UpdatePropertyCache(strict=False)
            except Exception:
                pass
        n = sum(1 for a in sub.GetAtoms() if a.GetAtomicNum() > 1)
        k = _skel14(sub)
        if k and n > 0:
            out.add(("sru", _h(k), n))
    return out
