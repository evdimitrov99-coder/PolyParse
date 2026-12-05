"""Dative bonds count as single bonds (DATIVE_AS_SINGLE).

RDKit's sanitize turns a single bond to a metal whose ligand atom is over its valence into a dative arrow. With this rule on,
every dative bond of the gold and of the reading becomes a single bond before they are compared, at every level: while
installed, the `Chem` name of every polymer_eval module and of the rule modules is a thin proxy of rdkit.Chem whose functions
run unchanged and then turn every dative bond of the molecule they were given or returned into a single bond. A reading
writes such a bond as a plain single bond, which RDKit cannot always sanitize (an aromatic pyridine nitrogen on a metal):
only where parsing fails, each ligand atom over its valence gets +1 charge and no implicit hydrogen for the sanitize, and
its charge is put back right after, so the molecule is the single-bonded one the gold becomes."""
import sys

from rdkit import Chem
from rdkit.Chem import AllChem

DATIVE = (Chem.BondType.DATIVE, Chem.BondType.DATIVEONE, Chem.BondType.DATIVEL, Chem.BondType.DATIVER)
MODULES = ("net_cut", "r_end", "arch2axis", "onium")
_SAVED = {}


def fix(m):
    """every dative bond of m -> SINGLE; returns how many"""
    n = 0
    try:
        for b in m.GetBonds():
            if b.GetBondType() in DATIVE:
                b.SetBondType(Chem.BondType.SINGLE); n += 1
        if n:
            m.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    return n


NONMETAL = {0, 1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 33, 34, 35, 36, 52, 53, 54, 85, 86}
_PT = Chem.GetPeriodicTable()


def _over_ligands(m):
    """non-metal atoms with a single bond to a metal whose valence is above their largest normal valence"""
    try:
        m.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    out = []
    for a in m.GetAtoms():
        z = a.GetAtomicNum()
        if z in NONMETAL and z > 1 and any(b.GetBondType() == Chem.BondType.SINGLE and b.GetOtherAtom(a).GetAtomicNum() not in NONMETAL
                                           for b in a.GetBonds()):
            zz = z - a.GetFormalCharge()
            vl = [v for v in _PT.GetValenceList(zz)] if 0 < zz < 119 else []
            if not vl or max(vl) < 0:
                continue
            val = sum(b.GetValenceContrib(a) for b in a.GetBonds()) + a.GetNumExplicitHs()
            if val > max(vl) + 1e-6:
                out.append(a)
    return out


def _sanitize_as_dative(m, real_sanitize):
    """the retry: over-valent ligand atoms +1 charge, no implicit H, sanitize, charges back. True if it worked (m changed in place)"""
    lig = _over_ligands(m)
    if not lig:
        return False
    keep = [(a, a.GetFormalCharge(), a.GetNoImplicit(), a.GetNumExplicitHs()) for a in lig]
    for a, q, _, h in keep:
        a.SetFormalCharge(q + 1); a.SetNoImplicit(True); a.SetNumExplicitHs(h)
    try:
        real_sanitize(m)
        ok = True
    except Exception:
        ok = False
    for a, q, ni, h in keep:
        a.SetFormalCharge(q); a.SetNoImplicit(ni); a.SetNumExplicitHs(h)
    try:
        m.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    if ok:
        RETRIED[0] += 1
    return ok


RETRIED = [0]


def _mol_from_smiles(*a, **k):
    real = Chem.MolFromSmiles
    m = real(*a, **k)
    if m is not None or not a:
        return _fix_any(m)
    p = a[1] if len(a) > 1 else k.get("params", None)
    if isinstance(p, Chem.SmilesParserParams):
        if not p.sanitize:
            return m
        p.sanitize = False
        try:
            m = real(a[0], p)
        finally:
            p.sanitize = True
        rm_h = p.removeHs
    else:
        if (a[1] if len(a) > 1 and isinstance(a[1], bool) else k.get("sanitize", True)) is False:
            return m
        m = real(a[0], sanitize=False)
        rm_h = True
    if m is None:
        return None
    fix(m)
    if not _sanitize_as_dative(m, Chem.SanitizeMol):
        return None
    if rm_h:
        try:
            m = Chem.RemoveHs(m, sanitize=False)
        except Exception:
            return None
    return _fix_any(m)


def _sanitize(m, *a, **k):
    fix(m)
    try:
        r = Chem.SanitizeMol(m, *a, **k)
    except Exception:
        fix(m)
        if not _sanitize_as_dative(m, lambda x: Chem.SanitizeMol(x, *a, **k)):
            raise
        r = Chem.SanitizeFlags.SANITIZE_NONE
    fix(m)
    return r


_SPECIAL = {"MolFromSmiles": _mol_from_smiles, "SanitizeMol": _sanitize}


def _fix_any(x):
    if isinstance(x, Chem.Mol):
        fix(x)
    elif isinstance(x, (tuple, list)):
        for y in x:
            if isinstance(y, Chem.Mol):
                fix(y)
    return x


class _Proxy:
    def __init__(self, mod):
        self._mod = mod
        self._w = {}

    def __getattr__(self, name):
        v = getattr(self._mod, name)
        if isinstance(v, type) or not callable(v) or name.startswith("_"):
            return v   # classes (Mol, RWMol, Atom, BondType ...), constants and submodules pass through
        w = self._w.get(name)
        if w is None and self._mod is Chem and name in _SPECIAL:
            w = self._w[name] = _SPECIAL[name]
        if w is None:
            def w(*a, _v=v, **k):
                if a and isinstance(a[0], Chem.Mol):
                    fix(a[0])
                r = _v(*a, **k)
                if a and isinstance(a[0], Chem.Mol):
                    fix(a[0])   # in-place calls: SanitizeMol, Kekulize ...
                return _fix_any(r)
            self._w[name] = w
        return w


def _targets():
    me = sys.modules.get(__name__)
    for name, mod in list(sys.modules.items()):
        # never this module itself: as polymer_eval.dative_single it matches the prefix, and its own MolFromSmiles / SanitizeMol
        # calls must stay the real ones (proxied, the retry recursed into itself and a Ru(tpy)2 end group no longer parsed back;
        # BA-0005 / BA-0175)
        if mod is not None and mod is not me and (name == "polymer_eval" or name.startswith("polymer_eval.") or name in MODULES):
            yield mod


# the scorer modules polymer_eval imports lazily, inside functions (polymer.py: condensed, onium; evaluate.py: r_end, net_cut;
# score.py: polymer): imported here before the proxy goes in
LAZY = ("polymer_eval.polymer", "polymer_eval.condensed", "polymer_eval.onium", "polymer_eval.r_end", "polymer_eval.net_cut",
        "polymer_eval.score", "polymer_eval.evaluate", "polymer_eval.sanity", "polymer_eval.graded")
_PROXIES = {}


def install():
    """patch every target module loaded now; safe to call again (dev_score calls it before every item while the flag is on, so a
    module loaded later is patched too). Returns the number of patched names."""
    import importlib
    for name in LAZY:
        try:
            importlib.import_module(name)
        except Exception:
            pass
    if not _PROXIES:
        _PROXIES.update(Chem=_Proxy(Chem), AllChem=_Proxy(AllChem))
    for mod in _targets():
        for attr, real in (("Chem", Chem), ("AllChem", AllChem)):
            prox = _PROXIES[attr]
            if getattr(mod, attr, None) is real:
                _SAVED[(mod.__name__, attr)] = (mod, real)
                setattr(mod, attr, prox)
            ns = getattr(mod, "_ns", None)   # arch2axis runs a copy of architecture_of in its own namespace
            if isinstance(ns, dict) and ns.get(attr) is real:
                _SAVED[(mod.__name__ + "._ns", attr)] = (ns, real)
                ns[attr] = prox
    return len(_SAVED)


def unpatched():
    """target modules that still hold the real Chem / AllChem (empty while installed)"""
    out = []
    for mod in _targets():
        for attr, real in (("Chem", Chem), ("AllChem", AllChem)):
            if getattr(mod, attr, None) is real or (isinstance(getattr(mod, "_ns", None), dict) and mod._ns.get(attr) is real):
                out.append(f"{mod.__name__}.{attr}")
    return out


def uninstall():
    for (_, attr), (mod, real) in list(_SAVED.items()):
        if isinstance(mod, dict):
            mod[attr] = real
        else:
            setattr(mod, attr, real)
    _SAVED.clear()


def installed():
    return bool(_SAVED)
