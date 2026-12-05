"""Per-item scores for one prediction against one gold structure.

Levels (all ignore stereochemistry; `exact_stereo` keeps it):
  exact          canonical SMILES equal (brackets/Sgroups ignored, `*` kept)
  core           real atoms equal after removing every `*` (brackets ignored)
  core_capped    gold core inside the prediction with <= 2 extra heavy atoms
                 (chain ends capped with CH3 etc. instead of brackets)
  sru            same set of repeat units (frame shift / direction / doubling allowed)
  end_groups     same end groups (always: open chain ends in the gold mean none in the answer)
  architecture   same architecture class (only where the gold names one; see architecture_of); block and
                 random_alternating count as one class, linear_copolymer;
  polymer_full sru and end groups and architecture, each where defined (and core)
"""
from __future__ import annotations

from rdkit import Chem

import re

from .polymer import (_canon, _from_esmiles, _mol, architecture_of, core_capped, expand_fixed_counts, read, same_sru,
                      same_sru_set)

_NUM = re.compile(r"^\d+(\.\d+)?$")


def _iso(m):
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(m, sanitize=False)) if m is not None else None
    except Exception:
        return None


# authors draw block and statistical/alternating formulas inconsistently, so the
# architecture level does not separate them: both are one class of linear copolymers (gold and every model alike)
_MERGED = {"block": "linear_copolymer", "random_alternating": "linear_copolymer"}


def arch_class(a: str | None) -> str | None:
    return _MERGED.get(a, a) if a else a


def _dative_sync():
    """With polymer.DATIVE_AS_SINGLE on, dative_single's Chem proxy is (re)installed in every polymer_eval
    module before each item (a module imported since is patched too, as night/dev_score does); off puts the real Chem back."""
    from . import polymer as _P, dative_single as _DS
    if _P.DATIVE_AS_SINGLE:
        _DS.install()
    elif _DS.installed():
        _DS.uninstall()


def score(gold: str, pred: str | None, category: str = "", gold_architecture: str = "",
          gold_end_groups: list[str] | None = None) -> dict:
    _dative_sync()
    out = dict(valid=False, exact=False, exact_stereo=False, core=False, core_capped=False,
               sru=None, end_groups=None, architecture=None, polymer_full=None)
    g, p = read(gold), read(pred or "")
    if not g.ok:
        out["gold_error"] = g.error
        return out
    if not p.ok:  # an unreadable answer is a failure at every level that applies
        if category == "polymer" or (not category and g.srus):
            out.update(sru=False, end_groups=False, polymer_full=False)
            if gold_architecture:
                out["architecture"] = False
        return out
    out["valid"] = True
    # whole structures, labels included (abbreviations expanded, R groups kept), brackets ignored
    gm = _mol(gold)
    pm = _from_esmiles(pred) if "<sep>" in pred else _mol(pred)
    if category == "markush" and gm is not None and pm is not None:
        # in Markush drawings '*' and R are the same thing (first-pass gold writes R groups as '*')
        for m_ in (gm, pm):
            for a in m_.GetAtoms():
                if a.GetAtomicNum() == 0:
                    a.SetIsotope(0)
    # fixed counts written out first ((CH2)6 vs (CH2)8 are different molecules)
    def _fx(m_):
        try:
            return expand_fixed_counts(m_, small=category not in ("polymer", "markush", "")) if m_ is not None else m_
        except Exception:
            return m_
    g_fixed = gm is not None and _fx(gm).GetNumAtoms() != gm.GetNumAtoms()  # the gold has a written-out fixed count
    gm, pm = _fx(gm), _fx(pm)
    out["exact"] = _canon(gm) == _canon(pm)
    out["exact_stereo"] = _iso(gm) == _iso(pm)
    out["core"] = g.core == p.core
    if getattr(g, "closed", False):  # a closed-ring gold; any frame / direction of the unit matches its core
        from .polymer import closed_cores_of
        out["core"] = bool(closed_cores_of(g) & closed_cores_of(p))
    out["core_capped"] = out["core"] or core_capped(g.core, p.core)

    if category == "polymer" or (not category and g.srus):
        out["sru"] = bool(g.srus) and same_sru_set(g.srus, p.srus)
        # a gold drawing with a fixed count ((CH2)6 ...) is compared unit by unit without the repeat tolerance, so
        # [(CH2)6]n and [(CH2)8]n differ
        if out["sru"] and g_fixed:
            # same frame up to rotation / reversal, but no doubling: equal heavy-atom counts unit by unit
            def _n(u):
                m_ = _mol(u)
                return sum(1 for x in m_.GetAtoms() if x.GetAtomicNum() != 0) if m_ is not None else -1
            pool = list(p.srus)
            ok = len(g.srus) == len(pool)
            for gs in g.srus:
                j = next((k for k, ps in enumerate(pool) if _n(ps) == _n(gs) and same_sru(gs, ps)), None)
                if j is None:
                    ok = False
                    break
                pool.pop(j)
            out["sru"] = ok
        # a number written at a gold bracket (degree of polymerisation)
        # must be the reading's number on the matching unit; a gold letter is not compared (a reading number there
        # is only counted, "letter_vs_number")
        gl = [str(x).strip() for x in g.sru_labels] if len(g.sru_labels) == len(g.srus) else []
        pl = [str(x).strip() for x in p.sru_labels] if len(p.sru_labels) == len(p.srus) else []
        if out["sru"] and gl and pl:
            used = set()
            for gs, lab in zip(g.srus, gl):
                if not _NUM.match(lab):
                    continue
                hit = next((j for j, ps in enumerate(p.srus) if j not in used and _NUM.match(pl[j])
                            and float(pl[j]) == float(lab) and same_sru(gs, ps)), None)
                if hit is None:
                    out["sru"] = False
                    break
                used.add(hit)
        if gl and pl:
            out["letter_vs_number"] = any(not _NUM.match(lab) and any(_NUM.match(pl[j]) and same_sru(gs, ps) for j, ps in enumerate(p.srus))
                                          for gs, lab in zip(g.srus, gl))
        # end groups always compared: open chain ends in the gold mean no end group in the answer either
        ge = sorted(gold_end_groups) if gold_end_groups is not None else g.end_groups
        out["end_groups"] = sorted(str(_canon(_mol(e))) for e in ge) == sorted(str(x) for x in p.end_groups)
        if gold_architecture:
            out["architecture"] = arch_class(architecture_of(p)) == arch_class(gold_architecture.lower())
        parts = [out["sru"], out["end_groups"], out["architecture"]]
        out["polymer_full"] = all(x for x in parts if x is not None)
        from . import polymer as _P
        if _P.FULL_NEEDS_CORE and out.get("core") is not True:  # completely correct needs a correct core
            out["polymer_full"] = False
    out["pred_srus"] = p.srus
    out["pred_end_groups"] = p.end_groups
    return out


_LEVELS = ["valid", "exact", "core", "core_capped", "sru", "end_groups", "architecture", "polymer_full"]


def with_alts(s: dict, alts: list, pred, category: str = "", gold_architecture: str = "", structure_only=False, post=None):
    """A reading passes a level when it matches the gold (score ``s``) or any second accepted gold in
    ``alts``; each level takes its best. Returns (scores, matched, by_level): matched is
    "gold" or "alt:N" (the first alt that passes the top level the gold misses); by_level names, per level that only
    an alt passes, that alt ("exact=alt:1;core=alt:1"), for the audit.
    post(alt, t) -> t, when given, is applied to each alt's scores before the merge (arch2axis per alt)."""
    matched, gained = "gold", {}
    for n, alt in enumerate(alts, 1):
        t = score(alt, pred, category, gold_architecture)
        if structure_only:
            t.update(sru=None, end_groups=None, architecture=None, polymer_full=None)
        if post is not None:
            t = post(alt, t)
        top = "polymer_full" if s.get("polymer_full") is not None else "exact"
        if t.get(top) and not s.get(top) and matched == "gold":
            matched = f"alt:{n}"
        for k in _LEVELS:
            if t.get(k) and not s.get(k):
                gained.setdefault(k, f"alt:{n}")
        s = dict(s, **{k: None if s.get(k) is None and t.get(k) is None else bool(s.get(k)) or bool(t.get(k)) for k in _LEVELS})
    return s, matched, ";".join(f"{k}={v}" for k, v in gained.items())
