"""Graded secondary measure: how much of the gold structure a
reading gets right, so large fully drawn dendrimers (median 126 heavy atoms, up to 624) are not scored all or nothing.

Definition: both structures are read as the scorer reads them (abbreviations
and fixed counts written out, R groups and named pseudo-atoms kept as their own labelled atoms, ions kept), brackets and
open-end stars dropped, hydrogens implicit. Each heavy atom gets its environment of radius 2 (Morgan, with element,
isotope label (named pseudo-atoms and R groups), degree, hydrogens, charge, ring and aromatic flags as atom
invariants); each bond gets (bond order, the radius-1 environments of its two atoms, sorted). Atom F1 and bond F1 are
the F1 of the two multisets (2 |intersection| / (|gold| + |reading|)). Gold against itself is 1.0; an unreadable or
empty reading is 0. Limit: a local measure; two structures joined differently can still score 1.0, so it never
replaces exact or the polymer levels. Deterministic, about 0.05 s at 1,000 atoms.

usage: python -m polymer_eval.graded --manifest M --runs DIR [--models a,b]
"""
import argparse, csv, json, sys
from collections import Counter
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from .polymer import _from_esmiles, _mol, expand_fixed_counts, main_chain_ch3_ends

RDLogger.DisableLog("rdApp.*")


def _heavy(s, open_ch3_ends=False):
    m = _from_esmiles(s) if isinstance(s, str) and "<sep>" in s else _mol(s)
    if m is None:
        return None
    try:
        m = expand_fixed_counts(m)
        if open_ch3_ends:  # the run's variant: a bare carbon just outside a main-chain bracket is an open end
            m = main_chain_ch3_ends(m)
    except Exception:
        pass
    rw = Chem.RWMol(m)
    Chem.ClearMolSubstanceGroups(rw)
    for a in sorted((a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0 and not a.GetIsotope()), reverse=True):
        rw.RemoveAtom(a)
    out = rw.GetMol()
    try:
        out = Chem.RemoveHs(out, sanitize=False)
        out.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(out)
    except Exception:
        pass
    return out


def _envs(m):
    inv = [hash((a.GetAtomicNum(), a.GetIsotope(), a.GetDegree(), a.GetTotalNumHs(), a.GetFormalCharge(),
                 a.IsInRing(), a.GetIsAromatic())) & 0x7FFFFFFF for a in m.GetAtoms()]
    info = {}
    AllChem.GetMorganFingerprint(m, 2, invariants=inv, bitInfo=info)
    best = {i: (0, inv[i]) for i in range(m.GetNumAtoms())}  # atom -> (radius, environment id) at the largest radius
    r1 = dict((i, inv[i]) for i in range(m.GetNumAtoms()))
    for bit, places in info.items():
        for atom, rad in places:
            if rad == 1:
                r1[atom] = bit
            if rad > best[atom][0]:
                best[atom] = (rad, bit)
    r2 = {i: v for i, (_, v) in best.items()}
    atoms = Counter(r2.values())
    bonds = Counter((str(b.GetBondType()),) + tuple(sorted((r1[b.GetBeginAtomIdx()], r1[b.GetEndAtomIdx()]))) for b in m.GetBonds())
    return atoms, bonds


def _f1(g, p):
    tot = sum(g.values()) + sum(p.values())
    return 2 * sum((g & p).values()) / tot if tot else 1.0


def _pair(gold, pred, ch3):
    g = _heavy(gold, ch3)
    if g is None or g.GetNumAtoms() == 0:
        return None
    p = _heavy(pred, ch3) if pred else None
    if p is None or p.GetNumAtoms() == 0:
        return (0.0, 0.0)
    ga, gb = _envs(g)
    pa, pb = _envs(p)
    return (_f1(ga, pa), _f1(gb, pb))


def graded(gold: str, pred: str | None, open_ch3_ends: bool = False) -> dict:
    """With the open-ch3-ends variant the structure is compared both as written and with bare main-chain carbons read
    as open ends, and the better is kept (as the variant accepts either), so an exact reading always scores 1.0."""
    plain = _pair(gold, pred, False)
    if plain is None:
        return dict(atom_f1=None, bond_f1=None)
    best = plain
    if open_ch3_ends:
        conv = _pair(gold, pred, True)
        if conv is not None and conv[0] + conv[1] > best[0] + best[1]:
            best = conv
    return dict(atom_f1=round(best[0], 4), bond_f1=round(best[1], 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--models", default="")
    ap.add_argument("--open-ch3-ends", action="store_true", help="the same chain-end reading as the scored run")
    a = ap.parse_args()
    variant = "open-ch3-ends on" if a.open_ch3_ends else "open-ch3-ends off"
    gold = {r.get("id") or r.get("item_id"): r for r in csv.DictReader(open(a.manifest, encoding="utf-8"))
            if (r.get("gold_smiles") or "").strip() and r.get("category") not in ("not_structure", "markush")}
    want = set(a.models.split(",")) if a.models else None
    rows = []
    for f in sorted(Path(a.runs).glob("*.jsonl")):
        if want and f.stem not in want:
            continue
        preds = {}
        for l in open(f, encoding="utf-8"):
            p = json.loads(l)
            preds.setdefault(p["id"], p)
        for gid, g in gold.items():
            p = preds.get(gid, {})
            raw = p.get("raw") or ""
            pred = raw if "<sep>" in raw else (p.get("cxsmiles") or p.get("smiles"))
            x = graded(g["gold_smiles"], pred, a.open_ch3_ends)
            if x["atom_f1"] is None and str(gid).startswith(("BM-", "BA-")):
                raise SystemExit(f"benchmark gold {gid} cannot be read")
            rows.append(dict(id=gid, model=f.stem, variant=variant, category=g.get("category", ""), **x))
        sel = [r for r in rows if r["model"] == f.stem and r["atom_f1"] is not None]
        print(f"{f.stem}: n={len(sel)} mean atom F1 {sum(r['atom_f1'] for r in sel) / max(1, len(sel)):.3f} "
              f"bond F1 {sum(r['bond_f1'] for r in sel) / max(1, len(sel)):.3f}", flush=True)
    if not rows:
        raise SystemExit("no readings found")
    with open(Path(a.runs) / "graded.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
