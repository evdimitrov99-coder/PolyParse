"""Training drawings of the complex architectures of synth/arch2.py (star, graft / comb, network, dendritic /
hyperbranched, cyclic).

One shard = one architecture, one seed, n accepted drawings: a builder of synth.arch2 picked in fixed shares, layout, geometry
check, article renderer, clutter, augmentation, plus the training label (synth/ms_label.py). A closing line drawn through no
atom gets the open label (two * ends, architecture not drawn); its graph is rewritten to match: the closing CH2 node is
removed and two open-end nodes are put where the line leaves the chain.

usage (from the repository root):
  python -m synth.arch2_rows shard --arch star --n 500 --seed 20001 --out OUT/st1
-> <out>/<arch>_<seed>/images/*.png, labels.jsonl (id, image, cxsmiles, architecture, meta, style, ms)
"""
import argparse, json, random
from pathlib import Path

import numpy as np
from rdkit import Chem

from synth.arch2 import geometry_ok, layout, pick_builder, sample2

M = Path(__file__).resolve().parents[1]


def open_graph(g):
    """The drawn graph of a closing line with no drawn atom, rewritten for the open label: the closing atom c goes,
    two open ends (*) come in where the line leaves the chain (render_article stores them after the count rows)."""
    h1, h2, c = g["closure"]
    mol = g["mol"]
    n = mol.GetNumAtoms()
    nb, nw, nc = len(g.get("brackets", [])), len(g.get("words", [])), len(g.get("counts", []))
    pts = np.asarray(g["pts"], dtype=float)
    star_px = pts[n + nb + nw + nc: n + nb + nw + nc + 2]
    rw = Chem.RWMol(mol)
    s1, s2 = rw.AddAtom(Chem.Atom(0)), rw.AddAtom(Chem.Atom(0))
    rw.AddBond(h1, s1, Chem.BondType.SINGLE)
    rw.AddBond(h2, s2, Chem.BondType.SINGLE)
    for a in (s1, s2):
        rw.GetAtomWithIdx(a).SetProp("atomLabel", "")
    rw.RemoveAtom(c)
    new = lambda i: i - (i > c) if i != c else None
    s1n, s2n = s1 - 1, s2 - 1
    br = []
    for u, v in g.get("brackets", []):
        if {u, v} == {h1, c}:
            br.append((new(h1), s1n) if u == h1 else (s1n, new(h1)))
        elif {u, v} == {h2, c}:
            br.append((new(h2), s2n) if u == h2 else (s2n, new(h2)))
        else:
            br.append((new(u), new(v)))
    atom_px = [pts[i] for i in range(n) if i != c] + [star_px[0], star_px[1]]
    rest = pts[n: n + nb + nw + nc]
    out = dict(g)
    mol2 = rw.GetMol()
    mol2.UpdatePropertyCache(strict=False)
    out.update(mol=mol2, pts=np.vstack([np.array(atom_px), rest]) if len(rest) else np.array(atom_px),
               brackets=br)
    out.pop("closure", None)
    return out


def _combined_builders():
    from synth.arch2 import COMBINED_ARCH, sheet_quota
    return sheet_quota("combined", 30), COMBINED_ARCH


def _is_combined(meta, m):
    return ((meta.get("kind") in ("block_arms", "miktoarm") or "-b-" in str(meta.get("unit", ""))
             or (meta.get("kind") == "graft" and meta.get("units", 1) >= 2) or meta.get("kind") == "xl_unit")
            and len(Chem.GetMolSubstanceGroups(m)) >= 3)


def shard(arch, n, seed, out, kind=None, open_only=False):
    from synth.augment import augment, clutter
    from synth.generate import molscribe_label
    from synth.render_article import _caption, draw_article
    d = Path(out) / f"{arch}_{seed}"
    (d / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    f_, keep_f, tries, i = None, False, 0, 0
    with open(d / "labels.jsonl", "w", encoding="utf-8") as fh:
        while i < n:
            tries = tries + 1 if keep_f else 0
            if tries > 60:
                keep_f, tries = False, 0
            if arch == "combined":  # combined architectures (block arms, miktoarm stars, grafts with two backbone units, crosslinked units)
                q_, carch = _combined_builders()
                f_ = f_ if (f_ is not None and keep_f) else rng.choice(q_)
                a_ = carch[f_.__name__]
            else:
                f_ = f_ if (f_ is not None and keep_f) else pick_builder(rng, arch)
                a_ = arch
            try:
                m, cx, meta = sample2(rng, a_, builder=f_)
            except Exception:  # noqa: BLE001
                keep_f = False
                continue
            if arch == "combined":
                if not _is_combined(meta, m):
                    keep_f = True
                    continue
                meta = dict(meta, architecture=a_)
            if kind and (meta.get("kind") != kind or (open_only and not meta.get("arch_not_drawn"))):
                keep_f = False  # (a review sample of one kind only)
                continue
            m2 = layout(m, meta, rng)
            if not geometry_ok(m2):
                keep_f = True
                continue
            try:
                img, style = draw_article(m2, rng, a_)
                style["r_is_core"] = meta.get("kind") == "count_arm"
                if meta.get("caption"):
                    img = _caption(img, meta["caption"], dict(font="arial.ttf", bond_px=style.get("bond_px", 30)), (0, 0, 0))
                img = augment(clutter(img, rng, style), rng, style)
            except Exception:  # noqa: BLE001
                keep_f = True
                continue
            g = style.pop("_graph", None)
            if g is not None and g.get("closure") is not None:
                if meta.get("arch_not_drawn") and meta.get("kind") in ("cyc_line", "cyclic_brush"):
                    g = open_graph(g)
                else:
                    g = dict(g)
                    g.pop("closure", None)
            ms = molscribe_label(g, img.size)
            if "smiles" not in ms:  # no label for this drawing: the same kind again
                keep_f = True
                continue
            iid = f"a2_{arch[:3]}{seed}_{i:06d}"
            p = d / "images" / f"{iid}.png"
            img.save(p)
            style = {k: v for k, v in style.items() if not k.startswith("_")}
            fh.write(json.dumps(dict(id=iid, image=str(p.resolve()), cxsmiles=cx, architecture=meta.get("architecture", arch)
                                     if arch == "combined" else arch, meta={k: v for k, v in meta.items()},
                                     style=style, ms=ms), ensure_ascii=False, default=str) + "\n")
            i += 1
            keep_f = False
    print(arch, seed, n, "->", d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["shard"])
    ap.add_argument("--arch")
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out")
    ap.add_argument("--kind", default=None, help="review sample: keep only this kind (cyc_line, form_A ...)")
    ap.add_argument("--open-only", action="store_true", help="with --kind: only open-end (arch_not_drawn) labels")
    a = ap.parse_args()
    shard(a.arch, a.n, a.seed, a.out, a.kind, a.open_only)
