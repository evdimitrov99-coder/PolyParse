"""Samples in the reaction-scheme style (the polymer drawing of synth/lp3poly).

A random PolymerSpec is built from synth/library.py, drawn by polymer_svg of synth/lp3poly (ACS 1996, square
brackets with serifs, counts at the lower right, italic 'co' for statistical copolymers, (CH2)n and
N3 abbreviations, ring line for cyclic polymers), rasterised with cairosvg, and labelled from the same
built chain: one SRU Sgroup per drawn unit (a branch unit's Sgroup also holds its side chain).
"""
from __future__ import annotations

import io
import itertools
import re

import cairosvg
from PIL import Image
from rdkit import Chem

from synth.chemcheck import best_orientation_score, check_junctions
from synth.library import DENDRIMER_ONLY, END_GROUPS, GRAFT_BACKBONES, SACCHARIDES, SRUS, STAR_CORES, pick_unit, pick_units
import numpy as np

import synth.lp3poly.polymer_drawing as _pd
from synth.lp3poly.polymer_drawing import polymer_svg
from synth.lp3poly.polymer_spec import PolymerBlock, PolymerPart, PolymerSideChain, PolymerSpec
from synth.lp3poly.polymer_structure import build_chain, unit_counts

_MAP = re.compile(r"\[\*:\d+\]")


def _plain(smiles: str) -> str:
    """Library SMILES -> lp3 SMILES: '*' without map numbers (head is written first)."""
    return _MAP.sub("*", smiles)


def _unit_names(rng, k, linear=False):
    # the Cu coordination polymer only in the article style: in lp3 its bracket crowds the Cu label
    return [pick_unit(rng)] if k == 1 else pick_units(rng, k)


def reverse_unit(smiles: str) -> str:
    """A two-ended lp3 unit written from its other end (lp3's head is the first '*' written)."""
    m = Chem.MolFromSmiles(smiles)
    stars = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0 and not a.GetIsotope()]
    if len(stars) != 2:
        return smiles
    return Chem.MolToSmiles(m, rootedAtAtom=stars[1], canonical=False)


def _orientation_variants(spec: PolymerSpec, rng):
    """The spec with every head/tail choice of its two-ended units (branch units stay), random order."""
    branch = {sc.on for sc in spec.side_chains}
    names = [p.name for p in spec.parts if p.kind == "unit" and p.name not in branch and p.smiles.count("*") == 2
             and p.name not in SACCHARIDES]  # a polysaccharide runs 1->4 one way only
    combos = list(itertools.product((False, True), repeat=len(names)))
    rng.shuffle(combos)
    for flips in combos:
        flip = {n for n, f in zip(names, flips) if f}
        parts = tuple(p.model_copy(update={"smiles": reverse_unit(p.smiles)}) if p.name in flip else p
                      for p in spec.parts)
        yield spec.model_copy(update={"parts": parts})


def sample_spec(rng, tries: int = 100) -> tuple[PolymerSpec, str]:
    """A random PolymerSpec whose parts join plausibly (see synth/chemcheck.py). Units may be used
    either way round; of the plausible orientations the one with the most typical joints is kept
    (PEG-O-C(=O)-PCL, not PEG-O-CH2-PCL), equal ones in random order so drawings vary."""
    for _ in range(tries):
        spec, arch = _sample_spec_once(rng)
        ok = []
        for variant in _orientation_variants(spec, rng):
            try:
                chain = build_chain(variant, collapse=True)
                joints = [(a, b) for a, b, *_ in chain.links]
                check_junctions(chain.mol, joints)
            except ValueError:  # O-O, O-S, acyl halide ... where the parts meet
                continue
            ok.append((best_orientation_score(chain.mol, joints), variant))
        if ok:  # the most typical joints (ester over ketone ...); among equals the random first one
            return max(ok, key=lambda o: o[0])[1], arch
    raise ValueError("no plausible combination found")


def _with_r_groups(spec: PolymerSpec, rng, p=0.2) -> PolymerSpec:
    """~1 spec in 5: one two-ended unit gets R groups ([k*] atoms drawn by lp3 as R, R1, Ar ...)."""
    from synth.rgroups import lp3_unit
    branch = {sc.on for sc in spec.side_chains}
    units = [q for q in spec.parts if q.kind == "unit" and q.name not in branch and q.smiles.count("*") == 2
             and "." not in q.smiles]
    if rng.random() >= p or not units:
        return spec
    target = rng.choice(units)
    smi, residues = lp3_unit(target.smiles, rng)
    if not residues:
        return spec
    parts = tuple(q.model_copy(update={"smiles": smi, "residues": residues}) if q.name == target.name else q
                  for q in spec.parts)
    return spec.model_copy(update={"parts": parts})


def _sample_spec_once(rng) -> tuple[PolymerSpec, str]:
    spec, arch = _sample_spec_plain(rng)
    return _with_r_groups(spec, rng), arch


def _sample_spec_plain(rng) -> tuple[PolymerSpec, str]:
    parts, r = [], rng.random()

    def end(kind, p_none):
        if rng.random() < p_none:
            return None
        name = rng.choice(list(END_GROUPS))
        parts.append(PolymerPart(name=f"{kind}_{name}", kind=kind, smiles=_plain(END_GROUPS[name])))
        return name

    if r < 0.30:  # homopolymer
        u = _unit_names(rng, 1, linear=True)[0]
        parts.append(PolymerPart(name=u, kind="unit", smiles=_plain(SRUS[u])))
        end("alpha", 0.3)
        end("omega", 0.3)
        return PolymerSpec(name="homo", parts=tuple(parts)), "homopolymer"
    if r < 0.60:  # copolymers
        mode = rng.choice(["statistical", "alternating", "block", "block"])
        units = _unit_names(rng, 3 if mode == "block" and rng.random() < 0.25 else 2)
        parts += [PolymerPart(name=u, kind="unit", smiles=_plain(SRUS[u])) for u in units]
        end("alpha", 0.25)
        end("omega", 0.25)
        if mode == "block":
            seq = tuple(PolymerBlock(name=f"b{i}", units=(u,)) for i, u in enumerate(units))
            arch = "block"
        else:
            seq = (PolymerBlock(name="b0", units=tuple(units), arrangement=mode),)
            arch = "random_alternating"
        return PolymerSpec(name="co", parts=tuple(parts), sequence=seq), arch
    if r < 0.78:  # star
        core = rng.choice([c for c in STAR_CORES if STAR_CORES[c].count("[*:") <= 4 and c not in DENDRIMER_ONLY])
        u = _unit_names(rng, 1)[0]
        parts += [PolymerPart(name="core", kind="core", smiles=_plain(STAR_CORES[core])),
                  PolymerPart(name=u, kind="unit", smiles=_plain(SRUS[u]))]
        end("omega", 0.2)
        return PolymerSpec(name="star", parts=tuple(parts)), "star"
    if r < 0.97:  # graft / brush
        bb = rng.choice(list(GRAFT_BACKBONES))
        side = _unit_names(rng, 2)[0]  # (k > 1 keeps salts out: a counter-ion cannot sit in a side chain)
        parts += [PolymerPart(name="bb", kind="unit", smiles=_plain(GRAFT_BACKBONES[bb])),
                  PolymerPart(name="side", kind="unit", smiles=_plain(SRUS[side]))]
        end("alpha", 0.4)
        end("omega", 0.4)
        se = rng.choice(list(END_GROUPS))
        parts.append(PolymerPart(name="side_end", kind="side_end", smiles=_plain(END_GROUPS[se])))
        sc = PolymerSideChain(name="sc", on="bb", units=("side",), end="side_end")
        return PolymerSpec(name="graft", parts=tuple(parts), side_chains=(sc,)), "graft_comb"
    # cyclic: a closure part joins the chain end back to its start
    u = _unit_names(rng, 1)[0]
    parts += [PolymerPart(name=u, kind="unit", smiles=_plain(SRUS[u])),
              PolymerPart(name="closure", kind="closure", smiles=rng.choice(["*OCCO*", "*C(=O)OCCOC(=O)*", "*Cc1ccc(C*)cc1",
                                                                             "*CCn1cc(CO*)nn1"]))]
    return PolymerSpec(name="ring", parts=tuple(parts)), "cyclic"


def label(spec: PolymerSpec) -> str:
    """CXSMILES of the drawn chain with one SRU Sgroup per unit copy."""
    chain = build_chain(spec, collapse=True)
    check_junctions(chain.mol, [(a, b) for a, b, *_ in chain.links])  # no O-O, O-S ... where parts meet
    mol = Chem.RWMol(chain.mol)
    counts = unit_counts(spec)
    stubs = set(chain.stubs)
    unit_sets = []
    for k, kind in enumerate(chain.kinds):
        if kind != "unit":
            continue
        own = {i for i, (item, _) in chain.origin.items() if item == k}
        cut = {frozenset((a, b)) for a, b, i, si, j, sj in chain.links
               if (i == k and si in (0, 1)) or (j == k and sj in (0, 1))}
        cut |= {frozenset((s, mol.GetAtomWithIdx(s).GetNeighbors()[0].GetIdx()))
                for s, (item, star) in chain.stubs.items() if item == k and star in (0, 1)}
        # the unit and anything hanging on it (a side chain on a branch unit) inside its brackets
        seen, todo = set(own), list(own)
        while todo:
            a = todo.pop()
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                j = nb.GetIdx()
                if j not in seen and frozenset((a, j)) not in cut and j not in stubs:
                    seen.add(j)
                    todo.append(j)
        g = Chem.CreateMolSubstanceGroup(mol, "SRU")
        for i in sorted(seen):
            g.AddAtomWithIdx(i)
        for b in mol.GetBonds():
            if (b.GetBeginAtomIdx() in seen) != (b.GetEndAtomIdx() in seen):
                g.AddBondWithIdx(b.GetIdx())
        g.SetProp("CONNECT", "HT")
        g.SetProp("LABEL", counts.get(chain.items[k][0], "n"))
        unit_sets.append((chain.items[k][0], seen))
    for block in spec.sequence or ():
        if block.arrangement in ("statistical", "random", "alternating") and len(block.units) > 1:
            atoms = set().union(*(a for name, a in unit_sets if name in block.units))
            g = Chem.CreateMolSubstanceGroup(mol, "COP")
            for i in sorted(atoms):
                g.AddAtomWithIdx(i)
            g.SetProp("SUBTYPE", "ALT" if block.arrangement == "alternating" else "RAN")
    out = mol.GetMol()
    residues = {k: re.sub(r"<[^>]+>", "", v) for q in spec.parts for k, v in q.residues.items()}
    for a in out.GetAtoms():
        for p in list(a.GetPropNames()):
            a.ClearProp(p)
        if a.GetAtomicNum() == 0 and a.GetIsotope():  # an R group: its label in the CXSMILES
            a.SetProp("atomLabel", residues.get(str(a.GetIsotope()), "R"))
    return Chem.MolToCXSmiles(out, Chem.SmilesWriteParams(),
                              Chem.CXSmilesFields.CX_ALL ^ Chem.CXSmilesFields.CX_ATOM_PROPS)


def crowded(mol, min_atoms=0.7, min_bond=0.4) -> bool:
    """Atoms drawn on top of each other, or an atom lying on a bond it is not part of (in bond
    lengths). lp3 falls back to a free depiction when its fixed layout crowds; for grafts and
    stars that fallback can still overlap, so such drawings are skipped."""
    conf = mol.GetConformer()
    xy = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    bl = _pd.BOND
    for i in range(len(xy)):
        for j in range(i + 1, len(xy)):
            if mol.GetBondBetweenAtoms(i, j) is None and np.hypot(*(xy[i] - xy[j])) < min_atoms * bl:
                return True
    for b in mol.GetBonds():
        a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        u, v = xy[a], xy[c]
        L = float(np.dot(v - u, v - u)) or 1.0
        for k in range(len(xy)):
            if k in (a, c):
                continue
            t = float(np.clip(np.dot(xy[k] - u, v - u) / L, 0, 1))
            if np.hypot(*(xy[k] - (u + t * (v - u)))) < min_bond * bl:
                return True
    return False


_orig_coordinates = _pd._coordinates


def _bend_straight_carbons(mol):
    """RDKit writes "C" on a carbon whose two bonds lie on a straight line (it reads as a divalent
    carbon); real drawings never do that except at a triple bond, so such a vertex is bent a little."""
    from rdkit.Geometry import Point3D
    conf = mol.GetConformer()
    xy = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    for a in mol.GetAtoms():
        if a.GetSymbol() != "C" or a.GetDegree() != 2 or a.IsInRing() or a.HasProp("atomLabel"):
            continue
        if any(b.GetBondType() == Chem.BondType.TRIPLE for b in a.GetBonds()) or                 sum(b.GetBondType() == Chem.BondType.DOUBLE for b in a.GetBonds()) == 2:
            continue
        i = a.GetIdx()
        n1, n2 = (n.GetIdx() for n in a.GetNeighbors())
        u, v = xy[n1] - xy[i], xy[n2] - xy[i]
        cos = float(u @ v) / ((np.linalg.norm(u) * np.linalg.norm(v)) or 1.0)
        if cos < -0.985:
            perp = np.array([-u[1], u[0]]) / (np.linalg.norm(u) or 1.0)
            xy[i] = xy[i] + 0.35 * np.linalg.norm(u) * perp
            conf.SetAtomPosition(i, Point3D(float(xy[i][0]), float(xy[i][1]), 0.0))


def _checked_coordinates(mol, backbone, chain_atoms=frozenset()):
    layout = _orig_coordinates(mol, backbone, chain_atoms)
    _bend_straight_carbons(mol)
    if crowded(mol):
        raise ValueError("crowded lp3 layout")  # the generator skips this sample
    return layout


_pd._coordinates = _checked_coordinates  # lp3's _render looks the function up at call time


def draw(spec: PolymerSpec, rng) -> tuple[Image.Image, dict]:
    # brackets a little taller than lp3's 0.55 bond, so the count at the bracket's lower end sits
    # clearly below any label on the bond line (O, Cl ...), as in published drawings
    _pd.BRACKET_HALF = rng.uniform(0.65, 0.8)
    _pd.LAST_RENDER.clear()
    svg = polymer_svg(spec, scale=1.0)
    bw = rng.random() < 0.84  # real crops are mostly black on white
    if bw:
        svg = re.sub(r"#[0-9A-Fa-f]{6}", lambda m: m.group(0) if m.group(0).upper() == "#FFFFFF" else "#000000", svg)
    width = rng.choice([300, 384, 448, 512, 640, 800, 960])
    png = cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=width, background_color="white")
    from synth.render_article import _tight
    style = dict(style="lp3", size=width, bw=bw)
    last = _pd.LAST_RENDER
    pts = None
    if "box" in last:  # atom positions on the PNG: the SVG viewBox scaled to the output width
        x0, y0, x1, _ = last["box"]
        brs, words, counts = last.get("brackets", []), last.get("words", []), last.get("counts", [])
        raw = np.vstack([last["pts"]] + [np.asarray(p, dtype=float).reshape(1, 2) for _, _, p in brs]
                        + [np.asarray(p, dtype=float).reshape(1, 2) for _, p in words]
                        + [np.asarray(p, dtype=float).reshape(1, 2) for _, p in counts])
        pts = (raw - np.array([x0, y0])) * (width / (x1 - x0))
        style["_graph"] = dict(mol=last["mol"], pts=pts, ring=last["ring"], stub=last["stub"],
                               brackets=[(int(u), int(v)) for u, v, _ in brs], words=[w for w, _ in words],
                               counts=[c for c, _ in counts],
                               skip="counter-ion label" if last["ions"] else None)
    return _tight(Image.open(io.BytesIO(png)).convert("RGB"), rng, pts), style
