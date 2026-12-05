"""Synthetic polymer drawings with exact labels (first generator; CPU only).

usage: python -m synth.generate --n 1000 --out OUT/run1 [--seed 0] [--lp3 0.45]

Each sample is a PNG plus one JSON line: CXSMILES with SRU / COP Sgroups, the repeat units and end groups by name and
SMILES, the architecture, the subscripts, the drawing style and the training label "ms" (synth/ms_label.py). Polymers are
built from the library of synth/library.py (repeat units, end groups, star cores, graft backbones, saccharides) in the
architectures of ARCH_WEIGHTS and drawn with RDKit in a plain, a reaction-scheme (synth/lp3_style.py) and an article style
(synth/render_article.py), then degraded like figure crops (synth/augment.py). The article style and the captions use the
Windows fonts (Arial, Times New Roman, Calibri, Verdana, Courier New), read from the Windows font folder.
"""
from __future__ import annotations

import argparse, io, os, itertools, json, random, sys
from pathlib import Path

from PIL import Image, ImageFilter
from rdkit import Chem, Geometry, RDLogger
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth.chemcheck import best_orientation_score, check_junctions, tag_junctions  # noqa: E402
from synth.library import (DENDRIMER_ONLY, LINEAR_ONLY, END_GROUPS, GRAFT_BACKBONES, SACCHARIDES, SRUS, STAR_CORES, SUBSCRIPTS, PAIR_SUBSCRIPTS, ROMP,  # noqa: E402
                           pick_unit, pick_units)

RDLogger.DisableLog("rdApp.*")
CX_FLAGS = Chem.CXSmilesFields.CX_ALL ^ Chem.CXSmilesFields.CX_ATOM_PROPS


class Builder:
    """Joins fragments through numbered links; remembers which atoms came from which piece."""

    def __init__(self):
        self.frags, self.next_link = [], 100

    def link(self) -> int:
        self.next_link += 1
        return self.next_link

    def add(self, smiles: str, tag: str, links: dict[int, int | None]):
        """links maps the fragment's own map numbers (1, 2, ...) to global link ids;
        None leaves that `*` open (a bare chain end drawn through the bracket)."""
        m = Chem.MolFromSmiles(smiles)
        for a in m.GetAtoms():
            a.SetProp("tag", tag)
            if a.GetAtomicNum() == 0:
                n = links.get(a.GetAtomMapNum())
                a.SetAtomMapNum(n or 0)
        self.frags.append(m)

    def build(self):
        m = self.frags[0]
        for f in self.frags[1:]:
            m = Chem.CombineMols(m, f)
        m = Chem.molzip(m)  # an H end group stays an explicit atom: it is drawn, and it closes the bracket
        Chem.SanitizeMol(m)
        check_junctions(m, tag_junctions(m))  # no O-O, O-S, acyl halide ... where blocks meet
        return m


def add_sgroup(m, kind: str, tags: set[str], label: str = "", subtype: str = ""):
    # R-group dummies ([k*] with a label) belong to the unit; only open chain ends stay outside
    atoms = [a.GetIdx() for a in m.GetAtoms() if a.GetProp("tag") in tags and (a.GetAtomicNum() != 0 or a.GetIsotope())]
    g = Chem.CreateMolSubstanceGroup(m, kind)
    for i in atoms:
        g.AddAtomWithIdx(i)
    s = set(atoms)
    for b in m.GetBonds():
        if (b.GetBeginAtomIdx() in s) != (b.GetEndAtomIdx() in s):
            g.AddBondWithIdx(b.GetIdx())
    if kind == "SRU":
        g.SetProp("CONNECT", "HT")
    if label:
        g.SetProp("LABEL", label)
    if subtype:
        g.SetProp("SUBTYPE", subtype)
    return g


def pick_end(rng, p_none=0.35):
    if rng.random() < p_none:
        return None, None
    k = rng.choice(list(END_GROUPS))
    return k, END_GROUPS[k]


def flipped(smiles: str) -> str:
    """The same repeat unit written from its other end: head [*:1] and tail [*:2] swap."""
    return smiles.replace("[*:1]", "[*:9]").replace("[*:2]", "[*:1]").replace("[*:9]", "[*:2]")


def orientations(rng, n: int):
    """Every head/tail choice for n units, a random one first: units appear both ways round in
    drawings, and some joints are only plausible one way (PEG-O-C(=O)-PCL, not PEG-O-O-PCL)."""
    combos = list(itertools.product((False, True), repeat=n))
    rng.shuffle(combos)
    return combos


def linear(rng, units: list[str], mode: str, smiles_of=None):
    smiles_of = smiles_of or SRUS
    if any(u in ROMP for u in units):  # =* units: ends that join with a double bond, or open (item 14)
        from synth.library import ROMP_ENDS
        k1 = rng.choice([None] + sorted(ROMP_ENDS))
        k2 = rng.choice(sorted(ROMP_ENDS)) if k1 else None
        e1n, e1 = k1, ROMP_ENDS.get(k1)
        e2n, e2 = k2, ROMP_ENDS.get(k2)
    else:
        e1n, e1 = pick_end(rng)
        e2n, e2 = (e1n, e1) if e1n is None else pick_end(rng, p_none=0.0)
    if len(units) == 2 and rng.random() < 0.35:  # a typical pair: x / 1-x, 70 / 30, a / b ...
        subs = list(rng.choice(PAIR_SUBSCRIPTS))
    else:
        subs = rng.sample(["n", "m", "x", "y", "p", "q", "z", "k"], len(units)) if len(units) > 1 else [rng.choice(SUBSCRIPTS)]
    if NUMERIC_INDEX and rng.random() < 0.33:
        subs = numeric_subs(rng, len(units))
    built = []
    for flips in orientations(rng, len(units)):
        if any(f and u in SACCHARIDES for u, f in zip(units, flips)):
            continue  # a polysaccharide runs 1->4 one way only (C1 to the next unit's O4)
        b = Builder()
        prev = b.link() if e1 else None
        if e1:
            b.add(e1, "e1", {1: prev})
        for i, (u, f) in enumerate(zip(units, flips)):
            nxt = b.link() if (i < len(units) - 1 or e2) else None
            b.add(flipped(smiles_of[u]) if f else smiles_of[u], f"u{i}", {1: prev, 2: nxt})
            prev = nxt
        if e2:
            b.add(e2, "e2", {1: prev})
        try:
            built.append((b.build(), flips))
        except ValueError:  # an implausible joint: try the units the other way round
            continue
    if built:  # the most typical joints (ester over ketone ...); among equals the random first one
        m, flips = max(built, key=lambda x: best_orientation_score(x[0], tag_junctions(x[0])))
        for i, s in enumerate(subs):
            add_sgroup(m, "SRU", {f"u{i}"}, s)
        if mode in ("ran", "alt", "blk") and len(units) > 1:
            add_sgroup(m, "COP", {f"u{i}" for i in range(len(units))}, "", {"ran": "RAN", "alt": "ALT", "blk": "BLO"}[mode])
        arch = "homopolymer" if len(units) == 1 else ("block" if mode == "blk" else "random_alternating")
        ends = [x for x in (e1n, e2n) if x]
        return m, arch, ends, subs, list(flips)
    raise ValueError("no plausible orientation")


def star(rng, smiles_of=None):
    smiles_of = smiles_of or SRUS
    core = rng.choice([c for c in STAR_CORES if c not in DENDRIMER_ONLY])
    k = STAR_CORES[core].count("[*:")
    u = pick_unit(rng)
    en, e = pick_end(rng, p_none=0.2)
    sub = rng.choice(SUBSCRIPTS)
    built = []
    for (f,) in orientations(rng, 1):
        if f and u in SACCHARIDES:
            continue
        b = Builder()
        arm_links = {i + 1: b.link() for i in range(k)}
        b.add(STAR_CORES[core], "core", arm_links)
        for i in range(k):
            out = b.link() if e else None
            b.add(flipped(smiles_of[u]) if f else smiles_of[u], f"u{i}", {1: arm_links[i + 1], 2: out})
            if e:
                b.add(e, f"e{i}", {1: out})
        try:
            built.append((b.build(), f))
        except ValueError:
            continue
    if built:
        m, f = max(built, key=lambda x: best_orientation_score(x[0], tag_junctions(x[0])))
        for i in range(k):
            add_sgroup(m, "SRU", {f"u{i}"}, sub)
        return m, "star", dict(core=core, arms=k, unit=u, end=en, flipped=f), [sub]
    raise ValueError("no plausible orientation")


def graft(rng, smiles_of=None):
    smiles_of = smiles_of or SRUS
    bb = rng.choice(list(GRAFT_BACKBONES))
    side = rng.choice([u for u in SRUS if "." not in SRUS[u] and u not in LINEAR_ONLY])
    en, e = pick_end(rng, p_none=0.0)
    sb, ss = rng.sample(["n", "m", "x", "y", "p"], 2)
    built = []
    for (f,) in orientations(rng, 1):
        if f and side in SACCHARIDES:
            continue
        b = Builder()
        l_side = b.link()
        b.add(GRAFT_BACKBONES[bb], "bb", {1: None, 2: None, 3: l_side})
        l_end = b.link()
        b.add(flipped(smiles_of[side]) if f else smiles_of[side], "side", {1: l_side, 2: l_end})
        b.add(e, "send", {1: l_end})
        try:
            built.append((b.build(), f))
        except ValueError:
            continue
    if built:
        m, f = max(built, key=lambda x: best_orientation_score(x[0], tag_junctions(x[0])))
        add_sgroup(m, "SRU", {"bb", "side", "send"}, sb)
        add_sgroup(m, "SRU", {"side"}, ss)
        return m, "graft_comb", dict(backbone=bb, side=side, end=en, flipped=f), [sb, ss]
    raise ValueError("no plausible orientation")


# ---------------------------------------------------------------------------
# drawing

def _brackets(m, length: float):
    conf = m.GetConformer()
    for gi in range(len(Chem.GetMolSubstanceGroups(m))):
        g = Chem.GetMolSubstanceGroupWithIdx(m, gi)
        if g.GetProp("TYPE") != "SRU":
            continue
        g.ClearProp("CONNECT")  # drawn as "HT" otherwise; papers never show it
        for bi in g.GetBonds():
            bd = m.GetBondWithIdx(bi)
            p, q = conf.GetAtomPosition(bd.GetBeginAtomIdx()), conf.GetAtomPosition(bd.GetEndAtomIdx())
            mx, my, dx, dy = (p.x + q.x) / 2, (p.y + q.y) / 2, q.x - p.x, q.y - p.y
            L = (dx * dx + dy * dy) ** 0.5 or 1.0
            nx, ny = -dy / L * length / 2, dx / L * length / 2
            g.AddBracket([Geometry.Point3D(mx + nx, my + ny, 0), Geometry.Point3D(mx - nx, my - ny, 0),
                          Geometry.Point3D(0, 0, 0)])


def draw(m, rng) -> tuple[Image.Image, dict]:
    m = Chem.Mol(m)
    rdDepictor.SetPreferCoordGen(rng.random() < 0.5)
    rdDepictor.Compute2DCoords(m)
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetProp("atomLabel", "")  # open chain end: the bond simply runs through the bracket
    style = dict(
        size=rng.choice([300, 384, 448, 512, 640]),
        bond_width=rng.choice([1, 1.5, 2, 2.5, 3]),
        font_scale=rng.choice([0.7, 0.85, 1.0, 1.15]),
        bracket=rng.choice([0.9, 1.1, 1.3]),
        rotate=rng.choice([0, 0, 0, 90, 180, rng.uniform(-30, 30)]),
        bw=rng.random() < 0.6,
        comic=rng.random() < 0.05,
        explicit_methyl=rng.random() < 0.2,
    )
    _brackets(m, style["bracket"])
    w = style["size"]
    h = int(w * rng.uniform(0.6, 1.0))
    d = rdMolDraw2D.MolDraw2DCairo(w, h)
    o = d.drawOptions()
    o.bondLineWidth = style["bond_width"]
    o.baseFontSize = o.baseFontSize * style["font_scale"]
    o.rotate = style["rotate"]
    o.comicMode = style["comic"]
    o.explicitMethyl = style["explicit_methyl"]
    o.padding = rng.uniform(0.03, 0.12)
    if style["bw"]:
        o.useBWAtomPalette()
    d.DrawMolecule(m)
    d.FinishDrawing()
    img = Image.open(io.BytesIO(d.GetDrawingText())).convert("RGB")
    return degrade(img, rng, style), style


def degrade(img: Image.Image, rng, style: dict) -> Image.Image:
    """Scan / screenshot artefacts typical of article figures."""
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
        style["blur"] = True
    if rng.random() < 0.3:
        f = rng.uniform(0.45, 0.8)
        small = img.resize((max(32, int(img.width * f)), max(32, int(img.height * f))), Image.BILINEAR)
        img = small.resize(img.size, Image.BILINEAR) if rng.random() < 0.5 else small
        style["downscale"] = round(f, 2)
    if rng.random() < 0.3:
        buf = io.BytesIO()
        q = rng.randint(30, 85)
        img.save(buf, "JPEG", quality=q)
        img = Image.open(buf).convert("RGB")
        style["jpeg"] = q
    if rng.random() < 0.3:
        img = img.convert("L")
        style["gray"] = True
    return img


def ch2_spacer(m, rng, min_run: int = 3):
    """A run of k >= 3 CH2 inside one repeat unit drawn as a small (CH2)k bracket (the model
    confused (CH2)5 brackets with the unit's own bracket): k-1 of the CH2 removed, the one left
    in a nested SRU with the fixed count k (the scorer expands fixed counts). Returns m unchanged when there is
    no such run."""
    srus = [g for g in Chem.GetMolSubstanceGroups(m) if g.GetProp("TYPE") == "SRU"]
    if not srus:
        return m
    sets = [set(g.GetAtoms()) for g in srus]
    ch2 = lambda a: (a.GetSymbol() == "C" and not a.GetIsAromatic() and not a.IsInRing() and a.GetDegree() == 2
                     and a.GetTotalNumHs() == 2)
    runs, seen = [], set()
    for a in m.GetAtoms():
        if a.GetIdx() in seen or not ch2(a):
            continue
        run, todo = {a.GetIdx()}, [a]
        while todo:
            x = todo.pop()
            for n in x.GetNeighbors():
                if n.GetIdx() not in run and ch2(n):
                    run.add(n.GetIdx()); todo.append(n)
        seen |= run
        home = [k for k, st in enumerate(sets) if run <= st]
        if len(run) >= min_run and home and not any(len(run & st) not in (0, len(run)) for st in sets):
            # only on the unit's main chain (a side chain such as an octyl stays as drawn)
            st = sets[min(home, key=lambda k: len(sets[k]))]
            cross = [i for i in st for n in m.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() not in st]
            # not at the unit's edge: the run's outside neighbours stay inside the unit (a spacer bracket next to the
            # unit's own bracket confuses the read-back)
            edge = any(n.GetIdx() not in st for i in run for n in m.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() not in run)
            if len(cross) >= 2 and not edge and not (run & set(cross)):
                path = set(Chem.GetShortestPath(m, cross[0], cross[1]))
                if run <= path:
                    runs.append(sorted(run))
    if not runs:
        return m
    run = rng.choice(runs)
    # the run in chain order, keep its middle atom
    ends = [i for i in run if sum(1 for n in m.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() in run) <= 1]
    order, prev, cur = [ends[0]], None, ends[0]
    while len(order) < len(run):
        nxt = next(n.GetIdx() for n in m.GetAtomWithIdx(cur).GetNeighbors() if n.GetIdx() in run and n.GetIdx() != prev)
        prev, cur = cur, nxt
        order.append(cur)
    first_out = next(n.GetIdx() for n in m.GetAtomWithIdx(order[0]).GetNeighbors() if n.GetIdx() not in run)
    last_out = next(n.GetIdx() for n in m.GetAtomWithIdx(order[-1]).GetNeighbors() if n.GetIdx() not in run)
    keep = order[len(order) // 2]
    groups = [(g.GetProp("TYPE"), set(g.GetAtoms()), g.GetProp("LABEL") if g.HasProp("LABEL") else "",
               g.GetProp("SUBTYPE") if g.HasProp("SUBTYPE") else "") for g in Chem.GetMolSubstanceGroups(m)]
    rw = Chem.RWMol(m)
    Chem.ClearMolSubstanceGroups(rw)
    for a in rw.GetAtoms():
        a.SetIntProp("_o", a.GetIdx())
    for i in order:
        for n in list(rw.GetAtomWithIdx(i).GetNeighbors()):
            rw.RemoveBond(i, n.GetIdx())
    rw.AddBond(first_out, keep, Chem.BondType.SINGLE)
    rw.AddBond(keep, last_out, Chem.BondType.SINGLE)
    for i in sorted((x for x in order if x != keep), reverse=True):
        rw.RemoveAtom(i)
    out = rw.GetMol()
    new = {a.GetIntProp("_o"): a.GetIdx() for a in out.GetAtoms()}
    for kind, atoms, label, sub in groups:
        g = Chem.CreateMolSubstanceGroup(out, kind)
        st = {new[i] for i in atoms if i in new}
        for i in sorted(st):
            g.AddAtomWithIdx(i)
        for b in out.GetBonds():
            if (b.GetBeginAtomIdx() in st) != (b.GetEndAtomIdx() in st):
                g.AddBondWithIdx(b.GetIdx())
        if kind == "SRU":
            g.SetProp("CONNECT", "HT")
        if label:
            g.SetProp("LABEL", label)
        if sub:
            g.SetProp("SUBTYPE", sub)
    g = Chem.CreateMolSubstanceGroup(out, "SRU")
    g.AddAtomWithIdx(new[keep])
    for b in out.GetAtomWithIdx(new[keep]).GetBonds():
        g.AddBondWithIdx(b.GetIdx())
    g.SetProp("CONNECT", "HT")
    g.SetProp("LABEL", str(len(order)))
    Chem.SanitizeMol(out)
    return out


NUMERIC_INDEX = os.environ.get("SYNTH_NUMERIC_INDEX", "0") == "1"  # numeric counts kept as written (an experiment; off)


def numeric_subs(rng, k: int):
    """Numbers at the brackets as papers print them: integers of 1-4 digits, decimals 0.05-0.95 (pairs summing to 1,
    x / 1-x), fractions (n/3, m/2) and percentages; about 10 % of bracketed samples get a decimal."""
    r = rng.random()
    if r < 0.30 and k >= 1:  # decimals (0.30 of the 0.33 numeric share -> ~10 % of all)
        if k == 2:
            a = round(rng.uniform(0.05, 0.95), rng.choice([1, 2]))
            return rng.choice([[f"{a:g}", f"{1 - a:.2f}".rstrip("0").rstrip(".")], ["x", "1-x"], [f"{a:g}", f"{1 - a:.2f}".rstrip("0").rstrip(".")]])
        return [f"{round(rng.uniform(0.05, 0.95), rng.choice([1, 2])):g}" for _ in range(k)]
    if r < 0.40:
        return [rng.choice(["n/3", "m/2", "n/2", "x/2", "n/4"]) for _ in range(k)]
    if r < 0.50:
        if k == 2:
            a = rng.choice([10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90])
            return [f"{a}%", f"{100 - a}%"]
        return [f"{rng.choice([5, 10, 20, 25, 50])}%" for _ in range(k)]
    return [str(rng.choice([rng.randint(2, 9), rng.randint(10, 99), rng.randint(100, 999), rng.randint(1000, 9999)])) for _ in range(k)]


def sample(rng, tries: int = 100):
    """A random labelled polymer whose building blocks join plausibly (see synth/chemcheck.py)."""
    for _ in range(tries):
        try:
            return _sample_once(rng)
        except ValueError:  # an implausible junction (O-O, acyl halide ...): draw again
            continue
    raise ValueError("no plausible combination found")


class _RUnits(dict):
    """SRUS where the first unit the sampler takes gets R groups, ~1 drawing in 5 (as in real
    crops); `info` says which unit and labels, if any."""

    def __init__(self, rng, p=0.2):
        super().__init__(SRUS)
        self.rng, self.todo, self.info = rng, rng.random() < p, None

    def __getitem__(self, u):
        if self.todo and "." not in SRUS[u]:
            from synth.rgroups import mapped_unit
            self.todo = False
            smi, labels = mapped_unit(SRUS[u], self.rng)
            if labels:
                self[u] = smi
                self.info = dict(unit=u, labels=labels)
        return dict.__getitem__(self, u)


def _sample_once(rng):
    smiles_of = _RUnits(rng)
    r = rng.random()
    if r < 0.40:
        unit = pick_unit(rng, linear=True)
        m, arch, ends, subs, flips = linear(rng, [unit], "homo", smiles_of)
        meta = dict(units=[unit], ends=ends, flipped=flips)
    elif r < 0.65:
        mode = rng.choice(["ran", "alt", "blk", "blk"])
        k = 3 if (mode == "blk" and rng.random() < 0.25) else 2
        units = pick_units(rng, k)
        m, arch, ends, subs, flips = linear(rng, units, mode, smiles_of)
        meta = dict(units=units, ends=ends, sequence=mode, flipped=flips)
    elif r < 0.85:
        m, arch, meta, subs = star(rng, smiles_of)
    else:
        m, arch, meta, subs = graft(rng, smiles_of)
    if smiles_of.info:
        meta["r_groups"] = smiles_of.info
    return m, arch, meta, subs


# share of each architecture class in a batch (~25% homopolymers, ~10% each other class)
ARCH_WEIGHTS = {"homopolymer": 0.25, "block": 0.12, "random_alternating": 0.12, "star": 0.12, "graft_comb": 0.12,
                "dendritic_hyperbranched": 0.11, "network": 0.11, "cyclic": 0.05}


def _pick_arch(rng):
    r, acc = rng.random(), 0.0
    for k, w in ARCH_WEIGHTS.items():
        acc += w
        if r < acc:
            return k
    return "homopolymer"


def _lp3_sample(rng, arch):
    from synth import lp3_style
    for _ in range(200):
        spec, a = lp3_style.sample_spec(rng)
        if a == arch:
            return spec
    raise ValueError(f"no lp3 spec for {arch}")


def sample_any(rng, p_lp3: float, tries: int = 40):
    """sample_any_once for one architecture drawn from ARCH_WEIGHTS, retried with the same
    architecture when a drawing is refused, so refusals do not skew the class shares."""
    target = _pick_arch(rng)
    for _ in range(tries):
        try:
            return sample_any_once(rng, p_lp3, target)
        except Exception:
            continue
    raise ValueError(f"no drawing for {target}")


def sample_any_once(rng, p_lp3: float, target: str):
    """One labelled image. The architecture class is drawn first (ARCH_WEIGHTS), then the style:
    the scheme style (lp3: linear chains, simple stars and grafts, cyclic) or the article style
    (render_article: linear chains in a hand-drawn layout, the other architectures in a free layout)."""
    from synth.augment import augment, clutter
    lp3_ok = target in ("homopolymer", "block", "random_alternating", "star", "graft_comb", "cyclic")
    new_kind = target in ("star", "graft_comb") and rng.random() < 0.5  # miktoarm, block arms, H, mixed brush
    if target == "cyclic" or (lp3_ok and not new_kind and (target in ("star", "graft_comb") or rng.random() < p_lp3)):
        from synth import lp3_style
        spec = _lp3_sample(rng, target)
        from synth import render_article as _ra
        from synth.library import SACCHARIDES
        if _ra.PKG_L and target in ("homopolymer", "block", "random_alternating") and any(
                q.kind == "unit" and q.name in SACCHARIDES for q in spec.parts):
            return _article_once(rng, target)  # package L: sugars in the article style, drawn as chairs
        arch = target
        cx = lp3_style.label(spec)
        img, style = lp3_style.draw(spec, rng)
        if rng.random() < 0.15:  # a name (homopolymer of a known unit, no R groups) or a number underneath
            from synth.library import UNIT_NAMES
            from synth.render_article import NAMES, _caption
            units = [q for q in spec.parts if q.kind == "unit"]
            names = UNIT_NAMES.get(units[0].name) if arch == "homopolymer" and len(units) == 1 and not units[0].residues else None
            text = rng.choice(names) if names and rng.random() < 0.6 else rng.choice(NAMES)
            img = _caption(img, text, dict(font="arial.ttf", bond_px=max(24, img.width // 12)), (0, 0, 0))
            style["caption"] = text
        return augment(clutter(img, rng, style), rng, style), cx, arch, dict(spec=spec.model_dump(exclude_none=True)), style
    return _article_once(rng, target)


def _article_once(rng, target):
    from synth.augment import augment, clutter
    from synth.render_article import draw_article
    if target in ("homopolymer", "block", "random_alternating"):
        while True:
            m, arch, meta, subs = sample(rng)
            if arch == target:
                break
    else:
        from synth.architectures import BUILDERS
        smiles_of = _RUnits(rng)
        m, arch, meta, subs = rng.choice(BUILDERS[target])(rng, smiles_of)
        if smiles_of.info:
            meta["r_groups"] = smiles_of.info
    if arch in ("homopolymer", "block", "random_alternating") and rng.random() < 0.3:
        m2 = ch2_spacer(m, rng)
        if m2 is not m:
            m, meta = m2, dict(meta, ch2_spacer=True)
    names = None
    if arch == "homopolymer" and not meta.get("r_groups") and meta.get("units"):
        from synth.library import UNIT_NAMES
        names = UNIT_NAMES.get(meta["units"][0])
    img, style = draw_article(m, rng, arch, names)
    clean = Chem.Mol(m)
    for at in clean.GetAtoms():
        at.ClearProp("tag")
    meta["subscripts"] = subs
    return augment(clutter(img, rng, style), rng, style), Chem.MolToCXSmiles(clean, Chem.SmilesWriteParams(), CX_FLAGS), arch, meta, style


def molscribe_label(graph, size):
    """The MolScribe training label of the image (synth/ms_label.py), or the reason there is none."""
    from synth.ms_label import graph_label
    if graph is None:
        return dict(skip="no atom positions")
    if graph.get("skip"):
        return dict(skip=graph["skip"])
    ring, stub = graph.get("ring"), graph.get("stub")
    n = graph["mol"].GetNumAtoms()
    pts = graph["pts"]
    brackets = []
    nb, nw = len(graph.get("brackets", [])), len(graph.get("words", []))
    words = list(zip(graph.get("words", []), pts[n + nb:n + nb + nw]))
    counts = list(zip(graph.get("counts", []), pts[n + nb + nw:]))
    for (u, v), xy in zip(graph.get("brackets", []), pts[n:n + nb]):
        if ring is not None and stub is not None and stub in (u, v):  # lp3 ring: the stub stands for the ring bond
            other = v if u == stub else u
            far = ring[1] if other == ring[0] else ring[0]
            u, v = (far, other) if u == stub else (other, far)
        brackets.append((u, v, xy))
    try:
        return graph_label(graph["mol"], pts[:n], size, ring_bond=ring,
                           drop=[stub] if ring is not None and stub is not None else [], brackets=brackets,
                           words=words, counts=counts, aromatic=bool(graph.get("aromatic")))
    except Exception as e:
        return dict(skip=str(e)[:200])


def sample_small(rng, smiles: str):
    """An ordinary molecule (no brackets) in the article style, for MolScribe not to forget them."""
    from synth.augment import augment, clutter
    from synth.render_article import draw_article
    m = Chem.MolFromSmiles(smiles)
    img, style = draw_article(m, rng, "small")
    return augment(clutter(img, rng, style), rng, style), smiles, "small", {}, style


def _si_odd(cx):
    """package L: True when an Si atom carries a carbon other than methyl, vinyl, aryl or a plain n-alkyl (no
    Si-CH2-CH(X), Si-C(C)C(=O)OR ends; a siloxane goes with siloxane units and siloxane / alkyl ends)"""
    m = Chem.MolFromSmiles(cx.split(" ")[0], sanitize=False)
    if m is None:
        return False
    for a in m.GetAtoms():
        if a.GetSymbol() != "Si":
            continue
        for n in a.GetNeighbors():
            if n.GetSymbol() != "C" or n.GetIsAromatic() or n.GetDegree() == 1:
                continue
            if any(b.GetBondTypeAsDouble() == 2 for b in n.GetBonds()) and n.GetDegree() == 2:
                continue  # vinyl on Si
            # a plain n-alkyl: CH2 chains without branching or heteroatoms
            seen, cur, prev, ok = 0, n, a, True
            while True:
                nxt = [x for x in cur.GetNeighbors() if x.GetIdx() != prev.GetIdx()]
                if any(x.GetSymbol() != "C" or x.GetIsAromatic() for x in nxt) or len(nxt) > 1:
                    ok = False
                    break
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                seen += 1
                if seen > 20:
                    break
            if not ok:
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lp3", type=float, default=0.45, help="share of samples in the scheme style")
    ap.add_argument("--small", default=None, help="CSV with a SMILES column: draw these small molecules instead")
    ap.add_argument("--package", default=None, choices=["L"],
                    help="L: the linear package (clutter mix 0.75, written-out carbons, colour, unit mix, "
                         "small / faint crops); off by default")
    a = ap.parse_args()
    if a.package == "L":
        from synth import augment as _aug, library as _lib, render_article as _ra
        _aug.CLUTTER_P, _aug.CLUTTER_KINDS_W, _aug.LEVELS = 0.75, _aug.CLUTTER_KINDS_L, _aug.LEVELS_L
        _ra.PKG_L = True
        _lib.enable_package_l()
    small = None
    if a.small:
        import csv
        small = [r["SMILES"] for r in csv.DictReader(open(a.small, encoding="utf-8"))]
        random.Random(a.seed).shuffle(small)
    rng = random.Random(a.seed)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    n_fail = 0
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        i = 0
        while i < a.n:
            try:
                if small is not None:
                    if not small:
                        break
                    img, cx, arch, meta, style = sample_small(rng, small.pop())
                else:
                    img, cx, arch, meta, style = sample_any(rng, a.lp3)
            except Exception:  # an odd combination of blocks; skip it
                n_fail += 1
                if n_fail > a.n:
                    raise
                continue
            if a.package == "L" and _si_odd(cx):  # a siloxane joined to a carbon chain end (ATRP ester, vinyl unit)
                n_fail += 1
                continue
            if a.package == "L" and max(img.size) < 260:  # real crops: long side >= ~294 px (5th percentile)
                f_ = 260 / max(img.size)
                img = img.resize((max(1, round(img.width * f_)), max(1, round(img.height * f_))), Image.LANCZOS)
                g_ = style.get("_graph")
                if g_ is not None and g_.get("pts") is not None:
                    import numpy as _np
                    g_["pts"] = _np.asarray(g_["pts"], dtype=float) * f_
                style["upscaled"] = round(f_, 2)
            sid = f"syn{a.seed:03d}_{i:06d}"
            img.save(out / "images" / f"{sid}.png")
            rec = dict(id=sid, image=str((out / "images" / f"{sid}.png").resolve()), cxsmiles=cx,
                       architecture=arch, meta=meta, style=style)
            rec["ms"] = molscribe_label(style.pop("_graph", None), img.size)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            i += 1
    print(f"{a.n} samples, {n_fail} skipped combinations -> {out}")


if __name__ == "__main__":
    main()
