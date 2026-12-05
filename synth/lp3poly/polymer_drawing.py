"""Polymer structures in the protocol scheme style (ported from LPG rendering/polymer.py, f0c148b).

The chain is alpha-[unit]n-omega with one copy of every unit (lp3.chem.polymer_structure),
drawn in the NMR analyzer convention, in RDKit ACS 1996 mode at the protocol scale:

* the backbone (alpha end -> units -> omega end, up to the first ring) is a horizontal zigzag; side
  branches are zigzags away from it, terminal atoms in the free directions; RDKit places the rest
  (rings). A free CoordGen depiction is the fallback when the fixed layout crowds atoms;
* square brackets across the bonds that leave a repeat unit (half length 0.55 bond, inward serifs
  0.14 bond), vertical on bonds that run left-right, horizontal on bonds that run up-down; two
  brackets on one bond (adjacent units) each sit nearer their own unit;
* the count (declared DPn, else n, m ... / x, y ... for units of a statistical block) at the lower
  right of the closing bracket, 0.75 x the label font; no stat/ran words, but an italic 'co' between the
  brackets of the neighbouring units of a statistical copolymer;
* azide always as N3 (also when it reacts), nitro as NO2; a run of MIN_RUN or more CH2 of one part as (CH2)n with upright
  parentheses; no CH3 labels (skeletal);
  an open end (no end group declared) as a bond ending at the bracket;
* a ring (closure part) opened and closed by a line around the drawing (as rings are drawn by hand);
* a star: every arm drawn, the backbone through the first two arms.

A reaction centre (``centre``) uses the atom indices of the polymer's model molecule
(structure.model). Bonds are never thickened for polymers: changing bonds keep the
normal width and are coloured (formed navy, broken red, order changed teal); no label is bold;
the azide stays N3 even when it reacts (its own bonds are not shown). Heteroatom labels are in the element colours.
"""
from __future__ import annotations

import html
import math
import re

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point2D

from synth.lp3poly.polymer_spec import PolymerBlock, PolymerSpec
from synth.lp3poly.polymer_structure import (BLOCK_SYMBOLS, STATISTICAL_SYMBOLS, Chain, build_chain, chain_backbone,
                                        default_ends, drawn_key, model, side_units, unit_counts)
from synth.lp3poly.rdkit_state import coordgen_coords, rdkit_coords

MIN_RUN = 6  # CH2 runs at least this long are drawn as (CH2)n
# [PolyParse change] the last drawing's atoms and canvas, for the MolScribe label
LAST_RENDER = {}
BRACKET_HALF, BRACKET_SERIF = 0.55, 0.14  # bond lengths
PAREN_HALF, PAREN_BULGE = 0.42, 0.12
COUNT_SCALE = 0.75  # count font relative to the atom label font
LABEL_FONT = 10.0  # RDKit ACS 1996 label size (px, before the protocol scale)
RING_CLEAR, RING_GAP = 0.9, 0.45  # bonds
SANS = 'Arial, Helvetica, sans-serif'
BOND = 1.5  # RDKit depiction units per bond
_D = 'lp3_drawn'

# Element colours of the Wikipedia "CPK coloring" article (typical assignments, CSS named colours); yellow S
# and beige B are darkened to stay readable as text on white. A label takes its element's colour as a
# whole (NH2, OH, N+, O-). Carbon and anything unlisted stay black.
ELEMENT_COLOURS = {'N': '#0000FF', 'O': '#FF0000', 'F': '#008000', 'Cl': '#008000', 'Br': '#8B0000', 'I': '#9400D3',
                   'P': '#FFA500', 'S': '#C9A800', 'B': '#C8A27A', 'Li': '#EE82EE', 'Na': '#EE82EE', 'K': '#EE82EE',
                   'Mg': '#006400', 'Ca': '#006400', 'Fe': '#FF8C00', 'Ti': '#808080'}
# Reaction centre: changing bonds heavy; formed black, broken red, bond
# order changed teal. Formed bonds are drawn in a marker shade so that they can be told apart from
# ordinary black bonds when they are thickened, and are then written as black.
CENTRE_INK = {'formed': '#010101', 'broken': '#BF4033', 'order': '#0B7A75'}
FORMED_LIGHT = '#1F4E79'  # formed bonds where nothing is thickened (schemes with a polymer): protocol navy


def _ink(hexcode):
    return tuple(int(hexcode[k:k + 2], 16) / 255 for k in (1, 3, 5))


# ------------------------------------------------------------------ drawn molecule
def _abbreviate(rw, protected, nitro=True):
    """Azide -> one atom 'N3' always (the azide is always written N3, also when it reacts; the free
    ion as N3 with its charge), nitro -> 'NO2' unless it holds reacting atoms (drawn as labels)."""
    labels = {}
    groups = [('N=[N+]=[N-]', 'N<sub>3</sub>', 'N<sub>3</sub>', False)]
    if nitro:
        groups.append(('[N+](=O)[O-]', 'NO<sub>2</sub>', 'O<sub>2</sub>N', True))
    for smarts, label, left, keep_reacting in groups:
        drop = []
        for match in rw.GetSubstructMatches(Chem.MolFromSmarts(smarts)):
            if keep_reacting and any(rw.GetAtomWithIdx(i).GetIntProp(_D) in protected for i in match):
                continue
            head = rw.GetAtomWithIdx(match[0])
            if head.GetDegree() == 1 and label.startswith('N<sub>3'):  # the azide ion
                labels[head.GetIntProp(_D)] = ('N<sub>3</sub><sup>−</sup>', 'N<sub>3</sub><sup>−</sup>')
            else:
                labels[head.GetIntProp(_D)] = (label, left)
            head.SetFormalCharge(0)
            head.SetNoImplicit(True)
            head.SetNumExplicitHs(0)
            drop += match[1:]
        for index in sorted(set(drop), reverse=True):
            rw.RemoveAtom(index)
    return labels


def _contract_runs(rw, origin_item, protected):
    """(CH2)n: runs of >= MIN_RUN bonded acyclic CH2 of one part item -> one CH2 with a count.
    Returns [(previous, kept, next, count)] as drawn-atom tags."""
    def ch2(atom):
        return (atom.GetSymbol() == 'C' and atom.GetTotalNumHs() == 2 and atom.GetDegree() == 2 and not atom.IsInRing()
                and atom.GetIntProp(_D) not in protected and origin_item.get(atom.GetIntProp(_D)) is not None)
    runs, seen = [], set()
    for atom in rw.GetAtoms():
        if atom.GetIdx() in seen or not ch2(atom):
            continue
        item = origin_item[atom.GetIntProp(_D)]
        run = [atom.GetIdx()]
        seen.add(atom.GetIdx())
        for forward in (False, True):
            while True:
                end = rw.GetAtomWithIdx(run[-1] if forward else run[0])
                nxt = [n for n in end.GetNeighbors() if n.GetIdx() not in seen and ch2(n)
                       and origin_item[n.GetIntProp(_D)] == item]
                if not nxt:
                    break
                seen.add(nxt[0].GetIdx())
                run.insert(len(run) if forward else 0, nxt[0].GetIdx())
        if len(run) >= MIN_RUN:
            runs.append(run)
    out, removed = [], []
    for run in runs:
        first, last = rw.GetAtomWithIdx(run[0]), rw.GetAtomWithIdx(run[-1])
        prev = next(n.GetIdx() for n in first.GetNeighbors() if n.GetIdx() not in run)
        nxt = next(n.GetIdx() for n in last.GetNeighbors() if n.GetIdx() not in run)
        rw.RemoveBond(run[-1], nxt)
        rw.AddBond(run[0], nxt, Chem.BondType.SINGLE)
        out.append((rw.GetAtomWithIdx(prev).GetIntProp(_D), first.GetIntProp(_D), rw.GetAtomWithIdx(nxt).GetIntProp(_D), len(run)))
        removed += run[1:]
    for index in sorted(removed, reverse=True):
        rw.RemoveAtom(index)
    return out


# ------------------------------------------------------------------ layout (NMR analyzer figure.polymer, extended)
def _linear(mol, index):
    bonds = [b.GetBondType() for b in mol.GetAtomWithIdx(index).GetBonds()]
    return Chem.BondType.TRIPLE in bonds or bonds.count(Chem.BondType.DOUBLE) >= 2


def _simple_ring(mol, atom):
    """The atoms of the one ring ``atom`` is in, in ring order; None outside rings and in fused/bridged systems."""
    rings = mol.GetRingInfo().AtomRings()
    mine = [r for r in rings if atom in r]
    if len(mine) != 1 or any(sum(1 for r in rings if a in r) != 1 for a in mine[0]):
        return None
    return list(mine[0])


def _fused(mol, atom):
    return mol.GetAtomWithIdx(atom).IsInRing() and _simple_ring(mol, atom) is None


def _unit(angle):
    return np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])


def _polygon(ring, anchor, anchor_xy, radial, sign):
    """Regular polygon of ``ring`` (side BOND), ``anchor`` at anchor_xy with its outward radius at ``radial``
    degrees; ring order counter-clockwise (sign 1) or clockwise (-1). Returns (coords, centre)."""
    n = len(ring)
    radius = BOND / (2 * math.sin(math.pi / n))
    centre = np.array(anchor_xy) - radius * _unit(radial)
    k0 = ring.index(anchor)
    return {ring[(k0 + m) % n]: tuple(centre + radius * _unit(radial + sign * m * 360.0 / n)) for m in range(n)}, centre


def _walk(mol, path, origin, first, axis, stats=None):
    """Coordinates along ``path`` from ``origin``: the first bond at ``first`` degrees, then a zigzag mirrored
    about ``axis`` (straight through sp atoms). A simple ring on the path is a regular polygon whose entry and
    exit bonds are radial, as rings in a chain are drawn by hand (a 1,4-triazole linker, a p-phenylene); the
    exit side is the one pointing most along the axis, and the zigzag resumes after the exit bond. A ring at an
    end of the path hangs radially off its neighbour. The walk stops before a fused ring system."""
    half = abs(first - axis) or 30.0

    def side(a):
        return 1.0 if math.sin(math.radians(a - axis)) >= 0 else -1.0

    def after(atom, a, snapped):
        if _linear(mol, atom):
            return a
        return axis - side(a) * half if snapped else 2 * axis - a

    coords, i, angle, snap, incoming = {path[0]: tuple(origin)}, 0, first, False, first

    def place_ring(ring, anchor, anchor_xy, radial, k):
        """The polygon of ``ring`` anchored at path[k]; returns (last ring atom index on the path, exit radius)."""
        j = k
        while j + 1 < len(path) and path[j + 1] in ring:
            j += 1
        options = []
        for sign in (1, -1):
            placed, centre = _polygon(ring, anchor, anchor_xy, radial, sign)
            exit_radial = None
            if j + 1 < len(path):
                exit_radial = math.degrees(math.atan2(*(np.array(placed[path[j]]) - centre)[::-1]))
            options.append((math.cos(math.radians(exit_radial - axis)) if exit_radial is not None else 0.0, sign,
                            placed, exit_radial))
        _, _, placed, exit_radial = max(options, key=lambda o: (round(o[0], 6), o[1]))
        coords.update(placed)
        return j, exit_radial

    ring0 = _simple_ring(mol, path[0])
    if ring0 is not None and len(path) > 1 and path[1] in ring0:
        j = 0
        while j + 1 < len(path) and path[j + 1] in ring0:
            j += 1
        if j + 1 >= len(path):
            return {}
        # a ring at the start: its exit atom at the origin, the exit radius along the first bond
        coords, _ = _polygon(ring0, path[j], origin, first, 1)
        i, snap = j, True
    elif _fused(mol, path[0]):
        return {}
    while i + 1 < len(path):
        here, nxt = path[i], path[i + 1]
        if _fused(mol, nxt):
            break
        ring = _simple_ring(mol, nxt)
        if ring is not None and here not in ring:
            if math.sin(math.radians(angle - axis)) > 1e-6 and axis in (0.0, 180.0) and i > 0:
                angle = 2 * axis - angle  # the ring body below the chain: enter downwards
                if stats is not None:
                    stats['turned'] = stats.get('turned', 0) + 1
            entry_xy = np.array(coords[here]) + BOND * _unit(angle)
            j, exit_radial = place_ring(ring, nxt, entry_xy, angle + 180.0, i + 1)
        elif ring is not None and not all(a in coords for a in ring):
            # a ring entered at an atom already placed (right after another ring: a biaryl): the bond in is radial
            j, exit_radial = place_ring(ring, here, coords[here], incoming + 180.0, i)
        else:
            coords[nxt] = tuple(np.array(coords[here]) + BOND * _unit(angle))
            incoming = angle
            angle, snap, i = after(nxt, angle, snap), False, i + 1
            continue
        if exit_radial is None:
            break
        coords[path[j + 1]] = tuple(np.array(coords[path[j]]) + BOND * _unit(exit_radial))
        incoming = exit_radial
        angle, i = after(path[j + 1], exit_radial, True), j + 1
    return coords


def _branch_path(mol, root, blocked):
    """Longest open path into the branch that starts at ``root`` (not through ``blocked``)."""
    seen, queue, far, parent = {root}, [root], root, {}
    while queue:
        atom = queue.pop(0)
        far = atom
        for n in sorted(x.GetIdx() for x in mol.GetAtomWithIdx(atom).GetNeighbors()):
            if n not in seen and n not in blocked:
                seen.add(n)
                parent[n] = atom
                queue.append(n)
    path = [far]
    while path[-1] != root:
        path.append(parent[path[-1]])
    path.reverse()
    return path


def _add_clear(coords, new):
    fixed = np.array(list(coords.values()))
    if new and all(np.min(np.hypot(*(fixed - np.array(xy)).T)) > 0.6 * BOND for xy in new.values()):
        coords.update(new)


def _step(here, angle):
    return here + BOND * _unit(angle)


def _place_terminals(mol, coords):
    for atom in list(coords):
        here = np.array(coords[atom])
        neighbours = [n.GetIdx() for n in mol.GetAtomWithIdx(atom).GetNeighbors()]
        free = [n for n in neighbours if n not in coords and mol.GetAtomWithIdx(n).GetDegree() == 1]
        fixed = [n for n in neighbours if n in coords]
        if not free or not fixed or len(fixed) > 2 or len(free) > 3:
            continue
        units = [(np.array(coords[n]) - here) / BOND for n in fixed]
        if len(fixed) == 2:
            outward = -(units[0] + units[1])
            if np.linalg.norm(outward) < 1e-6:
                continue
            base = math.degrees(math.atan2(outward[1], outward[0]))
            choices = [[base + d for d in {1: [0.0], 2: [-40.0, 40.0], 3: [-60.0, 0.0, 60.0]}[len(free)]]]
        else:
            away = math.degrees(math.atan2(-units[0][1], -units[0][0]))
            choices = ([[away + 60.0], [away - 60.0]] if len(free) == 1
                       else [[away + d for d in {2: [-60.0, 60.0], 3: [-90.0, 0.0, 90.0]}[len(free)]]])
        others = np.array([xy for a, xy in coords.items() if a != atom])
        best = max(choices, key=lambda angles: min(float(np.min(np.hypot(*(others - _step(here, a)).T))) for a in angles))
        _add_clear(coords, {n: tuple(_step(here, a)) for n, a in zip(free, best)})


def _tail_fork(mol, backbone, k, root, chain_atoms):
    """A lipid-like fork at backbone vertex k: the branch from ``root`` and the backbone beyond the vertex on one
    side are both open (acyclic) chains of 3+ atoms outside the repeat units, i.e. two tails of an end group
    (DHP). Returns +1/-1: the backbone end the tails run to; None otherwise."""
    if mol.GetAtomWithIdx(root).IsInRing():
        return None
    branch = _branch_path(mol, root, set(backbone))
    if len(branch) < 3 or any(mol.GetAtomWithIdx(a).IsInRing() or a in chain_atoms for a in branch):
        return None
    for direction, seg in ((1, backbone[k + 1:]), (-1, backbone[:k])):
        if len(seg) >= 3 and not any(mol.GetAtomWithIdx(a).IsInRing() or a in chain_atoms for a in seg):
            return direction
    return None


def layout_map(mol, backbone, chain_atoms=frozenset()):
    """Fixed coordinates: the backbone a horizontal zigzag (rings on it regular, entered and left radially), open
    side branches zigzags away from it (two at a vertex: the larger inward, the smaller outward; neighbouring big
    branches alternate sides; a pendant ring regular and radial), and the two tails of a lipid-like end group
    parallel: one on the backbone, the other one bond straight out and then alongside it (as DHP is drawn).
    ``chain_atoms``: atoms of the repeat units (forks are looked for only outside them)."""
    # the zigzag phase that lets the rings on the backbone hang below without turning the chain
    phases = []
    for first in (30.0, -30.0):
        stats = {}
        phases.append((stats.get('turned', 0) if (walk := _walk(mol, backbone, (0.0, 0.0), first, 0.0, stats)) else 0,
                       first != 30.0, walk))
    coords = min(phases, key=lambda t: (t[0], t[1]))[2]
    backbone = [a for a in backbone if a in coords]
    on_backbone = set(backbone)
    last = None
    for k in range(1, len(backbone) - 1):
        vertex = backbone[k]
        if mol.GetAtomWithIdx(vertex).IsInRing():
            continue  # ring substituents: RDKit
        here = np.array(coords[vertex])
        units = [(np.array(coords[n]) - here) / BOND for n in (backbone[k - 1], backbone[k + 1])]
        outward = -(units[0] + units[1])
        if np.linalg.norm(outward) < 1e-6:  # a straight vertex (before a ring): branches go up, the ring hangs below
            outward = np.array([-units[1][1], units[1][0]])
            if outward[1] < 0:
                outward = -outward
        out_angle = math.degrees(math.atan2(outward[1], outward[0]))
        roots = [n.GetIdx() for n in mol.GetAtomWithIdx(vertex).GetNeighbors() if n.GetIdx() not in on_backbone]
        if not roots or len(roots) > 2:
            continue
        if len(roots) == 1:
            direction = _tail_fork(mol, backbone, k, roots[0], chain_atoms)
            if direction is not None:
                down = 1.0 if outward[1] >= 0 else -1.0
                root_xy = here + BOND * np.array([0.0, down])
                axis = 0.0 if direction > 0 else 180.0
                tail = _walk(mol, _branch_path(mol, roots[0], on_backbone | {vertex}), root_xy,
                             axis + down * 30.0 * direction, axis)
                _add_clear(coords, {a: xy for a, xy in tail.items() if a not in coords})
                if roots[0] in coords:
                    continue
        roots.sort(key=lambda r: -len(_branch_path(mol, r, on_backbone | {vertex})))
        angles = [out_angle] if len(roots) == 1 else [out_angle + 180.0, out_angle]
        big = mol.GetAtomWithIdx(roots[0]).IsInRing() or len(_branch_path(mol, roots[0], on_backbone | {vertex})) >= 2
        side = math.copysign(1.0, math.sin(math.radians(angles[0])))
        if big and last is not None and k - last[0] <= 4 and side == last[1]:
            angles = [a + 180.0 for a in angles]
            side = -side
        if big:
            last = (k, side)
        for root, angle in zip(roots, angles):
            path = [vertex, *_branch_path(mol, root, on_backbone | {vertex})]
            right = math.cos(math.radians(angle + 30.0)) > math.cos(math.radians(angle - 30.0))
            branch = _walk(mol, path, tuple(here), angle, angle + (30.0 if right else -30.0))
            _add_clear(coords, {a: xy for a, xy in branch.items() if a not in coords})
    _place_terminals(mol, coords)
    return coords


def _backbone(mol, starts, ends, backbone_atoms):
    """Path between the farthest pair of start/end atoms (through rings; the walk draws them)."""
    if not starts or not ends or not backbone_atoms:
        return []
    distances = Chem.GetDistanceMatrix(mol)
    start, end = max(((s, e) for s in starts for e in ends if s != e), key=lambda p: (distances[p[0]][p[1]], -p[0], -p[1]),
                     default=(None, None))
    if start is None or distances[start][end] > 1e6:
        return []
    path = list(Chem.GetShortestPath(mol, start, end))
    return path if any(i in backbone_atoms for i in path) else []


def _ion_text(mol, atoms) -> str:
    """'Cl<sup>-</sup>' for a counter-ion fragment (a formula for a polyatomic one)."""
    from rdkit.Chem import rdMolDescriptors
    charge = sum(mol.GetAtomWithIdx(i).GetFormalCharge() for i in atoms)
    sign = ('' if abs(charge) == 1 else str(abs(charge))) + ('+' if charge > 0 else '-')
    if len(atoms) == 1:
        body = mol.GetAtomWithIdx(atoms[0]).GetSymbol()
    else:
        sub = Chem.PathToSubmol(mol, [b.GetIdx() for b in mol.GetBonds()
                                      if b.GetBeginAtomIdx() in atoms and b.GetEndAtomIdx() in atoms])
        body = re.sub(r'([A-Za-z])(\d+)', r'\1<sub>\2</sub>', rdMolDescriptors.CalcMolFormula(sub).rstrip('+-'))
    return f'{body}<sup>{sign}</sup>'


def _counter_ions(mol, origin_item):
    """Counter-ion fragments of a salt unit, each paired with an oppositely charged atom of the chain (same part
    instance first): {partner atom: [ion texts]} and the atoms to leave out of the drawing. The ion is then written
    in the partner's label, inside the unit's brackets (the scheme: -NH3+ Cl- in the repeat unit)."""
    frags = sorted(Chem.GetMolFrags(mol), key=len, reverse=True)
    if len(frags) < 2:
        return {}, []
    main = set(frags[0])
    paired, partners, drop = set(), {}, []
    for frag in frags[1:]:
        charge = sum(mol.GetAtomWithIdx(i).GetFormalCharge() for i in frag)
        if not charge or len(frag) > 8:
            continue
        item = origin_item.get(frag[0])
        options = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() in main and a.GetIdx() not in paired
                   and a.GetFormalCharge() * charge < 0]
        if not options:
            continue
        partner = min(options, key=lambda i: (origin_item.get(i) != item, i))
        paired.add(partner)
        partners.setdefault(partner, []).append(_ion_text(mol, list(frag)))
        drop += list(frag)
    return partners, drop


def _charged_label(atom, ions, on_left) -> str:
    h = atom.GetTotalNumHs()
    hs = '' if not h else 'H' if h == 1 else f'H<sub>{h}</sub>'
    charge = atom.GetFormalCharge()
    sign = '<sup>' + ('' if abs(charge) == 1 else str(abs(charge))) + ('+' if charge > 0 else '-') + '</sup>'
    if on_left:
        return ' '.join(ions) + ' ' + hs + sign + atom.GetSymbol() if hs else ' '.join(ions) + ' ' + atom.GetSymbol() + sign
    return atom.GetSymbol() + hs + sign + ' ' + ' '.join(ions)


def _ascii(label):
    """RDKit's label font has no prime or minus sign: 5′ -> 5', − -> -."""
    return label.replace('\u2032', "'").replace('\u2212', '-').replace('\u2013', '-')


def _crowded(mol, conf):
    xy = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    for i in range(len(xy)):
        for j in range(i + 1, len(xy)):
            if mol.GetBondBetweenAtoms(i, j) is None and float(np.hypot(*(xy[i] - xy[j]))) < 0.5 * BOND:
                return True
    return False


def _coordinates(mol, backbone, chain_atoms=frozenset()):
    """Conformer of the fixed layout (RDKit places the atoms it leaves free); CoordGen when crowded. RDKit's
    process-global CoordGen preference is never changed (lp3.document.rdkit_state)."""
    if len(backbone) >= 2:
        fixed = layout_map(mol, backbone, chain_atoms)
        rdkit_coords(mol, {i: Point2D(x, y) for i, (x, y) in fixed.items()})
        if not _crowded(mol, mol.GetConformer()):
            return 'FIXED_LAYOUT'
        # the backbone alone fixed (big branches crowd each other): RDKit places every branch
        rdkit_coords(mol, {i: Point2D(*fixed[i]) for i in backbone if i in fixed})
        if not _crowded(mol, mol.GetConformer()):
            return 'FIXED_BACKBONE'
    coordgen_coords(mol)
    if len(backbone) >= 2:  # level the free depiction: backbone ends left to right
        conf = mol.GetConformer()
        a, b = conf.GetAtomPosition(backbone[0]), conf.GetAtomPosition(backbone[-1])
        angle = -math.atan2(b.y - a.y, b.x - a.x)
        c, s = math.cos(angle), math.sin(angle)
        for i in range(mol.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, (p.x * c - p.y * s, p.x * s + p.y * c, 0.0))
    return 'FREE_DEPICTION'


# ------------------------------------------------------------------ overlay marks (SVG pixels, y down)
def _text_width(text, size):
    plain = re.sub(r'<[^>]+>', '', text)
    return sum(0.33 if ch in 'ilj.,:;|' else 0.5 if ch.isdigit() or ch in 'nmpqrsxyzuvwab' else 0.6 for ch in plain) * size


def _bracket(p, d, half, serif):
    """Square bracket across a bond at p; d points away from the enclosed atoms. Returns (path, two ends)."""
    if abs(d[0]) >= abs(d[1]):  # a bond running left-right: a vertical bracket
        out = 1.0 if d[0] >= 0 else -1.0
        pts = [(p[0] - out * serif, p[1] - half), (p[0], p[1] - half), (p[0], p[1] + half), (p[0] - out * serif, p[1] + half)]
    else:
        out = 1.0 if d[1] >= 0 else -1.0
        pts = [(p[0] - half, p[1] - out * serif), (p[0] - half, p[1]), (p[0] + half, p[1]), (p[0] + half, p[1] - out * serif)]
    return 'M' + ' L'.join(f'{x:.2f},{y:.2f}' for x, y in pts), [np.array(pts[1]), np.array(pts[2])]


def _paren(p, d, half, bulge):
    """Upright parenthesis across a bond at p (as the brackets: vertical on a bond running left-right, flat on
    one running up-down), bulging away from the kept CH2 (``d`` points away from it)."""
    if abs(d[0]) >= abs(d[1]):
        across, direction = np.array([0.0, 1.0]), np.array([1.0 if d[0] >= 0 else -1.0, 0.0])
    else:
        across, direction = np.array([1.0, 0.0]), np.array([0.0, 1.0 if d[1] >= 0 else -1.0])
    pts = [p + across * half * t + direction * bulge * (1 - t * t) for t in np.linspace(-1.0, 1.0, 9)]
    return 'M' + ' L'.join(f'{q[0]:.2f},{q[1]:.2f}' for q in pts), [pts[0], pts[-1]]


def _obstacles(svg):
    """Label glyph boxes and bond segments of RDKit's drawing (SVG pixels)."""
    boxes, segments = [], []
    for cls, d in re.findall(r"<path class='([^']*)' d='([^']*)'", svg):
        numbers = [float(v) for v in re.findall(r'-?\d+(?:\.\d+)?', d)]
        pairs = list(zip(numbers[0::2], numbers[1::2]))
        if not pairs:
            continue
        if cls.startswith('bond-'):
            segments += list(zip(pairs, pairs[1:]))
        elif cls.startswith('atom-'):
            xs, ys = [q[0] for q in pairs], [q[1] for q in pairs]
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
    return boxes, segments


def _hits(box, a, b):
    """Segment a-b meets box (x0, y0, x1, y1) (Liang-Barsky clipping)."""
    x0, y0, x1, y1 = box
    (ax, ay), (bx, by) = a, b
    t0, t1, dx, dy = 0.0, 1.0, bx - ax, by - ay
    for p, q in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
        if abs(p) < 1e-12:
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
            if t0 > t1:
                return False
    return True


class _Marks:
    """Overlay marks; text goes to the first candidate position clear of labels, bonds and marks."""

    def __init__(self, line_w, font, boxes, segments):
        self.svg, self.points, self.line_w, self.font = [], [], line_w, font
        self.boxes, self.segments = list(boxes), list(segments)

    def path(self, d, ink=None, width=None):
        self.svg.append(f'<path d="{d}" fill="none" stroke="{ink or "#000000"}" stroke-width="{width or self.line_w:.2f}" '
                        'class="poly-mark"/>')
        pts = [(float(x), float(y)) for x, y in re.findall(r'(-?[\d.]+),(-?[\d.]+)', d)]
        self.points += pts
        self.segments += list(zip(pts, pts[1:]))

    def collisions(self, box, pad):
        grown = (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
        hits = sum(1 for o in self.boxes if not (grown[2] < o[0] or o[2] < grown[0] or grown[3] < o[1] or o[3] < grown[1]))
        return hits + sum(1 for a, b in self.segments if _hits(grown, a, b))

    def clear(self, box, pad):
        return self.collisions(box, pad) == 0

    def text(self, text, candidates, size, italic=False, anchor='start', cls='poly-count'):
        """candidates: [(x, baseline)]; the first clear one is used (else the first)."""
        w = _text_width(text, size)

        def box(x, y):
            x0 = x - (w if anchor == 'end' else w / 2 if anchor == 'middle' else 0)
            return (x0, y - 0.72 * size, x0 + w, y + 0.05 * size)
        clear = next(((x, y) for x, y in candidates if self.clear(box(x, y), 0.12 * size)), None)
        if clear is None and cls == 'poly-co':  # [PolyParse change] a word on a label reads as part of it
            raise BracketRoomError("no clear place for the copolymer word")
        x, y = clear or min(candidates, key=lambda c: (self.collisions(box(*c), 0.0), candidates.index(c)))
        style = ' font-style="italic"' if italic else ''
        self.svg.append(f'<text x="{x:.2f}" y="{y:.2f}" font-family="{SANS}" font-size="{size:.2f}" text-anchor="{anchor}"'
                        f' fill="#000000"{style} class="{cls}">{html.escape(text)}</text>')
        b = box(x, y)
        self.boxes.append(b)
        self.points += [(b[0], b[1]), (b[2], b[3])]
        if cls == 'poly-co':  # [PolyParse change] where the word is, for the MolScribe label
            LAST_RENDER.setdefault('words', []).append((text, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)))
        if cls == 'poly-count':  # [PolyParse change] where a count (n, x, 10 ...) is
            LAST_RENDER.setdefault('counts', []).append((text, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)))

    def count(self, text, end):
        """The count at the lower right of its bracket end, like a subscript; nudged when it touches."""
        size = self.font * COUNT_SCALE
        x, y = end[0] + 0.22 * size, end[1] + 0.5 * size
        steps = ((0, 0), (0, 0.3), (0.35, 0), (0.35, 0.3), (0.7, 0.3), (0, 0.65), (0.7, 0.65), (1.1, 0.5), (0, -0.35),
                 (-0.6, 0.55), (-0.9, 0.35), (-1.2, 0.6), (-0.4, 1.0), (0.3, 1.1), (1.4, 0.9))
        self.text(text, [(x + dx * size, y + dy * size) for dx, dy in steps], size)

    def run_count(self, text, end):
        """[PolyParse change] The count of a (CH2)n run at the lower right of its parenthesis,
        at a spot clear of atom labels (else it reads as S11 or O6); refused when there is none."""
        size = self.font * COUNT_SCALE
        x, y = end[0] + 0.22 * size, end[1] + 0.5 * size
        steps = ((0, 0), (0, 0.3), (0.35, 0), (0.35, 0.3), (0.7, 0.3), (0, 0.65), (0.7, 0.65), (1.1, 0.5), (0.3, 1.1),
                 (1.4, 0.9))
        self.subscript(text, [(x + dx * size, y + dy * size) for dx, dy in steps])

    def subscript(self, text, spots):
        """[PolyParse change] A repeat unit's count at the first of ``spots`` (from
        _count_spots) that keeps well clear of every atom label (so it never reads as a subscript of a
        neighbouring O, Cl, N3 ...) and of bonds and marks; with no such spot the drawing is refused."""
        size = self.font * COUNT_SCALE
        w = _text_width(text, size)

        def hits(x, y, pad_box, pad_seg):
            box = (x - pad_box, y - 0.72 * size - pad_box, x + w + pad_box, y + 0.05 * size + pad_box)
            n = sum(1 for o in self.boxes if not (box[2] < o[0] or o[2] < box[0] or box[3] < o[1] or o[3] < box[1]))
            seg = (x - pad_seg, y - 0.72 * size - pad_seg, x + w + pad_seg, y + 0.05 * size + pad_seg)
            return n + sum(1 for a, b in self.segments if _hits(seg, a, b))
        spot = next((c for c in spots if hits(*c, 0.3 * size, 0.08 * size) == 0), None) if spots else None
        if spot is None:
            raise BracketRoomError("no clear place for the count")
        self.text(text, [spot], size)


class BracketRoomError(ValueError):
    """[PolyParse change] A bracket or a count cannot be placed cleanly."""


def _ray_free(p, u, limit, segments, boxes, skip_r):
    """Distance from p along unit vector u (up to limit) to the first segment or box; segments passing
    within skip_r of p (the bond the bracket crosses) are ignored."""
    best = limit
    for a, b in segments:
        a, b = np.asarray(a, float), np.asarray(b, float)
        ab = b - a
        L2 = float(ab @ ab)
        if L2 < 1e-9:
            continue
        t0 = float(np.clip((p - a) @ ab / L2, 0, 1))
        if np.hypot(*(a + t0 * ab - p)) < skip_r:
            continue
        M = np.array([u, -ab]).T
        if abs(np.linalg.det(M)) < 1e-9:
            continue
        s_, r_ = np.linalg.solve(M, a - p)
        if 0 <= r_ <= 1 and 0 < s_ < best:
            best = s_
    for x0, y0, x1, y1 in boxes:
        if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
            continue  # p inside a label box (a bond into a label): not this label's fault
        ts = []
        for k, (lo, hi) in enumerate(((x0, x1), (y0, y1))):
            if abs(u[k]) < 1e-12:
                if not lo <= p[k] <= hi:
                    ts = None
                    break
                ts.append((-np.inf, np.inf))
            else:
                ta, tb = (lo - p[k]) / u[k], (hi - p[k]) / u[k]
                ts.append((min(ta, tb), max(ta, tb)))
        if ts is None:
            continue
        enter, leave = max(ts[0][0], ts[1][0]), min(ts[0][1], ts[1][1])
        if enter <= leave and 0 < enter < best:
            best = enter
    return best


def _bracket_room(p, d, marks, half, bond_px):
    """Largest half-length (up to ``half``) of a bracket at p across a bond with direction d that
    stays clear of other bonds, atom labels and earlier marks (all held by ``marks``)."""
    u = np.array([0.0, 1.0]) if abs(d[0]) >= abs(d[1]) else np.array([1.0, 0.0])  # as _bracket draws it
    pad = 0.1 * bond_px
    boxes = [(b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad) for b in marks.boxes]
    free = min(_ray_free(p, u, half + pad, marks.segments, boxes, 0.08 * bond_px),
               _ray_free(p, -u, half + pad, marks.segments, boxes, 0.08 * bond_px))
    return min(half, free - pad)


def _count_spots(found, size):
    """[PolyParse change] Where a repeat unit's count may go, best
    first, as chemists draw it: at the lower right of the right-hand closing bracket ']' of a unit
    drawn left to right (on a star arm pointing left that is the inner bracket: Cl-[Ar]n-O-core); for a
    unit drawn up-down (flat brackets) at the right end of the lower bracket; never in front of a
    bracket. ``found``: (vertical, closing, ends, centre, outward) per bracket of the unit."""
    s, spots = size, []
    for m in sorted((m for m in found if m[0] and m[4][0] > 0), key=lambda m: -m[3][0]):  # ']' right-most first
        e = max(m[2], key=lambda q: q[1])  # its lower end
        spots += [(e[0] + .12 * s, e[1] + .55 * s), (e[0] + .12 * s, e[1] + .85 * s), (e[0] + .45 * s, e[1] + .6 * s),
                  (e[0] + .12 * s, e[1] + 1.15 * s), (e[0] + .5 * s, e[1] + .95 * s)]
    for m in sorted((m for m in found if not m[0]), key=lambda m: -m[3][1]):  # flat brackets, lowest first
        e = max(m[2], key=lambda q: q[0])  # its right end
        spots += [(e[0] + .15 * s, e[1] + .55 * s), (e[0] + .15 * s, e[1] + .85 * s), (e[0] + .45 * s, e[1] + .4 * s),
                  (e[0] + .15 * s, e[1] + 1.15 * s)]
    return spots  # a unit with only '[' brackets has no proper place: the drawing is refused


# ------------------------------------------------------------------ public
def polymer_svg(spec: PolymerSpec, scale=1.45, centre=None, alpha=None, omega=None, counts=None):
    """Inline SVG of the polymer (no background), sized like structure_svg. ``centre`` (optional) as in
    drawing.structure_svg, with atom indices of the polymer's model molecule (polymer_structure.model);
    it is ignored unless the drawn ends are the model's (default) ends. ``counts``: {unit: subscript} overriding
    unit_counts (a scheme gives one unit the same symbol in every participant, ``scheme_counts``)."""
    d_alpha, d_omega = default_ends(spec)
    chain = build_chain(spec, alpha, omega, collapse=True)
    if centre and ((alpha or d_alpha) != d_alpha or (omega or d_omega) != d_omega):
        centre = None
    lookup = chain.lookup
    reacting, marked, explicit_h = set(), [], []
    if centre:
        keys = model(spec).keys

        def drawn(index):
            index = int(index)
            return lookup.get(drawn_key(chain, keys[index])) if 0 <= index < len(keys) else None
        reacting = {x for x in (drawn(a) for a in centre.get('reacting', ())) if x is not None}
        for a, b, role in centre.get('bonds', ()):
            da, db = drawn(a), drawn(b)
            if da is not None and db is not None and da != db:
                marked.append((da, db, role))
        explicit_h = [x for x in (drawn(a) for a in centre.get('explicit_h', ())) if x is not None]
    return _render(chain, spec, reacting, marked, explicit_h, scale, counts)


def chain_svg(smiles, scale=1.45, centre=None, residues=None):
    """A small molecule drawn like the chains of a polymer scheme (the schemes draw DHP-alkyne and the
    polymers alike): longest path a horizontal zigzag, (CH2)n runs, lipid-like tails parallel, rings regular;
    no brackets, no abbreviation but N3. ``centre`` uses the atom indices of ``smiles`` (as structure_svg);
    ``residues`` {'k': label} names the [k*] atoms (else R^k)."""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    chain = Chain(None, mol, [('molecule', 0)], ['molecule'], {i: (0, i) for i in range(mol.GetNumAtoms())}, [])
    centre = centre or {}
    n = mol.GetNumAtoms()
    reacting = {int(a) for a in centre.get('reacting', ()) if 0 <= int(a) < n}
    marked = [(int(a), int(b), role) for a, b, role in centre.get('bonds', ()) if max(int(a), int(b)) < n]
    explicit_h = [int(a) for a in centre.get('explicit_h', ()) if 0 <= int(a) < n]
    return _render(chain, None, reacting, marked, explicit_h, scale, None, residues)


def _render(chain, spec, reacting, marked, explicit_h, scale, counts, residues=None):
    """The drawing of a built chain (spec None: a small molecule, no brackets; only the azide abbreviated)."""
    protected = reacting | {x for a, b, _ in marked for x in (a, b)} | set(explicit_h)

    rw = Chem.RWMol(chain.mol)
    for atom in rw.GetAtoms():
        atom.SetIntProp(_D, atom.GetIdx())
    origin_item = {i: item for i, (item, _) in chain.origin.items()}
    ring_stub = None
    if chain.ring is not None:  # open the ring; a stub on the tail keeps room for the ring line
        tail, closure = chain.ring
        Chem.Kekulize(rw, clearAromaticFlags=True)
        for index in (tail, closure):
            atom = rw.GetAtomWithIdx(index)
            atom.SetNumExplicitHs(atom.GetTotalNumHs())
            atom.SetNoImplicit(True)
        rw.RemoveBond(tail, closure)
        stub = Chem.Atom(6)
        stub.SetNoImplicit(True)
        ring_stub = rw.AddAtom(stub)
        rw.GetAtomWithIdx(ring_stub).SetIntProp(_D, -2)
        rw.AddBond(tail, ring_stub, Chem.BondType.SINGLE)
    ion_partners, ion_atoms = _counter_ions(chain.mol, origin_item)
    for index in sorted(ion_atoms, reverse=True):  # after the ring opening, which addresses atoms by index
        rw.RemoveAtom(index)
    protected = protected | set(ion_partners)
    labels = _abbreviate(rw, protected, nitro=spec is not None)
    joined = {x for a, b, *_ in chain.links for x in (a, b)} | set(chain.ring or ())
    joined |= {chain.mol.GetAtomWithIdx(s).GetNeighbors()[0].GetIdx() for s in chain.stubs}
    runs = _contract_runs(rw, origin_item, protected | joined)
    for h_on in explicit_h:  # one explicit H on a reacting carbon that loses it (as structure_svg)
        index = next(a.GetIdx() for a in rw.GetAtoms() if a.GetIntProp(_D) == h_on)
        h = rw.AddAtom(Chem.Atom(1))
        rw.GetAtomWithIdx(h).SetIntProp(_D, -3)
        rw.AddBond(index, h, Chem.BondType.SINGLE)
        marked.append((h_on, ('H', h), 'broken'))
    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)
    at = {a.GetIntProp(_D): a.GetIdx() for a in mol.GetAtoms() if a.GetIntProp(_D) >= 0}
    if ring_stub is not None:
        ring_stub = next(a.GetIdx() for a in mol.GetAtoms() if a.GetIntProp(_D) == -2)

    def idx(tag):  # a drawn-chain tag, or ('H', atom) for an explicit H added above
        return tag[1] if isinstance(tag, tuple) else at.get(tag)

    # backbone: alpha end -> units -> omega end (open ends: their stubs); star: first two arms; ring: closure -> stub
    side = side_units(spec) if spec is not None else set()
    items_of = {}
    for i, (item, _) in chain.origin.items():
        items_of.setdefault(item, []).append(i)
    backbone_units = {at[i] for i, (item, _) in chain.origin.items() if chain.kinds[item] == 'unit'
                      and chain.items[item][0] not in side and i in at}
    stubs = {a.GetIdx() for a in mol.GetAtoms() if a.GetIntProp(_D) in chain.stubs}
    side_items = {k for k, (name, _) in enumerate(chain.items) if name in side or chain.kinds[k] == 'side_end'}
    open_ends = set(stubs)
    stubs = {s for s in stubs if origin_item.get(mol.GetAtomWithIdx(s).GetNeighbors()[0].GetIntProp(_D)) not in side_items}
    if spec is None:  # a small molecule: its longest path, between ends that are not symmetry-equivalent
        ends_ = [a.GetIdx() for a in mol.GetAtoms() if a.GetDegree() == 1] or list(range(mol.GetNumAtoms()))
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
        distances = Chem.GetDistanceMatrix(mol)
        pairs = [(a, b) for a in ends_ for b in ends_ if a < b]
        if pairs:
            a, b = max(pairs, key=lambda q: (ranks[q[0]] != ranks[q[1]], distances[q[0]][q[1]], -q[0], -q[1]))
            starts, ends = [a], [b]
        else:
            starts = ends = list(range(mol.GetNumAtoms()))
        backbone_units = set(range(mol.GetNumAtoms()))
    elif chain.ring is not None:
        starts, ends = [at[chain.ring[1]]], [ring_stub]
    elif 'core' in chain.kinds:
        arms = [[at[i] for i in items_of.get(k, []) if i in at] for k, kind in enumerate(chain.kinds) if kind == 'omega'][:2]
        if len(arms) < 2:
            arms = [sorted(stubs), sorted(stubs)]
        starts, ends = (arms + [[], []])[:2]
    else:
        alpha_atoms = [at[i] for k, kind in enumerate(chain.kinds) if kind == 'alpha' for i in items_of.get(k, []) if i in at]
        omega_atoms = [at[i] for k, kind in enumerate(chain.kinds) if kind == 'omega' for i in items_of.get(k, []) if i in at]
        starts, ends = alpha_atoms or sorted(stubs), omega_atoms or sorted(stubs)
    backbone = _backbone(mol, starts, ends, backbone_units | stubs)
    chain_atoms = {at[i] for i, (item, _) in chain.origin.items() if chain.kinds[item] == 'unit' and i in at}
    layout = _coordinates(mol, backbone, chain_atoms)

    # drawing (as structure_svg): ACS 1996 at the protocol scale, ink highlights, element colours
    for tag, (label, left) in labels.items():
        label, left = _ascii(label), _ascii(left)
        atom = mol.GetAtomWithIdx(at[tag])
        nb = atom.GetNeighbors()
        conf = mol.GetConformer()
        on_left = bool(nb) and conf.GetAtomPosition(nb[0].GetIdx()).x > conf.GetAtomPosition(atom.GetIdx()).x + 0.1
        atom.SetProp('atomLabel', left if on_left else label)
    for tag, ions in ion_partners.items():  # the counter-ion beside its charged atom, inside the brackets
        if tag in at:
            atom = mol.GetAtomWithIdx(at[tag])
            nb = atom.GetNeighbors()
            conf = mol.GetConformer()
            on_left = bool(nb) and conf.GetAtomPosition(nb[0].GetIdx()).x > conf.GetAtomPosition(atom.GetIdx()).x + 0.1
            atom.SetProp('atomLabel', _charged_label(atom, ions, on_left))
    for s in open_ends:
        mol.GetAtomWithIdx(s).SetProp('atomLabel', ' ')
    names = {k: name for k, (name, _) in enumerate(chain.items)}
    residue_labels = {p.name: p.residues for p in spec.parts} if spec is not None else {'molecule': residues or {}}
    for atom in mol.GetAtoms():  # abbreviated residues [k*]: their label (else R^k)
        tag = atom.GetIntProp(_D)
        if atom.GetAtomicNum() == 0 and atom.GetIsotope() and tag in origin_item:
            k = str(atom.GetIsotope())
            atom.SetProp('atomLabel', _ascii(residue_labels.get(names[origin_item[tag]], {}).get(k, f'R<sup>{k}</sup>')))
    if ring_stub is not None:
        mol.GetAtomWithIdx(ring_stub).SetProp('atomLabel', ' ')
    bonds = {}
    for a, b, role in marked:
        ia, ib = idx(a), idx(b)
        bond = mol.GetBondBetweenAtoms(ia, ib) if ia is not None and ib is not None else None
        if bond is not None:
            bonds[bond.GetIdx()] = _ink(CENTRE_INK[role])
    drawer = rdMolDraw2D.MolDraw2DSVG(-1, -1)
    options = drawer.drawOptions()
    rdMolDraw2D.SetACS1996Mode(options, Chem.Draw.MeanBondLength(mol) if mol.GetNumBonds() else 1.5)
    options.clearBackground = False
    options.padding = 0.08
    options.continuousHighlight = False
    options.fillHighlights = False
    options.circleAtoms = False
    with rdBase.BlockLogs():
        if bonds:
            drawer.DrawMolecule(mol, highlightAtoms=[], highlightBonds=list(bonds), highlightAtomColors={}, highlightBondColors=bonds)
        else:
            drawer.DrawMolecule(mol)
    pts = {i: np.array([drawer.GetDrawCoords(i).x, drawer.GetDrawCoords(i).y]) for i in range(mol.GetNumAtoms())}
    # [PolyParse change] atom positions for the MolScribe label (synth/ms_label.py)
    LAST_RENDER.clear()
    LAST_RENDER.update(mol=mol, pts=np.array([pts[i] for i in range(mol.GetNumAtoms())], dtype=float),
                       ring=(at[chain.ring[0]], at[chain.ring[1]]) if chain.ring is not None else None,
                       stub=ring_stub, runs=bool(runs), ions=bool(ion_partners))
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    svg = svg[svg.find('<svg'):]
    normal = re.search(r'stroke-width:([\d.]+)px', svg)
    line_w = float(normal.group(1)) if normal else 0.6

    def label(match):
        tag, index = match.group(0), int(match.group(1))
        symbol = mol.GetAtomWithIdx(index).GetSymbol() if index < mol.GetNumAtoms() else 'C'
        colour = ELEMENT_COLOURS.get(symbol, '#000000')
        tag = re.sub(r"fill='#[0-9A-Fa-f]{6}'", f"fill='{colour}'", tag)
        return tag
    # bonds are never thickened for polymers: changing bonds keep the normal width, formed ones navy
    svg = re.sub(r"<path class='atom-(\d+)'[^>]*fill='#[0-9A-Fa-f]{6}'[^>]*>", label, svg)
    svg = re.sub(CENTRE_INK['formed'], FORMED_LIGHT, svg, flags=re.IGNORECASE)

    # marks: brackets with counts, (CH2)n, ring line
    bonded = [float(np.hypot(*(pts[b.GetBeginAtomIdx()] - pts[b.GetEndAtomIdx()]))) for b in mol.GetBonds()]
    bond_px = float(np.median(bonded)) if bonded else 14.4
    boxes, segments = _obstacles(svg)
    marks = _Marks(line_w, LABEL_FONT * bond_px / 14.4, boxes, segments)
    labelled = {int(k) for k in re.findall(r"<path class='atom-(\d+)'", svg)}
    counts = {**(unit_counts(spec) if spec is not None else {}), **(counts or {})}
    unit_items = {k for k, kind in enumerate(chain.kinds) if kind == 'unit'}
    shared = {(a, b) for a, b, i, si, j, sj in chain.links if i in unit_items and j in unit_items and si == 1}
    if chain.ring is not None:
        ring_role = next((role for a, b, role in marked if not isinstance(b, tuple) and {a, b} == set(chain.ring)), None)
        _ring_line(pts, mol, at[chain.ring[1]], ring_stub, backbone, bond_px, marks,
                   ink=(CENTRE_INK[ring_role].replace('#010101', FORMED_LIGHT) if ring_role else None))
    crossings = []  # (unit item, inside atom, outside atom, closing, shared)
    for a, b, i, si, j, sj in chain.links:
        ring_link = chain.ring is not None and (a, b) == chain.ring
        ia, ib = at.get(a), (ring_stub if ring_link else at.get(b))
        if ia is None or ib is None:
            continue
        if i in unit_items and si == 1:
            crossings.append((i, ia, ib, True, (a, b) in shared))
        if j in unit_items and sj == 0:
            crossings.append((j, ib, ia, False, (a, b) in shared))
    for tag, (item, star) in chain.stubs.items():  # an open end: the bracket on the bond to its stub
        if tag in at and item in unit_items and star in (0, 1):
            inside = mol.GetAtomWithIdx(at[tag]).GetNeighbors()[0].GetIdx()
            crossings.append((item, inside, at[tag], star == 1, False))
    brackets, fitted = {}, []
    for item, inside, outside, closing, is_shared in crossings:
        t = 0.33 if is_shared else 0.5
        if not is_shared and (outside in labelled) != (inside in labelled):  # keep clear of a label
            t = 0.38 if outside in labelled else 0.62
        d = pts[outside] - pts[inside]
        # [PolyParse change] the bracket may not run into another bond, label or mark: its
        # half-length is cut to the free room (tried at a few points along the bond); a drawing with no
        # room for a bracket of at least 0.38 bond is refused (BracketRoomError), the generator skips it
        options = []
        for tt in ([t] if is_shared else [t, 0.5, 0.42, 0.58]):
            p = pts[inside] + tt * d
            room = _bracket_room(p, d, marks, BRACKET_HALF * bond_px, bond_px)
            options.append((room - 0.02 * bond_px * abs(tt - t) / 0.1, room, p))
        _, half, p = max(options, key=lambda o: o[0])
        if half < 0.38 * bond_px:
            raise BracketRoomError("no room for a bracket")
        fitted.append((item, closing, p, d, half))
        LAST_RENDER.setdefault('brackets', []).append((inside, outside, p.copy()))  # [PolyParse change]
    # [PolyParse change] all brackets of a unit the same size: the
    # smallest room found for any of them
    common = {}
    for item, _, _, _, half in fitted:
        common[item] = min(common.get(item, half), half)
    for item, closing, p, d, _ in fitted:
        path, ends = _bracket(p, d, common[item], BRACKET_SERIF * bond_px)
        marks.path(path)
        brackets.setdefault(item, []).append((abs(d[0]) >= abs(d[1]), closing, ends, p, d))
    pending, unit_counts_out = [], []
    for item, found in brackets.items():
        # [PolyParse change] see _count_spots; the original used the right-hand bracket for
        # left-right units and the closing one otherwise, and could end up next to an O or Cl label
        unit_counts_out.append((counts.get(chain.items[item][0], 'n'), _count_spots(found, marks.font * COUNT_SCALE)))
    for prev, kept, nxt, count in runs:
        if not all(t in at for t in (prev, kept, nxt)):
            continue
        pair = []
        for other in (at[prev], at[nxt]):
            p = pts[at[kept]] + 0.5 * (pts[other] - pts[at[kept]])
            # [PolyParse change] the parentheses of a (CH2)n run are brackets of a one-atom unit
            LAST_RENDER.setdefault('brackets', []).append((at[kept], other, p.copy()))
            path, ends = _paren(p, pts[other] - pts[at[kept]], PAREN_HALF * bond_px, PAREN_BULGE * bond_px)
            marks.path(path)
            pair.append((float(p[0]), ends))
        right = max(pair, key=lambda q: q[0])[1]
        pending.append((str(count), max(right, key=lambda q: q[0] + q[1])))
    for count, spots in unit_counts_out:
        marks.subscript(count, spots)
    for count, end in pending:
        marks.run_count(count, end)
    if spec is not None:  # a statistical copolymer: 'co' between the brackets of neighbouring units
        statistical = {}
        for block in chain_backbone(spec):
            # [PolyParse change] an alternating block gets an italic 'alt' the same way
            # (the original drew no word, so the drawing could not tell it from a block copolymer)
            if isinstance(block, PolymerBlock) and len(block.units) > 1 and block.arrangement != 'gradient':
                statistical.update({u: (block.name, 'alt' if block.arrangement == 'alternating' else 'co') for u in block.units})
        for a, b, i, si, j, sj in chain.links:
            if (a, b) not in shared or a not in at or b not in at:
                continue
            ui, uj = chain.items[i][0].split('__copy')[0], chain.items[j][0].split('__copy')[0]
            if ui != uj and statistical.get(ui) is not None and statistical.get(ui) == statistical.get(uj):
                mid = (pts[at[a]] + pts[at[b]]) / 2  # beside the bond between the two brackets, in a clear spot
                size = marks.font * COUNT_SCALE
                ring = [(math.cos(t), math.sin(t)) for t in (-math.pi / 2, math.pi / 2, -math.pi / 4, -3 * math.pi / 4,
                                                              math.pi / 4, 3 * math.pi / 4, 0.0, math.pi)]
                candidates = [(float(mid[0]) + r * dx * size, float(mid[1]) + r * dy * size + 0.3 * size)
                              for r in (0.9, 1.3, 1.8) for dx, dy in ring]
                marks.text(statistical[ui][1], candidates, size, italic=True, anchor='middle', cls='poly-co')

    # one SVG: RDKit's canvas grown to the marks, scaled like structure_svg
    size = re.search(r"width='([\d.]+)px' height='([\d.]+)px'", svg)
    w, h = (float(size.group(1)), float(size.group(2))) if size else (100.0, 100.0)
    xs = [0.0, w] + [x for x, _ in marks.points]
    ys = [0.0, h] + [y for _, y in marks.points]
    pad = 1.5
    x0, y0, x1, y1 = min(xs) - pad * (min(xs) < 0), min(ys) - pad * (min(ys) < 0), max(xs) + pad * (max(xs) > w), max(ys) + pad * (max(ys) > h)
    svg = re.sub(r"viewBox='[^']*'", f"viewBox='{x0:.2f} {y0:.2f} {x1 - x0:.2f} {y1 - y0:.2f}'", svg, count=1)
    LAST_RENDER['box'] = (x0, y0, x1, y1)  # [PolyParse change]
    svg = svg.replace(size.group(0), f"width='{(x1 - x0) * scale:.0f}px' height='{(y1 - y0) * scale:.0f}px'", 1) if size else svg
    svg = re.sub(r"<rect[^>]*>\s*</rect>|<rect[^>]*/>", '', svg, count=1)
    svg = svg.replace('</svg>', ''.join(marks.svg) + '</svg>')
    name = f"data-polymer='{html.escape(spec.name, quote=True)}'" if spec is not None else "data-chain-style='1'"
    return svg.replace('<svg ', f"<svg {name} data-layout='{layout}' ", 1)


def _crossings(points, segments, boxes):
    def cross(p, q, a, b):
        def side(u, v, w):
            return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
        return side(p, q, a) * side(p, q, b) < 0 and side(a, b, p) * side(a, b, q) < 0
    route = list(zip(points, points[1:]))
    hits = sum(1 for p, q in route for a, b in segments if cross(p, q, a, b))
    return hits + sum(1 for p, q in route for box in boxes if _hits(box, p, q))


def _ring_line(pts, mol, closure, stub, backbone, bond_px, marks, ink=None, width=None):
    """The ring bond by hand: from the stub on the last unit's tail around the drawing and back to the
    closure atom (stopping short of its label). Routes go above or below the drawing, leaving the stub
    straight up/down or first to the right, and reaching the closure straight or from the left; the one
    crossing the fewest bonds and labels is drawn, else the shortest."""
    s, b = pts[stub], pts[closure]
    xs, ys = [p[0] for p in pts.values()], [p[1] for p in pts.values()]
    clear, gap = RING_CLEAR * bond_px, RING_GAP * bond_px
    # [PolyParse change: the ring did not close] the line ends on the
    # closure atom itself when it is a plain carbon; only an atom label (O, N ...) keeps a small gap
    a_cl = mol.GetAtomWithIdx(closure)
    gap = 0.3 * bond_px if (a_cl.GetSymbol() != 'C' or a_cl.HasProp('atomLabel')) else 0.0
    routes = []
    for above in (True, False):
        level = (min(ys) - clear) if above else (max(ys) + clear)
        sign = -1 if above else 1
        exits = [[s, np.array([s[0], level])], [s, np.array([max(xs) + clear, s[1]]), np.array([max(xs) + clear, level])]]
        entries = [[np.array([b[0], level]), b + np.array([0.0, sign * gap])],
                   [np.array([min(xs) - clear, level]), np.array([min(xs) - clear, b[1]]), b - np.array([gap, 0.0])]]
        for exit_ in exits:
            for entry in entries:
                points = exit_ + entry
                length = sum(float(np.hypot(*(q - p))) for p, q in zip(points, points[1:]))
                # the first and last half bond (stub bond, closure label) are not counted as crossings
                first = points[0] + (points[1] - points[0]) * min(1.0, 0.5 * bond_px / max(float(np.hypot(*(points[1] - points[0]))), 1e-6))
                last = points[-1] + (points[-2] - points[-1]) * min(1.0, 0.5 * bond_px / max(float(np.hypot(*(points[-2] - points[-1]))), 1e-6))
                trimmed = [tuple(first), *map(tuple, points[1:-1]), tuple(last)]
                routes.append((_crossings(trimmed, marks.segments, marks.boxes), length, points))
    best = min(routes, key=lambda r: (r[0], r[1]))[2]
    marks.path('M' + ' L'.join(f'{p[0]:.2f},{p[1]:.2f}' for p in best), ink=ink, width=width)


def _canonical(smiles):
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else smiles


def scheme_counts(specs):
    """Subscripts for the polymers of one scheme: a declared count is kept; otherwise one repeat unit (same
    unit SMILES) gets the same symbol in every participant, and different units get different symbols."""
    seen, used, out, placed = {}, set(), [], []
    for spec in specs:
        if spec is None:
            out.append(None)
            continue
        smiles = {p.name: _canonical(p.smiles) for p in spec.parts if p.kind == 'unit'}
        declared = {p.name: p.count for p in spec.parts if p.kind == 'unit' and p.count}
        several = {u for b in chain_backbone(spec) if isinstance(b, PolymerBlock) and len(b.units) > 1 for u in b.units}
        several |= {u for sc in spec.side_chains if len(sc.units) > 1 for u in sc.units}
        mine = {}
        layout = [u for b in chain_backbone(spec) if isinstance(b, PolymerBlock) for u in b.units]
        # the same chain modified unit by unit: equal end groups, linkers, core and closure, as many units
        frame = (tuple(sorted(_canonical(q.smiles) for q in spec.parts if q.kind != 'unit' and q.kind != 'side_end')), len(layout))
        same_place = next((prev for prev, prev_frame in reversed(placed) if prev_frame == frame), None)
        for unit in unit_counts(spec):
            if unit in declared:
                mine[unit] = declared[unit]
            elif smiles.get(unit) in seen:
                mine[unit] = seen[smiles[unit]]
            elif same_place is not None and unit in layout and same_place[1][layout.index(unit)] in same_place[0]:
                mine[unit] = same_place[0][same_place[1][layout.index(unit)]]
            else:
                pool = STATISTICAL_SYMBOLS if unit in several else BLOCK_SYMBOLS
                symbol = next((c for c in pool if c not in used), '?')
                used.add(symbol)
                seen[smiles.get(unit)] = mine[unit] = symbol
        out.append(mine)
        placed.append(((mine, layout), frame))
    return out


def polymer_model_smiles(spec: PolymerSpec):
    """The canonical SMILES of the model molecule (one copy of every unit) on which templates are proven."""
    return model(spec).smiles


__all__ = ['polymer_svg', 'chain_svg', 'polymer_model_smiles', 'scheme_counts', 'layout_map']
