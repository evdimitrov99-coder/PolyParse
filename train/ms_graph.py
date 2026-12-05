"""MolScribe's graph (atom tokens + bond matrix) -> CXSMILES with polymer brackets.

The fine-tuned model writes a bracket as an extra atom token [Bkt] on the bond it crosses, with a
directional bond (type 5 from [Bkt]) to the atom inside the unit (synth/ms_label.py). Here the
[Bkt] atoms are removed, their bonds joined again, and each set of brackets that encloses the same
atoms becomes one SRU Sgroup (CONNECT ht, count n). Generic labels (R, R1, Ar, X ...) become [1*]
with their label; an abbreviation MolScribe writes as one token (OCH3, Boc ...) stays a labelled
dummy, which polymer_eval expands. Pure RDKit: runs in either env.
"""
import os
import re
from pathlib import Path

from rdkit import Chem

BRACKET = "[Bkt]"
WORDS = {"[co]", "[ran]", "[stat]", "[alt]", "[r]", "[st]"}  # a copolymer word between brackets
INSIDE = 5
GENERIC = re.compile(r"^(R\d*'*|R[a-z]|Rn|Ar|X\d*|Y\d*|Z\d*|Hal|Q|A|E)$")
BONDS = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC,
         5: Chem.BondType.SINGLE, 6: Chem.BondType.SINGLE}
CX = Chem.CXSmilesFields.CX_ATOM_LABELS | Chem.CXSmilesFields.CX_SGROUPS | Chem.CXSmilesFields.CX_POLYMER


def _atom(symbol: str):
    core = symbol[1:-1] if symbol.startswith("[") else symbol
    if symbol == "*":
        return Chem.Atom(0)
    if GENERIC.match(core):
        a = Chem.Atom(0)
        a.SetIsotope(1)
        a.SetProp("atomLabel", core)
        return a
    # Ac, Pr and Ts in a drawing are acetyl, propyl and tosyl, not the elements RDKit would read
    a = Chem.AtomFromSmiles(symbol) if symbol and core not in ("Ac", "Pr", "Ts") else None
    if a is None:  # an abbreviation or condensed formula written as one token
        a = Chem.Atom(0)
        a.SetProp("atomLabel", core)
    return a


# groups written in a chain as one label, with a bond on each side: (SMILES, head atom, tail atom).
# The left neighbour (smaller x) bonds to the head, the right one to the tail.
LINKERS = {
    "SO2": ("S(=O)(=O)", 0, 0), "O2S": ("S(=O)(=O)", 0, 0), "CO": ("C(=O)", 0, 0), "OC": ("C(=O)", 0, 0),
    "C=O": ("C(=O)", 0, 0), "SO": ("S(=O)", 0, 0), "NH": ("N", 0, 0), "HN": ("N", 0, 0), "CH2": ("C", 0, 0),
    "COO": ("C(=O)O", 0, 2), "CO2": ("C(=O)O", 0, 2), "OOC": ("OC(=O)", 0, 1), "O2C": ("OC(=O)", 0, 1),
    "OCO": ("OC(=O)", 0, 1), "CONH": ("C(=O)N", 0, 2), "NHCO": ("NC(=O)", 0, 1), "OCONH": ("OC(=O)N", 0, 3),
    "NHCOO": ("NC(=O)O", 0, 3), "CH2CH2": ("CC", 0, 1), "CH2O": ("CO", 0, 1), "OCH2": ("OC", 0, 1),
    "SiMe2": ("[Si](C)(C)", 0, 0), "Si(CH3)2": ("[Si](C)(C)", 0, 0), "CMe2": ("C(C)(C)", 0, 0),
    "C(CH3)2": ("C(C)(C)", 0, 0), "NMe": ("N(C)", 0, 0), "N(CH3)": ("N(C)", 0, 0),
}
_RUN = re.compile(r"^\(?CH2\)?(\d+)$")  # (CH2)6, CH2)6 ...: a run of CH2


def _linker(label):
    if label in LINKERS:
        return LINKERS[label]
    m = _RUN.match(label)
    if m and 1 <= int(m.group(1)) <= 30:
        k = int(m.group(1))
        return "C" * k, 0, k - 1
    return None


def _edge_brackets(symbols, edges, coords):
    """Widened edge head (classes 7/8: a bracket crosses this bond, 7 at [inside, outside]; 9: two
    brackets on it) -> the same [Bkt] atoms the token format uses, so one read-back serves both."""
    n = len(symbols)
    todo = []
    for i in range(n):
        for j in range(i + 1, n):
            t = edges[i][j]
            if t in (7, 8, 9):
                todo.append((i, j, t))
    if not todo:
        return symbols, edges
    symbols = list(symbols)
    extra = []
    for i, j, t in todo:
        edges[i][j] = edges[j][i] = 0
        inside, outside = (i, j) if t == 7 else (j, i)
        if t == 9:
            extra.append((i, j, "shared"))
        else:
            extra.append((inside, outside, "one"))
    m = n + sum(2 if k == "shared" else 1 for *_, k in extra)
    E = [[0] * m for _ in range(m)]
    for a in range(n):
        for b in range(n):
            E[a][b] = edges[a][b]
    nxt = n
    for a, b, kind in extra:
        mid = None
        if coords is not None:
            mid = [(coords[a][0] + coords[b][0]) / 2, (coords[a][1] + coords[b][1]) / 2]
        if kind == "one":
            k = nxt
            nxt += 1
            symbols.append(BRACKET)
            E[k][a], E[a][k] = INSIDE, 11 - INSIDE
            E[k][b] = E[b][k] = 1
            if coords is not None:
                coords.append(mid)
        else:
            k1, k2 = nxt, nxt + 1
            nxt += 2
            symbols += [BRACKET, BRACKET]
            E[k1][a], E[a][k1] = INSIDE, 11 - INSIDE
            E[k2][b], E[b][k2] = INSIDE, 11 - INSIDE
            E[k1][k2] = E[k2][k1] = 1
            if coords is not None:
                coords += [mid, mid]
    return symbols, E


def _merge_twins(symbols, edges, coords, tol=0.003):
    """MolScribe sometimes writes one drawn atom twice (same token, same place). Twins bonded to each
    other, or not on the two sides of one bracket atom, are merged into one atom."""
    if coords is None:
        return symbols, edges
    n = len(symbols)
    drop = set()
    for i in range(n):
        for j in range(i + 1, n):
            if i in drop or j in drop or symbols[i] != symbols[j] or symbols[i] == BRACKET:
                continue
            if abs(coords[i][0] - coords[j][0]) > tol or abs(coords[i][1] - coords[j][1]) > tol:
                continue
            bonded = edges[i][j] or edges[j][i]
            across = any(symbols[k] == BRACKET and (edges[i][k] or edges[k][i]) and (edges[j][k] or edges[k][j])
                         for k in range(n))
            if across and not bonded:
                continue
            for k in range(n):
                if k not in (i, j) and not edges[i][k] and edges[j][k]:
                    edges[i][k], edges[k][i] = edges[j][k], edges[k][j]
            edges[i][j] = edges[j][i] = 0
            drop.add(j)
    if not drop:
        return symbols, edges
    keep = [k for k in range(n) if k not in drop]
    coords[:] = [coords[k] for k in keep]
    return [symbols[k] for k in keep], [[edges[a][b] for b in keep] for a in keep]


REPAIR_DIRECTIONS = True
_DEBUG = False
PAIRED_MARKS = True  # numbered marks [Bkt1].. pair by number (only models trained on them emit them)
NO_BRIDGE_MERGE = True  # two bracketed chains plus a bridge stay two units
DROP_TERMINAL_MARK = False  # trial: a mark on the bond to a lone terminal atom is not a crossing
SHARED_DIRECTION = False  # trial: direction rule for shared marks
TEXT_GROUPS = False  # trial: other one-bond text labels via a condensed-formula parser
SHARED_COUNT_RULE = False  # trial: nested vs side by side by the count at the shared mark
SHARED_NARROW = False  # the narrow trigger (marks < 2 x counts): not used
SHARED_MARKS = True  # a mark shared by adjacent brackets (broad trigger)
# an undecided mark closes a lone bracket. Default off; the reader of the paper sets MS_UNDIRECTED_TIE=1
# (set_undirected_tie(True)).
UNDIRECTED_TIE = os.environ.get("MS_UNDIRECTED_TIE", "0") == "1"


# a cyclic polymer drawn as a ring line around one bracket. The sign is the closing line itself: the two open ends '*' outside that bracket are bonded to
# each other ('*'-'*', a bond no linear drawing has). Read back, the two ends' atoms are joined and the stars dropped,
# so the unit becomes the closed ring with the bracket over all of it (polymer_eval reads that as cyclic).
# Default off; the reader of the paper sets MS_CLOSED_RING=1.
CLOSED_RING = os.environ.get("MS_CLOSED_RING", "0") == "1"
# a ring line read as ONE bare '*' or as a RUN of bare '*' closes the unit too, but only when the star(s)
# are the unit's ONLY outside neighbour: both crossing bonds of the unit go to them, every atom of the drawing is in the unit
# or in the star run, and the stars bond to nothing else (the labelled '*'-'*' sign stays with CLOSED_RING). Acts only with
# CLOSED_RING on. Default off; the reader of the paper sets MS_CLOSED_RUN=1.
CLOSED_RUN = os.environ.get("MS_CLOSED_RUN", "0") == "1"


def set_undirected_tie(on: bool) -> None:
    """Turn the undirected-tie rule (see _repair) on or off for this process."""
    global UNDIRECTED_TIE
    UNDIRECTED_TIE = bool(on)


def _repair(crossing, undirected, bracketed, rw, idx, keep):
    """Bracket sides from the drawing's topology: cut every bracketed bond; a piece touched by one
    bracket is an end (end group, open end), a piece touched by two or more is a unit (or a core). A
    bracket whose predicted inside is an end piece while its other side touches two or more brackets
    is turned round; a bracket with no predicted inside takes the side with more brackets."""
    region, rid = {}, 0
    back = {v: k for k, v in idx.items()}
    for a in keep:
        if a in region:
            continue
        stack = [a]
        region[a] = rid
        while stack:
            b = stack.pop()
            for nb in rw.GetAtomWithIdx(idx[b]).GetNeighbors():
                j = back[nb.GetIdx()]
                if j not in region and frozenset((b, j)) not in bracketed:
                    region[j] = rid
                    stack.append(j)
        rid += 1
    contacts = {}
    for bond in [c for _, c in crossing.values()] + [frozenset((u, v)) for _, u, v in undirected]:
        for a in bond:
            contacts[region[a]] = contacts.get(region[a], 0) + 1
    for x, (side, bond) in list(crossing.items()):
        other = next(iter(bond - {side}))
        if contacts.get(region[side], 0) == 1 and contacts.get(region[other], 0) >= 2:
            crossing[x] = (other, bond)
    for x, u, v in undirected:
        cu, cv = contacts.get(region[u], 0), contacts.get(region[v], 0)
        if cu != cv:
            crossing[x] = (u if cu > cv else v, frozenset((u, v)))
    if UNDIRECTED_TIE:
        # a mark with no inside direction that the rule above leaves
        # undecided (both sides touch as many marks) was dropped, so its partner bracket stayed alone and its unit ran
        # over the whole drawing. Such a mark takes the side whose piece (cut at this mark) holds the inside atom of a
        # bracket that is alone in its unit; if both or neither side does, it stays dropped.
        def _reach(starts, stop):
            seen, stack = set(starts), list(starts)
            while stack:
                a = stack.pop()
                for nb in rw.GetAtomWithIdx(idx[a]).GetNeighbors():
                    j = back[nb.GetIdx()]
                    if j not in seen and frozenset((a, j)) not in stop:
                        seen.add(j)
                        stack.append(j)
            return frozenset(seen)
        for x, u, v in undirected:
            if x in crossing:
                continue
            bond = frozenset((u, v))
            cut = {c for _, c in crossing.values()}
            units = {}
            for side, b in crossing.values():
                units.setdefault(_reach([side], cut), []).append((side, b))
            lone = {side for sb in units.values() if len({b for _, b in sb}) == 1 and sb[0][1] != bond for side, _ in sb}
            ok = [s for s in (u, v) if _reach([s], cut | {bond}) & lone]
            if len(ok) == 1:
                crossing[x] = (ok[0], bond)


_CHEM = None


def _condensed(label):
    """A one-bond text group parsed as a condensed formula (MolScribe's parser, loaded without its package init)."""
    global _CHEM
    if not label or len(label) > 20 or not any(ch.isdigit() or ch.islower() or ch in "HCO" for ch in label):
        return None
    if _CHEM is None:
        import importlib.util, sys as _sys, types
        root = Path(__file__).resolve().parents[1] / "third_party/MolScribe/molscribe"
        if "molscribe" not in _sys.modules:
            pkg = types.ModuleType("molscribe")
            pkg.__path__ = [str(root)]
            _sys.modules["molscribe"] = pkg
        spec = importlib.util.spec_from_file_location("molscribe.chemistry", root / "chemistry.py")
        _CHEM = importlib.util.module_from_spec(spec)
        _sys.modules["molscribe.chemistry"] = _CHEM
        spec.loader.exec_module(_CHEM)
    try:
        smi, _, _, ok = _CHEM._condensed_formula_list_to_smiles(_CHEM._expand_carbon(_CHEM._parse_formula(label)), 1, None)
        m = Chem.MolFromSmiles(smi) if ok and smi else None
        return Chem.RemoveHs(m) if m is not None and m.GetNumAtoms() > 1 else None
    except Exception:
        return None


def to_cxsmiles(symbols, edges, coords=None, _shared=False) -> str:
    """``edges[i][j]``: MolScribe's bond class (0 none, 1-3 single/double/triple, 4 aromatic, 5/6 the
    two directions of a wedge, here also bracket -> inside)."""
    _args = (symbols, edges, coords)
    coords = [list(c) for c in coords] if coords is not None else None  # never change the caller's lists
    # numbered marks [Bkt1] ... (experiment s2pair): remembered, then read as plain marks
    _num = {i: int(t[4:-1]) for i, t in enumerate(symbols) if re.fullmatch(r"\[Bkt\d\]", t or "")}
    if _num:
        symbols = [BRACKET if i in _num else t for i, t in enumerate(symbols)]
    symbols, edges = _merge_twins(list(symbols), [list(r) for r in edges], coords)
    if len(symbols) != len(_args[0]):
        _num = {}  # twins were merged: positions moved, numbers dropped
    symbols, edges = _edge_brackets(symbols, edges, coords)
    if coords is not None and len(coords) != len(symbols):
        coords = None
    n = len(symbols)
    words = [s[1:-1] for s in symbols if s in WORDS]
    counts = [i for i, s in enumerate(symbols) if s.startswith("[^") and len(s) > 3]  # [^n], [^10] ...
    bk = {i for i, s in enumerate(symbols) if s == BRACKET or s in WORDS or i in counts}  # dropped like brackets
    nbrs = {i: [j for j in range(n) if j != i and (edges[i][j] or edges[j][i])] for i in range(n)}
    keep = [i for i in range(n) if i not in bk]
    rw = Chem.RWMol()
    idx = {}
    for i in keep:
        idx[i] = rw.AddAtom(_atom(symbols[i]))
    for i in keep:
        for j in keep:
            if i < j and (edges[i][j] or edges[j][i]):
                t = edges[i][j] or edges[j][i]
                rw.AddBond(idx[i], idx[j], BONDS.get(int(t), Chem.BondType.SINGLE))

    def walk(start, prev):  # along a run of bracket atoms to the real atom at its end
        path, cur = [], start
        while cur in bk:
            path.append(cur)
            nxt = [j for j in nbrs[cur] if j != prev and j not in path]
            if not nxt:
                return None, path
            prev, cur = cur, nxt[0]
        return cur, path

    crossing = {}  # bracket atom -> (inside real atom, reduced bond as a frozenset)
    bracketed, undirected = set(), []
    done = set()
    for b in bk:
        if b in done:
            continue
        ends = []
        for start in nbrs[b]:
            end, path = walk(start, b) if start in bk else (start, [])
            ends.append((end, path))
        run = {b} | {x for _, p in ends for x in p}
        done |= run
        real = [e for e, _ in ends if e is not None and e not in bk]
        if len(real) != 2 or real[0] == real[1]:
            continue  # a dangling bracket: ignore it
        u, v = real
        if rw.GetBondBetweenAtoms(idx[u], idx[v]) is None:
            # a bracket on a double bond (ROMP chain end, =*) keeps the order on its outside half
            order = max([edges[x][j] or edges[j][x] for x in run if symbols[x] == BRACKET for j in nbrs[x]
                         if (edges[x][j] or edges[j][x]) in (1, 2)] or [1])
            rw.AddBond(idx[u], idx[v], Chem.BondType.DOUBLE if order == 2 else Chem.BondType.SINGLE)
        bracketed.add(frozenset((u, v)))
        for x in run:
            if symbols[x] != BRACKET:
                continue
            ins = [j for j in nbrs[x] if edges[x][j] == INSIDE]
            side = (ins[0] if ins[0] not in bk else walk(ins[0], x)[0]) if ins else None
            if side in (u, v):
                crossing[x] = (side, frozenset((u, v)))
            else:
                undirected.append((x, u, v))
    if REPAIR_DIRECTIONS:
        _repair(crossing, undirected, bracketed, rw, idx, keep)
    if DROP_TERMINAL_MARK:
        # trial: a bracket mark on the bond to a single terminal atom (Cl, F,
        # O ... with no other bond, not an open end) is a bracket drawn next to that atom, not a crossing; dropped when
        # the drawing keeps at least two other marks
        heavy_deg = lambda j: sum(1 for q in nbrs[j] if q not in bk)
        drop = [x for x, (side, bond) in crossing.items()
                if (lambda o: symbols[o] in ("Cl", "Br", "F", "I", "[Cl]", "[Br]", "[F]", "[I]") and heavy_deg(o) == 1)(next(iter(bond - {side})))]
        if drop and len(crossing) - len(drop) >= 2:
            for x in drop:
                crossing.pop(x)
    cut = {c for _, c in crossing.values()}

    def reach(starts, stop):  # atoms reached from ``starts`` without crossing a bond in ``stop``
        seen, stack = set(starts), list(starts)
        while stack:
            a = stack.pop()
            for nb in rw.GetAtomWithIdx(idx[a]).GetNeighbors():
                j = keep[nb.GetIdx()]
                if j not in seen and frozenset((a, j)) not in stop:
                    seen.add(j)
                    stack.append(j)
        return seen

    # brackets that enclose the same atoms (crossing no bracket at all) are one unit; the unit then
    # takes everything reached without crossing its own brackets, so a side chain bracketed inside a
    # backbone bracket (graft, brush) stays part of the backbone unit, as it is drawn
    groups = {}
    for x, (side, bond) in crossing.items():
        groups.setdefault(frozenset(reach([side], cut)), set()).add(bond)
    paired = False
    if PAIRED_MARKS and _num and all(x in _num for x in crossing):
        byn = {}
        for x, (side, bond) in crossing.items():
            byn.setdefault(_num[x], []).append((side, bond))
        if all(len(v) >= 2 for v in byn.values()):  # every number closes: pair by number, else the usual reading
            groups = {}
            for k_, v in sorted(byn.items()):
                inner_ = frozenset().union(*(reach([sd], cut) for sd, _ in v))
                groups.setdefault(inner_, set()).update(b_ for _, b_ in v)
            paired = True
    # adjacent brackets drawn with one shared mark ([A]x[B]y: the bond between them is marked once, pointing into
    # one unit): a unit with a single bracket of its own also owns the other marked bonds around its atoms, or it
    # would run over the shared bond to the first atom (giant cumulative brackets)
    augmented = set()
    if _shared:
        for inner, own in groups.items():
            if len(own) == 1:
                around = {c for c in cut if len(set(c) & inner) == 1}
                if len(around) == 2:  # a linear segment between two marks (not a unit holding a nested bracket)
                    if SHARED_COUNT_RULE and coords is not None and counts:
                        # side by side only when a count token sits at the shared mark (its nearest mark); with no
                        # count there the brackets are nested ("[ ... ( )n ]m") and the plain reading stands
                        shared = next(iter(around - own))
                        marks = [x for x, (_, b_) in crossing.items()]
                        near = lambda c_: min(marks, key=lambda x: (coords[x][0] - coords[c_][0]) ** 2
                                              + (coords[x][1] - coords[c_][1]) ** 2)
                        if not any(crossing[near(c_)][1] == shared for c_ in counts):
                            continue
                    if SHARED_DIRECTION and coords is not None and counts:
                        # trial: a mark that opens toward a count closes that count's bracket. The
                        # other mark around this unit is shared with a neighbour only if a count sits on its open
                        # (outside) side, close to it; with no count there the unit sits inside a bigger bracket and
                        # the plain reading stands. A mark with an inside-wedge on both sides falls back to cc79d48.
                        shared = next(iter(around - own))
                        xs = [x for x, (_, b_) in crossing.items() if b_ == shared]
                        if xs:
                            x = xs[0]
                            ins = [j for j in nbrs[x] if edges[x][j] == INSIDE]
                            if len(ins) == 1:
                                side = crossing[x][0]
                                vx, vy = coords[side][0] - coords[x][0], coords[side][1] - coords[x][1]
                                bl = max(1e-3, (vx * vx + vy * vy) ** 0.5)
                                outside = [c_ for c_ in counts
                                           if (coords[c_][0] - coords[x][0]) * vx + (coords[c_][1] - coords[x][1]) * vy < 0
                                           and ((coords[c_][0] - coords[x][0]) ** 2 + (coords[c_][1] - coords[x][1]) ** 2) ** 0.5 < 4 * bl]
                                if not outside:
                                    continue
                    own |= around
                    augmented.add(inner)
    # a small bracket around one or two atoms with two bonds out ((CH2)5 inside a unit) is a spacer: the unit
    # around it is found again with the spacer's bonds left uncut, so its pieces on both sides join
    def _num_count(inner):  # the count token nearest to this group's brackets is a small number (a (CH2)k spacer)
        if coords is None or not counts:
            return False
        xs = [x for x, (_, b) in crossing.items() if b in groups[inner]]
        c = min(counts, key=lambda c_: min((coords[x][0] - coords[c_][0]) ** 2 + (coords[x][1] - coords[c_][1]) ** 2
                                          for x in xs))
        t = symbols[c][2:-1]
        return t.isdigit() and 2 <= int(t) <= 30

    spacer = {inner: own for inner, own in groups.items()
              if len(inner) <= 2 and len(own) == 2 and len(groups) > 1
              and all(symbols[j] in ("C", "[CH2]", "[C]") or symbols[j].startswith("[C") for j in inner)
              and not any(edges[a][b] in (2, 3) for a in inner for b in inner if a != b)
              and _num_count(inner)}
    if spacer:
        sp_bonds = set().union(*spacer.values())
        cut2 = cut - sp_bonds
        regrouped = {}
        for x, (side, bond) in crossing.items():
            if bond in sp_bonds and frozenset(reach([side], cut)) in spacer:
                continue
            regrouped.setdefault(frozenset(reach([side], cut2)), set()).add(bond)
        groups = dict(regrouped)
        for inner, own in spacer.items():
            groups.setdefault(inner, set()).update(own)
    # a small nested bracket ((CH2)5 inside a unit) splits that unit's inside into pieces, each with some of its
    # brackets: pieces that reach the same real atoms are one unit with all their brackets
    star = lambda j: symbols[j] == "*"
    merged = []  # [inner, own]
    for inner, own in groups.items():
        atoms = reach(sorted(inner), own)
        key = frozenset(j for j in atoms if not star(j))
        hit = next((g for g in merged if g[2] == key), None)
        if hit is not None:
            hit[0] |= set(inner)
            hit[1] |= set(own)
        else:
            merged.append([set(inner), set(own), key])
    tight = False
    if NO_BRIDGE_MERGE and counts and len(counts) >= 2 and len(groups) == 1:
        # trial: one region with four marks and two count tokens = two bracketed chains joined by a
        # bridge outside the marks. The marks are paired by the shortest disjoint paths between their inside atoms;
        # each unit is its path plus what hangs on it, and atoms reached from both paths (the bridge) stay outside.
        (inner, own), = groups.items()
        xs = [(x, side, b_) for x, (side, b_) in crossing.items() if b_ in own]
        if len(xs) == 4:
            def path(a_, b_):
                prev, todo, seen = {a_: None}, [a_], {a_}
                while todo:
                    nxt = []
                    for u in todo:
                        if u == b_:
                            out_, w = [], u
                            while w is not None:
                                out_.append(w); w = prev[w]
                            return out_
                        for nb in rw.GetAtomWithIdx(idx[u]).GetNeighbors():
                            v = keep[nb.GetIdx()]
                            if v in inner and v not in seen:
                                seen.add(v); prev[v] = u; nxt.append(v)
                    todo = nxt
                return None
            best = None
            for pa, pb in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
                p1, p2 = path(xs[pa[0]][1], xs[pa[1]][1]), path(xs[pb[0]][1], xs[pb[1]][1])
                if p1 and p2 and not set(p1) & set(p2):
                    cost = len(p1) + len(p2)
                    if best is None or cost < best[0]:
                        best = (cost, (pa, p1), (pb, p2))
            if best is not None:
                def grow(pth, other):
                    seen, todo = set(pth), list(pth)
                    while todo:
                        u = todo.pop()
                        for nb in rw.GetAtomWithIdx(idx[u]).GetNeighbors():
                            v = keep[nb.GetIdx()]
                            if v in inner and v not in seen and v not in other and frozenset((u, v)) not in cut:
                                seen.add(v); todo.append(v)
                    return seen
                (_, (pa, p1), (pb, p2)) = best
                def dist(src):  # steps from a path inside the region, not across marks
                    d, todo = {u: 0 for u in src}, list(src)
                    while todo:
                        nxt = []
                        for u in todo:
                            for nb in rw.GetAtomWithIdx(idx[u]).GetNeighbors():
                                v = keep[nb.GetIdx()]
                                if v in inner and v not in d and frozenset((u, v)) not in cut:
                                    d[v] = d[u] + 1; nxt.append(v)
                        todo = nxt
                    return d
                d1, d2 = dist(p1), dist(p2)
                big = 10 ** 6
                # an atom goes with the nearer chain; the atom(s) halfway along the bridge stay outside both units
                a1 = {u for u in inner if d1.get(u, big) < d2.get(u, big)}
                a2 = {u for u in inner if d2.get(u, big) < d1.get(u, big)}
                if a1 and a2:
                    tight = True
                    merged = [[a1, {xs[pa[0]][2], xs[pa[1]][2]}, None], [a2, {xs[pb[0]][2], xs[pb[1]][2]}, None]]
    units, from_aug = [], []
    for inner, own, _ in merged:
        atoms = set(inner) if tight else reach(sorted(inner), own)
        if len(atoms) < len(keep):  # a "unit" that is the whole drawing is not a repeat unit
            units.append((atoms, own))
            from_aug.append(frozenset(inner) in augmented)
    # only when the plain pairing gives more units than there are count marks (the sign of a mark shared by two
    # adjacent brackets read as two cumulative brackets) is the drawing read again with shared marks
    # narrow trigger: also fewer bracket marks than two per count token, i.e. a mark is shared
    n_marks = sum(1 for t in symbols if t == BRACKET)
    if SHARED_MARKS and not paired and not _shared and coords is not None and counts and len(units) > len(counts)             and any(len(own) == 1 for own in groups.values()) and (not SHARED_NARROW or n_marks < 2 * len(counts)):
        return to_cxsmiles(*_args, _shared=True)
    # each count goes to the unit of the nearest bracket (by position); without positions, only when
    # there is one unit and one count
    labels = {}
    if counts and units:
        if coords is not None:
            # closest (count, bracket) pairs first, each count and each unit used once (two (CH2)7
            # side chains, a count went to the wrong one when counts were taken in token order)
            pairs = []
            for c in counts:
                for x in crossing:
                    k = next((u for u, (_, own) in enumerate(units) if crossing[x][1] in own), None)
                    if k is not None:
                        pairs.append(((coords[x][0] - coords[c][0]) ** 2 + (coords[x][1] - coords[c][1]) ** 2, c, k))
            used = set()
            for _, c, k in sorted(pairs):
                if c not in used and k not in labels:
                    labels[k] = symbols[c][2:-1]
                    used.add(c)
            # a spacer ((CH2)k, one or two atoms) takes the small number when a bigger unit got it instead
            small = lambda t: t.isdigit() and 2 <= int(t) <= 30
            for k, (atoms, _) in enumerate(units):
                if len(atoms) <= 2 and k in labels and not small(labels[k]):
                    other = next((j for j, t in labels.items() if j != k and small(t) and len(units[j][0]) > 2), None)
                    if other is not None:
                        labels[k], labels[other] = labels[other], labels[k]
        elif len(units) == 1 and len(counts) == 1:
            labels[0] = symbols[counts[0]][2:-1]
    # more units than count marks: a unit that exists only through a shared mark and got no count is a stray
    # (a bracket mark read on both of its sides); it is dropped
    if _shared and coords is not None and counts and len(units) > len(counts):
        drop = [k for k in range(len(units)) if from_aug[k] and k not in labels]
        if drop:
            keep_k = [k for k in range(len(units)) if k not in drop]
            units = [units[k] for k in keep_k]
            labels = {keep_k.index(k): t for k, t in labels.items() if k in keep_k}
    # a lone counter-ion (Cl-, Br-, Na+ ...) goes with the unit that holds the opposite charge, as it is
    # drawn inside that unit's brackets in a polyelectrolyte
    charge = lambda i: rw.GetAtomWithIdx(idx[i]).GetFormalCharge()
    for i in keep:
        if rw.GetAtomWithIdx(idx[i]).GetDegree() == 0 and charge(i) and not any(i in a for a, _ in units):
            home = [a for a, _ in units if any(charge(j) * charge(i) < 0 for j in a)]
            if len(home) == 1:
                home[0].add(i)

    # abbreviations with one bond (OCH3, C8H17, Boc ...) written out, so units and end groups are real atoms
    from polymer_eval.polymer import SUPERATOMS, _PLAIN, center_smiles
    full = Chem.RWMol(rw)
    expand = {}
    # SO3 / CO2 written without a charge next to a lone Na+, K+ ... is the anion of that salt
    cation = any(a.GetFormalCharge() > 0 and a.GetDegree() == 0 for a in full.GetAtoms())
    salt = {"SO3": "S(=O)(=O)[O-]" if cation else "S(=O)(=O)O", "CO2": "C(=O)[O-]" if cation else "C(=O)O",
            "COO": "C(=O)[O-]" if cation else "C(=O)O", "SO3-": "S(=O)(=O)[O-]", "COO-": "C(=O)[O-]", "CO2-": "C(=O)[O-]"}
    # a salt with a generic cation written in the label (SO3A, SO3M, COOM, CO2X): the cation as an R group
    for acid, smi in (("SO3", "S(=O)(=O)O[1*]"), ("COO", "C(=O)O[1*]"), ("CO2", "C(=O)O[1*]"), ("PO3", "P(=O)(O[1*])O[1*]")):
        for cat in ("A", "M", "X", "R", "Y", "Q", "Kat", "Cat"):
            salt[acid + cat] = salt[acid + "-" + cat] = smi
    for i in keep:
        a = full.GetAtomWithIdx(idx[i])
        lab = _PLAIN.sub("", a.GetProp("atomLabel")) if a.GetAtomicNum() == 0 and a.HasProp("atomLabel") else None
        if (lab in SUPERATOMS or lab in salt) and not a.GetIsotope() and a.GetDegree() == 1:
            frag = Chem.MolFromSmiles(salt.get(lab) or SUPERATOMS[lab])
            off = full.GetNumAtoms()
            full.InsertMol(frag)
            nb = a.GetNeighbors()[0].GetIdx()
            bt = full.GetBondBetweenAtoms(idx[i], nb).GetBondType()
            full.AddBond(nb, off, Chem.BondType.SINGLE if bt == Chem.BondType.AROMATIC else bt)
            expand[i] = list(range(off, off + frag.GetNumAtoms()))
        elif lab and a.GetAtomicNum() == 0 and not a.GetIsotope() and a.GetDegree() >= 1 and center_smiles(lab):
            # CF2, CF, CHF ... written on a chain carbon: the carbon keeps every bond
            frag = Chem.MolFromSmiles(center_smiles(lab))
            off = full.GetNumAtoms()
            full.InsertMol(frag)
            for n in a.GetNeighbors():
                bt = full.GetBondBetweenAtoms(idx[i], n.GetIdx()).GetBondType()
                full.AddBond(n.GetIdx(), off, Chem.BondType.SINGLE if bt == Chem.BondType.AROMATIC else bt)
            expand[i] = list(range(off, off + frag.GetNumAtoms()))
        elif lab and a.GetAtomicNum() == 0 and not a.GetIsotope() and a.GetDegree() in (1, 2) and _linker(lab):
            smi, head, tail = _linker(lab)
            frag = Chem.MolFromSmiles(smi)
            off = full.GetNumAtoms()
            full.InsertMol(frag)
            nbs = [n.GetIdx() for n in a.GetNeighbors()]
            if coords is not None and len(nbs) == 2:  # left neighbour to the head
                x = {idx[j]: coords[j][0] for j in keep}
                nbs.sort(key=lambda k: x.get(k, 0.0))
            for nb, end in zip(nbs, (head, tail)):
                bt = full.GetBondBetweenAtoms(idx[i], nb).GetBondType()
                full.AddBond(nb, off + end, Chem.BondType.SINGLE if bt == Chem.BondType.AROMATIC else bt)
            expand[i] = list(range(off, off + frag.GetNumAtoms()))
        elif TEXT_GROUPS and lab and a.GetAtomicNum() == 0 and not a.GetIsotope() and a.GetDegree() == 1                 and (frag := _condensed(lab)) is not None:
            # trial: any other one-bond text group (C8F17, COOCH2CH3 ...) through
            # MolScribe's condensed-formula parser, its first atom bonded where the label was
            off = full.GetNumAtoms()
            full.InsertMol(frag)
            nb = a.GetNeighbors()[0].GetIdx()
            bt = full.GetBondBetweenAtoms(idx[i], nb).GetBondType()
            full.AddBond(nb, off, Chem.BondType.SINGLE if bt == Chem.BondType.AROMATIC else bt)
            expand[i] = list(range(off, off + frag.GetNumAtoms()))
    if CLOSED_RING:
        # the closing line: two bare '*' bonded to each other, each also bonded to one atom of the same unit across that
        # unit's own brackets -> bond those two atoms and drop both stars (their crossing bonds go with them)
        bare = lambda j: symbols[j] == "*" and j not in expand
        for k_unit, (atoms, own) in enumerate(units):
            ends = []
            for bond in own:
                u, v = tuple(bond)
                s_, a_ = (u, v) if bare(u) else (v, u) if bare(v) else (None, None)
                if s_ is not None and a_ in atoms:
                    ends.append((s_, a_))
            if len(ends) != 2:
                continue
            (s1, a1), (s2, a2) = ends
            if (CLOSED_RUN and a1 != a2 and a1 not in expand and a2 not in expand and len(own) == 2
                    and full.GetBondBetweenAtoms(idx[a1], idx[a2]) is None
                    and not (s1 != s2 and full.GetBondBetweenAtoms(idx[s1], idx[s2]) is not None)):
                # the star run joining s1 and s2 (s1 itself when s1 == s2): bare '*' atoms only, reached through '*'-'*' bonds
                run, todo = set(), [s1]
                while todo:
                    x = todo.pop()
                    if x in run:
                        continue
                    run.add(x)
                    todo += [y for y in idx if y not in run and bare(y) and full.GetBondBetweenAtoms(idx[x], idx[y]) is not None]
                outside = {nb.GetIdx() for x in run for nb in full.GetAtomWithIdx(idx[x]).GetNeighbors()} - {idx[x] for x in run}
                if s2 in run and outside == {idx[a1], idx[a2]} and set(idx) <= set(atoms) | run:
                    full.AddBond(idx[a1], idx[a2], Chem.BondType.SINGLE)
                    for x in run:
                        expand[x] = []
                    continue
            if s1 == s2 or a1 == a2 or a1 in expand or a2 in expand:
                continue
            if full.GetBondBetweenAtoms(idx[s1], idx[s2]) is None or full.GetBondBetweenAtoms(idx[a1], idx[a2]) is not None:
                continue
            if full.GetAtomWithIdx(idx[s1]).GetDegree() != 2 or full.GetAtomWithIdx(idx[s2]).GetDegree() != 2:
                continue
            full.AddBond(idx[a1], idx[a2], Chem.BondType.SINGLE)
            expand[s1], expand[s2] = [], []  # dropped like an expanded label, with no atoms in its place
    gone = sorted(idx[i] for i in expand)
    for k in reversed(gone):
        full.RemoveAtom(k)
    shift = lambda k: k - sum(1 for g in gone if g < k)
    mol = full.GetMol()
    mol.UpdatePropertyCache(strict=False)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    final = lambda i: [shift(k) for k in expand[i]] if i in expand else [shift(idx[i])]
    for k_unit, (atoms, own) in enumerate(units):
        sg = Chem.CreateMolSubstanceGroup(mol, "SRU")
        for a in sorted({k for i in atoms for k in final(i)}):
            sg.AddAtomWithIdx(a)
        for bond in own:
            u, v = tuple(bond)
            b = next((mol.GetBondBetweenAtoms(p, q) for p in final(u) for q in final(v)
                      if mol.GetBondBetweenAtoms(p, q) is not None), None)
            if b is not None:
                sg.AddBondWithIdx(b.GetIdx())
        sg.SetProp("CONNECT", "ht")
        sg.SetProp("LABEL", labels.get(k_unit, "n"))
    if words and len(units) > 1:  # one COP group over the top-level units
        top = [a for a, _ in units if not any(a < b for b, _ in units)]
        cop = Chem.CreateMolSubstanceGroup(mol, "COP")
        for a in sorted({k for atoms in top for i in atoms for k in final(i)}):
            cop.AddAtomWithIdx(a)
        cop.SetProp("SUBTYPE", "ALT" if "alt" in words else "RAN")
    from polymer_eval.polymer import side_chain_ends
    mol = side_chain_ends(mol)  # the rule: a free line after a side-chain bracket is CH3
    return Chem.MolToCXSmiles(mol, Chem.SmilesWriteParams(), CX)
