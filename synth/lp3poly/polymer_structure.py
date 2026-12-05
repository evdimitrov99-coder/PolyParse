"""Chain model of a PolymerSpec (ported unchanged in logic from LPG lab_protocols/polymer/structure.py): parsed parts, topology, the drawn chain and the model molecule.

Parts
-----
Every part SMILES is parsed with RDKit as written; atom indices, including the '*' atoms, are parse
order. A '*' takes one valence and stands for the bond to the next part. Rules (``spec_problems``):
unique names; '*' count by kind (an isotope-labelled dummy [k*] is an abbreviated residue drawn as a
label, PolymerPart.residues, not an attachment point) (alpha/omega/side_end 1; unit, linker, closure 2; a branch unit 3;
a core 2 or more); every '*' on exactly one single bond; at least one backbone unit; ``count`` only on
units; ``includes_unit`` only on alpha/omega/linker/closure and naming a unit; at most one core, and
no alpha end or closure beside a core; a valid sequence and valid side chains (below).

Topology (as the NMR analyzer ``chain_items``)
---------------------------------------------
Items are ``(part, copy)``; bonds join a part's tail ('*' 1 of a unit or linker, the only '*' of an
alpha end) to the head ('*' 0) of the next. Linear: alpha, backbone, omega. Core: the core and f arms,
core '*' k bonded to the head of arm k, each arm the backbone and its omega end. Ring: the closure,
the backbone, and the tail of the last item bonded back to the closure's second '*'. A side chain of a
brush hangs on the third '*' of its branch unit: its side units in order, then its side end. The
backbone is ``sequence`` (blocks and linker names, alpha to omega) or, without one, one block of every
backbone unit in spec order. Every block, unit and side chain is drawn ONCE (one copy of every unit).

Model molecule
--------------
The chain with one copy of every unit and the end groups as written is a finite molecule: the model on
which reaction templates are proven (``model``). Its canonical SMILES orders its atoms; ``model.keys``
names the part atom of every canonical atom index, so a proven reaction centre can be drawn on the
chain. A missing end is capped with H in the model and drawn as an open bond.

Drawn chain
-----------
``build_chain(collapse=True)`` shows an ``includes_unit`` end by its remainder only (N3, Br, OMs): its
terminal unit is counted inside the bracket of the neighbouring copy of that unit (``drawn_key``).
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from rdkit import Chem, rdBase

from synth.lp3poly.polymer_spec import PolymerBlock, PolymerSpec
from synth.lp3poly._shim import Refusal

STAR_COUNT = {'alpha': 1, 'omega': 1, 'unit': 2, 'linker': 2, 'closure': 2, 'side_end': 1}
BLOCK_SYMBOLS = 'nmpqrs'  # a unit alone in its block, and side units
STATISTICAL_SYMBOLS = 'xyzuvw'  # units of a block of two or more units
_ITEM, _PART_ATOM, _TMP = 'lp3_item', 'lp3_part_atom', 'lp3_tmp'


class PolymerSpecError(Refusal):
    """The spec cannot be built; ``problems`` lists every reason."""
    code = 'POLYMER_SPEC_INVALID'

    def __init__(self, problems):
        self.problems = tuple(problems)
        super().__init__('POLYMER_SPEC_INVALID', '; '.join(self.problems), extra={'problems': list(self.problems)})


@dataclass(frozen=True)
class ParsedPart:
    name: str
    kind: str
    smiles: str
    mol: Chem.Mol
    stars: tuple[int, ...]  # '*' atom indices, ascending (head first)
    count: str | None
    includes_unit: str | None


def _parse(smiles):
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(smiles)


def side_units(spec: PolymerSpec) -> set[str]:
    return {u for sc in spec.side_chains for u in sc.units}


def chain_backbone(spec: PolymerSpec) -> list[PolymerBlock | str]:
    """The chain between its ends in order: blocks and linker names (one block of every backbone unit
    in spec order without a sequence)."""
    if spec.sequence is None:
        side = side_units(spec)
        units = tuple(p.name for p in spec.parts if p.kind == 'unit' and p.name not in side)
        return [PolymerBlock(name='main', units=units)] if units else []
    return list(spec.sequence)


def parse_parts(spec: PolymerSpec) -> tuple[dict[str, ParsedPart], list[str]]:
    """Parts that parse cleanly, and a message for every problem of the spec."""
    problems, parsed, seen = [], {}, set()
    branches = {sc.on for sc in spec.side_chains}
    for part in spec.parts:
        if part.name in seen:
            problems.append(f"part name '{part.name}' is used more than once")
            continue
        seen.add(part.name)
        mol = _parse(part.smiles)
        if mol is None:
            problems.append(f"part '{part.name}': cannot parse SMILES '{part.smiles}'")
            continue
        stars = tuple(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0 and not a.GetIsotope())
        want = 3 if part.kind == 'unit' and part.name in branches else STAR_COUNT.get(part.kind)
        if part.kind == 'core' and len(stars) < 2:
            problems.append(f"part '{part.name}' (core) has {len(stars)} '*'; a core needs 2 or more (one per arm)")
            continue
        if want is not None and len(stars) != want:
            hint = ' (a unit with 3 needs a side chain on it)' if part.kind == 'unit' and len(stars) == 3 else ''
            problems.append(f"part '{part.name}' ({part.kind}) has {len(stars)} '*'; it needs exactly {want}{hint}")
            continue
        if any(mol.GetAtomWithIdx(i).GetDegree() != 1
               or mol.GetAtomWithIdx(i).GetBonds()[0].GetBondType() != Chem.BondType.SINGLE for i in stars):
            problems.append(f"part '{part.name}': every '*' needs exactly one single bond")
            continue
        if any(a.HasQuery() for a in mol.GetAtoms()):
            problems.append(f"part '{part.name}': query atoms are not allowed")
            continue
        residues = {str(a.GetIsotope()) for a in mol.GetAtoms() if a.GetAtomicNum() == 0 and a.GetIsotope()}
        if set(part.residues) - residues:
            problems.append(f"part '{part.name}': residues {sorted(set(part.residues) - residues)} have no [k*] atom")
        parsed[part.name] = ParsedPart(part.name, part.kind, part.smiles, mol, stars, part.count, part.includes_unit)
    kinds = {p.name: p.kind for p in spec.parts}
    for part in spec.parts:
        if part.count is not None and part.kind != 'unit':
            problems.append(f"part '{part.name}' ({part.kind}): count is allowed only on units")
        if part.includes_unit is not None:
            if part.kind not in ('alpha', 'omega', 'linker', 'closure'):
                problems.append(f"part '{part.name}' ({part.kind}): includes_unit is allowed only on alpha, omega, linker and closure parts")
            elif kinds.get(part.includes_unit) != 'unit':
                problems.append(f"part '{part.name}': includes_unit '{part.includes_unit}' is not a unit of the spec")
    problems += _sequence_problems(spec, kinds)
    problems += _side_chain_problems(spec, kinds)
    if not problems:
        problems += _includes_problems(spec, parsed)
    cores = [n for n, k in kinds.items() if k == 'core']
    if len(cores) > 1:
        problems.append(f"more than one core part ({', '.join(cores)})")
    if cores and any(k in ('alpha', 'closure') for k in kinds.values()):
        problems.append(f"alpha or closure parts beside the core '{cores[0]}': every arm runs from the core to an omega end")
    if not chain_backbone(spec) or not any(
            isinstance(item, PolymerBlock) for item in chain_backbone(spec)):
        problems.append('the spec has no backbone unit (kind unit, not a side unit)')
    return parsed, problems


def _includes_problems(spec, parsed):
    """An end that contains the terminal unit must be bonded to a copy of that unit, and the unit must be found
    at its '*' with the rest of the end hanging off the unit's far atom only."""
    problems = []
    backbone = chain_backbone(spec)
    if not backbone:
        return problems
    first, last = backbone[0], backbone[-1]
    first = first if isinstance(first, str) else first.units[0]
    last = last if isinstance(last, str) else last.units[-1]
    for part in parsed.values():
        if not part.includes_unit or part.kind not in ('alpha', 'omega'):
            continue
        neighbour = first if part.kind == 'alpha' else last
        if neighbour != part.includes_unit:
            problems.append(f"part '{part.name}' ({part.kind}): includes_unit '{part.includes_unit}' but the chain next to it is "
                            f"'{neighbour}' (put that unit {'first' if part.kind == 'alpha' else 'last'} in its block)")
        elif part.includes_unit in parsed and unit_match(part, parsed[part.includes_unit]) is None:
            problems.append(f"part '{part.name}': includes_unit '{part.includes_unit}' is not found at its '*' "
                            "(the rest of the end must hang off the unit's far atom)")
    return problems


def _sequence_problems(spec, kinds):
    linkers = [n for n, k in kinds.items() if k == 'linker']
    problems = []
    if spec.sequence is None:
        if linkers:
            problems.append(f"linker part(s) {', '.join(linkers)} need a sequence that places them between blocks")
        blocks = chain_backbone(spec)
    else:
        blocks = [i for i in spec.sequence if isinstance(i, PolymerBlock)]
        placed = [i for i in spec.sequence if isinstance(i, str)]
        if not blocks:
            problems.append('the sequence has no block')
        names = [b.name for b in blocks]
        for name in sorted({n for n in names if names.count(n) > 1}):
            problems.append(f"block name '{name}' is used more than once")
        for name in sorted(set(names) & set(kinds)):
            problems.append(f"block name '{name}' is also a part name")
        for name in placed:
            if kinds.get(name) != 'linker':
                problems.append(f"sequence item '{name}' is not a linker part (blocks are objects with units; the ends are implicit)")
        for name in sorted({n for n in placed if placed.count(n) > 1}):
            problems.append(f"linker '{name}' is placed more than once in the sequence")
        for name in linkers:
            if name not in placed:
                problems.append(f"linker '{name}' is not placed in the sequence")
        in_blocks = [u for b in blocks for u in b.units]
        for unit in sorted(set(in_blocks)):
            if kinds.get(unit) != 'unit':
                problems.append(f"block unit '{unit}' is not a unit part of the spec")
            elif in_blocks.count(unit) > 1:
                problems.append(f"unit '{unit}' is in more than one block (give each block its own unit part)")
        side = side_units(spec)
        for unit in sorted(set(in_blocks) & side):
            problems.append(f"side unit '{unit}' is placed in a block of the backbone")
        for unit in [n for n, k in kinds.items() if k == 'unit']:
            if unit not in in_blocks and unit not in side:
                problems.append(f"unit '{unit}' is in no block of the sequence")
    for block in blocks:
        if block.arrangement is not None and len(block.units) < 2:
            problems.append(f"block '{block.name}': an arrangement needs two or more units")
    return problems


def _side_chain_problems(spec, kinds):
    problems = []
    names = [sc.name for sc in spec.side_chains]
    for name in sorted({n for n in names if names.count(n) > 1}):
        problems.append(f"side chain name '{name}' is used more than once")
    side = [u for sc in spec.side_chains for u in sc.units]
    ons = [sc.on for sc in spec.side_chains]
    for sc in spec.side_chains:
        if kinds.get(sc.on) != 'unit':
            problems.append(f"side chain '{sc.name}': on '{sc.on}' is not a unit part")
        elif sc.on in side:
            problems.append(f"side chain '{sc.name}': its branch unit '{sc.on}' is a side unit")
        for u in sc.units:
            if kinds.get(u) != 'unit':
                problems.append(f"side chain '{sc.name}': '{u}' is not a unit part")
        if sc.end is not None and kinds.get(sc.end) != 'side_end':
            problems.append(f"side chain '{sc.name}': end '{sc.end}' is not a side_end part")
    for name in sorted({n for n in ons if ons.count(n) > 1}):
        problems.append(f"unit '{name}' carries more than one side chain")
    for name in sorted({u for u in side if side.count(u) > 1}):
        problems.append(f"side unit '{name}' is in more than one side chain")
    ends = [sc.end for sc in spec.side_chains if sc.end is not None]
    for name in [n for n, k in kinds.items() if k == 'side_end']:
        if ends.count(name) != 1:
            problems.append(f"side_end '{name}' must close exactly one side chain")
    return problems


def spec_problems(spec: PolymerSpec) -> list[str]:
    return parse_parts(spec)[1]


def parse_spec(spec: PolymerSpec) -> dict[str, ParsedPart]:
    parsed, problems = parse_parts(spec)
    if problems:
        raise PolymerSpecError(problems)
    return parsed


def unit_counts(spec: PolymerSpec) -> dict[str, str]:
    """The subscript of every unit: its declared count, else a symbol (n, m, p ... for a unit alone in
    its block and for side units in spec order; x, y, z ... for units of a block of several)."""
    single, stat, out = iter(BLOCK_SYMBOLS), iter(STATISTICAL_SYMBOLS), {}
    declared = {p.name: p.count for p in spec.parts if p.kind == 'unit'}
    order = [(b.units, len(b.units) > 1) for b in chain_backbone(spec) if isinstance(b, PolymerBlock)]
    order += [(sc.units, len(sc.units) > 1) for sc in spec.side_chains]
    for units, several in order:
        for unit in units:
            symbol = next(stat if several else single, '?')
            out[unit] = declared.get(unit) or symbol
    return out


def default_ends(spec: PolymerSpec) -> tuple[str | None, str | None]:
    """The drawn/model forms of the two ends: the first alpha (or the closure: a ring) and the first omega."""
    closure = next((p.name for p in spec.parts if p.kind == 'closure'), None)
    alpha = closure or next((p.name for p in spec.parts if p.kind == 'alpha'), None)
    omega = None if closure else next((p.name for p in spec.parts if p.kind == 'omega'), None)
    return alpha, omega


def chain_items(spec: PolymerSpec, alpha: str | None, omega: str | None):
    """(items, bonds): items (part, copy) of one molecule and the bonds between them as
    (item, star, item, star); star = position in the part's sorted '*' list."""
    counter, items = {}, []
    kinds = {p.name: p.kind for p in spec.parts}
    sides = {sc.on: sc for sc in spec.side_chains}
    branches = []

    def add(name):
        items.append((name, counter.get(name, 0)))
        counter[name] = counter.get(name, 0) + 1
        if name in sides:
            branches.append(len(items) - 1)
        return len(items) - 1

    def arm():
        out = []
        for item in chain_backbone(spec):
            out += [add(item)] if isinstance(item, str) else [add(u) for u in item.units]
        if omega is not None:
            out.append(add(omega))
        return out

    bonds = []

    def tail(item):
        return 0 if kinds.get(items[item][0]) == 'alpha' else 1

    def chain(run):
        bonds.extend((a, tail(a), b, 0) for a, b in zip(run, run[1:]))

    def hang_side_chains():
        for branch in list(branches):
            sc = sides[items[branch][0]]
            run = [add(u) for u in sc.units] + ([add(sc.end)] if sc.end is not None else [])
            bonds.append((branch, 2, run[0], 0))
            chain(run)

    if alpha is not None and kinds.get(alpha) == 'closure':
        closure, run = add(alpha), arm()
        bonds.append((closure, 0, run[0], 0))
        chain(run)
        bonds.append((run[-1], 1, closure, 1))  # the ring bond
        hang_side_chains()
        return items, bonds
    core = next((p.name for p in spec.parts if p.kind == 'core'), None)
    if core is None:
        run = ([add(alpha)] if alpha is not None else []) + arm()
        chain(run)
        hang_side_chains()
        return items, bonds
    centre = add(core)
    arms = sum(1 for a in _parse(next(p.smiles for p in spec.parts if p.kind == 'core')).GetAtoms()
               if a.GetAtomicNum() == 0 and not a.GetIsotope())
    for k in range(arms):
        run = arm()
        bonds.append((centre, k, run[0], 0))
        chain(run)
    hang_side_chains()
    return items, bonds


def unit_match(end: ParsedPart, unit: ParsedPart) -> dict[int, int] | None:
    """End atom -> unit atom for the terminal unit inside an includes_unit end: the unit's chain-side
    '*' (head for an omega end, tail otherwise) sits on the end's own '*'; the unit's other '*' maps
    onto the first atom of the remainder."""
    query = Chem.RWMol(unit.mol)
    for star in unit.stars:
        query.ReplaceAtom(star, Chem.AtomFromSmarts('*'))
    near = unit.stars[0] if end.kind == 'omega' else unit.stars[-1]
    far = unit.stars[-1] if end.kind == 'omega' else unit.stars[0]
    far_neighbour = unit.mol.GetAtomWithIdx(far).GetNeighbors()[0].GetIdx()
    for match in end.mol.GetSubstructMatches(query.GetMol(), uniquify=False, maxMatches=2000):
        if match[near] not in end.stars:
            continue
        inside = {match[u] for u in range(unit.mol.GetNumAtoms()) if u not in unit.stars}
        allowed = inside | {match[near]}
        # the terminal unit is joined to the rest of the end only by the far atom's bond to the remainder
        if all(n.GetIdx() in allowed or (e == match[far_neighbour] and n.GetIdx() == match[far])
               for e in inside for n in end.mol.GetAtomWithIdx(e).GetNeighbors()):
            return {e: u for u, e in enumerate(match)}
    return None


@dataclass
class Chain:  # spec is None for a small molecule drawn in chain style (rendering.polymer.chain_svg)
    """One molecule built from the parts. ``origin``: atom -> (item, part atom). ``links``: chain bonds
    (a, b, item_i, star_i, item_j, star_j) in atom indices. ``stubs``: atoms standing for open ends
    (drawn chain only) with the item and '*' position they replace. ``collapsed``: end item -> (unit item, {end atom: unit atom})."""
    spec: PolymerSpec
    mol: Chem.Mol
    items: list[tuple[str, int]]
    kinds: list[str]
    origin: dict[int, tuple[int, int]]
    links: list[tuple[int, int, int, int, int, int]]
    ring: tuple[int, int] | None = None
    stubs: dict[int, tuple[int, int]] = field(default_factory=dict)  # stub atom -> (item, star position)
    collapsed: dict[int, tuple[int, dict[int, int]]] = field(default_factory=dict)

    def atom(self, key):
        return self.lookup.get(key)

    @property
    def lookup(self):
        return {v: k for k, v in self.origin.items()}

    def unit_atoms(self, name=None):
        return {i for i, (item, _) in self.origin.items()
                if self.kinds[item] == 'unit' and (name is None or self.items[item][0] == name)}


def build_chain(spec: PolymerSpec, alpha: str | None = None, omega: str | None = None, *, collapse: bool,
                ends: str = 'default') -> Chain:
    """The chain as one RDKit molecule. ``collapse``: includes_unit ends as their remainder (drawing);
    open ends are kept as stub atoms when collapsing (drawn as open bonds) and capped with H otherwise."""
    parsed = parse_spec(spec)
    if ends == 'default':
        d_alpha, d_omega = default_ends(spec)
        alpha = alpha or d_alpha
        omega = omega or d_omega
    items, bonds = chain_items(spec, alpha, omega)
    kinds = [parsed[name].kind for name, _ in items]
    rw = Chem.RWMol()
    stars = []
    for k, (name, _) in enumerate(items):
        part = parsed[name]
        offset = rw.GetNumAtoms()
        piece = Chem.RWMol(part.mol)
        for atom in piece.GetAtoms():
            atom.SetIntProp(_ITEM, k)
            atom.SetIntProp(_PART_ATOM, atom.GetIdx())
        rw.InsertMol(piece)
        stars.append([offset + s for s in part.stars])

    def neighbour(star):
        return rw.GetAtomWithIdx(star).GetNeighbors()[0].GetIdx()

    links, used = [], set()
    for i, si, j, sj in bonds:
        a, b = neighbour(stars[i][si]), neighbour(stars[j][sj])
        rw.AddBond(a, b, Chem.BondType.SINGLE)
        links.append((a, b, i, si, j, sj))
        used |= {stars[i][si], stars[j][sj]}
    open_ends = {s for group in stars for s in group if s not in used}
    collapsed, drop = {}, set()
    if collapse:
        for k, (name, _) in enumerate(items):
            part = parsed[name]
            if not part.includes_unit or part.kind not in ('alpha', 'omega'):
                continue  # linkers and closures are drawn whole
            unit = parsed[part.includes_unit]
            match = unit_match(part, unit)
            if match is None:
                raise PolymerSpecError([f"part '{name}': includes_unit '{unit.name}' is not found at its '*'"])
            offset = stars[k][0] - part.stars[0]
            far = unit.stars[-1] if part.kind == 'omega' else unit.stars[0]
            inverse = {u: e for e, u in match.items()}
            remainder = inverse[far] + offset
            link = next((n for n, (_, _, i, _, j, _) in enumerate(links) if k in (i, j)), None)
            if link is None:
                raise PolymerSpecError([f"part '{name}': the end is not bonded to the chain"])
            a, b, i, si, j, sj = links[link]
            attach = b if i == k else a  # the chain atom the end was bonded to: the unit copy's end atom
            rw.AddBond(attach, remainder, Chem.BondType.SINGLE)
            links[link] = (remainder, b, i, si, j, sj) if i == k else (a, remainder, i, si, j, sj)
            collapsed[k] = (_neighbour_unit(items, bonds, k, unit.name),
                            {e: u for e, u in match.items() if u not in unit.stars})
            drop |= {e + offset for e in match if e + offset != remainder}
    if not collapse:
        for s in open_ends:  # the model caps an open end with H, also on atoms written in brackets
            atom = rw.GetAtomWithIdx(neighbour(s))
            if atom.GetNoImplicit():
                atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)
    stubs = {}
    if collapse:
        star_of = {s: (k, n) for k, group in enumerate(stars) for n, s in enumerate(group)}
        for s in open_ends:  # an open end: a stub atom on the chain (drawn as an open bond)
            atom = rw.GetAtomWithIdx(s)
            atom.SetIntProp(_PART_ATOM, -1)
            stubs[s] = star_of[s]
        remove = (used | drop)
    else:
        remove = used | open_ends | drop
    for atom in rw.GetAtoms():
        atom.SetIntProp(_TMP, atom.GetIdx())
    for index in sorted(remove, reverse=True):
        rw.RemoveAtom(index)
    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol)
    tags = {a.GetIntProp(_TMP): a.GetIdx() for a in mol.GetAtoms()}
    origin = {a.GetIdx(): (a.GetIntProp(_ITEM), a.GetIntProp(_PART_ATOM)) for a in mol.GetAtoms()
              if a.GetIntProp(_PART_ATOM) >= 0}
    links = [(tags[a], tags[b], i, si, j, sj) for a, b, i, si, j, sj in links if a in tags and b in tags]
    ring = next(((a, b) for a, b, i, si, j, sj in links if kinds[j] == 'closure' and sj == 1), None)
    chain = Chain(spec, mol, items, kinds, origin, links, ring, {tags[s]: v for s, v in stubs.items()}, collapsed)
    return chain


def _neighbour_unit(items, bonds, k, unit):
    """The item of ``unit`` bonded to end item ``k``."""
    for i, _, j, _ in bonds:
        other = j if i == k else i if j == k else None
        if other is not None and items[other][0] == unit:
            return other
    raise PolymerSpecError([f"includes_unit '{unit}': the end is not bonded to a copy of that unit"])


def drawn_key(chain: Chain, key):
    """The (item, part atom) of the drawn chain that shows model atom ``key``: atoms of the terminal unit
    inside a collapsed end are shown by the neighbouring unit copy."""
    item, atom = key
    if item in chain.collapsed:
        unit_item, match = chain.collapsed[item]
        if atom in match:
            return unit_item, match[atom]
    return key


@dataclass(frozen=True)
class Model:
    """The finite model molecule: canonical SMILES and the (item, part atom) of every canonical atom."""
    smiles: str
    keys: tuple[tuple[int, int], ...]

    def mol(self):
        return Chem.MolFromSmiles(self.smiles)


def model(spec: PolymerSpec) -> Model:
    chain = build_chain(spec, collapse=False)
    mol = Chem.RemoveHs(chain.mol)  # an H end ('[H]*') is an implicit H of the model, as in its SMILES
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    order = list(map(int, mol.GetProp('_smilesAtomOutputOrder').strip('[], \n').split(',')))
    keys = tuple((mol.GetAtomWithIdx(i).GetIntProp(_ITEM), mol.GetAtomWithIdx(i).GetIntProp(_PART_ATOM)) for i in order)
    if Chem.MolFromSmiles(smiles).GetNumAtoms() != len(keys):
        raise PolymerSpecError(['the model molecule does not round-trip through its SMILES'])
    return Model(smiles, keys)


def model_smiles(spec: PolymerSpec) -> str:
    return model(spec).smiles


def iter_units(chain: Chain) -> Iterable[tuple[int, str]]:
    return ((k, name) for k, (name, _) in enumerate(chain.items) if chain.kinds[k] == 'unit')
