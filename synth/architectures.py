"""More polymer architectures for the generator.

Each builder returns (mol, architecture, meta, subscripts) like generate.linear/star/graft. The
architecture is the class name; meta["subtype"] says which kind:

  star                     miktoarm (A2B, A2B2, ABC arms), block-arm star ([A]n-[B]m on every arm)
  graft_comb               H-shaped (a bridge chain with two arms at each end), mixed brush
                           (two backbone units, each with its own side chain)
  dendritic_hyperbranched  dendrimer (generation 1-3, drawn in full, no brackets),
                           hyperbranched (one AB2 unit in brackets, three chain ends)
  network                  crosslinked: a linear unit plus a crosslinker with four chain ends
"""
from __future__ import annotations

from synth.library import (BRANCH_UNITS, CROSSLINKERS, DENDRIMER_CORES, DENDRON_ENDS, END_GROUPS, SRUS,
                           STAR_CORES, SUBSCRIPTS, VINYL_UNITS, pick_unit)


def _g():
    from synth import generate as G  # imported late: generate imports this module
    return G


def _two_ended(u):
    return "." not in SRUS[u]


def _build(b):
    try:
        return b.build()
    except ValueError:  # an implausible joint
        return None


def miktoarm(rng, smiles_of=None):
    """A core with arms of two or three different polymers (A2B, A2B2, ABC, AB3)."""
    G = _g()
    smiles_of = smiles_of or SRUS
    core = rng.choice(["trimethylolpropane_3", "glycerol_3", "pentaerythritol_4", "benzene_135_3"])
    k = STAR_CORES[core].count("[*:")
    kinds = rng.choice([2, 2, 3]) if k >= 3 else 2
    units = []
    while len(units) < kinds:
        u = pick_unit(rng, salts=False)
        if u not in units and _two_ended(u):
            units.append(u)
    arms = [units[i % kinds] for i in range(k)]
    rng.shuffle(arms)
    letters = rng.sample(["n", "m", "x", "y", "p", "q"], kinds)
    sub = {u: s for u, s in zip(units, letters)}
    end_name, end = G.pick_end(rng, p_none=0.3)
    for flips in G.orientations(rng, kinds):
        flip = dict(zip(units, flips))
        b = G.Builder()
        links = {i + 1: b.link() for i in range(k)}
        b.add(STAR_CORES[core], "core", links)
        for i, u in enumerate(arms):
            out = b.link() if end else None
            b.add(G.flipped(smiles_of[u]) if flip[u] else smiles_of[u], f"u{i}", {1: links[i + 1], 2: out})
            if end:
                b.add(end, f"e{i}", {1: out})
        m = _build(b)
        if m is None:
            continue
        for i, u in enumerate(arms):
            G.add_sgroup(m, "SRU", {f"u{i}"}, sub[u])
        return m, "star", dict(subtype="miktoarm", core=core, arms=arms, end=end_name), letters
    raise ValueError("no plausible miktoarm star")


def star_block(rng, smiles_of=None):
    """A star whose every arm is a diblock [A]n-[B]m."""
    G = _g()
    smiles_of = smiles_of or SRUS
    core = rng.choice(["trimethylolpropane_3", "glycerol_3", "pentaerythritol_4", "benzene_135_3"])
    k = STAR_CORES[core].count("[*:")
    a = pick_unit(rng, salts=False)
    bu = pick_unit(rng, salts=False)
    if a == bu or not (_two_ended(a) and _two_ended(bu)):
        raise ValueError("pick again")
    sa, sb = rng.sample(["n", "m", "x", "y", "p"], 2)
    end_name, end = G.pick_end(rng, p_none=0.3)
    for fa, fb in G.orientations(rng, 2):
        b = G.Builder()
        links = {i + 1: b.link() for i in range(k)}
        b.add(STAR_CORES[core], "core", links)
        for i in range(k):
            mid = b.link()
            out = b.link() if end else None
            b.add(G.flipped(smiles_of[a]) if fa else smiles_of[a], f"a{i}", {1: links[i + 1], 2: mid})
            b.add(G.flipped(smiles_of[bu]) if fb else smiles_of[bu], f"b{i}", {1: mid, 2: out})
            if end:
                b.add(end, f"e{i}", {1: out})
        m = _build(b)
        if m is None:
            continue
        for i in range(k):
            G.add_sgroup(m, "SRU", {f"a{i}"}, sa)
            G.add_sgroup(m, "SRU", {f"b{i}"}, sb)
        return m, "star", dict(subtype="block_arms", core=core, units=[a, bu], end=end_name), [sa, sb]
    raise ValueError("no plausible block-arm star")


def h_shaped(rng, smiles_of=None):
    """H shape: a bridge chain [A]n between two trivalent junctions, two arms [B]m at each end."""
    G = _g()
    smiles_of = smiles_of or SRUS
    core = rng.choice(["trimethylolpropane_3", "glycerol_3"])
    a = pick_unit(rng, salts=False)
    bu = pick_unit(rng, salts=False)
    if not (_two_ended(a) and _two_ended(bu)):
        raise ValueError("pick again")
    sa, sb = ("n", "m") if a != bu else ("n", "n")
    end_name, end = G.pick_end(rng, p_none=0.3)
    for fa, fb in G.orientations(rng, 2):
        b = G.Builder()
        l1, l2, bridge_out = b.link(), b.link(), b.link()
        j1 = {1: l1, 2: b.link(), 3: b.link()}
        j2 = {1: bridge_out, 2: b.link(), 3: b.link()}
        b.add(STAR_CORES[core], "j1", j1)
        b.add(STAR_CORES[core], "j2", j2)
        b.add(G.flipped(smiles_of[a]) if fa else smiles_of[a], "bridge", {1: l1, 2: bridge_out})
        arm = 0
        for jl in (j1[2], j1[3], j2[2], j2[3]):
            out = b.link() if end else None
            b.add(G.flipped(smiles_of[bu]) if fb else smiles_of[bu], f"arm{arm}", {1: jl, 2: out})
            if end:
                b.add(end, f"e{arm}", {1: out})
            arm += 1
        m = _build(b)
        if m is None:
            continue
        G.add_sgroup(m, "SRU", {"bridge"}, sa)
        for i in range(4):
            G.add_sgroup(m, "SRU", {f"arm{i}"}, sb)
        return m, "graft_comb", dict(subtype="H_shaped", units=[a, bu], core=core, end=end_name), [sa, sb]
    raise ValueError("no plausible H-shaped polymer")


def mixed_brush(rng, smiles_of=None):
    """Two backbone units, each carrying its own side chain: -[bb1(-[A]p-end)]n-[bb2(-[B]q-end)]m-."""
    G = _g()
    from synth.library import GRAFT_BACKBONES
    smiles_of = smiles_of or SRUS
    bb1, bb2 = rng.sample(list(GRAFT_BACKBONES), 2)
    from synth.library import LINEAR_ONLY
    s1, s2 = rng.sample([u for u in SRUS if _two_ended(u) and u not in LINEAR_ONLY], 2)
    e1n, e1 = rng.choice(list(END_GROUPS.items()))
    e2n, e2 = rng.choice(list(END_GROUPS.items()))
    subs = rng.sample(["n", "m", "x", "y", "p", "q"], 4)
    for f1, f2 in G.orientations(rng, 2):
        b = G.Builder()
        mid, g1, g2, t1, t2 = b.link(), b.link(), b.link(), b.link(), b.link()
        b.add(GRAFT_BACKBONES[bb1], "bb1", {1: None, 2: mid, 3: g1})
        b.add(GRAFT_BACKBONES[bb2], "bb2", {1: mid, 2: None, 3: g2})
        b.add(G.flipped(smiles_of[s1]) if f1 else smiles_of[s1], "s1", {1: g1, 2: t1})
        b.add(G.flipped(smiles_of[s2]) if f2 else smiles_of[s2], "s2", {1: g2, 2: t2})
        b.add(e1, "e1", {1: t1})
        b.add(e2, "e2", {1: t2})
        m = _build(b)
        if m is None:
            continue
        G.add_sgroup(m, "SRU", {"bb1", "s1", "e1"}, subs[0])
        G.add_sgroup(m, "SRU", {"s1"}, subs[1])
        G.add_sgroup(m, "SRU", {"bb2", "s2", "e2"}, subs[2])
        G.add_sgroup(m, "SRU", {"s2"}, subs[3])
        return m, "graft_comb", dict(subtype="mixed_brush", backbones=[bb1, bb2], sides=[s1, s2]), subs
    raise ValueError("no plausible mixed brush")


def dendrimer(rng, smiles_of=None):
    """A dendrimer of generation 1-3 drawn in full (no brackets): core, AB2 units, terminal groups."""
    G = _g()
    unit = rng.choice(list(BRANCH_UNITS))
    core = rng.choice(DENDRIMER_CORES[unit])
    k = STAR_CORES[core].count("[*:")
    gen = rng.choice([1, 1, 2, 2]) if k <= 3 else rng.choice([1, 1, 2])
    end_name = rng.choice(["H", "H", "H", "Ac", "Bn"]) if unit != "PAMAM" else "H"
    b = G.Builder()
    frontier = [b.link() for _ in range(k)]
    b.add(STAR_CORES[core], "core", {i + 1: l for i, l in enumerate(frontier)})
    for g in range(gen):
        nxt = []
        for n, l in enumerate(frontier):
            o1, o2 = b.link(), b.link()
            b.add(BRANCH_UNITS[unit], f"g{g}_{n}", {1: l, 2: o1, 3: o2})
            nxt += [o1, o2]
        frontier = nxt
    for n, l in enumerate(frontier):
        b.add(DENDRON_ENDS[end_name], f"t{n}", {1: l})
    m = _build(b)
    if m is None or m.GetNumHeavyAtoms() > 160:
        raise ValueError("implausible or too large to draw")
    from rdkit import Chem
    m = Chem.RemoveHs(m)  # terminal H as NH2 / OH, not drawn as separate H atoms (no brackets to close)
    return m, "dendritic_hyperbranched", dict(subtype="dendrimer", unit=unit, core=core, generation=gen,
                                               end=end_name), []


def hyperbranched(rng, smiles_of=None):
    """Hyperbranched polymer drawn as one AB2 unit in brackets with three chain ends; sometimes
    with a focal (core) group on the head."""
    G = _g()
    unit = rng.choice(list(BRANCH_UNITS))
    b = G.Builder()
    head = None
    if rng.random() < 0.35:
        core = rng.choice(["trimethylolpropane_3"]) if unit != "PAMAM" else "NH3_3"
        head = b.link()
        b.add(STAR_CORES[core].replace("[*:2]", "[H]").replace("[*:3]", "[H]") if core != "NH3_3"
              else "N([*:1])([H])[H]", "core", {1: head})
    b.add(BRANCH_UNITS[unit], "u0", {1: head, 2: None, 3: None})
    m = _build(b)
    if m is None:
        raise ValueError("implausible hyperbranched unit")
    sub = rng.choice(["n", "n", "x", "m"])
    G.add_sgroup(m, "SRU", {"u0"}, sub)
    return m, "dendritic_hyperbranched", dict(subtype="hyperbranched", unit=unit), [sub]


def network(rng, smiles_of=None):
    """Crosslinked network: a vinyl unit [A]x joined to a crosslinker unit [X]y with four chain ends."""
    G = _g()
    smiles_of = smiles_of or SRUS
    a = rng.choice(VINYL_UNITS)
    x = rng.choice(list(CROSSLINKERS))
    sa, sx = rng.sample(["x", "y", "n", "m"], 2)
    for (fa,) in G.orientations(rng, 1):
        b = G.Builder()
        l = b.link()
        b.add(G.flipped(smiles_of[a]) if fa else smiles_of[a], "a", {1: None, 2: l})
        b.add(CROSSLINKERS[x], "x", {1: l, 2: None, 3: None, 4: None})
        m = _build(b)
        if m is None:
            continue
        G.add_sgroup(m, "SRU", {"a"}, sa)
        G.add_sgroup(m, "SRU", {"x"}, sx)
        return m, "network", dict(subtype="crosslinked", unit=a, crosslinker=x), [sa, sx]
    raise ValueError("no plausible network")


BUILDERS = {
    "star": [miktoarm, star_block],
    "graft_comb": [h_shaped, mixed_brush],
    "dendritic_hyperbranched": [dendrimer, dendrimer, hyperbranched],
    "network": [network],
}
