"""Architecture on two axes: topology x (homopolymer | copolymer).
  topology: polymer.architecture_of without its statistical / alternating steps; homopolymer and block -> linear; cyclic,
            graft, star, network and branched as before (built from architecture_of's own source at import, so it follows
            the scorer).
  sequence: homo or copolymer (block, statistical and alternating are merged).
Gold axes: the topology from the labeled architecture; the sequence from the label's sequence field, else from a block /
statistical label, else from the structure. With by_structure (the reward): both axes from the gold structure."""
import hashlib
import inspect, re, textwrap
from . import polymer as P

_src = textwrap.dedent(inspect.getsource(P.architecture_of))
_src = _src.replace("def architecture_of(", "def _topology_of(")
# drop the random/alternating steps (R1 composition, outer bracket, COP type)
a = _src.index("    if full:  # R1")
b = _src.index("    # a bracket with one bond out and a number of 3 or more")
_src = _src[:a] + _src[b:]
_src = _src.replace('''    if same_top:
        return "star" if len(top) >= 3 else "homopolymer"
    return "block"''', '''    if same_top and len(top) >= 3:
        return "star"
    return "linear"''')
_ns = dict(vars(P))
exec(compile(_src, "<topology_of>", "exec"), _ns)
_topology_of = _ns["_topology_of"]
TOPO = {"cyclic": "cyclic", "graft_comb": "graft", "star": "star", "network": "network", "dendritic_hyperbranched": "branched",
        "linear": "linear", "homopolymer": "linear", "block": "linear", "random_alternating": "linear"}


def sequence_of(p):
    if not p.ok or not p.srus:
        return None
    if p.copolymer_type == "alt":
        return "alternating"
    if p.copolymer_type in ("ran", "stat"):
        return "random"
    n = len(p.srus)
    full = len(p.sru_labels) == n and len(p.sru_pendant) == n
    sets = p.sru_atoms if len(p.sru_atoms) == n else [frozenset([-1 - i]) for i in range(n)]
    inside = lambda i, j: sets[i] < sets[j]
    keep = [i for i in range(n) if not (full and p.sru_methylene[i] and len(sets[i]) == 1 and any(inside(i, j) for j in range(n)))]
    if full:
        comp = {keep[k] for k in P._composition([p.sru_labels[i] for i in keep])}
        if comp and len(comp) >= 2:
            return "random"
        for w in keep:
            kids = [i for i in keep if inside(i, w) and not p.sru_pendant[i]]
            if len(kids) >= 2 and not all(P.same_sru(p.srus[kids[0]], p.srus[k]) for k in kids[1:]):
                return "random"
    # units of the backbone level: top-level brackets plus nested ones on the backbone (not pendant side chains)
    main = [i for i in keep if not (full and p.sru_pendant[i])]
    if len(main) >= 2 and not all(P.same_sru(p.srus[main[0]], p.srus[x]) for x in main[1:]):
        return "block"
    return "homo"


def arch2_of(p):
    if not p.ok or not p.srus:
        return None, None
    t = _topology_of(p)
    return (TOPO.get(t, t) if t else None), sequence_of(p)


SEQ_FIELD = {"blk": "block", "ran": "random", "stat": "random", "alt": "alternating"}


def gold_axes(tag, p, seq_field=""):
    topo = TOPO.get(tag, tag) if tag else None
    sf = SEQ_FIELD.get((seq_field or "").strip().lower())
    if sf:
        seq = {sf}
    elif tag == "block":
        seq = {"block"}
    elif tag == "random_alternating":
        seq = {"random", "alternating"}
    else:
        s = sequence_of(p)
        seq = {s} if s else set()
    return topo, seq


_M = lambda x: "copolymer" if x in ("block", "random", "alternating") else x   # Variant B


def match(gold_topo, gold_seq, pred):
    t, s = pred
    s, gold_seq = _M(s), {_M(x) for x in gold_seq}
    return dict(topology=(t == gold_topo) if gold_topo else None, sequence=(s in gold_seq) if gold_seq else None)


SCORER_SHA1 = hashlib.sha1(open(P.__file__, "rb").read()).hexdigest()


def arch_ok(gold_cx, pred_cx, tag="", seq_field="", by_structure=False):
    """architecture level under ARCH_2AXIS: topology and homo/copolymer of the reading vs the gold's axes (from the tag,
    or from the gold structure when by_structure). None when the gold has no axes."""
    pg = P.read(gold_cx)
    if by_structure:
        gt, gs = arch2_of(pg)
        gs = {gs} if gs else set()
    else:
        gt, gs = gold_axes(tag, pg, seq_field)
    if not gt and not gs:
        return None
    try:
        pp = P.read(pred_cx) if pred_cx else None
        pa = arch2_of(pp) if pp is not None else (None, None)
    except Exception:
        pa = (None, None)
    m = match(gt, gs, pa)
    return all(v is not False for v in m.values())


def apply(s, ok):
    """replace the architecture level by ok and recompute polymer_full (sru, end_groups, architecture each where defined)"""
    if ok is None or s.get("polymer_full") is None:
        return s
    s = dict(s, architecture=ok)
    s["polymer_full"] = all(s.get(k) is not False for k in ("sru", "end_groups", "architecture")) and bool(s.get("valid", True))
    if P.FULL_NEEDS_CORE and s.get("core") is not True:  # completely correct needs a correct core
        s["polymer_full"] = False
    return s
