"""Round trip of one v2 label through the project's own decoder and scorer: ms block -> ms_graph.to_cxsmiles ->
polymer_eval.score against the sample's gold. A sample is kept only when the reading is exactly right (structure,
repeat units with their counts, end groups, architecture). ``root``: the folder that holds ms_graph (train/ms_graph.py
or ms_graph.py) and polymer_eval/."""
import re, sys

_DEC = None


def load(root):
    global _DEC
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from train.ms_graph import to_cxsmiles
    except ImportError:
        from ms_graph import to_cxsmiles
    from polymer_eval.score import score
    from polymer_eval.polymer import read, architecture_of
    _DEC = (to_cxsmiles, score, read, architecture_of)
    # DATIVE_AS_SINGLE: dative bonds of gold and reading count as single
    from polymer_eval import dative_single
    dative_single.install()
    assert not dative_single.unpatched(), dative_single.unpatched()


_SG = re.compile(r'(Sg:n:[0-9,]+:)([^:]*)(:)')


def norm_gold(cx):
    """Count texts as the label writer keeps them (0.3 -> 03 unless MS_KEEP_NUMERIC=1), so like is compared with like."""
    from gen2.ms_label import count_text
    return _SG.sub(lambda m: m.group(1) + count_text(m.group(2)) + m.group(3), cx)


def symbols(smiles):
    from gen2.ms_label import _TOKENS, _ATOM
    return [t for t in _TOKENS.findall(smiles) if _ATOM.match(t)]


def check(gold, ms):
    """(ok, reason, decoded cxsmiles)."""
    to_cxsmiles, score, read, architecture_of = _DEC
    sy = symbols(ms['smiles'])
    k = len(ms['coords'])
    if len(sy) != k:
        return False, f'tokens {len(sy)} != coords {k}', None
    e = [[0] * k for _ in range(k)]
    for u, v, t in ms['edges']:
        e[u][v] = t
        e[v][u] = 11 - t if t > 4 else t
    try:
        pred = to_cxsmiles(sy, e, ms['coords'])
    except Exception as ex:
        return False, f'decode {type(ex).__name__}', None
    gold = norm_gold(gold)
    g = read(gold)
    if not g.ok:
        return False, 'gold unreadable', pred
    # a gold without any bracket (a small complex of the metal recipe) is scored as a small molecule
    cat = 'polymer' if 'Sg:' in gold else 'small'
    s = score(gold, pred, category=cat, gold_architecture=architecture_of(g) or '')
    bad = [x for x in ('valid', 'exact', 'core', 'sru', 'end_groups', 'architecture') if s.get(x) is False]
    return not bad and bool(s.get('exact')), ','.join(bad), pred
