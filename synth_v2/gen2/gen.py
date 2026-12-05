"""Second generator, driver (run from synth_v2/):
  python -m gen2.gen --pieces pieces --out OUT_DIR --n 1000 --seed 1 [--workers 12] [--prefix V2] [--split train]
      [--arch-counts homopolymer=600,block=200,star=200] [--rt REPOSITORY_ROOT] [--leak-root . --leak-keys KEYS.csv]
Writes <out>/img/<last three characters of the id>/<id>.png and <out>/labels_<seed>_<start>.jsonl, one row per image:
image_id, file_path, gold (CXSMILES), ms (the training label: tokens, atom positions, bonds), meta.
  --arch-counts  exact numbers per architecture (homopolymer, block, random_alternating, graft_comb, star, cyclic_loop,
                 metal_complex or metal_complex:<kind>); without it the architectures follow recipe.ARCH_W
  --split        train or heldout: one repeat-unit family in 20 is held out
  --rt           keep only drawings whose label reads back exactly right (train/ms_graph.py and polymer_eval of this
                 repository; MS_CLOSED_RING=1 for cyclic_loop)
  --leak-root, --leak-keys   drop structures that have a key (gold_keys.key_set) in the csv, e.g. the keys of an
                 evaluation set
"""
import argparse, json, os, random, sys, time, traceback
from multiprocessing import Pool

_P = None


_RT = None
_LEAK = None


_ARCHS, _START = None, 0


def _init(pieces, rt_root=None, leak=None, split=None, archs=None, start=0):
    global _P, _RT, _LEAK, _ARCHS, _START
    _ARCHS, _START = archs, start
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    from gen2 import recipe
    _P = recipe.Pieces(pieces, split=split)
    if rt_root:
        from gen2 import roundtrip
        roundtrip.load(rt_root)
        _RT = roundtrip
    if leak:  # (folder holding gold_keys.py, csv with a sha1 column of every evaluation gold's structure keys)
        import csv
        root, keys_csv = leak
        if root not in sys.path:
            sys.path.insert(0, root)
        from gold_keys import key_set
        bad = set()
        for f in keys_csv.split(';'):
            bad |= {r['sha1'] for r in csv.DictReader(open(f, encoding='utf-8'))}
        _LEAK = (key_set, bad)


def _one(args):
    k, seed, out, prefix = args
    from gen2 import recipe, compose
    rng = random.Random(seed * 1_000_003 + k)
    # each image's architecture is fixed before any attempt, so rejects cannot pull hard ones below their share
    arch = _ARCHS[k - _START] if _ARCHS else \
        random.Random(seed * 7919 + k).choices(list(recipe.ARCH_W), list(recipe.ARCH_W.values()))[0]
    errs = {}
    for attempt in range(12):
        try:
            cx, meta = recipe.draw_recipe(_P, rng, arch=arch)
            if _LEAK is not None and any(h in _LEAK[1] for _, h in _LEAK[0](cx)):
                raise ValueError('leak: same structure as an evaluation gold')
            # a drawing that fails (layout, brackets, fit) is drawn again from the same structure up to 3 times,
            # so hard architectures (co, graft, star, cyclic) keep their share instead of drifting to homopolymers
            for redraw in range(3):
                try:
                    img, lab, info = compose.sample(cx, rng, meta=meta)
                    break
                except Exception as e:
                    if redraw == 2 or str(e).startswith(('chem', 'radical', 'parse')):
                        raise
                    key = str(e).split('=')[0][:48]
                    errs[key] = errs.get(key, 0) + 1
            if _RT is not None:
                ok, why, _ = _RT.check(meta.get('gold_closed', cx), lab)
                if ok and meta.get('closed'):
                    _, _, read_, arch_of = _RT._DEC
                    if arch_of(read_(meta['gold_closed'])) != 'cyclic':
                        ok, why = False, 'closed gold not read as cyclic'
                if not ok:
                    raise ValueError('round trip ' + (why or '?'))
        except Exception as e:
            key = str(e).split('=')[0][:48]
            errs[key] = errs.get(key, 0) + 1
            continue
        iid = f'{prefix}-{seed:03d}-{k:07d}'
        fp = os.path.join(out, 'img', iid[-3:], iid + '.png')
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        img.save(fp)
        info.update({k_: v_ for k_, v_ in meta.items() if k_ != 'gold_closed'})
        return dict(image_id=iid, file_path=os.path.abspath(fp), gold=meta.get('gold_closed', cx), ms=lab, meta=info, errs=errs)
    return dict(image_id=None, errs=errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pieces', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=1000); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2)); ap.add_argument('--prefix', default='V2')
    ap.add_argument('--leak-root', default=None, help='folder with a gold_keys.py (key_set of a structure)')
    ap.add_argument('--leak-keys', default=None, help='csv(s) with a sha1 column, ; separated')
    ap.add_argument('--rt', default=None, help='folder with ms_graph + polymer_eval: keep only labels that read back right')
    ap.add_argument('--split', default=None, choices=['train', 'heldout'], help='unit-family split (1 family in 20 held out)')
    ap.add_argument('--arch-counts', default=None,
                    help='exact counts per architecture, e.g. homopolymer=30000,block=12000,star=12000 (sum sets --n); '
                         'used to replace old synthetic rows class for class')
    a = ap.parse_args()
    archs = None
    if a.arch_counts:
        archs = []
        for part in a.arch_counts.split(','):
            k_, v_ = part.split('=')
            archs += [k_.strip()] * int(v_)
        random.Random(a.seed).shuffle(archs)
        a.n = len(archs)
    os.makedirs(a.out, exist_ok=True)
    jobs = [(k, a.seed, a.out, a.prefix) for k in range(a.start, a.start + a.n)]
    t0 = time.time(); n_ok = 0; errs = {}
    with Pool(a.workers, initializer=_init, initargs=(a.pieces, a.rt, (a.leak_root, a.leak_keys) if a.leak_keys else None, a.split, archs, a.start)) as pool, \
            open(os.path.join(a.out, f'labels_{a.seed:03d}_{a.start}.jsonl'), 'a', encoding='utf-8') as f:
        for r in pool.imap_unordered(_one, jobs, chunksize=4):
            for e, c in r.pop('errs').items():
                errs[e] = errs.get(e, 0) + c
            if r['image_id']:
                f.write(json.dumps(r) + '\n'); n_ok += 1
            if n_ok and n_ok % 500 == 0:
                f.flush()
                print(f'{n_ok} ok, {time.time() - t0:.0f} s, rejects {errs}', flush=True)
    print(f'done {n_ok}/{a.n} in {time.time() - t0:.0f} s; rejects {errs}', flush=True)


if __name__ == '__main__':
    main()
