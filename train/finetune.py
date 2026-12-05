"""Supervised fine-tuning of MolScribe (third_party/MolScribe/train.py) on one GPU.

train.py expects torchrun: here it runs as a single-process job (rank 0), which keeps its checkpoint saving. VRAM_GB
(default 7) caps the GPU memory of the process. Arguments are passed through to train.py. One stage of the paper
(768-pixel input, up to 1,000 tokens, effective batch 64; warm-up 0.02 in stages 1 and 3, 0.05 in stages 2 and 4):

  MS_INPUT_SIZE=768 MS_MAX_LEN=1000 VRAM_GB=30 python train/finetune.py --data_path "" \\
    --train_file STAGE.csv --coords_file STAGE.csv --valid_file VAL.csv --vocab_file molscribe/vocab/vocab_chars.json \\
    --formats chartok_coords,edges --coord_bins 64 --sep_xy --input_size 768 --encoder swin_base --decoder transformer \\
    --load_path START.pth --encoder_lr 8e-5 --decoder_lr 2e-4 --epochs 2 --batch_size 16 --gradient_accumulation_steps 4 \\
    --augment --label_smoothing 0.1 --use_checkpoint --fp16 --warmup_ratio 0.02 --save_path RUN_DIR --save_mode all \\
    --do_train --seed 42 --num_workers 12

STAGE.csv has MolScribe's columns file_path, SMILES, node_coords, edges (train/make_csv.py, train/polymerlit_labels.py);
rows without atom positions (real figures) train with masked coordinates. START.pth is MolScribe's public checkpoint
swin_base_char_aux_1m680k.pth for stage 1 and the last checkpoint of the stage before otherwise.
"""
import os
import sys
from pathlib import Path

# MS_DIR: the MolScribe checkout (third_party is not in git, so a worktree points at the main tree's copy)
MS = Path(os.environ.get("MS_DIR") or Path(__file__).resolve().parents[1] / "third_party" / "MolScribe")
# MS_MAX_LEN: record cap of the chartok_coords / atomtok_coords sequences (labels cut at it in training; greedy decoding
# stops at it). MolScribe's own value is 480; with 1000, 0.1-0.2% of the training rows
# are cut. MS_MAX_LEN=480 gives the old behaviour.
MAX_LEN = int(os.environ.get("MS_MAX_LEN", "1000"))
# Applied at module level, not only under __main__: on Windows the DataLoader workers are spawned processes that
# re-import this file as __mp_main__ and build the labels there (with the cap set only in the parent, the workers
# kept cutting at 480).
sys.path.insert(0, str(MS))
from molscribe.utils import FORMAT_INFO  # noqa: E402
for _k in ("chartok_coords", "atomtok_coords"):
    FORMAT_INFO[_k]["max_len"] = MAX_LEN

if __name__ == "__main__":
    # --num_workers override from a file (each spawned worker commits ~3 GB on Windows). Read at start, so it applies to
    # the next stage of a running chain. The environment variable MS_NUM_WORKERS takes precedence over the file.
    _nw = Path(os.environ.get("MS_NUM_WORKERS_FILE") or "num_workers.txt")
    _env_nw = os.environ.get("MS_NUM_WORKERS", "").strip()
    if _env_nw and "--num_workers" in sys.argv:
        _i = sys.argv.index("--num_workers") + 1
        sys.argv[_i] = _env_nw
        print(f"num_workers set to {sys.argv[_i]} by MS_NUM_WORKERS", flush=True)
    elif _nw.exists() and "--num_workers" in sys.argv:
        _i = sys.argv.index("--num_workers") + 1
        sys.argv[_i] = _nw.read_text().strip() or sys.argv[_i]
        print(f"num_workers set to {sys.argv[_i]} by {_nw}", flush=True)
    os.environ.update(LOCAL_RANK="0", RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=os.environ.get("MASTER_PORT", "29613"), USE_LIBUV="0")
    import torch
    cap = float(os.environ.get("VRAM_GB", "7"))
    total = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0
    if total:
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 1024 ** 3 / total), 0)
    # train.py takes get_scheduler from transformers, which this env does not have: the same two
    # schedules (linear warmup, then cosine or constant), so nothing new is installed
    import math, types
    from torch.optim.lr_scheduler import LambdaLR

    def get_scheduler(name, optimizer, num_warmup_steps=0, num_training_steps=1):
        def f(step):
            if step < num_warmup_steps:
                return step / max(1, num_warmup_steps)
            if name == "constant":
                return 1.0
            t = (step - num_warmup_steps) / max(1, num_training_steps - num_warmup_steps)
            return max(0.0, 0.5 * (1 + math.cos(math.pi * t)))
        return LambdaLR(optimizer, f)
    sys.modules["transformers"] = types.SimpleNamespace(get_scheduler=get_scheduler)

    class SummaryWriter:  # tensorboardX is not installed either: scalars go to <save_path>/scalars.csv
        def __init__(self, path):
            os.makedirs(path, exist_ok=True)
            self.f = open(os.path.join(path, "scalars.csv"), "a", encoding="utf-8")

        def add_scalar(self, key, value, step):
            self.f.write(f"{step},{key},{float(value)}\n")
            self.f.flush()
    sys.modules["tensorboardX"] = types.SimpleNamespace(SummaryWriter=SummaryWriter)
    sys.path.insert(0, str(MS))
    os.chdir(MS)  # train.py reads the vocab and writes logs relative to the repo
    # rows without atom positions (real images) need the one-line change in third_party/MolScribe/
    # molscribe/dataset.py ("[PolyParse change]"); refuse to train without it
    assert "[PolyParse change]" in (MS / "molscribe" / "dataset.py").read_text(encoding="utf-8"),         "apply the masked-coordinates change to third_party/MolScribe/molscribe/dataset.py (see train/README)"
    size = int(os.environ.get("MS_INPUT_SIZE", "0"))
    if size:  # Swin built for another input size (timm 0.4.12: 384 or 768, every stage divisible by window 12)
        import timm
        orig = timm.create_model
        timm.create_model = lambda name, **kw: orig(name, img_size=size, **kw) if name.startswith("swin") else orig(name, **kw)
    if os.environ.get("MS_PAD_SQUARE") == "1":
        # letterbox: scale the longest side to the input size and pad with white to a square, instead of
        # stretching wide drawings; inference: run_ocsr.py MS_PAD_SQUARE=1
        import albumentations as A
        import cv2
        import molscribe.dataset as md
        orig_tf = md.get_transforms

        def get_transforms(input_size, augment=True, rotate=True, debug=False):
            c = orig_tf(input_size, augment=augment, rotate=rotate, debug=debug)
            ts = []
            for t in c.transforms:
                if isinstance(t, A.Resize):
                    ts += [A.LongestMaxSize(input_size),
                           A.PadIfNeeded(input_size, input_size, border_mode=cv2.BORDER_CONSTANT, value=(255, 255, 255))]
                else:
                    ts.append(t)
            return A.Compose(ts, keypoint_params=A.KeypointParams(format="xy", remove_invisible=False))
        md.get_transforms = get_transforms
    print(f"record cap (MS_MAX_LEN) = {MAX_LEN} tokens", flush=True)
    if os.environ.get("MS_EDGE_CHUNK"):
        # edge head in row chunks with activation checkpointing: the pairwise tensor (b, l, l, 2*dim) of the widest
        # batch no longer sits in memory whole (same arithmetic per pair; training only, eval/decoding unchanged)
        import torch.utils.checkpoint as tuc
        import molscribe.model as mm
        orig_fwd, chunk = mm.GraphPredictor.forward, int(os.environ["MS_EDGE_CHUNK"])

        def gp_forward(self, hidden, indices=None):
            if not self.training or indices is None:
                return orig_fwd(self, hidden, indices)
            b, l, dim = hidden.size()
            batch_id = torch.arange(b).unsqueeze(1).expand_as(indices).reshape(-1)
            hidden = hidden[batch_id, indices.reshape(-1)].view(b, -1, dim)
            b, l, dim = hidden.size()

            def rows(h, i0, i1):
                hh = torch.cat([h[:, i0:i1].unsqueeze(2).expand(b, i1 - i0, l, dim),
                                h.unsqueeze(1).expand(b, i1 - i0, l, dim)], dim=3)
                return self.mlp(hh)
            parts = [tuc.checkpoint(rows, hidden, i, min(i + chunk, l), use_reentrant=False) for i in range(0, l, chunk)]
            results = {"edges": torch.cat(parts, dim=1).permute(0, 3, 1, 2)}
            if self.coords:
                results["coords"] = self.coords_mlp(hidden)
            return results
        mm.GraphPredictor.forward = gp_forward
        print(f"edge head chunked by {chunk} rows (MS_EDGE_CHUNK)", flush=True)
    if os.environ.get("MS_MEM_REPORT"):  # peak memory of the process, printed at exit
        import atexit
        atexit.register(lambda: print(f"PEAK alloc {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
                                      f"reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True))
    import train
    if size:
        load = train.safe_load

        def safe_load(module, states):  # the 384 checkpoint's attention masks do not fit the larger grid: rebuilt
            own = module.state_dict()
            keep = {k: v for k, v in states.items() if own.get(k.replace("module.", ""), v).shape == v.shape}
            print("not loaded (shape):", sorted(set(states) - set(keep))[:4], len(states) - len(keep), flush=True)
            return load(module, keep)
        train.safe_load = safe_load
    # DDP's gradient all-reduce over gloo crashes natively on Windows (access violation in backward);
    # with one process there is nothing to reduce, so the models are used unwrapped
    train.DDP = lambda module, **kw: module
    # the in-training validation scores with multiprocessing.Pool(16) (evaluate.SmilesEvaluator,
    # chemistry.convert_graph_to_smiles / postprocess_smiles / keep_main_molecule); on Windows each pool child re-imports
    # torch (~2 GB commit). MS_EVAL_POOL (default 4) sets the pool size; the scores are the same, only fewer processes.
    import functools
    _ep = int(os.environ.get("MS_EVAL_POOL", "4"))
    # with 1, MolScribe converts the predictions in the training process itself (chemistry.py:576), and a run died
    # silently in its validation, before any checkpoint was saved. At least 2 keeps the conversion in child processes.
    if _ep < 2:
        print(f"validation scoring pool: MS_EVAL_POOL={_ep} raised to 2 (conversion in child processes)", flush=True)
        _ep = 2
    for _fn in ("convert_graph_to_smiles", "postprocess_smiles", "keep_main_molecule"):
        if hasattr(train, _fn):
            setattr(train, _fn, functools.partial(getattr(train, _fn), num_workers=_ep))
    _se = train.SmilesEvaluator

    class _SmilesEvaluator(_se):
        def __init__(self, gold_smiles, num_workers=None, tanimoto=False):
            super().__init__(gold_smiles, num_workers=_ep, tanimoto=tanimoto)
    train.SmilesEvaluator = _SmilesEvaluator
    print(f"validation scoring pool: {_ep} processes (MS_EVAL_POOL)", flush=True)
    # train.py's validation DataLoader has persistent_workers=True, so the workers of every
    # validation (one per checkpoint chunk) stayed alive next to the training workers (~3 GB commit each on Windows).
    # Validation loaders are made non-persistent; the training loader is unchanged.
    _orig_dl = train.DataLoader

    def _dl(dataset, *a, **kw):
        if not getattr(dataset, "labelled", True):
            kw["persistent_workers"] = False
        return _orig_dl(dataset, *a, **kw)
    train.DataLoader = _dl
    if os.environ.get("MS_LONG_TOKENS"):
        # length buckets: rows whose label is longer than MS_LONG_TOKENS go into their own batches of MS_LONG_BATCH
        # (the edge head is atoms^2 and every batch is padded to its longest row), the rest into batches of
        # --batch_size as before; each pass reshuffles both and interleaves the batches at random
        import random as _random
        from molscribe.dataset import TrainDataset
        orig_dl, long_tok, long_bs = train.DataLoader, int(os.environ["MS_LONG_TOKENS"]), int(os.environ.get("MS_LONG_BATCH", "16"))

        class BucketBatches(torch.utils.data.Sampler):
            def __init__(self, ds, bs, seed):
                tok = ds.tokenizer["chartok_coords"]
                n = [len(tok.smiles_to_sequence(s if isinstance(s, str) else "", None, mask_ratio=1)[0]) for s in ds.smiles]
                self.long = [i for i, k in enumerate(n) if k > long_tok]
                self.short = [i for i, k in enumerate(n) if k <= long_tok]
                self.bs, self.rng = bs, _random.Random(seed)
                print(f"length buckets: {len(self.short)} rows <= {long_tok} tokens in batches of {bs}, "
                      f"{len(self.long)} longer rows in batches of {long_bs}; {len(self)} batches per pass", flush=True)

            def __len__(self):
                return len(self.short) // self.bs + (len(self.long) + long_bs - 1) // long_bs

            def __iter__(self):
                s, l = self.short[:], self.long[:]
                self.rng.shuffle(s)
                self.rng.shuffle(l)
                b = [s[i:i + self.bs] for i in range(0, len(s) - self.bs + 1, self.bs)]
                b += [l[i:i + long_bs] for i in range(0, len(l), long_bs)]
                self.rng.shuffle(b)
                return iter(b)

        def bucket_dl(dataset, batch_size=1, sampler=None, drop_last=False, **kw):
            if isinstance(dataset, TrainDataset) and dataset.labelled:
                seed = int(os.environ.get("MS_BUCKET_SEED", "0")) or torch.initial_seed() % 2**31
                return orig_dl(dataset, batch_sampler=BucketBatches(dataset, batch_size, seed), **kw)
            return orig_dl(dataset, batch_size=batch_size, sampler=sampler, drop_last=drop_last, **kw)
        train.DataLoader = bucket_dl
    train.main()
