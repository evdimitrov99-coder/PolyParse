"""Reward-based fine-tuning of the reader with minimum risk training (MRT).

Per step, a batch of B labeled images:
  likelihood  teacher-forced loss of the label (MolScribe's Criterion: token sequence with coordinates + bond matrix, label
              smoothing 0.1, augmented images, masked coordinates for rows without atom positions)
  risk        per image: N readings sampled at temperature T (no beam search), decoded to CXSMILES as at inference
              (train/ms_graph.py), identical token sequences counted once, reward from reward.py in a CPU process pool; a
              group whose rewards are all equal is skipped. The image is then encoded again with gradient and every distinct
              reading is teacher-forced: log p(y) = sum of the token log-probabilities; q = softmax(alpha * log p) over the
              group, risk = sum_i q_i * (cost_i - mean cost) with cost = 1 - reward.
  loss        likelihood + w_mrt * mean risk of the images with a usable group.
AdamW, cosine schedule over the run, gradient clipping at 5, mixed precision, gradient checkpointing in the encoder.
log.jsonl holds one record per step (rewards, losses, gradient norms, timing).

  --sure FILE      the labeled rows (columns id, image, category, architecture, cxsmiles, SMILES, edges)
  --monitor FILE   ids of a monitor set (rows of --sure that are never trained on): greedy reading before training, every
                   --eval_every images and at the end
  --run            full run: stop rules (non-finite loss, out of memory, no step for 10 min, monitor exact share more than 5
                   points below its start at two checks in a row, mean group reward falling at three checks in a row unless
                   --no_group_stop), checkpoints mrt_img<N>.pth every --ckpt_every images and mrt_ep<k>.pth after each pass;
                   a file STOP in --out stops after the current step
  --extra_mrt_csv  more rows that are sampled and rewarded (synthetic drawings, with their atom positions)
  --extra_mle_csv  more rows for the likelihood term only

usage (the settings of the paper; train/README.md lists the four rounds):
  python train/mrt/mrt_train.py --base START.pth --sure real_labels.csv --monitor monitor_ids.csv --out OUT --run \\
      --epochs 1 --n 16 --temp 0.5 --alpha 0.1 --w_mrt 0.5 --lr 1e-5 --batch 4 --eval_every 500 --ckpt_every 1000 \\
      --mrt_per_group --sample_batch_images --no_group_stop --reward_timeout 60 --mrt_polymers_only
"""
import argparse, csv, hashlib, json, math, multiprocessing as mp, os, random, sys, threading, time, types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # the repository root
HERE = Path(__file__).resolve().parent
MS = ROOT / "third_party/MolScribe"
CKPT = None   # the start checkpoint, set from --base
INPUT = 768
MAX_LEN = 1000

# ---------------------------------------------------------------- reward pool (CPU)
_RW = None




def monitor_drop(start, now):
    """the stop rule's 'more than 5 points below its start' on the monitor exact share (100 monitor rows, steps of 0.01).
    Compared in whole points: the float test now < start - 0.05 counts 0.49 vs 0.54 as a drop
    (0.54 - 0.05 = 0.49000000000000005)."""
    return round(100 * (start - now)) > 5

def _pool_init():
    global _RW
    sys.path.insert(0, str(HERE))
    import reward as RW
    RW.install()
    _RW = RW


def _pool_header():
    import hashlib
    return dict(reward_py=str(HERE / "reward.py"), reward_py_sha1=hashlib.sha1((HERE / "reward.py").read_bytes()).hexdigest(),
                scorer_pin_header=_RW.header())


def _pool_reward(job):
    g, cx = job
    t = time.time()
    r, parts = _RW.reward(g, cx, g.get("alts") or [])
    return r, parts, time.time() - t, _struct_key(cx)


def _struct_key(cx):
    """canonical structure key of a reading (for the log): the scorer's read() of the
    reading (core, repeat units, end groups, copolymer type, bracket labels; canonical, no stereo); None = unreadable"""
    if not cx:
        return None
    try:
        from polymer_eval import polymer as P
        p = P.read(cx)
        if not p.ok:
            return None
        return json.dumps([p.core, sorted(p.srus), sorted(p.end_groups), p.copolymer_type, sorted(p.sru_labels)])
    except Exception:
        return None


# ---------------------------------------------------------------- MolScribe set-up (as train/finetune.py)
def setup_molscribe():
    sys.path.insert(0, str(MS))
    from molscribe.utils import FORMAT_INFO
    for k in ("chartok_coords", "atomtok_coords"):
        FORMAT_INFO[k]["max_len"] = MAX_LEN
    import torch
    head = [v for k, v in torch.load(CKPT, map_location="cpu", weights_only=False)["decoder"].items() if k.endswith("edges.mlp.2.weight")]
    os.environ["MS_EDGE_CLASSES"] = str(head[0].shape[0]) if head else "7"
    sys.modules.setdefault("transformers", types.SimpleNamespace(get_scheduler=None))
    sys.modules.setdefault("tensorboardX", types.SimpleNamespace(SummaryWriter=None))
    import timm
    orig = timm.create_model
    timm.create_model = lambda name, **kw: orig(name, img_size=INPUT, **kw) if name.startswith("swin") else orig(name, **kw)
    import molscribe.model as mm
    mm.timm.create_model = timm.create_model
    assert "[PolyParse change]" in (MS / "molscribe/dataset.py").read_text(encoding="utf-8")
    return FORMAT_INFO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sure", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true", help="5 images, 2 steps, no checkpoint, then stop")
    ap.add_argument("--images", type=int, default=0, help="use only K training rows (drawn with --image_seed); 0 = all")
    ap.add_argument("--image_seed", type=int, default=42)
    ap.add_argument("--monitor", default="", help="csv with an 'id' column: the monitor set (excluded from training)")
    ap.add_argument("--eval_every", type=int, default=0, help="monitor greedy eval every K trained images (0 = start / passes / end)")
    ap.add_argument("--run", action="store_true", help="full run: stop conditions, pass and best-monitor checkpoints")
    ap.add_argument("--resume", default="", help="checkpoint to resume from (same --out; history read from --out/log.jsonl)")
    ap.add_argument("--sample_chunk", type=int, default=0, help="draw the N samples in chunks of K (GPU memory); 0 = all at once")
    ap.add_argument("--reward_timeout", type=float, default=0, help="seconds per batch of reward jobs; a job past it gets reward 0")
    ap.add_argument("--mrt_per_group", action="store_true", help="back-propagate the MRT term group by group (memory only)")
    ap.add_argument("--gold_in_group", action="store_true", help="add the gold label to each MRT group (reward 1)")
    ap.add_argument("--monitor_table", default="", help="table holding the monitor rows if --sure leaves them out")
    ap.add_argument("--mle_only", action="store_true", help="MLE on the table only (no sampling, reward, MRT, RAFT)")
    ap.add_argument("--raft_weight", type=float, default=0.0, help="MLE on the highest-log-p exactly right sample of each image (RAFT)")
    ap.add_argument("--raft_max_frac", type=float, default=1.0, help="RAFT only on images whose share of right samples is in (0, F]")
    ap.add_argument("--hard_mle_weight", type=int, default=1, help="rows with no exact sample K times in the MLE anchor")
    ap.add_argument("--base", required=True, help="start checkpoint: the supervised model or the round before (.pth or .safetensors)")
    ap.add_argument("--small_mle_weight", type=int, default=1, help="small-molecule rows K times in the MLE anchor")
    ap.add_argument("--sample_batch_images", action="store_true", help="sample all images of a step in one decode (speed)")
    ap.add_argument("--batch_check", type=int, default=0, help="only run the --sample_batch_images check on K batches, then exit")
    ap.add_argument("--chunk_check", type=int, default=0, help="only run the chunked-sampling check on K training images, then exit")
    ap.add_argument("--check_ckpt", default="", help="weights for --chunk_check")
    ap.add_argument("--no_group_stop", action="store_true", help="drop the group-reward stop rule")
    ap.add_argument("--ckpt_every", type=int, default=0, help="run mode: checkpoint mrt_img{N}.pth every K images")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--w_mrt", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--pool", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--anchor_synth", action="store_true", help="(not used)")
    ap.add_argument("--extra_mle_csv", default="", help="rows (sure_labels.csv columns + node_coords) that join the training pass "
                    "ONLY in the likelihood term: no sampling, no reward")
    ap.add_argument("--extra_mrt_csv", default="", help="rows (sure_labels.csv columns + node_coords) that join the training pass "
                    "like the polymer rows of --sure: sampled, rewarded and in the likelihood term, with their atom positions")
    ap.add_argument("--star_guard", type=int, default=0, help="a sampled / greedy reading with more than K bare '*' atoms is not "
                    "decoded or scored: reading None, reward 0, counted per step (0 = off)")
    ap.add_argument("--arch_by_structure", action="store_true", help="reward: architecture vs the gold STRUCTURE on two axes "
                    "(topology x homo|copolymer, arch2axis.py), not vs the labeled class")
    ap.add_argument("--dative_single", action="store_true", help="reward: dative bonds count as single bonds (rows with "
                    "metal complexes)")
    ap.add_argument("--scorer_pin", default="", help="commit the reward's polymer_eval must equal (git diff); logged")
    ap.add_argument("--mrt_polymers_only", action="store_true", help="sampling, reward and the MRT term only for sure rows with "
                    "category == polymer; small-molecule rows go only into the MLE anchor")
    a = ap.parse_args()
    os.environ["REWARD_ARCH_BY_STRUCTURE"] = "1" if a.arch_by_structure else "0"   # read by reward.py in every pool worker
    os.environ["REWARD_DATIVE_SINGLE"] = "1" if a.dative_single else "0"
    if a.smoke:
        a.images, a.batch, a.epochs = 5, 3, 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    global CKPT
    CKPT = Path(a.base)
    sys.path.insert(0, str(ROOT))
    from polyparse.weights import install_torch_load_hook
    install_torch_load_hook()   # a .safetensors start checkpoint is read like a .pth
    FORMAT_INFO = setup_molscribe()
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    torch.manual_seed(a.seed)
    os.environ.update(LOCAL_RANK="-1")
    cwd = os.getcwd()
    os.chdir(MS)   # vocab path is relative to the MolScribe checkout
    import train as T
    import molscribe.model as mm
    from molscribe.tokenizer import get_tokenizer
    from molscribe.dataset import TrainDataset, bms_collate, get_transforms
    from molscribe.loss import Criterion
    from molscribe.model import get_edge_prediction
    from molscribe.inference import GreedySearch
    import importlib.util   # MolScribe's train.py holds the name 'train': load the branch's train/ms_graph.py by path
    _sp = importlib.util.spec_from_file_location("ms_graph_local", str(HERE.parent / "ms_graph.py"))
    _mg = importlib.util.module_from_spec(_sp)
    _sp.loader.exec_module(_mg)
    to_cxsmiles = _mg.to_cxsmiles
    sys.path.append(str(ROOT))   # ms_graph uses polymer_eval; its rule flags are switched off here
    sys.path.insert(0, str(HERE))
    import scorer_pin as SP
    SP.pin(net_cut=False, r_end_broad=False, onium=False)
    if a.scorer_pin:   # the reward scorer must be this commit (polymer_eval unchanged from it)
        import subprocess as _sp
        _d = _sp.run(["git", "-C", str(ROOT), "diff", "--quiet", a.scorer_pin, "--", "polymer_eval"]).returncode
        assert _d == 0, f"polymer_eval differs from --scorer_pin {a.scorer_pin}"
        print(f"# scorer pinned: {a.scorer_pin} == polymer_eval", flush=True)
    print(f"# reward decoding: ms_graph CLOSED_RING={getattr(_mg, 'CLOSED_RING', None)} UNDIRECTED_TIE={getattr(_mg, 'UNDIRECTED_TIE', None)} "
          f"CLOSED_RUN={getattr(_mg, 'CLOSED_RUN', None)}", flush=True)
    print(SP.header("mrt_train main process (reading conversion)"), flush=True)
    # ---- rows: monitor set out, then (optionally) K training rows drawn with image_seed
    allrows = list(csv.DictReader(open(a.sure, encoding="utf-8")))
    mon_ids = [r["id"] for r in csv.DictReader(open(a.monitor, encoding="utf-8"))] if a.monitor else []
    mon_set = set(mon_ids)
    byid = {r["id"]: r for r in allrows}
    if a.monitor_table:   # monitor rows looked up in another table (e.g. sure_labels.csv when the training table leaves them out)
        byid.update({r["id"]: r for r in csv.DictReader(open(a.monitor_table, encoding="utf-8")) if r["id"] not in byid})
    monitor = [byid[i] for i in mon_ids]
    sure = [r for r in allrows if r["id"] not in mon_set]
    if a.images:
        sure = random.Random(a.image_seed).sample(sorted(sure, key=lambda r: r["id"]), a.images)
    # --extra_mle_csv: extra rows join the pass (shuffled with the sure rows, one MLE row each), never sampled / rewarded;
    # they keep their node_coords (synthetic positions, as the v2 synthetic table rows); sure rows train with masked coordinates
    extra = [dict(r, _extra="1") for r in csv.DictReader(open(a.extra_mle_csv, encoding="utf-8"))] if a.extra_mle_csv else []
    assert not ({r["id"] for r in extra} & ({r["id"] for r in sure} | mon_set)), "extra_mle_csv ids overlap the sure / monitor rows"
    # --extra_mrt_csv: like --extra_mle_csv rows (positions kept) but sampled and rewarded like sure polymer rows
    extra_mrt = [dict(r, _extra="1", _mrt="1") for r in csv.DictReader(open(a.extra_mrt_csv, encoding="utf-8"))] if a.extra_mrt_csv else []
    assert not ({r["id"] for r in extra_mrt} & ({r["id"] for r in sure} | mon_set | {r["id"] for r in extra})), "extra_mrt_csv ids overlap"
    assert len({r["id"] for r in extra_mrt}) == len(extra_mrt), "extra_mrt_csv has duplicate ids"
    sure = sure + extra + extra_mrt
    ms_csv = out / "train_ms.csv"
    with open(ms_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "file_path", "SMILES", "node_coords", "edges"])
        for r in sure:
            w.writerow([r["id"], r["image"], r["SMILES"], r.get("node_coords", "") if r.get("_extra") else "", r["edges"]])
    (out / "train_ids.txt").write_text("\n".join(r["id"] for r in sure), encoding="utf-8")
    sys.argv = ["mrt", "--data_path", "", "--train_file", str(ms_csv), "--coords_file", str(ms_csv), "--formats", "chartok_coords,edges",
                "--coord_bins", "64", "--sep_xy", "--input_size", str(INPUT), "--encoder", "swin_base", "--decoder", "transformer",
                "--vocab_file", "molscribe/vocab/vocab_chars.json", "--augment", "--label_smoothing", "0.1", "--use_checkpoint",
                "--save_path", str(out), "--num_workers", "0"]
    args = T.get_args()
    args.local_rank = -1
    args.formats = args.formats.split(",")   # as train.main
    args.nodes = args.edges = True
    dev = torch.device("cuda")
    tok = get_tokenizer(args)
    enc, dec = T.get_model(args, tok, dev, load_path=str(CKPT))
    crit = Criterion(args, tok).to(dev)
    os.chdir(cwd)
    ds = TrainDataset(args, pd.read_csv(ms_csv), tok, split="train")
    tf_eval = get_transforms(INPUT, augment=False)
    G = lambda r: dict(id=r["id"], gold_smiles=r["cxsmiles"], category=r["category"], architecture=r["architecture"])
    gold = [G(r) for r in sure]
    # rows that get sampling + reward + MRT; the others (extra rows; small molecules under --mrt_polymers_only) are MLE only
    MRT_ROW = [bool(r.get("_mrt")) or (not r.get("_extra") and (not a.mrt_polymers_only or r["category"] == "polymer")) for r in sure]
    mgold = [G(r) for r in monitor]
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-6)
    n_img = len(sure)
    per_pass = math.ceil(n_img / a.batch)
    steps = 2 if a.smoke else per_pass * a.epochs
    # resume: weights (+ optimizer / scheduler when the checkpoint has them) and the run history
    R0 = dict(step=0, seen=0, epoch=1, mon=[], interval_means=[], below=0, opt=False)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        enc.load_state_dict(ck["encoder"])
        dec.load_state_dict(ck["decoder"])
        old = [json.loads(x) for x in open(out / "log.jsonl", encoding="utf-8")]
        st_ = [r for r in old if "mle" in r and r["step"] <= ck["step"]]
        R0.update(step=ck["step"], seen=ck["images_seen"], epoch=st_[-1]["epoch"] if st_ else 1,
                  mon=[r["monitor"] for r in old if isinstance(r.get("monitor"), dict) and r.get("step", 0) <= ck["step"]],
                  interval_means=[r["interval_group_reward"] for r in old if "interval_group_reward" in r and r["step"] <= ck["step"]])
        st0 = R0["mon"][0]["exact"]
        for m_ in R0["mon"][1:]:
            R0["below"] = R0["below"] + 1 if monitor_drop(st0, m_["exact"]) else 0
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
            R0["opt"] = True
        # the pass's image order from the log: the ids of the steps of this pass up to the checkpoint are
        # done; the steps logged after it (an abandoned stretch) come next in their logged order; the rest of the pass follows
        # in a seeded shuffle. Each image once per pass; exact original order wherever it was logged.
        ep_ = R0["epoch"]
        byst = {}
        for r in old:
            if "mle" in r and r.get("epoch") == ep_ and "ids" in r:
                byst.setdefault(r["step"], r["ids"])
        if byst and min(byst) <= ep_ * per_pass and any(k <= ck["step"] for k in byst):
            done_ids = {i for k, v in byst.items() if k <= ck["step"] for i in v}
            nxt = [i for k in sorted(byst) if k > ck["step"] for i in byst[k] if i not in done_ids]
            nxt = list(dict.fromkeys(nxt))
            rest = sorted({r["id"] for r in sure} - done_ids - set(nxt))
            random.Random(a.seed + 1000 * ep_).shuffle(rest)
            R0["order_ids"] = nxt + rest
            R0["order_info"] = dict(done_in_pass=len(done_ids), logged_next=len(nxt), rest=len(rest))
    off = 0 if R0["opt"] else R0["step"]   # without a saved scheduler the cosine continues from the resumed step
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, (s + off) / max(1, steps)))))
    if a.resume and "scheduler" in ck:
        sched.load_state_dict(ck["scheduler"])
    chart = dec.decoder["chartok_coords"]
    edge_head = dec.decoder["edges"]
    from molscribe.tokenizer import SOS_ID as SOS, EOS_ID as EOS, PAD_ID as PAD, MASK_ID

    class Sampled(GreedySearch):   # sampling as run_ocsr.py MS_ORACLE does, but the whole distribution (keep_topk -1)
        def __init__(self, *x, sampling_temp=0.0, keep_topk=1, **kw):
            super().__init__(*x, sampling_temp=a.temp, keep_topk=-1, **kw)

    FORCE = {"label": None}

    class Forced(GreedySearch):   # --gold_in_group: the gold label's tokens forced, its masked coordinates the model's argmax
        def __init__(self, *x, sampling_temp=0.0, keep_topk=1, **kw):
            super().__init__(*x, sampling_temp=0.0, keep_topk=1, **kw)

        def _pick(self, log_probs):
            t = self.alive_seq.shape[1]                      # next label position (alive_seq starts with <bos>)
            lab = FORCE["label"]
            ids = log_probs.argmax(-1, keepdim=True)
            if t < len(lab) and lab[t] != MASK_ID:
                ids = torch.full_like(ids, lab[t])
            return ids, log_probs.gather(-1, ids)

    def gold_sequence(i, img):
        """the gold label of row i as a chartok_coords token sequence: its symbol / bond / bracket tokens from the label
        SMILES, its coordinate tokens (masked in the sure labels) filled by the model's own argmax (forced decoding)."""
        lab, _ = tok["chartok_coords"].smiles_to_sequence(sure[i]["SMILES"], None, mask_ratio=1)
        lab = lab[:MAX_LEN]
        FORCE["label"] = lab
        enc.eval(); dec.eval()
        orig = mm.GreedySearch
        mm.GreedySearch = Forced
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                f0, _ = enc(img.unsqueeze(0).to(dev))
                o_, _, _, _ = chart.decode(f0, 1, 1, max_length=MAX_LEN)
        finally:
            mm.GreedySearch = orig
        enc.train(); dec.train()
        seq = tuple(o_[0][0].tolist())
        sym_ok = all(x == y for x, y in zip(seq, lab[1:]) if y != MASK_ID)
        return seq, sym_ok, len(lab) - 2

    def load_img(path):
        import cv2
        im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        return tf_eval(image=im, keypoints=[])["image"]

    ERRS = []

    DEG = []

    def to_cx(seq, hidden):
        p = chart.tokenizer.sequence_to_smiles(seq)
        if a.star_guard and sum(1 for x in p["symbols"] if x == "*") > a.star_guard:   # a degenerate '*' run is not decoded
            DEG.append(1)
            return None
        try:
            with torch.no_grad():
                h = hidden.unsqueeze(0).float().to(dev)
                ind = torch.LongTensor(p["indices"]).unsqueeze(0)
                pr = edge_head(h, ind)
                prob = F.softmax(pr["edges"].squeeze(0).permute(1, 2, 0), dim=2).tolist()
            ep, _ = get_edge_prediction(prob)
            sym = p["symbols"]
            n = len(sym)
            e = [[0] * n for _ in range(n)]
            for u in range(n - 1):
                for v in range(u + 1, n):
                    t = ep[u][v]
                    if t:
                        e[u][v], e[v][u] = t, (11 - t if t > 4 else t)   # exactly run_ocsr.py record()
            return to_cxsmiles(sym, e, p["coords"])
        except Exception as ex:
            ERRS.append(f"{type(ex).__name__}: {str(ex)[:120]}")
            return None

    def _decode(img, chunk):
        """N sampled sequences of one image at temperature a.temp, drawn in chunks of `chunk` (0 = all at once); hidden
        states stay on the GPU (chunk 0) or are moved to the CPU (chunked; float32 copy)."""
        enc.eval(); dec.eval()
        orig = mm.GreedySearch
        mm.GreedySearch = Sampled
        try:
            outs, hidden = [], []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                f0, _ = enc(img.unsqueeze(0).to(dev))
                ch = chunk or a.n
                for c0 in range(0, a.n, ch):
                    k = min(ch, a.n - c0)
                    o_, _, _, h_ = chart.decode(f0.expand(k, *f0.shape[1:]).contiguous(), 1, 1, max_length=MAX_LEN)
                    outs += [x[0].tolist() for x in o_]
                    hidden += [x[0].detach().float().cpu() for x in h_] if chunk else [x[0] for x in h_]
        finally:
            mm.GreedySearch = orig
        enc.train(); dec.train()
        return outs, hidden

    def sample_batch(imgs):
        """--sample_batch_images (default off): the N samples of ALL images of a step in one decode
        (B*N rows; every row samples independently at temperature a.temp, as in sample()). Returns one list of
        (token tuple, cxsmiles) per image, in order."""
        enc.eval(); dec.eval()
        orig = mm.GreedySearch
        mm.GreedySearch = Sampled
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                f0, _ = enc(torch.stack(imgs).to(dev))
                feats = f0.repeat_interleave(a.n, dim=0).contiguous()
                o_, _, _, h_ = chart.decode(feats, 1, 1, max_length=MAX_LEN)
        finally:
            mm.GreedySearch = orig
        enc.train(); dec.train()
        res = [(tuple(x[0].tolist()), to_cx(x[0].tolist(), h[0])) for x, h in zip(o_, h_)]
        return [res[k * a.n:(k + 1) * a.n] for k in range(len(imgs))]

    def sample(img):
        """N sampled readings of one image -> list of (token tuple, cxsmiles). --sample_chunk: drawn in
        chunks (same distribution, each row independent; less GPU memory), cache freed after each image."""
        outs, hidden = _decode(img, a.sample_chunk)
        res = [(tuple(outs[i]), to_cx(outs[i], hidden[i])) for i in range(a.n)]
        if a.sample_chunk:
            torch.cuda.empty_cache()
        return res

    def greedy_monitor(tag):
        """greedy reading of the monitor set (eval mode, temperature 0) -> mean reward, exact share; rows written."""
        if not monitor:
            return None
        enc.eval(); dec.eval()
        t0 = time.time()
        cxs = []
        for b0 in range(0, len(monitor), 8):
            imgs = torch.stack([load_img(r["image"]) for r in monitor[b0:b0 + 8]])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                feats, _ = enc(imgs.to(dev))
                outs, _, _, hidden = chart.decode(feats, 1, 1, max_length=MAX_LEN)
            cxs += [to_cx(outs[i][0].tolist(), hidden[i][0]) for i in range(len(outs))]
        rr = rewards(list(zip(mgold, cxs)))
        enc.train(); dec.train()
        with open(out / f"monitor_{tag}.jsonl", "w", encoding="utf-8") as f:
            for g, cx, r in zip(mgold, cxs, rr):
                f.write(json.dumps(dict(id=g["id"], category=g["category"], reward=r[0], exact=r[1]["exact"], cx=cx)) + "\n")
        return dict(tag=tag, reward=round(float(np.mean([r[0] for r in rr])), 4), exact=round(float(np.mean([r[1]["exact"] for r in rr])), 4),
                    sec=round(time.time() - t0, 1))

    def seq_logp(img, seqs):
        """teacher-forced sum of token log-probs of each sequence (with gradient)."""
        feats, _ = enc(img.unsqueeze(0).to(dev))
        k = len(seqs)
        feats = feats.expand(k, *feats.shape[1:])
        rows = []
        for s in seqs:
            s = list(s)
            if s and s[-1] == EOS:
                s = s[:-1]
            rows.append([SOS] + s[:MAX_LEN - 2] + [EOS])
        L = max(len(r) for r in rows)
        lab = torch.full((k, L), PAD, dtype=torch.long)
        for i, r in enumerate(rows):
            lab[i, :len(r)] = torch.tensor(r)
        lab = lab.to(dev)
        logits, tgt, _ = chart(feats, lab, torch.tensor([[len(r)] for r in rows], device=dev))
        lp = F.log_softmax(logits.float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        return (lp * (tgt != PAD)).sum(-1)

    def raft_backward(groups):
        """--raft_weight W (RAFT / expert iteration): for every image with an exactly right sample (the
        reward's exact check; the gold appended by --gold_in_group is never used here), the highest-log-p right sample is
        trained with the token NLL of its chartok_coords sequence (mean over its tokens), weight W / images in the step,
        back-propagated image by image. The edge head is not part of this term (the label MLE anchor trains it).
        Returns (mean NLL over the used samples or None, number used)."""
        used = [g for g in groups if g.get("raft_seq") is not None]
        if not used or a.raft_weight <= 0:
            return None, 0
        nll = []
        for g in used:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp = seq_logp(g["img"], [g["raft_seq"]])
            n_tok = len(g["raft_seq"]) + 1
            loss = -lp[0].float() / n_tok
            (a.raft_weight * loss / len(groups)).backward()
            nll.append(float(loss.detach()))
        return float(np.mean(nll)), len(used)

    def mrt_backward(groups, per_group):
        """MRT part of the loss, w_mrt * mean over usable groups of sum_i q_i (cost_i - mean cost), back-propagated.
        per_group (--mrt_per_group, memory only): each group's term w_mrt * risk_g / n_usable is
        back-propagated on its own, so only one group's graph is held at a time; the summed gradient is the same (float
        order aside). Returns (detached mean risk, effective candidates per group, skipped groups)."""
        usable, skipped = [], 0
        for g in groups:
            if len(g["seqs"]) < 2 or max(g["r"]) - min(g["r"]) < 1e-9:
                skipped += 1
            else:
                usable.append(g)
        risks, effs = [], []
        for g in usable:
            rr_ = torch.tensor(g["r"], device=dev, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp = seq_logp(g["img"], g["seqs"])
            q = torch.softmax(a.alpha * lp.float(), dim=0)
            if g.get("gold_added"):
                LPLOG.append(dict(gold_logp=round(float(lp[-1]), 2), other_logp_mean=round(float(lp[:-1].float().mean()), 2),
                                  gold_q=round(float(q[-1]), 4)))
            effs.append(float(torch.exp(-(q * torch.log(q.clamp_min(1e-12))).sum()).detach()))
            cost = 1 - rr_
            risk = (q * (cost - cost.mean())).sum()
            if per_group:
                (a.w_mrt * risk / len(usable)).backward()
                risks.append(risk.detach())
            else:
                risks.append(risk)
        if not risks:
            return torch.zeros((), device=dev), effs, skipped
        mrt = torch.stack(risks).mean()
        if not per_group:
            (a.w_mrt * mrt).backward()
        return mrt.detach(), effs, skipped

    pool = mp.get_context("spawn").Pool(a.pool, initializer=_pool_init)
    POOL = [pool]
    LPLOG = []
    TIMEOUTS = []

    def rewards(jobs):
        """reward of each (gold, cx) job in the CPU pool. --reward_timeout T: a job not done T s after
        the batch started gets reward 0 (as an invalid reading; logged), and the pool is replaced (its stuck worker cannot
        be stopped otherwise)."""
        if not a.reward_timeout:
            return POOL[0].map(_pool_reward, jobs)
        t0_ = time.time()
        rs = [POOL[0].apply_async(_pool_reward, (j,)) for j in jobs]
        out_, hung = [], 0
        for j, r in zip(jobs, rs):
            try:
                out_.append(r.get(timeout=max(0.1, a.reward_timeout - (time.time() - t0_))))
            except mp.TimeoutError:
                hung += 1
                out_.append((0.0, dict(exact=0.0, atoms=0.0, attach=0.0, brackets=0.0, valid=0.0), a.reward_timeout, None))
                c_ = j[1] or ""
                TIMEOUTS.append(dict(id=j[0]["id"], cx_len=len(c_), cx_sha1=hashlib.sha1(c_.encode()).hexdigest(), cx_head=c_[:200]))
        if hung:
            POOL[0].terminate()
            POOL[0] = mp.get_context("spawn").Pool(a.pool, initializer=_pool_init)
        return out_
    import hashlib
    META = dict(sure=str(Path(a.sure).resolve()), sure_sha1=hashlib.sha1(Path(a.sure).read_bytes()).hexdigest(),
                monitor=a.monitor, monitor_sha1=hashlib.sha1(Path(a.monitor).read_bytes()).hexdigest() if a.monitor else None,
                train_rows=n_img, monitor_rows=len(monitor),
                base_ckpt=str(CKPT), mrt_train_sha1=hashlib.sha1(Path(__file__).read_bytes()).hexdigest(),
                main_process_scorer=SP.header("mrt_train main process"), **pool.apply(_pool_header), args=vars(a),
                extra_mle_csv=str(Path(a.extra_mle_csv).resolve()) if a.extra_mle_csv else None,
                extra_mle_sha1=hashlib.sha1(Path(a.extra_mle_csv).read_bytes()).hexdigest() if a.extra_mle_csv else None,
                extra_rows=len(extra), mrt_rows=sum(MRT_ROW), mle_only_rows=n_img - sum(MRT_ROW),
                extra_mrt_csv=str(Path(a.extra_mrt_csv).resolve()) if a.extra_mrt_csv else None,
                extra_mrt_sha1=hashlib.sha1(Path(a.extra_mrt_csv).read_bytes()).hexdigest() if a.extra_mrt_csv else None,
                extra_mrt_rows=len(extra_mrt), star_guard=a.star_guard, scorer_pin=a.scorer_pin or None,
                ms_graph_closed_ring=getattr(_mg, "CLOSED_RING", None), ms_graph_undirected_tie=getattr(_mg, "UNDIRECTED_TIE", None),
                ms_graph_closed_run=getattr(_mg, "CLOSED_RUN", None),
                ms_graph_sha1=hashlib.sha1((HERE.parent / "ms_graph.py").read_bytes()).hexdigest())
    log = open(out / "log.jsonl", "a", encoding="utf-8")

    def logw(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    logw(dict(meta=META))

    if a.batch_check:
        # check for --sample_batch_images on K batches (weights from --check_ckpt): (1) N samples per image;
        # (2) greedy (T 0) through the batched decode vs one image at a time: same sequences / readings / rewards, apart
        # from bf16 batch-size noise (counted); (3) at T a.temp: share of valid readings, distinct structures and mean
        # reward per image, batched vs one at a time (same distribution: should agree within sampling noise);
        # (4) seconds and peak memory of both
        ck = torch.load(a.check_ckpt, map_location="cpu", weights_only=False)
        enc.load_state_dict(ck["encoder"]); dec.load_state_dict(ck["decoder"])
        stats = {"one": dict(sec=0.0, peak=0.0, r=[], valid=[], nstruct=[], n_ok=True),
                 "batch": dict(sec=0.0, peak=0.0, r=[], valid=[], nstruct=[], n_ok=True)}
        greedy_same = greedy_tot = 0
        for b in range(a.batch_check):
            ids_ = list(range(b * a.batch, (b + 1) * a.batch))
            imgs_ = [load_img(sure[i]["image"]) for i in ids_]
            t_save = a.temp
            a.temp = 0.0
            gb = sample_batch(imgs_)
            g1 = [sample(im) for im in imgs_]
            a.temp = t_save
            for x, y in zip(gb, g1):
                greedy_tot += 1
                greedy_same += int([c for _, c in x] == [c for _, c in y])
            for mode in ("one", "batch"):
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                t0_ = time.time()
                cb = sample_batch(imgs_) if mode == "batch" else [sample(im) for im in imgs_]
                st = stats[mode]
                st["sec"] += time.time() - t0_
                st["peak"] = max(st["peak"], torch.cuda.max_memory_allocated() / 2**30)
                for i, c in zip(ids_, cb):
                    st["n_ok"] &= len(c) == a.n
                    rr = rewards([(gold[i], cx) for _, cx in c])
                    st["r"].append(float(np.mean([x[0] for x in rr])))
                    st["valid"].append(float(np.mean([x[1]["valid"] for x in rr])))
                    ks = [x[3] for x in rr]
                    st["nstruct"].append(len({k for k in ks if k is not None}) + (1 if None in ks else 0))
        out_ = {m: dict(n_ok=v["n_ok"], sec_per_image=round(v["sec"] / (a.batch_check * a.batch), 2), peak_gib=round(v["peak"], 2),
                        reward=round(float(np.mean(v["r"])), 4), valid=round(float(np.mean(v["valid"])), 4),
                        distinct_structures=round(float(np.mean(v["nstruct"])), 2)) for m, v in stats.items()}
        logw(dict(batch_check=out_, greedy_same_readings=f"{greedy_same}/{greedy_tot}"))
        POOL[0].close()
        return

    if a.chunk_check:
        # check on K training images (weights from --check_ckpt): (1) chunk 8 gives N samples like chunk 0;
        # (2) greedy (T 0) through both paths gives the same sequences, readings, rewards and log p; (3) on ONE fixed sample
        # set (chunk 0's samples at T a.temp) the readings, rewards and the MRT loss are the same with the hidden states
        # kept on the GPU (old path) and moved to the CPU and back (chunked path); (4) peak memory of the sampling, chunk 0 vs 8
        ck = torch.load(a.check_ckpt, map_location="cpu", weights_only=False)
        enc.load_state_dict(ck["encoder"]); dec.load_state_dict(ck["decoder"])
        rep, gg = [], []
        for i in range(a.chunk_check):
            img = load_img(sure[i]["image"])
            r_ = dict(id=sure[i]["id"])
            t_save = a.temp
            a.temp = 0.0
            g0, h0 = _decode(img, 0); g8, h8 = _decode(img, 8)
            a.temp = t_save
            cx0 = [to_cx(o, h) for o, h in zip(g0, h0)]; cx8 = [to_cx(o, h) for o, h in zip(g8, h8)]
            rw0 = [x[0] for x in pool.map(_pool_reward, [(gold[i], c) for c in cx0])]
            rw8 = [x[0] for x in pool.map(_pool_reward, [(gold[i], c) for c in cx8])]
            enc.eval(); dec.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lpg0 = seq_logp(img, [tuple(g0[0])]).float(); lpg8 = seq_logp(img, [tuple(g8[0])]).float()
            r_.update(greedy_n=(len(g0), len(g8)), greedy_same_seq=g0 == g8, greedy_same_cx=cx0 == cx8, greedy_same_reward=rw0 == rw8,
                      greedy_logp=(float(lpg0[0]), float(lpg8[0])))
            pk = {}
            for chunk in (0, 8):
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                o_, h_ = _decode(img, chunk)
                pk[chunk] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                if chunk == 0:
                    S, HS = o_, h_
                else:
                    r_["sampled_n"] = (len(S), len(o_))
            cxa = [to_cx(o, h) for o, h in zip(S, HS)]                       # old path: hidden on the GPU
            cxb = [to_cx(o, h.detach().float().cpu()) for o, h in zip(S, HS)]  # chunked path: hidden via the CPU
            ra = [x[0] for x in pool.map(_pool_reward, [(gold[i], c) for c in cxa])]
            rb = [x[0] for x in pool.map(_pool_reward, [(gold[i], c) for c in cxb])]
            uniq = list(dict.fromkeys(tuple(o) for o in S))
            ia = {tuple(o): k for k, o in enumerate(S)}
            enc.eval(); dec.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lp = seq_logp(img, uniq).float()
            def mrt_of(rw):
                rt = torch.tensor([rw[ia[u]] for u in uniq], device=dev)
                q = torch.softmax(a.alpha * lp, 0)
                return float((q * ((1 - rt) - (1 - rt).mean())).sum())
            # memory of the MRT part with gradient (train mode, as in training): log p of the distinct candidates + backward
            enc.train(); dec.train()
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lpg = seq_logp(img, uniq)
            (torch.softmax(a.alpha * lpg.float(), 0) * torch.linspace(0, 1, len(uniq), device=dev)).sum().backward()
            pk_lp = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            r_.update(fixed_set=len(S), fixed_distinct=len(uniq), fixed_max_len=max(len(o) for o in S), fixed_same_cx=cxa == cxb,
                      fixed_same_reward=ra == rb, mrt_gpu_path=mrt_of(ra), mrt_cpu_path=mrt_of(rb),
                      peak_sampling_gib=dict(chunk0=pk[0], chunk8=pk[8]), peak_logp_with_grad_gib=pk_lp)
            rep.append(r_)
            logw(dict(chunk_check=r_))
            if len(gg) < 4:
                gg.append(dict(img=img, seqs=uniq, r=[ra[ia[u]] for u in uniq]))
        ok = all(r["greedy_n"] == (a.n, a.n) and r["sampled_n"] == (a.n, a.n) and r["fixed_same_cx"]
                 and r["fixed_same_reward"] and abs(r["mrt_gpu_path"] - r["mrt_cpu_path"]) < 1e-5 for r in rep)
        # per-group backward vs one backward on a batch of 4 fixed groups (eval mode: no dropout): same MRT value, same
        # gradient up to float order; peak memory of both
        enc.eval(); dec.eval()
        res_g = {}
        for per in (False, True):
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            m_, _, sk_ = mrt_backward(gg, per)
            res_g[per] = dict(mrt=float(m_), skipped=sk_, peak=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                              grads=[p_.grad.detach().float().clone() if p_.grad is not None else None for p_ in params])
        opt.zero_grad(set_to_none=True)
        num = sum(((x - y) ** 2).sum() for x, y in zip(res_g[False]["grads"], res_g[True]["grads"]) if x is not None and y is not None)
        den = sum((x ** 2).sum() for x in res_g[False]["grads"] if x is not None)
        rel = float(torch.sqrt(num / den))
        gchk = dict(groups=len(gg), mrt_one_backward=res_g[False]["mrt"], mrt_per_group=res_g[True]["mrt"],
                    grad_rel_diff=rel, grad_norm=float(torch.sqrt(den)), peak_one_backward_gib=res_g[False]["peak"],
                    peak_per_group_gib=res_g[True]["peak"])
        logw(dict(grad_check=gchk))
        ok = ok and abs(gchk["mrt_one_backward"] - gchk["mrt_per_group"]) < 1e-5 and rel < 1e-2
        logw(dict(chunk_check_done=True, all_ok=ok))
        pool.close()
        return

    def save(name, extra=None):
        torch.save(dict(encoder=enc.state_dict(), decoder=dec.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                        args=dict(formats=["chartok_coords", "edges"], coord_bins=64, sep_xy=True, input_size=INPUT), step=step,
                        images_seen=seen, epoch=ep_now[0], meta=META, **(extra or {})), out / name)
        logw(dict(checkpoint=name, step=step, images_seen=seen))

    # ---- watchdog: no step for 10 minutes -> stop (run mode)
    last_beat = [time.time()]
    _imgs = sorted(out.glob("mrt_img*.pth"), key=lambda p: int(p.stem[7:]) if p.stem[7:].isdigit() else -1)
    last_img_ckpt = [_imgs[-1].name if (a.resume and _imgs) else None]

    def watchdog():
        while True:
            time.sleep(30)
            if time.time() - last_beat[0] > 600:
                logw(dict(stop="no step for more than 10 minutes", last_step=step))
                log.close()
                os._exit(3)
    if a.run:
        threading.Thread(target=watchdog, daemon=True).start()

    step, seen, t_run = R0["step"], R0["seen"], time.time()
    ep_now = [R0["epoch"]]
    if a.resume:
        # the same monitor pass as at the start of the original run: it checks the loaded weights (must equal the last
        # eval of the stopped run) and consumes Python's random exactly as the original start eval did, so the pass's
        # shuffle below is the original order
        chk = greedy_monitor("resume_check") if monitor else None
        mon = list(R0["mon"])
        logw(dict(resume=a.resume, step=step, images_seen=seen, epoch=R0["epoch"], optimizer_restored=R0["opt"],
                  resume_check=chk, last_monitor=mon[-1] if mon else None, history_monitor=len(mon),
                  history_interval_means=R0["interval_means"]))
    else:
        mon = [greedy_monitor("start")] if monitor else []
        if mon:
            logw(dict(monitor=mon[-1], step=0, images_seen=0))
    best = max(((m_["reward"], m_["exact"]) for m_ in mon), default=None)
    interval_rewards, interval_means, below = [], list(R0["interval_means"]), R0["below"]
    stop = None
    torch.cuda.reset_peak_memory_stats()
    enc.train(); dec.train()
    logw(dict(plan=dict(images=n_img, per_pass=per_pass, steps=steps, monitor=len(monitor), from_step=step)))
    for ep in range(R0["epoch"], (1 if a.smoke else a.epochs) + 1):
        ep_now[0] = ep
        order = list(range(n_img))
        random.shuffle(order)
        done_in_pass = (step - (ep - 1) * per_pass) if (a.resume and ep == R0["epoch"]) else 0
        if a.resume and ep == R0["epoch"] and R0.get("order_ids"):
            pos = {r["id"]: k for k, r in enumerate(sure)}
            order = [pos[i] for i in R0["order_ids"]]

            done_in_pass = 0
            logw(dict(resume_order=R0["order_info"], first_ids=R0["order_ids"][:8]))
        for b0 in range(0, len(order), a.batch):
            if b0 < done_in_pass * a.batch:
                continue
            if step >= steps or stop:
                break
            if (out / "STOP").exists():
                stop = "STOP file"
                break
            idx = order[b0:b0 + a.batch]
            midx = [i for i in idx if MRT_ROW[i]]   # only these are sampled / rewarded (all of idx without the flags)
            t0 = time.time()
            try:
                groups, t_samp, t_rew, rew_cpu, gold_info = [], 0.0, 0.0, [], []
                if a.sample_batch_images and not a.mle_only and midx:
                    ts = time.time()
                    imgs_ = [load_img(sure[i]["image"]) for i in midx]
                    cand_b = sample_batch(imgs_)
                    t_samp += time.time() - ts
                for k_i, i in enumerate(midx):
                    if a.mle_only:   # --mle_only (step 3 distillation): no sampling / reward / MRT, the label MLE only
                        break
                    if a.sample_batch_images:
                        img, cands = imgs_[k_i], cand_b[k_i]
                    else:
                        img = load_img(sure[i]["image"])
                        ts = time.time()
                        cands = sample(img)
                        t_samp += time.time() - ts
                    uniq = {}
                    for sq, cx in cands:
                        uniq.setdefault(sq, cx)
                    seqs = list(uniq)
                    tr = time.time()
                    rr = rewards([(gold[i], uniq[s]) for s in seqs])
                    t_rew += time.time() - tr
                    rew_cpu += [x[2] for x in rr]
                    byseq = {s: x for s, x in zip(seqs, rr)}
                    raft_seq = None
                    right_frac = sum(byseq[sq][1]["exact"] for sq, _ in cands) / len(cands)
                    if a.raft_weight > 0 and 0 < right_frac <= a.raft_max_frac:   # --raft_max_frac: only the images still hard
                        right = [sq for sq, x in zip(seqs, rr) if x[1]["exact"] and x[3] != "gold"]
                        if len(right) == 1:
                            raft_seq = right[0]
                        elif right:
                            enc.eval(); dec.eval()
                            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                                lpr = seq_logp(img, right).float()
                            enc.train(); dec.train()
                            raft_seq = right[int(lpr.argmax())]
                    raft_check = None if raft_seq is None else dict(reward=byseq[raft_seq][0], exact=byseq[raft_seq][1]["exact"],
                                                                     cx=(uniq[raft_seq] or "")[:60], n_right=len(right),
                                                                     right_frac=round(right_frac, 3))
                    keys16 = [byseq[sq][3] for sq, _ in cands]
                    gadd = False
                    if a.gold_in_group:
                        gseq, gok, glen = gold_sequence(i, img)
                        gold_info.append(dict(id=sure[i]["id"], len=glen, tokens_match=gok))
                        gold_info[-1]["in_samples"] = gseq in seqs
                        if gseq not in seqs:   # the gold reading, reward 1 (it is the gold); not counted in the sample stats
                            seqs = seqs + [gseq]
                            gadd = True
                            rr = rr + [(1.0, dict(exact=1.0, atoms=1.0, attach=1.0, brackets=1.0, valid=1.0), 0.0, "gold")]
                    groups.append(dict(i=i, img=img, seqs=seqs, gold_added=gadd, raft_seq=raft_seq, raft_check=raft_check, right_frac=right_frac, any_right=right_frac > 0, r=[x[0] for x in rr], exact=[x[1]["exact"] for x in rr],
                                       n_struct=len({k for k in keys16 if k is not None}) + (1 if None in keys16 else 0),
                                       invalid=sum(1 for sq, cx in cands if cx is None or not byseq[sq][1]["valid"]) / len(cands),
                                       overlong=sum(1 for sq, _ in cands if len(sq) >= MAX_LEN - 2) / len(cands)))
                ttr = time.time()
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mle_idx = list(idx) + [i for i in idx if a.small_mle_weight > 1 and sure[i]["category"] == "small"
                                           for _ in range(a.small_mle_weight - 1)]
                    # --hard_mle_weight K: rows none of whose samples is exact get K times the MLE weight
                    hard_rows = [g["i"] for g in groups if a.hard_mle_weight > 1 and not any(g["exact"][:len(g["exact"]) - (1 if g.get("gold_added") else 0)])]
                    mle_idx += [i for i in hard_rows for _ in range(a.hard_mle_weight - 1)]
                    _, images, refs = bms_collate([ds[i] for i in mle_idx])
                    feats, hiddens = enc(images.to(dev))
                    losses = crit(dec(feats, hiddens, refs), refs)
                    mle = sum(losses.values())
                mle.backward()
                g_mle = [p.grad.detach().clone() if p.grad is not None else None for p in params]
                gn_mle = float(torch.sqrt(sum((g.float() ** 2).sum() for g in g_mle if g is not None)))
                mrt, effs, skipped = mrt_backward(groups, a.mrt_per_group)
                gn_mrt = float(torch.sqrt(sum(((p.grad.float() - (g0.float() if g0 is not None else 0)) ** 2).sum()
                                              for p, g0 in zip(params, g_mle) if p.grad is not None)))
                del g_mle
                raft_nll, raft_rows = raft_backward(groups)
                loss_val = float(mle.detach()) + a.w_mrt * float(mrt.detach()) + (a.raft_weight * raft_nll if raft_nll else 0.0)
                if not math.isfinite(loss_val):
                    stop = f"non-finite loss {loss_val}"
                    break
                gn = torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                sched.step()
                if a.mrt_per_group:
                    torch.cuda.empty_cache()
            except torch.cuda.OutOfMemoryError as e:
                stop = f"out of memory: {str(e)[:120]}"
                break
            t_train = time.time() - ttr
            step += 1
            seen += len(idx)
            last_beat[0] = time.time()
            allr = [x for g in groups for x in g["r"]]
            interval_rewards += allr
            rec = dict(step=step, epoch=ep, images_seen=seen, images=len(idx), ids=[sure[i]["id"] for i in idx],reward_mean=float(np.mean(allr)) if allr else None,
                       reward_max_mean=float(np.mean([max(g["r"]) for g in groups])) if groups else None,
                       reward_std_mean=float(np.mean([np.std(g["r"]) for g in groups])) if groups else None,
                       share_exact=float(np.mean([e for g in groups for e in g["exact"]])) if groups else None,
                       distinct=float(np.mean([len(g["seqs"]) for g in groups])) if groups else None, skipped_groups=skipped,
                       distinct_structures=float(np.mean([g["n_struct"] for g in groups])) if groups else None,
                       invalid_share=round(float(np.mean([g["invalid"] for g in groups])), 4) if groups else None,
                       overlong_share=round(float(np.mean([g["overlong"] for g in groups])), 4) if groups else None,
                       reward_spread_mean=round(float(np.mean([max(g["r"]) - min(g["r"]) for g in groups])), 4) if groups else None,
                       eff_candidates=round(float(np.mean(effs)), 3) if effs else None,
                       mle=float(mle.detach()), mrt=float(mrt.detach()), alpha=a.alpha, w_mrt=a.w_mrt, grad_norm=float(gn),
                       grad_norm_mle=round(gn_mle, 4), grad_norm_mrt_weighted=round(gn_mrt, 4),
                       lr=sched.get_last_lr()[0], sec=round(time.time() - t0, 2), sec_sampling=round(t_samp, 2),
                       sec_reward=round(t_rew, 2), reward_cpu_per_candidate=round(float(np.mean(rew_cpu)), 4) if rew_cpu else None,
                       sec_train=round(t_train, 2), sec_per_image=round((time.time() - t0) / len(idx), 2),
                       gpu_alloc_gib=round(torch.cuda.memory_allocated() / 2**30, 2),
                       gpu_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       decode_failed=len(ERRS), first_decode_error=ERRS[0] if ERRS else None,
                       reward_timeouts=list(TIMEOUTS), gold_in_group=gold_info or None,
                       mle_rows=len(mle_idx), hard_rows=len(hard_rows), gold_logp=list(LPLOG) or None,
                       raft_rows=raft_rows, raft_nll=raft_nll, images_with_right_sample=sum(1 for g in groups if g.get("any_right")),
                       right_frac=[round(g["right_frac"], 3) for g in groups],
                       raft_check=[g["raft_check"] for g in groups if g.get("raft_check")] if a.raft_weight > 0 and step <= 3 else None,
                       mrt_ids=[sure[g["i"]]["id"] for g in groups],
                       mle_only_ids=[sure[i]["id"] for i in idx if not MRT_ROW[i]] or None,
                       degenerate_samples=len(DEG))
            ERRS.clear()
            DEG.clear()
            TIMEOUTS.clear()
            LPLOG.clear()
            logw(rec)
            # ---- monitor every eval_every images
            if a.eval_every and monitor and seen // a.eval_every > (seen - len(idx)) // a.eval_every:
                m = greedy_monitor(f"img{seen}")
                mon.append(m)
                interval_means.append(float(np.mean(interval_rewards)) if interval_rewards else None)
                interval_rewards = []
                logw(dict(monitor=m, step=step, images_seen=seen, interval_group_reward=interval_means[-1]))
                if a.run:
                    if (m["reward"], m["exact"]) > best:
                        best = (m["reward"], m["exact"])
                        save("mrt_best_monitor.pth", dict(monitor=m))
                    below = below + 1 if monitor_drop(mon[0]["exact"], m["exact"]) else 0
                    if below >= 2:
                        stop = f"monitor exact {m['exact']} more than 5 points below its start {mon[0]['exact']} at two evals in a row"
                    im = [x for x in interval_means if x is not None]
                    # the group-reward rule stops only when the monitor greedy reward is also below its start;
                    # --no_group_stop drops the rule
                    if (not a.no_group_stop and len(im) >= 4 and im[-1] < im[-2] < im[-3] < im[-4]
                            and m["reward"] < mon[0]["reward"]):
                        stop = f"mean group reward fell at 3 evals in a row: {im[-4:]} and monitor reward {m['reward']} < start {mon[0]['reward']}"
            # a checkpoint every --ckpt_every images (mrt_img{N}.pth); only the latest keeps the optimizer
            if a.run and a.ckpt_every and seen // a.ckpt_every > (seen - len(idx)) // a.ckpt_every:
                save(f"mrt_img{seen}.pth")
                if last_img_ckpt[0]:
                    ck_ = torch.load(out / last_img_ckpt[0], map_location="cpu", weights_only=False)
                    for k_ in ("optimizer", "scheduler"):
                        ck_.pop(k_, None)
                    torch.save(ck_, out / last_img_ckpt[0])
                    del ck_
                    logw(dict(optimizer_removed_from=last_img_ckpt[0]))
                last_img_ckpt[0] = f"mrt_img{seen}.pth"
            if a.smoke and step >= 2:
                break
        if stop:
            break
        if not a.smoke:
            m = greedy_monitor(f"ep{ep}") if monitor else None
            if m:
                mon.append(m)
                logw(dict(monitor=m, step=step, images_seen=seen, end_of_pass=ep))
            if a.run:
                save(f"mrt_ep{ep}.pth", dict(monitor=m))
                if m and (m["reward"], m["exact"]) > best:
                    best = (m["reward"], m["exact"])
                    save("mrt_best_monitor.pth", dict(monitor=m))
    if stop:
        logw(dict(stop=stop, step=step, images_seen=seen))
        if a.run:
            save("mrt_stopped.pth", dict(stop=stop))
    POOL[0].close()
    logw(dict(done=True, stop=stop, steps=step, images_seen=seen, sec=round(time.time() - t_run, 1),
              gpu_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2), monitor=mon))


if __name__ == "__main__":
    main()
