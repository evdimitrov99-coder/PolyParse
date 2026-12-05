"""Run one OCSR model on a list of structure images.

usage:  python runners/run_ocsr.py MODEL --manifest M.csv --out OUT.jsonl [--ckpt CKPT] [--device cuda|cpu]
MODEL: molscribe_ft (PolyParse: a fine-tuned MolScribe that writes brackets as [Bkt] tokens; --ckpt gives the weights) or one of
the comparison models of the paper (molscribe, polymerscribe, molparser, como, molgrapher, qwen3vl), each in its own
environment with its own code and weights under weights/ and third_party/ (not included).

The manifest is a CSV with at least the columns `id` and `image`. Output: one JSON line per image
{id, model, smiles, cxsmiles, raw, confidence, flags, accept, graph, error, image_sha1}. Nothing is downloaded (HF offline).
Settings of the reader of the paper (set by `polyparse predict`): MS_INPUT_SIZE=768, MS_MAX_LEN=1000, MS_UNDIRECTED_TIE=1,
MS_CLOSED_RING=1, MS_CLOSED_RUN=1; one greedy reading per image.
"""
import argparse, csv, json, os, sys, time, warnings
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
warnings.filterwarnings("ignore")

W = Path(__file__).resolve().parents[1] / "weights"
ACCEPT_CONF = 0.5  # a reading with no flag of the automatic checks and at least this confidence is accepted


def molscribe(paths, dev, bs=32):
    from molscribe import MolScribe
    m = MolScribe(str(W / "MolScribe/swin_base_char_aux_1m680k.pth"), device=dev)
    for i in range(0, len(paths), bs):
        for o in m.predict_image_files(paths[i:i + bs], return_confidence=True):
            yield dict(smiles=o.get("smiles"), raw=o.get("smiles"), confidence=o.get("confidence"))


def molscribe_ft(paths, dev, bs=32, ckpt=None):
    """A fine-tuned MolScribe that also writes brackets ([Bkt] atoms) and copolymer words: its graph
    is turned into CXSMILES with SRU Sgroups by train/ms_graph.py (not MolScribe's own SMILES)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from molscribe import MolScribe
    from molscribe.utils import FORMAT_INFO
    from train.ms_graph import to_cxsmiles
    # record cap of greedy decoding (MolScribe: 480 tokens); 1000, as in train/finetune.py.
    # MS_MAX_LEN=480 gives the old behaviour.
    for _k in ("chartok_coords", "atomtok_coords"):
        FORMAT_INFO[_k]["max_len"] = int(os.environ.get("MS_MAX_LEN", "1000"))
    names = ["", "single", "double", "triple", "aromatic", "solid wedge", "dashed wedge",
             "bracket in", "bracket out", "bracket shared"]
    import torch
    head = [v for k, v in torch.load(ckpt, map_location="cpu", weights_only=False)["decoder"].items()
            if k.endswith("edges.mlp.2.weight")]
    os.environ["MS_EDGE_CLASSES"] = str(head[0].shape[0]) if head else "7"  # widened bracket head: 10
    size = int(os.environ.get("MS_INPUT_SIZE", "0"))
    if size:  # build the Swin encoder for another input size (window 12: 384 or 768 work in timm 0.4.12)
        import timm
        # patch once: after an error the runner calls this function again, and a second wrapper passed img_size twice
        # (every item after the first error failed with "multiple values for keyword argument 'img_size'")
        orig = getattr(timm, "_ms_orig_create_model", timm.create_model)
        timm._ms_orig_create_model = orig
        timm.create_model = lambda name, **kw: orig(name, **dict(kw, img_size=size)) if name.startswith("swin") else orig(name, **kw)
        import molscribe.model as mm
        mm.timm.create_model = timm.create_model
    m = MolScribe(ckpt, device=dev)
    # A degenerate graph of 200+ bare '*' atoms in a dense clique (written for some cyclic drawings) makes MolScribe's own graph -> SMILES step (RDKit, chemistry._convert_graph_to_smiles) crash the
    # process (access violation). That step only fills the informational "raw" field; the reading itself is ms_graph's
    # CXSMILES. Graphs with more than STAR_CAP bare '*' atoms skip it ("<invalid>"). Before this, no stored reading had more
    # than 88 (about 991,000 graphs checked), so every earlier reading is unchanged.
    import molscribe.interface as _itf
    _conv, STAR_CAP = _itf.convert_graph_to_smiles, 150

    def _safe_conv(coords, symbols, edges, images=None, num_workers=16):
        bad = [sum(1 for x in s_ if x == "*") > STAR_CAP for s_ in symbols]
        if not any(bad):
            return _conv(coords, symbols, edges, images=images, num_workers=num_workers)
        keep = [i for i, b in enumerate(bad) if not b]
        sub = _conv([coords[i] for i in keep], [symbols[i] for i in keep], [edges[i] for i in keep],
                    images=[images[i] for i in keep] if images is not None else None, num_workers=num_workers) if keep else ([], [], 0.0)
        smi, mol = ["<invalid>"] * len(bad), [""] * len(bad)   # MolScribe returns (smiles list, molblock list, mean success)
        for k, i in enumerate(keep):
            smi[i], mol[i] = sub[0][k], sub[1][k]
        print(f"skipped MolScribe SMILES conversion for {sum(bad)} graph(s) with > {STAR_CAP} bare '*'", file=sys.stderr)
        return smi, mol, float(sub[2]) * len(keep) / len(bad)
    _itf.convert_graph_to_smiles = _safe_conv
    print(f"reader transform input size: {size or 384}", file=sys.stderr)
    if size:
        from molscribe.dataset import get_transforms
        m.transform = get_transforms(size, augment=False)
    if os.environ.get("MS_PAD_SQUARE") == "1":
        # white margins to a square (after MolScribe's white crop) instead of the resize stretching wide drawings
        import albumentations as A
        import cv2
        from albumentations.pytorch import ToTensorV2
        from molscribe.augment import CropWhite
        sz = size or 384
        m.transform = A.Compose([CropWhite(pad=5), A.LongestMaxSize(sz),
                                 A.PadIfNeeded(sz, sz, border_mode=cv2.BORDER_CONSTANT, value=(255, 255, 255)),
                                 A.ToGray(p=1), A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                                 ToTensorV2()], keypoint_params=A.KeypointParams(format="xy", remove_invisible=False))

    pad_k = float(os.environ.get("MS_TEST_PAD_K", "0") or 0)
    if pad_k and pad_k != 1.0:
        # MS_PAD: after CropWhite(pad=5) and before Resize, pad white on all four sides so the
        # canvas is k times wider and k times higher, drawing centred, no resampling before the Resize (reader only)
        import albumentations as A
        import cv2
        from molscribe.augment import CropWhite

        class PadK(A.ImageOnlyTransform):
            def __init__(self, k):
                super().__init__(always_apply=True, p=1.0)
                self.k = k

            def apply(self, img, **params):
                h, w = img.shape[:2]
                H, W = int(round(h * self.k)), int(round(w * self.k))
                top, left = (H - h) // 2, (W - w) // 2
                return cv2.copyMakeBorder(img, top, H - h - top, left, W - w - left, cv2.BORDER_CONSTANT,
                                          value=(255, 255, 255))
        ts = list(m.transform.transforms)
        i = next(j for j, t in enumerate(ts) if isinstance(t, CropWhite))
        m.transform = A.Compose(ts[:i + 1] + [PadK(pad_k)] + ts[i + 1:],
                                keypoint_params=A.KeypointParams(format="xy", remove_invisible=False))
        print(f"MS_TEST_PAD_K={pad_k}: white padding after CropWhite, before Resize", file=sys.stderr)

    clean = os.environ.get("MS_CLEAN") == "1"

    def load(p):
        import cv2
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        if clean:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from runners.clean import keep_structure
            img = keep_structure(img)
        return img

    from polymer_eval.sanity import check

    def record(o):
        symbols = [a["atom_symbol"] for a in o["atoms"]]
        n = len(symbols)
        e = [[0] * n for _ in range(n)]
        for b in o["bonds"]:
            u, v = b["endpoint_atoms"]
            t = names.index(b["bond_type"])
            e[u][v], e[v][u] = t, (11 - t if t > 4 else t)
        try:
            cx = to_cxsmiles(symbols, e, [[a["x"], a["y"]] for a in o["atoms"]])
        except Exception as ex:
            return dict(smiles=None, raw=o.get("smiles"), error=f"graph: {ex}", confidence=o.get("confidence"),
                        flags=["unreadable"])
        graph = dict(symbols=symbols, coords=[[a["x"], a["y"]] for a in o["atoms"]],
                     bonds=[[*b["endpoint_atoms"], b["bond_type"]] for b in o["bonds"]])
        flags = check(cx, graph)
        return dict(smiles=cx, cxsmiles=cx, raw=o.get("smiles"), confidence=o.get("confidence"), flags=flags,
                    accept=not flags and (o.get("confidence") or 0) >= ACCEPT_CONF, graph=graph)

    # MS_SAMPLES=k: when the greedy answer has a sanity flag, decode k more times with sampling
    # (temperature MS_TEMP, top 5 tokens) and keep the first unflagged answer (MolScribe's own beam
    # search returns nothing: "out-dated" in its code)
    k_samples = int(os.environ.get("MS_SAMPLES", "0"))
    # MS_ORACLE=k: also decode every drawing k times with sampling and keep all k answers in "samples"
    # (oracle@k: is the right answer among them)
    k_oracle = int(os.environ.get("MS_ORACLE", "0"))
    temp = [0.0]
    if k_samples or k_oracle:
        import molscribe.model as mm
        G = mm.GreedySearch

        class Sampled(G):
            def __init__(self, *a, sampling_temp=0.0, keep_topk=1, **kw):
                super().__init__(*a, sampling_temp=temp[0], keep_topk=5 if temp[0] else 1, **kw)
        mm.GreedySearch = Sampled
    tta = []
    if os.environ.get("MS_TTA") == "1":
        import albumentations as A
        import cv2
        from albumentations.pytorch import ToTensorV2
        from molscribe.augment import CropWhite
        tail = [A.Resize(size or 384, size or 384), A.ToGray(p=1),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()]
        kp = A.KeypointParams(format="xy", remove_invisible=False)
        tta = [A.Compose([CropWhite(pad=40)] + tail, keypoint_params=kp),  # a wider white margin
               A.Compose([A.Rotate(limit=(3, 3), border_mode=cv2.BORDER_CONSTANT, value=(255, 255, 255), p=1.0),
                          CropWhite(pad=5)] + tail, keypoint_params=kp),
               A.Compose([A.Rotate(limit=(-3, -3), border_mode=cv2.BORDER_CONSTANT, value=(255, 255, 255), p=1.0),
                          CropWhite(pad=5)] + tail, keypoint_params=kp),
               A.Compose([CropWhite(pad=5), A.GaussianBlur(blur_limit=(3, 3), p=1.0)] + tail, keypoint_params=kp)]
    for i in range(0, len(paths), bs):
        imgs = [load(p) for p in paths[i:i + bs]]
        temp[0] = 0.0
        recs = [record(o) for o in m.predict_images(imgs, return_atoms_bonds=True, return_confidence=True)]
        if k_samples:
            torch.manual_seed(i)
            for k in range(k_samples):
                todo = [j for j, r in enumerate(recs) if r.get("flags")]
                if not todo:
                    break
                temp[0] = float(os.environ.get("MS_TEMP", "0.7"))
                outs = m.predict_images([imgs[j] for j in todo], return_atoms_bonds=True, return_confidence=True)
                for j, o in zip(todo, outs):
                    r = record(o)
                    if not r.get("flags"):
                        r["sample"] = k + 1
                        recs[j] = r
        if k_oracle:
            torch.manual_seed(10_000 + i)
            temp[0] = float(os.environ.get("MS_TEMP", "0.7"))
            for _ in range(k_oracle):
                outs = m.predict_images(imgs, return_atoms_bonds=True, return_confidence=True)
                for j, o in enumerate(outs):
                    r = record(o)
                    recs[j].setdefault("samples", []).append(
                        dict(smiles=r.get("smiles"), confidence=r.get("confidence"), flags=r.get("flags")))
            temp[0] = 0.0
        if tta:  # the same drawing with a white margin, slightly turned, slightly softer: keep the majority answer
            base = m.transform
            views = [recs]
            for t in tta:
                m.transform = t
                views.append([record(o) for o in m.predict_images(imgs, return_atoms_bonds=True, return_confidence=True)])
            m.transform = base
            from runners.vote import agree
            for j in range(len(recs)):
                cands = [v[j] for v in views]
                ans = [c.get("smiles") or "" for c in cands]
                support = [sum(agree(ans[a], ans[b]) for b in range(len(ans)) if b != a) for a in range(len(ans))]
                best = max(range(len(ans)), key=lambda a: (support[a], -a))  # ties: the plain reading
                recs[j] = dict(cands[best], tta_view=best, tta_support=support[best])
        yield from recs


def polymerscribe(paths, dev, bs=16):
    """PolymerScribe (Coley/Olsen group, MIT; github.com/zhengkaitu/PolymerScribe at 18de9ba): a MolScribe
    fork with a bracket head. It writes a molfile with SRU Sgroups; RDKit turns it into CXSMILES."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "PolymerScribe"))
    from molscribe import MolScribe
    from rdkit import Chem
    m = MolScribe(str(W / "PolymerScribe/best.pth"), device=dev)
    for p in paths:
        try:
            o = m.predict_image_file(p, return_atoms_bonds=False, return_confidence=False)
            mb = o.get("molfile")
            mol = Chem.MolFromMolBlock(mb, sanitize=False) if mb else None
            if mol is not None:
                try:
                    Chem.SanitizeMol(mol)
                except Exception:
                    mol.UpdatePropertyCache(strict=False)
            cx = Chem.MolToCXSmiles(mol) if mol is not None else None
            yield dict(smiles=cx, cxsmiles=cx, raw=mb)
        except Exception as e:
            yield dict(smiles=None, raw=None, error=repr(e)[:300])


def molparser(paths, dev, bs=64):
    from molparser import MolParser
    p = MolParser(molparser_model_path=str(W / "MolParser-Mobile-V2"), max_length=384, device=str(dev))
    for i in range(0, len(paths), bs):
        for r in sorted(p.parse(paths[i:i + bs], rec_only=True), key=lambda r: r.input_index):
            yield dict(smiles=r.smi, cxsmiles=r.cxsmiles, raw=r.esmi, markush=r.markush, sru=r.sru)


def como(paths, dev, bs=32):
    import como as C
    m = C.load_model(str(W / "COMO/models/tanimoto/final.pth"), device=str(dev))
    for i in range(0, len(paths), bs):
        for s, conf in C.predict_batch(m, paths[i:i + bs], return_confidence=True):
            yield dict(smiles=s, raw=s, confidence=conf)


def ocsrglyph(paths, dev, bs=1):
    from glyph.ocsr.predict import OCSRPredictor
    p = OCSRPredictor(str(W / "OCSRGlyph/model.pth"), device=str(dev))
    for x in paths:
        s = p.predict(x)
        yield dict(smiles=s, raw=s)


def markushglyph(paths, dev, bs=1):
    from glyph.markush.inference import MarkushPredictor
    p = MarkushPredictor(checkpoint=str(W / "MarkushGlyph"), base_model=str(W / "Qwen3.5-2B-Base"), device=str(dev))
    for x in paths:
        cx = p.predict(x).cxsmiles
        yield dict(smiles=cx.split(" |")[0] if cx else None, cxsmiles=cx, raw=cx)


def molgrapher(paths, dev, bs=50):
    # PaddleOCR (abbreviation reading inside MolGrapher) keeps its small models in the project
    os.environ.setdefault("PADDLE_OCR_BASE_DIR", str(W.parent / ".cache" / "paddleocr"))
    from molgrapher.models.molgrapher_model import MolgrapherModel
    m = MolgrapherModel(dict(visualize=False, force_cpu=dev.type != "cuda", chunk_size=bs,
                             force_no_multiprocessing=True, num_processes_mp=1))
    for i in range(0, len(paths), bs):
        chunk = paths[i:i + bs]
        anns = m.predict_batch(chunk)
        by_name = {Path(a.get("file-info", {}).get("filename", "")).name: a for a in anns}
        for k, x in enumerate(chunk):
            a = by_name.get(Path(x).name) or (anns[k] if len(anns) == len(chunk) else {})
            yield dict(smiles=a.get("smi"), raw=a.get("smi"), confidence=a.get("conf"))


def _sha1(path):
    """Fingerprint of the image the answer belongs to (evaluate.py refuses answers for other images)."""
    import hashlib
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


def qwen3vl(paths, dev, bs=1, ckpt=None):
    """Qwen3-VL-8B-Instruct as a general vision-language baseline (runners/vlm.py: prompt and brace notation)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from runners.vlm import qwen3vl as run
    yield from run(paths, dev, weights=ckpt)


MODELS = dict(molscribe=molscribe, molscribe_ft=molscribe_ft, polymerscribe=polymerscribe, molparser=molparser, como=como, ocsrglyph=ocsrglyph, markushglyph=markushglyph,
              molgrapher=molgrapher, qwen3vl=qwen3vl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vram-gb", type=float, default=7.0, help="hard cap; the extraction shares the card")
    ap.add_argument("--batch", type=int, default=0, help="0 = the model's default")
    ap.add_argument("--resume", action="store_true", help="skip ids already in --out and append")
    ap.add_argument("--ckpt", default=None, help="molscribe_ft: the fine-tuned checkpoint (.pth)")
    ap.add_argument("--name", default=None, help="model name written in the output (default: the model)")
    a = ap.parse_args()

    import torch
    if a.device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_gb * 2**30 / total))
        torch.cuda.reset_peak_memory_stats()
    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8")))
    done = set()
    if a.resume and Path(a.out).exists():
        done = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8") if l.strip()}
    rows = [r for r in rows if r["id"] not in done]
    paths = [r["image"] for r in rows]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    kw = dict(bs=a.batch) if a.batch else {}
    if a.ckpt:
        kw["ckpt"] = a.ckpt
    start = lambda k: MODELS[a.model](paths[k:], torch.device(a.device), **kw)

    t0 = time.time()
    n_err = 0
    with open(a.out, "a" if a.resume else "w", encoding="utf-8") as f:
        it = start(0)
        for k, r in enumerate(rows):
            t = time.time()
            try:
                o = next(it)
                o.setdefault("error", None)
            except StopIteration:
                o = dict(error="model returned fewer results than images")
            except Exception as e:  # keep going: one bad image must not stop the run
                o, n_err = dict(error=repr(e)[:300]), n_err + 1
                it = start(k + 1)
            o.update(id=r["id"], model=a.name or a.model, sec=round(time.time() - t, 3), image_sha1=_sha1(r["image"]))
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
            f.flush()  # a native crash (segfault in RDKit/Indigo code) loses nothing written so far
    dt = time.time() - t0
    info = dict(model=a.name or a.model, n=len(rows), errors=n_err, sec=round(dt, 1), img_per_s=round(len(rows) / max(dt, 1e-9), 2))
    if a.device == "cuda":
        info["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    _mg = sys.modules.get("train.ms_graph")
    if _mg is not None:  # ms_graph UNDIRECTED_TIE: the flag this reading used, and the code
        import hashlib
        info["undirected_tie"] = bool(getattr(_mg, "UNDIRECTED_TIE", False))
        info["closed_ring"] = bool(getattr(_mg, "CLOSED_RING", False))  # ms_graph CLOSED_RING
        info["closed_run"] = bool(getattr(_mg, "CLOSED_RUN", False))  # ms_graph CLOSED_RUN
        info["ms_graph_sha1"] = hashlib.sha1(open(_mg.__file__, "rb").read()).hexdigest()
    json.dump(info, open(a.out + ".timing.json", "w"), indent=1)
    print(json.dumps(info), file=sys.stderr)


if __name__ == "__main__":
    main()
