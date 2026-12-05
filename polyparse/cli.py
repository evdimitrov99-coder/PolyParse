"""PolyParse command line (run from the repository root).

  python -m polyparse predict IMAGES... --ckpt model.safetensors --out readings.jsonl
      Reads structure images and writes one JSON line per image: id, smiles (CXSMILES with polymer Sgroups), confidence,
      flags (automatic checks), accept (no flag and confidence >= 0.5), graph (atoms, 2D positions, bonds), image_sha1.
      IMAGES are image files, folders (every .png/.jpg/.jpeg/.tif/.tiff/.bmp inside, not recursive) or a CSV with the
      columns id and image. One cropped structure per image.

  python -m polyparse reproduce --data PolyParse-data --out OUT
      Re-scores the stored readings of all models of the data deposit against the benchmark labels (no model is run and
      no image is needed), writes the per-item scores and the table of the paper, and compares the scores with the
      released ones.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # the repository root (polymer_eval/, runners/, train/ ...)
MOLSCRIBE = ROOT / "third_party" / "MolScribe"     # vendored MolScribe (MIT) with the local changes
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MODELS = ["polyparse", "polymerscribe", "molparser", "como", "molscribe", "molgrapher", "qwen3vl"]
NAMES = {"polyparse": "PolyParse", "polymerscribe": "PolymerScribe", "molparser": "MolParser-Mobile-V2", "como": "COMO",
         "molscribe": "MolScribe", "molgrapher": "MolGrapher", "qwen3vl": "Qwen3-VL-8B"}
LEVELS = [("polymer_full", "Completely correct"), ("sru", "Repeat unit"), ("architecture", "Architecture"),
          ("end_groups", "End groups"), ("core", "Core"), ("core_capped", "Core, loose")]
# settings of the released model: 768-pixel input, up to 1,000 tokens, ring-closing and bracket-side rules of the read-back
READER = {"MS_INPUT_SIZE": "768", "MS_MAX_LEN": "1000", "MS_UNDIRECTED_TIE": "1", "MS_CLOSED_RING": "1", "MS_CLOSED_RUN": "1"}


def _paths():
    for p in (str(MOLSCRIBE), str(ROOT)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)  # ahead of any installed molscribe


def _collect(items):
    rows = []
    for it in items:
        p = Path(it)
        if p.is_dir():
            rows += [(f.stem, str(f.resolve())) for f in sorted(p.iterdir()) if f.suffix.lower() in IMG_EXT]
        elif p.suffix.lower() == ".csv":
            for r in csv.DictReader(open(p, encoding="utf-8")):
                img = Path(r["image"])
                rows.append((r["id"], str((img if img.is_absolute() else p.parent / img).resolve())))
        elif p.is_file():
            rows.append((p.stem, str(p.resolve())))
        else:
            raise SystemExit(f"not found: {it}")
    ids = [i for i, _ in rows]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise SystemExit(f"duplicate image ids (file stems): {dup[:5]}; pass a CSV with unique ids")
    return rows


def predict(a):
    rows = _collect(a.images)
    if not rows:
        raise SystemExit("no images")
    for k, v in READER.items():
        os.environ.setdefault(k, v)
    _paths()
    from polyparse.weights import install_torch_load_hook
    install_torch_load_hook()
    import torch
    dev = a.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    tmp = Path(tempfile.mkdtemp(prefix="polyparse_"))
    try:
        man = tmp / "manifest.csv"
        with open(man, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "image"])
            w.writerows(rows)
        from runners import run_ocsr
        argv = ["run_ocsr", "molscribe_ft", "--manifest", str(man), "--out", a.out, "--ckpt", a.ckpt,
                "--device", dev, "--name", a.name, "--vram-gb", str(a.vram_gb),
                "--batch", str(a.batch or (32 if dev == "cuda" else 4))]
        old, sys.argv = sys.argv, argv
        try:
            run_ocsr.main()
        finally:
            sys.argv = old
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---- re-score the stored readings of the data deposit -----------------------------------------------------------

def _run(cmd, log):
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {' '.join(cmd)}; see {log}")


def score_benchmark(data, out):
    """scores.csv, summary and benchmark_rows.csv for both parts, with and without the drawing conventions"""
    bench, sc = data / "benchmark", data / "benchmark" / "scoring"
    for p in ("A", "B"):
        for v in ("conventions", "strict"):
            d = out / f"part{p}" / v
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
            for m in MODELS:
                shutil.copy(data / "readings" / "benchmark" / f"part{p}" / f"{m}.jsonl", d / f"{m}.jsonl")
            man = bench / f"part{p}" / "gold.csv"
            cmd = [sys.executable, "-m", "polymer_eval.evaluate", "--manifest", str(man), "--runs", str(d)]
            if v == "conventions":
                cmd.append("--open-ch3-ends")
            _run(cmd, d / "evaluate.log")
            var = "open-ch3-ends on" if v == "conventions" else "open-ch3-ends off"
            cmd = [sys.executable, "-m", "polymer_eval.benchmark_rows", "--scores", str(d / "scores.csv"), "--manifest", str(man),
                   "--variant", var, "--bench-meta", str(bench / f"part{p}" / "metadata.csv")]
            if p == "A":
                cmd += ["--report", str(sc / "selection_report.json"), str(sc / "replace_report.json"),
                        "--cell-pool", str(sc / "pool_by_cell.json"), "--topup-screen", str(sc / "topup_screen")]
            _run(cmd, d / "benchmark_rows.log")
            for m in MODELS:
                (d / f"{m}.jsonl").unlink()
            for f in ("evaluate.log", "benchmark_rows.log", "scores.meta.json"):
                (d / f).unlink(missing_ok=True)


def table(out):
    """Table 2 of the paper: polymers with a drawn architecture read correctly at each level, with the drawing conventions"""
    lines = []
    for p in ("A", "B"):
        rows = [r for r in csv.DictReader(open(out / f"part{p}" / "conventions" / "scores.csv", encoding="utf-8")) if r["category"] == "polymer"]
        n = len({r["id"] for r in rows})
        lines += [f"Part {p}, {n} polymers", "", "| Model | " + " | ".join(t for _, t in LEVELS) + " |", "|---|" + "---|" * len(LEVELS)]
        for m in MODELS:
            mine = [r for r in rows if r["model"] == m]
            cells = []
            for k, _ in LEVELS:
                c = sum(r[k] == "True" for r in mine)
                cells.append(f"{c} ({100 * c / n:.0f}%)")
            lines.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def reproduce(a):
    data, out = Path(a.data).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    score_benchmark(data, out)
    t = table(out)
    (out / "table.md").write_text(t, encoding="utf-8")
    print(t)
    ref = data / "scores" / "benchmark"
    if not ref.exists():
        return 0
    diffs = 0
    for p in ("A", "B"):
        for v in ("conventions", "strict"):
            for name in ("scores.csv", "benchmark_rows.csv"):
                x, y = out / f"part{p}" / v / name, ref / f"part{p}" / v / name
                if x.read_bytes().replace(b"\r\n", b"\n") != y.read_bytes().replace(b"\r\n", b"\n"):
                    diffs += 1
                    print(f"differs from the released file: part{p}/{v}/{name}", file=sys.stderr)
    print(f"scores identical to the released ones: {'yes' if not diffs else f'NO ({diffs} files differ)'}")
    return 0 if not diffs else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m polyparse", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="read structure images")
    p.add_argument("images", nargs="+", help="image files, folders, or a CSV with the columns id,image")
    p.add_argument("--ckpt", required=True, help="model.safetensors")
    p.add_argument("--out", required=True, help="output JSONL")
    p.add_argument("--device", default="auto", help="auto (cuda if available), cuda or cpu")
    p.add_argument("--batch", type=int, default=0, help="batch size (default 32 on a GPU, 4 on a CPU)")
    p.add_argument("--name", default="polyparse", help="model name written in the output")
    p.add_argument("--vram-gb", type=float, default=64.0, help="cap on GPU memory (GiB)")
    p.set_defaults(fn=predict)
    r = sub.add_parser("reproduce", help="re-score the stored readings and rebuild the benchmark table")
    r.add_argument("--data", required=True, help="the PolyParse-data folder")
    r.add_argument("--out", required=True, help="output folder")
    r.set_defaults(fn=reproduce)
    a = ap.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
