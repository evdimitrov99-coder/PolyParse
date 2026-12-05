"""MolScribe training CSVs from generator batches (the generators write the label as "ms").

usage: python -m train.make_csv --labels BATCH1/labels.jsonl,BATCH2/labels.jsonl --out DATA/name [--val 500]
Writes <out>_train.csv and <out>_val.csv with file_path, SMILES, node_coords, edges (MolScribe's columns; node_coords are
fractions of the image width and height). Labels longer than MAX_LEN output tokens are left out, since a cut label would
teach the model never to stop.
"""
import argparse, csv, json, random
from pathlib import Path

from synth.ms_label import _ATOM, _TOKENS

MAX_LEN = 480


def n_tokens(smiles: str) -> int:
    toks = _TOKENS.findall(smiles)
    return sum(len(t) for t in toks) + 2 * sum(1 for t in toks if _ATOM.match(t)) + 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows, skipped, long_ = [], {}, 0
    for path in a.labels.split(","):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            ms = r.get("ms") or {}
            if "smiles" not in ms:
                key = ms.get("skip", "none")[:40]
                skipped[key] = skipped.get(key, 0) + 1
                continue
            if n_tokens(ms["smiles"]) > MAX_LEN:
                long_ += 1
                continue
            rows.append(dict(image_id=r["id"], file_path=r["image"], SMILES=ms["smiles"],
                             node_coords=json.dumps(ms["coords"]), edges=json.dumps(ms["edges"])))
    random.Random(a.seed).shuffle(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for name, part in (("val", rows[:a.val]), ("train", rows[a.val:])):
        with open(f"{out}_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(part)
    print(f"train {len(rows) - a.val}, val {a.val}, too long {long_}, no label {skipped}")


if __name__ == "__main__":
    main()
