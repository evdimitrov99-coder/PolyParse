"""Precision at coverage: sort a model's answers by its own confidence and report how often the most
confident X% are right (repeat unit, architecture, all correct). Shows whether "I am sure" can be
trusted, which matters more for data extraction than the average.

usage: python -m polymer_eval.confidence --runs RUN_DIR --model MODEL [--category polymer]
(needs <runs>/scores.csv from polymer_eval.evaluate and <runs>/<model>.jsonl with a confidence field)
"""
import argparse, csv, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--category", default="polymer")
    a = ap.parse_args()
    conf = {}
    for l in open(Path(a.runs) / f"{a.model}.jsonl", encoding="utf-8"):
        o = json.loads(l)
        if o.get("confidence") is not None:
            conf[o["id"]] = float(o["confidence"])
    rows = [r for r in csv.DictReader(open(Path(a.runs) / "scores.csv", encoding="utf-8"))
            if r["model"] == a.model and r["category"] == a.category and r["id"] in conf]
    rows.sort(key=lambda r: -conf[r["id"]])
    levels = ["sru", "architecture", "polymer_full", "core"] if a.category == "polymer" else ["exact", "core"]
    print(f"{a.model} {a.category}: n={len(rows)}")
    print("coverage | min conf | " + " | ".join(levels))
    for cov in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
        k = max(1, round(cov * len(rows)))
        top = rows[:k]
        cells = [f"{100 * sum(r[l] == 'True' for r in top) / k:.0f}%" for l in levels]
        print(f"{int(cov * 100)}% ({k}) | {conf[top[-1]['id']]:.2f} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
