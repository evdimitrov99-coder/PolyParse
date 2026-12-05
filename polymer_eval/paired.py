"""Paired comparison of two models on the same items (exact McNemar test on the discordant pairs).
usage: python -m polymer_eval.paired --runs RUN_DIR --a MODEL_A --b MODEL_B [--category polymer]"""
import argparse, csv
from math import comb


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--category", default="polymer")
    x = ap.parse_args()
    rows = [r for r in csv.DictReader(open(f"{x.runs}/scores.csv", encoding="utf-8")) if r["category"] == x.category]
    by = {}
    for r in rows:
        by.setdefault(r["id"], {})[r["model"]] = r
    levels = ["sru", "architecture", "polymer_full", "core", "end_groups"] if x.category == "polymer" else ["exact", "core"]
    print(f"{x.a} vs {x.b} ({x.category})  level: a-only / b-only / p (exact McNemar)")
    for lv in levels:
        pairs = [(d[x.a][lv] == "True", d[x.b][lv] == "True") for d in by.values() if x.a in d and x.b in d]
        b = sum(1 for p, q in pairs if p and not q)
        c = sum(1 for p, q in pairs if q and not p)
        print(f"  {lv:13s} {b:3d} / {c:3d} / p={mcnemar_p(b, c):.3f}  (n={len(pairs)})")


if __name__ == "__main__":
    main()
