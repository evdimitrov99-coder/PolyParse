"""Which answers to accept automatically: no sanity flag (polymer_eval/sanity.py) and model confidence
at least a threshold. Prints, per threshold, how many answers are accepted and how many of them are
right, so a threshold can be picked on the dev set for a wanted precision.

usage: python -m polymer_eval.accept --runs RUN_DIR --pred RUN_DIR/MODEL.jsonl --model MODEL
"""
import argparse, csv, json

from .sanity import check


def accepted(o: dict, threshold: float) -> bool:
    return not check(o.get("smiles"), o.get("graph")) and (o.get("confidence") or 0) >= threshold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    sc = {r["id"]: r for r in csv.DictReader(open(f"{a.runs}/scores.csv", encoding="utf-8")) if r["model"] == a.model}
    preds = [json.loads(l) for l in open(a.pred, encoding="utf-8")]
    for cat, levels in (("polymer", ["core", "sru", "architecture", "polymer_full"]), ("small", ["exact", "core"])):
        items = [(o, sc[o["id"]]) for o in preds if o["id"] in sc and sc[o["id"]]["category"] == cat]
        print(f"\n{cat} (n={len(items)})  threshold | accepted | " + " | ".join(levels))
        for t in (0.0, 0.5, 0.7, 0.8, 0.85, 0.9):
            acc = [r for o, r in items if accepted(o, t)]
            if not acc:
                continue
            cells = " | ".join(f"{100 * sum(r[l] == 'True' for r in acc) / len(acc):.0f}%" for l in levels)
            print(f"  {t:.2f} | {len(acc)} ({100 * len(acc) / len(items):.0f}%) | {cells}")
        all_ = [r for _, r in items]
        print("  all  | " + str(len(all_)) + " | " + " | ".join(f"{100 * sum(r[l] == 'True' for r in all_) / len(all_):.0f}%" for l in levels))


if __name__ == "__main__":
    main()
