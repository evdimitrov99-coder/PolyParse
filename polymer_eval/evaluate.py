"""Score every model run in a folder against a manifest.

usage: python -m polymer_eval.evaluate --manifest gold.csv --runs RUN_DIR [--open-ch3-ends]
Manifest columns: id, image, gold_smiles (SMILES / CXSMILES), category (polymer / small / markush / not_structure),
optional architecture, sequence, arch_not_drawn (true = the drawing cannot show its architecture; only valid / exact / core /
core_capped are scored, reported in the category row "polymer_arch_not_drawn").
RUN_DIR holds one <model>.jsonl per model (lines with id and smiles or cxsmiles). Writes RUN_DIR/scores.csv (one row per
item and model) and RUN_DIR/summary.csv / .md. --open-ch3-ends applies the drawing conventions for open chain ends.
"""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

from .score import score, with_alts

LEVELS = ["valid", "exact", "core", "core_capped", "sru", "end_groups", "architecture", "polymer_full"]


_SHA = {}
# Second accepted golds: a table with the columns id, alt_smiles, decided_by, decided_at, reason.
# A reading passes a level when it matches the gold or any alt for that id (best per level).
GOLD_ALT = Path(__file__).resolve().parents[1] / "data/gold_alt.csv"


FROZEN = Path(__file__).resolve().parents[1] / "docs/FROZEN.json"  # record of a frozen benchmark, when present
_BENCH = ("BM-", "BA-")


def bench_alt_sha1(rows) -> str:
    """sha1 of the benchmark (BM/BA) rows of gold_alt.csv, sorted and serialised: FROZEN records it, so dev alts can
    be added freely while any change to a benchmark alt after the freeze is refused."""
    import hashlib
    keep = sorted(json.dumps({k: (r.get(k) or "").strip() for k in ("id", "alt_smiles", "decided_by", "decided_at", "reason")},
                             sort_keys=True) for r in rows if r["id"].startswith(_BENCH))
    return hashlib.sha1(chr(10).join(keep).encode("utf-8")).hexdigest()


def load_alts(path, bench: bool = False, frozen_path=FROZEN) -> dict:
    """{id: [alt_smiles, ...]}. A missing file is a warning (an error for a benchmark manifest). After the freeze
    (docs/FROZEN.json with frozen_at and gold_alt_bench_sha1): a BM/BA alt without decided_at or decided after
    frozen_at is refused, and a benchmark run is refused when the BM/BA rows' sha1 differs from FROZEN's."""
    import sys
    out = {}
    if not path:
        return out
    if not Path(path).exists():
        if bench:
            raise SystemExit(f"gold_alt file {path} is missing: a benchmark run needs it")
        print(f"warning: gold_alt file {path} not found; scoring against the gold only", file=sys.stderr)
        return out
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    frozen = json.load(open(frozen_path, encoding="utf-8")) if frozen_path and Path(frozen_path).exists() else None
    if frozen:
        fa = frozen.get("frozen_at", "")
        late = [r["id"] for r in rows if r["id"].startswith(_BENCH)
                and (not (r.get("decided_at") or "").strip() or (fa and r["decided_at"].strip() > fa))]
        if late:
            raise SystemExit(f"gold_alt: benchmark alts without decided_at or decided after the freeze ({fa}): {late}")
        if bench and frozen.get("gold_alt_bench_sha1") and bench_alt_sha1(rows) != frozen["gold_alt_bench_sha1"]:
            raise SystemExit("gold_alt: the benchmark rows changed since the freeze (sha1 differs from FROZEN)")
    for r in rows:
        if (r.get("alt_smiles") or "").strip():
            out.setdefault(r["id"], []).append(r["alt_smiles"].strip())
    return out


def _sha1_of(path):
    import hashlib
    if path not in _SHA:
        _SHA[path] = hashlib.sha1(open(path, "rb").read()).hexdigest()
    return _SHA[path]


def _wilson(k: int, n: int, z: float = 1.96) -> str:
    """95% Wilson interval of a proportion, as "lo-hi%"."""
    if not n:
        return ""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return f"{100 * max(0, c - h):.0f}-{100 * min(1, c + h):.0f}%"


def _score_as_set(g: dict, pred, alts: list):
    """One item under the current polymer.OPEN_CH3_ENDS setting: (category row, scores, matched, by_level)."""
    cat = g.get("category", "")
    if cat == "polymer" and str(g.get("arch_not_drawn", "")).strip().lower() in ("true", "1", "yes"):
        # the drawing cannot show its architecture (dendrimer without brackets, a bracket
        # around a whole ring, a star with R arms): only the structure itself is scored, in its own row
        s = score(g["gold_smiles"], pred, cat, "")
        s.update(sru=None, end_groups=None, architecture=None, polymer_full=None)
        cat = "polymer_arch_not_drawn"
    else:
        s = score(g["gold_smiles"], pred, cat, g.get("architecture", ""))
    post = None
    from . import polymer
    if polymer.ARCH_2AXIS and cat == "polymer" and pred:
        # the architecture level is topology x homo|copolymer (arch2axis)
        # and polymer_full is recomputed with it, here, under the current OPEN_CH3_ENDS setting and for the gold and each
        # alt alike, so the open-ch3 merge, the alts and the network (net_cut) retry cover it like every other
        # level. Until this fix it ran once after the merge, with OPEN_CH3_ENDS already back off.
        from . import arch2axis as A2
        tag, seq = g.get("architecture", ""), g.get("sequence", "")
        post = lambda gold, t: A2.apply(t, A2.arch_ok(gold, pred, tag, seq)) if t else t
        s = post(g["gold_smiles"], s)
    s, matched, by_level = with_alts(s, alts, pred, g.get("category", ""),
                                     "" if cat == "polymer_arch_not_drawn" else g.get("architecture", ""),
                                     structure_only=cat == "polymer_arch_not_drawn", post=post)
    return cat, s, matched, by_level


NET_LEVELS = ("sru", "end_groups", "architecture", "polymer_full")


def score_item(g: dict, pred, alts: list, open_ch3_ends: bool = False):
    """One item scored with the rules that are switched on in polymer_eval.polymer:
    - polymer.R_END_BROAD: r_end.install("broad") around the whole item, gold and reading alike, for items whose manifest
      category is polymer only (in a Markush drawing R is a scheme variable);
    - polymer.NET_CUT: a gold whose architecture is 'network' is scored again with every SRU of gold, alts and reading trimmed
      to its main chain (net_cut.apply); the levels sru, end_groups, architecture and polymer_full each keep the better of the
      two (forgiving); valid, exact, core and core_capped are those of the unchanged item.
    polymer.ONIUM acts inside polymer._expand_superatoms.
    The broad R-end rule only forgives: a polymer item is scored with the rule and without it (net_cut included in both)
    and each level takes the better of the two, as for open-ch3-ends; by_level gains "<level>=r_end_off" for a level only the scoring without the rule passes."""
    from . import polymer
    if not (polymer.R_END_BROAD and g.get("category") == "polymer"):
        return _full_needs_core(*_score_item_rules(g, pred, alts, open_ch3_ends, broad=False))
    cat, s, matched, by_level = _score_item_rules(g, pred, alts, open_ch3_ends, broad=True)
    _, t, _, _ = _score_item_rules(g, pred, alts, open_ch3_ends, broad=False)
    gained = [k for k in LEVELS if t.get(k) and not s.get(k)]
    s = dict(s, **{k: None if s.get(k) is None and t.get(k) is None else bool(s.get(k)) or bool(t.get(k)) for k in LEVELS})
    by_level = ";".join(x for x in [by_level] + [f"{k}=r_end_off" for k in gained] if x)
    return _full_needs_core(cat, s, matched, by_level)


def _full_needs_core(cat, s, matched, by_level):
    """polymer_full also requires core = True. Each single scoring already applies
    it (score.score, arch2axis.apply); this last check holds it for the row after every forgiving merge (open-ch3, R-end,
    net_cut, alts), where the levels are merged one by one."""
    from . import polymer
    if polymer.FULL_NEEDS_CORE and s.get("polymer_full") and s.get("core") is not True:
        s = dict(s, polymer_full=False)
    return cat, s, matched, by_level


def _score_item_rules(g: dict, pred, alts: list, open_ch3_ends: bool, broad: bool):
    """The rules of one item: r_end around the item when broad, then net_cut (forgiving) for a network gold."""
    from . import polymer, r_end, net_cut
    if broad:
        r_end.install("broad")
    try:
        cat, s, matched, by_level = _score_item_a47(g, pred, alts, open_ch3_ends)
        if polymer.NET_CUT and pred and g.get("architecture") == "network":
            gcx, _ = net_cut.apply(g["gold_smiles"])
            pcx, _ = net_cut.apply(pred)
            a2 = [net_cut.apply(a)[0] for a in alts]
            try:
                t = _score_item_a47(dict(g, gold_smiles=gcx), pcx, a2, open_ch3_ends)[1]
            except Exception:
                t = {}
            if [k for k in NET_LEVELS if t.get(k) and not s.get(k)]:
                s = dict(s, **{k: bool(s.get(k)) or bool(t.get(k)) for k in NET_LEVELS})
        # the two-axis architecture is applied inside _score_as_set, so the trimmed network pair above is judged
        # by the two axes too and its architecture / polymer_full enter the forgiving merge
        return cat, s, matched, by_level
    finally:
        if broad:
            r_end.uninstall()


def _score_item_a47(g: dict, pred, alts: list, open_ch3_ends: bool = False):
    """The open-ch3-ends rule only forgives. With the variant on, the item is scored with
    the rule and without it, and each level takes the better of the two. The rule turns a bare carbon just outside a
    main-chain bracket into an open end, in the gold and in the reading alike; next to a real, drawn terminal methyl
    (PEGMA's CH3O, Si-CH3, a bracket shifted by one atom) it removed a real atom and failed a correct reading.
    by_level gains "<level>=ch3_off" for a level that only the scoring without the rule passes, for the audit."""
    from . import polymer
    old = polymer.OPEN_CH3_ENDS
    try:
        polymer.OPEN_CH3_ENDS = bool(open_ch3_ends)
        cat, s, matched, by_level = _score_as_set(g, pred, alts)
        if not open_ch3_ends:
            return cat, s, matched, by_level
        polymer.OPEN_CH3_ENDS = False
        _, t, _, _ = _score_as_set(g, pred, alts)
    finally:
        polymer.OPEN_CH3_ENDS = old
    gained = [k for k in LEVELS if t.get(k) and not s.get(k)]
    s = dict(s, **{k: None if s.get(k) is None and t.get(k) is None else bool(s.get(k)) or bool(t.get(k))
                   for k in LEVELS})
    by_level = ";".join(x for x in [by_level] + [f"{k}=ch3_off" for k in gained] if x)
    return cat, s, matched, by_level


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--min-conf", default="", help="e.g. high: keep only confidently labelled items")
    ap.add_argument("--open-ch3-ends", action="store_true",
                    help="a bare carbon just outside a main-chain bracket counts as an open end (PolymerLit convention); "
                         "it only forgives: a level passes with the rule or without it")
    ap.add_argument("--gold-alt", default="", help="second accepted golds; '' = none")
    a = ap.parse_args()
    gold = {r["id"]: r for r in csv.DictReader(open(a.manifest, encoding="utf-8"))
            if r.get("gold_smiles") and r.get("category") != "not_structure"
            and (not a.min_conf or r.get("gold_conf") == a.min_conf)}
    alts = load_alts(a.gold_alt, bench=any(i.startswith(_BENCH) for i in gold))
    runs = Path(a.runs)
    rows = []
    for f in sorted(runs.glob("*.jsonl")):
        answers = {}
        for line in open(f, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                answers.setdefault(p["id"], p)  # the first answer per item; a repeated line is ignored
        model = f.stem
        stale = [i for i, p in answers.items() if i in gold and gold[i].get("image")
                 and p.get("image_sha1") != _sha1_of(gold[i]["image"])]
        if stale:  # answers made for another version of the image (the set was rebuilt): refuse
            raise SystemExit(f"{f.name}: {len(stale)} answers do not match the current image "
                             f"(e.g. {stale[0]}); run the model again")
        for gid, g in gold.items():  # every gold item for every model: a missing answer is a failure
            p = answers.get(gid, {})
            # MolParser's own CXSMILES drops local <g> repeats; its raw E-SMILES keeps them
            raw = p.get("raw") or ""
            pred = raw if "<sep>" in raw else (p.get("cxsmiles") or p.get("smiles"))
            cat, s, matched, by_level = score_item(g, pred, alts.get(gid, []), a.open_ch3_ends)
            rows.append(dict(id=gid, model=p.get("model", model), category=cat, gold=g["gold_smiles"],
                             pred=pred or "", **{k: s.get(k) for k in LEVELS}, matched=matched,
                             matched_by_level=by_level))
    # the run's settings next to its scores (every number names its variant)
    import subprocess as _sp
    try:
        _commit = _sp.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
        # a scorer file changed and not committed is named, with its sha1, so the meta never
        # credits HEAD with uncommitted code
        _dirty = [ln[3:] for ln in _sp.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True,
                                          cwd=Path(__file__).parent).stdout.splitlines() if ln[:2] != "??"]
        if _dirty:
            import hashlib as _hl
            _root = Path(_sp.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                                 cwd=Path(__file__).parent).stdout.strip())
            _commit += " + uncommitted " + ", ".join(
                f"{f} {_hl.sha1((_root / f).read_bytes()).hexdigest()[:8]}" if (_root / f).exists() else f for f in _dirty)
    except Exception:
        _commit = ""
    json.dump(dict(variant="open-ch3-ends on" if a.open_ch3_ends else "open-ch3-ends off", manifest=str(a.manifest),
                   ch3_rule="forgive only" if a.open_ch3_ends else "",
                   min_conf=a.min_conf, scorer_commit=_commit,
                   gold_alt=a.gold_alt if alts else "", gold_alt_sha1=_sha1_of(a.gold_alt) if alts else "",
                   gold_alt_ids=len(alts)), open(runs / "scores.meta.json", "w", encoding="utf-8"), indent=1)
    with open(runs / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for cat in (r["category"], "all"):
            for k in LEVELS:
                if r[k] is not None:
                    agg[(r["model"], cat)][k].append(bool(r[k]))
    summary = []
    for (model, cat), d in sorted(agg.items()):
        row = dict(model=model, category=cat, n=len(d["valid"]))
        for k in LEVELS:
            row[k] = f"{100 * sum(d[k]) / len(d[k]):.0f}% ({sum(d[k])}/{len(d[k])}; {_wilson(sum(d[k]), len(d[k]))})" if d[k] else ""
        summary.append(row)
    with open(runs / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with open(runs / "summary.md", "w", encoding="utf-8") as f:
        cols = ["model", "category", "n"] + LEVELS
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in summary:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
    print(open(runs / "summary.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
