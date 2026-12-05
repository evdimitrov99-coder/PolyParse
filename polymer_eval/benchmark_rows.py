"""Summary rows of one benchmark part from the per-item scores (scores.csv of polymer_eval.evaluate):

- every item counts 1 (the numbers of the paper): polymers read completely correctly, with a correct core and a correct
  loose core, small molecules read exactly, as k / N with a bootstrap and a Wilson interval;
- Part A weighted by cell (--cell-pool, --topup-screen): a ratio estimate over cells = caption stratum x source group (MDPI,
  other CC BY, not openly licensed), each cell weighted by its share of the candidate pools of the original design and
  estimated from every screened crop of the cell;
- Part A by publisher group and for the original sample alone; items without brackets ("fully drawn") apart.
A manifest that mixes Part A (BM-) and Part B (BA-) items is refused: the parts are never pooled.

usage: python -m polymer_eval.benchmark_rows --scores RUN/scores.csv --manifest gold.csv --variant "open-ch3-ends on"
    --bench-meta metadata.csv [--report selection_report.json replace_report.json --cell-pool pool_by_cell.json
    --topup-screen DIR]
"""
import argparse, csv, json, re
from collections import defaultdict
from pathlib import Path


def _rate(rows, level):
    v = [r[level] == "True" for r in rows if r.get(level) not in ("", None, "None")]
    return (sum(v), len(v))


HEADLINE_54 = "unweighted, every item counts 1"
WEIGHTED_36 = "weighted by cell (stratum x source group; ratio estimator)"


def wilson(k, n, z=1.959964):
    """95 % Wilson score interval of k / n (None when n = 0)."""
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(0.0, c - h), min(1.0, c + h)


def boot_ci(v, draws=2000, seed=0):
    """95 % percentile bootstrap interval of the mean of the 0 / 1 list v, resampling items (as ratio_row does)."""
    if not v:
        return None
    import random as _r
    R_ = _r.Random(seed)
    m = sorted(sum(R_.choice(v) for _ in v) / len(v) for _ in range(draws))
    return m[int(0.025 * len(m))], m[int(0.975 * len(m)) - 1]


def unweighted_row(rows):
    """Every item counts 1. rows = one model's scores rows of one part. Polymer levels over every polymer
    item (an empty cell counts as not right, as in the "all categories" row); small exact over every small item."""
    pol = [r for r in rows if r["category"] == "polymer"]
    small = [r for r in rows if r["category"] == "small"]
    out = dict(n_polymer=len(pol), n_small=len(small))
    fmt = lambda c: f"{c[0]:.3f}-{c[1]:.3f}" if c else ""
    for name, level, sel in (("polymer_full", "polymer_full", pol), ("core_strict", "core", pol),
                             ("core_capped", "core_capped", pol), ("small_exact", "exact", small)):
        v = [int(r.get(level) == "True") for r in sel]
        k, n = sum(v), len(v)
        out[name] = round(k / n, 4) if n else ""
        out["k_" + name] = k
        out["ci95_" + name] = fmt(boot_ci(v))
        out["wilson95_" + name] = fmt(wilson(k, n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--report", nargs="*", default=[], help="selection_report.json and replace_report_*.json: pools summed")
    ap.add_argument("--variant", required=True, choices=["open-ch3-ends on", "open-ch3-ends off"],
                    help="the variant the scores were made with (named on every row)")
    ap.add_argument("--cell-pool", help="{stratum: {mdpi, other_ccby, paywalled}} pool sizes (crops)")
    ap.add_argument("--topup-screen", help="the top-up screening folder (screen_manifest + decisions)")
    ap.add_argument("--bench-meta", nargs="*", default=None,
                    help="benchmark metadata tables (.parquet or .csv: item_id, publisher, doi, stratum, public, topup, licence_class, screen_id)")
    a = ap.parse_args()
    if bool(a.cell_pool) != bool(a.topup_screen):
        raise SystemExit("refused: --cell-pool and --topup-screen go together")
    man = {}
    for r in csv.DictReader(open(a.manifest, encoding="utf-8")):
        man[r.get("id") or r.get("item_id")] = r
    meta = Path(a.scores).with_name("scores.meta.json")
    if not meta.exists():
        raise SystemExit("refused: no scores.meta.json next to the scores (re-run polymer_eval.evaluate)")
    rec = json.load(open(meta, encoding="utf-8")).get("variant")
    if rec != a.variant:
        raise SystemExit(f"refused: --variant {a.variant!r} but the scores were made with {rec!r}")
    # benchmark ids: every id must be in the current benchmark manifest (a dropped item is refused, not counted), and
    # publisher, DOI and stratum come from there when the gold file (gold.csv) does not carry them
    if any(str(i).startswith(("BM-", "BA-")) for i in man):
        import pandas as pd
        cur = {}
        for f in (a.bench_meta or []):
            f = Path(f)
            if f.exists():
                bm = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
                for c_, d_ in (("topup", False), ("licence_class", ""), ("screen_id", "")):  # Part A only
                    if c_ not in bm:
                        bm[c_] = d_
                bm = bm[["item_id", "publisher", "doi", "stratum", "public", "topup", "licence_class", "screen_id"]]
                for _, b_ in bm.iterrows():
                    cur[b_["item_id"]] = b_
        missing = sorted(i for i in man if i not in cur)
        if missing:
            raise SystemExit(f"refused: {len(missing)} ids are not in the current benchmark manifest (e.g. {missing[:3]})")
        for i, r in man.items():
            for col in ("publisher", "doi", "stratum"):
                if not r.get(col):
                    r[col] = cur[i][col] or ""
            r.setdefault("public", str(cur[i]["public"]))  # Part B "public only" row
            r["topup"] = str(cur[i]["topup"]).lower() in ("true", "1")
            r["licence_class"] = cur[i]["licence_class"] or ""
            r["screen_id"] = cur[i]["screen_id"] or ""
    parts = {str(i)[:3] for i in man}
    if "BM-" in parts and "BA-" in parts:
        raise SystemExit("refused: the manifest mixes Part A (BM-) and Part B (BA-) items; parts are never pooled")
    by_model = defaultdict(list)
    for r in csv.DictReader(open(a.scores, encoding="utf-8")):
        if r["id"] in man:
            by_model[r["model"]].append(r)
    graded = {}
    gp = Path(a.scores).with_name("graded.csv")
    if gp.exists():
        for r in csv.DictReader(open(gp, encoding="utf-8")):
            graded[(r["model"], r["id"])] = r
    pool = defaultdict(int)  # candidate pool per stratum, summed over the original and the replacement pools
    for rp in a.report:
        for st, k in json.load(open(rp, encoding="utf-8")).get("pool_by_stratum", {}).items():
            pool[st] += int(k)
    out = []
    frac = lambda k, n: round(k / n, 4) if n else ""  # an empty cell (n = 0) stays blank
    for model, rows in sorted(by_model.items()):
        def cell(name, sel, polymer_levels=True):
            # polymer levels only on polymer items whose architecture is drawn (evaluate files the others under
            # polymer_arch_not_drawn); exact and graded over every item of the row; each value with its n
            pol = [r for r in sel if r["category"] == "polymer"] if polymer_levels else []
            # exact (the small-molecule level) only on the original 300: the top-up holds polymers only
            ex = [r for r in sel if r.get("exact") not in ("", None, "None") and not man[r["id"]].get("topup")]
            g = [float(graded[(model, r["id"])]["bond_f1"]) for r in sel
                 if (model, r["id"]) in graded and graded[(model, r["id"])]["bond_f1"] not in ("", "None")]
            out.append(dict(model=model, variant=a.variant, row=name,
                            polymer_full=frac(sum(r["polymer_full"] == "True" for r in pol), len(pol)) if polymer_levels else "",
                            n_polymer=len(pol) if polymer_levels else "",
                            core_strict=frac(sum(r["core"] == "True" for r in pol), len(pol)) if polymer_levels else "",
                            exact=frac(sum(r["exact"] == "True" for r in ex), len(ex)), n_exact=len(ex),
                            bond_f1=round(sum(g) / len(g), 4) if g else "", n_graded=len(g)))
        out.append(dict(model=model, variant=a.variant, row=HEADLINE_54, **unweighted_row(rows)))
        cell("all categories", rows)
        if parts == {"BA-"}:  # the openly licensed Part B items on their own
            cell("public only", [r for r in rows if str(man[r["id"]].get("public", "")).lower() in ("true", "1")])
        sc = {r["id"]: r for r in rows}
        has_topup = any(m_.get("topup") for m_ in man.values())

        def item_tuple(i_):
            r = sc.get(i_)
            pol = r is not None and r["category"] == "polymer"
            orig = not man[i_].get("topup")  # exact only on the original 300
            return (pol, pol and r["polymer_full"] == "True", pol and r["core"] == "True",
                    orig and r is not None and r.get("exact") not in ("", None, "None"),
                    orig and r is not None and r.get("exact") == "True")

        def ratio_row(name, groups, weight):
            # ratio estimator: group h has n_h screened / labelled items (every category, excluded
            # ones too), m_h polymers and k_h polymers read right; rate = sum W_h k_h / n_h  /  sum W_h m_h / n_h, so
            # a group with few polymers does not get its whole pool share; exact over all items weighted the same way;
            # 95 % bootstrap intervals resampling items within groups (2,000 draws, seed 0)
            import random as _r

            def est(st):
                num = den = numc = ex_n = ex_d = 0.0
                for h, items in st.items():
                    if not items:
                        continue
                    w = weight[h]
                    n_h = len(items)
                    num += w * sum(x[1] for x in items) / n_h
                    numc += w * sum(x[2] for x in items) / n_h
                    den += w * sum(x[0] for x in items) / n_h
                    e = [x for x in items if x[3]]
                    if e:
                        ex_n += w * sum(x[4] for x in e) / len(e)
                        ex_d += w
                return (num / den if den else None, numc / den if den else None, ex_n / ex_d if ex_d else None)
            point = est(groups)
            R_ = _r.Random(0)
            draws = [est({h: [R_.choice(v) for _ in v] for h, v in groups.items() if v}) for _ in range(2000)]
            def ci(k):
                v = sorted(d[k] for d in draws if d[k] is not None)
                return f"{v[int(0.025 * len(v))]:.3f}-{v[int(0.975 * len(v)) - 1]:.3f}" if v else ""
            out.append(dict(model=model, variant=a.variant, row=name,
                            polymer_full=round(point[0], 4) if point[0] is not None else "", n_polymer=sum(x[0] for v in groups.values() for x in v),
                            core_strict=round(point[1], 4) if point[1] is not None else "",
                            exact=round(point[2], 4) if point[2] is not None else "", n_exact=sum(x[3] for v in groups.values() for x in v),
                            bond_f1="", n_graded="", ci95_polymer_full=ci(0), ci95_core_strict=ci(1), ci95_exact=ci(2)))

        if pool:
            # weighted by stratum, original items only (with a top-up this is the "original 300" row)
            tot = sum(pool.values())
            strata = defaultdict(list)
            for i_, m_ in man.items():
                if m_.get("stratum") in pool and not m_.get("topup"):
                    strata[m_["stratum"]].append(item_tuple(i_))
            ratio_row("original 300, weighted by stratum (ratio estimator)" if has_topup else
                      "weighted by stratum (ratio estimator)", strata, {h: pool[h] / tot for h in pool})
        if a.cell_pool:
            # cells = stratum x source group, weighted by the original design's pool shares
            import pandas as pd
            cp = json.load(open(a.cell_pool, encoding="utf-8"))
            ctot = sum(int(k) for g in cp.values() for k in g.values())
            cw = {(h, g): int(k) / ctot for h, gs in cp.items() for g, k in gs.items() if int(k)}
            cells = defaultdict(list)
            bad = []
            for i_, m_ in man.items():
                key = (m_.get("stratum"), m_.get("licence_class"))
                if key in cw:
                    cells[key].append(item_tuple(i_))
                elif str(i_).startswith("BM-"):
                    bad.append(i_)
            if bad:
                raise SystemExit(f"refused: {len(bad)} Part A items without a weighted cell (e.g. {bad[:3]})")
            sd = Path(a.topup_screen)
            sm = pd.read_parquet(sd / "screen_manifest.parquet", columns=["screen_id", "stratum", "licence_class"])
            dec = {}
            for line in open(sd / "decisions.jsonl", encoding="utf-8"):
                ev = json.loads(line)
                if ev.get("event") == "tag":
                    dec.setdefault(ev["screen_id"], []).append(ev["tag"])
                elif ev.get("event") == "undo" and dec.get(ev["screen_id"]):
                    dec[ev["screen_id"]].pop()
            final = {k: v[-1] for k, v in dec.items() if v}
            if len(final) != len(sm):
                raise SystemExit(f"refused: top-up screening incomplete ({len(final)} of {len(sm)} decided)")
            # every crop screened "polymer" must be a top-up item of this run's manifest, and every top-up item a crop
            # screened "polymer": otherwise a polymer silently drops out of its cell (or a non-polymer enters it)
            screened = {k for k, t in final.items() if t == "polymer"}
            in_run = {m_.get("screen_id"): i_ for i_, m_ in man.items() if m_.get("topup")}
            missing = sorted(screened - set(in_run))
            extra = sorted(i_ for s_, i_ in in_run.items() if s_ not in screened)
            if missing or extra:
                raise SystemExit(f"refused: {len(screened)} crops screened polymer, {len(in_run)} top-up items in the "
                                 f"manifest; screened polymer but not in the run: {missing[:20]}; top-up items not "
                                 f"screened polymer: {extra[:20]}")
            # a top-up item with no scores row for this model would count as a non-polymer in its cell: refused
            # a top-up item excluded after the freeze (manifest category "excluded:...") has no gold and
            # so no scores row for any model; it stays in its cell as a labelled non-polymer, like an excluded original item
            unscored = sorted(i_ for i_, m_ in man.items() if m_.get("topup") and i_ not in sc
                              and not str(m_.get("category", "")).startswith("excluded"))
            if unscored:
                raise SystemExit(f"refused: model {model}: {len(unscored)} top-up items have no scores row "
                                 f"(e.g. {unscored[:20]})")
            for s_ in sm.itertuples(index=False):  # crops screened out: in n_c, no polymer
                if final[s_.screen_id] != "polymer":
                    cells[(s_.stratum, s_.licence_class)].append((False, False, False, False, False))
            ratio_row(WEIGHTED_36, cells, cw)  # kept for the record
            cell("original 300 (unweighted)", [r for r in rows if not man[r["id"]].get("topup")])
        mdpi = lambda m: "multidisciplinary digital" in (m.get("publisher") or "").lower() or (m.get("doi") or "").startswith("10.3390")
        cell("MDPI", [r for r in rows if mdpi(man[r["id"]])])
        cell("other publishers", [r for r in rows if not mdpi(man[r["id"]])])
        for arch in ("dendritic_hyperbranched", "cyclic"):
            sel = [r for r in rows if (man[r["id"]].get("architecture") or man[r["id"]].get("arch_hint") or "") == arch]
            def drawn(r):  # flag first; the bracket test only when the manifest has no flag column
                if "arch_not_drawn" in man[r["id"]]:
                    return str(man[r["id"]]["arch_not_drawn"]).strip().lower() in ("true", "1", "yes")
                return "Sg:n:" not in (man[r["id"]].get("gold_smiles") or "")
            cell(f"{arch} with brackets", [r for r in sel if not drawn(r)])
            cell(f"{arch} fully drawn", [r for r in sel if drawn(r)], polymer_levels=False)
    if not out:
        raise SystemExit("no rows: the scores and the manifest share no item")
    dst = Path(a.scores).with_name("benchmark_rows.csv")
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        fields = list(dict.fromkeys(k for o in out for k in o))
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
