"""Scoring with the development rules, used by the reward (reward.py).

Wraps polymer_eval.evaluate.score_item (open chain ends drawn as carbons are read as open ends) and applies the rules through
wrappers of its own: a generic R group outside every bracket is an open end (r_end.py), the repeat units of a network are
trimmed to their main chain (net_cut.py; forgiving: each level keeps the better of with / without the rule), onium text
groups (onium.py), dative bonds as single bonds (dative_single.py), the architecture on two axes (arch2axis.py). The same
rules are built into polymer_eval as flags; those flags are switched off at import (scorer_pin.py), so that every rule is
applied exactly once. score_dev(gold_row, reading, alts, broad, net_cut) -> scores of one item.
"""
import argparse, csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # the repository root
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from polymer_eval.evaluate import score_item, load_alts  # noqa: E402
from polymer_eval import polymer as P  # noqa: E402
sys.path.insert(0, str(HERE))
import r_end  # noqa: E402
import net_cut as NC  # noqa: E402
import onium  # noqa: E402
import scorer_pin as SP  # noqa: E402

# polymer_eval has NET_CUT / R_END_BROAD / ONIUM on by default. The rules are applied here by this file's own wrappers
# (--broad on every item, --net-cut, --onium), so the three flags are switched off at import, before anything is scored;
# --onium switches ONIUM on and installs its labels up front.
SCORER = SP.pin(net_cut=False, r_end_broad=False, onium=False)
DEV_FLAGS = {"broad": False, "net_cut": False, "onium": False, "small_star_r": False, "arch_2axis": False, "dative_single": False, "dev_abbrev": False,
             "dev_siosi": False, "text_charge": False,
             "full_needs_core": False}
_MARK = P._mark_r_groups


def _mark_small_star_r(m):
    """the scorer's _mark_r_groups, then every remaining bare dummy (no R label, no isotope) becomes the generic R [1*]"""
    m = _MARK(m)
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0 and not P._r_label(a):
            a.SetIsotope(1)
    return m


def _mark_small_star_r_on(inner, m):
    """the same rule on top of another wrapper (r_end broad installed first)"""
    m = inner(m)
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0 and not P._r_label(a):
            a.SetIsotope(1)
    return m


def set_arch_2axis(on):
    """ARCH_2AXIS: the architecture level on two axes, topology x homo|copolymer (arch2axis.py); explicit switch,
    recorded in scorer_record()"""
    DEV_FLAGS["arch_2axis"] = bool(on)
    return DEV_FLAGS["arch_2axis"]


def set_dative_single(on):
    """DATIVE_AS_SINGLE: every dative bond of the gold
    and of the reading becomes SINGLE before comparing (dative_single.py: the scorer's Chem calls run unchanged, then the
    arrows they made are undone), every level, small molecules too. Explicit switch, default off, once per process
    before scoring; recorded in scorer_record()"""
    import arch2axis  # noqa: F401  (its namespace copy must exist before the proxy goes in)
    import dative_single as DSG
    if on:
        DSG.install()
    else:
        DSG.uninstall()
    DEV_FLAGS["dative_single"] = DSG.installed()
    return DEV_FLAGS["dative_single"]


# DEV_ABBREV: text abbreviations added to the scorer's SUPERATOMS at run time (keys already present are never touched; off
# removes exactly the keys this added).
DEV_ABBREV = {"NBoc": "NC(=O)OC(C)(C)C", "NBOC": "NC(=O)OC(C)(C)C"}
_ABBREV_ADDED = []


def set_dev_abbrev(on):
    """explicit switch; returns the keys added to SUPERATOMS (recorded in scorer_record())"""
    for k in _ABBREV_ADDED:
        P.SUPERATOMS.pop(k, None)
    _ABBREV_ADDED.clear()
    if on:
        for k, v in DEV_ABBREV.items():
            if k not in P.SUPERATOMS:
                P.SUPERATOMS[k] = v
                _ABBREV_ADDED.append(k)
    DEV_FLAGS["dev_abbrev"] = bool(on)
    return list(_ABBREV_ADDED)


# polymer_eval's ABBREV_SIOSI / TEXT_CHARGE (switched off by scorer_pin) are switched on explicitly here; default off.
def set_dev_siosi(on):
    """Si(OSiMe3)3 / Si(OTMS)3 ... text group = tris(trimethylsiloxy)silyl (main ABBREV_55); returns the flag"""
    if hasattr(P, "ABBREV_SIOSI"):
        P.ABBREV_SIOSI = bool(on)
        P._abbrev55_sync()
        DEV_FLAGS["dev_siosi"] = bool(on)
    elif on:
        raise SystemExit("polymer_eval has no ABBREV_SIOSI")
    return DEV_FLAGS["dev_siosi"]


def set_full_needs_core(on):
    """polymer_full also needs core = True. The check of polymer_eval is switched on
    for its own scoring steps, and score_dev applies it once more after its own net_cut / arch2axis steps; default off."""
    if hasattr(P, "FULL_NEEDS_CORE"):
        P.FULL_NEEDS_CORE = bool(on)
    elif on:
        raise SystemExit("polymer_eval has no FULL_NEEDS_CORE")
    DEV_FLAGS["full_needs_core"] = bool(on)
    return DEV_FLAGS["full_needs_core"]


def set_text_charge(on):
    """a generic dummy labelled X- / A- / Y+ / R+ carries charge -1 / +1 like [*-] / [*+] (main TEXT_CHARGE)"""
    if hasattr(P, "TEXT_CHARGE"):
        P.TEXT_CHARGE = bool(on)
        DEV_FLAGS["text_charge"] = bool(on)
    elif on:
        raise SystemExit("polymer_eval has no TEXT_CHARGE")
    return DEV_FLAGS["text_charge"]


def set_small_star_r(on):
    """explicit switch (default off) for the small-molecule bare-'*' = R rule; recorded in scorer_record()"""
    DEV_FLAGS["small_star_r"] = bool(on)
    return DEV_FLAGS["small_star_r"]
P.OPEN_CH3_ENDS = True
GOLD = {}        # development sets (name -> gold csv); not part of this repository
ALT_FILE = ROOT / "gold_alt_dev.csv"
OUT3 = {"A2-0080", "A3-0112", "A2-0051"}
NET_LEVELS = ("sru", "end_groups", "architecture", "polymer_full")
_ONIUM = {"keys": None, "clash": None}


def set_onium(on):
    """on -> polymer.ONIUM on and the onium labels installed now, before any scoring (only keys not yet
    in SUPERATOMS; their number is returned); off -> ONIUM off and no onium label left in SUPERATOMS. Returns the number of
    onium labels in SUPERATOMS (0 when off)."""
    global SCORER
    want = onium.labels()
    _ONIUM["clash"] = sorted(k for k in want if k in P.SUPERATOMS) if on and not SP.onium_keys_present() else []
    SCORER = SP.pin(net_cut=False, r_end_broad=False, onium=on)
    DEV_FLAGS["onium"] = bool(on)
    n = SP.onium_keys_present()
    _ONIUM["keys"] = n if on else None
    assert (n > 0) == bool(on), (on, n)
    return n


def scorer_record():
    """What to print at the top of every output and store in every summary.json."""
    return dict(scorer=SCORER, main_flags_note="NET_CUT / R_END_BROAD of polymer_eval are always off here; the development rules come from this file",
                dev_flags=dict(DEV_FLAGS), onium_keys_in_SUPERATOMS=SP.onium_keys_present())


def official_items(sets=("dev1", "dev2")):
    out = []
    for d in sets:
        for g in csv.DictReader(open(GOLD[d], encoding="utf-8")):
            if not (g.get("gold_smiles") and g.get("category") in ("polymer", "small")):
                continue
            if score_item(g, None, [], True)[0] != g["category"] or (g["category"] == "polymer" and g["id"] in OUT3):
                continue
            out.append((d, g))
    return out


def score_dev(g, cx, alts, broad=False, net_cut=False):
    """(levels dict, net_cut_used: bool). Broad is installed around the call only (on every item, small molecules too)."""
    assert not P.NET_CUT and not P.R_END_BROAD, "main flags must stay pinned off in dev scoring"
    DEV_FLAGS["broad"], DEV_FLAGS["net_cut"] = bool(broad), bool(net_cut)
    if broad:
        r_end.install("broad")
    if DEV_FLAGS["dative_single"]:   # re-patch any scorer module imported since the switch
        import dative_single as DSG
        DSG.install()
    ssr = DEV_FLAGS["small_star_r"] and g.get("category") == "small"
    if ssr:
        prev = P._mark_r_groups
        P._mark_r_groups = lambda m_: _mark_small_star_r_on(prev, m_)
    try:
        try:
            s = score_item(g, cx, alts, True)[1] if cx else {}
        except Exception:
            s = {}
        used = False
        trim = None
        if net_cut and cx and g.get("architecture") == "network":
            gcx, ch_g = NC.apply(g["gold_smiles"])
            pcx, ch_p = NC.apply(cx)
            trim = (gcx, pcx)
            a2 = [NC.apply(a)[0] for a in alts]
            try:
                t = score_item(dict(g, gold_smiles=gcx), pcx, a2, True)[1]
            except Exception:
                t = {}
            gained = [k for k in NET_LEVELS if t.get(k) and not s.get(k)]
            if gained:
                s = dict(s, **{k: bool(s.get(k)) or bool(t.get(k)) for k in NET_LEVELS})
                used = True
        if DEV_FLAGS["arch_2axis"] and g.get("category") == "polymer" and cx and s:
            import arch2axis as A2
            ok = A2.arch_ok(g["gold_smiles"], cx, g.get("architecture", ""), g.get("sequence", ""))
            if ok is False and trim is not None:   # net_cut forgives -> the trimmed pair counts too
                ok = A2.arch_ok(trim[0], trim[1], g.get("architecture", ""), g.get("sequence", ""))
            s = A2.apply(s, ok)
        if DEV_FLAGS["full_needs_core"] and s.get("polymer_full") and s.get("core") is not True:
            s = dict(s, polymer_full=False)   # for dev: completely correct needs a correct core (last step)
        return s, used
    finally:
        if ssr:
            P._mark_r_groups = prev
        if broad:
            r_end.uninstall()


def right(g, s):
    return bool(s.get("polymer_full")) if g["category"] == "polymer" else bool(s.get("exact"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--broad", action="store_true")
    ap.add_argument("--net-cut", action="store_true")
    ap.add_argument("--onium", action="store_true")
    ap.add_argument("--small-star-r", action="store_true")
    ap.add_argument("--arch-2axis", action=argparse.BooleanOptionalAction, default=True,
                    help="ARCH_2AXIS: architecture as topology x homo|copolymer; on by default (--no-arch-2axis = one class)")
    ap.add_argument("--dative-single", action="store_true", help="DATIVE_AS_SINGLE: dative bonds -> single, gold and reading")
    ap.add_argument("--dev-abbrev", action="store_true", help="DEV_ABBREV: NBoc / NBOC = NHBoc")
    ap.add_argument("--dev-siosi", action="store_true", help="Si(OSiMe3)3 text group (default off)")
    ap.add_argument("--text-charge", action="store_true", help="X- / Y+ label = charged dummy (default off)")
    ap.add_argument("--full-needs-core", action="store_true", help="polymer_full also needs a correct core (default off)")
    ap.add_argument("--reading", action="append", required=True, help="dev1=FILE.jsonl / dev2=FILE.jsonl")
    a = ap.parse_args()
    files = dict(x.split("=", 1) for x in a.reading)
    n_on = set_onium(a.onium)
    set_small_star_r(a.small_star_r)
    set_arch_2axis(a.arch_2axis)
    set_dative_single(a.dative_single)
    set_dev_abbrev(a.dev_abbrev)
    set_dev_siosi(a.dev_siosi)
    set_text_charge(a.text_charge)
    set_full_needs_core(a.full_needs_core)
    DEV_FLAGS.update(broad=a.broad, net_cut=a.net_cut)
    print(SP.header("dev_score") + " | dev flags " + json.dumps(DEV_FLAGS))
    alts = load_alts(str(ALT_FILE))
    rd = {d: {json.loads(l)["id"]: json.loads(l) for l in open(f, encoding="utf-8") if l.strip()} for d, f in files.items()}
    pol = sml = n_pol = n_sml = 0
    used = []
    for d, g in official_items(tuple(files)):
        p = rd[d].get(g["id"]) or {}
        cx = p.get("cxsmiles") or p.get("smiles")
        s, u = score_dev(g, cx, alts.get(g["id"], []), a.broad, a.net_cut)
        if g["category"] == "polymer":
            n_pol += 1
            pol += right(g, s)
        else:
            n_sml += 1
            sml += right(g, s)
        if u:
            used.append(f"{d}:{g['id']}")
    print(json.dumps(dict(scorer_record(), broad=a.broad, net_cut=a.net_cut, onium=a.onium, onium_keys_added=n_on,
                          onium_keys_already_present=_ONIUM["clash"] if a.onium else None, polymers=f"{pol} / {n_pol}", small=f"{sml} / {n_sml}",
                          net_cut_gained=used), indent=1))


if __name__ == "__main__":
    main()
