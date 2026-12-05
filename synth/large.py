"""Large synthetic polymer drawings (60-300 heavy atoms).

Patches the unit tables of synth.arch2 / synth.library in memory (large pendant groups, more arms, more generations) and
reuses the drawing path of synth/arch2_rows.py. A heavy-atom window per shard, long linear / block chains with large repeat
units, hyperbranched fragments and higher dendrimer generations, a near-square canvas (long side 760-1080 px, aspect at
most 2.2) and a token-length filter with the trainer's own count (train/make_csv.n_tokens).

usage (from the repository root, PYTHONHASHSEED=0):
  python -m synth.large shard --part train_100_300 --arch star --n 125 --seed 51001 --lo 100 --hi 300 --out <dir>
-> <out>/<part>/<arch>_<seed>/images/*.png, labels.jsonl (id, image, cxsmiles, architecture, meta, style, ms, heavy, n_tokens)
--arch: linear, star, graft_comb, network, dendritic_hyperbranched, cyclic (the builders above), old (drawings of
synth/generate.py with the large unit tables) or old0 (synth/generate.py with its own unit tables); --lo / --hi: the
heavy-atom window; --budget: seconds after which the shard stops with the drawings it has.
"""
import argparse, json, random, time
from pathlib import Path

from rdkit import Chem
from PIL import Image

import synth.arch2 as A
import synth.library as L
from synth.ms_label import _ATOM, _TOKENS

CAP = 1000  # the token cap of the trainer; rows keep n_tokens so it can be cut lower
MAX_ASPECT = 2.2


def n_tokens(smiles):  # train/make_csv.py
    toks = _TOKENS.findall(smiles)
    return sum(len(t) for t in toks) + 2 * sum(1 for t in toks if _ATOM.match(t)) + 2


def heavy(m):
    return sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1)


# ---- large pendant groups (side chains of vinyl-type units) ----
ESTER_R = {  # R of C(=O)O-R
    "lauryl": "CCCCCCCCCCCC", "stearyl": "CCCCCCCCCCCCCCCCCC", "cetyl": "CCCCCCCCCCCCCCCC", "EH": "CC(CC)CCCC",
    "OEG4": "CCOCCOCCOCCOC", "OEG6": "CCOCCOCCOCCOCCOCCOC", "OEG8OH": "CCOCCOCCOCCOCCOCCOCCOCCO",
    "CB6": "CCCCCCOc1ccc(cc1)-c1ccc(C#N)cc1", "azo6": "CCCCCCOc1ccc(cc1)N=Nc1ccc(OC)cc1",
    "meso11": "CCCCCCCCCCCOc1ccc(cc1)C(=O)Oc1ccc(OC)cc1", "pyrene": "Cc1ccc2ccc3cccc4ccc1c2c34",
    "glucose": "CCOC1OC(CO)C(O)C(O)C1O", "F7": "CCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "Frechet1": "Cc1cc(OCc2ccccc2)cc(OCc2ccccc2)c1", "Percec": "Cc1cc(OCCCCCCCC)c(OCCCCCCCC)c(OCCCCCCCC)c1",
    "carbazole": "CCn1c2ccccc2c2ccccc12", "TMSPMA": "CCC[Si](OC)(OC)OC", "TPE": "c1ccc(cc1)C(=C(c1ccccc1)c1ccccc1)c1ccccc1",
    "coumarin": "CCOc1ccc2C(C)=CC(=O)Oc2c1", "cinnamate": "CCOC(=O)C=Cc1ccccc1", "Boc-amine": "CCCCCCNC(=O)OC(C)(C)C",
    "DMAEMA-C12": "CCN(C)CCCCCCCCCCCC", "solketal": "CC1COC(C)(C)O1", "anthracene": "Cc1c2ccccc2cc2ccccc12",
    "PDMS3": "CCC[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C", "behenyl": "CCCCCCCCCCCCCCCCCCCCCC",
    "naphthalimide": "CCN1C(=O)c2cccc3cccc(C1=O)c23", "biphenyl6": "CCCCCCOc1ccc(cc1)-c1ccc(OC)cc1",
}
AMIDE_R = {  # R of C(=O)N-R
    "dodecyl": "CCCCCCCCCCCC", "Boc-Lys-OMe": "CCCCC(NC(=O)OC(C)(C)C)C(=O)OC", "OEG3": "CCOCCOCCOC",
    "PBA": "c1cccc(c1)B(O)O", "octadecyl": "CCCCCCCCCCCCCCCCCC", "Phe-OMe": "C(Cc1ccccc1)C(=O)OC",
    "glucosamine": "C1C(O)OC(CO)C(O)C1O", "dopamine": "CCc1ccc(O)c(O)c1",
}
STYR_X = {  # X of the para position
    "OEG3": "COCCOCCOCCOC", "OC12": "OCCCCCCCCCCCC", "tBoc": "OC(=O)OC(C)(C)C", "triazole": "Cn1cc(nn1)COCCOCCOC",
    "C8": "CCCCCCCC", "NPh2": "N(c1ccccc1)c1ccccc1", "carbazole": "Cn1c2ccccc2c2ccccc12",
}


def _ok(smi):
    return Chem.MolFromSmiles(smi.replace("[*:1]", "[1*]").replace("[*:2]", "[2*]")) is not None


BIG_A2 = {}  # arch2 format ([1*] head, [2*] tail)
for k, r in ESTER_R.items():
    BIG_A2[f"PMA-{k}"] = f"[1*]CC(C)([2*])C(=O)O{r}"
    BIG_A2[f"PA-{k}"] = f"[1*]CC([2*])C(=O)O{r}"
for k, r in AMIDE_R.items():
    BIG_A2[f"PAm-{k}"] = f"[1*]CC([2*])C(=O)N{r}"
for k, x in STYR_X.items():
    BIG_A2[f"PS-{k}"] = f"[1*]CC([2*])c1ccc({x})cc1"
BIG_A2 = {k: v for k, v in BIG_A2.items() if _ok(v)}
BIG_LIB = {k: v.replace("[1*]", "[*:1]").replace("[2*]", "[*:2]") for k, v in BIG_A2.items()}  # library format

# main-chain units (library format)
CONJ_BIG = {
    "P3DDT": "[*:1]c1cc(CCCCCCCCCCCC)c([*:2])s1", "P3EHT": "[*:1]c1cc(CC(CC)CCCC)c([*:2])s1",
    "PFO": "[*:1]c1ccc2c(c1)C(CCCCCCCC)(CCCCCCCC)c1cc([*:2])ccc1-2",
    "PF-EH": "[*:1]c1ccc2c(c1)C(CC(CC)CCCC)(CC(CC)CCCC)c1cc([*:2])ccc1-2",
    "F8BT": "[*:1]c1ccc2c(c1)C(CCCCCCCC)(CCCCCCCC)c1cc(ccc1-2)-c1ccc([*:2])c2nsnc12",
    "PCDTBT": "[*:1]c1ccc2c(c1)n(C(CCCCCCCC)CCCCCCCC)c1cc(ccc12)-c1ccc(s1)-c1ccc(-c3ccc([*:2])s3)c2nsnc12",
    "PTB7": "[*:1]c1cc2c(OCC(CC)CCCC)c3sc(cc3c(OCC(CC)CCCC)c2s1)-c1sc([*:2])c2c(F)c(C(=O)OCC(CC)CCCC)sc12",
    "DPP3T": "[*:1]c1ccc(s1)C1=C2C(=O)N(CC(CCCCCC)CCCCCCCC)C(=C2C(=O)N1CC(CCCCCC)CCCCCCCC)c1ccc(s1)-c1ccc([*:2])s1",
    "MEH-PPV": "[*:1]C=Cc1cc(OCC(CC)CCCC)c([*:2])cc1OC", "PPE-C12": "[*:1]C#Cc1cc(OCCCCCCCCCCCC)c([*:2])cc1OCCCCCCCCCCCC",
    "TFB": "[*:1]c1ccc2c(c1)C(CCCCCCCC)(CCCCCCCC)c1cc(ccc1-2)-c1ccc(cc1)N(c1ccc([*:2])cc1)c1ccc(cc1)C(C)CC",
    "PBTTT": "[*:1]c1cc(CCCCCCCCCCCCCC)c(s1)-c1cc2sc(cc2s1)-c1sc([*:2])cc1CCCCCCCCCCCCCC",
    "PCPDTBT": "[*:1]c1cc2c(s1)-c1sc(cc1C2(CC(CC)CCCC)CC(CC)CCCC)-c1ccc([*:2])c2nsnc12",
    "PPP-OC6": "[*:1]c1cc(OCCCCCC)c([*:2])cc1OCCCCCC", "PVK-like": "[*:1]c1ccc2c(c1)c1cc([*:2])ccc1n2CC(CC)CCCC",
    "PDI-T": "[*:1]c1ccc(s1)-c1ccc(s1)-c1cc(CCCCCCCC)c([*:2])s1",
}
STEP_BIG = {
    "PSU": "[*:1]Oc1ccc(cc1)C(C)(C)c1ccc(cc1)Oc1ccc(cc1)S(=O)(=O)c1ccc([*:2])cc1",
    "PEEK": "[*:1]Oc1ccc(cc1)Oc1ccc(cc1)C(=O)c1ccc([*:2])cc1",
    "PES": "[*:1]Oc1ccc(cc1)S(=O)(=O)c1ccc([*:2])cc1",
    "Kapton": "[*:1]N1C(=O)c2cc3C(=O)N(C(=O)c3cc2C1=O)c1ccc(cc1)Oc1ccc([*:2])cc1",
    "6FDA-ODA": "[*:1]N1C(=O)c2ccc(cc2C1=O)C(c1ccc2C(=O)N(C(=O)c2c1)c1ccc(cc1)Oc1ccc([*:2])cc1)(C(F)(F)F)C(F)(F)F",
    "PEI-Ultem": "[*:1]N1C(=O)c2ccc(Oc3ccc(cc3)C(C)(C)c3ccc(Oc4ccc5C(=O)N(C(=O)c5c4)c4cccc([*:2])c4)cc3)cc2C1=O",
    "PC": "[*:1]Oc1ccc(cc1)C(C)(C)c1ccc(cc1)OC([*:2])=O",
    "PU-MDI-BDO": "[*:1]C(=O)Nc1ccc(Cc2ccc(NC(=O)OCCCCO[*:2])cc2)cc1",
    "PU-HDI-PEG": "[*:1]C(=O)NCCCCCCNC(=O)OCCOCCOCCO[*:2]", "PA610": "[*:1]NCCCCCCNC(=O)CCCCCCCCC([*:2])=O",
    "PA6T": "[*:1]NCCCCCCNC(=O)c1ccc(cc1)C([*:2])=O", "PBAT": "[*:1]OCCCCOC(=O)c1ccc(cc1)C(=O)OCCCCOC(=O)CCCCC([*:2])=O",
    "PBI": "[*:1]c1nc2ccc(cc2[nH]1)-c1ccc2nc([nH]c2c1)-c1cccc([*:2])c1", "Kevlar": "[*:1]Nc1ccc(NC(=O)c2ccc(cc2)C([*:2])=O)cc1",
    "phenoxy": "[*:1]Oc1ccc(cc1)C(C)(C)c1ccc(OCC(O)C[*:2])cc1", "PBLG": "[*:1]NC(CCC(=O)OCc1ccccc1)C([*:2])=O",
    "PZLL": "[*:1]NC(CCCCNC(=O)OCc1ccccc1)C([*:2])=O", "PEN": "[*:1]OCCOC(=O)c1ccc2cc(ccc2c1)C([*:2])=O",
    "PEF": "[*:1]OCCOC(=O)c1ccc(o1)C([*:2])=O", "PPS-sulfone": "[*:1]Sc1ccc(cc1)S(=O)(=O)c1ccc([*:2])cc1",
    "polyarylate": "[*:1]Oc1ccc(cc1)C(C)(C)c1ccc(cc1)OC(=O)c1cccc(c1)C([*:2])=O",
    "PHU": "[*:1]C(=O)NCCCCCCNC(=O)OCC(O)COc1ccc(cc1)C(C)(C)c1ccc(OCC(O)CO[*:2])cc1",
}
CONJ_BIG = {k: v for k, v in CONJ_BIG.items() if _ok(v)}
STEP_BIG = {k: v for k, v in STEP_BIG.items() if _ok(v)}

_patched = False


def patch(level="big"):
    """Large units into the arch2 / library tables (in memory only). level 'mid' (60-100 atoms) keeps more small units."""
    global _patched
    if _patched:
        return
    _patched = True
    w = 3 if level == "big" else 1
    A.UNITS.update(BIG_A2)
    big = sorted(BIG_A2)
    A.VINYL[:] = A.VINYL + big * w
    A.COMONOMERS[:] = A.COMONOMERS + big * w
    A.STAR_UNITS[:] = A.STAR_UNITS + big * (2 if level == "big" else 1)
    A.CYC_UNITS[:] = A.CYC_UNITS + [u for u in big if u.startswith(("PMA", "PA-", "PS-"))] * (2 if level == "big" else 1)
    A.SIDE[:] = A.SIDE + [(u, ["[1*]Br", "H"]) for u in big][:: (1 if level == "big" else 3)]
    if level == "big":
        A.POLYOLS[:] = A.POLYOLS + ["diPE", "sorbitol", "triPE", "diPE", "triPE", "pentaerythritol", "silicon"]
    A.CYC_LINE["vinyl"].update({k: v for k, v in BIG_A2.items() if k.startswith(("PMA", "PA-", "PS-"))})
    A.CROSSLINKERS[:] = A.CROSSLINKERS + [
        "[1*]OCCOCCOCCOCCOCCOCCO[2*]", "[1*]OCCOc1ccc(cc1)C(C)(C)c1ccc(OCCO[2*])cc1", "[1*]NCCCCCCCCCCCCN[2*]",
        "[1*]OCCCCCCCCCCO[2*]", "[1*]OCCOC(=O)NCCCCCCNC(=O)OCCO[2*]", "[1*]OCCOCCOCCOCCOCCOCCOCCOCCOCCO[2*]",
        "[1*]OCCOC(=O)Nc1ccc(Cc2ccc(NC(=O)OCCO[2*])cc2)cc1", "[1*]NCCOCCOCCOCCN[2*]"] * (2 if level == "big" else 1)
    L.SRUS.update(BIG_LIB)
    L.SRUS.update(CONJ_BIG)
    L.SRUS.update(STEP_BIG)


# ---- extra builders ----
def dendrimer_big(rng):
    """arch2.dendrimer_full with more generations (label = the structure, architecture not drawn)."""
    unit = rng.choice(list(A.DEN_BRANCH))
    end = rng.choice(A.DEN_END[unit])
    if rng.random() < 0.6:
        cname = rng.choice(list(A.DEN_CORE))
        core, k = A.DEN_CORE[cname]
        gen = rng.choice([2, 2, 3, 3, 4])
        smi = core.format(*([A._den(unit, gen, end)] * k))
        kind = "dendrimer"
    else:
        gen = rng.choice([3, 3, 4, 4, 5])
        smi = rng.choice(A.FOCAL) + A._den(unit, gen, end)
        kind = "dendron"
    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError("bad dendrimer")
    return m, "dendritic_hyperbranched", dict(kind="full_dendrimer", sub=kind, unit=unit, gen=gen)


def _hb(unit, rng, depth, ends, p):
    """one branch of an imperfect dendrimer: dendritic (two branches), linear (one branch, one end) or terminal"""
    br = A.DEN_BRANCH[unit]
    if depth == 0 or rng.random() > p:
        return rng.choice(ends)
    r = rng.random()
    a = _hb(unit, rng, depth - 1, ends, p)
    b = _hb(unit, rng, depth - 1, ends, p) if r < 0.6 else rng.choice(ends)
    pair = [a, b]
    rng.shuffle(pair)
    return br.format(*pair)


def hyperbranched_explicit(rng):
    """A hyperbranched polymer drawn atom by atom (dendritic, linear and terminal units mixed, no bracket), as papers
    draw hyperbranched polyglycerol, bis-MPA polyesters or PEI: the label is the structure (architecture not drawn)."""
    unit = rng.choice(list(A.DEN_BRANCH))
    ends = A.DEN_END[unit][:2]
    depth = rng.choice([4, 5, 5, 6])
    if rng.random() < 0.5:
        core, k = A.DEN_CORE[rng.choice(list(A.DEN_CORE))]
        smi = core.format(*[_hb(unit, rng, depth - 1, ends, 0.85) for _ in range(k)])
    else:
        smi = rng.choice(A.FOCAL) + A.DEN_BRANCH[unit].format(_hb(unit, rng, depth, ends, 0.9), _hb(unit, rng, depth, ends, 0.9))
    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError("bad hyperbranched")
    return m, "dendritic_hyperbranched", dict(kind="full_dendrimer", sub="hyperbranched_explicit", unit=unit, gen=depth)


def pick(rng, arch, level):
    if arch == "dendritic_hyperbranched":
        r = rng.random()
        if level == "big":
            return dendrimer_big if r < 0.25 else hyperbranched_explicit
        return dendrimer_big if r < 0.3 else hyperbranched_explicit if r < 0.6 else A.pick_builder(rng, arch)
    return A.pick_builder(rng, arch)


BINS = [(100, 130, 0.3), (130, 160, 0.3), (160, 200, 0.25), (200, 300, 0.15)]


def window(rng, lo, hi):
    """a sub-window of the size range, so sizes spread over it instead of piling up at the lower edge"""
    if lo < 100:
        return (lo, (lo + hi) // 2) if rng.random() < 0.5 else ((lo + hi) // 2, hi)
    b = rng.choices(BINS, [w for _, _, w in BINS])[0]
    return max(lo, b[0]), min(hi, b[1])


def sample_arch(rng, arch, lo, hi, level, tries=400):
    f = None
    for _ in range(tries):
        f = pick(rng, arch, level)
        try:
            m, cx, meta = A.sample2(rng, arch, tries=3, builder=f)
        except Exception:  # noqa: BLE001
            continue
        if lo <= heavy(m) <= hi:
            return m, cx, meta
    raise ValueError("no structure in the size window")


def in_window(rng, fn, lo, hi, quick=40):
    l2, h2 = window(rng, lo, hi)
    try:
        return fn(l2, h2, quick)
    except ValueError:
        return fn(lo, hi, 400)


def sample_linear(rng, lo, hi, tries=400):
    """A long linear chain: block / random / alternating copolymers of large units (vinyl with long side chains,
    conjugated donor-acceptor units, step-growth units), or a homopolymer when one unit is large enough."""
    from synth.generate import CX_FLAGS, _RUnits, linear, ch2_spacer  # noqa: F401
    fam = rng.choices(["vinyl", "conj", "step", "mixed"], [0.4, 0.27, 0.23, 0.1])[0]
    for _ in range(tries):
        if fam == "vinyl":
            pool = sorted(BIG_LIB) * 3 + ["PS", "PMMA", "PnBA", "PtBA", "PNIPAM", "PEG", "PCL", "PLA", "P4VP", "PDMAEMA", "PHEMA"]
        elif fam == "conj":
            pool = sorted(CONJ_BIG) * 2 + sorted(u for u in L.CONJUGATED if u in L.SRUS and "." not in L.SRUS[u])
        elif fam == "step":
            pool = sorted(STEP_BIG)
        else:
            pool = sorted(BIG_LIB) + sorted(CONJ_BIG) + sorted(STEP_BIG) + ["PEG", "PCL", "PLA", "PS", "PDMS"]
        k = rng.choice([1, 2, 2, 3, 3, 4, 5] if fam != "step" else [1, 2, 2, 3, 4])
        units = rng.sample(pool, k) if len(set(pool)) >= k else [rng.choice(pool)]
        if len(set(units)) != len(units):
            continue
        mode = "homo" if k == 1 else rng.choice(["blk", "blk", "blk", "ran", "alt"] if fam != "conj" else ["alt", "ran", "blk"])
        if mode == "alt" and k != 2:
            mode = "ran"
        try:
            m, arch, ends, subs, flips = linear(rng, units, mode, _RUnits(rng, p=0.0))
        except Exception:  # noqa: BLE001
            continue
        if not lo <= heavy(m) <= hi:
            continue
        meta = dict(kind="linear_big", family=fam, units=units, ends=ends, sequence=mode, flipped=flips, subscripts=subs)
        clean = Chem.Mol(m)
        for at in clean.GetAtoms():
            at.ClearProp("tag")
        cx = Chem.MolToCXSmiles(clean, Chem.SmilesWriteParams(), CX_FLAGS)
        return m, cx, dict(meta, architecture=arch)
    raise ValueError("no linear chain in the size window")


def heavy_cx(cx):
    m = Chem.MolFromSmiles(cx.split(" |")[0], sanitize=False)
    return heavy(m) if m is not None else 0


OLD_W = {"star": 34, "graft_comb": 16, "dendritic_hyperbranched": 10, "block": 8, "random_alternating": 5, "network": 5,
         "homopolymer": 3, "cyclic": 2}  # shares of the architectures among the large drawings of synth/generate.py


def old_row(rng, lo, hi, p_lp3=0.45, tries=3000):
    """One drawing of the first generator (synth/generate.py sample_any_once: the scheme style lp3 or the article
    style) whose label has lo..hi heavy atoms; the size is checked before drawing. Returns (image before clutter,
    cxsmiles, architecture, meta, style)."""
    from synth import generate as G
    from synth import lp3_style
    from synth.render_article import draw_article
    target = rng.choices(list(OLD_W), list(OLD_W.values()))[0]
    for _ in range(tries):
        lp3_ok = target in ("homopolymer", "block", "random_alternating", "star", "graft_comb", "cyclic")
        new_kind = target in ("star", "graft_comb") and rng.random() < 0.5
        try:
            if target == "cyclic" or (lp3_ok and not new_kind and (target in ("star", "graft_comb") or rng.random() < p_lp3)):
                spec = G._lp3_sample(rng, target)
                cx = lp3_style.label(spec)
                if not lo <= heavy_cx(cx) <= hi:
                    continue
                img, style = lp3_style.draw(spec, rng)
                return img, cx, target, dict(kind="old_lp3", spec=spec.model_dump(exclude_none=True)), style
            if target in ("homopolymer", "block", "random_alternating"):
                m, arch, meta, subs = G.sample(rng)
                if arch != target:
                    continue
            else:
                from synth.architectures import BUILDERS
                smiles_of = G._RUnits(rng)
                m, arch, meta, subs = rng.choice(BUILDERS[target])(rng, smiles_of)
                if smiles_of.info:
                    meta["r_groups"] = smiles_of.info
            if not lo <= heavy(m) <= hi:
                continue
            img, style = draw_article(m, rng, arch, None)
            clean = Chem.Mol(m)
            for at in clean.GetAtoms():
                at.ClearProp("tag")
            cx = Chem.MolToCXSmiles(clean, Chem.SmilesWriteParams(), G.CX_FLAGS)
            return img, cx, arch, dict(meta, kind="old_article", subscripts=subs), style
        except Exception:  # noqa: BLE001
            continue
    raise ValueError("no old-generator drawing in the size window")


def real_canvas(img, rng):
    """long side 760-1080 px (never enlarged above the drawn size by more than 1.25x)"""
    target = rng.randint(760, 1000)
    f = target / max(img.size)
    if f > 1.25:
        f = 1.25 if max(img.size) * 1.25 >= 520 else f
    if abs(f - 1) < 0.05:
        return img, 1.0
    return img.resize((max(1, round(img.width * f)), max(1, round(img.height * f))), Image.LANCZOS if f < 1 else Image.BICUBIC), round(f, 3)


def shard(part, arch, n, seed, out, lo, hi, cap=CAP, budget=None):
    from synth.augment import augment, clutter
    from synth.arch2_rows import open_graph
    from synth.generate import molscribe_label
    from synth.render_article import _caption, draw_article
    level = "big" if lo >= 100 else "mid"
    if arch != "old0":  # old0: synth/generate.py with its own unit tables
        patch(level)
    d = Path(out) / part / f"{arch}_{seed}"
    (d / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    t0, i, rej = time.time(), 0, dict(sample=0, geometry=0, draw=0, label=0, tokens=0, aspect=0)
    tmp = d / "labels.jsonl.part"
    with open(tmp, "w", encoding="utf-8") as fh:
        while i < n:
            if budget and time.time() - t0 > budget:
                break
            if arch in ("old", "old0"):
                try:
                    img, cx, a_, meta, style = old_row(rng, lo, hi, tries=400)  # the generator's own size tail
                    img = augment(clutter(img, rng, style), rng, style)
                except Exception:  # noqa: BLE001
                    rej["sample"] += 1
                    continue
                m = None
            try:
                if arch in ("old", "old0"):
                    pass
                elif arch == "linear":
                    m, cx, meta = in_window(rng, lambda a, b, t: sample_linear(rng, a, b, t), lo, hi)
                    a_ = meta.pop("architecture")
                    m2 = Chem.Mol(m)
                    m2.SetProp("_big", "1")
                else:
                    m, cx, meta = in_window(rng, lambda a, b, t: sample_arch(rng, arch, a, b, level, t), lo, hi)
                    a_ = arch
                    m2 = A.layout(m, meta, rng)
                    if not A.geometry_ok(m2):
                        rej["geometry"] += 1
                        continue
                    m2.SetProp("_big", "1")
            except Exception:  # noqa: BLE001
                rej["sample"] += 1
                continue
            try:
                if arch in ("old", "old0"):
                    raise StopIteration
                # big linear chains: the free 2D layout (the hand-drawn zigzag leaves no room for brackets between
                # large units), so the chain meanders and the canvas stays near square
                img, style = draw_article(m2, rng, "free" if arch == "linear" else a_)
                if arch == "linear":
                    style["layout"] = "free"
                style["r_is_core"] = meta.get("kind") == "count_arm"
                if meta.get("caption"):
                    img = _caption(img, meta["caption"], dict(font="arial.ttf", bond_px=style.get("bond_px", 30)), (0, 0, 0))
                img = augment(clutter(img, rng, style), rng, style)
            except StopIteration:
                pass
            except Exception:  # noqa: BLE001
                rej["draw"] += 1
                continue
            asp = img.width / img.height
            if asp > MAX_ASPECT or asp < 1 / 1.7:
                rej["aspect"] += 1
                continue
            g = style.pop("_graph", None)
            if g is not None and g.get("closure") is not None:
                if meta.get("arch_not_drawn") and meta.get("kind") in ("cyc_line", "cyclic_brush"):
                    g = open_graph(g)
                else:
                    g = dict(g)
                    g.pop("closure", None)
            ms = molscribe_label(g, img.size)
            if "smiles" not in ms:
                rej["label"] += 1
                continue
            nt = n_tokens(ms["smiles"])
            if nt > cap:
                rej["tokens"] += 1
                continue
            img, f = real_canvas(img, rng)
            iid = f"nl_{arch[:3] if arch != 'old0' else 'ol0'}{seed}_{i:06d}"
            p = d / "images" / f"{iid}.png"
            img.convert("RGB").save(p, optimize=False, compress_level=6)
            style = {k: v for k, v in style.items() if not k.startswith("_")}
            style["canvas_scale"] = f
            fh.write(json.dumps(dict(id=iid, image=f"{part}/{arch}_{seed}/images/{iid}.png", cxsmiles=cx, architecture=a_,
                                     meta=meta, style=style, ms=ms, heavy=heavy(m) if m is not None else heavy_cx(cx), n_tokens=nt, size=list(img.size)),
                                ensure_ascii=False, default=str) + "\n")
            fh.flush()
            i += 1
    tmp.rename(d / "labels.jsonl")
    print(part, arch, seed, i, "rows", round(time.time() - t0), "s", rej, flush=True)
    return i, rej


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["shard"])
    ap.add_argument("--part", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--n", type=int, default=125)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lo", type=int, required=True)
    ap.add_argument("--hi", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--budget", type=float, default=None)
    a = ap.parse_args()
    shard(a.part, a.arch, a.n, a.seed, a.out, a.lo, a.hi, a.cap, a.budget)
