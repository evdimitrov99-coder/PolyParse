"""Complex architectures drawn the way papers draw them (real stars, grafts and networks are rare among the real training
figures, and the drawings of synth/architectures.py do not look like them). Labels follow the format of the checked labels:
- star, one arm with a count: the arm in an outer bracket labelled 3 / 4 / 6 / 8 (one bond out to the core), its
  repeat unit in an inner bracket;
- star, symmetric: a real core (pentaerythritol, TMP, glycerol, 1,3,5-benzene triester, Si) with every arm drawn and
  the same label on every arm;
- graft: a backbone repeat unit with the side chain's own bracket nested inside it, sometimes a
  second backbone unit;
- network: two bracketed chains joined by a crosslinker outside both brackets, open chain ends (form A);
  or siloxane / other chains with a crosslink.
Monomers are the common ones (PEG, PPO, PCL, PLA, PS, PMMA, PNIPAM, PtBA, PAA, PHEMA, PDMS ...).

usage: from synth.arch2 import BUILDERS2; m, arch, meta = rng.choice(BUILDERS2[arch])(rng)
"""
import random

import numpy as np

from rdkit import Chem

# repeat units: [1*] head, [2*] tail (the next unit or end group joins here)
UNITS = {
    "PEG": "[1*]CCO[2*]", "PPO": "[1*]C(C)CO[2*]", "PCL": "[1*]C(=O)CCCCCO[2*]", "PLA": "[1*]C(=O)C(C)O[2*]",
    "PS": "[1*]CC([2*])c1ccccc1", "PMMA": "[1*]CC(C)([2*])C(=O)OC", "PNIPAM": "[1*]CC([2*])C(=O)NC(C)C",
    "PtBA": "[1*]CC([2*])C(=O)OC(C)(C)C", "PAA": "[1*]CC([2*])C(=O)O", "PHEMA": "[1*]CC(C)([2*])C(=O)OCCO",
    "PDMAEMA": "[1*]CC(C)([2*])C(=O)OCCN(C)C", "PBA": "[1*]CC([2*])C(=O)OCCCC", "PDMS": "[1*][Si](C)(C)O[2*]",
    "PEtOx": "[1*]N(C(=O)CC)CC[2*]", "PVP": "[1*]CC([2*])N1CCCC1=O", "PGA": "[1*]C(=O)CO[2*]",
}
POLYESTER = ["PCL", "PLA", "PGA"]
VINYL = ["PS", "PMMA", "PNIPAM", "PtBA", "PAA", "PHEMA", "PDMAEMA", "PBA", "PVP"]
ETHER = ["PEG", "PPO", "PEtOx"]
# end groups: [1*] joins the chain
ENDS = ["[1*]Br", "[1*]Br", "[1*]O", "[1*]O", "[1*]OC", "[1*]OC", "[1*]C(C)(C)C(=O)OCC", "[1*]SC(=S)c1ccccc1",
        "[1*]SC(=S)SCCCCCCCCCCCC", "[1*]OC(=O)C(C)(C)Br", "[1*]N=[N+]=[N-]", "[1*]C", "[1*]Cl", "[1*]OC(=O)C=C"]
LABELS_N = ["n", "n", "n", "m", "x", "y"]


def _label(rng):
    r = rng.random()
    if r < 0.6:
        return rng.choice(LABELS_N)
    return str(rng.choice([5, 8, 10, 12, 20, 25, 30, 45, 50, 56, 100]))


class _Mol:
    """RWMol assembly from fragments with [k*] attachment dummies; tracks unit atom sets for Sgroups."""

    def __init__(self):
        self.rw = Chem.RWMol()
        self.groups = []  # (atoms, label)
        self.ions = []  # counter-ions, added as separate fragments

    def add(self, smi, at=None, head=1):
        """Insert a fragment; its [head*] dummy is replaced by a bond to `at`. Returns {k: atom bonded to [k*]}
        for the other dummies (removed later) and the list of real atoms added."""
        f = Chem.MolFromSmiles(smi)
        off = self.rw.GetNumAtoms()
        self.rw.InsertMol(f)
        ports, real = {}, []
        for a in f.GetAtoms():
            i = a.GetIdx() + off
            if a.GetAtomicNum() == 0 and a.GetIsotope():
                nb = a.GetNeighbors()[0].GetIdx() + off
                ports[a.GetIsotope()] = (i, nb)
            else:
                real.append(i)
        if at is not None and head in ports:
            d, nb = ports.pop(head)
            self.rw.AddBond(at, nb, Chem.BondType.SINGLE)
            self.rw.GetAtomWithIdx(d).SetProp("_drop", "1")
        return {k: nb for k, (d, nb) in ports.items()}, real, ports

    def finish(self):
        for ion in self.ions:
            self.rw.InsertMol(Chem.MolFromSmiles(ion))
        drop = sorted((a.GetIdx() for a in self.rw.GetAtoms() if a.HasProp("_drop")), reverse=True)
        keep = [i for i in range(self.rw.GetNumAtoms()) if i not in set(drop)]
        new = {o: n for n, o in enumerate(keep)}
        for i in drop:
            self.rw.RemoveAtom(i)
        m = self.rw.GetMol()
        Chem.SanitizeMol(m)
        for atoms, label in self.groups:
            g = Chem.CreateMolSubstanceGroup(m, "SRU")
            for a in sorted(new[i] for i in atoms if i in new):
                g.AddAtomWithIdx(a)
            g.SetProp("LABEL", label)
            g.SetProp("CONNECT", "HT")
        return m


# chain ends by the atom the chain stops on (O-Cl / O-Br are not real): a polyether / polyester ends
# on O with H, CH3, acetyl or benzoyl; a vinyl chain ends on C with an ATRP halogen, a RAFT group, H or an initiator
END_ON_O = ["H"] * 8 + ["[1*]C", "[1*]C", "[1*]C(C)=O", "[1*]C(=O)C(C)(C)Br", "[1*]C(=O)C=C"]  # ~2/3 OH
END_ON_C = ["H", "H", "H", "[1*]Br", "[1*]Br", "[1*]Cl", "[1*]SC(=S)c1ccccc1", "[1*]SC(=S)SCCCCCCCCCCCC"]


END_PETOX = ["[1*]O", "[1*]N1CCCCC1", "[1*]N=[N+]=[N-]"]  # terminated with water, piperidine or azide


def _end_for(M, tail_nb, rng):
    z = M.rw.GetAtomWithIdx(tail_nb).GetAtomicNum()
    return rng.choice(END_ON_O if z in (7, 8) else END_ON_C)


def _cap(M, tail_nb, end):
    """the end group after the last bracket ("H": an explicit H, None: an open chain end)"""
    if end == "H":  # an explicit H after the closing bracket (O-[CH2CH2O]n-H), as the checked labels write [H]O...
        h = M.rw.AddAtom(Chem.Atom(1))
        M.rw.AddBond(tail_nb, h, Chem.BondType.SINGLE)
        return h
    if end is None:
        e = M.rw.AddAtom(Chem.Atom(0))
        M.rw.AddBond(tail_nb, e, Chem.BondType.SINGLE)
        return e
    p2, r2, _ = M.add(end, tail_nb)
    return r2


def _chain(M, at, unit, label, end, head=1, rng=None):
    """unit repeated as one bracket from atom `at`, then the end group ("auto": chosen by the chain's last atom)."""
    return _block(M, at, [unit], [label], end, head, rng)


def _block(M, at, units, labels, end, head=1, rng=None):
    """a block chain: each unit its own bracket in a row, then the end group; returns (all unit atoms, end)."""
    allat, tail = set(), at
    units, labels = _rop_first(units, labels)
    for k, (unit, label) in enumerate(zip(units, labels)):
        tail = _adapt(M, tail, unit)
        ports, real, raw = M.add(UNITS[unit], tail, head if k == 0 else 1)
        tail_d, tail_nb = raw[2]
        M.rw.GetAtomWithIdx(tail_d).SetProp("_drop", "1")
        M.groups.append((set(real), label))
        allat |= set(real)
        tail = tail_nb
    if end == "auto":
        r_ = rng or random.Random(0)
        end = r_.choice(END_PETOX) if units[-1] == "PEtOx" else _end_for(M, tail, r_)
    return allat, _cap(M, tail, end)


ROP = {"PEG", "PPO", "PCL", "PLA", "PGA"}  # grown from an O (ring-opening); the rest grow from a carbon (vinyl, PEtOx)


def _rop_first(units, labels):
    """ROP blocks first, then vinyl blocks (the ROP -> vinyl switch is real, the reverse is not drawn)."""
    order = sorted(range(len(units)), key=lambda i: units[i] not in ROP)
    return [units[i] for i in order], [labels[i] for i in order]


def _adapt(M, at, unit):
    """The joint a unit needs on atom `at`: from an acyl O a hydroxyethyl spacer first (no
    anhydride); a ROP unit grows from O (an O is added on C); a vinyl unit grows from the 2-bromoisobutyrate initiator's
    carbon when it follows an O (the ROP -> ATRP macroinitiator ester)."""
    a = M.rw.GetAtomWithIdx(at)
    def acyl_o(x):
        return x.GetAtomicNum() == 8 and any(n.GetAtomicNum() == 6 and any(b.GetBondType() == Chem.BondType.DOUBLE
                   and b.GetOtherAtom(n).GetAtomicNum() == 8 for b in n.GetBonds()) for n in x.GetNeighbors())
    if acyl_o(a) and UNITS[unit].startswith("[1*]C(=O)") or acyl_o(a) and unit not in ROP:
        _, r, raw = M.add("[1*]CCO[2*]", at)
        M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
        at = raw[2][1]
        a = M.rw.GetAtomWithIdx(at)
    if unit in ROP and a.GetAtomicNum() not in (7, 8):  # from an amine: amide / N-alkyl, no O between
        _, r, raw = M.add("[1*]O[2*]", at)
        M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
        return raw[2][1]
    if unit == "PEtOx":  # cationic ROP from a primary CH2 (O-CH2CH2-N after an O, CH2-N after a carbon)
        _, r, raw = M.add("[1*]CC[2*]" if a.GetAtomicNum() == 8 else "[1*]C[2*]", at)
        M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
        return raw[2][1]
    if unit not in ROP and unit != "PDMS" and a.GetAtomicNum() == 8:
        _, r, raw = M.add("[1*]C(=O)C(C)(C)[2*]", at)
        M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
        return raw[2][1]
    return at


def _arm_units(rng, k=None):
    """1-3 different units for an arm or side chain (a block copolymer when more than one), and their labels."""
    k = k or rng.choice([1, 2, 2, 3])
    pool = POLYESTER + ETHER + VINYL if k == 1 else POLYESTER + [u for u in ETHER if u != "PEtOx"] + VINYL
    units = rng.sample(pool, k)
    labels = rng.sample(["n", "m", "x", "y", "p", "q"], k) if k > 1 else [rng.choice(["n", "n", "m"])]
    return units, labels


LINKERS = ["[1*]OC(=O)CCC(=O)[2*]", "[1*]C(=O)[2*]", "[1*]OC(=O)C(C)(C)[2*]", "[1*]CC[2*]", "[1*]O[2*]", "[1*]NC(=O)[2*]"]


CORE_NAMES = {3: ["glycerol core", "TMP core", "trimethylolpropane", "1,3,5-benzenetricarbonyl"],
              4: ["pentaerythritol core", "pentaerythritol", "C(CH2O)4"], 6: ["dipentaerythritol core", "dipentaerythritol"],
              8: ["tripentaerythritol core", "octafunctional POSS core"]}


def star_count_arm(rng):
    """One arm in an outer bracket with the arm count (3, 4, 6, 8), its repeat unit bracketed inside."""
    M = _Mol()
    r = Chem.Atom(0)
    r.SetIsotope(1)
    r.SetProp("dummyLabel", "R")
    r.SetProp("atomLabel", "R")
    at = M.rw.AddAtom(r)  # the core as R, named in a caption ("R = pentaerythritol core")
    arm_start = M.rw.GetNumAtoms()
    lp, lr, lraw = M.add(rng.choice(["[1*]CO[2*]", "[1*]O[2*]"]), at)
    M.rw.GetAtomWithIdx(lraw[2][0]).SetProp("_drop", "1")
    # real counted stars are simple: one PEG / PPO (sometimes PCL / PLA) arm and the arm number (review v11, item 2)
    units = [rng.choice(["PEG"] * 5 + ["PPO"] * 2 + ["PCL", "PLA"])]
    labels = [rng.choice(["n", "n", "m", "x", str(rng.choice([10, 23, 25, 40, 45, 50, 113]))])]
    unit = "-b-".join(units)
    _block(M, lraw[2][1], units, labels, "auto", rng=rng)
    arm = {i for i in range(arm_start, M.rw.GetNumAtoms()) if not M.rw.GetAtomWithIdx(i).HasProp("_drop")}
    count = rng.choice([3, 3, 4, 4, 6, 8])
    M.groups.append((arm, str(count)))
    m = M.finish()
    m.SetProp("_close_arm", "1")  # the renderer closes the arm bracket after the end group
    core = rng.choice(CORE_NAMES[count])
    return m, "star", dict(kind="count_arm", unit=unit, caption=f"R = {core}" if rng.random() < 0.6 else "")


CORES = {  # core with k arm ports [2*]..: name -> (smiles, number of arms); every port on an O
    "pentaerythritol": ("C(CO[2*])(CO[3*])(CO[4*])CO[5*]", 4), "TMP": ("CCC(CO[2*])(CO[3*])CO[4*]", 3),
    "glycerol": ("C(O[2*])C(O[3*])CO[4*]", 3), "benzene135": ("c1c(C(=O)OCCO[2*])cc(C(=O)OCCO[3*])cc1C(=O)OCCO[4*]", 3),
    "silicon": ("[Si](CCCO[2*])(CCCO[3*])(CCCO[4*])CCCO[5*]", 4),
    "diPE": ("C(CO[2*])(CO[3*])(COCC(CO[4*])(CO[5*])CO[6*])CO[7*]", 6),
    "sorbitol": ("C(O[2*])C(O[3*])C(O[4*])C(O[5*])C(O[6*])CO[7*]", 6),
    "triPE": ("C(CO[2*])(CO[3*])(CO[4*])COCC(CO[5*])(CO[6*])COCC(CO[7*])(CO[8*])CO[9*]", 8),
}


def star_mikto(rng):
    """Miktoarm star AB2 (3-arm core) or AB3 (4-arm core), as real ones are (miktoarm = star)."""
    M = _Mol()
    name = rng.choice(["TMP", "glycerol", "pentaerythritol"])
    smi, k = CORES[name]
    ports, real, raw = M.add(smi)
    a_ = rng.choice(["PEG", "PEG", "PCL", "PLA", "PS"])
    b_ = rng.choice([u for u in ["PCL", "PLA", "PS", "PMMA", "PNIPAM", "PtBA", "PEG"] if u != a_])
    kinds = [a_] + [b_] * (k - 1)
    labs = {a_: "n", b_: "m"}
    for p in range(2, 2 + k):
        d, at = raw[p]
        M.rw.GetAtomWithIdx(d).SetProp("_drop", "1")
        u = kinds[p - 2]
        _chain(M, at, u, labs[u], "auto", rng=rng)
    return M.finish(), "star", dict(kind="miktoarm", core=name, unit="/".join(kinds))


STAR_UNITS = ["PEG"] * 7 + ["PPO"] * 3 + ["PCL"] * 3 + ["PLA"] * 3 + ["PS", "PMMA", "PNIPAM", "PtBA"]  # ~real
POLYOLS = ["pentaerythritol"] * 3 + ["glycerol"] * 2 + ["TMP"] * 2 + ["diPE", "sorbitol", "triPE", "silicon", "benzene135"]


def star_symmetric(rng, block=False):
    """A polyol core with every arm drawn, the same label on every arm: identical homopolymer arms (86 % of real
    stars, mostly PEG / PPO / PCL / PLA), or block arms (block=True)."""
    M = _Mol()
    name = rng.choice(POLYOLS)
    smi, k = CORES[name]
    ports, real, raw = M.add(smi)
    if block:
        units, labels = _arm_units(rng, 2)  # diblock arms only (no triblock arms in the real crops)
    else:
        units, labels = [rng.choice(STAR_UNITS)], [_label(rng)]
    unit = "-b-".join(units)
    end = None
    arm_seed = rng.randrange(10 ** 9)  # one end group for this star's arms (varies from star to star)
    for p in range(2, 2 + k):
        d, at = raw[p]
        M.rw.GetAtomWithIdx(d).SetProp("_drop", "1")
        lraw = {2: (None, at)}
        end_k = end if end is not None else "auto"
        _, e_ = _block(M, lraw[2][1], units, labels, end_k, rng=random.Random(arm_seed))  # the same end on every arm
    return M.finish(), "star", dict(kind="symmetric" if len(units) == 1 else "block_arms", core=name, unit=unit)


BACKBONES = {  # [1*] head, [2*] tail, [3*] the side chain's attachment
    "methacrylate": "[1*]CC(C)([2*])C(=O)O[3*]", "acrylate": "[1*]CC([2*])C(=O)O[3*]",
    "styrene": "[1*]CC([2*])c1ccc([3*])cc1", "siloxane": "[1*][Si](C)([3*])O[2*]",
    "acrylamide": "[1*]CC([2*])C(=O)N[3*]", "norbornene": "[1*]C=CC1CC(C([2*])C1)C(=O)O[3*]",
    # polysaccharides (1,4-linked): the side chain on C6-O (cellulose / dextran type) or on the C2 amine (chitosan)
    "cellulose": "[1*]OC1C(O)C(O)C([2*])OC1CO[3*]", "chitosan": "[1*]OC1C(CO)OC([2*])C(N[3*])C1O",
}


SIDE = [("PEG", ["[1*]C", "H"])] * 10 + [("PLA", ["H", "[1*]C(C)=O"])] * 2 + [("PCL", ["H", "[1*]C"])] * 2 + [
    ("PtBA", ["[1*]Br"]), ("PS", ["[1*]Br", "H"]), ("PNIPAM", ["[1*]Br"]), ("PDMAEMA", ["H"]), ("PMMA", ["[1*]Br"]),
    ("PBA", ["H"])]  # PEG ~ half of real side chains  # PEG / PLA / PCL end on their O: OCH3, OH or an acetate
COMONOMERS = ["PMMA", "PS", "PBA", "PtBA", "PNIPAM", "PAA", "PDMAEMA"]


GRAFT_ENDS = {  # (head group bonded to the first unit's [1*] atom, tail group on the last unit's [2*] atom)
    "vinyl": ([("CCOC(=O)C(C)(C)[1*]", "[1*]Br"), ("CCOC(=O)C(C)(C)[1*]", "[1*]Cl"), ("COC(=O)C(C)(C)[1*]", "[1*]Br"),
               ("N#CC(C)(C)[1*]", "[1*]SC(=S)c1ccccc1"), ("CCCCCCCCCCCCSC(=S)SC(C)(C)[1*]", "H"),
               ("H", "H"), ("C[1*]", "H")]),
    "siloxane": ([("C[Si](C)(C)O[1*]", "[1*][Si](C)(C)C"), ("C=C[Si](C)(C)O[1*]", "[1*][Si](C)(C)C=C")]),
    "sugar": ([("C[1*]", "[1*]O"), ("H", "[1*]O")]),
}


FORM_A_DIAG = 0.3  # share of form-A drawings with the bridge run diagonally (landscape)
GRAFT_BB_W = {"methacrylate": 36, "acrylate": 14, "acrylamide": 8, "siloxane": 0, "norbornene": 5, "cellulose": 6,
              "chitosan": 4}  # polysaccharides ~10 % before the geometry check (they pass it more often); quota on sheets


def graft(rng, bb=None):
    """Backbone of 1-3 units in a row (each its own bracket, open ends); the side chain, in its own bracket, only on
    one unit; short side chains (PEG with OCH3 / OH, PLA, PCL)."""
    M = _Mol()
    k = rng.choices([1, 2, 3], [0.15, 0.50, 0.35])[0]  # real backbones 2-3 units (review v11 by numbers)
    which = rng.randrange(k)
    labs = rng.sample(["m", "n", "x", "y", "p", "q"], k)
    bb_name = None
    bb_pick = bb or rng.choices(list(GRAFT_BB_W), list(GRAFT_BB_W.values()))[0]
    fam = "siloxane" if bb_pick == "siloxane" else "sugar" if bb_pick in ("cellulose", "chitosan") else "vinyl"
    bb_ends = rng.choice(GRAFT_ENDS[fam]) if rng.random() < 0.7 else None  # drawn end groups, else open ends
    if bb_ends and bb_ends[0] == "H":  # an explicit H on the first unit
        tail = M.rw.AddAtom(Chem.Atom(1))
        M.rw.GetAtomWithIdx(tail).SetProp("_bb_end", "1")
    elif bb_ends:
        _, hr, hraw = M.add(bb_ends[0])
        d0, tail = hraw[1]
        M.rw.GetAtomWithIdx(d0).SetProp("_drop", "1")
        M.rw.GetAtomWithIdx(tail).SetProp("_bb_end", "1")
    else:
        tail = M.rw.AddAtom(Chem.Atom(0))
    for u in range(k):
        if u == which:
            bb_name = bb_pick
            ports, real, raw = M.add(BACKBONES[bb_name], tail)
            M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
            M.rw.GetAtomWithIdx(raw[3][0]).SetProp("_drop", "1")
            start = M.rw.GetNumAtoms()
            unit, ends = rng.choice(SIDE)
            at = raw[3][1]  # the joint to the side chain is made by _adapt (spacer / O / initiator as needed)
            # a vinyl chain grown from an amine (aza-Michael on chitosan) ends in H, no RAFT / ATRP end
            n_end = lambda last: "H" if M.rw.GetAtomWithIdx(at).GetAtomicNum() == 7 and last in VINYL else "auto"
            if rng.random() < 0.18:  # a block copolymer side chain (15-20 % with the refused crops counted)
                u2 = rng.choice([u for u in POLYESTER + ETHER + VINYL if u != unit])
                _block(M, at, [unit, u2], rng.sample(["n", "z", "w", "r"], 2), n_end(u2), rng=rng)
                unit = f"{unit}-b-{u2}"
            else:
                lab_ = (rng.choice(["n", "z", str(rng.choice([9, 22, 45, 113])), rng.choice(["4-5", "8-9", "9-10", "~9"])])
                        if unit == "PEG" else rng.choice(["n", "n", "z", str(rng.choice([22, 45, 113]))]))
                _chain(M, at, unit, lab_, n_end(unit), rng=rng)
            atoms = set(real) | {i for i in range(start, M.rw.GetNumAtoms()) if not M.rw.GetAtomWithIdx(i).HasProp("_drop")}
            M.groups.append((atoms, labs[u]))
            tail = raw[2][1]
        else:
            if bb_pick in ("cellulose", "chitosan"):  # an unsubstituted sugar unit of the same chain as the comonomer
                ports, real, raw = M.add(BACKBONES[bb_pick].replace("[3*]", ""), tail)
            else:
                co_ = "PDMS" if bb_pick == "siloxane" else rng.choice(COMONOMERS)
                ports, real, raw = M.add(UNITS[co_], tail)
            M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
            M.groups.append((set(real), labs[u]))
            tail = raw[2][1]
    if bb_ends:
        e = _cap(M, tail, bb_ends[1])
        e = e if isinstance(e, int) else e[0]
        M.rw.GetAtomWithIdx(e).SetProp("_bb_end", "1")
    else:
        e = M.rw.AddAtom(Chem.Atom(0))
        M.rw.AddBond(tail, e, Chem.BondType.SINGLE)
    return M.finish(), "graft_comb", dict(kind="graft", backbone=bb_name, units=k, side=unit, ends=bool(bb_ends))


CROSSLINKERS = ["[1*]OCCO[2*]", "[1*]OCCOCCO[2*]", "[1*]NC(=O)CNC(=O)[2*]", "[1*]OCCCCO[2*]",
                "[1*]Oc1ccc(Cc2ccc(O[2*])cc2)cc1", "[1*]NCCN[2*]", "[1*]OCC(C)(C)CO[2*]", "[1*]OCCSSCCO[2*]"]
NET_UNITS = {  # [1*] head, [2*] tail, [3*] the crosslink site
    "methacrylate": "[1*]CC(C)([2*])C(=O)[3*]", "acrylate": "[1*]CC([2*])C(=O)[3*]",
    "acrylamide": "[1*]CC([2*])C(=O)[3*]", "siloxane": "[1*][Si](C)([3*])O[2*]", "siloxane_R": "[1*][Si]([4*])([3*])O[2*]",
    "cellulose": "[1*]OC1C(O)C(O)C([2*])OC1CO[3*]", "chitosan": "[1*]OC1C(CO)OC([2*])C(N[3*])C1O",
}
SUGAR_XL = ["[1*]CC(O)C[2*]", "[1*]C(=O)CCC(=O)[2*]", "[1*]C(=O)CC(O)(CC(=O)[2*])C(=O)O", "[1*]CCCCC[2*]"]
XL_UNITS = ["[1*]CC([2*])C(=O)NCNC(=O)C([4*])C[5*]", "[1*]CC(C)([2*])C(=O)OCCOC(=O)C(C)([4*])C[5*]",
            "[1*]CC([2*])C(=O)OCCOCCOC(=O)C([4*])C[5*]"]


def form_a_groups(m):
    """Form A bracket membership: a unit bonded to the bridge
    through its C(=O) keeps the bridge's O or N in its bracket (C(=O)O / C(=O)NH); only the middle of the bridge stays
    outside. Other linkages (a unit's own O / N, Si-O-Si) are left as they are. Returns a new Mol."""
    groups = [(set(g.GetAtoms()), g.GetProp("LABEL") if g.HasProp("LABEL") else "n", g.GetProp("TYPE"))
              for g in Chem.GetMolSubstanceGroups(m)]
    br = {a for g, _, t in groups if t == "SRU" for a in g}
    def carbonyl(a):
        return a.GetAtomicNum() == 6 and any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetAtomicNum() == 8
                                             for b in a.GetBonds())
    for g, _, t in groups:
        if t != "SRU":
            continue
        for i in list(g):
            a = m.GetAtomWithIdx(i)
            for nb in a.GetNeighbors():
                j = nb.GetIdx()
                if j not in br and nb.GetAtomicNum() in (7, 8) and carbonyl(a) and nb.GetDegree() == 2:
                    g.add(j)
    out = Chem.Mol(m)
    Chem.ClearMolSubstanceGroups(out)
    for g, lab, t in groups:
        sg = Chem.CreateMolSubstanceGroup(out, t)
        for i in sorted(g):
            sg.AddAtomWithIdx(i)
        if t == "SRU":
            sg.SetProp("LABEL", lab)
            sg.SetProp("CONNECT", "HT")
    return out


def network(rng):
    """Two bracketed chains joined by a crosslinker outside both brackets, open chain ends (form A)."""
    M = _Mol()
    # (polysaccharide chains never pass the form-A layout's geometry check: left out until they are drawn as chairs)
    kind = rng.choice([u for u in NET_UNITS if u not in ("cellulose", "chitosan")])
    xl = rng.choice(CROSSLINKERS)
    if kind.startswith("siloxane"):
        xl = rng.choice(["[1*]CC[2*]", "[1*]CCC[2*]", "[1*]O[2*]", "[1*]CCOCC[2*]"])
    if kind in ("cellulose", "chitosan"):  # polysaccharide network: epichlorohydrin, succinate, citrate, glutaraldehyde
        xl = rng.choice(SUGAR_XL)
    sites = []
    for lab in (rng.choice(["n", "m", "x"]), rng.choice(["m", "n", "y"])):
        s0 = M.rw.AddAtom(Chem.Atom(0))
        ports, real, raw = M.add(NET_UNITS[kind], s0)
        M.rw.GetAtomWithIdx(raw[3][0]).SetProp("_drop", "1")
        if 4 in raw:  # siloxane with R on silicon
            M.rw.GetAtomWithIdx(raw[4][0]).SetIsotope(1)
            M.rw.GetAtomWithIdx(raw[4][0]).SetProp("dummyLabel", "R")
            M.rw.GetAtomWithIdx(raw[4][0]).SetProp("atomLabel", "R")
        d2, t = raw[2]
        M.rw.GetAtomWithIdx(d2).SetProp("_drop", "1")
        unit_atoms = set(real)
        co = None
        r_ = rng.random() if kind not in ("cellulose", "chitosan") else 1.0
        if r_ < 0.3:  # a comonomer inside the same bracket
            cp, cr, craw = M.add(UNITS[rng.choice(["PMMA", "PBA", "PAA", "PNIPAM", "PS"])], t)
            M.rw.GetAtomWithIdx(craw[2][0]).SetProp("_drop", "1")
            unit_atoms |= set(cr)
            t = craw[2][1]
        elif r_ < 0.9:  # a copolymer chain: 1-3 comonomers, each its own bracket (charged ones with their ion)
            co = []
            for _ in range(rng.choice([1, 1, 2, 3])):
                cu = rng.choice(["PMMA", "PBA", "PAA", "PNIPAM", "PS", "PHEMA", "PtBA"] + list(CHARGED) * 2)
                cp, cr, craw = M.add(CHARGED[cu][0] if cu in CHARGED else UNITS[cu], t)
                M.rw.GetAtomWithIdx(craw[2][0]).SetProp("_drop", "1")
                co.append((set(cr), rng.choice(["p", "q", "z", "w", "r", "s"])))
                t = craw[2][1]
                if cu in CHARGED:
                    M.ions.append(CHARGED[cu][1])
        e = M.rw.AddAtom(Chem.Atom(0))
        M.rw.AddBond(t, e, Chem.BondType.SINGLE)
        M.groups.append((unit_atoms, lab))
        for g_ in (co if isinstance(co, list) else ([co] if co else [])):
            M.groups.append(g_)
        sites.append(raw[3][1])
    lp, lr, lraw = M.add(xl, sites[0])
    for i in lr:  # the bridge: its bonds to the units are not bracketed in the drawing (label keeps the token)
        M.rw.GetAtomWithIdx(i).SetBoolProp("_hide_br", True)
    d, nb = lraw[2]
    M.rw.GetAtomWithIdx(d).SetProp("_drop", "1")
    M.rw.AddBond(nb, sites[1], Chem.BondType.SINGLE)
    return form_a_groups(M.finish()), "network", dict(kind="form_A", unit=kind)


CHARGED = {  # charged comonomers and their counter-ions (drawn as separate ions, ANNOTATION_GUIDE)
    "PAA_Na": ("[1*]CC([2*])C(=O)[O-]", "[Na+]"), "PDMAEMA_q": ("[1*]CC(C)([2*])C(=O)OCC[N+](C)(C)C", "[Cl-]"),
    "PSS_Na": ("[1*]CC([2*])c1ccc(S(=O)(=O)[O-])cc1", "[Na+]"),
    "PAMPS_Na": ("[1*]CC([2*])C(=O)NC(C)(C)CS(=O)(=O)[O-]", "[Na+]"),
}
DIISO = {"HDI": "CCCCCC{}", "MDI": "c1ccc(Cc2ccc({})cc2)cc1", "TDI": "c1cc({})ccc1C", "IPDI": "C1CC(C)(C)CC(C)(C{})C1"}


def _pu_node(iso):
    arm = "COC(=O)N" + DIISO[iso].format("NC(=O)O[{}*]")
    return "C(" + arm.format(1) + ")(" + arm.format(2) + ")(" + arm.format(3) + ")" + arm.format(4)


NODES = (  # step-growth networks: (node with four ends, the comonomer unit on one of them, name)
    [(_pu_node(i), d, f"PU PE/{i}/{dn}") for i in DIISO for d, dn in (("[1*]CCO[2*]", "PEG"), ("[1*]CCCCCC(=O)O[2*]", "PCL"))]
    + [("C(COC(=O)CCS[1*])(COC(=O)CCS[2*])(COC(=O)CCS[3*])COC(=O)CCS[4*]", e, f"thiol-ene PETMP/{en}")
       for e, en in (("[1*]CCCOCCOCCC[2*]", "allyl ether"), ("[1*]CCC(=O)OCCOCCOC(=O)CC[2*]", "diacrylate"),
                     ("[1*]C1CC2CC1C(C2)C(=O)OCCOC(=O)C1CC2CC1C2[2*]".replace("C1CC2CC1C2[2*]", "C1CC2CC1C([2*])C2"), "norbornene"))]
    + [("C(CC(=O)OCC(CC)(COC(=O)CCS[1*])COC(=O)CCS[2*])C(=O)OCC(CC)(COC(=O)CCS[3*])COC(=O)CCS[4*]",
        "[1*]CCCOC(=O)NCCCCCCNC(=O)OCCC[2*]", "thiol-ene TMPMP dimer/allyl urethane")]
    + [(n, "[1*]Oc1ccc(C(C)(C)c2ccc(OCC(O)C[2*])cc2)cc1", f"epoxy BADGE/{an}") for n, an in (
        ("c1cc(Cc2ccc(N(CC(O)C[1*])CC(O)C[2*])cc2)ccc1N(CC(O)C[3*])CC(O)C[4*]", "DDM"),
        ("C1(N(CC(O)C[1*])CC(O)C[2*])CC(C)(C)CC(C)(CN(CC(O)C[3*])CC(O)C[4*])C1", "IPDA"),
        ("CC(N(CC(O)C[1*])CC(O)C[2*])COCC(C)OCC(C)N(CC(O)C[3*])CC(O)C[4*]", "Jeffamine D230"))]
)


NODES_MORE = [  # (node with four ends, comonomer unit, name); [Xe] = an R group (drawn R, label R)
    ("[Si](O[1*])(O[2*])(O[3*])O[4*]", "[1*][Si](C)(C)O[Si](C)(C)O[2*]", "silica / PDMS (TEOS)"),
    ("[Si](O[Si](C)(C)[1*])(O[Si](C)(C)[2*])(O[Si](C)(C)[3*])O[Si](C)(C)[4*]", "[1*]O[Si](C)(C)O[2*]", "siloxane node"),
    ("N(CC(O)C[1*])(CC(O)C[2*])CCNCCN(CC(O)C[3*])CC(O)C[4*]", "[1*]OCC(C)OCC(C)OC[2*]", "epoxy PPG-diglycidyl/DETA"),
    ("c1cc(N(CC(O)COc2ccc(C(C)(C)c3ccc(OCC(O)C[1*])cc3)cc2)CC(O)C[2*])ccc1Cc1ccc(N(CC(O)C[3*])CC(O)C[4*])cc1",
     "[1*]Oc1ccc(C(C)(C)c2ccc(OCC(O)C[2*])cc2)cc1", "epoxy BADGE/DDM, long"),
    # R groups (15-18 % of the real networks): the diisocyanate or the polyol core written R
    ("C(COC(=O)N[Xe]NC(=O)O[1*])(COC(=O)N[Xe]NC(=O)O[2*])(COC(=O)N[Xe]NC(=O)O[3*])COC(=O)N[Xe]NC(=O)O[4*]",
     "[1*]CCO[2*]", "PU, R diisocyanate / PEG"),
    ("[Xe](OC(=O)NCCCCCCNC(=O)O[1*])(OC(=O)NCCCCCCNC(=O)O[2*])(OC(=O)NCCCCCCNC(=O)O[3*])OC(=O)NCCCCCCNC(=O)O[4*]",
     "[1*]CCCCCC(=O)O[2*]", "PU, R polyol / HDI / PCL"),
    ("[Xe](CN(CC(O)C[1*])CC(O)C[2*])CN(CC(O)C[3*])CC(O)C[4*]", "[1*]Oc1ccc(C(C)(C)c2ccc(OCC(O)C[2*])cc2)cc1",
     "epoxy, R diamine"),
    ("C(COC(=O)CCS[1*])(COC(=O)CCS[2*])(COC(=O)CCS[3*])COC(=O)CCS[4*]", "[1*]CC[Xe]CC[2*]", "thiol-ene, R diene"),
]


def _r_groups(M):
    """[Xe] placeholders -> R groups (dummy atoms drawn and labelled R, as star_count_arm's core)"""
    for a in M.rw.GetAtoms():
        if a.GetAtomicNum() == 54:
            a.SetAtomicNum(0)
            a.SetIsotope(1)
            a.SetNoImplicit(True)
            a.SetProp("dummyLabel", "R")
            a.SetProp("atomLabel", "R")


def network_node(rng, system=None):
    """Step-growth network: a node (pentaerythritol urethane, thiol-ene PETMP, epoxy-amine) in one bracket with four
    open ends (a unit with four chain ends is a network)."""
    M = _Mol()
    pool_ = list(NODES) + NODES_MORE * 2
    node, linker, sysname = (next(x for x in pool_ if x[2] == system) if system else rng.choice(pool_))
    ports, real, raw = M.add(node)
    M.groups.append((set(real), rng.choice(["n", "n", "m", "x"])))
    d, at = raw[1]
    M.rw.GetAtomWithIdx(d).SetProp("_drop", "1")
    _, lr, lraw = M.add(linker, at)  # the comonomer (diisocyanate, dithiol, diamine ...) in its own bracket
    M.rw.GetAtomWithIdx(lraw[2][0]).SetIsotope(0)
    M.groups.append((set(lr), rng.choice(["m", "y", "p"])))
    for p in (2, 3, 4):
        M.rw.GetAtomWithIdx(raw[p][0]).SetIsotope(0)  # open ends
    _r_groups(M)
    return M.finish(), "network", dict(kind="node", system=sysname)


def network_xl_unit(rng):
    """The crosslinker as a unit of its own inside one chain's bracket, two open bonds to the next chain (4 ends)."""
    M = _Mol()
    s0 = M.rw.AddAtom(Chem.Atom(0))
    tail, atoms = s0, set()
    order = rng.choice([["co", "xl"], ["xl", "co"], ["co", "xl", "co"]])
    for part in order:
        if part == "co":
            ports, real, raw = M.add(UNITS[rng.choice(["PMMA", "PBA", "PAA", "PNIPAM", "PS", "PHEMA"])], tail)
            M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
            atoms |= set(real)
            tail = raw[2][1]
            M.groups.append((set(real), rng.choice(["n", "x", "m"])))
        else:
            ports, real, raw = M.add(rng.choice(XL_UNITS), tail)
            M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
            for p_ in (4, 5):  # the crosslinker's other vinyl end continues into another chain: open bonds
                M.rw.GetAtomWithIdx(raw[p_][0]).SetIsotope(0)
                # the far end goes on into another chain: drawn as a wavy cut, never as a bare stroke (a stroke reads as
                # CH3), the label keeps its bracket token
                M.rw.GetAtomWithIdx(raw[p_][0]).SetBoolProp("_wavy_end", True)
            tail = raw[2][1]
            M.groups.append((set(real), rng.choice(["y", "m", "z"])))
    e = M.rw.AddAtom(Chem.Atom(0))
    M.rw.AddBond(tail, e, Chem.BondType.SINGLE)
    return M.finish(), "network", dict(kind="xl_unit")


# ---- dendritic / hyperbranched ----
# whole dendrimers and dendrons built generation by generation: core or focal group, branching unit, end group
DEN_BRANCH = {  # "{}" = where each of the two branches continues; the unit is entered through its first atom
    "PAMAM": "CCC(=O)NCCN({})({})", "PPI": "CCCN({})({})", "bis-MPA": "C(=O)C(C)(CO{})(CO{})",
    "Frechet": "Cc1cc(O{})cc(O{})c1", "polylysine": "C(=O)C(CCCCN{})N{}", "carbosilane": "CC[Si](C)({})({})",
    "polyglycerol": "CC(O{})CO{}",
}
DEN_END = {  # surface groups that fit each branching unit's last atom
    "PAMAM": ["", "", "C(C)=O", "CCO"], "PPI": ["", "", "C(C)=O"], "bis-MPA": ["", "", "C(C)=O", "C(=O)CCC(=O)O"],
    "Frechet": ["Cc1ccccc1", "C", "CC(=O)OC"], "polylysine": ["", "C(=O)OC(C)(C)C", "C(C)=O"],
    "carbosilane": ["CC=C", "C", "CCO"], "polyglycerol": ["", "C", "C(C)=O"],
}
DEN_CORE = {  # cores with k entry points "{}" (atom before the first branching unit)
    "EDA": ("N({})({})CCN({})({})", 4), "ammonia": ("N({})({})({})", 3), "pentaerythritol": ("C(CO{})(CO{})(CO{})CO{}", 4),
    "TMP": ("CCC(CO{})(CO{})CO{}", 3), "triazine": ("c1(N{})nc(N{})nc(N{})n1", 3), "benzene135": ("c1c(C{})cc(C{})cc1C{}", 3),
}
FOCAL = ["N=[N+]=[N-]", "C#CCO", "OC(=O)CC", "O", "BrCCO", "C=CCO"]  # a dendron's focal group (first atom bonds)


def _den(unit, gen, end):
    if gen == 0:
        return end
    inner = _den(unit, gen - 1, end)
    return DEN_BRANCH[unit].format(*(["{}".format(inner)] * DEN_BRANCH[unit].count("{}")))


def dendrimer_full(rng):
    """A whole dendrimer (core + generations) or a dendron (focal group + generations), drawn atom by atom with no
    bracket: the label is the structure (architecture not drawn)."""
    for _ in range(30):
        unit = rng.choice(list(DEN_BRANCH))
        end = rng.choice(DEN_END[unit])
        if rng.random() < 0.5:
            core, k = DEN_CORE[rng.choice(list(DEN_CORE))]
            gen = rng.choice([1, 1, 2])
            smi = core.format(*([_den(unit, gen, end)] * k))
            kind = "dendrimer"
        else:
            gen = rng.choice([2, 2, 3])
            smi = rng.choice(FOCAL) + _den(unit, gen, end)
            kind = "dendron"
        m = Chem.MolFromSmiles(smi)
        if m is not None and 18 <= m.GetNumHeavyAtoms() <= 95:
            return m, "dendritic_hyperbranched", dict(kind="full_dendrimer", sub=kind, unit=unit, gen=gen)
    raise ValueError("no dendrimer")


HB_UNITS = {  # AB2 repeat units ([1*] focal, [2*] [3*] branches) and a linear (L) unit of the same chemistry
    "polyglycerol": ("[1*]OCC(O[2*])CO[3*]", "[1*]OCC(O)CO[2*]", "[1*]OCC(O)CO"),
    "bis-MPA": ("[1*]OCC(C)(CO[2*])C(=O)[3*]", "[1*]OCC(C)(CO)C(=O)[2*]", "[1*]OCC(C)(CO)C(=O)O"),
    "PEI": ("[1*]CCN([2*])CCN[3*]", "[1*]CCN[2*]", "[1*]CCN"),
    "polyamidoamine": ("[1*]CCN(CCC(=O)NCCN[2*])CCC(=O)NCCN[3*]", "[1*]CCC(=O)NCCN[2*]", "[1*]CCC(=O)NCCN"),
    "poly(aryl ether)": ("[1*]Oc1cc(Oc2ccc([2*])cc2)cc(Oc2ccc([3*])cc2)c1", "[1*]Oc1ccc([2*])cc1", "[1*]Oc1ccccc1"),
    "polyester_AB2": ("[1*]Oc1cc(OC(=O)[2*])cc(C(=O)[3*])c1", "[1*]Oc1ccc(C(=O)[2*])cc1", "[1*]Oc1ccc(C(=O)O)cc1"),
    "polycarbosilane": ("[1*][Si](C)(CC[2*])CC[3*]", "[1*][Si](C)(C)CC[2*]", "[1*][Si](C)(C)C=C"),
}


def hyperbranched(rng):
    """Hyperbranched: the dendritic (AB2) unit in its bracket with three ends; drawn alone, or as a branched fragment
    with linear units in their own brackets and terminal groups (several brackets), open ends drawn as wavy or stubs
    by the renderer; sometimes labelled "hb"."""
    M = _Mol()
    name = rng.choice(list(HB_UNITS))
    D, L, T = HB_UNITS[name]
    s0 = M.rw.AddAtom(Chem.Atom(0))
    ports, real, raw = M.add(D, s0)
    M.groups.append((set(real), rng.choice(["n", "n", "x", "hb", "n, hb", "D"])))
    style = rng.choice(["alone", "fragment", "fragment"])
    for p, lab in zip((2, 3), rng.sample(["m", "y", "L", "p"], 2)):
        d, at = raw[p]
        M.rw.GetAtomWithIdx(d).SetProp("_drop", "1")
        if style == "alone":
            M.rw.GetAtomWithIdx(d).ClearProp("_drop")
            M.rw.GetAtomWithIdx(d).SetIsotope(0)  # an open end
            continue
        if rng.random() < 0.6:  # a linear unit in its own bracket, then an open end
            _, lr, lraw = M.add(L, at)
            M.rw.GetAtomWithIdx(lraw[2][0]).SetIsotope(0)
            M.groups.append((set(lr), lab))
        else:  # a terminal unit
            M.add(T, at)
    return M.finish(), "dendritic_hyperbranched", dict(kind="hyperbranched", unit=name, style=style)


# ---- cyclic: bracketed units on a ring closed by a bridge; the ring drawn as a ring ----
RING_LINKERS = ["[1*]CCCc1cn(CCOCCOCC[2*])nn1", "[1*]OC(=O)CCCCCCCCC(=O)O[2*]", "[1*]C(=O)NCCCCCCNC(=O)[2*]",
                "[1*]CCOCCSSCCOCC[2*]", "[1*]CCCCC=CCCCC[2*]", "[1*]OCCOCCOCCO[2*]", "[1*]C(=O)OCCOCCOC(=O)[2*]",
                "[1*]CCOC(=O)CCC(=O)OCC[2*]", "[1*]CCOCc1ccc(COCC[2*])cc1", "[1*]C(=O)NCCOCCOCCNC(=O)[2*]",
                "[1*]CCCCCCOC(=O)CCCCC[2*]", "[1*]CCSCCOCCSCC[2*]"]
CYC_UNITS = ["PS", "PEG", "PCL", "PLA", "PMMA", "PDMS", "PEG", "PS", "PNIPAM", "PtBA", "PEtOx"]
LOOP_LINKERS = ["[1*]CCOCCOCC[2*]", "[1*]CCCCCCCC[2*]", "[1*]C(=O)OCCOCCOC(=O)[2*]", "[1*]CCOCCSSCCOCC[2*]",
                "[1*]CCCCC=CCCCC[2*]"]


def _ring_ok(m) -> bool:
    """every ring that holds a bracket is a macrocycle: >= 14 atoms, >= 16 when an aromatic ring sits in its contour"""
    ri = m.GetRingInfo()
    br = {a for g in Chem.GetMolSubstanceGroups(m) for a in g.GetAtoms()}
    for ring in ri.AtomRings():
        if not set(ring) & br:
            continue
        aro = any(m.GetAtomWithIdx(a).GetIsAromatic() for a in ring)
        if len(ring) < (16 if aro else 14):
            return False
    return True


def _cyclic_once(rng):
    M = _Mol()
    if rng.random() < 0.1:  # a small ring where it is the natural drawing: a cyclic siloxane
        ports, lr, lraw = M.add("[1*][Si](C)(C)O[Si](C)(C)O[Si](C)(C)O[2*]")
        units = ["PDMS"]
        kind = "small_siloxane"
    elif rng.random() < 0.15:  # figure-eight: two macrocyclic loops on one quaternary carbon
        ports, cr, craw = M.add("C(C[1*])(C[2*])(C[3*])C[4*]")
        for (pa, pb), lab in zip(((1, 2), (3, 4)), rng.sample(["n", "m", "x"], 2)):
            u = rng.choice(["PEG", "PCL", "PS", "PLA"])
            da, ta = craw[pa]
            M.rw.GetAtomWithIdx(da).SetProp("_drop", "1")
            ta = _adapt(M, ta, u)
            _, real, raw = M.add(UNITS[u], ta)
            M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
            M.groups.append((set(real), lab))
            db, tb = craw[pb]
            M.rw.GetAtomWithIdx(db).SetProp("_drop", "1")
            last = M.rw.GetAtomWithIdx(raw[2][1]).GetAtomicNum()
            lk = rng.choice(LOOP_LINKERS)
            if last == 8 and lk.startswith("[1*]C(=O)O"):
                lk = "[1*]CCOCCOCC[2*]"
            _, lr, lraw = M.add(lk, raw[2][1])
            M.rw.GetAtomWithIdx(lraw[2][0]).SetProp("_drop", "1")
            M.rw.AddBond(lraw[2][1], tb, Chem.BondType.SINGLE)
        return M.finish(), "cyclic", dict(kind="figure_eight")
    else:
        k = rng.choice([1, 1, 1, 2])
        units = rng.sample(CYC_UNITS, k)
        while len(set(units)) < k:
            units = rng.sample(CYC_UNITS, k)
        ports, lr, lraw = M.add(rng.choice(RING_LINKERS))
        kind = "cyclic"
    start_d, start = lraw[1]
    M.rw.GetAtomWithIdx(start_d).SetProp("_drop", "1")
    tail = start
    for u, lab in zip(units, rng.sample(["n", "m", "x", "y"], len(units))):
        _, real, raw = M.add(UNITS[u], tail)
        M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
        M.groups.append((set(real), lab))
        tail = raw[2][1]
    d2, end = lraw[2]
    M.rw.GetAtomWithIdx(d2).SetProp("_drop", "1")
    M.rw.AddBond(tail, end, Chem.BondType.SINGLE)
    return M.finish(), "cyclic", dict(kind=kind, unit="-b-".join(units))


TAIL_LINKERS = ["[1*]CC(C[3*])OCCOCCOCC[2*]", "[1*]CCOC(=O)C(C)(C[3*])COC(=O)CC[2*]", "[1*]Cc1cn(CC(C[3*])OCCOCC[2*])nn1"]


def tadpole(rng):
    """Tadpole (counts as cyclic): a macrocycle (bracketed unit + bridge) with a linear
    bracketed tail on the bridge, ending on an end group."""
    for _ in range(40):
        M = _Mol()
        ports, lr, lraw = M.add(rng.choice(TAIL_LINKERS))
        start_d, start = lraw[1]
        M.rw.GetAtomWithIdx(start_d).SetProp("_drop", "1")
        u = rng.choice(["PEG", "PCL", "PS", "PLA", "PMMA"])
        _, real, raw = M.add(UNITS[u], start)
        M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
        M.groups.append((set(real), "n"))
        d2, end = lraw[2]
        M.rw.GetAtomWithIdx(d2).SetProp("_drop", "1")
        M.rw.AddBond(raw[2][1], end, Chem.BondType.SINGLE)
        d3, at = lraw[3]
        M.rw.GetAtomWithIdx(d3).SetProp("_drop", "1")
        t = rng.choice([x for x in ["PEG", "PS", "PtBA", "PNIPAM", "PMMA", "PCL"] if x != u])
        _block(M, at, [t], [rng.choice(["m", "x", "y"])], "auto", rng=rng)
        m = M.finish()
        if _ring_ok(m):
            return m, "cyclic", dict(kind="tadpole", unit=f"{u}/{t}")
    raise ValueError("no tadpole")


def cyclic_brush(rng):
    """Cyclic brush (counts as cyclic): a ring of a graft backbone unit (side chain in its own
    bracket) and a bridge."""
    for _ in range(40):
        M = _Mol()
        ports, lr, lraw = M.add(rng.choice(RING_LINKERS[:8]))
        start_d, start = lraw[1]
        M.rw.GetAtomWithIdx(start_d).SetProp("_drop", "1")
        bb = rng.choice(["methacrylate", "acrylate", "norbornene"])
        _, real, raw = M.add(BACKBONES[bb], start)
        M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
        M.rw.GetAtomWithIdx(raw[3][0]).SetProp("_drop", "1")
        first = M.rw.GetNumAtoms()
        unit, ends = rng.choice(SIDE)
        _chain(M, raw[3][1], unit, rng.choice(["n", "z", "9", "45"]), "auto", rng=rng)
        side = {i for i in range(first, M.rw.GetNumAtoms()) if not M.rw.GetAtomWithIdx(i).HasProp("_drop")}
        M.groups.append((set(real) | side, rng.choice(["m", "x"])))
        d2, end = lraw[2]
        M.rw.GetAtomWithIdx(d2).SetProp("_drop", "1")
        M.rw.AddBond(raw[2][1], end, Chem.BondType.SINGLE)
        m = M.finish()
        if _ring_ok(m):
            return m, "cyclic", dict(kind="cyclic_brush", unit=f"{bb}-g-{unit}")
    raise ValueError("no cyclic brush")


# ---- cyclic as papers draw it (spec from 31 training-side drawings) ----
# Style 1: the repeat unit drawn as an ordinary chain between brackets, a line from one bracket round to the other
# (under or over the unit, rectangular or an arc). The label follows the checked labels:
# the unit's ring closed through ONE CH2 outside the brackets, or through the linker drawn on the line.
CYC_LINE = {  # copolymer rings pair units of one group, so every joint is a real ester / ether / Si-O / C-C bond
    "rop": {"PLA": "[1*]C(=O)C(C)O[2*]", "PCL": "[1*]C(=O)CCCCCO[2*]", "PGA": "[1*]C(=O)CO[2*]",
            "PBS": "[1*]C(=O)CCC(=O)OCCCCO[2*]", "PET": "[1*]C(=O)c1ccc(C(=O)OCCO[2*])cc1", "PEG": "[1*]CCO[2*]",
            "PPO": "[1*]C(C)CO[2*]", "PTHF": "[1*]CCCCO[2*]"},
    "vinyl": {"PS": "[1*]CC([2*])c1ccccc1", "PMMA": "[1*]CC(C)([2*])C(=O)OC", "PNIPAM": "[1*]CC([2*])C(=O)NC(C)C",
              "PBA": "[1*]CC([2*])C(=O)OCCCC", "PtBA": "[1*]CC([2*])C(=O)OC(C)(C)C"},
    "siloxane": {"PDMS": "[1*][Si](C)(C)O[2*]", "PMVS": "[1*][Si](C)(C=C)O[2*]", "PMPS": "[1*][Si](C)(c1ccccc1)O[2*]"},
}
CYC_LINKERS = {  # drawn on the closing line; [1*] bonds to the first unit's head, [2*] to the last unit's tail
    "rop": ["[1*]OCCn1cc(C[2*])nn1", "[1*]OCCSSCC[2*]", "[1*]OCc1ccc(C[2*])cc1"],
    "vinyl": ["[1*]C(C)(C)C(=O)OCc1cn([2*])nn1", "[1*]C(C)(C)C(=O)OCCSSCCOC(=O)C(C)(C)[2*]", "[1*]Cc1ccc(C[2*])cc1"],
}


TADPOLE_JUNCTIONS = {  # drawn on the closing line; the tail leaves from [3*]'s atom (an N, or a drawn C / O)
    "rop": ["[1*]OCCN([3*])CC[2*]", "[1*]OCC(O[3*])C[2*]", "[1*]OCCN([3*])CC[2*]"],
    # (5+ atoms along the line: a 2-atom vinyl unit then closes a ring of 7+, a macrocycle)
    "vinyl": ["[1*]CCN([3*])CC[2*]", "[1*]CCC([3*])CC[2*]", "[1*]CCN([3*])CC[2*]",
              "[1*]C(C)(C)C(=O)OCCN([3*])CCOC(=O)C(C)(C)[2*]"],
    "siloxane": ["[1*]CCCN([3*])CCC[Si](C)(C)[2*]", "[1*]CCCOCC(O[3*])COCCC[Si](C)(C)[2*]"],
}


def open_label(cx):
    """The label of a closing line drawn without a linker (such as
    "*OCCCCCC(*)=O", cyclic, architecture not drawn): the drawn unit(s) with two open * ends; the closing CH2 that the ring
    label carries (no atom is drawn there) is left out."""
    m = Chem.MolFromSmiles(cx)
    groups = [(list(g.GetAtoms()), g.GetProp("LABEL") if g.HasProp("LABEL") else "n") for g in Chem.GetMolSubstanceGroups(m)
              if g.GetProp("TYPE") == "SRU"]
    br = {a for g, _ in groups for a in g}
    cands = [a.GetIdx() for a in m.GetAtoms() if a.IsInRing() and a.GetIdx() not in br and a.GetDegree() == 2
             and all(n.GetIdx() in br for n in a.GetNeighbors())]
    if len(cands) != 1:
        raise ValueError("no single closing atom")
    c = cands[0]
    rw = Chem.RWMol(m)
    for n in [x.GetIdx() for x in m.GetAtomWithIdx(c).GetNeighbors()]:
        rw.AddBond(n, rw.AddAtom(Chem.Atom(0)), Chem.BondType.SINGLE)
    rw.RemoveAtom(c)
    out = rw.GetMol()
    Chem.ClearMolSubstanceGroups(out)
    Chem.SanitizeMol(out)
    for atoms, lab in groups:  # RDKit drops the brackets with the atom: written again, indices after c moved down
        g = Chem.CreateMolSubstanceGroup(out, "SRU")
        for a in atoms:
            g.AddAtomWithIdx(a - (a > c))
        g.SetProp("LABEL", str(lab))
        g.SetProp("CONNECT", "HT")
    return Chem.MolToCXSmiles(out)


def _mark_end(M, allat, endres):
    """mark the end group's atom on the chain (the layout runs a tail or side chain straight to it)"""
    for e in ([endres] if isinstance(endres, int) else list(endres)):
        if any(nb.GetIdx() in allat for nb in M.rw.GetAtomWithIdx(e).GetNeighbors()):
            M.rw.GetAtomWithIdx(e).SetProp("_tail_end", "1")
            return


def _unit_into(M, at, smi):
    """a fragment bonded from atom `at` through its [1*]; returns (its head atom, the other ports, its real atoms)"""
    _, real, raw = M.add(smi)
    d1, head = raw.pop(1)
    M.rw.GetAtomWithIdx(d1).SetProp("_drop", "1")
    M.rw.AddBond(at, head, Chem.BondType.SINGLE)
    return head, raw, real


def cyclic_line(rng, tail=False, brush=False, force_linker=False):
    """Style 1 (about 45 % of the cyclic drawings; the tadpole and the cyclic brush are built on it): one unit, or two
    of one chemistry (a cyclic copolymer), as a chain between brackets, closed by a line under or over it (rectangular
    or an arc; the renderer draws it from _cl_end / _cl_att); a linker such as a triazole on the line in about a
    quarter of the plain rings. tail=True: a tadpole, a linear chain in its own bracket hangs from the line;
    brush=True: a cyclic brush, a graft backbone unit with its side chain in its own bracket."""
    M = _Mol()
    group = "brush" if brush else rng.choice(["rop", "rop", "rop", "vinyl", "vinyl", "siloxane"])
    shape = ("above" if brush else rng.choice(["below", "below", "arc_below"]) if tail
             else rng.choice(["below", "below", "above", "arc_below", "arc_above"]))
    if group != "rop":
        shape = shape.replace("arc_", "")
    if tail:  # the tail leaves from a drawn atom of a junction on the line
        shape = "below"
        linker = rng.choice(TADPOLE_JUNCTIONS[group])
    elif brush:  # about half the brushes with a drawn linker (then the label is a ring)
        linker = rng.choice(CYC_LINKERS["vinyl"]) if (force_linker or rng.random() < 0.5) else None
    else:
        linker = (rng.choice(CYC_LINKERS[group]) if group in CYC_LINKERS and "arc" not in shape
                  and rng.random() < 0.3 else None)
    junction = None
    if linker:
        _, lr, lraw = M.add(linker)
        (d1, cl), (d2, cr) = lraw[1], lraw[2]
        M.rw.GetAtomWithIdx(d1).SetProp("_drop", "1")
        M.rw.GetAtomWithIdx(d2).SetProp("_drop", "1")
        if 3 in lraw:
            d3, junction = lraw[3]
            M.rw.GetAtomWithIdx(d3).SetProp("_drop", "1")
            M.rw.GetAtomWithIdx(junction).SetProp("_junction", "1")
    else:
        cl = cr = M.rw.AddAtom(Chem.Atom(6))  # the closing line: one CH2 in the label
    for c_, side in ((cl, "L"), (cr, "R")):
        M.rw.GetAtomWithIdx(c_).SetProp("_closure", shape)
        M.rw.GetAtomWithIdx(c_).SetProp("_cl_att", "LR" if cl == cr else side)
    if brush:
        bb = rng.choice(["methacrylate", "methacrylate", "acrylate", "acrylamide"])
        h1, raw, real = _unit_into(M, cl, BACKBONES[bb])
        M.rw.GetAtomWithIdx(raw[3][0]).SetProp("_drop", "1")
        first = M.rw.GetNumAtoms()
        unit, _ = rng.choice(SIDE)
        _mark_end(M, *_chain(M, raw[3][1], unit, rng.choice(["n", "z", "9", "45", "10"]), "auto", rng=rng))
        side_at = {i for i in range(first, M.rw.GetNumAtoms()) if not M.rw.GetAtomWithIdx(i).HasProp("_drop")}
        M.groups.append((set(real) | side_at, rng.choice(["m", "x", "n"])))
        names = [f"{bb}-g-{unit}"]
        tail_d, h2 = raw[2]
        M.rw.GetAtomWithIdx(tail_d).SetProp("_drop", "1")
    else:
        k = 2 if rng.random() < 0.25 else 1
        names = rng.sample(sorted(CYC_LINE[group]), k)
        labs = (rng.sample(["n", "m", "x", "y"], 2) if k == 2 else
                [rng.choice(["n", "n", "m", "x"] if tail else ["n", "n", "n", "m", "x", "3", "6", "7"])])
        at, h1 = cl, None
        for u, lab in zip(names, labs):
            head, raw, real = _unit_into(M, at, CYC_LINE[group][u])
            M.groups.append((set(real), lab))
            h1 = head if h1 is None else h1
            tail_d, at = raw[2]
            M.rw.GetAtomWithIdx(tail_d).SetProp("_drop", "1")
        h2 = at
    M.rw.AddBond(h2, cr, Chem.BondType.SINGLE)
    M.rw.GetAtomWithIdx(h1).SetProp("_cl_end", "L")
    M.rw.GetAtomWithIdx(h2).SetProp("_cl_end", "R")
    if tail:  # from the junction's drawn atom, in its own bracket, with its end group
        t = rng.choice(["PEG", "PEG", "PS", "PtBA", "PNIPAM", "PMMA", "PCL", "PLA"])
        n_before = M.rw.GetNumAtoms()
        _mark_end(M, *_block(M, junction, [t], [rng.choice(["m", "x", "y", "p"])], "auto", rng=rng))
        first = next(nb.GetIdx() for nb in M.rw.GetAtomWithIdx(junction).GetNeighbors() if nb.GetIdx() >= n_before)
        M.rw.GetAtomWithIdx(first).SetProp("_tail_first", "1")
        names.append(f"tail {t}")
    kind = "tadpole" if tail else "cyclic_brush" if brush else "cyc_line"
    return M.finish(), "cyclic", dict(kind=kind, unit="/".join(names), shape=shape, linker=bool(linker))


RAFT_UNITS = {  # (from S to the CH2: the S on the substituted carbon, as RAFT puts it; from the CH2 back to S)
    "PNIPAM": "[1*]C(C[2*])C(=O)NC(C)C", "PS": "[1*]C(C[2*])c1ccccc1", "PMMA": "[1*]C(C)(C[2*])C(=O)OC",
    "PtBA": "[1*]C(C[2*])C(=O)OC(C)(C)C", "PBA": "[1*]C(C[2*])C(=O)OCCCC", "PAA": "[1*]C(C[2*])C(=O)O",
    "PDMAEMA": "[1*]C(C)(C[2*])C(=O)OCCN(C)C",
}
RAFT_BRIDGES = ["[1*]CC[2*]", "[1*]CC[2*]", "[1*]C(c1ccccc1)CCC(c1ccccc1)[2*]", "[1*]CCCC[2*]"]


def cyclic_raft_ring(rng):
    """Style 2 (about 15 %): ring-expansion RAFT drawn as one compact ring:
    S-C(=S)-S in the middle, on each side one segment in round brackets with its S on the
    substituted carbon (CH(R) or C(CH3)(R)), the two segments' CH2 ends joined through a short bridge (CH2CH2 or an
    initiator residue)."""
    M = _Mol()
    _, lr, lraw = M.add("[1*]SC(=S)S[2*]")
    (d1, sa), (d2, sb) = lraw[1], lraw[2]
    M.rw.GetAtomWithIdx(d1).SetProp("_drop", "1")
    M.rw.GetAtomWithIdx(d2).SetProp("_drop", "1")
    u1 = rng.choice(sorted(RAFT_UNITS))
    u2 = u1 if rng.random() < 0.6 else rng.choice([u for u in sorted(RAFT_UNITS) if u != u1])
    labs = ["n", "n"] if u1 == u2 and rng.random() < 0.5 else rng.sample(["n", "m", "x", "y"], 2)
    head, raw, real = _unit_into(M, sb, RAFT_UNITS[u1])  # S -> CH(R) -> CH2
    M.groups.append((set(real), labs[0]))
    M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
    br = rng.choice(RAFT_BRIDGES)
    _, braw, _ = _unit_into(M, raw[2][1], br)
    M.rw.GetAtomWithIdx(braw[2][0]).SetProp("_drop", "1")
    head, raw, real = _unit_into(M, braw[2][1], UNITS[u2])  # CH2 -> CH(R) -> S
    M.groups.append((set(real), labs[1]))
    M.rw.GetAtomWithIdx(raw[2][0]).SetProp("_drop", "1")
    M.rw.AddBond(raw[2][1], sa, Chem.BondType.SINGLE)
    m = M.finish()
    m.SetProp("_round_brackets", "1")
    return m, "cyclic", dict(kind="raft_ring", unit=f"{u1}/{u2}", bridge=br)


def cyclic_tadpole(rng):
    return cyclic_line(rng, tail=True)


def cyclic_brush_line(rng):
    return cyclic_line(rng, brush=True)


def cyclic_brush_linked(rng):
    """a cyclic brush with a drawn linker on its line"""
    return cyclic_line(rng, brush=True, force_linker=True)


def cyclic(rng):
    """A cyclic polymer: 1-2 bracketed units (cyclic homo- or diblock) closed by a long bridge (click triazole, ester,
    amide, disulfide, RCM olefin, glycol, xylylene ...) so the ring is a macrocycle (>= 14 atoms, >= 16 with an
    aromatic ring in the contour); a figure-eight (two macrocycles on one carbon); or (~10 %) a small cyclic siloxane.
    Every bracket sits on a ring bond and there is no open end."""
    for _ in range(40):
        m, a, meta = _cyclic_once(rng)
        if meta["kind"] == "small_siloxane" or _ring_ok(m):
            return m, a, meta
    raise ValueError("no macrocycle")


def star_block_arms(rng):
    return star_symmetric(rng, block=True)


# shares: stars mostly polyol cores with identical arms, counted ~15 %,
# miktoarm AB2 / AB3 ~10 %, block arms ~10 %; networks form A ~60 %, node ~25 %, crosslinker unit ~15 %
# row shares: star 50/25/15/10, cyclic 50/20/20/10
BUILDERS2 = {"star": [star_symmetric] * 10 + [star_count_arm] * 5 + [star_block_arms] * 3 + [star_mikto] * 2,
             "graft_comb": [graft],
             "network": [network] * 10 + [network_node] * 8 + [network_xl_unit] * 2,  # node ~40 %
             "dendritic_hyperbranched": [hyperbranched] * 6 + [dendrimer_full] * 4,
             # cyclic: style 1 ~45 %, RAFT ring ~15 %, tadpole ~20 %, cyclic brush ~20 %
             "cyclic": [cyclic_line] * 10 + [cyclic_raft_ring] * 2 + [cyclic_tadpole] * 4 + [cyclic_brush_line] * 4}
_BAD = [Chem.MolFromSmarts(x) for x in ("[O,N,S]-[Cl,Br,I]", "[CX4](C)(C)(C(=O))N(C=O)", "N(C=O)CCSC(=S)", "[#6;!$(C=O)][CX3;!R](=O)[#6;!$(C=O)]",
                                         "[OX2]C(=O)C(=O)", "[NX3;!R](C=O)C=O", "[Si]OC(=O)", "[OX2][OX2]", "[OX2][SX2]", "[OX2][NX3;!$(N=O)]", "C(=O)OC(=O)", "[OX2][OX1]",
                                         "[NX3][NX3]", "[OX2]C(=O)[OX2][CX3]=O", "[Si][Si]")]


def brackets_ok(m, meta) -> bool:
    """Every repeat unit has exactly two crossing bonds (two drawn brackets); exceptions: the arm-count bracket of a
    counted-arm star (one bond to the core, closed by the renderer) and the 4-ended crosslinker unit of a network."""
    for g in Chem.GetMolSubstanceGroups(m):
        if g.GetProp("TYPE") != "SRU":
            continue
        atoms = set(g.GetAtoms())
        n = sum(1 for b in m.GetBonds() if (b.GetBeginAtomIdx() in atoms) != (b.GetEndAtomIdx() in atoms))
        lab = g.GetProp("LABEL") if g.HasProp("LABEL") else ""
        if n == 2:
            continue
        if n == 1 and meta.get("kind") == "count_arm" and lab.isdigit():
            continue
        if n == 4 and meta.get("kind") in ("xl_unit", "node"):
            continue
        if n == 2 and meta.get("kind") == "small_siloxane":
            continue
        if n == 3 and meta.get("kind") == "hyperbranched":  # an AB2 unit: three ends
            continue
        if n == 3 and meta.get("kind") == "form_A":  # two drawn brackets + the bridge bond (token only)
            continue
        return False
    return True


def pick_builder(rng, arch):
    """the builder (kind) first, so retries after a rejected drawing keep the kind shares"""
    f = rng.choice(BUILDERS2[arch])
    if f is graft:  # the backbone too, so a geometry rejection does not move the backbone shares
        return graft_with(rng.choices(list(GRAFT_BB_W), list(GRAFT_BB_W.values()))[0])
    return f


def graft_with(bb):
    def g(rng):
        return graft(rng, bb=bb)
    g.__name__ = "graft"
    g.bb = bb
    return g


def node_with(system):
    def g(rng):
        return network_node(rng, system=system)
    g.__name__ = "network_node"
    return g


def sheet_quota(arch, n=30):
    """the kinds of one sheet in the row shares, filled after the geometry
    check; new kinds shown at least twice"""
    if arch == "star":
        q = [star_symmetric] * 15 + [star_count_arm] * 8 + [star_block_arms] * 4 + [star_mikto] * 3
    elif arch == "network":
        q = ([network] * 15 + [node_with("silica / PDMS (TEOS)"), node_with("siloxane node"),
             node_with("PU, R diisocyanate / PEG"), node_with("epoxy, R diamine")] + [network_node] * 8 + [network_xl_unit] * 3)
    elif arch == "graft_comb":
        # (siloxane backbones left out until their brackets fit: two methyls on every Si leave no room, v13 open item)
        q = [graft_with(b) for b, k in (("methacrylate", 13), ("acrylate", 6), ("acrylamide", 3),
                                        ("norbornene", 2), ("cellulose", 4), ("chitosan", 2)) for _ in range(k)]
    elif arch == "combined":  # (builder, the architecture it draws): multi-unit grafts, miktoarm, block arms, xl units
        g = [graft_with(b) for b, k in (("methacrylate", 9), ("acrylate", 4), ("acrylamide", 2),
                                        ("norbornene", 1), ("cellulose", 2), ("chitosan", 2)) for _ in range(k)]
        q = g + [star_mikto] * 5 + [star_block_arms] * 3 + [network_xl_unit] * 2
    else:
        return None
    return (q + q)[:n]


COMBINED_ARCH = {"graft": "graft_comb", "star_mikto": "star", "star_block_arms": "star", "network_xl_unit": "network"}


def sample2(rng, arch, tries=200, builder=None):
    """A structure of `arch` that passes the junction checks and that the scorer files under the same architecture."""
    from polymer_eval import polymer
    for _ in range(tries):
        f = builder or rng.choice(BUILDERS2[arch])
        try:
            m, a, meta = f(rng)
        except Exception:  # noqa: BLE001
            continue
        if any(m.HasSubstructMatch(q) for q in _BAD) or not brackets_ok(m, meta):
            continue
        cx = Chem.MolToCXSmiles(m)
        if meta.get("kind") == "full_dendrimer":
            return m, cx, dict(meta, builder=f.__name__, arch_not_drawn=True)
        if meta.get("kind") in ("cyc_line", "cyclic_brush") and not meta.get("linker"):
            # a closing line through no drawn atom: the unit(s) with open * ends, cyclic not drawn
            try:
                cx = open_label(cx)
            except Exception:  # noqa: BLE001
                continue
            if polymer.read(cx).ok:
                return m, cx, dict(meta, builder=f.__name__, arch_not_drawn=True)
            continue
        p = polymer.read(cx)
        if p.ok and polymer.architecture_of(p) == arch:
            return m, cx, dict(meta, builder=f.__name__)
    raise ValueError(f"no {arch} structure")


if __name__ == "__main__":
    from polymer_eval import polymer
    rng = random.Random(1)
    for arch, fs in BUILDERS2.items():
        for f in fs:
            for _ in range(3):
                m, a, meta = f(rng)
                cx = Chem.MolToCXSmiles(m)
                p = polymer.read(cx)
                print(arch, f.__name__, polymer.architecture_of(p), cx[:120])


# ---- layouts as papers draw them (the renderer keeps them when the molecule has _keep_xy) ----
from rdkit.Chem import rdDepictor  # noqa: E402
from rdkit.Geometry import Point2D  # noqa: E402

DX, DY = 1.299, 0.375  # a 1.5 bond at 30 degrees: zigzag step and half height


def _stars(m):
    return [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0 and not a.HasProp("dummyLabel") and a.GetDegree() == 1]


def _zig(path, x0=0.0, y0=0.0, down=False, rng=None):
    """{atom: Point2D}: a horizontal zigzag (or, down=True, a vertical one going down)."""
    out = {}
    for k, a in enumerate(path):
        if down:
            out[a] = Point2D(x0 + (DY if k % 2 else -DY), y0 - k * DX)
        else:
            out[a] = Point2D(x0 + k * DX, y0 + (DY if k % 2 else -DY))
    return out


def _far(m, start, avoid):
    """the atom farthest from start without entering `avoid`, and the path to it"""
    best, seen, stack = [start], {start}, [[start]]
    while stack:
        p = stack.pop()
        if len(p) > len(best):
            best = p
        for nb in m.GetAtomWithIdx(p[-1]).GetNeighbors():
            j = nb.GetIdx()
            if j not in seen and j not in avoid:
                seen.add(j)
                stack.append(p + [j])
    return best


def _h_full_length(m):
    """An explicit end H (O-[...]n-H) at a full bond length, straight on from its O, so the bracket has room."""
    from rdkit.Geometry import Point3D
    c = m.GetConformer()
    for a in m.GetAtoms():
        if a.GetAtomicNum() != 1 or a.GetDegree() != 1:
            continue
        o = a.GetNeighbors()[0]
        prev = [n for n in o.GetNeighbors() if n.GetIdx() != a.GetIdx()]
        po = c.GetAtomPosition(o.GetIdx())
        if prev:
            pp = c.GetAtomPosition(prev[0].GetIdx())
            dx, dy = po.x - pp.x, po.y - pp.y
        else:
            ph = c.GetAtomPosition(a.GetIdx())
            dx, dy = ph.x - po.x, ph.y - po.y
        n_ = (dx * dx + dy * dy) ** 0.5 or 1.0
        c.SetAtomPosition(a.GetIdx(), Point3D(po.x + 1.5 * dx / n_, po.y + 1.5 * dy / n_, 0.0))


def _ions_near(m):
    """a lone counter-ion next to the nearest atom of opposite charge (outside, away from that atom's bonds)"""
    from rdkit.Geometry import Point3D
    if not m.GetNumConformers():
        return
    c = m.GetConformer()
    for a in m.GetAtoms():
        q = a.GetFormalCharge()
        if a.GetDegree() or not q:
            continue
        partners = [b for b in m.GetAtoms() if b.GetDegree() and b.GetFormalCharge() * q < 0]
        if not partners:
            continue
        pa = c.GetAtomPosition(a.GetIdx())
        t = min(partners, key=lambda b: (c.GetAtomPosition(b.GetIdx()) - pa).Length())
        pt = c.GetAtomPosition(t.GetIdx())
        vx = vy = 0.0
        for n in t.GetNeighbors():
            pn = c.GetAtomPosition(n.GetIdx())
            vx, vy = vx + pt.x - pn.x, vy + pt.y - pn.y
        nrm = (vx * vx + vy * vy) ** 0.5 or 1.0
        c.SetAtomPosition(a.GetIdx(), Point3D(pt.x + 1.1 * vx / nrm, pt.y + 1.1 * vy / nrm, 0.0))
    m.SetProp("_ionic_only", "1")


def _apply(m, cmap):
    m.SetProp("_big", "1")  # real complex crops are wider than the old synthetic ones (improvement thread)
    m.SetProp("_no_names", "1")  # no reagent names (AIBN, CPDB ...) as end groups
    cmap = {a: p for a, p in cmap.items() if not m.GetAtomWithIdx(a).IsInRing()}  # rings keep their shape
    rdDepictor.SetPreferCoordGen(False)
    rdDepictor.Compute2DCoords(m, coordMap=cmap, canonOrient=False)
    _h_full_length(m)
    _ions_near(m)
    m.SetProp("_keep_xy", "1")
    m.SetProp("_tight_count", "1")
    return m


def geometry_ok(m) -> bool:
    """False when a bond is much longer than the median or two bonds cross (broken layouts)."""
    import numpy as np
    if m.HasProp("_layout_failed"):
        return False
    if not m.GetNumConformers():
        return True
    c = m.GetConformer()
    xy = np.array([[c.GetAtomPosition(i).x, c.GetAtomPosition(i).y] for i in range(m.GetNumAtoms())])
    def line(b):  # a bond to the closing line of a style 1 cyclic drawing
        u, v = b.GetBeginAtom(), b.GetEndAtom()
        return (u.HasProp("_cl_end") and v.HasProp("_cl_att")) or (v.HasProp("_cl_end") and u.HasProp("_cl_att"))
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds() if not line(b)]
    L = np.array([np.linalg.norm(xy[i] - xy[j]) for i, j in bonds])
    if not len(L) or L.max() > 1.6 * np.median(L) or L.min() < 0.5 * np.median(L):
        return False
    def cross(p1, p2, p3, p4):
        d = lambda a, b, c_: (b[0] - a[0]) * (c_[1] - a[1]) - (b[1] - a[1]) * (c_[0] - a[0])
        return d(p1, p2, p3) * d(p1, p2, p4) < 0 and d(p3, p4, p1) * d(p3, p4, p2) < 0
    for x, (i, j) in enumerate(bonds):
        for k, l in bonds[x + 1:]:
            if len({i, j, k, l}) == 4 and cross(xy[i], xy[j], xy[k], xy[l]):
                return False
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1) ** 0.5
    np.fill_diagonal(d2, 1e9)
    if d2.min() <= 0.45 * np.median(L):  # no two atoms (labels) on top of each other
        return False
    # a style 1 cyclic: the closing line the renderer draws (render_article, rectangular form) crosses no bond and
    # passes no atom
    ends = {a.GetProp("_cl_end"): a.GetIdx() for a in m.GetAtoms() if a.HasProp("_cl_end")}
    atts = {s_: a.GetIdx() for a in m.GetAtoms() if a.HasProp("_cl_att") for s_ in a.GetProp("_cl_att")}
    if set(ends) == {"L", "R"} and set(atts) == {"L", "R"}:
        h1, h2, cl, cr = ends["L"], ends["R"], atts["L"], atts["R"]
        bl_ = float(np.median(L))
        below = "below" in m.GetAtomWithIdx(cl).GetProp("_closure")
        yb = (xy[cl][1] + xy[cr][1]) / 2
        xl = (min(xy[h1][0], xy[cl][0] - 0.3 * bl_) if cl == cr else xy[h1][0]) - 0.95 * bl_
        xr = (max(xy[h2][0], xy[cr][0] + 0.3 * bl_) if cl == cr else xy[h2][0]) + (1.75 if below else 0.95) * bl_
        pts = [xy[h1], np.array([xl, xy[h1][1]]), np.array([xl, yb]), xy[cl], None,
               xy[cr], np.array([xr, yb]), np.array([xr, xy[h2][1]]), xy[h2]]
        segs = [(p_, q_) for p_, q_ in zip(pts, pts[1:]) if p_ is not None and q_ is not None]
        own = {h1, h2, cl, cr}
        for p_, q_ in segs:
            for i, j in bonds:
                if not {i, j} & own and cross(p_, q_, xy[i], xy[j]):
                    return False
            v = q_ - p_
            for a in range(len(xy)):
                if a in own:
                    continue
                t = float(np.clip((xy[a] - p_) @ v / ((v @ v) or 1.0), 0.0, 1.0))
                if np.linalg.norm(xy[a] - (p_ + t * v)) < 0.35 * bl_:
                    return False
    return True


def _turned(m, a, b, bb):
    """RDKit's layout rotated so a -> b runs left to right, flipped so the side chains hang below."""
    import math
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(m)
    c = m.GetConformer()
    pa, pb = c.GetAtomPosition(a), c.GetAtomPosition(b)
    ang = -math.atan2(pb.y - pa.y, pb.x - pa.x)
    ca, sa = math.cos(ang), math.sin(ang)
    pts = [(p.x * ca - p.y * sa, p.x * sa + p.y * ca) for p in (c.GetAtomPosition(i) for i in range(m.GetNumAtoms()))]
    ybb = sum(pts[i][1] for i in bb) / len(bb)
    rest = [p[1] for i, p in enumerate(pts) if i not in set(bb)]
    flip = -1.0 if rest and sum(rest) / len(rest) > ybb else 1.0
    from rdkit.Geometry import Point3D
    for i, (x, y) in enumerate(pts):
        c.SetAtomPosition(i, Point3D(x, flip * y, 0.0))
    _h_full_length(m)
    _ions_near(m)
    m.SetProp("_keep_xy", "1")
    m.SetProp("_tight_count", "1")
    m.SetProp("_big", "1")
    m.SetProp("_no_names", "1")
    return m


def _closure_layout(m, rng):
    """Style 1 cyclic (render_article draws the closing line): the unit(s) as a horizontal zigzag from the left end
    (_cl_end L) to the right end (_cl_end R), each end with a placeholder bond pointing out along the line (so its own
    substituents turn up or down), a long side chain straight away from the line, the line on the side with fewer
    pendant groups, the closing atom (or the linker, RDKit's own shape laid flat) under / over everything, a tadpole's
    tail straight on from there."""
    import numpy as np
    from rdkit.Geometry import Point3D
    def one(prop, val):
        return next(a.GetIdx() for a in m.GetAtoms() if a.HasProp(prop) and val in a.GetProp(prop))
    h1, h2, cl, cr = one("_cl_end", "L"), one("_cl_end", "R"), one("_cl_att", "L"), one("_cl_att", "R")
    shape = m.GetAtomWithIdx(cl).GetProp("_closure")
    below = "below" in shape
    n0 = m.GetNumAtoms()
    rw = Chem.RWMol(m)
    rw.RemoveBond(h1, cl)
    rw.RemoveBond(h2, cr)
    x1, x2 = rw.AddAtom(Chem.Atom(0)), rw.AddAtom(Chem.Atom(0))  # placeholders for the line's two short ends
    rw.AddBond(h1, x1, Chem.BondType.SINGLE)
    rw.AddBond(h2, x2, Chem.BondType.SINGLE)
    om = rw.GetMol()
    om.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(om)
    frags = Chem.GetMolFrags(om)
    main = set(next(f for f in frags if h1 in f)) - {x1, x2}
    if cl in main or h2 not in main or h1 == h2:
        raise ValueError("the closing line is not outside the unit chain")
    path = list(Chem.GetShortestPath(om, h1, h2))
    cmap = _zig(path)
    if len(path) % 2 == 0:  # the two ends level (the line's two brackets side by side): the last bond horizontal
        cmap[h2] = Point2D(cmap[h2].x, cmap[h1].y)
    cmap[x1] = Point2D(cmap[h1].x - DX, cmap[h1].y)
    cmap[x2] = Point2D(cmap[h2].x + DX, cmap[h2].y)
    def no_ring(seq):
        out = []
        for a in seq:
            if om.GetAtomWithIdx(a).IsInRing():
                break
            out.append(a)
        return out
    te = [a.GetIdx() for a in m.GetAtoms() if a.HasProp("_tail_end")]
    if te and te[0] in main:  # a brush: the side chain from its branch atom straight to its end group
        root_ = min(path, key=lambda i: len(Chem.GetShortestPath(om, i, te[0])))
        side = no_ring(list(Chem.GetShortestPath(om, root_, te[0]))[1:])
    else:
        side = max((no_ring(_far(om, nb.GetIdx(), set(path) | {x1, x2})) for i in path
                    for nb in om.GetAtomWithIdx(i).GetNeighbors() if nb.GetIdx() not in path and nb.GetIdx() not in (x1, x2)),
                   key=len, default=[])
    forced = set()
    if len(side) > 3:  # a brush's side chain (or a long ester) straight away from the line, from the unit's middle
        root = next(i for i in path if om.GetBondBetweenAtoms(i, side[0]) is not None)
        r, sg = cmap[root], (1.0 if below else -1.0)
        x0 = r.x - DX / 2 if root == path[-1] else r.x + DX / 2 if root == path[0] else r.x
        for k_, a in enumerate(side):
            cmap[a] = Point2D(x0 + (0.3 if k_ % 2 == 0 else -0.3), r.y + sg * 1.3 * (k_ + 1))
    else:  # pendant groups (2+ atoms: phenyl, ester, amide) straight away from the line, all on one side
        sg = 1.0 if below else -1.0
        for i in path:
            subs = [nb.GetIdx() for nb in om.GetAtomWithIdx(i).GetNeighbors()
                    if nb.GetIdx() not in path and nb.GetIdx() not in (x1, x2) and nb.GetDegree() > 1]
            if subs:
                big = max(subs, key=lambda a: len(_far(om, a, set(path))))
                cmap[big] = Point2D(cmap[i].x, cmap[i].y + sg * 1.5)
                forced.add(big)  # a phenyl's first atom too: one fixed ring atom sets the ring's direction
    keep = {a: q for a, q in cmap.items() if a in forced or not om.GetAtomWithIdx(a).IsInRing()}
    rdDepictor.SetPreferCoordGen(False)
    rdDepictor.Compute2DCoords(om, coordMap=keep, canonOrient=False)
    conf = om.GetConformer()
    P = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(om.GetNumAtoms())])
    yp = P[path, 1].mean()
    pend = [a for a in main if a not in path]
    if pend and len(side) <= 3 and m.GetAtomWithIdx(cl).GetDegree() <= 2:  # the line on the side with fewer pendants
        dy = float(np.mean(P[pend, 1] - yp))
        if abs(dy) > 0.3 and (dy < 0) == below:
            below = not below
            shape = shape.replace("below", "_tmp").replace("above", "below").replace("_tmp", "above")
            for c_ in {cl, cr}:
                m.GetAtomWithIdx(c_).SetProp("_closure", shape)
    ys = P[sorted(main), 1]
    yc = (ys.min() - 1.9) if below else (ys.max() + 1.3)  # below: room for the count under the right bracket
    xc = (P[h1, 0] + P[h2, 0]) / 2
    clo = sorted(set(next(f for f in frags if cl in f)))
    if cl != cr:  # a linker: RDKit's own shape, turned so cl -> cr runs left to right, its bulk away from the chain
        jn = [a.GetIdx() for a in m.GetAtoms() if a.HasProp("_junction")]
        tf = [a.GetIdx() for a in m.GetAtoms() if a.HasProp("_tail_first")]
        te = [a.GetIdx() for a in m.GetAtoms() if a.HasProp("_tail_end")]
        tail_set = set()
        if jn and tf and te:  # a tadpole's tail: everything past the junction
            stack = [tf[0]]
            while stack:
                a = stack.pop()
                if a in tail_set or a == jn[0]:
                    continue
                tail_set.add(a)
                stack += [n.GetIdx() for n in om.GetAtomWithIdx(a).GetNeighbors()]
        v = P[cr] - P[cl]
        ang = -np.arctan2(v[1], v[0])
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        Q = (P[clo] - P[cl]) @ R.T
        if (Q[:, 1].mean() > 0) == below:
            Q[:, 1] *= -1
        Q += np.array([xc - Q[clo.index(cr), 0] / 2, yc])
        lk = [i for i, a in enumerate(clo) if a not in tail_set]
        if below:  # the linker's own groups clear of the chain above it
            Q[:, 1] -= max(0.0, Q[lk, 1].max() - (ys.min() - 1.2))
        else:
            Q[:, 1] += max(0.0, (ys.max() + 1.2) - Q[lk, 1].min())
        for a, q in zip(clo, Q):
            conf.SetAtomPosition(a, Point3D(float(q[0]), float(q[1]), 0.0))
        if tail_set:
            tp = no_ring(list(Chem.GetShortestPath(om, jn[0], te[0]))[1:])
            jp = conf.GetAtomPosition(jn[0])
            sg = -1.0 if below else 1.0
            fix = {a: Point2D(conf.GetAtomPosition(a).x, conf.GetAtomPosition(a).y) for a in range(om.GetNumAtoms())
                   if a not in tail_set and (a in clo or not om.GetAtomWithIdx(a).IsInRing())}
            for k_, a in enumerate(tp):
                fix[a] = Point2D(jp.x + (0.3 if k_ % 2 == 0 else -0.3), jp.y + sg * 1.3 * (k_ + 1))
            rdDepictor.Compute2DCoords(om, coordMap=fix, canonOrient=False)
            conf = om.GetConformer()
    else:
        conf.SetAtomPosition(cl, Point3D(float(xc), float(yc), 0.0))
        roots = [n.GetIdx() for n in om.GetAtomWithIdx(cl).GetNeighbors()]
        if roots:  # the tadpole's tail, straight on from the line, then RDKit for its branches
            tp = (no_ring(list(Chem.GetShortestPath(om, cl, te[0]))[1:]) if te and te[0] not in main
                  else no_ring(_far(om, roots[0], {cl})))
            sg = -1.0 if below else 1.0
            fix = {a: Point2D(conf.GetAtomPosition(a).x, conf.GetAtomPosition(a).y) for a in main | {x1, x2}
                   if not om.GetAtomWithIdx(a).IsInRing()}
            fix[cl] = Point2D(float(xc), float(yc))
            for k_, a in enumerate(tp):
                fix[a] = Point2D(xc + (0.3 if k_ % 2 == 0 else -0.3), yc + sg * 1.3 * (k_ + 1))
            rdDepictor.Compute2DCoords(om, coordMap=fix, canonOrient=False)
            conf = om.GetConformer()
    out = Chem.Conformer(n0)
    for i in range(n0):
        out.SetAtomPosition(i, conf.GetAtomPosition(i))
    m.RemoveAllConformers()
    m.AddConformer(out, assignId=True)
    _h_full_length(m)
    _ions_near(m)
    for prop in ("_keep_xy", "_tight_count", "_big", "_no_names"):
        m.SetProp(prop, "1")
    return m


def _chair_graft(m, rng):
    """A polysaccharide graft backbone drawn as chairs side by side (as synth/render_article.py draws linear
    polysaccharides), the side chain straight up from C6 or down from the C2 amine; the chairs' front edges are drawn
    heavy (prop _chair_bold). None when no bracketed pyranose is found."""
    from synth.render_article import _CHAIR, _CHAIR_STEP, _pyranose
    sgs = [set(g.GetAtoms()) for g in Chem.GetMolSubstanceGroups(m)]
    crossings = []
    for k, atoms in enumerate(sgs):
        for bnd in m.GetBonds():
            i, j = bnd.GetBeginAtomIdx(), bnd.GetEndAtomIdx()
            if (i in atoms) != (j in atoms):
                crossings.append((i, j, k) if i in atoms else (j, i, k))
    units = [u for k, a in enumerate(sgs) for u in [_pyranose(m, a, crossings, k)] if u]
    if not units:
        return None
    nxt = {a: b for a, u in enumerate(units) for b, v in enumerate(units)
           if a != b and m.GetBondBetweenAtoms(u["C1"], v["O4"]) is not None}
    first = next((a for a in range(len(units)) if a not in nxt.values()), 0)
    seq = [first]
    while seq[-1] in nxt and nxt[seq[-1]] not in seq:
        seq.append(nxt[seq[-1]])
    if len(seq) != len(units):
        return None
    bl = 1.5
    cmap, bold, core = {}, [], set()
    for pos, a in enumerate(seq):
        for name, (x, y) in _CHAIR.items():
            cmap[units[a][name]] = Point2D(bl * (x + pos * _CHAIR_STEP), bl * y)
            core.add(units[a][name])
        bold.append((units[a]["C3"], units[a]["C2"]))
    nested = [g for g in sgs if not any(g & set(u.values()) for u in units)]
    side_atoms = set().union(*nested) if nested else set()
    for a in seq:
        u = units[a]
        for name in ("C5", "C2", "C3"):
            for nb in m.GetAtomWithIdx(u[name]).GetNeighbors():
                x = nb.GetIdx()
                if x in core:
                    continue
                path = _far(m, x, core)
                if not set(path) & side_atoms:
                    continue
                r = cmap[u[name]]
                sg = 1.0 if name == "C5" else -1.0  # C6 up from the chair's top, the C2 amine down
                for t, at in enumerate(path):
                    if m.GetAtomWithIdx(at).IsInRing():
                        break
                    cmap[at] = Point2D(r.x + (0.3 if t % 2 == 0 else -0.3), r.y + sg * 1.3 * (t + 1))
    rdDepictor.SetPreferCoordGen(False)
    rdDepictor.Compute2DCoords(m, coordMap=cmap, canonOrient=False)
    _h_full_length(m)
    _ions_near(m)
    for prop in ("_keep_xy", "_tight_count", "_big", "_no_names"):
        m.SetProp(prop, "1")
    m.SetProp("_chair_bold", ";".join(f"{i}-{j}" for i, j in bold))
    return m


def layout(m, meta, rng):
    """Paper layouts: graft = horizontal backbone, side chain straight down; network form A = two horizontal chains,
    one above the other, the crosslinker between them; star with a count = core, then the arm to the right.
    Symmetric stars keep RDKit's radial layout."""
    m = Chem.Mol(m)
    if meta.get("kind") != "count_arm":
        m.SetProp("_no_written_c", "1")
    if meta.get("kind") in ("form_A", "node", "xl_unit") and rng.random() < 0.3:
        m.SetProp("_wavy_ends", "1")  # open ends drawn wavy (about a third of the real network crops)
    if meta.get("kind") == "graft" and meta.get("backbone") in ("cellulose", "chitosan"):
        try:
            out = _chair_graft(m, rng)
            if out is not None:
                return out
        except Exception:  # noqa: BLE001
            pass
    if any(a.HasProp("_cl_end") for a in m.GetAtoms()):  # style 1 cyclic: the closing line drawn by the renderer
        try:
            return _closure_layout(m, rng)
        except Exception:  # noqa: BLE001
            m.SetProp("_layout_failed", "1")  # geometry_ok rejects it
            return m
    st = _stars(m)
    try:
        bbe = [a.GetIdx() for a in m.GetAtoms() if a.HasProp("_bb_end")]
        if meta.get("kind") == "graft" and (len(st) >= 2 or len(bbe) == 2):
            a, b = (bbe if len(bbe) == 2 else
                    max(((x, y) for x in st for y in st if x < y), key=lambda p: len(Chem.GetShortestPath(m, *p))))
            bb = list(Chem.GetShortestPath(m, a, b))
            if any(m.GetAtomWithIdx(i).IsInRing() for i in bb):  # styrene, norbornene: turn RDKit's own layout
                return _turned(m, a, b, bb)
            cmap = _zig(bb)
            # the longest branch off the backbone goes straight down from its branch atom
            side = max((_far(m, nb.GetIdx(), set(bb)) for i in bb for nb in m.GetAtomWithIdx(i).GetNeighbors()
                        if nb.GetIdx() not in bb), key=len, default=[])
            if len(side) > 3:
                root = next(i for i in bb if m.GetBondBetweenAtoms(i, side[0]) is not None)
                x0 = cmap[root].x
                if len(side) > 5 and rng.random() < 0.85:  # down three bonds, then outward under the chain (wide, as real)
                    cmap.update(_zig(side[:3], x0, cmap[root].y - DX, down=True))
                    last = cmap[side[2]]
                    xs_ = [cmap[i].x for i in bb]
                    sgn = 1.0 if x0 >= (min(xs_) + max(xs_)) / 2 else -1.0  # away from the rest of the backbone
                    for t, a in enumerate(side[3:], 1):
                        cmap[a] = Point2D(last.x + sgn * t * DX, last.y - DX + (DY if t % 2 else -DY))
                else:
                    cmap.update(_zig(side, x0, cmap[root].y - DX, down=True))
            return _apply(m, cmap)
        if meta.get("kind") == "form_A" and len(st) == 4:
            pairs = [((st[0], st[1]), (st[2], st[3])), ((st[0], st[2]), (st[1], st[3])), ((st[0], st[3]), (st[1], st[2]))]
            best = None
            for p1, p2 in pairs:
                q1, q2 = Chem.GetShortestPath(m, *p1), Chem.GetShortestPath(m, *p2)
                if not set(q1) & set(q2) and (best is None or len(q1) + len(q2) < best[0]):
                    best = (len(q1) + len(q2), list(q1), list(q2))
            if best:
                _, c1, c2 = best
                # the crosslinker: the shortest path from chain 1 to chain 2, drawn straight down between them
                link = min((list(Chem.GetShortestPath(m, i, j)) for i in c1 for j in c2), key=len)
                k = len(link) - 1
                cmap = _zig(c1)
                top = cmap[link[0]]
                # the bridge runs down and to the side (real form A crops are landscape, 815 x 568 px median), the
                # second chain offset by it; a short bridge straight down
                diag = k >= 4 and rng.random() < FORM_A_DIAG
                gap = max(2.6, (2 * DX + (k - 2) * DX * 0.45) if diag else k * DX * rng.uniform(0.85, 1.0))
                shift = (0.85 * (k - 2) * DX if diag else 0.0) * (1.0 if rng.random() < 0.5 else -1.0)
                x2 = top.x + shift - c2.index(link[-1]) * DX
                cmap.update(_zig(c2, x2, top.y - gap))
                bot = cmap[link[-1]]
                # straight down from chain 1, across, straight down into chain 2 (clear of both chains' pendants)
                A_ = np.array([top.x, top.y - DX]) if diag else np.array([top.x, top.y])
                B_ = np.array([bot.x, bot.y + DX]) if diag else np.array([bot.x, bot.y])
                v = B_ - A_
                nrm = np.array([-v[1], v[0]]) / (np.linalg.norm(v) or 1.0)
                for t, a in enumerate(link[1:-1], 1):
                    if m.GetAtomWithIdx(a).IsInRing():  # rings keep their shape (RDKit places them)
                        continue
                    if diag:
                        f = (t - 1) / max(1, k - 2)
                        q = A_ + v * f + (nrm * (0.3 if t % 2 else -0.3) if 1 < t < k - 1 else 0.0)
                    else:
                        q = np.array([top.x + (DY if t % 2 else -DY), top.y + (bot.y - top.y) * t / k])
                    cmap[a] = Point2D(float(q[0]), float(q[1]))
                if rng.random() < 0.15:  # side by side: the two chains upright, the bridge across (portrait: rare)
                    cmap = {a: Point2D(-p.y, p.x) for a, p in cmap.items()}
                return _apply(m, cmap)
        if meta.get("kind") in ("cyclic", "raft_ring") and rng.random() < 0.75:
            import math
            ri = m.GetRingInfo()
            big = max(ri.AtomRings(), key=len)
            n_ = len(big)
            asp = 1.0 if rng.random() < 0.6 else rng.uniform(1.4, 1.9)  # a circle or an ellipse
            # points at equal arc length on the ellipse x = A cos t, y = B sin t, perimeter = n_ * 1.5
            ts = [2 * math.pi * i / 2000 for i in range(2001)]
            seg = [math.hypot(asp * (math.cos(t2) - math.cos(t1)), math.sin(t2) - math.sin(t1)) for t1, t2 in zip(ts, ts[1:])]
            per = sum(seg)
            B = n_ * 1.5 / per
            cum, acc = [0.0], 0.0
            for x_ in seg:
                acc += x_
                cum.append(acc)
            cmap, j = {}, 0
            for t_i, a_ in enumerate(big):
                target = per * t_i / n_
                while j < len(cum) - 1 and cum[j] < target:
                    j += 1
                cmap[a_] = Point2D(asp * B * math.cos(ts[j]), B * math.sin(ts[j]))
            return _apply(m, cmap)
        if meta.get("kind") == "xl_unit":  # the chain straight across, the crosslinker's far half straight down
            ends = [a for a in st if not m.GetAtomWithIdx(a).HasProp("_wavy_end")]
            if len(ends) == 2:
                bb = list(Chem.GetShortestPath(m, ends[0], ends[1]))
                cmap = _zig(bb)
                side = max((_far(m, nb.GetIdx(), set(bb)) for i in bb for nb in m.GetAtomWithIdx(i).GetNeighbors()
                            if nb.GetIdx() not in bb), key=len, default=[])
                if len(side) > 3:
                    root = next(i for i in bb if m.GetBondBetweenAtoms(i, side[0]) is not None)
                    cmap.update(_zig([a for a in side if not m.GetAtomWithIdx(a).IsInRing()], cmap[root].x,
                                     cmap[root].y - DX, down=True))
                return _apply(m, cmap)
        if meta.get("kind") == "count_arm":
            path = _far(m, 0, set())  # the core first, the arm to the right
            out = _apply(m, _zig(path))
            out.SetProp("_close_arm", "1")
            return out
    except Exception:  # noqa: BLE001
        pass
    out = _apply(m, {})  # symmetric stars and fallbacks: RDKit's layout, kept so the geometry check sees it
    if meta.get("kind") in ("node", "xl_unit", "hyperbranched", "full_dendrimer", "raft_ring"):
        _landscape(out)
    if meta.get("kind") in ("symmetric", "block_arms", "miktoarm"):  # arms placed differently from star to star
        import math
        from rdkit.Geometry import Point3D
        c = out.GetConformer()
        th, fl = rng.uniform(0, 2 * math.pi), -1.0 if rng.random() < 0.5 else 1.0
        for i in range(out.GetNumAtoms()):
            q_ = c.GetAtomPosition(i)
            x_, y_ = q_.x * fl, q_.y
            c.SetAtomPosition(i, Point3D(x_ * math.cos(th) - y_ * math.sin(th), x_ * math.sin(th) + y_ * math.cos(th), 0.0))
        if rng.random() < 0.5:  # CoordGen's layout instead of RDKit's (another arm arrangement)
            rdDepictor.SetPreferCoordGen(True)
            rdDepictor.Compute2DCoords(out)
            _h_full_length(out)
            _ions_near(out)
        _landscape(out)  # real star crops are never portrait (0 of 12)
    return out


def _landscape(m):
    """turned a quarter when the drawing is taller than wide (real crops: about 10-18 % portrait)"""
    from rdkit.Geometry import Point3D
    c = m.GetConformer()
    pts = [c.GetAtomPosition(i) for i in range(m.GetNumAtoms())]
    w = max(p.x for p in pts) - min(p.x for p in pts)
    h = max(p.y for p in pts) - min(p.y for p in pts)
    if h > w:
        for i, p in enumerate(pts):
            c.SetAtomPosition(i, Point3D(p.y, -p.x, 0.0))
