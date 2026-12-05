"""Small molecules for the first generator (synth.generate --small), so that training on polymers does not make
the model forget ordinary molecules.

They come from the polymer generator's chains with the brackets removed: each open chain end becomes H or CH3 and each R
group CH3, which gives monomer- and oligomer-like molecules with the building blocks (end groups, initiators, units)
that papers draw next to their polymers.

usage (from the repository root): python -m train.small_smiles --n 30000 --out small.csv
"""
import argparse, csv, random

from rdkit import Chem, RDLogger

from synth.generate import sample

RDLogger.DisableLog("rdApp.*")


def small(m, rng):
    rw = Chem.RWMol(m)
    Chem.ClearMolSubstanceGroups(rw)
    for a in rw.GetAtoms():
        a.ClearProp("atomLabel")
        if a.GetAtomicNum() == 0:
            a.SetIsotope(0)
            a.SetAtomicNum(6 if a.HasProp("_R") or rng.random() < 0.4 else 1)
    out = rw.GetMol()
    try:
        out = Chem.RemoveHs(out)
        Chem.SanitizeMol(out)
    except Exception:
        return None
    if out.GetNumHeavyAtoms() < 4 or out.GetNumHeavyAtoms() > 60:
        return None
    return Chem.MolToSmiles(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    seen = set()
    tries = 0
    while len(seen) < a.n and tries < 20 * a.n:
        tries += 1
        try:
            m, _, _, _ = sample(rng)
        except Exception:
            continue
        for a_ in m.GetAtoms():
            if a_.GetAtomicNum() == 0 and a_.GetIsotope():
                a_.SetBoolProp("_R", True)
        s = small(m, rng)
        if s:
            seen.add(s)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "SMILES"])
        for k, s in enumerate(sorted(seen)):
            w.writerow([f"small{k:06d}", s])
    print(len(seen), "unique small molecules from", tries, "chains")


if __name__ == "__main__":
    main()
