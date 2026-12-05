"""Charged text groups with a counter-ion: a label such as SR2Cl, NMe3Cl, N(CH3)3+Br- or PPh3Br is an onium centre
(S+, N+, P+) with its substituents plus a separate halide (or BF4 / PF6) anion.
install() adds these labels to polymer.SUPERATOMS; the anion becomes a separate fragment."""
import itertools
SUBS = {"R": "[1*]", "Me": "C", "CH3": "C", "Et": "CC", "C2H5": "CC", "Pr": "CCC", "C3H7": "CCC", "Bu": "CCCC",
        "C4H9": "CCCC", "Ph": "c1ccccc1", "C6H5": "c1ccccc1", "H": "[H]"}
ANIONS = {"Cl": "[Cl-]", "Br": "[Br-]", "I": "[I-]", "F": "[F-]", "BF4": "F[B-](F)(F)F", "PF6": "F[P-](F)(F)(F)(F)F"}
CENTRES = {"N": ("[N+]", 3), "P": ("[P+]", 3), "S": ("[S+]", 2)}


def labels():
    out = {}
    for c, (cs, k) in CENTRES.items():
        for sub, ss in SUBS.items():
            if sub == "H" and c == "S":
                continue
            for an, ans in ANIONS.items():
                smi = cs + "".join(f"({ss})" for _ in range(k)) + "." + ans
                for sk in (f"{sub}{k}", f"({sub}){k}") if len(sub) > 1 or sub == "R" else (f"{sub}{k}",):
                    if sk.startswith("(") and sub in ("R",):
                        continue
                    for plus1, plus2 in (("", ""), ("+", ""), ("", "+")):
                        out[f"{c}{plus1}{sk}{plus2}{an}"] = smi        # SR2Cl, S+R2Cl, SR2+Cl
                        out[f"{an}{c}{plus1}{sk}{plus2}"] = smi        # ClSR2 (written right to left)
                        out[f"{sk}{c}{plus1}{plus2}{an}"] = smi        # R2SCl, Me3NCl
    return out


def install():
    from . import polymer as P  # package import
    new = {k: v for k, v in labels().items() if k not in P.SUPERATOMS}
    P.SUPERATOMS.update(new)
    return len(new)
