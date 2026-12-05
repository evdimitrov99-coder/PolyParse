"""Training labels in the token format of the model from a molfile or a CXSMILES with polymer Sgroups (real figures:
PolymerLit, checked labels), without atom positions (node_coords empty -> masked in training).

Each crossing bond of a repeat unit gets a [Bkt] atom (inside = the unit side) and each repeat unit its count token
[^n] / [^8]; abbreviation aliases stay atom labels as drawn; a bare carbon outside a main-chain bracket can be read as an
open end (ch3_ends). label_cx(cxsmiles) -> dict(SMILES, edges); usage for PolymerLit:
  python -m train.polymerlit_labels --out DATA/polymerlit.csv
"""
import argparse, csv, json, os
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

from polymer_eval.polymer import main_chain_ch3_ends
from synth.ms_label import graph_label

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
# LABEL_DATIVE_SINGLE: RDKit's sanitize turns a
# single bond to a metal whose ligand atom is over its valence into a dative arrow (SANITIZE_CLEANUP_ORGANOMETALLICS); the label
# vocabulary has no arrow, so graph_label cannot write such a gold. The gold CXSMILES carry the same bonds as coordinate bonds
# (the "C:" field, read as dative). On: every dative bond (the C: field's and the sanitize's) becomes SINGLE before
# graph_label. Env LABEL_DATIVE_SINGLE / set_dative_single(); default on (only rows with a dative bond change).
DATIVE_AS_SINGLE = os.environ.get("LABEL_DATIVE_SINGLE", "1") == "1"
_DATIVE = (Chem.BondType.DATIVE, Chem.BondType.DATIVEONE, Chem.BondType.DATIVEL, Chem.BondType.DATIVER)


def set_dative_single(on):
    """this file's rule and graph_label's (synth/ms_label.py) together"""
    global DATIVE_AS_SINGLE
    DATIVE_AS_SINGLE = bool(on)
    import synth.ms_label as _ML
    _ML.DATIVE_AS_SINGLE = DATIVE_AS_SINGLE
    return DATIVE_AS_SINGLE


def label(mol_path: Path) -> dict:
    return label_mol(Chem.MolFromMolFile(str(mol_path), sanitize=False, removeHs=False), ch3_ends=True)


def label_cx(cxsmiles: str, ch3_ends: bool = False) -> dict:
    """The same training label from a CXSMILES with SRU Sgroups (weak labels, gold tables)."""
    ps = Chem.SmilesParserParams()
    ps.removeHs = False
    ps.sanitize = False
    return label_mol(Chem.MolFromSmiles(cxsmiles, ps), ch3_ends=ch3_ends)


def label_mol(m, ch3_ends: bool = False) -> dict:
    """ch3_ends=False: our own labels are written as drawn, so a drawn CH3 at a main-chain
    end stays CH3; sources that write an open end as a carbon (PolymerLit, MarkushGrapher-2 patents) pass True."""
    try:
        Chem.SanitizeMol(m)
    except Exception:
        m.UpdatePropertyCache(strict=False)
    if DATIVE_AS_SINGLE and any(b.GetBondType() in _DATIVE for b in m.GetBonds()):
        # Kekulé form first, while the donor atoms still have their normal valence (a pyridine N on a metal cannot be kekulized
        # once its bond is single); graph_label writes Kekulé bonds anyway, so only these labels change
        try:
            Chem.Kekulize(m, clearAromaticFlags=True)
        except Exception:
            pass
        n = 0
        for b in m.GetBonds():
            if b.GetBondType() in _DATIVE:
                b.SetBondType(Chem.BondType.SINGLE); n += 1
        if n:
            m.UpdatePropertyCache(strict=False)
    if ch3_ends:
        m = main_chain_ch3_ends(m)
    for a in m.GetAtoms():
        if a.HasProp("molFileAlias") and not a.HasProp("atomLabel"):
            a.SetProp("atomLabel", a.GetProp("molFileAlias"))
    brackets, counts = [], []
    for g in Chem.GetMolSubstanceGroups(m):
        typ = g.GetProp("TYPE")
        U = set(g.GetAtoms())
        # a GEN Sgroup that crosses bonds (a bracket drawn without a subscript, PolymerLit) is an SRU,
        # as polymer_eval._normalise_output reads it.
        if typ == "GEN" and not any((b.GetBeginAtomIdx() in U) != (b.GetEndAtomIdx() in U) for b in m.GetBonds()):
            continue
        if typ not in ("SRU", "GEN"):
            continue
        for b in m.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if (i in U) != (j in U):
                # 4th field: the unit's size, so graph_label can put an inner bracket nearest its atoms (]x[ fix)
                brackets.append((i, j, (0.0, 0.0), len(U)) if i in U else (j, i, (0.0, 0.0), len(U)))
        try:
            lab = g.GetProp("LABEL") if g.HasProp("LABEL") else "n"
        except Exception:
            lab = "n"
        counts.append((lab or "n", (0.0, 0.0)))
    dm = Chem.Mol(m)
    Chem.ClearMolSubstanceGroups(dm)
    pts = np.zeros((dm.GetNumAtoms(), 2))
    # a random/alternating copolymer (COP ran/alt group, e.g. a slash through the bond between two
    # units in one bracket): its word token, so the read-back writes the COP group again
    words = []
    for g in Chem.GetMolSubstanceGroups(m):
        if g.GetProp("TYPE") == "COP":
            sub = g.GetProp("SUBTYPE").upper() if g.HasProp("SUBTYPE") else "RAN"
            words.append(("alt" if sub == "ALT" else "co", (0.0, 0.0)))
            break
    return graph_label(dm, pts, (1, 1), brackets=brackets, counts=counts, words=words)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    paths = [Path(p) for p in open(ROOT / "data/polymerlit/ccby_train.txt", encoding="utf-8").read().split("\n") if p]
    rows, bad = [], 0
    for p in paths:
        try:
            ms = label(p.with_name(p.name.replace(".png", ".corrected.mol")))
        except Exception:
            bad += 1
            continue
        rows.append(dict(image_id="PL-" + p.stem, file_path=str(p), SMILES=ms["smiles"], node_coords="",
                         edges=json.dumps(ms["edges"])))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "file_path", "SMILES", "node_coords", "edges"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows, {bad} not convertible -> {a.out}")


if __name__ == "__main__":
    main()
