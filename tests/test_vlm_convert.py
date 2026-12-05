"""runners/vlm.py to_cxsmiles: an R group [*:n] becomes [n*] and stays inside its repeat unit; a bare * stays an
open chain end outside the bracket."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runners.vlm import to_cxsmiles  # noqa: E402


def test_r_group_kept_in_unit():
    cx = to_cxsmiles("*{CC([*:1])}n*")
    assert cx is not None and "[1*]" in cx and "Sg:n:" in cx
    atoms = [int(a) for a in cx.split("Sg:n:")[1].split(":")[0].split(",")]
    from rdkit import Chem
    m = Chem.MolFromSmiles(cx)
    r = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0 and a.GetIsotope() == 1]
    assert r and r[0] in atoms  # the R group is inside the bracket
    open_ends = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0 and not a.GetIsotope()]
    assert open_ends and not set(open_ends) & set(atoms)  # open ends stay outside


def test_plain_unit_unchanged():
    cx = to_cxsmiles("*{C(F)(F)CC}n*")
    assert cx is not None and "Sg:n:" in cx and "[1*]" not in cx
