"""(a) The text group Si(OSiMe3)3 (tris(trimethylsiloxy)silyl) and its spellings expand (ABBREV_SIOSI);
(b) a generic dummy whose text label ends in - / + carries charge -1 / +1, like [*-] / [*+] (TEXT_CHARGE). Gold and reading
alike."""
import pytest
from rdkit import Chem

from polymer_eval import polymer as P
from polymer_eval.score import score

SI3 = "C[Si](O[Si](C)(C)C)(O[Si](C)(C)C)O[Si](C)(C)C"


def canon(s):
    m = P._mol(s)
    return Chem.MolToSmiles(m) if m is not None else None


@pytest.fixture
def flags():
    old = (P.ABBREV_SIOSI, P.TEXT_CHARGE)
    yield
    P.ABBREV_SIOSI, P.TEXT_CHARGE = old
    P._abbrev55_sync()


def test_flags_on_by_default():
    assert P.ABBREV_SIOSI and P.TEXT_CHARGE


@pytest.mark.parametrize("lab", ["Si(OSiMe3)3", "(Me3SiO)3Si", "Si(OTMS)3", "(TMSO)3Si", "Si(OSi(CH3)3)3",
                                 "Si(OSiMe₃)₃", "Si(OSiMe_3)_3", "Si(OSiMe<sub>3</sub>)<sub>3</sub>"])
def test_si_osime3_3_expands(lab):
    assert canon(f"C* |$;{lab}$|") == canon(SI3)


def test_misreading_is_not_added():
    assert canon("C* |$;Si(OMe3)3$|") != canon(SI3)


def test_si_text_reading_scores_like_the_drawn_group():
    s = score(SI3, "C* |$;Si(OSiMe3)3$|", "small", "")
    assert s["exact"] and s["core"]


def test_si_flag_off_restores_the_old_reading(flags):
    P.ABBREV_SIOSI = False
    P._abbrev55_sync()
    assert "Si(OSiMe3)3" not in P.SUPERATOMS
    assert canon("C* |$;Si(OSiMe3)3$|") != canon(SI3)


def test_x_minus_equals_charged_dummy():
    assert canon("*.C[N+](C)(C)C |$X-;;;;;$|") == canon("[*-].C[N+](C)(C)C |$R;;;;;$|")
    assert canon("C* |$;A-$|") == canon("C[*-] |$;A$|")


def test_y_plus_equals_charged_dummy():
    assert canon("C* |$;Y+$|") == canon("C[*+] |$;Y$|")
    assert canon("C* |$;R+$|") == canon("C[*+] |$;R$|")


def test_no_double_charge():
    m = P._mol("C[*-] |$;X-$|")
    assert [a.GetFormalCharge() for a in m.GetAtoms() if a.GetAtomicNum() == 0] == [-1]
    assert canon("C[*-] |$;X-$|") == canon("C[*-] |$;X$|")


def test_plain_x_stays_neutral():
    m = P._mol("C* |$;X$|")
    assert [a.GetFormalCharge() for a in m.GetAtoms() if a.GetAtomicNum() == 0] == [0]


def test_signed_text_groups_and_elements_untouched():
    assert canon("C* |$;SO3-$|") == canon("CS(=O)(=O)[O-]")  # a known signed abbreviation keeps its own expansion
    m = P._mol("C* |$;Cl-$|")  # an element label is not a generic dummy: no charge from this rule
    assert all(a.GetFormalCharge() == 0 for a in m.GetAtoms())


def test_charge_flag_off_restores_the_old_reading(flags):
    P.TEXT_CHARGE = False
    assert canon("*.C[N+](C)(C)C |$X-;;;;;$|") != canon("[*-].C[N+](C)(C)C |$R;;;;;$|")


def test_bm0100_reading_now_matches_the_gold():
    gold = "C=C(C)C(=O)NCCC[N+](C)(C)C.[*-] |$;;;;;;;;;;;;;R$|"
    s = score(gold, "*.C=C(C)C(=O)NCCC[N+](C)(C)C |$X-;;;;;;;;;;;;;$|", "small", "")
    assert s["exact"] and s["core"]
