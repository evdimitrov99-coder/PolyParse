"""A cyclic polymer written as its unit closed into a ring inside one bracket (polymer.CLOSED_RING) is opened by
polymer.open_closed_ring; a closed gold is compared on closed cores."""
import pytest

from polymer_eval import polymer as P
from polymer_eval.score import score

# BA-0182 form: a lactide ring as one closed unit (the bracket over every ring atom, no crossing bond)
CLOSED = "CC1OC(=O)C(C)OC1=O |Sg:n:2,1,0,8,9,7,5,6,3,4:x:ht:::|"
LINEAR = "*OC(C)C(=O)OC(C)C(*)=O |Sg:n:1,2,3,4,5,6,7,8,9,10:x:ht:::|"  # the same unit as an ordinary linear chain


@pytest.fixture
def flag():
    old = P.CLOSED_RING
    yield
    P.CLOSED_RING = old


def test_closed_gold_scores_itself(flag):
    p = P.read(CLOSED)
    assert p.closed and p.cyclic and P.closed_cores_of(p)
    s = score(CLOSED, CLOSED, "polymer", "cyclic")
    assert all(s[k] for k in ("exact", "core", "sru", "end_groups", "architecture", "polymer_full"))


def test_linear_reading_of_the_unit_keeps_core_not_full(flag):
    s = score(CLOSED, LINEAR, "polymer", "cyclic")
    assert s["core"] and not s["polymer_full"]


def test_lactide_six_ring_is_opened(flag):
    # a 5-6 ring with a heteroatom is a closed chain (BA-0182's lactide)
    assert P.read(CLOSED).closed


def test_small_carbon_ring_wrapped_whole_is_not_opened(flag):
    # a 3-6 all-carbon ring is a small molecule: cyclohexanol and cyclohexane in "n" stay as written
    assert not P.read("OC1CCCCC1 |Sg:n:0,1,2,3,4,5,6:n:ht:::|").closed
    assert not P.read("C1CCCCC1 |Sg:n:0,1,2,3,4,5:n:ht:::|").closed


def test_aromatic_ring_wrapped_whole_is_not_opened(flag):
    # aromatic bonds are never cut: toluene wrapped whole in "n" stays as written
    assert not P.read("Cc1ccccc1 |Sg:n:0,1,2,3,4,5,6:n:ht:::|").closed


def test_what_else_is_not_opened(flag):
    # a fixed-count (numeric) bracket around a whole macrocycle is a count, not a closed backbone
    assert not P.read("C1COCCOCCOCCOCCOCCO1 |Sg:n:0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17:2:ht:::|").closed
    # a small ring fully inside a letter bracket is not cut while a bigger ring exists in the molecule
    assert not P.read("C1CCC(CC1)OC(=O)C1CCCCCCCCCCC1 |Sg:n:0,1,2,3,4,5:n:ht:::|").closed
    # aromatic rings are never cut
    assert not P.read("c1ccc2c(c1)OCCOCCOCCO2 |Sg:n:0,1,2,3,4,5:n:ht:::|").closed


def test_known_limit_a_whole_macrocycle_in_a_letter_bracket_is_opened(flag):
    # Recorded limit (not a goal): a molecule whose biggest ring is a macrocycle (7+ atoms) and sits wholly inside one
    # letter-labelled bracket with no crossing bond is opened (18-crown-6 with "n"). No benchmark gold has this form.
    assert P.read("C1COCCOCCOCCOCCOCCO1 |Sg:n:0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17:n:ht:::|").closed


def test_flag_off_is_the_old_reading(flag):
    P.CLOSED_RING = False
    assert not P.read(CLOSED).closed
