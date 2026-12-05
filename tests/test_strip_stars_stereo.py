"""removing a `*` next to a bracketed stereo atom gives it the open valence as
H, so the core of a stereo gold equals the core of the same reading without stereo (no level scores stereo)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polymer_eval.polymer import read  # noqa: E402
from polymer_eval.score import score  # noqa: E402

GOLD = "*O[C@@H]1O[C@H](CO)[C@@H](O*)[C@H](O)[C@H]1O |Sg:n:1,2,3,4,5,6,7,8,9,10,11,12,13:n:ht:::|"
READ = "*OC1OC(CO)C(O*)C(O)C1O |Sg:n:1,2,3,4,5,6,7,8,9,10,11,12,13:n:ht:::|"


def test_stereo_neighbour_of_a_star_gets_its_h_back():
    g, p = read(GOLD), read(READ)
    assert g.core == p.core and "[CH]" not in g.core
    assert score(GOLD, READ, "polymer", "homopolymer")["core"] is True


def test_open_end_on_a_chiral_carbon_is_ch2_not_a_radical():
    assert read("*[C@@H](C)O* |Sg:n:1,2,3:n:ht:::|").core == read("*C(C)O* |Sg:n:1,2,3:n:ht:::|").core


def test_r_group_next_to_a_star_gets_no_h():
    # an R group ([1*]) bonded to an open end stays a bare R
    core = read("*[1*]N(*)CC(O)C* |$;R;;;;;;$,Sg:n:2,3,4,5,6:n:ht:::|").core
    assert "[1*H]" not in core and "[1*]" in core


def test_aromatic_nh_rule_unchanged():
    assert read("*n1ccnc1").core == read("[nH]1ccnc1").core
