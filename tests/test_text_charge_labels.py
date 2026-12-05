"""TEXT_CHARGE holds only for generic group labels (X-, A-, Y+, R+). An element or a text group with a sign
(K+, N+, H+, N3+) is left alone, sign and all. The unicode minus and the superscript minus / plus also count as the trailing
sign of a generic stem."""
import pytest
from rdkit import Chem

from polymer_eval import polymer as P


def canon(s):
    m = P._mol(s)
    return Chem.MolToSmiles(m) if m is not None else None


def with_charge_off(s):
    old = P.TEXT_CHARGE
    P.TEXT_CHARGE = False
    try:
        return canon(s)
    finally:
        P.TEXT_CHARGE = old


@pytest.mark.parametrize("lab", ["K+", "N+", "H+", "N3+"])
def test_element_and_text_group_signs_are_left_alone(lab):
    s = f"C* |$;{lab}$|"
    assert canon(s) == with_charge_off(s)  # exactly the reading without the rule: no sign stripped, no charge added
    m = Chem.MolFromSmiles(s)
    P._text_charge(m)
    lab_prop = [a.GetProp("atomLabel") for a in m.GetAtoms() if a.GetAtomicNum() == 0][0]
    assert lab_prop == lab and all(a.GetFormalCharge() == 0 for a in m.GetAtoms())


@pytest.mark.parametrize("lab,charge", [("X-", -1), ("R+", 1), ("A-", -1), ("Y+", 1)])
def test_generic_labels_still_charged(lab, charge):
    m = Chem.MolFromSmiles(f"C* |$;{lab}$|")
    P._text_charge(m)
    d = [a for a in m.GetAtoms() if a.GetAtomicNum() == 0][0]
    assert d.GetFormalCharge() == charge and d.GetProp("atomLabel") == lab[:-1]


@pytest.mark.parametrize("lab,ref", [("X−", "C[*-] |$;X$|"), ("X⁻", "C[*-] |$;X$|"), ("Y⁺", "C[*+] |$;Y$|"),
                                     ("R⁺", "C[*+] |$;R$|")])
def test_unicode_signs_on_generic_stems(lab, ref):
    assert canon(f"C* |$;{lab}$|") == canon(ref)


def test_unicode_sign_on_an_element_is_left_alone():
    s = "C* |$;K⁺$|"
    assert canon(s) == with_charge_off(s)
