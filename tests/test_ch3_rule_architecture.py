"""Under ARCH_2AXIS the two-axis architecture verdict is made inside each open-ch3-ends variant, so the
forgiveness (each level takes the better of the rule on and off) covers the architecture level too. BM-0167, PolymerScribe's
stored reading: with the rule on its bare end carbon is an open end and the chain is linear (architecture right); with the
rule off the reading is not linear."""
from polymer_eval import polymer as P
from polymer_eval.evaluate import score_item

GOLD = "*OC1OC(COC(=O)NCCCCCCNC(*)=O)C(O*)C(O)C1O* |atomProp:0.dummyLabel.R:22.dummyLabel.R,Sg:n:26,25,23,24,20,21,22,4,5,6,7,8,9,10,11,12,13,14,15,16,17,19,3,2,1,0:n:ht:::|"
PRED = "*OC1OC(COC(=O)NCCCCCCNC(C)=O)[C@H](O*)C(O)[C@@H]1OC |(5.404,1,;4.246,-0.4286,;5.018,-1.8571,;6.9481,-0.5873,;8.1061,-2.9683,;9.6501,-4.0794,;11.1941,-2.9683,;12.3521,-4.2381,;12.3521,-6.3016,;13.8961,-3.2857,;15.0541,-4.2381,;16.2121,-3.2857,;17.3701,-4.0794,;18.5281,-3.127,;19.3001,-3.9206,;20.4582,-2.9683,;21.6162,-3.9206,;22.7742,-4.7143,;24.3182,-3.7619,;22.7742,-6.3016,;6.176,-2.6508,;6.9481,-3.9206,;6.9481,-5.9841,;4.246,-3.7619,;2.702,-3.6032,;2.702,-1.381,;1.544,-2.6508,;0,-1.8571,),atomProp:0.dummyLabel.R:0.molFileAlias.*:22.dummyLabel.R:22.molFileAlias.*,wD:25.26,wU:20.20,Sg:n:26,25,23,24,20,21,22,4,5,6,7,9,10,11,12,13,14,15,16,17,19,8,3,2,1,0:n:ht:::|"
ITEM = dict(id="BM-0167", category="polymer", architecture="homopolymer", sequence="", arch_not_drawn="False", gold_smiles=GOLD)


def test_ch3_forgiven_reading_keeps_its_architecture():
    assert P.ARCH_2AXIS
    assert score_item(ITEM, PRED, [], True)[1]["architecture"] is True  # open variant: forgiven
    assert score_item(ITEM, PRED, [], False)[1]["architecture"] is False  # strict variant: not linear without the rule
    assert P.OPEN_CH3_ENDS is False  # the switch is restored


def test_architecture_alone_does_not_make_it_fully_right():
    s = score_item(ITEM, PRED, [], True)[1]
    assert s["sru"] is False and s["polymer_full"] is False  # the forgiven architecture never lifts polymer_full alone
