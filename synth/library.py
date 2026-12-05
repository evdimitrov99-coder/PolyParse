"""Building blocks for synthetic polymer depictions.

Repeat units carry [*:1] (head) and [*:2] (tail). End groups carry one [*:1].
Star cores carry [*:1]..[*:k], one per arm. Graft side chains: a repeat unit
with a third attachment [*:3] where the side chain hangs.
Names follow common usage so failures can be read by a chemist.
"""

SRUS = {
    # vinyl / acrylic
    "PE": "[*:1]CC[*:2]",
    "PP": "[*:1]CC([*:2])C",
    "PS": "[*:1]CC([*:2])c1ccccc1",
    "PVC": "[*:1]CC([*:2])Cl",
    "PAN": "[*:1]CC([*:2])C#N",
    "PVAc": "[*:1]CC([*:2])OC(C)=O",
    "PVA": "[*:1]CC([*:2])O",
    "PMA": "[*:1]CC([*:2])C(=O)OC",
    "PMMA": "[*:1]CC([*:2])(C)C(=O)OC",
    "PnBA": "[*:1]CC([*:2])C(=O)OCCCC",
    "PtBA": "[*:1]CC([*:2])C(=O)OC(C)(C)C",
    "PAA": "[*:1]CC([*:2])C(=O)O",
    "PMAA": "[*:1]CC([*:2])(C)C(=O)O",
    "PHEMA": "[*:1]CC([*:2])(C)C(=O)OCCO",
    "PDMAEMA": "[*:1]CC([*:2])(C)C(=O)OCCN(C)C",
    "PNIPAM": "[*:1]CC([*:2])C(=O)NC(C)C",
    "PDMA": "[*:1]CC([*:2])C(=O)N(C)C",
    "PAM": "[*:1]CC([*:2])C(N)=O",
    "P4VP": "[*:1]CC([*:2])c1ccncc1",
    "P2VP": "[*:1]CC([*:2])c1ccccn1",
    "PVP": "[*:1]CC([*:2])N1CCCC1=O",
    "PVDF": "[*:1]CC([*:2])(F)F",
    "PTFE": "[*:1]C(F)(F)C([*:2])(F)F",
    "PIB": "[*:1]CC([*:2])(C)C",
    "PaMS": "[*:1]CC([*:2])(C)c1ccccc1",
    "PSS": "[*:1]CC([*:2])c1ccc(S(=O)(=O)O)cc1",
    "PVBC": "[*:1]CC([*:2])c1ccc(CCl)cc1",
    "PGMA": "[*:1]CC([*:2])(C)C(=O)OCC1CO1",
    "POEGMA": "[*:1]CC([*:2])(C)C(=O)OCCOCCOCCOC",
    # dienes
    "PB14": "[*:1]C/C=C/C[*:2]",
    "PI14": "[*:1]C/C(C)=C/C[*:2]",
    "PB12": "[*:1]CC([*:2])C=C",
    # polyethers / ROP
    "PEG": "[*:1]CCO[*:2]",
    "PPO": "[*:1]CC(C)O[*:2]",
    "PTHF": "[*:1]CCCCO[*:2]",
    "PLA": "[*:1]OC(C)C([*:2])=O",
    "PGA": "[*:1]OCC([*:2])=O",
    "PCL": "[*:1]OCCCCCC([*:2])=O",
    "PVL": "[*:1]OCCCCC([*:2])=O",
    "PTMC": "[*:1]OCCCOC([*:2])=O",
    "PEtOx": "[*:1]CCN([*:2])C(=O)CC",
    "PMeOx": "[*:1]CCN([*:2])C(C)=O",
    "PG": "[*:1]CC(CO)O[*:2]",
    "PDMS": "[*:1]O[Si]([*:2])(C)C",
    "POM": "[*:1]CO[*:2]",
    # step-growth
    "PET": "[*:1]OCCOC(=O)c1ccc(C([*:2])=O)cc1",
    "PBT": "[*:1]OCCCCOC(=O)c1ccc(C([*:2])=O)cc1",
    "PA6": "[*:1]NCCCCCC([*:2])=O",
    "PA66": "[*:1]NCCCCCCNC(=O)CCCCC([*:2])=O",
    "PC_BPA": "[*:1]Oc1ccc(C(C)(C)c2ccc(OC([*:2])=O)cc2)cc1",
    "PU": "[*:1]OCCOC(=O)Nc1ccc(Cc2ccc(NC([*:2])=O)cc2)cc1",
    "PSU": "[*:1]Oc1ccc(C(C)(C)c2ccc(Oc3ccc(S(=O)(=O)c4ccc([*:2])cc4)cc3)cc2)cc1",
    "PEEK": "[*:1]Oc1ccc(Oc2ccc(C(=O)c3ccc([*:2])cc3)cc2)cc1",
    "PPTA": "[*:1]Nc1ccc(NC(=O)c2ccc(C([*:2])=O)cc2)cc1",
    "PI_Kapton": "[*:1]N1C(=O)c2cc3c(cc2C1=O)C(=O)N(c1ccc(Oc2ccc([*:2])cc2)cc1)C3=O",
    "PPS": "[*:1]Sc1ccc([*:2])cc1",
    "PPO_aryl": "[*:1]Oc1c(C)cc([*:2])cc1C",
    # conjugated
    "PPV": "[*:1]C=Cc1ccc([*:2])cc1",
    "P3HT": "[*:1]c1sc([*:2])cc1CCCCCC",
    "PEDOT": "[*:1]c1sc([*:2])c2c1OCCO2",
    "PANI": "[*:1]Nc1ccc([*:2])cc1",
    "PPy": "[*:1]c1ccc([*:2])[nH]1",
    "PF8": "[*:1]c1ccc2c(c1)C(CCCCCCCC)(CCCCCCCC)c1cc([*:2])ccc1-2",
    "PPP": "[*:1]c1ccc([*:2])cc1",
    "PA": "[*:1]C=C[*:2]",
    # polyelectrolytes / ionic
    "PDADMAC": "[*:1]CC1C[N+](C)(C)CC1C[*:2].[Cl-]",
    "PEI": "[*:1]CCN[*:2]",
    "PLL": "[*:1]NC(CCCCN)C([*:2])=O",
    # conjugated, fused rings (organic electronics papers; ~1/4 of real polymer crops)
    "BDT": "[*:1]c1cc2c(OCCCCCCCC)c3sc([*:2])cc3c(OCCCCCCCC)c2s1",
    "DPP_T": "[*:1]c1ccc(-c2c3c(=O)n(CCCCCCCC)c(-c4ccc([*:2])s4)c3c(=O)n2CCCCCCCC)s1",
    "TBT": "[*:1]c1ccc(-c2ccc(-c3ccc([*:2])s3)c3nsnc23)s1",
    "TT": "[*:1]c1cc2sc([*:2])cc2s1",
    "N2200": "[*:1]c1ccc(-c2ccc(-c3cc4c(=O)n(CCCCCCCC)c(=O)c5c([*:2])cc6c(=O)n(CCCCCCCC)c(=O)c3c6c45)s2)s1",
    "PCz": "[*:1]c1ccc2c(c1)n(CCCCCCCC)c1cc([*:2])ccc12",
    "PPE": "[*:1]C#Cc1cc(OCCCCCC)c([*:2])cc1OCCCCCC",
    "F8BT": "[*:1]c1ccc2c(c1)C(CCCCCCCC)(CCCCCCCC)c1cc(-c3ccc([*:2])c4nsnc34)ccc1-2",
    "P3HT2": "[*:1]c1ccc(-c2sc([*:2])cc2CCCCCC)s1",
    # crown ethers (pendant benzo-15-crown-5, crown ester) and a Cu coordination polymer
    "PS_B15C5": "[*:1]CC([*:2])c1ccc2c(c1)OCCOCCOCCOCCO2",
    "P15C5MA": "[*:1]CC([*:2])C(=O)OCC1COCCOCCOCCOCCO1",
    "Cu_bisim": "[*:1][Cu](OC(C)=O)(OC(C)=O)[n+]1ccn(CCCCn2cc[n+]([*:2])c2)c1",
    # more polyelectrolytes
    "PSS_Na": "[*:1]CC([*:2])c1ccc(S(=O)(=O)[O-])cc1.[Na+]",
    "PMETAC": "[*:1]CC([*:2])(C)C(=O)OCC[N+](C)(C)C.[Cl-]",
    "PAA_Na": "[*:1]CC([*:2])C(=O)[O-].[Na+]",
    # more heteroaromatic rings (all kinds of rings, 1,2,3-triazoles too)
    "click_triazole": "[*:1]Cn1cc(COC(=O)CCC[*:2])nn1",
    "triazole_PEG": "[*:1]n1cc(COCCOCCOC[*:2])nn1",
    "triazole_aryl": "[*:1]c1ccc(-n2cc(-c3ccc([*:2])cc3)nn2)cc1",
    "PVIm": "[*:1]CC([*:2])n1ccnc1",
    "oxadiazole": "[*:1]c1ccc(-c2nnc(-c3ccc([*:2])cc3)o2)cc1",
    "PBI": "[*:1]c1nc2ccc(-c3ccc4[nH]c([*:2])nc4c3)cc2[nH]1",
    "furan_ester": "[*:1]OCCOC(=O)c1ccc(C([*:2])=O)o1",
    "thiazole": "[*:1]c1ncc(-c2ccc([*:2])s2)s1",
    "pyrazine": "[*:1]c1cnc([*:2])cn1",
    "triazine": "[*:1]Nc1nc(N[*:2])nc(-c2ccccc2)n1",
    "imidazolium_ring": "[*:1]CCCn1cc[n+](CCC[*:2])c1.[Br-]",
    # plain-chain polyesters / polyurethanes, often written as one-line text formulas (item 13)
    "PBS": "[*:1]OCCCCOC(=O)CCC([*:2])=O",
    "PBA": "[*:1]OCCCCOC(=O)CCCCC([*:2])=O",
    "PES_ethylene": "[*:1]OCCOC(=O)CCC([*:2])=O",
    "PU_HDI_BDO": "[*:1]OCCCCOC(=O)NCCCCCCNC([*:2])=O",
    "PHU_EDA": "[*:1]NCCNC(=O)OCCCCOC([*:2])=O",
    # acid salts and acids (item 10)
    "PVPA": "[*:1]CC([*:2])P(=O)(O)O",
    "PVPA_Na": "[*:1]CC([*:2])P(=O)(O)[O-].[Na+]",
    "PMOEP": "[*:1]CC([*:2])(C)C(=O)OCCOP(=O)(O)O",
    "PVS_K": "[*:1]CC([*:2])OS(=O)(=O)[O-].[K+]",
    "PAA_NH4": "[*:1]CC([*:2])C(=O)[O-].[NH4+]",
    "PSS_K": "[*:1]CC([*:2])c1ccc(S(=O)(=O)[O-])cc1.[K+]",
    "PSS_NH4": "[*:1]CC([*:2])c1ccc(S(=O)(=O)[O-])cc1.[NH4+]",
    "PMAA_K": "[*:1]CC([*:2])(C)C(=O)[O-].[K+]",
    "alginate_Na": "[*:1]OC1C(O)C(O)C([*:2])OC1C(=O)[O-].[Na+]",
    "HA_Na": "[*:1]OC1C(O)C(O)C(OC2OC(CO)C([*:2])C(O)C2NC(C)=O)OC1C(=O)[O-].[Na+]",
    # metathesis polymers (item 14): ROMP units drawn with the bracket across the C=C (=*), ADMET, acetylenes
    "PNB": "[*:1]=CC1CCC(C=[*:2])C1",
    "PNB_ester": "[*:1]=CC1CC(C=[*:2])C(C(=O)OC)C1C(=O)OC",
    "PONB_imide": "[*:1]=CC1OC(C=[*:2])C2C1C(=O)N(C)C2=O",
    "PNB_imide_Ph": "[*:1]=CC1CC(C=[*:2])C2C1C(=O)N(c1ccccc1)C2=O",
    "PCOE": "[*:1]=CCCCCCCC=[*:2]",
    "PCPE": "[*:1]=CCCC=[*:2]",
    "ADMET_ester": "[*:1]C=CCCCCCCCC(=O)OCCCCOC(=O)CCCCCCC[*:2]",
    "ADMET_ether": "[*:1]C=CCCCCCCCCOCCOCCCCCCC[*:2]",
    "PPA": "[*:1]C=C([*:2])c1ccccc1",
    # fluoropolymers (CF2 written as text)
    "PTFE": "[*:1]C(F)(F)C([*:2])(F)F",
    "PVDF": "[*:1]CC([*:2])(F)F",
    "PHFP": "[*:1]C(F)(F)C([*:2])(F)C(F)(F)F",
    "PCTFE": "[*:1]C(F)(F)C([*:2])(F)Cl",
    "PFSA": "[*:1]C(F)(F)C([*:2])(F)OC(F)(F)C(F)(OC(F)(F)C(F)(F)S(=O)(=O)O)C(F)(F)F",
    "PFVE": "[*:1]C(F)(F)C([*:2])(F)OC(F)(F)C(F)(F)C(F)(F)F",
    # (the model drops the counter-ion in 9 of 16 salts): more salts, ionic liquids
    "PVBTMA_Cl": "[*:1]CC([*:2])c1ccc(C[N+](C)(C)C)cc1.[Cl-]",
    "PVIm_Br": "[*:1]CC([*:2])n1cc[n+](CCCC)c1.[Br-]",
    "PVIm_BF4": "[*:1]CC([*:2])n1cc[n+](CC)c1.F[B-](F)(F)F",
    "PVIm_TFSI": "[*:1]CC([*:2])n1cc[n+](C)c1.O=S(=O)([N-]S(=O)(=O)C(F)(F)F)C(F)(F)F",
    "PMVP_I": "[*:1]CC([*:2])c1cc[n+](C)cc1.[I-]",
    "PSPMA_K": "[*:1]CC([*:2])(C)C(=O)OCCCS(=O)(=O)[O-].[K+]",
    "PIL_PF6": "[*:1]CC([*:2])(C)C(=O)OCC[n+]1ccn(C)c1.F[P-](F)(F)(F)(F)F",
    "PQDMAEMA_Br": "[*:1]CC([*:2])(C)C(=O)OCC[N+](C)(C)CC.[Br-]",
    "PAMPS_Na": "[*:1]CC([*:2])C(=O)NC(C)(C)CS(=O)(=O)[O-].[Na+]",
    "PMA_Li": "[*:1]CC([*:2])(C)C(=O)[O-].[Li+]",
    # polysaccharides, glycosidic link from C1 to the next unit's O (~1/4 of real polymer crops)
    "cellulose": "[*:1]OC1C(O)C(O)C([*:2])OC1CO",
    "chitosan": "[*:1]OC1C(O)C(N)C([*:2])OC1CO",
    "chitin": "[*:1]OC1C(O)C(NC(C)=O)C([*:2])OC1CO",
    "alginate": "[*:1]OC1C(O)C(O)C([*:2])OC1C(=O)O",
    "dextran": "[*:1]OCC1OC([*:2])C(O)C(O)C1O",
}

END_GROUPS = {
    "H": "[*:1][H]",
    "CH3": "[*:1]C",
    "nBu": "[*:1]CCCC",
    "sBu": "[*:1]C(C)CC",
    "tBu": "[*:1]C(C)(C)C",
    "Br": "[*:1]Br",
    "Cl": "[*:1]Cl",
    "OH": "[*:1]O",
    "OMe": "[*:1]OC",
    "COOH": "[*:1]C(=O)O",
    "NH2": "[*:1]N",
    "Bn": "[*:1]Cc1ccccc1",
    "EiB": "[*:1]C(C)(C)C(=O)OCC",           # ethyl 2-bromoisobutyrate (ATRP initiator) fragment
    "MBP": "[*:1]C(C)C(=O)OC",
    "AIBN": "[*:1]C(C)(C)C#N",
    "CPDB_Z": "[*:1]SC(=S)c1ccccc1",           # RAFT dithiobenzoate
    "DDMAT_Z": "[*:1]SC(=S)SCCCCCCCCCCCC",     # RAFT trithiocarbonate
    "DDMAT_R": "[*:1]C(C)(C)C(=O)O",
    "N3": "[*:1]N=[N+]=[N-]",
    "propargyl": "[*:1]CC#C",
    "allyl": "[*:1]CC=C",
    "OBn": "[*:1]OCc1ccccc1",
    "mPEG": "[*:1]OCCOC",
    "TEMPO": "[*:1]ON1C(C)(C)CCCC1(C)C",
    "SG1": "[*:1]ON(C(C)(C)C)C(C(C)(C)C)P(=O)(OCC)OCC",  # NMP nitroxide, often written as the text SG1
    "Boc_amine": "[*:1]NC(=O)OC(C)(C)C",
    "NCO": "[*:1]N=C=O",  # isocyanate end (item 11), often written NCO / OCN
    "maleimide": "[*:1]N1C(=O)C=CC1=O",
    "pyrene": "[*:1]Cc1ccc2ccc3cccc4ccc1c2c34",
}

STAR_CORES = {
    "pentaerythritol_4": "C(CO[*:1])(CO[*:2])(CO[*:3])CO[*:4]",
    "trimethylolpropane_3": "CCC(CO[*:1])(CO[*:2])CO[*:3]",
    "benzene_135_3": "c1c([*:1])cc([*:2])cc1[*:3]",
    "glycerol_3": "C(O[*:1])C(O[*:2])CO[*:3]",
    "cyclotriphosphazene_6": "P1(O[*:1])(O[*:2])=NP(O[*:3])(O[*:4])=NP(O[*:5])(O[*:6])=N1",
    "dipentaerythritol_6": "C(CO[*:1])(CO[*:2])(CO[*:3])COCC(CO[*:4])(CO[*:5])CO[*:6]",
}

# Backbone units with a graft point [*:3] (side chain goes there).
GRAFT_BACKBONES = {
    "PMA_g": "[*:1]CC([*:2])C(=O)OCC[*:3]",
    "PMMA_g": "[*:1]CC([*:2])(C)C(=O)OCC[*:3]",
    "PS_g": "[*:1]CC([*:2])c1ccc(C[*:3])cc1",
    "PNB_g": "[*:1]C=CC1CC(C[*:3])C([*:2])C1",       # ROMP polynorbornene
    "PEG_g": "[*:1]CC(C[*:3])O[*:2]",
}

SUBSCRIPTS = ["n", "n", "n", "n", "m", "x", "y", "p", "q", "50", "100", "20",
              # (counts are often misread): more letters, ranges, offsets, degrees of polymerisation
              "z", "k", "l", "n-1", "2n", "8-9", "4-5", "10-12", "45", "113", "200", "34", "1000"]
PAIR_SUBSCRIPTS = [("x", "1-x"), ("m", "n"), ("x", "y"), ("a", "b"), ("p", "q"), ("70", "30"), ("n", "m"), ("x", "z")]

SACCHARIDES = {"cellulose", "chitosan", "chitin", "alginate", "dextran", "alginate_Na", "HA_Na"}

# names as papers print them under a structure; only used for a homopolymer of that unit, so the
# name always matches the drawing (a wrong name under a structure is worse than none)
UNIT_NAMES = {
    "PE": ["PE", "polyethylene"], "PP": ["PP", "polypropylene"], "PS": ["PS", "polystyrene"],
    "PVC": ["PVC"], "PAN": ["PAN", "polyacrylonitrile"], "PVAc": ["PVAc"], "PVA": ["PVA"],
    "PMA": ["PMA"], "PMMA": ["PMMA"], "PnBA": ["PnBA", "PBA"], "PtBA": ["PtBA"], "PAA": ["PAA"],
    "PMAA": ["PMAA"], "PHEMA": ["PHEMA"], "PDMAEMA": ["PDMAEMA"], "PNIPAM": ["PNIPAM", "PNIPAAm"],
    "PDMA": ["PDMA"], "PAM": ["PAM", "polyacrylamide"], "P4VP": ["P4VP"], "P2VP": ["P2VP"],
    "PVP": ["PVP"], "PVDF": ["PVDF"], "PTFE": ["PTFE"], "PIB": ["PIB"], "PEG": ["PEG", "PEO"],
    "PPO": ["PPO", "PPG"], "PTHF": ["PTHF"], "PLA": ["PLA"], "PGA": ["PGA"], "PCL": ["PCL"],
    "PVL": ["PVL"], "PTMC": ["PTMC"], "PEtOx": ["PEtOx", "PEOx"], "PMeOx": ["PMeOx"],
    "PDMS": ["PDMS"], "PET": ["PET"], "PBT": ["PBT"], "PA6": ["PA6", "nylon 6"], "PA66": ["PA66", "nylon 6,6"],
    "PC_BPA": ["PC"], "PEEK": ["PEEK"], "PPTA": ["PPTA", "Kevlar"], "PI_Kapton": ["PI", "Kapton"],
    "PPS": ["PPS"], "PPV": ["PPV"], "P3HT": ["P3HT"], "PEDOT": ["PEDOT"], "PANI": ["PANI", "polyaniline"],
    "PPy": ["PPy", "polypyrrole"], "PF8": ["PFO", "PF8"], "PPP": ["PPP"], "PA": ["polyacetylene"],
    "PDADMAC": ["PDADMAC"], "PEI": ["PEI"], "PLL": ["PLL"], "BDT": ["PBDT"], "TT": ["PTT"],
    "N2200": ["N2200"], "PCz": ["PCz"], "PPE": ["PPE"], "F8BT": ["F8BT"], "PSS_Na": ["PSS", "NaPSS"],
    "PMETAC": ["PMETAC"], "PAA_Na": ["PAANa"], "cellulose": ["Cellulose", "cellulose"],
    "chitosan": ["Chitosan", "chitosan"], "chitin": ["Chitin"], "alginate": ["Alginate"], "dextran": ["Dextran"],
}

CONJUGATED = {"PPV", "P3HT", "PEDOT", "PANI", "PPy", "PF8", "PPP", "PA", "BDT", "DPP_T", "TBT", "TT", "N2200",
              "PCz", "PPE", "F8BT", "P3HT2"}


ROMP = {"PNB", "PNB_ester", "PONB_imide", "PNB_imide_Ph", "PCOE", "PCPE"}  # =* ends: linear homopolymers only
ROMP_ENDS = {"benzylidene": "[*:1]=Cc1ccccc1", "methylene": "[*:1]=C", "vinyl_ether": "[*:1]=COCC"}
LINEAR_ONLY = {"Cu_bisim"} | ROMP  # a coordination polymer: drawn only as a linear chain, never as an arm or side chain


PICK_L = False  # package L (synth/generate.py --package L): Si ~5 %, fluoropolymers ~1 %, salts ~2 %
SI_UNITS = {"PMVS": "[*:1]O[Si]([*:2])(C)C=C", "PMPS": "[*:1]O[Si]([*:2])(C)c1ccccc1", "PMHS": "[*:1]O[Si]([*:2])(C)[H]",
            "PDPS": "[*:1]O[Si]([*:2])(c1ccccc1)c1ccccc1"}


def enable_package_l():
    """the L4 unit mix: siloxane units added to the library (only when package L is on: the default list is unchanged)"""
    global PICK_L
    PICK_L = True
    SRUS.update(SI_UNITS)


def _pick_unit_l(rng, salts, linear):
    """package L mix (improvement thread: 8,200 checked real linear labels; conjugated donor-acceptor units ~8 %,
    any aromatic ring ~35-40 %, Si 5 %, F 2 %, charged 5 %; median 14-16 heavy atoms): more plain esters / amides /
    vinyls, far fewer conjugated units than the default's 22 %"""
    r = rng.random()
    if r < 0.18:  # charged homopolymers ~6-9 % of homopolymer drawings: a sugar salt only in a quarter of the picks
        return rng.choice(sorted(u for u in SACCHARIDES if (salts and rng.random() < 0.15) or "." not in SRUS[u]))
    if r < 0.24:
        return rng.choice(sorted(CONJUGATED))
    if r < 0.32:  # (only part of the samples picks here: ~5 % overall)
        return rng.choice(["PDMS", "PDMS", "PMVS", "PMPS", "PMHS", "PDPS"])
    if r < 0.33:
        return rng.choice(["PTFE", "PVDF", "PHFP", "PCTFE", "PFSA", "PFVE"])
    if salts and r < 0.35:
        return rng.choice(sorted(u for u in SRUS if "." in SRUS[u] and u not in LINEAR_ONLY))
    if linear and r < 0.39:
        return rng.choice(sorted(ROMP))
    if r < 0.54:  # plain-chain polyesters / polyamides / polyurethanes / polyethers
        return rng.choice(["PBS", "PBA", "PES_ethylene", "PU_HDI_BDO", "PHU_EDA", "PCL", "PTMC", "PA66", "PEG", "PLA",
                           "PGA", "PVL", "PTHF", "PPO", "PA6", "POM"])
    if r < 0.78:  # simple vinyl / acrylic units
        return rng.choice(["PE", "PP", "PVC", "PAN", "PVAc", "PVA", "PMA", "PMMA", "PnBA", "PtBA", "PAA", "PMAA",
                           "PHEMA", "PDMAEMA", "PNIPAM", "PDMA", "PAM", "PIB", "PS", "P4VP", "PVP", "PEtOx", "PMeOx"])
    return rng.choice([u for u in SRUS if "." not in SRUS[u] and "F" not in SRUS[u] and u not in CONJUGATED
                       and (linear or u not in LINEAR_ONLY) and u not in ROMP])


def pick_unit(rng, salts=True, linear=False):
    """A repeat unit with roughly the mix of real polymer crops (audit of 60 crops):
    ~1/4 polysaccharides, ~1/4 conjugated, the rest any unit. ``linear``: the unit forms a linear
    homopolymer chain, so units allowed only there (LINEAR_ONLY) may be chosen."""
    if PICK_L:
        return _pick_unit_l(rng, salts, linear)
    r = rng.random()
    if r < 0.22:
        return rng.choice(sorted(u for u in SACCHARIDES if salts or "." not in SRUS[u]))
    if r < 0.44:
        return rng.choice(sorted(CONJUGATED))
    if r < 0.47:  # a fluoropolymer, often written with CF2 / CF labels
        return rng.choice(["PTFE", "PVDF", "PHFP", "PCTFE", "PFSA", "PFVE"])
    if salts and r < 0.55:  # a salt with its counter-ion drawn apart
        return rng.choice(sorted(u for u in SRUS if "." in SRUS[u] and u not in LINEAR_ONLY))
    if linear and r < 0.59:  # a metathesis polymer (ROMP, =* ends): linear homopolymers only (item 14)
        return rng.choice(sorted(ROMP))
    if r < 0.63:  # a plain-chain polyester / polyamide / polyurethane, often written on one line (item 13)
        return rng.choice(["PBS", "PBA", "PES_ethylene", "PU_HDI_BDO", "PHU_EDA", "PCL", "PTMC", "PA66", "PEG"])
    return rng.choice([u for u in SRUS if (salts or "." not in SRUS[u]) and (linear or u not in LINEAR_ONLY) and u not in ROMP])


def pick_units(rng, k):
    """k different units for a copolymer: polysaccharides go with polysaccharides (chitosan-co-chitin),
    conjugated with conjugated (donor-acceptor), else any two."""
    first = pick_unit(rng, salts=False)
    if PICK_L:  # package L: siloxane units only with siloxane units, and never a siloxane next to another unit
        si = {u for u in SRUS if "[Si]" in SRUS[u]}
        if first in si:
            pool = sorted(si - {first})
            return [first] + rng.sample(pool, min(k - 1, len(pool))) if len(pool) >= k - 1 else [first] * k
        family = SACCHARIDES if first in SACCHARIDES else CONJUGATED if first in CONJUGATED else None
        pool = [u for u in (family or SRUS) if u != first and u not in si and "." not in SRUS[u] and u not in LINEAR_ONLY]
        if family and (len(pool) < k - 1 or rng.random() < 0.3):
            pool = [u for u in SRUS if u != first and u not in si and "." not in SRUS[u] and u not in LINEAR_ONLY]
        return [first] + rng.sample(pool, k - 1)
    family = SACCHARIDES if first in SACCHARIDES else CONJUGATED if first in CONJUGATED else None
    pool = [u for u in (family or SRUS) if u != first and "." not in SRUS[u] and u not in LINEAR_ONLY]
    if family and (len(pool) < k - 1 or rng.random() < 0.3):
        pool = [u for u in SRUS if u != first and "." not in SRUS[u] and u not in LINEAR_ONLY]
    return [first] + rng.sample(pool, k - 1)

# AB2 branching units for dendrimers and hyperbranched polymers: head [*:1], two branches [*:2], [*:3]
BRANCH_UNITS = {
    "bisMPA": "[*:1]C(=O)C(C)(CO[*:2])CO[*:3]",          # polyester dendrimers / Boltorn
    "PAMAM": "[*:1]CCC(=O)NCCN([*:2])[*:3]",              # poly(amidoamine)
    "DHBA": "[*:1]C(=O)c1cc(O[*:2])cc(O[*:3])c1",         # 3,5-dihydroxybenzoic acid polyester
    "hbPG": "[*:1]CC(O[*:2])CO[*:3]",                     # hyperbranched polyglycerol
}
# dendrimer cores that fit each branching unit (ester to O, Michael addition to N, ether to O)
DENDRIMER_CORES = {
    "bisMPA": ["trimethylolpropane_3", "pentaerythritol_4"],
    "PAMAM": ["EDA_4", "NH3_3"],
    "DHBA": ["trimethylolpropane_3", "glycerol_3"],
    "hbPG": ["trimethylolpropane_3"],
}
STAR_CORES.update({"EDA_4": "N([*:1])([*:2])CCN([*:3])[*:4]", "NH3_3": "N([*:1])([*:2])[*:3]"})
# terminal groups on the outermost branches ([*:1] on the last O or N)
DENDRON_ENDS = {"H": "[*:1][H]", "Ac": "[*:1]C(C)=O", "Bn": "[*:1]Cc1ccccc1"}

# crosslinkers with four chain ends (two polymerised vinyl groups) for networks
CROSSLINKERS = {
    "EGDMA": "[*:1]CC([*:2])(C)C(=O)OCCOC(=O)C(C)([*:3])C[*:4]",
    "MBA": "[*:1]CC([*:2])C(=O)NCNC(=O)C([*:3])C[*:4]",
    "DVB": "[*:1]CC([*:2])c1ccc(C([*:3])C[*:4])cc1",
    "PEGDA": "[*:1]CC([*:2])C(=O)OCCOCCOC(=O)C([*:3])C[*:4]",
}
VINYL_UNITS = ["PS", "PMMA", "PMA", "PnBA", "PAA", "PHEMA", "PNIPAM", "PAM", "PDMA", "P4VP", "PVP", "PAN", "PMAA"]
DENDRIMER_ONLY = {"EDA_4", "NH3_3"}  # amine cores: PAMAM dendrimers only (as star cores they crowd)
