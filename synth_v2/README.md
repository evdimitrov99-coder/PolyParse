# Second generator

Draws polymers assembled from pieces of real, checked labels (`pieces/`: repeat units, end groups, side groups,
counts and whole structures) and from hypothetical repeat units, with four toolkits (RDKit, Indigo, Open Babel and
the CDK) in layouts measured on real figures, and writes the exact label of every drawing. Recipes: homopolymer,
block, random / alternating, graft, star, cyclic polymer with a closing line (`cyclic_loop`) and polymers with metal
complexes, metal end groups or salts (`metal_complex`).

## Setup

Python 3.12 and a Java runtime (for the CDK).

```
pip install rdkit==2026.9.2 epam.indigo==1.49.0 openbabel-wheel==3.1.1.23 JPype1==1.7.1 resvg-py==0.5.0 \
    pillow==13.0.0 numpy==2.5.5 pyarrow==26.0.1
```

- CDK: put a CDK bundle jar at `synth_v2/lib/cdk.jar`. We used `CDKdesc.jar` from the wheel of `CDK-pywrapper` 1.0.0
  on PyPI (CDK 2.8).
- Fonts: on Windows the system fonts (Arial, Calibri, Segoe UI, Tahoma, Verdana, Times New Roman, Cambria, Georgia,
  Palatino Linotype), on Linux the Liberation, DejaVu and FreeFont families (`gen2/fonts.py`). The sets of the paper
  were drawn on Windows.
- Hypothetical repeat units (one third of the units): `python sample_hypo.py --hf HF_DATA_DIR --out pieces --n 200000`
  writes `pieces/hypo_units.csv` from two public polymer data sets on Hugging Face (see the references of the paper).
  Without this file only the real units are used.

## Drawing

From `synth_v2/`:

```
python -m gen2.gen --pieces pieces --out OUT --seed 1 --split train --rt .. \
    --arch-counts homopolymer=600,block=200,random_alternating=80,graft_comb=60,star=60
```

`--rt ..` keeps only drawings whose label reads back exactly right with the read-back and the scorer of this
repository. `--leak-root . --leak-keys KEYS.csv` drops every structure that has a structure key (`gold_keys.py`) in
`KEYS.csv` (column `sha1`); we used it with the keys of the development sets, the benchmark and the PolymerScribe
test and validation sets, so that none of their structures was drawn.

The sets of the paper (all with `--split train`, `--rt` and the keys of the evaluation sets):

| Set | Options |
|:--|:--|
| stage 3 | `--seed 131 --prefix V2C --arch-counts homopolymer=24784,block=12063,random_alternating=12040,graft_comb=11700,star=10148` |
| stage 4 | `--seed 132 --prefix V2D --arch-counts homopolymer=2962,block=1560,random_alternating=1596,graft_comb=1501,star=1181` |
| cyclic, 400 | `--seed 281 --prefix V2Y --arch-counts cyclic_loop=400`, with `MS_CLOSED_RING=1` |
| cyclic, 2,500 | `--seed 283 --prefix V2X --arch-counts cyclic_loop=2500`, with `MS_CLOSED_RING=1` |
| metal | `--seed 297 --prefix V2W --arch-counts metal_complex:salt=270,metal_complex:sigma_organotin=130,metal_complex:porphyrin_main=130,metal_complex:bpy_cl2=160,metal_complex:coord_ni_salen=130,metal_complex:coord_alkoxide=120,metal_complex:sigma_chain_end=160` |

A few drawings fail the checks, so each run was topped up with a second run (seeds 134, 135, 283 from index 2,500,
and 298), and drawings with the same structure as an earlier one were dropped from the cyclic and metal sets. The
generator changed between the sets, and drawing depends on the versions of the toolkits and on the fonts, so the same
seed does not give the same drawings again; the structures of the drawings that were used are listed in the data
deposit.
