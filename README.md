# PolyParse

PolyParse reads a cropped drawing of a chemical structure from an article figure and returns the structure as a
CXSMILES with polymer Sgroups: repeat units with their brackets and counts, end groups, and the chain architecture
(linear, star, graft, dendritic, network or cyclic; homopolymer or copolymer). Small molecules are read as plain
SMILES. The model is a fine-tuned [MolScribe](https://github.com/thomas0809/MolScribe) (Swin-B encoder, transformer
decoder) that writes brackets as tokens of its atom sequence; a rule-based read-back turns its output into Sgroups.

This repository holds the code of the paper

> E. Dimitrov and S. Rangelov, *PolyParse: Image-to-Graph Recognition of Polymer Structures in the Chemical Literature*. (accompanying manuscript)

- Weights: [Hugging Face](https://huggingface.co/erik-dimitrov/PolyParse) (`model.safetensors`, CC BY-NC-SA 4.0)
- Data (benchmark, stored readings of all models, training labels): [10.5281/zenodo.24856690](https://doi.org/10.5281/zenodo.24856690)

- Archived software release: [10.5281/zenodo.24856688](https://doi.org/10.5281/zenodo.24856688)

## Contents

| Path | What it is |
|:--|:--|
| `polyparse/` | command line: `predict` (read images) and `reproduce` (re-score the stored readings) |
| `runners/run_ocsr.py` | the reader; also the wrappers with which the comparison models were run |
| `train/ms_graph.py` | the read-back: tokens, atom positions and bonds to CXSMILES with Sgroups |
| `polymer_eval/` | the scorer of the paper: levels of correctness, architecture, drawing conventions |
| `train/` | supervised fine-tuning (`finetune.py`) and reward-based fine-tuning (`mrt/`); see `train/README.md` |
| `synth/` | first generator of synthetic drawings and the large-polymer recipe; see `synth/README.md` |
| `synth_v2/` | second generator (four drawing toolkits; cyclic and metal recipes); see `synth_v2/README.md` |
| `third_party/MolScribe/` | MolScribe (MIT) as used here; our changes are in `LOCAL_CHANGES.diff` |
| `tests/` | tests of the scorer, the read-back and the first generator |

## Installation

Python 3.12. Commands are run from the repository root.

```
pip install -r requirements.txt          # reader and training (PyTorch; choose the build for your GPU or CPU)
pip install -r requirements-scorer.txt   # scorer, first generator and tests only (no PyTorch)
```

## Reading images

```
python -m polyparse predict crops/ --ckpt model.safetensors --out readings.jsonl
```

The input is one structure per image: a crop of an article figure (we used the structure detector MolDetv2 and
rendered the crops at 300 dpi). `crops/` can be image files, folders or a CSV with the columns `id` and `image`. Each
output line holds `id`, `smiles` (the CXSMILES), `confidence`, `flags` (automatic chemical checks), `accept` (no flag
and a confidence of at least 0.5), `graph` (atoms, positions, bonds) and `image_sha1`. A GPU is used when one is
available; on a CPU a reading takes a few seconds.

## Scoring

```
python -m polymer_eval.evaluate --manifest gold.csv --runs RUN_DIR --open-ch3-ends
```

`gold.csv` has the columns `id`, `image`, `gold_smiles`, `category` (polymer / small / markush / not_structure) and,
for polymers, `architecture`; `RUN_DIR` holds one `<model>.jsonl` per model. The script writes the score of every
item at every level (`scores.csv`) and a summary. `--open-ch3-ends` applies the drawing conventions of the paper;
without it the scoring is strict. `polymer_eval/paired.py` gives the exact McNemar test between two models,
`polymer_eval/confidence.py` the accuracy among the most confident readings.

## Reproducing the benchmark table

With the data deposit unpacked as `PolyParse-data/`:

```
python -m polyparse reproduce --data PolyParse-data --out out
```

This re-scores the stored readings of all seven models on both parts of the benchmark (no model is run and no image
is needed), prints the table of the paper and checks that the scores are identical to the released ones.

## Tests

```
python -m pytest -q tests
```

## License

The code is released under the MIT License (`LICENSE`); third-party parts are listed in `NOTICE`. The weights are
released separately for non-commercial use (CC BY-NC-SA 4.0), because two of the training data sets carry
non-commercial terms.
