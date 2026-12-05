# First generator

Draws polymers built from a library of repeat units, end groups, cores and backbones (`library.py`,
`architectures.py`, `arch2.py`) with RDKit, in a plain style, a reaction-scheme style (`lp3_style.py`) and an article
style (`render_article.py`), degrades each drawing like a figure crop (`augment.py`) and writes its exact label.
It needs the packages of `requirements-scorer.txt` and no GPU. The fonts are read from `C:\Windows\Fonts` (Arial,
Times New Roman, Calibri, Verdana, Courier New); elsewhere the default fonts are used.

## Commands

From the repository root:

```
python -m synth.generate --n 1000 --out OUT/polymers --seed 1
python -m train.small_smiles --n 30000 --out small.csv
python -m synth.generate --small small.csv --n 7500 --out OUT/small --seed 2
PYTHONHASHSEED=0 python -m synth.large shard --part large --arch star --n 125 --seed 3 --lo 100 --hi 300 --out OUT
python -m train.make_csv --labels OUT/polymers/labels.jsonl,OUT/small/labels.jsonl --out DATA/stage
```

- `synth.generate`: polymers of all architectures; with `--small`, the small molecules of a CSV.
- `train.small_smiles`: small molecules made from the generator's polymer chains (brackets removed, open ends
  closed with H or CH3).
- `synth.large`: polymers with 60 to 300 heavy atoms, one architecture per run (`--arch`), in a heavy-atom window
  (`--lo`, `--hi`).
- `train.make_csv`: the training table of a set of runs.

Every run writes `images/` and `labels.jsonl` (the structure as `cxsmiles`, the architecture, the drawing style and
the training label `ms`).

## The sets of the paper

| Set | How it was drawn |
|:--|:--|
| polymers, stages 1 and 3 | `synth.generate --n 10000`, seeds 5001 to 5010 |
| polymers, stages 2 and 4 | `synth.generate --n 7500`, seeds 12001 to 12016; 12,000 of the drawings were used |
| small molecules, stages 1 and 3 | `train.small_smiles --n 30000` (seed 7), the sorted list split into four files (every fourth row), each drawn with `synth.generate --small FILE --n 7500`, seeds 5200 to 5203 |
| large polymers, stages 3 and 4 | `synth.large shard` with the windows 60 to 100 and 100 to 300 heavy atoms and every `--arch`, each run with a time budget |

The generator changed between the sets and after them, so the same seed does not give the same drawings again. The
structures of the drawings that were used are listed in the data deposit.
