# Training

PolyParse was trained in four supervised stages and four rounds of reward-based fine-tuning, on one GPU with 32 GB
of memory. The commands below give the settings of the paper; the paths are placeholders.

## Training tables

A stage is trained on one CSV with MolScribe's columns `file_path`, `SMILES`, `node_coords`, `edges`:

- synthetic drawings: the generators write the label of each drawing (`ms`), and `python -m train.make_csv` turns
  generator batches into a table;
- real figures: `train/polymerlit_labels.py` (`label_cx`) writes the label of a figure from its CXSMILES; real
  figures have no atom positions, and their coordinates are masked in training.

The data deposit (folder `training/`) lists every real figure that was used (article DOI, page, crop box and label),
the items taken from PolymerLit, MolParser-7M, VERDICT-PMC and the MolScribe training set, and the structure of every
synthetic drawing, each with its number of rows in each stage. Images of articles are not redistributed; the
synthetic drawings are not deposited and are drawn again with the generators.

## Supervised stages

Each stage continues from the last checkpoint of the stage before; stage 1 starts from MolScribe's public checkpoint
`swin_base_char_aux_1m680k.pth`. Stages 1 and 3 are broad (warm-up 0.02), stages 2 and 4 up-weight the real figures
(warm-up 0.05). Two passes per stage.

```
MS_INPUT_SIZE=768 MS_MAX_LEN=1000 VRAM_GB=30 python train/finetune.py --data_path "" \
  --train_file STAGE.csv --coords_file STAGE.csv --valid_file VAL.csv --vocab_file molscribe/vocab/vocab_chars.json \
  --formats chartok_coords,edges --coord_bins 64 --sep_xy --input_size 768 --encoder swin_base --decoder transformer \
  --load_path START.pth --encoder_lr 8e-5 --decoder_lr 2e-4 --epochs 2 --batch_size 16 --gradient_accumulation_steps 4 \
  --augment --label_smoothing 0.1 --use_checkpoint --fp16 --warmup_ratio 0.02 --save_path RUN_DIR --save_mode all \
  --do_train --seed 42 --num_workers 12
```

## Reward-based fine-tuning

`train/mrt/mrt_train.py` samples 16 readings per image, scores each against the label (`train/mrt/reward.py`) and
adds the risk term to the likelihood loss. The rows are the real figures whose labels were checked against the image
(`--sure`, with 100 of them held out by `--monitor`) and, from round 2 on, synthetic drawings.

```
python train/mrt/mrt_train.py --base START --sure real_labels.csv --monitor monitor_ids.csv --out OUT --run \
  --n 16 --temp 0.5 --alpha 0.1 --w_mrt 0.5 --lr 1e-5 --batch 4 --eval_every 500 ROUND_OPTIONS
```

| Round | Start | `ROUND_OPTIONS` | Environment |
|:--|:--|:--|:--|
| 1 | stage 4 | `--epochs 2 --seed 20261126` (stopped by the falling-reward rule after 2,500 images) | |
| 2 | round 1 | `LATER --seed 20261130 --extra_mle_csv cyclic_400.csv` | |
| 3 | round 2 | `LATER --seed 20261131 --star_guard 20 --extra_mrt_csv cyclic_2900.csv` | `MS_CLOSED_RING=1` |
| 4 | round 3 | `LATER --seed 20261141 --star_guard 20 --arch_by_structure --dative_single --extra_mrt_csv cyclic_and_metal.csv --extra_mle_csv metal_small.csv` | `MS_CLOSED_RING=1 MS_CLOSED_RUN=1` |

`LATER` = `--epochs 1 --ckpt_every 1000 --mrt_per_group --sample_batch_images --reward_timeout 60 --no_group_stop
--mrt_polymers_only`. The extra tables are synthetic drawings of the second generator (`synth_v2/README.md`):
cyclic polymers (400 in round 2, likelihood term only; 2,900 from round 3 on) and polymers with metal complexes,
metal end groups or salts (972, with 28 small complexes for the likelihood term). The released model is the
checkpoint of round 4 after 1,000 images (`mrt_img1000.pth`).

The code is the code of round 4. The reward of the rounds was computed with the scorer as it was at that time; this
repository holds the final scorer, so the reward of single readings can differ slightly.

`mrt_train.py --base` and `python -m polyparse predict --ckpt` take a `.pth` checkpoint of MolScribe or the released
`model.safetensors`.
