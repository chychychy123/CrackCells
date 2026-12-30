# Reproduction guide

Run commands from the extracted repository root. Use the three released archives and run `python prepare.py` first. Each suite prints commands without executing them unless you add `--run`. Jobs run sequentially. Set `CUDA_VISIBLE_DEVICES` in your own shell to restrict the visible device.

## Paper map

| Protocol | Runs | Data and outputs |
|:--|:--|:--|
| Tables 1–2, Fig. 3–4 | main | 3 sets × 6 seeds × 4 arms. Validation-selected test scores, paired image counts and training histories. |
| Table 3, top | main | 24 validation checks per run. The time-to-target statistic counts updates to the paired Base validation peak. |
| Table 3, bottom | grid and long | Final weights after 720 or 1,440 updates. Long fits restart from scratch. |
| Fig. 5 and Table 4 | grid | Two origins, both counting grids, one-pixel shifts in four directions. |
| Table 5, Fig. 6 | grid | Rank span, switch sensitivity, full-image flips. The weight-construction timing study is separate. |

## Six paired seeds

```bash
python reproduce.py main --run
```

This schedules 72 separate training runs, then tests the selected checkpoints. To limit the job list add `--dataset DeepCrack` and/or `--seed 1235`. The command prints the mean F1, IoU and AP of completed runs per arm. Output directory names B, P, L and C stand for Base, COP alone, LPR alone and CrackCells. The CSVs use U, Aux, Local and In. Product (S) is available separately via `train.py --method product`.

Use a fresh `--root` for an independent run. In an existing suite directory the driver reuses completed checkpoints after checking configuration and file hash. An incomplete directory causes an error. The single-run commands will never overwrite a directory. Allow space for model files, per-image masks and dense probabilities. One model contains about 57 MB of FP32 weights.

Each run uses independent random permutations concatenated to the specified batch count. Flip and quarter-turn transforms are sampled uniformly from the eight square symmetries. A common seed controls shared initialization and sampling. The network receives three copies of 4(x − 0.5), where x is grayscale intensity in [0,1]. AdamW uses its default betas, weight decay 0.0001, and a cosine learning rate from 0.001 to 0.00001. In selected runs the exported step is the first validation maximum. In fixed runs the exported step is the last one regardless of validation scores.

## Grid and schedule controls

```bash
python reproduce.py grid --dataset CrackForest --seed 1240 --run
python grid.py --dataset CrackForest --root runs/grid/CrackForest/1240/val --split val
python grid.py --dataset CrackForest --root runs/grid/CrackForest/1240/test --split test
```

The first command trains seven models, evaluates them and prints both analyses. The last two commands read their saved predictions again without network inference. For the complete grid study use `python reproduce.py grid --run` (63 runs). For the schedule extension use `python reproduce.py long --run` (15 runs). The long study includes Base, CrackCells and Distance at seed 1240 for DeepCrack and CrackForest and seeds 1240–1242 for CrackTree260.

| Arm | Loss | LPR origin |
|:--|:--|:--|
| B / P | Base / COP only | None |
| J0 / J2 | CrackCells | (0,0) / (2,2) |
| D0 / D2 | Distance | (0,0) / (2,2) |
| Rnd | Random | One draw per example per step |

For J2 and D2 only the local loss grid moves. COP stays at the top left. The validation scorer searches all 16 origins. The matched score includes all ties at the highest cutoff that recovers the required true positives. Rank scores give half credit for ties. Lower contrast indicates stronger relative suppression inside occupied cells. The returned minimum is a validation diagnostic. It does not choose a test threshold or model.

In test mode, the scorer realigns four shifted predictions and crops eight pixels on each edge. S measures signed exit-minus-entry score change, Q measures absolute movement and T is the matched-versus-crossed interaction. Each vector is ordered by counting origin (0,0), (2,2). Scores are reported in points. Retain both origins even if one has a weaker effect.

To evaluate a trained model on a different target without fine-tuning, pass the target to evaluate.py, for example:

```bash
python evaluate.py --checkpoint runs/grid/CrackForest/1240/models/J0/model.pt --dataset DeepCrack --split test --out runs/cfd_to_deep
```

## Numerical verification

```bash
python check.py
python check.py --strict
python test_pipeline.py
python shiftstats.py
```

- The first command checks paired initialization across variants, all 18 archived sample schedules, parameter counts, deployment parity and mask mass. Strict mode also requires byte-exact initialization against the archive. Matching seeds alone does not guarantee this across builds.
- The main run logs record PyTorch 2.5.1+cu121 on an A100. The separate half-cell experiments used PyTorch 2.12.1+cu130 on an RTX 3090. Both used BF16 autocast with FP32 logits. The portable code uses the local installed version. The release check on Windows with PyTorch 2.7.1 matched all sample-order hashes and within-build pairs, but initial tensor hashes differed from the archive for all six seeds.
- The pipeline test uses generated arrays in a temporary directory, one CPU update per test configuration and no real sample. It covers saving, restoring, validation, test metrics and both grid analyses. These checks do not re-estimate manuscript scores.
- The release pairs use the supplied split manifests. The source archives contain 94 training images for CFD and 50 test images for Tree. Their respective paper counts were 96 and 52. All 915 source pairs are checked by SHA-256. The 604 fitting and validation pairs also have cached pixel hashes. Mask pairing follows image IDs, even for the ten Tree masks stored in the other folder.
- The four in-house methods in Tables 1–2 use per-image F1 and foreground IoU averaged over seeds. AP pools pixels within a seed, using all distinct scores. CSV units vary. See the column headings and the scripts in paper/evidence. Figures quoted from other work were not regenerated.
- The model, criterion and archived numerical functions are included. Auxiliary historical analyses have an [index](reference/README.md). Some require additional prediction archives and external data. The portable driver covers the principal experiments and does not recreate every supplemental result or timing run.
