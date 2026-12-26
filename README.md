# Source validation for intrusion detection at low false-positive rates

Code, data splits and stored results for the paper *Evaluating the Reliability of Source Validation for Cross-Network Intrusion Detection at Low False-Positive Rates*.

An intrusion detector for a network without labels is often chosen by validating the candidates on other, labelled networks. This study trains 200 configurations of five model families, ranks them by leave-one-source-out (LOSO) validation, and measures on nine target networks what the chosen ones detect at a false-positive rate (FPR) of at most 1%.

![Overview of the study](paper/figs/f1_protocol.png)

Main results:

- On CIC-IDS2017 the ten configurations ranked best by LOSO detect 12 points more than the average configuration, on InSDN 6 points less. There is no clear difference on USB-IDS-1 and CUPID, and on the other five networks the average configuration detects almost nothing.
- Most of the gain and the loss comes from the choice of model families, and one source network dominates the LOSO score.
- With a threshold set on the training networks for an FPR of 1%, the ten best exceed twice this limit on six of nine networks. A threshold from unlabelled traffic of the target keeps the limit on eight, but detection stays low.

These comparisons are post hoc. A pre-specified check on three new networks was inconclusive.

## Contents

| Path | Content |
|---|---|
| `tables/configurations.csv` | The 200 configurations. `distinct_setting` numbers the 167 different hyperparameter settings |
| `tables/scores_per_configuration.csv` | For every target, seed and configuration: detection (%) and the LOSO score under the six averages, with all features and without the 14 length and byte features |
| `tables/tables.md` | All tables that the code generates, as in the paper, and two that the paper only summarizes (best 1, 5, 10 or 20 configurations; port classes) |
| `paper/figs/` | The figures |
| `lono/`, `tools/`, `configs/` | Code |
| `c2/phase5`, `c2/phase6` | Runs on the NetFlow v3 and the CICFlowMeter-style networks (one line per fit in `raw.jsonl`), results, and `masks/` |
| `c2/phase2`, `c2/phase3` | Runs on the original NetFlow v3 flows, with duplicates (three seeds) |
| `c2/phase7` | Runs with exchanged benign and attack flows (Table D2) |
| `c2/phase8` | Runs with detection per attack class and FPR limit, label experiments, post hoc analyses |
| `c2/phase9` | Three new networks, feature ablations, comparisons with random choice, gaps |
| `c2/phase10` | Thresholds set without target labels (`runs/part*.jsonl`: one line per fit), feature vectors shared by the subsets |
| `data/` | Class names and row counts of the subsets. The flows are not included |
| `DATA_SHA256.txt` | Checksums of the source files we downloaded and of the arrays built from them |
| `SHA256SUMS.txt` | Checksums of the files in this repository |

Not included: the datasets (available from their authors), the score files from which `python -m tools.c2_thresh <dir>` builds `c2/phase10/thresh_input.npz` (170 MB), the score vectors of the new networks (1.4 GB; checksums in `c2/phase9/SEALED_SHA256.txt`; the detections computed from them are in `c2/phase9/pool_input.npz`) and those of the original NetFlow flows. Comments in the code mention an *analysis plan*. These are the internal files described in Section 3.7 of the paper; they are not published.

Short names: `unsw`, `ton`, `bot`, `cic18` (NetFlow v3 family); `cic17`, `hikari`, `insdn`, `usb` (CICFlowMeter-style); `cupid`, `rosids`, `lspr6` (new targets). `P2` means unique flows, `orig` flows as distributed, `s0`–`s2` the seeds. `blocks` and `whole` are the two scorings; `rank`, `z` and `wrank`, `wz` are ranks and z-scores of time-block and of whole-network scores.

## Check the results (no dataset needed)

```bash
python -m venv .venv && . .venv/bin/activate        # Python 3.10; Windows: .venv\Scripts\activate
pip install -r requirements.txt
python check_release.py
```

This verifies the checksums, recomputes the reported results from the stored runs in a temporary copy, and compares them with the files here. It takes about 8 minutes on a computer with 16 threads and needs about 9 GB of free memory. With `--workers 4` it is faster but needs more memory.

## Data splits

Each network is divided once into `dev_fit`, `dev_eval` and `test` with a fixed seed (`_allocate` in `lono/prepare_data.py`). The code rebuilds exactly these subsets from the source files, and `DATA_SHA256.txt` shows whether the result is the same. In `masks/<network>.npz`, `dev_fit`, `dev_eval` and `test` give every row the number of its feature vector: rows with equal numbers have equal features. `protocol_rows` in `tools/c2_e_run.py` keeps the first row for each vector and label. The three target samples are drawn by `test_rows` in `tools/c2_check.py` and `_test_rows_seeded` in `tools/c2_rerun.py`.

Place the source files under `data/ext/` with the names in `DATA_SHA256.txt`. The four NetFlow v3 files are expected as parquet with the original column names (`nf_unsw_nb15_v3.parquet`, `nf_ton_iot_v3.parquet`, `nf_bot_iot_v3.parquet`, `nf_cicids2018_v3.parquet`). Run everything from this directory with `PYTHONPATH=.`:

```bash
python -m lono.prepare_data --src <dir with the four parquet files> --out data/lono-data      # about 12 GB of memory
python -c "from lono.common import *; build_cache(load_exp())"
for n in cic17 hikari insdn usb; do python -m tools.ext_prepare --net $n; done
python -m tools.ext_lspr6                                                                     # IPv6 part of LSPR23
export LONO_EXP=configs/confirm.yaml
for n in cupid rosids lspr6; do python -m tools.ext_confirm --net $n; done
cd data && sha256sum -c DATA_SHA256.txt       # copy the file there first; lines of files you do not have will fail
```

The masks of the eight older networks are rebuilt by `python -m tools.c2_e_run --masks`, with `LONO_EXP=configs/external.yaml` for the CICFlowMeter-style family.

## Train again

A run of 200 configurations takes one to several hours on such a computer. Runs resume, so remove or rename the stored `raw.jsonl` first. `ext` stands for `LONO_EXP=configs/external.yaml`, `new` for `LONO_EXP=configs/confirm.yaml`.

| Runs | Command |
|---|---|
| Original NetFlow flows | `python -m tools.c2_check --out c2/phase2`; `python -m tools.c2_rerun --out c2/phase3/b4s1 --seed-offset 1` (and `b4s2`, 2) |
| Unique flows | `python -m tools.c2_e_run --out c2/phase5/p2_s0 --proto P2 --seed-offset 0`; `ext`: `--out c2/phase6/p2_s0` |
| Capacity grids | add `--grid capacity --fixed-target` (`cap_*`) |
| Per class and FPR limit | `python -m tools.c2_n_run --out c2/phase8/nf_s0 --seed-offset 0`; `ext`: `--out c2/phase8/ext_s0`; time split: `--time` |
| Exchanged flows | `python -m tools.c2_mech_run --out c2/phase7/nf --size 3`; `ext`: `--out c2/phase7/e6`, sizes 2 and 3 |
| New networks | `new`: `python -m tools.c2_confirm_run --seed-offset 0 --nets cupid,rosids,lspr6`; labels: `python -m tools.c2_confirm_eval --nets cupid,rosids,lspr6 labels`, then `report` |
| Feature ablations | `new`: `python -m tools.c2_nolen pack <dir>`, unpack in a work directory, `python -m tools.c2_nolen run --part <seed> --out <dir>`; same for `tools.c2_noport` (parts 0 and 1) |
| Control without 14 other features | `new`: with `NOLEN_PKG=<dir with the unpacked nolen_pkg>`, `python -m tools.c2_control run --out <dir>` |
| Thresholds set on the sources | `new`: `python -m tools.c2_thresh_run pack <dir>`, unpack in a work directory, `python -m tools.c2_thresh_run run --part 0 --out <dir>` (and part 1); then `python -m tools.c2_thresh <dir>` |
| Reference models and labels | `python -m tools.c2_within`, `python -m tools.c2_curve`, `python -m tools.c2_audit3`, `python -m tools.c2_label_train` |

Tree models reproduce exactly with the versions in `requirements.txt`. Single MLPs do not reproduce across machines (Appendix G of the paper).

## Where the numbers come from

| Paper | Script | Result file |
|---|---|---|
| Table 1 | `tools/ext_prepare.py`, `tools/ext_confirm.py`, `lono/prepare_data.py`, `tools/c2_e_run.py` | `data/ext-data/*_info.json`, `masks/` |
| Table 2, Figure 2 | `tools/c2_choice_spread.py`, `tools/c2_choice_paired.py` | `c2/phase8/choice_*.json` |
| Tables 3, D1 | `tools/c2_n8_report.py` | `c2/phase8/n8.json` |
| Figure 3 | `tools/c2_e_report.py`, `tools/c2_e6_report.py` | `c2/phase5/results.json`, `c2/phase6/results.json` |
| Tables 4, 5 | `tools/c2_primary.py`, `tools/c2_decomp.py`, `tools/c2_single.py` | `c2/phase9/primary.json`, `decomp.json`, `single.json` |
| Figure 4 | `tools/c2_pool.py` | `c2/phase9/pool_input.npz` |
| Figures 5, 6, Tables C1, C2 | `tools/c2_single.py` | `c2/phase9/single.json` |
| Tables B2, B3, Figure 7 | `tools/c2_pool.py` | `c2/phase9/pool.json` |
| Tables 6, E2 | `tools/c2_confirm_eval.py` | `c2/phase9/confirm.json` |
| Table 7, Figure 9 | `tools/c2_gap.py`, `tools/c2_within.py`, `tools/c2_curve.py` | `c2/phase9/gap.json`, `within.json`, `curve.json` |
| Table 8, Figure 10, Table H1 | `tools/c2_thresh.py` | `c2/phase10/thresh.json` |
| Table H2 | `tools/c2_thresh_unlab.py` (needs the datasets and the score files) | `c2/phase10/thresh_unlab.json` |
| Table G2 and the text below it | `tools/c2_overlap.py`, `tools/c2_overlap_redo.py` (need the datasets) | `c2/phase10/overlap.json`, `overlap_redo.json` |
| Table B1 | `tools/c2_reanalysis.py` | `c2/phase8/reanalysis.json` |
| Table C3 | `tools/c2_family.py` | `c2/phase9/family.json` |
| Table D2 | `tools/c2_e_report.py`, `tools/c2_e6_report.py`, `tools/c2_mech_report.py`, `tools/c2_n5_report.py` | `results.json` in `c2/phase5`–`c2/phase7`, `c2/phase8/n5.json` |
| Sections 4.1.1 and 4.4 (ρ without MLPs, vectors with both labels) | `tools/c2_both.py` (needs the datasets) | `c2/phase9/both.json` |
| Table E1 | `tools/c2_curve.py` | `c2/phase9/curve.json` |
| Appendix F.1, Tables F1, F2 | `tools/c2_noport.py`, `tools/c2_nolen.py`, `tools/c2_nolen_diff.py` | `c2/phase9/noport.json`, `nolen.json`, `nolen_diff.json` |
| Table F3, Figure 8 | `tools/c2_control.py`, `tools/c2_decomp.py` | `c2/phase9/control.json` (with the removed features of every set), `decomp.json` |

`tools/c2_paper5.py` turns these files into the generated tables and all figures. `c2_n8_report.py`, `c2_confirm_eval.py`, `c2_within.py`, `c2_curve.py` and the label experiments need the datasets.

## Licence

Code: MIT (`LICENSE`). The datasets keep the licences of their authors.
