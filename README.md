# Practicum-PAI

CMU INI 14-798 practicum (Fall 2026) with Perforated AI.

**Question.** Do Perforated AI dendrites improve fine-tuning of the sentence encoder `all-MiniLM-L6-v2` (22.7M params) as a retriever on FEVER?

**Answer so far: no detectable gain.** In the final setup the dendrites-on arm scores 53.52 ± 0.12 and the control 53.55 ± 0.04 (FEVER test nDCG@10, 6 seeds). PAI kept a dendrite in only 1 of 6 runs. The FEVER track is paused (2026-10), and the work moves to the SAM / AMOS22 segmentation track (teammate Yihao).

Full write-up with tables, figures and analysis: **[EXPERIMENTS.md](EXPERIMENTS.md)**.
Midsemester report, final submissions and study material: **[STUDY_INDEX.md](STUDY_INDEX.md)**.

---

## The experiment in one paragraph

Every result is **#3 − #2**. #2 is a fine-tuning run with PAI in `DOING_NO_SWITCH` mode, which never adds dendrites. #3 is the same code with `DOING_HISTORY`, where PAI may add dendrites. #1 is the zero-shot model (published MTEB score 51.93, which our evaluation code reproduces). #1 only checks the evaluation code and is never used to measure the dendrite effect. Dendrites go on `layer.5.intermediate.dense` and `layer.5.output.dense`. PAI is fed the dev nDCG@10 every 547 steps (about a quarter epoch), and the reported number is one test evaluation of PAI's `best_model.pt`.

## What was tried, in order

| When | Setup | Result |
|---|---|---|
| Sep | NFCorpus, debug harness | Train loss falls while dev stays flat, so we moved to FEVER |
| Sep | FEVER, both encoders trained, open-source GD dendrites, seed 42 | PAI rejected every dendrite, #3 − #2 = 0.00 (test 54.13) |
| late Sep | Perforated Backpropagation (PB) on the same model | PB's dendrite phase crashes when the encoder runs twice per step (queries and passages). Branch `pb-perforated-backprop`, abandoned |
| Oct 1–2 | Query encoder only: passage encoder frozen, corpus embeddings cached. PB works here | First PB run trained dendrites at lr 0 (the linear schedule had already ended). Not a valid test |
| Oct 3 | Optimizer and `ReduceLROnPlateau` created by PAI (`setup_optimizer`), so lr resets at every restructure | Seed 42: +0.13 test points, 1 dendrite kept |
| Oct 11–16 | Same setup, seeds 42–47 (Rorry asked for 5 more seeds) | #3 53.52 ± 0.12 vs #2 53.55 ± 0.04. The seed-42 gain was noise |

Open issues, if this track is ever resumed (details in EXPERIMENTS.md §6–7):
- After a restructure, lr differs between the arms. #3 restarts at 3e-7, while #2 keeps decaying to 1.9e-8.
- In seed 44, PAI did not keep a dendrite cycle that beat the threshold. Not explained.
- Not tested: other insertion layers, other thresholds, hard negatives, the "less data" setting.

## Repo map

| Path | What it is |
|---|---|
| `embedding_model_PAI_finetuning_dendrite_ipynb.ipynb` | The single notebook. The `CFG` cell at the top drives everything, and `mode` selects the arm |
| `run_seed_sweep.py` | Runs #3 then #2 for seeds 43–47 via papermill. Skips runs that are already finished |
| `diagnostics/summarize_seed_sweep.py` | Per-seed table and mean ± std, written to `outputs/seed_sweep_summary.json` |
| `diagnostics/plot_*.py`, `print_model.py`, `check_pooler_unused.py` | Plotting and model-inspection helpers |
| `outputs/{RUN_NAME}.json` | One record per run: full CFG, git commit, every dev eval, every PAI feed, best checkpoint, test score |
| `outputs/{RUN_NAME}_dev_ndcg_cycles.png` | Dev curve colored by dendrite cycle. The clearest plot of a run |
| `./{RUN_NAME}/` | PAI's own artifacts: graphs, CSVs, checkpoints (`.pt` is gitignored). The `*_noImprove_*.png` graphs show rejected dendrite tries |
| `runs/` | Executed notebook copies and logs from papermill |
| `dev_corpus/fever_n200000_hard20_seed42.json` | IDs of the fixed 200k-passage dev corpus (all dev positives, 20 hard negatives per query, random fill) |
| `r_fever_*_best/` | MTEB test outputs from the early runs where both encoders were trained |
| `cache/` (gitignored) | `fever_corpus_all-MiniLM-L6-v2_fp32.npy`, 8.3 GB of passage embeddings. Takes about 1.5 h on the T4 to rebuild, and the notebook rebuilds it automatically if it is missing |

Run names read as `fever_[qtower_]{history|noswitch}_[pb_]seed{N}_lr{lr}_{schedule}_bs64_t4`. `history` is #3, `noswitch` is #2, `qtower` means only the query encoder is trained, and `pb` means Perforated Backpropagation.

## Branches

- `main`: the setup where both encoders are trained, with open-source GD dendrites.
- `query-tower-only`: adds the frozen passage encoder and the embedding cache.
- `query-tower-plateau-lr`: adds the PAI-managed lr scheduler and the seed sweep. **This is the latest state**, and it contains `query-tower-only`.
- `pb-perforated-backprop`: one commit with a merged single-forward check for PB on the shared encoder. Never used.

## How to run (AWS box)

Machine: AWS `i-0c6fb6e93f54e4ff5` (us-east-2), Tesla T4 16 GB, 15 GB RAM. Do not use the bf16 or FlashAttention paths. Store everything under `/home/ubuntu`, because `/opt/dlami/nvme` is wiped on every stop.

```bash
# start / stop from your laptop
aws ec2 start-instances --instance-ids i-0c6fb6e93f54e4ff5 --profile gpu --region us-east-2
aws ec2 stop-instances  --instance-ids i-0c6fb6e93f54e4ff5 --profile gpu --region us-east-2

# on the box
cd ~/Practicum-PAI
source ~/venv-pai/bin/activate
source ~/.pai_env            # PB license variables (PAIEMAIL, PAITOKEN, PAIPASSWORD)
tmux new -s fever_run        # long runs always go in tmux

# one run: edit CFG (mode, seed, RUN_NAME), commit, then
papermill embedding_model_PAI_finetuning_dendrite_ipynb.ipynb runs/<RUN_NAME>.ipynb --log-output

# seed sweep and its summary
python run_seed_sweep.py
python diagnostics/summarize_seed_sweep.py
```

- **Before each run,** commit the notebook with a message that names the configuration. Every run records the commit hash.
- **Run time.** One query-encoder run takes about 20–40 min on the T4, including the ~16 s test evaluation.
- **Loading a PAI checkpoint** requires `UPA.load_system`. `SentenceTransformer(path)` silently loads random weights.
