# Perforated Backpropagation for Text Retrieval Models

Code for the bi-encoder retrieval track of the CMU INI 14-798 practicum
(Fall 2026) with Perforated AI.

## Background

Perforated AI's PerforatedAI library adds dendrite nodes to selected layers
of a trained network and keeps them only when the validation score
improves. This repo tests whether dendrites improve the fine-tuning of
`sentence-transformers/all-MiniLM-L6-v2` (22.7M parameters) as a
bi-encoder retriever on FEVER, measured by nDCG@10.

Every result is a dendrites-on run minus a dendrites-off control. The
control (#2) runs the same notebook with PAI in `DOING_NO_SWITCH` mode,
which never adds dendrites. The dendrites-on run (#3) uses
`DOING_HISTORY`, in which PAI may add dendrites. The zero-shot model (#1)
only checks the evaluation code and is never used to measure the dendrite
effect.

In the final configuration the two arms show no detectable difference
(nDCG@10 on the FEVER test set, 6 seeds). The method, all results and
their analysis are in [EXPERIMENTS.md](EXPERIMENTS.md).

## Environment

All reported runs used one machine.

| Component | Version |
| --- | --- |
| Machine | AWS `g4dn.xlarge`, 4 vCPUs, 15 GiB RAM |
| GPU | NVIDIA Tesla T4, 16 GB, fp32 training (no mixed precision) |
| OS | Ubuntu 24.04.5 LTS |
| Python | 3.12.3 |
| PyTorch | 2.14.0, CUDA 13.0 build |
| PerforatedAI | `perforatedai` 3.2.9, `perforatedbp` 3.2.8 |
| Libraries | `sentence-transformers` 6.1.0, `transformers` 5.17.0, `mteb` 2.21.1, `datasets` 5.0.1, `papermill` 2.7.0 |

`requirements.txt` pins the full environment. It last changed on
2026-10-02, before the final 6-seed runs, so those runs used exactly these
versions. Each earlier run used the `requirements.txt` of its recorded
commit. Numbers from other GPUs or from mixed precision are not comparable
with these.

Reproducing a run needs a GPU with at least 16 GB, 15 GB of system RAM,
and free disk for the FEVER download and its 8.3 GB of cached passage
embeddings.

## Install

```bash
python3.12 -m venv ~/venv-pai
source ~/venv-pai/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the full environment, including `perforatedai`
3.2.9 and `perforatedbp` 3.2.8. Perforated Backpropagation (PB) mode
needs a license from Perforated AI, read from the environment variables
`PAIEMAIL` and `PAITOKEN`. Keep them in a file outside the repo and source
it before a run.

## Data

The notebook loads FEVER from the `mteb/fever` HuggingFace package on
first use. It then encodes all 5,416,568 passages once with the frozen
passage encoder and caches the embeddings in `cache/` (8.3 GB, gitignored).
This takes about 1.5 h on a T4 and is repeated only if the cache is
missing.

The fixed 200,000-passage dev corpus used for model selection is listed in
`dev_corpus/fever_n200000_hard20_seed42.json`.

## Run

The single notebook `embedding_model_PAI_finetuning_dendrite_ipynb.ipynb`
holds every arm. The `CFG` cell at the top sets the arm (`mode`), seed,
learning rate, insertion layers and every other setting, and `RUN_NAME`
names the run. Nothing downstream hardcodes a value from `CFG`.

```bash
source ~/venv-pai/bin/activate
source <your license file>
tmux new -s fever_run

# One run: edit CFG and RUN_NAME, commit, then
papermill embedding_model_PAI_finetuning_dendrite_ipynb.ipynb \
    runs/<RUN_NAME>.ipynb --log-output

# Seed sweep, #3 then #2 for seeds 43 to 47, and its summary
python run_seed_sweep.py
python diagnostics/summarize_seed_sweep.py
```

- Commit the notebook before each run with a message that names the
  configuration. Each run records the commit hash in its output.
- Run long jobs in `tmux`, so a dropped SSH connection does not end them.
- One query-encoder run takes about 20 to 40 min on a T4, including the
  test evaluation.
- `run_seed_sweep.py` skips a run whose `outputs/<RUN_NAME>_result.json`
  already exists, so a crashed sweep can be restarted.

## Outputs

| Path | Contents |
| --- | --- |
| `outputs/<RUN_NAME>.json` | Full `CFG`, git commit, every dev evaluation and PAI feed, best checkpoint and its test nDCG@10 |
| `outputs/<RUN_NAME>_dev_ndcg_cycles.png` | Dev nDCG@10 colored by dendrite cycle |
| `pai_runs/<RUN_NAME>/` | PAI's own graphs and CSVs. `*_noImprove_*.png` shows rejected dendrite cycles |
| `runs/` | Executed notebook copies and logs from papermill |
| `diagnostics/` | Seed-sweep summary, plotting and model inspection scripts |

PAI writes its folder to `./<RUN_NAME>/` in the working directory. Move it
into `pai_runs/` after the run. Its `.pt` checkpoints are gitignored.

Run names follow
`fever_[qtower_]{history|noswitch}_[pb_]seed<N>_lr<lr>_<schedule>_bs64_t4`.
`history` is #3, `noswitch` is #2, `qtower` means only the query encoder
is trained, and `pb` means PB mode. EXPERIMENTS.md Appendix A maps each
run name to its configuration and commit.

## Notes

- Load a PAI checkpoint with `UPA.load_system`. `SentenceTransformer(path)`
  does not recognize the wrapped parameter names and silently initializes
  them at random.
- When PAI restructures the model, the optimizer and scheduler are rebuilt
  through PAI's `setup_optimizer`. Do not call `scheduler.step()` in the
  training loop, because PAI steps the scheduler inside
  `add_validation_score`.
