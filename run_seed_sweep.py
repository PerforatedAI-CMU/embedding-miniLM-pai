# Seed sweep for the query-tower experiment: for every seed, run arm #3 (dendrites on, DOING_HISTORY) and then
# the control arm #2 (DOING_NO_SWITCH) from the SAME notebook. Only four values in the CFG cell are changed per run:
# seed, mode, max_epochs and RUN_NAME. Everything else is whatever the committed notebook says.
#   - arm #3 uses max_epochs = 50 (hard cap only; PAI stops the run itself)
#   - arm #2 never stops by itself, so it gets the number of epochs arm #3 ran for the same seed
#     (same rule as the seed-42 pair)
# Usage (inside tmux, PB license loaded):  source ~/.pai_env && python run_seed_sweep.py
# A run whose outputs/{RUN_NAME}_result.json already exists is skipped, so the sweep can be restarted after a crash.
import json, os, re, subprocess, sys

NOTEBOOK = "embedding_model_PAI_finetuning_dendrite_ipynb.ipynb"
SEEDS = [43, 44, 45, 46, 47]   # 5 more seeds (Rorry); seed 42 already ran as the first pair
HARD_CAP_ON = 50               # arm #3 safety cap, same as the seed-42 run

def run_name(mode, seed):
    arm = "history" if mode == "DOING_HISTORY" else "noswitch"
    return f"fever_qtower_{arm}_pb_seed{seed}_lr3e-7_plateau_bs64_t4"

def make_notebook(seed, mode, max_epochs):
    # copy of the notebook with seed / mode / max_epochs / RUN_NAME replaced in the CFG cell (cell 0)
    with open(NOTEBOOK) as f:
        nb = json.load(f)
    src = "".join(nb["cells"][0]["source"])
    replacements = [
        (r'\n    mode="DOING_\w+",', f'\n    mode="{mode}",'),
        (r'\n    seed=\d+,', f'\n    seed={seed},'),
        (r'\n    max_epochs=\d+,', f'\n    max_epochs={max_epochs},'),
        (r'\nRUN_NAME = "[^"]+"', f'\nRUN_NAME = "{run_name(mode, seed)}"'),
    ]
    for pattern, new in replacements:
        src, count = re.subn(pattern, new, src)
        assert count == 1, f"expected exactly one match for {pattern} in the CFG cell, found {count}"
    nb["cells"][0]["source"] = src.splitlines(keepends=True)
    return nb

def run(seed, mode, max_epochs):
    name = run_name(mode, seed)
    if os.path.exists(f"outputs/{name}_result.json"):
        print(f"skip {name}: already finished", flush=True)
        return
    nb_in = f"runs/{name}_input.ipynb"
    with open(nb_in, "w") as f:
        json.dump(make_notebook(seed, mode, max_epochs), f, indent=2, ensure_ascii=False)
    print(f"start {name}  (max_epochs={max_epochs})", flush=True)
    with open(f"runs/{name}.log", "w") as log:
        code = subprocess.call(["papermill", nb_in, f"runs/{name}.ipynb", "--log-output"],
                               stdout=log, stderr=subprocess.STDOUT)
    os.remove(nb_in)   # runs/{name}.ipynb (the executed copy) keeps the CFG cell that actually ran
    if code != 0:
        sys.exit(f"{name} failed (papermill exit {code}); sweep stopped, see runs/{name}.log")
    print(f"done  {name}", flush=True)

if __name__ == "__main__":
    # every run records the git commit; refuse to start if the notebook differs from that commit
    if subprocess.call(["git", "diff", "--quiet", "HEAD", "--", NOTEBOOK]) != 0:
        sys.exit("commit the notebook before starting the sweep")
    os.makedirs("runs", exist_ok=True)
    for seed in SEEDS:
        run(seed, "DOING_HISTORY", HARD_CAP_ON)
        with open(f"outputs/{run_name('DOING_HISTORY', seed)}.json") as f:
            epochs_on = len(json.load(f)["epochs"])   # epochs arm #3 ran before PAI stopped it
        run(seed, "DOING_NO_SWITCH", epochs_on)
    print("sweep finished", flush=True)
