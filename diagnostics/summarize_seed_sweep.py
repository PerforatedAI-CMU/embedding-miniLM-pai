# Mean and standard deviation over seeds for both arms of the query-tower experiment (Rorry: report mean and std).
# For every seed it reads outputs/{RUN_NAME}.json of arm #3 (dendrites on) and arm #2 (control) and takes PAI's best
# model ("best": the checkpoint PAI saved, dev-selected, with its one full-corpus test score).
# std is the sample standard deviation (divides by n - 1), the usual choice when the seeds are a sample of possible runs.
# Usage: python diagnostics/summarize_seed_sweep.py        -> prints a table, writes outputs/seed_sweep_summary.json
import json, os, statistics

SEEDS = [42, 43, 44, 45, 46, 47]   # seed 42 = the first pair, 43-47 = run_seed_sweep.py
ARMS = {"#3 dendrites on": "history", "#2 control": "noswitch"}

def run_name(arm, seed):
    return f"fever_qtower_{arm}_pb_seed{seed}_lr3e-7_plateau_bs64_t4"

def best_of(path):
    with open(path) as f:
        record = json.load(f)
    best = record["best"]
    dendrites = 0   # dendrites in the model PAI saved as best = dendrite count on the last feed that saved best_model.pt
    for feed in record["pai_feeds"]:
        if feed["pai_saved_best"]:
            dendrites = feed["dendrites"]
    return {"dev": best["dev_ndcg_at_10"], "test": best["test_ndcg_at_10"], "best_epoch": best["epoch_fraction"],
            "dendrites": dendrites, "epochs_run": len(record["epochs"])}

rows = {}   # seed -> arm label -> best_of(...)
for seed in SEEDS:
    for label, arm in ARMS.items():
        path = f"outputs/{run_name(arm, seed)}.json"
        if not os.path.exists(path):
            print(f"missing: {path}")
            continue
        result = best_of(path)
        if result["test"] is None:   # run still training or crashed before the final test
            print(f"no test score yet: {path}")
            continue
        rows.setdefault(seed, {})[label] = result

print(f"\n{'seed':>4}  {'#3 test':>8}  {'#2 test':>8}  {'#3-#2':>7}  {'#3 dev':>8}  {'#2 dev':>8}  dendrites kept  epochs")
for seed, arms in rows.items():
    on, off = arms.get("#3 dendrites on"), arms.get("#2 control")
    if on is None or off is None:
        continue
    print(f"{seed:>4}  {on['test']*100:8.2f}  {off['test']*100:8.2f}  {(on['test']-off['test'])*100:+7.2f}"
          f"  {on['dev']:8.5f}  {off['dev']:8.5f}  {on['dendrites']:>14}  {on['epochs_run']}")

summary = {}
for label in ARMS:
    tests = [arms[label]["test"] * 100 for arms in rows.values() if label in arms]
    devs = [arms[label]["dev"] for arms in rows.values() if label in arms]
    if len(tests) < 2:
        continue   # a standard deviation needs at least two seeds
    summary[label] = {"n_seeds": len(tests),
                      "test_mean": statistics.mean(tests), "test_std": statistics.stdev(tests),
                      "dev_mean": statistics.mean(devs), "dev_std": statistics.stdev(devs)}
    s = summary[label]
    print(f"{label:16}  n={s['n_seeds']}  test nDCG@10 {s['test_mean']:.2f} ± {s['test_std']:.2f}"
          f"   dev nDCG@10 {s['dev_mean']:.5f} ± {s['dev_std']:.5f}")

with open("outputs/seed_sweep_summary.json", "w") as f:
    json.dump({"per_seed": rows, "summary": summary}, f, indent=2)
print("wrote outputs/seed_sweep_summary.json")
