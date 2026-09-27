# Dev nDCG@10 and train loss at every dev evaluation of one run (quarter-epoch granularity), colored by
# PAI dendrite cycle. Reads outputs/{RUN_NAME}.json. Usage: python diagnostics/plot_run_dev_and_loss.py RUN_NAME
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

RUN_NAME = sys.argv[1]
record = json.load(open(f"outputs/{RUN_NAME}.json"))
CYCLE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]  # same order as the notebook plot
MUTED, GRID, TEXT, SURFACE = "#898781", "#e1e0d9", "#52514e", "#fcfcfb"

# cycle of an eval = number of restructures at the end of an earlier epoch (PAI reloads its best checkpoint there)
restructure_epochs = [e["epoch"] for e in record["epochs"] if e["restructured"]]
def cycle_of(epoch):
    c = 0
    for r in restructure_epochs:
        if r < epoch:
            c += 1
    return c

# train_loss_so_far is a running mean from the start of the epoch; turn it into the mean of each segment
# between two evals: segment mean = (steps_now * mean_now - steps_before * mean_before) / (steps_now - steps_before)
points = []   # (x, dev, segment train loss, cycle)
prev_epoch, prev_steps, prev_mean = None, 0, 0.0
for s in record["step_evals"]:
    if s["epoch"] != prev_epoch:
        prev_epoch, prev_steps, prev_mean = s["epoch"], 0, 0.0
    steps = s["step_in_epoch"]
    seg = (steps * s["train_loss_so_far"] - prev_steps * prev_mean) / (steps - prev_steps)
    points.append((s["epoch_fraction"], s["dev_ndcg_at_10"], seg, cycle_of(s["epoch"])))
    prev_steps, prev_mean = steps, s["train_loss_so_far"]

fig, (ax_dev, ax_loss) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True, facecolor=SURFACE,
                                      gridspec_kw={"height_ratios": [3, 2]})
labels = {}
for e in record["epochs"]:   # legend label per cycle, as in the notebook plot
    c = cycle_of(e["epoch"])
    if c not in labels:
        labels[c] = f"cycle {c}: {e['dendrites']} dendrites added" + (f", try {e['dendrite_try'] + 1}" if e["dendrites"] > 0 else "")
for c in sorted(set(p[3] for p in points)):
    pts = [p for p in points if p[3] == c]
    color = CYCLE_COLORS[c] if c < len(CYCLE_COLORS) else MUTED
    ax_dev.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=1.5, marker="o", markersize=4, label=labels.get(c))
    ax_loss.plot([p[0] for p in pts], [p[2] for p in pts], color=color, linewidth=1.5, marker="o", markersize=4)
for r in restructure_epochs:
    for ax in (ax_dev, ax_loss):
        ax.axvline(r, color=MUTED, linewidth=0.8, linestyle="--")
ax_dev.plot([], [], color=MUTED, linewidth=0.8, linestyle="--", label="restructure (reload PAI best + dendrites)")
best = record.get("best")
if best:
    ax_dev.plot(best["epoch"], best["dev_ndcg_at_10"], linestyle="none", marker="o", markersize=12,
                markerfacecolor="none", markeredgecolor=TEXT, markeredgewidth=1.5, label=f"PAI best model (epoch {best['epoch']})")

every = record["cfg"]["dev_eval_every_steps"]
ax_dev.set_ylabel("dev nDCG@10", color=TEXT)
ax_loss.set_ylabel(f"train loss (mean over\neach {every}-step segment)", color=TEXT)
ax_loss.set_xlabel("epoch", color=TEXT)
ax_loss.xaxis.set_major_locator(MaxNLocator(integer=True))
for ax in (ax_dev, ax_loss):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
handles, texts = ax_dev.get_legend_handles_labels()   # legend sits in the loss panel's empty upper-right corner
ax_loss.legend(handles, texts, frameon=False, fontsize=8, labelcolor=TEXT, loc="upper right")
ax_dev.set_title(f"{RUN_NAME}: dev and train loss every {every} steps", fontsize=9, color=TEXT)
fig.tight_layout()
out = f"outputs/{RUN_NAME}_dev_and_loss.png"
fig.savefig(out, dpi=150)
print("wrote", out)
