# Dev nDCG@10, train loss and learning rate at every dev evaluation of one run (quarter-epoch granularity),
# colored by PAI dendrite cycle; the warmup span is shaded and the dev peak is marked on all three panels. Reads outputs/{RUN_NAME}.json. Usage: python diagnostics/plot_run_dev_and_loss.py RUN_NAME
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

RUN_NAME = sys.argv[1]
record = json.load(open(f"outputs/{RUN_NAME}.json"))
CYCLE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]  # same order as the notebook plot
MUTED, GRID, TEXT, SURFACE = "#898781", "#e1e0d9", "#52514e", "#fcfcfb"

# points PAI scored: every pai_feeds entry (can be mid-epoch); runs before step-level feeding only fed epoch ends
if record.get("pai_feeds"):
    fed = [(f["epoch_fraction"], f) for f in record["pai_feeds"]]
else:
    fed = [(e["epoch"], e) for e in record["epochs"]]
restructure_xs = [x for x, f in fed if f["restructured"]]
fed_xs = set(x for x, f in fed)
# cycle of a point at x = number of restructures before x (PAI reloads its best checkpoint at each one)
def cycle_of(x):
    c = 0
    for r in restructure_xs:
        if r < x:
            c += 1
    return c

# train_loss_so_far is a running mean from the start of the epoch; turn it into the mean of each segment
# between two evals: segment mean = (steps_now * mean_now - steps_before * mean_before) / (steps_now - steps_before)
points = []   # (x, dev, segment train loss, cycle, lr, fed_to_pai)
prev_epoch, prev_steps, prev_mean = None, 0, 0.0
for s in record["step_evals"]:
    if s["epoch"] != prev_epoch:
        prev_epoch, prev_steps, prev_mean = s["epoch"], 0, 0.0
    steps = s["step_in_epoch"]
    seg = (steps * s["train_loss_so_far"] - prev_steps * prev_mean) / (steps - prev_steps)
    x = s["epoch_fraction"]
    points.append((x, s["dev_ndcg_at_10"], seg, cycle_of(x), s["lr"], x in fed_xs))
    prev_steps, prev_mean = steps, s["train_loss_so_far"]

fig, (ax_dev, ax_loss, ax_lr) = plt.subplots(3, 1, figsize=(8, 8.5), sharex=True, facecolor=SURFACE,
                                              gridspec_kw={"height_ratios": [3, 2, 1.6]})
labels = {}
for x, f in fed:   # legend label per cycle, from the dendrite state of its first scored point (as in the notebook plot)
    c = cycle_of(x)
    if c not in labels:
        labels[c] = f"cycle {c}: {f['dendrites']} dendrites added" + (f", try {f['dendrite_try'] + 1}" if f["dendrites"] > 0 else "")
for c in sorted(set(p[3] for p in points)):
    pts = [p for p in points if p[3] == c]
    color = CYCLE_COLORS[c] if c < len(CYCLE_COLORS) else MUTED
    ends = [p for p in pts if p[5]]
    # small markers at every dev eval, large markers where the score was fed to PAI (as in the notebook's cycle plot)
    for ax, idx, scale in ((ax_dev, 1, 1), (ax_loss, 2, 1), (ax_lr, 4, 1e6)):
        ax.plot([p[0] for p in pts], [p[idx] * scale for p in pts], color=color, linewidth=1.2, marker="o", markersize=3,
                label=labels.get(c) if ax is ax_dev else None)
        ax.plot([p[0] for p in ends], [p[idx] * scale for p in ends], color=color, linestyle="none", marker="o", markersize=7)
for r in restructure_xs:
    for ax in (ax_dev, ax_loss, ax_lr):
        ax.axvline(r, color=MUTED, linewidth=0.8, linestyle="--")
ax_dev.plot([], [], color=MUTED, linestyle="none", marker="o", markersize=7, label="score fed to PAI")
ax_dev.plot([], [], color=MUTED, linewidth=0.8, linestyle="--", label="restructure (reload PAI best + dendrites)")
best = record.get("best")
if best:
    bx = best.get("epoch_fraction", best.get("epoch"))
    ax_dev.plot(bx, best["dev_ndcg_at_10"], linestyle="none", marker="o", markersize=12,
                markerfacecolor="none", markeredgecolor=TEXT, markeredgewidth=1.5, label=f"PAI best model (epoch {bx:g})")

# warmup span (linear warmup over warmup_ratio of sched_epochs) and the highest dev point, on every panel.
# Runs whose lr is managed by PAI (ReduceLROnPlateau) have no warmup and no warmup_ratio in their CFG: warmup_end = 0.
warmup_end = record["cfg"].get("warmup_ratio", 0) * record["cfg"].get("sched_epochs", 0)
peak = max([p for p in points if p[3] == 0], key=lambda p: p[1])   # peak before any dendrite (cycle 0)
for ax in (ax_dev, ax_loss, ax_lr):
    if warmup_end > 0:
        ax.axvspan(0, warmup_end, color=GRID, alpha=0.5, zorder=0)
    ax.axvline(peak[0], color=TEXT, linewidth=0.8, linestyle=":")
peak_note = ", still warming up" if peak[0] < warmup_end else ""
ax_dev.plot([], [], color=TEXT, linewidth=0.8, linestyle=":", label=f"no-dendrite dev peak: {peak[1]:.4f} at epoch {peak[0]:.2f} (lr {peak[4]:.1e}{peak_note})")
if warmup_end > 0:
    ax_dev.fill_between([], [], color=GRID, alpha=0.5, label=f"lr warmup (epochs 0-{warmup_end:g})")

every = record["cfg"]["dev_eval_every_steps"]
ax_dev.set_ylabel("dev nDCG@10", color=TEXT)
ax_loss.set_ylabel(f"train loss (mean over\neach {every}-step segment)", color=TEXT)
ax_lr.set_ylabel("learning rate (x1e-6)", color=TEXT)
ax_lr.set_xlabel("epoch", color=TEXT)
ax_lr.xaxis.set_major_locator(MaxNLocator(integer=True))
for ax in (ax_dev, ax_loss, ax_lr):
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
ax_dev.set_title(f"{RUN_NAME}: dev, train loss and lr every {every} steps", fontsize=9, color=TEXT)
fig.tight_layout()
out = f"outputs/{RUN_NAME}_dev_and_loss.png"
fig.savefig(out, dpi=150)
print("wrote", out)
