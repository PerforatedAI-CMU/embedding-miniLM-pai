# Dev nDCG@10 and train loss per epoch for the two FEVER runs so far, read from their outputs/*.json.
# Two stacked panels on one epoch axis (dev and loss have different scales, so no second y-axis).
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

RUNS = [  # (label, results json); colors are the first two categorical slots of the dataviz reference palette
    ("lr 5e-6 (dendrites-on; dendrite added after epoch 3, stopped in epoch 5)", "outputs/fever_history_seed42_lr5e-6_bs64_t4.json", "#2a78d6"),
    ("lr 1e-6 (dendrites-off)", "outputs/fever_noswitch_seed42_lr1e-6_bs64_t4_diag.json", "#eb6834"),
]
ZERO_SHOT_DEV = 0.5203   # original MiniLM on the same 200k dev corpus (dev_corpus/fever_n200000_hard20_seed42.json meta)
MUTED, GRID, TEXT, SURFACE = "#898781", "#e1e0d9", "#52514e", "#fcfcfb"

fig, (ax_dev, ax_loss) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True, facecolor=SURFACE,
                                      gridspec_kw={"height_ratios": [3, 2]})
for label, path, color in RUNS:
    epochs = json.load(open(path))["epochs"]
    x = [e["epoch"] for e in epochs]
    ax_dev.plot(x, [e["dev_ndcg_at_10"] for e in epochs], color=color, linewidth=1.5, marker="o", markersize=5, label=label)
    ax_loss.plot(x, [e["train_loss"] for e in epochs], color=color, linewidth=1.5, marker="o", markersize=5, label=label)
    for e in epochs:   # hollow ring = epoch trained with dendrites
        if e["dendrites"] > 0:
            ax_dev.plot(e["epoch"], e["dev_ndcg_at_10"], linestyle="none", marker="o", markersize=11,
                        markerfacecolor="none", markeredgecolor=TEXT, markeredgewidth=1.2)
ax_dev.axhline(ZERO_SHOT_DEV, color=MUTED, linewidth=1, linestyle="--")
ax_dev.text(1.02, ZERO_SHOT_DEV, "zero-shot 0.520", color=TEXT, fontsize=8, va="bottom")
ax_dev.plot([], [], linestyle="none", marker="o", markersize=11, markerfacecolor="none",
            markeredgecolor=TEXT, label="epoch trained with a dendrite")

ax_dev.set_ylabel("dev nDCG@10 (200k dev corpus)", color=TEXT)
ax_loss.set_ylabel("train loss (MNRL, epoch mean)", color=TEXT)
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
ax_dev.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower left")
ax_dev.set_title("FEVER, MiniLM-L6, seed 42, batch 64: train loss keeps falling, dev peaks at epoch 1-2", fontsize=9, color=TEXT)
fig.tight_layout()
fig.savefig("outputs/fever_lr_compare_dev_vs_loss.png", dpi=150)
print("wrote outputs/fever_lr_compare_dev_vs_loss.png")
