from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path("results/phase2/human_only")
target = folder / "12_xai_robustness_labeled.png"

if target.exists():
    raise FileExistsError(target)

with open(folder / "10_xai_group_metrics.csv", newline="") as f:
    records = list(csv.DictReader(f))

assert len(records) == 24

pearson = np.array([
    [float(r["signed_corr_radar_d"]),
     float(r["signed_corr_radar_de"])]
    for r in records
])

with np.load(
    folder / "03_ig_group_attributions.npz",
    allow_pickle=False
) as d:
    frames = d["frames"].copy()
    ig = d["ig_maps"].copy()

with np.load(
    folder / "09_occlusion_group_attributions.npz",
    allow_pickle=False
) as d:
    assert np.array_equal(frames, d["frames"])
    occ = d["occlusion_deltas"].copy()
    rows = d["row_starts"].astype(int)
    cols = d["col_starts"].astype(int)
    ph, pw = d["patch_size"].astype(int)

assert np.array_equal(
    frames,
    np.array([int(r["frame"]) for r in records])
)

def ranks(x):
    _, inverse, counts = np.unique(
        x, return_inverse=True, return_counts=True
    )
    average = np.cumsum(counts) - (counts + 1) / 2
    return average[inverse]

spearman = np.empty((24, 2))
overlap = np.empty((24, 2))

for i in range(24):
    for ch in range(2):
        a = np.array([
            ig[i, ch, r:r+ph, c:c+pw].sum()
            for r in rows for c in cols
        ])

        b = occ[i, ch].ravel()

        spearman[i, ch] = np.corrcoef(
            ranks(a), ranks(b)
        )[0, 1]

        k = 24
        top_a = set(np.argsort(np.abs(a))[-k:])
        top_b = set(np.argsort(np.abs(b))[-k:])
        overlap[i, ch] = len(top_a & top_b) / k * 100

metrics = [
    ("Signed Pearson r", pearson, (-0.2, 1.0)),
    ("Signed Spearman rho", spearman, (-0.2, 1.0)),
    ("Top-20% overlap (%)", overlap, (0, 100))
]

labels = [
    "HIGH\nradar_d",
    "HIGH\nradar_de",
    "LOW\nradar_d",
    "LOW\nradar_de"
]

positions = np.arange(1, 5)

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5.5),
    constrained_layout=True
)

for ax, (title, values, limits) in zip(axes, metrics):

    groups = [
        values[:12, 0],
        values[:12, 1],
        values[12:, 0],
        values[12:, 1]
    ]

    ax.boxplot(
        groups,
        positions=positions,
        showmeans=True,
        widths=0.55
    )

    for j, samples in enumerate(groups):
        ax.scatter(
            np.full(len(samples), positions[j]),
            samples,
            s=12,
            alpha=0.5
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=9)

    ax.set_ylim(*limits)
    ax.set_title(title, fontsize=12)
    ax.grid(axis="y", alpha=0.25)

    for j, samples in enumerate(groups):
        ax.text(
            positions[j],
            limits[1] - (limits[1] - limits[0])*0.04,
            f"{np.mean(samples):.2f}",
            ha="center",
            va="top",
            fontsize=9
        )

fig.suptitle(
    "Radarize Phase II — Agreement Between Two XAI Methods\n"
    "12 velocity-matched pairs | 24 frames | vx",
    fontsize=15
)

fig.savefig(target, dpi=180)
plt.close(fig)

print("Saved:", target)
print("Groups:", labels)
print("All metrics finite:",
      all(np.isfinite(v).all() for _, v, _ in metrics))
print("Corrected visualization completed.")
