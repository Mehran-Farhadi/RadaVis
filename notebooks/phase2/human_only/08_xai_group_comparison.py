from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path("results/phase2/human_only")

png_path = folder / "10_xai_group_comparison.png"
csv_path = folder / "10_xai_group_metrics.csv"

if png_path.exists() or csv_path.exists():
    raise FileExistsError("Comparison output already exists")

with np.load(
    folder / "03_ig_group_attributions.npz",
    allow_pickle=False
) as d:
    frames_ig = d["frames"].copy()
    ig = d["ig_maps"].copy()
    ig_shares = d["channel_shares"].copy()
    errors = d["errors"].copy()
    residuals = d["residual_percent"].copy()

with np.load(
    folder / "09_occlusion_group_attributions.npz",
    allow_pickle=False
) as d:
    frames_occ = d["frames"].copy()
    occ = d["occlusion_deltas"].copy()
    occ_shares = d["channel_shares"].copy()
    rows = d["row_starts"].astype(int)
    cols = d["col_starts"].astype(int)
    ph, pw = d["patch_size"].astype(int)

assert np.array_equal(frames_ig, frames_occ)
assert ig.shape == (24, 2, 60, 181)
assert occ.shape == (24, 2, len(rows), len(cols))
assert ig_shares.shape == occ_shares.shape == (24, 2)
assert np.isfinite(ig).all()
assert np.isfinite(occ).all()
assert residuals.max() < 1.0

# Aggregate signed IG over the SAME occlusion windows.
ig_windows = np.zeros_like(occ, dtype=np.float64)

for i in range(24):
    for ch in range(2):
        for r, row in enumerate(rows):
            for c, col in enumerate(cols):
                ig_windows[i, ch, r, c] = (
                    ig[
                        i, ch,
                        row:row + ph,
                        col:col + pw
                    ].sum()
                )

signed_corr = np.zeros((24, 2))
magnitude_corr = np.zeros((24, 2))

for i in range(24):
    for ch in range(2):
        a = ig_windows[i, ch].ravel()
        b = occ[i, ch].ravel()

        assert np.std(a) > 1e-12
        assert np.std(b) > 1e-12

        signed_corr[i, ch] = np.corrcoef(a, b)[0, 1]

        magnitude_corr[i, ch] = np.corrcoef(
            np.abs(a), np.abs(b)
        )[0, 1]

assert np.isfinite(signed_corr).all()
assert np.isfinite(magnitude_corr).all()

print("=== GROUP XAI COMPARISON ===")
print("Frames:", len(frames_ig))
print("Channels:", ["radar_d", "radar_de"])
print("Windows per channel:", len(rows) * len(cols))

for name, sl in [
    ("HIGH", slice(0, 12)),
    ("LOW", slice(12, 24))
]:
    print("\n" + name)

    for ch, channel in enumerate(["radar_d", "radar_de"]):
        print(
            f"{channel}: "
            f"mean signed r={signed_corr[sl, ch].mean():.4f}, "
            f"mean magnitude r={magnitude_corr[sl, ch].mean():.4f}"
        )

    print(
        "Mean IG radar_d share:",
        round(float(ig_shares[sl, 0].mean()), 3), "%"
    )

    print(
        "Mean Occlusion radar_d share:",
        round(float(occ_shares[sl, 0].mean()), 3), "%"
    )

# Save the results for each frame.
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "frame", "group", "pair",
        "error_2d_mps",
        "signed_corr_radar_d",
        "signed_corr_radar_de",
        "magnitude_corr_radar_d",
        "magnitude_corr_radar_de",
        "ig_radar_d_share_percent",
        "occlusion_radar_d_share_percent"
    ])

    for i, frame in enumerate(frames_ig):
        writer.writerow([
            int(frame),
            "HIGH" if i < 12 else "LOW",
            i % 12 + 1,
            float(errors[i]),
            float(signed_corr[i, 0]),
            float(signed_corr[i, 1]),
            float(magnitude_corr[i, 0]),
            float(magnitude_corr[i, 1]),
            float(ig_shares[i, 0]),
            float(occ_shares[i, 0])
        ])

# Create the comparison visualization.
fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9),
    constrained_layout=True
)

x = np.arange(1, 13)

for ch, channel in enumerate(["radar_d", "radar_de"]):
    ax = axes[0, ch]

    ax.plot(
        x, signed_corr[:12, ch],
        marker="o",
        label="HIGH-error"
    )

    ax.plot(
        x, signed_corr[12:, ch],
        marker="s",
        label="LOW-error"
    )

    ax.axhline(0, color="gray", linestyle="--")
    ax.set_title(
        f"{channel}: signed IG vs Occlusion"
    )
    ax.set_xlabel("Matched pair number")
    ax.set_ylabel("Spatial Pearson r")
    ax.set_xticks(x)
    ax.set_ylim(-1.05, 1.05)
    ax.grid(alpha=0.2)
    ax.legend()

# Pairwise difference in radar_d share.
ax = axes[1, 0]

ig_diff = (
    ig_shares[:12, 0] - ig_shares[12:, 0]
)

occ_diff = (
    occ_shares[:12, 0] - occ_shares[12:, 0]
)

ax.plot(
    x, ig_diff, marker="o",
    label="Integrated Gradients"
)

ax.plot(
    x, occ_diff, marker="s",
    label="Occlusion"
)

ax.axhline(0, color="gray", linestyle="--")
ax.set_title("radar_d share: HIGH minus LOW")
ax.set_xlabel("Matched pair number")
ax.set_ylabel("Percentage-point difference")
ax.set_xticks(x)
ax.grid(alpha=0.2)
ax.legend()

# Mean channel shares within each method/group.
ax = axes[1, 1]

labels = [
    "IG HIGH", "IG LOW",
    "OCC HIGH", "OCC LOW"
]

values = [
    ig_shares[:12, 0].mean(),
    ig_shares[12:, 0].mean(),
    occ_shares[:12, 0].mean(),
    occ_shares[12:, 0].mean()
]

bars = ax.bar(labels, values)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.2f}%",
        ha="center"
    )

ax.set_ylim(0, 100)
ax.set_ylabel("Mean radar_d attribution share (%)")
ax.set_title("Channel shares within each method")
ax.grid(axis="y", alpha=0.2)

fig.suptitle(
    "Radarize Phase II — Comparing XAI Methods Across 12 Matched Pairs\n"
    "Integrated Gradients vs Occlusion Sensitivity | vx",
    fontsize=15
)

fig.savefig(png_path, dpi=170)
plt.close(fig)

print("\n=== VALIDATION ===")
print("All correlations finite:",
      bool(np.isfinite(signed_corr).all()))
print("Maximum IG residual:",
      round(float(residuals.max()), 3), "%")

print("\nSaved:", csv_path)
print("Saved:", png_path)
print("Group XAI comparison completed.")
