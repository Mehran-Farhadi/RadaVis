from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path("results/phase2/human_only")
target = folder / "08_ig_vs_occlusion.png"

if target.exists():
    raise FileExistsError(target)

with np.load(
    folder / "07_ig_occlusion_pair.npz",
    allow_pickle=False
) as d:
    frames_ig = d["frames"].copy()
    ig = d["ig_maps"].copy()
    residuals = d["completeness_residual_percent"].copy()

with np.load(
    folder / "05_occlusion_pilot.npz",
    allow_pickle=False
) as d:
    frames_occ = d["frames"].copy()
    occ = d["occlusion_deltas"].copy()
    rows = d["row_starts"].astype(int)
    cols = d["col_starts"].astype(int)
    patch_h, patch_w = d["patch_size"].astype(int)

assert np.array_equal(frames_ig, frames_occ)
assert ig.shape == (2, 2, 60, 181)
assert occ.shape == (2, 2, len(rows), len(cols))
assert np.isfinite(ig).all()
assert np.isfinite(occ).all()
assert np.max(residuals) < 1.0

# Aggregate signed IG into the exact occlusion windows.
ig_windows = np.zeros_like(occ, dtype=np.float64)

for i in range(2):
    for ch in range(2):
        for r, row in enumerate(rows):
            for c, col in enumerate(cols):
                ig_windows[i, ch, r, c] = (
                    ig[
                        i, ch,
                        row:row + patch_h,
                        col:col + patch_w
                    ].sum()
                )

# Separate shared scales for each XAI technique.
ig_limit = max(float(np.max(np.abs(ig_windows))), 1e-12)
occ_limit = max(float(np.max(np.abs(occ))), 1e-12)

row_edges = np.r_[rows, 60]
col_edges = np.r_[cols, 181]

fig, axes = plt.subplots(
    2, 4,
    figsize=(17, 8),
    constrained_layout=True
)

channels = ["radar_d", "radar_de"]
group_names = ["HIGH-error", "LOW-error"]

correlations = np.zeros((2, 2))

for i in range(2):
    for ch in range(2):
        ig_values = ig_windows[i, ch].ravel()
        occ_values = occ[i, ch].ravel()

        if np.std(ig_values) > 0 and np.std(occ_values) > 0:
            corr = np.corrcoef(
                ig_values, occ_values
            )[0, 1]
        else:
            corr = np.nan

        correlations[i, ch] = corr

        col_ig = ch * 2
        col_occ = col_ig + 1

        im_ig = axes[i, col_ig].pcolormesh(
            col_edges,
            row_edges,
            ig_windows[i, ch],
            shading="flat",
            cmap="RdBu_r",
            vmin=-ig_limit,
            vmax=ig_limit
        )

        im_occ = axes[i, col_occ].pcolormesh(
            col_edges,
            row_edges,
            occ[i, ch],
            shading="flat",
            cmap="RdBu_r",
            vmin=-occ_limit,
            vmax=occ_limit
        )

        axes[i, col_ig].set_title(
            f"{channels[ch]} — Integrated Gradients"
        )

        axes[i, col_occ].set_title(
            f"{channels[ch]} — Occlusion\n"
            f"Pearson r = {corr:.3f}"
        )

    for col in range(4):
        ax = axes[i, col]
        ax.set_xlim(0, 181)
        ax.set_ylim(0, 60)
        ax.set_xlabel("Azimuth bin")
        ax.set_ylabel("Input row bin")

    axes[i, 0].text(
        0.02, 0.97,
        f"{group_names[i]}\nFrame {frames_ig[i]}",
        transform=axes[i, 0].transAxes,
        va="top",
        color="white",
        bbox=dict(facecolor="black", alpha=0.7)
    )

fig.colorbar(
    im_ig,
    ax=axes[:, [0, 2]].ravel().tolist(),
    shrink=0.7,
    label="Signed summed IG (m/s)"
)

fig.colorbar(
    im_occ,
    ax=axes[:, [1, 3]].ravel().tolist(),
    shrink=0.7,
    label="Original vx - Occluded vx (m/s)"
)

fig.suptitle(
    "Radarize Phase II — Comparing Two XAI Techniques\n"
    "Integrated Gradients vs Occlusion Sensitivity | "
    "Matching 6×16 windows | vx",
    fontsize=15
)

fig.savefig(target, dpi=170)
plt.close(fig)

print("=== XAI METHOD COMPARISON ===")
print("Frames:", frames_ig.tolist())
print("IG shape:", ig.shape)
print("Occlusion shape:", occ.shape)

for i, frame in enumerate(frames_ig):
    print(f"\nFrame {frame}")

    for ch, name in enumerate(channels):
        print(
            f"{name} spatial Pearson correlation: "
            f"{correlations[i, ch]:.4f}"
        )

    print(
        "IG completeness residual:",
        round(float(residuals[i]), 3), "%"
    )

print("\nSaved:", target)
print("XAI comparison visualization completed.")
print("Correlations are descriptive, not significance tests.")
