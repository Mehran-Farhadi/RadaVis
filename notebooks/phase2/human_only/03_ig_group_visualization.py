from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path("results/phase2/human_only")
source = folder / "03_ig_group_attributions.npz"
target = folder / "04_ig_group_comparison.png"

if target.exists():
    raise FileExistsError(f"Output already exists: {target}")

with np.load(source, allow_pickle=False) as d:
    ig = d["ig_maps"].copy()
    shares = d["channel_shares"].copy()
    bands = d["band_shares"].copy()
    errors = d["errors"].copy()
    residuals = d["residual_percent"].copy()

assert ig.shape == (24, 2, 60, 181)
assert shares.shape == (24, 2)
assert bands.shape == (24,)
assert np.isfinite(ig).all()
assert np.isfinite(shares).all()
assert np.max(residuals) < 1.0

n = 12

# Normalize the absolute attribution within each frame.
magnitude = np.abs(ig).astype(np.float64)
totals = magnitude.sum(
    axis=(1, 2, 3), keepdims=True
)

assert np.all(totals > 0)

normalized = 100.0 * magnitude / totals

# Group-mean spatial attribution profiles.
mean_high = normalized[:n].mean(axis=0)
mean_low = normalized[n:].mean(axis=0)

maps = np.stack([mean_high, mean_low])

# Shared color limits for all four spatial maps.
vmax = float(np.quantile(maps, 0.995))
vmax = max(vmax, 1e-12)

fig, axes = plt.subplots(
    3, 2,
    figsize=(13, 11),
    constrained_layout=True,
    gridspec_kw={
        "height_ratios": [1.2, 1.2, 0.85]
    }
)

group_names = ["HIGH-error", "LOW-error"]
channel_names = ["radar_d", "radar_de"]

for row in range(2):
    for col in range(2):
        ax = axes[row, col]

        im = ax.imshow(
            maps[row, col],
            origin="lower",
            aspect="auto",
            cmap="magma",
            vmin=0,
            vmax=vmax
        )

        group_slice = (
            slice(0, n) if row == 0
            else slice(n, 2*n)
        )

        mean_share = shares[group_slice, col].mean()

        ax.set_title(
            f"{group_names[row]} | {channel_names[col]}\n"
            f"Mean channel share: {mean_share:.2f}%"
        )

        ax.set_xlabel("Azimuth bin")
        ax.set_ylabel("Input row bin")

        # Mark the previously investigated row band.
        ax.axhline(19.5, color="cyan",
                   linestyle="--", linewidth=0.8)
        ax.axhline(34.5, color="cyan",
                   linestyle="--", linewidth=0.8)

fig.colorbar(
    im,
    ax=axes[:2, :].ravel().tolist(),
    shrink=0.8,
    label="Mean normalized |IG| (% per input bin)"
)

# Pairwise HIGH minus LOW differences.
pair_numbers = np.arange(1, n + 1)

delta_channel = (
    shares[:n, 0] - shares[n:, 0]
)

delta_band = (
    bands[:n] - bands[n:]
)

comparisons = [
    (
        axes[2, 0],
        delta_channel,
        "radar_d channel share"
    ),
    (
        axes[2, 1],
        delta_band,
        "Rows 20-34 share"
    )
]

for ax, values, label in comparisons:
    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    ax.plot(
        pair_numbers,
        values,
        marker="o",
        linewidth=1.5
    )

    ax.set_title(
        f"{label}\n"
        f"Mean HIGH - LOW: {values.mean():+.2f} pp"
    )

    ax.set_xlabel("Matched pair number")
    ax.set_ylabel(
        "HIGH - LOW (percentage points)"
    )

    ax.set_xticks(pair_numbers)
    ax.grid(alpha=0.2)

fig.suptitle(
    "Radarize Phase II — Integrated Gradients\n"
    "12 velocity-matched pairs | vx | "
    "Zero baseline | 256 steps",
    fontsize=15
)

fig.savefig(target, dpi=170)
plt.close(fig)

print("=== GROUP COMPARISON ===")
print("High-error frames:", n)
print("Low-error frames:", n)

print("\nMean 2D error, HIGH:",
      round(float(errors[:n].mean()), 6))

print("Mean 2D error, LOW:",
      round(float(errors[n:].mean()), 6))

print("\n=== PAIRED DIFFERENCES ===")

print(
    "Mean radar_d share difference (pp):",
    round(float(delta_channel.mean()), 4)
)

print(
    "Median radar_d share difference (pp):",
    round(float(np.median(delta_channel)), 4)
)

print(
    "Mean row-band share difference (pp):",
    round(float(delta_band.mean()), 4)
)

print(
    "Pairs with higher radar_d share in HIGH:",
    int(np.count_nonzero(delta_channel > 0)),
    "of", n
)

print(
    "Pairs with higher row-band share in HIGH:",
    int(np.count_nonzero(delta_band > 0)),
    "of", n
)

print("\nMaximum completeness residual:",
      round(float(residuals.max()), 3), "%")

print("Saved:", target)
print("Visualization completed.")
print("Note: Comparisons are descriptive, not causal.")
