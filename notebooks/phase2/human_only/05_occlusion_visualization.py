from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path("results/phase2/human_only")
source = folder / "05_occlusion_pilot.npz"
target = folder / "06_occlusion_pilot.png"

if target.exists():
    raise FileExistsError(target)

with np.load(source, allow_pickle=False) as d:
    frames = d["frames"].copy()
    delta = d["occlusion_deltas"].copy()
    row_starts = d["row_starts"].copy()
    col_starts = d["col_starts"].copy()

assert len(frames) == 2
assert delta.shape == (
    2, 2, len(row_starts), len(col_starts)
)
assert np.isfinite(delta).all()

with np.load(
    "data/processed/bot_beckman_5thfloor_1.npz",
    allow_pickle=False
) as d:
    inputs = np.concatenate([
        d["radar_d"][frames],
        d["radar_de"][frames]
    ], axis=1)

with np.load(
    "results/phase1/main_0/"
    "bot_beckman_5thfloor_1_predictions.npz",
    allow_pickle=False
) as d:
    errors = np.hypot(
        d["flow_pred_xs"][frames] - d["flow_gt_xs"][frames],
        d["flow_pred_ys"][frames] - d["flow_gt_ys"][frames]
    )

# Physical positions of occlusion-window boundaries
row_edges = np.r_[row_starts, 60]
col_edges = np.r_[col_starts, 181]

# Shared signed scale for all four occlusion panels
limit = float(np.max(np.abs(delta)))
limit = max(limit, 1e-12)

raw_limits = []
for ch in range(2):
    values = inputs[:, ch]
    raw_limits.append((
        float(values.min()),
        float(values.max())
    ))

fig, axes = plt.subplots(
    2, 4,
    figsize=(17, 7.5),
    constrained_layout=True
)

titles = [
    "radar_d input",
    "radar_d Occlusion",
    "radar_de input",
    "radar_de Occlusion"
]

mappables = {}

for row, frame in enumerate(frames):
    for ch in range(2):
        raw_col = 2 * ch
        occ_col = raw_col + 1

        vmin, vmax = raw_limits[ch]

        raw_im = axes[row, raw_col].imshow(
            inputs[row, ch],
            origin="lower",
            extent=(0, 181, 0, 60),
            aspect="auto",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax
        )

        occ_im = axes[row, occ_col].pcolormesh(
            col_edges,
            row_edges,
            delta[row, ch],
            shading="flat",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit
        )

        mappables[raw_col] = raw_im
        mappables[occ_col] = occ_im

    for col in range(4):
        ax = axes[row, col]

        ax.set_xlim(0, 181)
        ax.set_ylim(0, 60)
        ax.set_xlabel("Azimuth bin")
        ax.set_ylabel("Input row bin")

        if row == 0:
            ax.set_title(titles[col])

    group = "HIGH-error" if row == 0 else "LOW-error"

    axes[row, 0].text(
        0.02, 0.97,
        f"{group}\nFrame {frame}\n"
        f"2D error: {errors[row]:.4f} m/s",
        transform=axes[row, 0].transAxes,
        va="top",
        color="white",
        bbox=dict(
            facecolor="black",
            alpha=0.75
        )
    )

for col in range(4):
    label = (
        "Input value (a.u.)"
        if col % 2 == 0
        else "Original vx - Occluded vx (m/s)"
    )

    fig.colorbar(
        mappables[col],
        ax=axes[:, col],
        shrink=0.8,
        label=label
    )

fig.suptitle(
    "Radarize Phase II — Occlusion Sensitivity for vx\n"
    "Velocity-matched frames | Zero masking | "
    "6 x 16 input-bin windows | Shared signed scale",
    fontsize=15
)

fig.savefig(target, dpi=170)
plt.close(fig)

print("=== OCCLUSION VISUALIZATION ===")
print("Frames:", frames.tolist())
print("2D errors:", errors.tolist())
print("Occlusion shape:", delta.shape)
print("Maximum absolute vx change:", limit)
print("All values finite:", bool(np.isfinite(delta).all()))
print("Saved:", target)
print("Occlusion visualization completed.")
