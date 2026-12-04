import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
from run_translation_inference import load_model

device = torch.device("cuda")
model = load_model("models/main_0/transnet18.pth", device)
model.eval()

frames = [656, 1050]
steps = 256
output_dir = Path("results/phase2/human_only")
output_dir.mkdir(parents=True, exist_ok=True)

with np.load(
    "data/processed/bot_beckman_5thfloor_1.npz",
    allow_pickle=False
) as data:
    inputs = np.stack([
        np.concatenate([
            data["radar_d"][f:f+1],
            data["radar_de"][f:f+1]
        ], axis=1)[0]
        for f in frames
    ])

with np.load(
    "results/phase1/main_0/bot_beckman_5thfloor_1_predictions.npz",
    allow_pickle=False
) as pred:
    errors = [
        float(np.hypot(
            pred["flow_pred_xs"][f] - pred["flow_gt_xs"][f],
            pred["flow_pred_ys"][f] - pred["flow_gt_ys"][f]
        ))
        for f in frames
    ]

ig_maps = []
residuals = []

for i, frame in enumerate(frames):
    x = torch.from_numpy(inputs[i:i+1]).float().to(device)
    baseline = torch.zeros_like(x)

    with torch.no_grad():
        delta = (model(x)[0, 0] - model(baseline)[0, 0]).item()

    gradient_sum = torch.zeros_like(x)

    for start in range(0, steps + 1, 16):
        end = min(start + 16, steps + 1)
        idx = torch.arange(start, end, device=device)

        alpha = (idx.float() / steps).view(-1, 1, 1, 1)

        z = (baseline + alpha * (x - baseline)).detach()
        z.requires_grad_(True)

        y = model(z)[:, 0].sum()
        gradients = torch.autograd.grad(y, z)[0]

        if not torch.isfinite(gradients).all():
            raise RuntimeError(f"Invalid gradient at frame {frame}")

        weights = torch.where(
            (idx == 0) | (idx == steps),
            0.5,
            1.0
        ).view(-1, 1, 1, 1)

        gradient_sum += (
            gradients.detach() * weights
        ).sum(dim=0, keepdim=True)

    ig = (x - baseline) * gradient_sum / steps
    attribution = ig.detach().cpu().numpy()[0]

    residual = abs(float(ig.sum().item()) - delta)
    relative = residual / max(abs(delta), 1e-12) * 100

    ig_maps.append(attribution)
    residuals.append(relative)

    print(
        f"Frame {frame}: error={errors[i]:.6f} m/s, "
        f"IG completeness residual={relative:.3f}%"
    )

ig_maps = np.stack(ig_maps)

# One shared signed color scale for all IG panels.
limit = float(np.quantile(np.abs(ig_maps), 0.995))
limit = max(limit, 1e-12)

# Raw input scales are consistent across frames,
# but separate between the two input channels.
raw_scales = []
for ch in range(2):
    values = inputs[:, ch]
    raw_scales.append((
        float(np.min(values)),
        float(np.max(values))
    ))

fig, axes = plt.subplots(
    2, 4,
    figsize=(17, 7),
    constrained_layout=True
)

column_titles = [
    "radar_d input",
    "radar_d Integrated Gradients",
    "radar_de input",
    "radar_de Integrated Gradients"
]

mappables = {}

for row, frame in enumerate(frames):
    for ch in range(2):
        input_col = ch * 2
        ig_col = input_col + 1

        vmin, vmax = raw_scales[ch]

        raw_im = axes[row, input_col].imshow(
            inputs[row, ch],
            origin="lower",
            aspect="auto",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax
        )

        ig_im = axes[row, ig_col].imshow(
            ig_maps[row, ch],
            origin="lower",
            aspect="auto",
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit
        )

        mappables[input_col] = raw_im
        mappables[ig_col] = ig_im

    for col in range(4):
        ax = axes[row, col]
        ax.set_xlabel("Azimuth bin")
        ax.set_ylabel("Input row bin")

        if row == 0:
            ax.set_title(column_titles[col])

    axes[row, 0].text(
        0.02, 0.97,
        f"Frame {frame}\nError: {errors[row]:.4f} m/s",
        transform=axes[row, 0].transAxes,
        va="top",
        color="white",
        bbox=dict(facecolor="black", alpha=0.65)
    )

for col in range(4):
    label = (
        "Input value (a.u.)"
        if col % 2 == 0
        else "Signed IG attribution to vx (m/s)"
    )
    fig.colorbar(
        mappables[col],
        ax=axes[:, col],
        shrink=0.75,
        label=label
    )

fig.suptitle(
    "Radarize Phase II — Integrated Gradients for vx\n"
    "Zero baseline | 256 steps | Shared IG color scale",
    fontsize=15
)

png_path = output_dir / "01_ig_matched_frames.png"
npz_path = output_dir / "01_ig_matched_frames.npz"

fig.savefig(png_path, dpi=160)
plt.close(fig)

np.savez_compressed(
    npz_path,
    frames=np.array(frames),
    inputs=inputs,
    integrated_gradients=ig_maps,
    errors=np.array(errors),
    relative_residual_percent=np.array(residuals)
)

print("\nSaved:", png_path)
print("Saved:", npz_path)
print("All IG values finite:", bool(np.isfinite(ig_maps).all()))
print("Integrated Gradients visualization completed.")
