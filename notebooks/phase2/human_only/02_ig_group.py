import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")
from run_translation_inference import load_model

device = torch.device("cuda")
steps = 256
batch_steps = 16

model = load_model(
    "models/main_0/transnet18.pth",
    device
).eval()

for parameter in model.parameters():
    parameter.requires_grad_(False)

out_dir = Path("results/phase2/human_only")
out_path = out_dir / "03_ig_group_attributions.npz"

if out_path.exists():
    raise FileExistsError(
        f"Output already exists: {out_path}"
    )

with np.load(
    out_dir / "02_matched_pairs.npz",
    allow_pickle=False
) as d:
    high_idx = d["high_idx"].astype(int)
    low_idx = d["low_idx"].astype(int)

assert len(high_idx) == len(low_idx) == 12

# First 12 frames: high-error
# Next 12 frames: matched low-error
frames = np.concatenate([high_idx, low_idx])

with np.load(
    "data/processed/bot_beckman_5thfloor_1.npz",
    allow_pickle=False
) as d:
    x_np = np.concatenate([
        d["radar_d"][frames],
        d["radar_de"][frames]
    ], axis=1).astype(np.float32)

with np.load(
    "results/phase1/main_0/"
    "bot_beckman_5thfloor_1_predictions.npz",
    allow_pickle=False
) as d:
    predictions = np.column_stack([
        d["flow_pred_xs"],
        d["flow_pred_ys"]
    ])
    ground_truth = np.column_stack([
        d["flow_gt_xs"],
        d["flow_gt_ys"]
    ])

errors = np.linalg.norm(
    predictions[frames] - ground_truth[frames],
    axis=1
)

all_ig = []
channel_shares = []
band_shares = []
residuals = []
prediction_differences = []

print("Device:", device)
print("Selected frames:", len(frames))
print("IG steps:", steps, flush=True)

for i, frame in enumerate(frames):

    x = torch.from_numpy(
        x_np[i:i+1]
    ).to(device)

    baseline = torch.zeros_like(x)

    with torch.no_grad():
        actual_vx = model(x)[0, 0].item()
        baseline_vx = model(baseline)[0, 0].item()

    delta = actual_vx - baseline_vx

    prediction_difference = abs(
        actual_vx - float(predictions[frame, 0])
    )

    gradient_sum = torch.zeros_like(x)

    for start in range(0, steps + 1, batch_steps):
        end = min(start + batch_steps, steps + 1)

        indices = torch.arange(
            start, end, device=device
        )

        alpha = (
            indices.float() / steps
        ).view(-1, 1, 1, 1)

        z = (
            baseline + alpha * (x - baseline)
        ).detach().requires_grad_(True)

        output = model(z)[:, 0].sum()

        gradients = torch.autograd.grad(
            output, z
        )[0]

        if not torch.isfinite(gradients).all():
            raise RuntimeError(
                f"Invalid gradient at frame {frame}"
            )

        weights = torch.where(
            (indices == 0) | (indices == steps),
            0.5,
            1.0
        ).view(-1, 1, 1, 1)

        gradient_sum += (
            gradients.detach() * weights
        ).sum(dim=0, keepdim=True)

    ig = (x - baseline) * gradient_sum / steps

    if not torch.isfinite(ig).all():
        raise RuntimeError(
            f"Invalid IG at frame {frame}"
        )

    ig_np = ig.detach().cpu().numpy()[0]

    magnitude = np.abs(ig_np)
    total = magnitude.sum()

    if total <= 0:
        raise RuntimeError(
            f"Zero attribution at frame {frame}"
        )

    channel_share = (
        100 * magnitude.sum(axis=(1, 2)) / total
    )

    band_share = (
        100 * magnitude[:, 20:35, :].sum() / total
    )

    residual_absolute = abs(
        ig.sum().item() - delta
    )

    residual_relative = (
        100 * residual_absolute /
        max(abs(delta), 1e-12)
    )

    all_ig.append(ig_np)
    channel_shares.append(channel_share)
    band_shares.append(band_share)
    residuals.append(residual_relative)
    prediction_differences.append(prediction_difference)

    group = "HIGH" if i < 12 else "LOW"

    print(
        f"{i+1:02d}/24 | "
        f"{group} | Frame {frame:4d} | "
        f"radar_d={channel_share[0]:5.1f}% | "
        f"IG residual={residual_relative:.3f}%",
        flush=True
    )

all_ig = np.stack(all_ig)
channel_shares = np.stack(channel_shares)
band_shares = np.asarray(band_shares)
residuals = np.asarray(residuals)
prediction_differences = np.asarray(
    prediction_differences
)

np.savez_compressed(
    out_path,
    frames=frames,
    high_idx=high_idx,
    low_idx=low_idx,
    ig_maps=all_ig,
    channel_shares=channel_shares,
    band_shares=band_shares,
    errors=errors,
    residual_percent=residuals,
    prediction_difference=prediction_differences,
    steps=np.array(steps)
)

print("\n=== GROUP SUMMARY ===")

for group, selector in [
    ("HIGH", slice(0, 12)),
    ("LOW", slice(12, 24))
]:
    print(f"\n{group}")
    print(
        "Mean radar_d share (%):",
        round(
            float(channel_shares[selector, 0].mean()), 2
        )
    )
    print(
        "Mean rows 20-34 share (%):",
        round(float(band_shares[selector].mean()), 2)
    )
    print(
        "Median IG residual (%):",
        round(float(np.median(residuals[selector])), 3)
    )

print("\nMaximum IG residual (%):",
      round(float(residuals.max()), 3))

print("Maximum prediction difference (m/s):",
      float(prediction_differences.max()))

print("Frames with IG residual <= 1%:",
      int(np.count_nonzero(residuals <= 1.0)),
      "of", len(frames))

print("All IG values finite:",
      bool(np.isfinite(all_ig).all()))

print("\nSaved:", out_path)
print("Group IG computation completed.")
