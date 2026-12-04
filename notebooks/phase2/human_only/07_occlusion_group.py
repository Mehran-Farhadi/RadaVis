import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")
from run_translation_inference import load_model

folder = Path("results/phase2/human_only")
output_path = folder / "09_occlusion_group_attributions.npz"

if output_path.exists():
    raise FileExistsError(output_path)

device = torch.device("cuda")
model = load_model(
    "models/main_0/transnet18.pth",
    device
).eval()

# Use exactly the same 24 frames as group IG.
with np.load(
    folder / "03_ig_group_attributions.npz",
    allow_pickle=False
) as d:
    frames = d["frames"].copy()
    high_idx = d["high_idx"].copy()
    low_idx = d["low_idx"].copy()
    errors = d["errors"].copy()

assert len(frames) == 24
assert np.array_equal(frames[:12], high_idx)
assert np.array_equal(frames[12:], low_idx)

# Reuse the same occlusion-window configuration.
with np.load(
    folder / "05_occlusion_pilot.npz",
    allow_pickle=False
) as d:
    rows = d["row_starts"].astype(int)
    cols = d["col_starts"].astype(int)
    patch_h, patch_w = d["patch_size"].astype(int)

patches = [
    (ch, int(r), int(c))
    for ch in range(2)
    for r in rows
    for c in cols
]

assert len(patches) == 240

with np.load(
    "data/processed/bot_beckman_5thfloor_1.npz",
    allow_pickle=False
) as d:
    inputs = np.concatenate([
        d["radar_d"][frames],
        d["radar_de"][frames]
    ], axis=1).astype(np.float32)

with np.load(
    "results/phase1/main_0/"
    "bot_beckman_5thfloor_1_predictions.npz",
    allow_pickle=False
) as d:
    reference_vx = d["flow_pred_xs"][frames].copy()

assert inputs.shape == (24, 2, 60, 181)
assert np.isfinite(inputs).all()

all_deltas = []
all_shares = []
all_prediction_differences = []

batch_size = 16

print("=== GROUP OCCLUSION ===", flush=True)
print("Device:", device, flush=True)
print("Frames:", len(frames), flush=True)
print("Windows per frame:", len(patches), flush=True)

for i, frame in enumerate(frames):
    x = torch.from_numpy(
        inputs[i:i+1]
    ).to(device)

    with torch.inference_mode():
        original_vx = model(x)[0, 0].item()

    pred_difference = abs(
        original_vx - float(reference_vx[i])
    )

    if pred_difference > 1e-4:
        raise RuntimeError(
            f"Prediction mismatch at frame {frame}: "
            f"{pred_difference}"
        )

    delta_flat = np.empty(
        len(patches), dtype=np.float32
    )

    with torch.inference_mode():
        for start in range(0, len(patches), batch_size):
            stop = min(start + batch_size, len(patches))
            selected = patches[start:stop]

            batch = x.expand(
                len(selected), -1, -1, -1
            ).clone()

            for j, (ch, r, c) in enumerate(selected):
                batch[
                    j,
                    ch,
                    r:r + patch_h,
                    c:c + patch_w
                ] = 0.0

            changed_vx = (
                model(batch)[:, 0].cpu().numpy()
            )

            delta_flat[start:stop] = (
                original_vx - changed_vx
            )

    delta = delta_flat.reshape(
        2, len(rows), len(cols)
    )

    if not np.isfinite(delta).all():
        raise RuntimeError(
            f"Non-finite occlusion result: {frame}"
        )

    magnitude = np.abs(delta).sum(axis=(1, 2))

    if magnitude.sum() <= 0:
        raise RuntimeError(
            f"Zero occlusion sensitivity: {frame}"
        )

    shares = 100 * magnitude / magnitude.sum()

    all_deltas.append(delta)
    all_shares.append(shares)
    all_prediction_differences.append(pred_difference)

    group = "HIGH" if i < 12 else "LOW"

    print(
        f"{i+1:02d}/24 | {group} | "
        f"Frame {frame:4d} | "
        f"radar_d={shares[0]:5.2f}% | "
        f"max_change={np.abs(delta).max():.5f} m/s",
        flush=True
    )

all_deltas = np.stack(all_deltas)
all_shares = np.stack(all_shares)

np.savez_compressed(
    output_path,
    frames=frames,
    high_idx=high_idx,
    low_idx=low_idx,
    occlusion_deltas=all_deltas,
    channel_shares=all_shares,
    errors=errors,
    row_starts=rows,
    col_starts=cols,
    patch_size=np.array([patch_h, patch_w]),
    prediction_differences=np.array(
        all_prediction_differences
    )
)

print("\n=== GROUP SUMMARY ===")

for name, section in [
    ("HIGH", slice(0, 12)),
    ("LOW", slice(12, 24))
]:
    print("\n" + name)
    print(
        "Mean radar_d share (%):",
        round(float(all_shares[section, 0].mean()), 3)
    )
    print(
        "Mean radar_de share (%):",
        round(float(all_shares[section, 1].mean()), 3)
    )
    print(
        "Mean 2D error (m/s):",
        round(float(errors[section].mean()), 6)
    )

print("\nAll occlusion values finite:",
      bool(np.isfinite(all_deltas).all()))

print("Maximum model/reference difference:",
      max(all_prediction_differences))

print("Saved:", output_path)
print("Group occlusion completed.")
