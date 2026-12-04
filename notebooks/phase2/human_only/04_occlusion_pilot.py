import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")
from run_translation_inference import load_model

device = torch.device("cuda")
model = load_model(
    "models/main_0/transnet18.pth",
    device
).eval()

out_dir = Path("results/phase2/human_only")
out_path = out_dir / "05_occlusion_pilot.npz"

if out_path.exists():
    raise FileExistsError(out_path)

# Use one pair from the previously validated matching set.
with np.load(
    out_dir / "02_matched_pairs.npz",
    allow_pickle=False
) as d:
    high = d["high_idx"].copy()
    low = d["low_idx"].copy()

positions = np.where(high == 1050)[0]

if len(positions) != 1:
    raise RuntimeError("Frame 1050 not found in matching set")

pair_index = int(positions[0])
frames = [int(high[pair_index]), int(low[pair_index])]

print("Matched frames:", frames)

# Fixed-size occlusion windows, with slight overlap.
row_starts = list(range(0, 60, 6))
col_starts = list(range(0, 166, 15))

patch_h = 6
patch_w = 16
batch_size = 16

all_deltas = []

with np.load(
    "data/processed/bot_beckman_5thfloor_1.npz",
    allow_pickle=False
) as d:
    inputs = np.concatenate([
        d["radar_d"][frames],
        d["radar_de"][frames]
    ], axis=1).astype(np.float32)

for i, frame in enumerate(frames):
    x = torch.from_numpy(
        inputs[i:i+1]
    ).to(device)

    with torch.inference_mode():
        original_vx = model(x)[0, 0].item()

    variants = []
    patch_info = []

    for ch in range(2):
        for r, row in enumerate(row_starts):
            for c, col in enumerate(col_starts):

                modified = x.clone()

                modified[
                    0,
                    ch,
                    row:row + patch_h,
                    col:col + patch_w
                ] = 0.0

                variants.append(modified)
                patch_info.append((ch, r, c))

    results = []

    with torch.inference_mode():
        for start in range(0, len(variants), batch_size):
            batch = torch.cat(
                variants[start:start + batch_size],
                dim=0
            )

            predictions = model(batch)[:, 0]

            if not torch.isfinite(predictions).all():
                raise RuntimeError(
                    f"Invalid occlusion prediction: {frame}"
                )

            results.extend(
                predictions.cpu().numpy().tolist()
            )

    delta = np.zeros(
        (
            2,
            len(row_starts),
            len(col_starts)
        ),
        dtype=np.float32
    )

    for (ch, r, c), changed_vx in zip(
        patch_info, results
    ):
        delta[ch, r, c] = original_vx - changed_vx

    all_deltas.append(delta)

    importance = np.abs(delta).sum(axis=(1, 2))
    share = 100 * importance / importance.sum()

    print(f"\n=== Frame {frame} ===")
    print("Original vx:", round(original_vx, 6))
    print("Occlusion windows:", len(variants))
    print("All changes finite:",
          bool(np.isfinite(delta).all()))
    print("radar_d share:", round(float(share[0]), 2), "%")
    print("radar_de share:", round(float(share[1]), 2), "%")
    print("Maximum |vx change|:",
          round(float(np.abs(delta).max()), 6), "m/s")

all_deltas = np.stack(all_deltas)

np.savez_compressed(
    out_path,
    frames=np.array(frames),
    occlusion_deltas=all_deltas,
    row_starts=np.array(row_starts),
    col_starts=np.array(col_starts),
    patch_size=np.array([patch_h, patch_w])
)

print("\nSaved:", out_path)
print("Occlusion pilot completed.")
