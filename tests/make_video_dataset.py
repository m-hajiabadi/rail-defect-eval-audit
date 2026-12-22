"""Synthetic dataset with the structure found in the real one: a few videos of dense,
consecutive frames (a camera sliding along a textured strip), labelled in runs; one class is
a single 40-frame clip, one a single 8-frame clip, one has two clips in two videos.

    python tests/make_video_dataset.py /tmp/synth_dense
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

SHIFT, CROP = 8, 400          # pixels the camera moves per frame; crop width (no overlap after 50 frames)
# (video, class, n_frames) runs in recording order; the gaps between runs are random (3-80 frames)
RUNS = []
rng0 = np.random.default_rng(1)
for v in range(7):
    for _ in range(9):
        RUNS.append((v, "Flakings" if rng0.random() < 0.6 else "Squats", int(rng0.integers(5, 25))))
    if v in (1, 2, 4, 5, 6):
        RUNS.append((v, "Spallings", int(rng0.integers(8, 20))))
    if v in (0, 3, 5):
        RUNS.append((v, "Shellings", int(rng0.integers(6, 15))))
RUNS += [(6, "Cracks", 40), (3, "Grooves", 8), (1, "Joints", 7), (4, "Joints", 4)]


def main(out):
    root = Path(out) / "Railway Track Surface Faults Dataset"
    rng = np.random.default_rng(0)
    truth = []
    for v in range(7):
        runs = [r for r in RUNS if r[0] == v]
        order = rng.permutation(len(runs))
        frame, plan = 10000, []
        for k in order:
            _, c, n = runs[k]
            plan.append((c, frame, n))
            frame += n + int(rng.integers(3, 80))
        W = (frame - 10000) * SHIFT + CROP + 10
        tex = gaussian_filter(rng.normal(size=(240, W)), 1.2) + 0.6 * gaussian_filter(rng.normal(size=(240, W)), 6)
        for _ in range(W // 15):  # dark blobs = "defects" and ballast
            cy, cx, r = rng.integers(0, 240), rng.integers(0, W), rng.integers(3, 14)
            yy, xx = np.ogrid[-cy:240 - cy, -cx:W - cx]
            tex[(yy * yy + xx * xx) <= r * r] -= 2.5
        tex = (tex - tex.min()) / (tex.max() - tex.min())
        for c, f0, n in plan:
            (root / c).mkdir(parents=True, exist_ok=True)
            for f in range(f0, f0 + n):
                x0 = (f - 10000) * SHIFT
                crop = np.clip(tex[:, x0: x0 + CROP] + rng.normal(0, 0.02, (240, CROP)), 0, 1)
                rgb = (np.stack([crop, crop * 0.95, crop * 0.9], -1) * 255).astype(np.uint8)
                name = f"{v}.MOV_2020122811415{v}_{f}.JPEG"
                Image.fromarray(rgb).resize((320, 192)).save(root / c / name, quality=90)
                truth.append(f"{c}/{name},{v},{f}")
    (Path(out) / "truth.csv").write_text("relpath,video,frame\n" + "\n".join(truth) + "\n")
    print("synthetic dense-video dataset at", root, "-", len(truth), "images")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/synth_dense")
