"""Create a small synthetic dataset with the same layout as the real one:
<root>/Railway Track Surface Faults Dataset/<Class>/<frame_xxxx>.jpg
Images come in 'video sequences' of overlapping crops (near-duplicates),
so the audit's duplicate detection and group-aware splitting can be tested."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

COUNTS = {"Cracks": 40, "Flakings": 300, "Grooves": 8, "Joints": 11, "Shellings": 60, "Spallings": 80, "Squats": 200}


def texture(rng, cls_id, h=400, w=1200):
    base = rng.normal(0.5, 0.08, (h, w))
    yy, xx = np.mgrid[0:h, 0:w]
    freq = 0.01 + 0.004 * cls_id
    base += 0.15 * np.sin(xx * freq + rng.uniform(0, 6)) * np.cos(yy * freq * 0.5)
    for _ in range(rng.integers(3, 8)):  # "defects"
        cy, cx = rng.integers(0, h), rng.integers(0, w)
        r = rng.integers(10, 40)
        base[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] -= 0.25 + 0.03 * cls_id
    img = np.clip(base, 0, 1)
    rgb = np.stack([img, img * 0.95, img * 0.9], -1)
    return (rgb * 255).astype(np.uint8)


def main(out_root):
    root = Path(out_root) / "Railway Track Surface Faults Dataset"
    rng = np.random.default_rng(0)
    truth = []
    seq_id = 0
    for ci, (c, n) in enumerate(COUNTS.items()):
        d = root / c
        d.mkdir(parents=True, exist_ok=True)
        k = 0
        while k < n:
            seq_len = int(rng.integers(1, 6))
            tex = texture(rng, ci)
            seq_id += 1
            for s in range(seq_len):
                if k >= n:
                    break
                x0 = 60 * s + int(rng.integers(0, 5))  # overlapping consecutive frames
                crop = tex[:, x0: x0 + 400]
                Image.fromarray(crop).resize((320, 320)).save(d / f"frame_{k:04d}.jpg", quality=90)
                truth.append(f"{c}/frame_{k:04d}.jpg,{seq_id}")
                k += 1
    (Path(out_root) / "truth.csv").write_text("relpath,seq\n" + "\n".join(truth) + "\n")
    print("synthetic dataset at", root)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/synth")
