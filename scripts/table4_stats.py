"""Table 4: image statistics per recording (Flakings and Squats, up to 40 frames per video and class).
Edit DATA_ROOT, then run. Writes table4_stats.csv."""
import random, re
from pathlib import Path
import numpy as np
from PIL import Image

DATA_ROOT = Path("/Users/mortezahajiabadi/Documents/Morteza/Other_Papers/Rail/dataset/Railway Track Surface Faults Dataset")
N, SEED = 40, 0

rng = random.Random(SEED)
cells = {}
for cls in ("Flakings", "Squats"):
    for p in sorted((DATA_ROOT / cls).iterdir()):
        m = re.match(r"(\d+\.MOV)_", p.name)
        if m:
            cells.setdefault((m.group(1), cls), []).append(p)
assert cells, "No images found: check DATA_ROOT"

stats = {}
for (video, cls), files in sorted(cells.items()):
    pick = rng.sample(files, min(N, len(files)))
    print(f"{video} {cls}: {len(pick)} of {len(files)} frames")
    for p in pick:
        with Image.open(p) as im:
            g = np.asarray(im.convert("L").resize((320, 180), Image.BILINEAR), dtype=np.float64) / 255
        gy, gx = np.gradient(g)
        stats.setdefault(video, []).append((g.mean(), g.std(), np.hypot(gx, gy).mean()))

lines = ["video,n,brightness_mean,brightness_sd,contrast_mean,contrast_sd,sharpness_mean,sharpness_sd"]
for video, v in sorted(stats.items()):
    a = np.array(v)
    vals = [f"{x:.3f}" for pair in zip(a.mean(0), a.std(0, ddof=1)) for x in pair]
    lines.append(",".join([video, str(len(a))] + vals))
print("\n".join(lines))
Path("table4_stats.csv").write_text("\n".join(lines) + "\n")
