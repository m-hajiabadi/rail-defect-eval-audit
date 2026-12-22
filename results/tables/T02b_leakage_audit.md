**How much each split protocol leaks (audit)**

| Protocol | Test images with a near-duplicate in train/val | Test images with a same-video frame ≤10 frames away in train/val | Test images with a same-video frame ≤12 frames away in train/val | Test images with a same-video frame ≤30 frames away in train/val | Test images with a same-video frame ≤100 frames away in train/val | Median nearest pHash distance (test→train) |
|---|---|---|---|---|---|---|
| group | 0.000 | 0.000 | 0.000 | 0.199 | 0.692 | 10.400 |
| random | 0.998 | 0.998 | 0.998 | 0.998 | 0.999 | 10.000 |
| video | 0.000 | 0.000 | 0.000 | 0.000 | 0.009 | 11.667 |
