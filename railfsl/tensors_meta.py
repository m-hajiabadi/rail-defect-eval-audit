"""Torch-free metadata shared by tensors.py and aggregate.py."""

CORRUPTIONS = {
    # name: (parameter name, five severities)  -- severities increase left -> right
    "gaussian_noise": ("sigma", [0.02, 0.04, 0.08, 0.12, 0.18]),
    "gaussian_blur": ("sigma_px", [0.5, 1.0, 1.5, 2.5, 4.0]),
    "motion_blur_h": ("length_px", [3, 7, 11, 17, 25]),
    "motion_blur_v": ("length_px", [3, 7, 11, 17, 25]),
    "jpeg": ("quality", [70, 50, 30, 15, 8]),
    "low_resolution": ("pixels", [112, 80, 56, 40, 28]),
    "darkness": ("gain", [0.8, 0.6, 0.45, 0.3, 0.2]),
    "low_contrast": ("factor", [0.75, 0.5, 0.35, 0.25, 0.15]),
    "glare": ("amplitude", [0.2, 0.4, 0.6, 0.8, 1.0]),
}

CORRUPTIONS_META = {k: {"param": v[0], "values": v[1]} for k, v in CORRUPTIONS.items()}
