"""railfsl: leakage-aware few-shot / contrastive evaluation suite for the
Railway Track Surface Faults dataset (Arain et al., Data in Brief 2024).

Entry point:  python -m railfsl <command> [options]
Run `python -m railfsl --help` for the list of commands.
"""

__version__ = "1.2.3"  # 1.2.3: xai_extra (LayerCAM, Score-CAM, GradientSHAP with the same verification); 1.2.2: smoke always starts clean, archive restore wins in run mode; 1.2.1: camera-motion floor for the gap, robust video names, rare-class clips; 1.2: data-driven video grouping, train-only single-location classes, auto novel classes, leave-one-video-out
