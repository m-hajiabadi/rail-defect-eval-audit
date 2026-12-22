"""Generate notebooks/Rail_FSL_Resubmission.ipynb (run from the project root)."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md("""
# Rail surface defects — experiments for the resubmission

Run the cells **in order**. Every experiment cell is resumable: if Colab disconnects, reconnect, run cells 1–3
again (setup) and then re-run the cell that was interrupted. Finished runs are skipped.

Results are written to Google Drive (`RAIL_WORK`), so nothing is lost between sessions.

| Step | Cell | T4 time |
|---|---|---|
| Setup | 1–3 | 3 min |
| Smoke test | 4 | 15 min |
| Audit + leakage-free splits | 5 | 5–10 min |
| λ/τ tuning (validation) | 6 | 2.5–3 h |
| Supervised baselines | 7 | 3.5–4 h |
| Proposed method, 7 classes | 8 | 1.5–2 h |
| Generalized few-shot | 9 | 2–2.5 h |
| Leakage experiment | 10 | 1.5 h |
| YOLO-cls | 11 | 1.5 h |
| Ablations | 12 | 3.5–4 h |
| Imbalance | 13 | 45 min |
| Optional plans | 14 | 1–5 h |
| XAI, embedding, efficiency | 15 | 25 min |
| Tables, figures, bundle | 16 | 1 min |

Use an **L4 or A100** runtime if you have Colab Pro: it is 2–4× faster.
""")

md("## 1. GPU and Google Drive")
code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive
drive.mount('/content/drive')
""")

md("## 2. Paths and code")
code("""
import os, zipfile, pathlib, subprocess
BASE = '/content/drive/MyDrive/Paper_Rail'                 # change if you like
os.environ['RAIL_WORK']  = f'{BASE}/rail_fsl_work'          # all results (persistent)
os.environ['RAIL_DATA']  = '/content/data/Railway Track Surface Faults Dataset'
os.environ['RAIL_CACHE'] = '/content/rail_cache'            # fast local cache, rebuilt each session
CODE_ZIP = f'{BASE}/railfsl_code.zip'                       # upload railfsl_code.zip here
W = os.environ['RAIL_WORK']
from IPython.display import Image, display, Markdown
import pandas as pd, json

if not os.path.exists(CODE_ZIP):
    from google.colab import files
    print('railfsl_code.zip not found on Drive - please upload it now')
    up = files.upload()
    CODE_ZIP = '/content/' + list(up.keys())[0]
with zipfile.ZipFile(CODE_ZIP) as z:
    z.extractall('/content/railfsl_code')
os.chdir('/content/railfsl_code')
!pip -q install ultralytics
!python -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'cuda', torch.cuda.is_available())"
""")

md("## 3. Dataset (Arain et al., *Data in Brief* 2024)")
code("""
if not os.path.exists(os.environ['RAIL_DATA']):
    !wget -q https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/8hxtgyyxrw-2.zip -O /content/rail.zip
    !mkdir -p /content/data && unzip -qq /content/rail.zip -d /content/data
!ls "$RAIL_DATA"
""")

md("""
## 4. Smoke test (≈15 min)
Runs every code path on a tiny budget in `rail_fsl_work/_smoke`. **All steps must say `OK`.**
If one says `ERROR`, copy the traceback and send it before continuing.
""")
code("!python -m railfsl smoke")

md("""
## 5. Audit: near-duplicate groups and leakage-free splits
After it finishes, look at the figures shown below. Check that `largest_groups.png` really shows overlapping frames
of the same rail location. If clearly different frames are grouped, re-run with a higher threshold, for example
`!python -m railfsl audit --pc_thr 0.3`.
""")
code("""
!python -m railfsl audit
display(pd.read_csv(f'{W}/audit/dataset_table.csv'))
meta = json.load(open(f'{W}/audit/audit_meta.json'))
print(json.dumps({k: meta[k] for k in ['overlap_threshold', 'edges_by_source', 'sequence_test', 'n_groups',
                                       'label_conflict_groups', 'image_size_summary']}, indent=1))
print('Leakage (share of test images with a near-duplicate in train):',
      {p: round(v['mean']['test_with_groupmate_in_train'], 3) for p, v in meta['leakage'].items()})
for f in ['class_distribution.png', 'overlap_scores.png', 'largest_groups.png', 'samples_per_class.png']:
    p = f'{W}/audit/figures/{f}'
    if os.path.exists(p): display(Image(p, width=800))
""")

md("""
## 6. Choose the SupCon weight λ and temperature τ on validation data
7 configurations × folds 0–2. Then `select` writes `chosen_hparams.json`, which all later plans use.
""")
code("""
!python -m railfsl plan tune
!python -m railfsl select
""")

md("## 7. Supervised baselines (VGG-19, ResNet-50, DenseNet-121, EfficientNet-B4, MobileNetV3, ConvNeXt-T, Swin-T)")
code("!python -m railfsl plan sup_main")

md("## 8. Proposed method and plain ProtoNet on all 7 classes")
code("!python -m railfsl plan proto_full")

md("## 9. Generalized few-shot on the rare classes (Cracks, Grooves, Joints) + all few-shot baselines")
code("!python -m railfsl plan gfsl")

md("## 10. Leakage experiment: original random split vs group-aware split")
code("!python -m railfsl plan leakage")

md("## 11. YOLO classification baselines (YOLOv8s-cls, YOLO11s-cls)")
code("!python -m railfsl plan yolo")

md("## 12. Ablation study (folds 0–2)")
code("!python -m railfsl plan ablation")

md("## 13. Class-imbalance strategies for the CE baseline")
code("!python -m railfsl plan imbalance")

md("## 14. Optional: label efficiency, extra ablations, ViT-B/16 and LR-Net")
code("""
# uncomment what you want to run
# !python -m railfsl plan labeleff
# !python -m railfsl plan ablation_extra
# !python -m railfsl plan sup_extra
""")

md("## 15. Explainability verification, embedding analysis, efficiency")
code("""
!python -m railfsl xai
!python -m railfsl embed
!python -m railfsl efficiency
""")

md("## 16. Tables, figures and the bundle to send back")
code("""
!python -m railfsl aggregate
!python -m railfsl status
display(Markdown(open(f"{W}/paper/RESULTS_SUMMARY.md").read()[:20000]))
from google.colab import files
files.download(f'{W}/paper_bundle.zip')
""")

md("""
### Progress at any time
""")
code("!python -m railfsl status")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                    "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path("notebooks/Rail_FSL_Resubmission.ipynb")
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
