"""Generate notebooks/Rail_FSL_Kaggle.ipynb (run from the project root)."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {"trusted": True}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md("""
# Rail surface defects — resubmission experiments on Kaggle

**Notebook settings (right panel):** Accelerator **GPU P100** (or **GPU T4 x2**, which runs two plans at once and
finishes about twice as fast for the same quota) · Internet **On** · Persistence: not needed.

**Inputs (+ Add Input):** your rail-image dataset (the 7 class folders) and the code (`railfsl_code.zip`, uploaded
as a Kaggle dataset; Kaggle unzips it). The cells below find both automatically.

**Workflow**

1. *Interactive session:* keep `MODE = "smoke"`, run all cells (about 20 min). Every smoke step must say `OK`.
2. Set `MODE = "run"`, then **Save Version → Save & Run All (Commit)**. It runs up to 11 h unattended and stops
   cleanly before Kaggle's 12-h limit.
3. When the version finishes: **+ Add Input → Notebooks → Your Work → this notebook** (its output). Commit again.
   The notebook restores the earlier results and continues; finished runs are skipped. Before each new commit,
   make sure the input points at the **latest** version of this notebook's output.
4. Repeat until the log ends with `ALL PLANS COMPLETE` (about 2 sessions on a P100, 1–2 on T4 x2). Download
   `paper_bundle.zip` from the **Output** tab and send it back.
""")

code("""
MODE = "smoke"     # "smoke" first (interactive); then "run" + Save & Run All (Commit)
HOURS = 11.0       # compute budget of this session (Kaggle stops a session at 12 h)
GPUS = None        # None = every visible GPU (P100: 1; "GPU T4 x2": two plans in parallel)
OPTIONAL = False   # True = also run label efficiency, extra ablations, ViT-B/16 and LR-Net
""")

md("## 1. Find the dataset, the code and earlier results")
code("""
import os, glob, shutil, subprocess, sys, tarfile, zipfile, pathlib, json, time
T_START = time.time()
WANT = ["cracks", "flakings", "grooves", "joints", "shellings", "spallings", "squats"]

def find_data():
    for root, dirs, files in os.walk("/kaggle/input"):
        low = {d.lower(): d for d in dirs}
        if sum(w in low for w in WANT) >= 5:
            return root, low
        if root.count(os.sep) > 8:
            dirs[:] = []
    raise SystemExit("Rail dataset not found under /kaggle/input - add it with '+ Add Input'.")

def code_version(d):
    import re
    try:
        txt = (pathlib.Path(d) / "railfsl" / "__init__.py").read_text()
        return re.search(r'__version__\\s*=\\s*"([^"]+)"', txt).group(1)
    except Exception:
        return "1.0.0 or older"

def _vkey(v):
    return tuple(int(x) for x in v.split(".")) if v[0].isdigit() and v.replace(".", "").isdigit() else (0,)

def find_code():
    # every copy of the code among the inputs (unzipped folders and zips); the newest version wins
    cands = [pathlib.Path(h).parent.parent for h in glob.glob("/kaggle/input/**/railfsl/__main__.py", recursive=True)]
    for k, z in enumerate(glob.glob("/kaggle/input/**/railfsl_code*.zip", recursive=True)):
        d = pathlib.Path(f"/tmp/railfsl_unzip{k}")
        shutil.rmtree(d, ignore_errors=True)
        zipfile.ZipFile(z).extractall(d)
        cands.append(d)
    if not cands:
        raise SystemExit("railfsl code not found - upload railfsl_code.zip as a Kaggle dataset and add it.")
    cands.sort(key=lambda d: _vkey(code_version(d)))
    if len(cands) > 1:
        print("code copies found:", ", ".join(f"{d} (v{code_version(d)})" for d in cands), "-> using the newest")
    dst = pathlib.Path("/tmp/railfsl_code")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(cands[-1], dst)
    return dst

DATA, low = find_data()
CODE = find_code()
WORK = pathlib.Path("/kaggle/working/rail_fsl_work")
os.environ["RAIL_DATA"] = DATA
os.environ["RAIL_WORK"] = str(WORK)
os.environ["RAIL_CACHE"] = "/tmp/rail_cache"
os.environ["RAIL_NOVEL"] = "auto"   # chosen by the audit: the rarest classes found at >= 2 separate locations
os.environ["PYTHONPATH"] = str(CODE)
os.chdir(CODE)
print("data :", DATA, "->", sorted(low.values()))
print("code :", CODE, "| railfsl version", code_version(CODE))
print("novel:", os.environ["RAIL_NOVEL"])
# After uploading a new code version: point the code input at it (Input panel), then re-run THIS cell.

# restore results of an earlier version of this notebook (added as input). In "run" mode the archive always
# wins over a leftover work folder (Kaggle's file persistence can keep an older folder between sessions).
prev = [p for p in glob.glob("/kaggle/input/**/rail_fsl_work.tar.gz", recursive=True)]
if prev and (MODE == "run" or not WORK.exists()):
    prev.sort(key=os.path.getmtime)
    if WORK.exists():
        shutil.rmtree(WORK)
    print("restoring", prev[-1])
    with tarfile.open(prev[-1]) as tf:
        tf.extractall("/kaggle/working")
elif not prev:
    print("no earlier results found - starting fresh" if not WORK.exists() else "using the existing work folder")
print("work :", WORK, "(exists)" if WORK.exists() else "(new)")
""")

md("""
## 2. PyTorch for the P100
The P100 is a Pascal GPU (compute capability 6.0). PyTorch builds for CUDA 12.8+ no longer include Pascal kernels,
so if the preinstalled PyTorch fails on this GPU, a CUDA 12.6 build (which still supports it) is installed.
""")
code("""
CHECK = ("import torch;x=torch.randn(4,3,32,32,device='cuda');m=torch.nn.Conv2d(3,8,3).cuda();"
         "y=m(x).half().float().sum().item();print(torch.__version__,'| cuda',torch.version.cuda,'|',"
         "torch.cuda.get_device_name(0),'| capability',torch.cuda.get_device_capability(0),'| GPUs',torch.cuda.device_count())")

def torch_ok():
    r = subprocess.run([sys.executable, "-c", CHECK], capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip().splitlines()[-1])
    return r.returncode == 0

if not torch_ok():
    print("-> installing PyTorch built for CUDA 12.6 (takes a few minutes)")
    URL = "https://download.pytorch.org/whl/cu126"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps",
                    "torch", "torchvision", "--index-url", URL], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch", "torchvision", "--index-url", URL],
                   check=True)
    if not torch_ok():
        raise SystemExit("PyTorch still cannot use this GPU. Switch the accelerator to 'GPU T4 x2' and re-run.")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=False)
torch_ok()
""")

md("## 3a. Smoke test (MODE = \"smoke\")")
code("""
import importlib.util
if importlib.util.find_spec("ultralytics") is None:      # in case cell 2 was skipped in this session
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=False)
if MODE == "smoke":
    !python -m railfsl smoke
else:
    print("skipped (MODE = 'run')")
""")

md("## 3b. All experiments within the time budget (MODE = \"run\")")
code("""
import importlib.util
if importlib.util.find_spec("ultralytics") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=False)
if MODE == "run":
    shutil.rmtree(WORK / "_smoke", ignore_errors=True)   # smoke results are not needed in the output
    used_h = (time.time() - T_START) / 3600
    args = f"--hours {HOURS - used_h:.2f}" + (f" --gpus {GPUS}" if GPUS else "") + (" --optional" if OPTIONAL else "")
    print("python -m railfsl queue", args)
    !python -m railfsl queue {args}
else:
    print("skipped (MODE = 'smoke')")
""")

md("## 4. Save everything to the notebook output (one archive + the bundle)")
code("""
if MODE == "run" and WORK.exists():
    !python -m railfsl status
    out = pathlib.Path("/kaggle/working")
    for f in ["paper_bundle.zip", "paper/RESULTS_SUMMARY.md", "chosen_hparams.json"]:
        if (WORK / f).exists():
            shutil.copy2(WORK / f, out / pathlib.Path(f).name)
    with tarfile.open(out / "rail_fsl_work.tar.gz", "w:gz") as tf:
        tf.add(WORK, arcname="rail_fsl_work")
    shutil.rmtree(WORK)       # keep the output small: everything is inside the archive
    !ls -la /kaggle/working
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "gpu", "isInternetEnabled": True, "isGpuEnabled": True}},
      "nbformat": 4, "nbformat_minor": 4}
out = Path("notebooks/Rail_FSL_Kaggle.ipynb")
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
