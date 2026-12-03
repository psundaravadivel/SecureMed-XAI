"""Post-hoc analyses on the saved v3-run checkpoint (CPU): per-attack detection/localization with CIs,
predicted-vs-ground-truth mask gallery, and parameter counts / CPU latency of the ablation variants."""
import json, sys, time, re, traceback, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB = HERE.parent / "code" / "SecureMed_XAI_Q1_v2.ipynb"
DATA = Path(os.environ["SECUREMED_DATA"])  # dataset "data" folder
ROOT = Path("inf_root")
CKPT = Path(os.environ["SECUREMED_CKPT"])  # main_best.pth (from the corresponding author)
OUT = Path("."); OUT.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: plt.close("all")

cells = json.load(open(NB, encoding="utf-8"))["cells"]
ns = {"__name__": "__nb__", "display": print}

def clean(s):
    return "\n".join(re.match(r"\s*", l).group(0) + "pass" if l.strip().startswith(("%", "!")) else l for l in s.splitlines())

for i, c in enumerate(cells[:58]):
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    if "install_log" in s:
        continue
    if s.lstrip().startswith("DATASET_ID ="):
        ns["raw_dir"] = DATA; continue
    if "SMOKE_TEST = False" in s:
        s = s.replace('root: str = "/content/SecureMed_XAI"', f'root: str = r"{ROOT}"').replace("num_workers: int = 2", "num_workers: int = 0")
    exec(compile(clean(s), f"<cell {i}>", "exec"), ns)
    print(f"[cell {i} ok]", flush=True)

import numpy as np, torch
torch.set_num_threads(os.cpu_count())
print("split hash", ns["SPLIT_HASH"][:16], "(reported run: 9ee94bd20f45f8d3)")
if not ns["SPLIT_HASH"].startswith("9ee94bd20f45f8d3"):
    print("WARNING: split differs from the reported run"); sys.exit(2)

model = ns["build_full_model"]()
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
model.load_state_dict(ck["model_state"]); model.eval()
print("checkpoint epoch", ck.get("epoch"), "best", ck.get("best"))
val_loader, test_loader, test_ds = ns["val_loader"], ns["test_loader"], ns["test_ds"]
ns["DEVICE"] = torch.device("cpu")
v = ns["predict_multitask"](model, val_loader); t = ns["predict_multitask"](model, test_loader)
thr = ns["select_threshold"](v["t_true"], v["t_prob"])
df = test_ds.df
np.savez(OUT/"test_predictions.npz", cls_true=t["cls_true"], cls_prob=t["cls_prob"], t_true=t["t_true"], t_prob=t["t_prob"], thr=thr, source=df.source_hash.values.astype(str), ttype=df.tamper_type.values.astype(str))
print("thr",thr)
