import json, re, os, time, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
NB = HERE.parent / "SecureXAI-Revison-1" / "SecureMed_XAI_Q1_v2.ipynb"
ROOT = HERE / "inf_root"
cells = json.load(open(NB, encoding="utf-8"))["cells"]
ns = {"__name__": "__nb__", "display": print}
def clean(s): return "\n".join(re.match(r"\s*", l).group(0) + "pass" if l.strip().startswith(("%", "!")) else l for l in s.splitlines())
def run(i, patch=None):
    s = "".join(cells[i]["source"])
    if patch: s = patch(s)
    exec(compile(clean(s), f"<cell {i}>", "exec"), ns)
def cfgpatch(s):
    return s.replace('root: str = "/content/SecureMed_XAI"', f'root: str = r"{ROOT}"').replace("num_workers: int = 2", "num_workers: int = 0")
for i in [2, 7, 9, 11]: run(i)
run(13, cfgpatch)
run(15); ns["IMG_SIZE"] = ns["cfg"].image_size
ns["CLASS_NAMES"] = ["glioma", "meningioma", "no_tumor", "pituitary"]
for i in [45, 47, 49, 51]: run(i)
import torch, numpy as np
src = next("".join(c["source"]) for c in cells if "class AblationModel" in "".join(c["source"]))
src = src[: src.index("ablation_rows = []")].replace('ABLATION_CONFIGS_TO_RUN = ["A_convnext_only", "J_all_acaff_no_mask_head"] if SMOKE_TEST else list(ABLATION_CONFIGS)', "")
exec(compile(src, "<abl>", "exec"), ns)
AM, CFGS = ns["AblationModel"], ns["ABLATION_CONFIGS"]
models = {k: AM(**kw).eval() for k, kw in CFGS.items()}
models["H_full_secmedxai"] = AM(use_convnext=True, use_swin=True, use_fft=True, fusion="acaff").eval()  # same architecture as the main model
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    for m in models.values():
        for _ in range(3): m(x)
    res = {k: [] for k in models}
    for rnd in range(7):
        for k, m in models.items():
            ts = []
            for _ in range(10):
                t0 = time.perf_counter(); m(x); ts.append((time.perf_counter() - t0) * 1000)
            res[k].append(float(np.median(ts)))
out = [{"config": k, "params": int(sum(p.numel() for p in models[k].parameters())), "cpu_latency_ms": float(np.median(v)), "round_min": min(v), "round_max": max(v)} for k, v in res.items()]
json.dump(out, open(HERE.parent / "kaggle_run2" / "posthoc" / "ablation_cost.json", "w"), indent=1)
for r in out: print(r)
