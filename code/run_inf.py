"""Post-hoc analyses on the saved v3-run checkpoint (CPU): per-attack detection/localization with CIs,
predicted-vs-ground-truth mask gallery, and parameter counts / CPU latency of the ablation variants."""
import json, sys, time, re, traceback, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB = HERE.parent / "SecureXAI-Revison-1" / "SecureMed_XAI_Q1_v2.ipynb"
DATA = HERE.parent / "data" / "extracted" / "data"
ROOT = HERE / "inf_root"
CKPT = HERE.parent / "kaggle_run2" / "main_best.pth"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)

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
cm = ns["cls_metrics"](t["cls_true"], t["cls_prob"])
print("threshold", thr, "acc", cm["accuracy"])
ttype = np.array(t["ttype"]); tampered = t["t_true"] == 1
pred_t = (t["t_prob"] > thr).astype(int)
_src = "".join(cells[69]["source"]); _src = _src[: _src.index("all_mask_pred = np.array")]
exec(compile(_src, "<locmetrics>", "exec"), ns)
loc_fn = ns["localization_metrics"]

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

rng = np.random.default_rng(42)
rows = []
for a in ["copy_move", "patch_shuffle", "seamless_blend", "inpaint_removal"]:
    idx = np.where(ttype == a)[0]
    k = int(pred_t[idx].sum()); lo, hi = wilson(k, len(idx))
    # per-image IoU / Dice, bootstrap CI of the mean image-level IoU
    ious = []
    for j in idx:
        pm = (t["m_pred"][j, 0] > 0.5); gm = (t["m_true"][j, 0] > 0.5)
        inter = (pm & gm).sum(); uni = (pm | gm).sum(); ious.append(inter / max(uni, 1))
    ious = np.array(ious)
    boots = [rng.choice(ious, len(ious)).mean() for _ in range(2000)]
    overall = loc_fn(t["m_pred"][idx], t["m_true"][idx])
    rows.append({"attack": a, "n": len(idx), "detected": k, "recall": k / len(idx), "recall_ci_lo": lo, "recall_ci_hi": hi,
                 "pooled_iou": float(overall["iou"]), "pooled_dice": float(overall["dice"]),
                 "mean_image_iou": float(ious.mean()), "mean_image_iou_ci_lo": float(np.percentile(boots, 2.5)),
                 "mean_image_iou_ci_hi": float(np.percentile(boots, 97.5)), "min_image_iou": float(ious.min())})
auth = np.where(ttype == "authentic")[0]
fp = int(pred_t[auth].sum()); alo, ahi = wilson(len(auth) - fp, len(auth))
rows.append({"attack": "authentic (specificity)", "n": len(auth), "detected": len(auth) - fp, "recall": (len(auth) - fp) / len(auth),
             "recall_ci_lo": alo, "recall_ci_hi": ahi})
json.dump({"threshold": thr, "acc": cm["accuracy"], "per_attack": rows}, open(OUT / "per_attack.json", "w"), indent=1)
for r in rows: print(r)

# ---- gallery: first test sample of each attack
mean = np.array([0.485, 0.456, 0.406]); std = np.array([0.229, 0.224, 0.225])
fig, axes = plt.subplots(4, 4, figsize=(9.2, 9.6))
for r, a in enumerate(["copy_move", "patch_shuffle", "seamless_blend", "inpaint_removal"]):
    j = int(np.where(ttype == a)[0][0])
    img = test_ds[j]["image"].numpy().transpose(1, 2, 0) * std + mean
    img = np.clip(img, 0, 1)
    gt = t["m_true"][j, 0] > 0.5; pr = t["m_pred"][j, 0]
    inter = ((pr > 0.5) & gt).sum(); uni = ((pr > 0.5) | gt).sum()
    axes[r, 0].imshow(img); axes[r, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
    axes[r, 2].imshow(pr, cmap="magma", vmin=0, vmax=1)
    ov = img.copy(); ov[(pr > 0.5) & gt] = [0, 1, 0]; ov[(pr > 0.5) & ~gt] = [1, 0, 0]; ov[(pr <= 0.5) & gt] = [0, 0.4, 1]
    axes[r, 3].imshow(ov)
    axes[r, 0].set_ylabel(a.replace("_", " "), fontsize=10)
    axes[r, 3].set_xlabel(f"IoU {inter / max(uni, 1):.2f}; tamper score {t['t_prob'][j]:.3f}", fontsize=8)
    for c in range(4): axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
for c, ttl in enumerate(["Tampered image", "Ground-truth mask", "Predicted tamper probability", "Overlay (green TP, red FP, blue FN)"]):
    axes[0, c].set_title(ttl, fontsize=9)
plt.tight_layout(); fig.savefig(OUT / "fig_mask_gallery.png", dpi=200, bbox_inches="tight", facecolor="white")
print("gallery saved")

# ---- ablation variants: parameters and CPU latency (batch 1, 224x224)
src = next("".join(c["source"]) for c in cells if "class AblationModel" in "".join(c["source"])); src = src[: src.index("ablation_rows = []")]
src = src.replace('ABLATION_CONFIGS_TO_RUN = ["A_convnext_only", "J_all_acaff_no_mask_head"] if SMOKE_TEST else list(ABLATION_CONFIGS)', "")
exec(compile(src, "<ablation defs>", "exec"), ns)
AM, CFGS = ns["AblationModel"], ns["ABLATION_CONFIGS"]
x = torch.randn(1, 3, 224, 224)
def bench(m):
    m.eval()
    with torch.no_grad():
        for _ in range(3): m(x)
        ts = []
        for _ in range(15):
            t0 = time.perf_counter(); m(x); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))
prow = []
for name, kw in list(CFGS.items()) + [("H_full_secmedxai", None)]:
    m = AM(**kw) if kw is not None else model
    n = sum(p.numel() for p in m.parameters())
    prow.append({"config": name, "params": int(n), "cpu_latency_ms": bench(m)}); print(prow[-1], flush=True)
json.dump(prow, open(OUT / "ablation_cost.json", "w"), indent=1)
print("DONE")
