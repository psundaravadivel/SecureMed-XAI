"""Build SecureMed_XAI_Q1_v2.ipynb from SecureMed_XAI_Q1_Fixed.ipynb.

The original notebook is not modified. Cells are replaced by index (asserting the
expected original content first) or inserted after an index; all outputs are cleared.
"""
import json, copy, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "SecureXAI-Revison-1" / "SecureMed_XAI_Q1_Fixed.ipynb"
DST = HERE.parent / "SecureXAI-Revison-1" / "SecureMed_XAI_Q1_v2.ipynb"

nb = json.load(open(SRC, encoding="utf-8"))
cells = nb["cells"]

def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}

REPLACE, INSERT_AFTER, EDIT = {}, {}, {}

def expect(i, needle):
    s = "".join(cells[i]["source"])
    assert needle in s, f"cell {i} does not contain {needle!r}"

# ---------------------------------------------------------------- 0: header
expect(0, "# SecureMed-XAI")
REPLACE[0] = md(r"""
# SecureMed-XAI — revision-2 experiment notebook (v2)

**Dataset:** Kaggle `shreyag1103/brain-mri-scans-for-brain-tumor-classification` (1,311 images).
All files carry the `Te-` prefix and the class counts (300/306/405/300) match the **Testing split of
Nickparvar's "Brain Tumor MRI Dataset"** (Kaggle, `masoudnickparvar/brain-tumor-mri-dataset`), which
in turn combines figshare, SARTAJ and Br35H images — cite the original source in the paper.

### What changed relative to `SecureMed_XAI_Q1_Fixed.ipynb`
1. **Deterministic, leakage-free split** — files are sorted before splitting, and the 70/15/15 split is
   *group-aware*: perceptual-hash near-duplicate groups are never divided across train/val/test.
2. **Explainability that runs** — Grad-CAM implemented directly with hooks (no `grad-cam` package),
   SHAP GradientExplainer on 60 stratified test images (Captum GradientShap fallback), plus
   quantitative faithfulness (deletion test vs. random) and tamper-head Grad-CAM localization.
3. **Fair baselines** — all baselines use the same early stopping as the main model; exact McNemar
   tests against SecureMed-XAI on the shared test set.
4. **Proper ablation** — every variant is trained with the *same multi-task loss and early stopping*
   and evaluated on classification, tamper detection and localization; includes concat-vs-ACAFF and
   a no-localization-head variant.
5. **Proper cross-validation** — 5-fold StratifiedGroupKFold, multi-task training per fold,
   paired comparison of SecureMed-XAI vs ConvNeXt-Tiny and ResNet-50 (paired t-test + Wilcoxon).
6. **Correct adversarial budget** — ε = 2/255 is applied in *pixel* space (it was previously applied
   to ImageNet-normalized tensors, i.e. ≈0.45/255 in pixels); adds an attack on the tamper head.
7. **Bug fixes** — `val_tamper_true`/`val_tamper_prob` are now defined (previously undefined),
   seeded noise so repeated robustness evaluations agree, `RUN_CV` defined, no forced torch reinstall.
8. **Resumable** — checkpoints and per-experiment results are saved to Google Drive after every
   epoch / experiment, so a disconnected session continues where it stopped.

### How to run
1. *Runtime → Change runtime type → T4 GPU.*
2. First run with `SMOKE_TEST = True` (config cell, ~10–15 min) to confirm everything executes.
3. Set `SMOKE_TEST = False` and *Run all* (≈4–6 h on a T4). If the session drops, reconnect and
   *Run all* again — finished experiments are loaded from Drive instead of retrained.
4. Download `SecureMed_XAI_v2_Results.zip` from the Drive folder printed at the end.
""")

# ---------------------------------------------------------------- 4: install
expect(4, "--force-reinstall")
REPLACE[4] = code(r"""
%%capture install_log
# No forced reinstalls: `pip install --force-reinstall grad-cam` previously reinstalled torch and its
# dependencies, which can break Colab's CUDA build. Grad-CAM is now implemented directly (Section 34).
!pip install -q timm pycryptodome imagehash ptflops kaggle shap captum
print("Install finished.")
""")

# ---------------------------------------------------------------- 13: config
expect(13, "FAST_MODE = False")
REPLACE[13] = code(r"""
FAST_MODE = False   # full-scale configuration (kept for compatibility with the original notebook)
SMOKE_TEST = False  # True = tiny end-to-end check (small backbones, 16 images/class, 1 epoch). Run this first.

# Backbones (swapped for tiny models in SMOKE_TEST so the whole notebook can be checked quickly)
BACKBONE_CNN = "convnext_atto" if SMOKE_TEST else "convnext_tiny"
BACKBONE_TF = "convnext_atto" if SMOKE_TEST else "swin_tiny_patch4_window7_224"

@dataclass
class Config:
    seed: int = SEED
    image_size: int = 224
    batch_size: int = 4 if SMOKE_TEST else 16
    epochs: int = 1 if SMOKE_TEST else 30
    patience: int = 5
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 0 if SMOKE_TEST else 3
    grad_clip: float = 1.0
    label_smoothing: float = 0.05
    lambda_cls: float = 1.0
    lambda_tamper: float = 1.0
    lambda_mask: float = 1.0
    lambda_consistency: float = 0.1
    tamper_ratio_train: float = 0.5
    tamper_ratio_val: float = 0.5
    max_tamper_per_split: int = 100000
    num_workers: int = 2
    root: str = "/content/SecureMed_XAI"

cfg = Config()
ON_KAGGLE = os.path.exists("/kaggle/working")
if ON_KAGGLE:  # Kaggle notebooks write to /kaggle/working
    cfg.root = "/kaggle/working/SecureMed_XAI"
print(cfg)
print("SMOKE_TEST:", SMOKE_TEST, "| backbones:", BACKBONE_CNN, BACKBONE_TF)
""")

# ---------------------------------------------------------------- after 15: persistence
expect(15, "SUBDIRS")
INSERT_AFTER[15] = [md("## 5b. Persistent storage (Google Drive) and resume helpers"), code(r"""
# Everything needed to resume (checkpoints, per-experiment results, split) is written to PERSIST.
# On Colab this is Google Drive; elsewhere it is a local folder. Smoke-test results are kept apart.
RUN_NAME = "SecureMed_XAI_v2" + ("_SMOKE" if SMOKE_TEST else "")
try:
    from google.colab import drive
    drive.mount("/content/drive")
    PERSIST = Path("/content/drive/MyDrive") / RUN_NAME
except Exception:
    PERSIST = Path(cfg.root) / "persist" / RUN_NAME
for sub in ["checkpoints", "results", "tables", "figures"]:
    (PERSIST / sub).mkdir(parents=True, exist_ok=True)
print("Persistent folder:", PERSIST)

def save_result(name, obj):
    with open(PERSIST / "results" / f"{name}.json", "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

def load_result(name):
    p = PERSIST / "results" / f"{name}.json"
    return json.load(open(p)) if p.exists() else None
""")]

# ---------------------------------------------------------------- 17: Kaggle-attached dataset
expect(17, "raw_dir.mkdir(parents=True, exist_ok=True)")
EDIT[17] = [("raw_dir.mkdir(parents=True, exist_ok=True)\n",
             "raw_dir.mkdir(parents=True, exist_ok=True)\n"
             "_jpgs = sorted(Path(\"/kaggle/input\").rglob(\"*.jpg\")) if os.path.exists(\"/kaggle/input\") else []\n"
             "if _jpgs:  # dataset attached to the Kaggle notebook: <root>/<class>/<image>.jpg\n"
             "    raw_dir = _jpgs[0].parent.parent\n")]

# ---------------------------------------------------------------- 19: sorted discovery
expect(19, 'for p in Path(root).rglob("*"):')
EDIT[19] = [('for p in Path(root).rglob("*"):', 'for p in sorted(Path(root).rglob("*")):  # sorted => deterministic split')]

# ---------------------------------------------------------------- 27: group-aware split
expect(27, "train_test_split(")
REPLACE[27] = code(r"""
# Group-aware, stratified 70/15/15 split (revision 2).
# Perceptual-hash near-duplicates (often adjacent slices of one scan) form a group; a group is never
# divided across train/val/test. Files are processed in sorted order, so the split is deterministic.
df = df.sort_values("source_path").reset_index(drop=True)
if SMOKE_TEST:
    df = df.groupby("class", group_keys=False).head(16).reset_index(drop=True)
df["group_id"] = df["phash"].fillna(df["source_hash"])
assert (df.groupby("group_id")["class"].nunique() == 1).all(), "A near-duplicate group mixes classes."

rng_split = np.random.default_rng(cfg.seed)
assignment = {}
for cls_name, cdf in df.groupby("class"):
    sizes = cdf.groupby("group_id").size()
    order = rng_split.permutation(sizes.index.values)
    target = {"test": round(len(cdf) * 0.15), "val": round(len(cdf) * 0.15)}
    filled = {"test": 0, "val": 0}
    for g in order:
        fits = [s for s in ("test", "val") if filled[s] + sizes[g] <= target[s]]
        if fits:
            s = max(fits, key=lambda s: target[s] - filled[s]); filled[s] += sizes[g]
        else:
            s = "train"
        assignment[g] = s
df["split"] = df["group_id"].map(assignment)
train_df = df[df.split == "train"].copy(); val_df = df[df.split == "val"].copy(); test_df = df[df.split == "test"].copy()
split_df = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)

print("TABLE 2 — Split sizes (group-aware)")
print("Total:", len(split_df))
print(split_df.groupby(["split"]).size())
print()
print(split_df.groupby(["split", "class"]).size().unstack(fill_value=0))

hash_by_split = split_df.groupby("source_hash")["split"].nunique()
assert (hash_by_split == 1).all(), "LEAKAGE: an image hash appears in more than one split!"
group_by_split = split_df.groupby("group_id")["split"].nunique()
assert (group_by_split == 1).all(), "LEAKAGE: a near-duplicate group spans more than one split!"
print("\nSplit-integrity checks passed: no exact hash and no near-duplicate group spans multiple splits.")

split_df.to_csv(Path(cfg.root, "metadata", "split_metadata.csv"), index=False)
split_df.to_csv(PERSIST / "split_metadata.csv", index=False)
split_df.groupby(["split", "class"]).size().unstack(fill_value=0).to_csv(
    Path(cfg.root, "tables", "table2_split_distribution.csv"))

# Resume safety: checkpoints in PERSIST are only valid for this exact split.
SPLIT_HASH = hashlib.sha256("|".join(split_df.sort_values("source_hash")
                                     .apply(lambda r: r.source_hash + r.split, axis=1)).encode()).hexdigest()
hash_file = PERSIST / "split_hash.txt"
if hash_file.exists():
    assert hash_file.read_text().strip() == SPLIT_HASH, (
        "The split differs from the one stored in PERSIST; delete that folder or change RUN_NAME.")
else:
    hash_file.write_text(SPLIT_HASH)
print("Split hash:", SPLIT_HASH[:16])
""")

# ---------------------------------------------------------------- 41: apply geometric augmentation to the mask too
expect(41, "class SecureMedDataset")
EDIT[41] = [
 ("    def _augment(self, img):\n        if rng.random() < 0.5:\n            img = cv2.flip(img, 1)\n",
  "    def _augment(self, img, mask):\n        # geometric transforms are applied identically to image and mask (mask: nearest-neighbour)\n        if rng.random() < 0.5:\n            img = cv2.flip(img, 1)\n            mask = cv2.flip(mask, 1)\n"),
 ("        img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)\n",
  "        img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)\n        mask = cv2.warpAffine(mask, M, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)\n"),
 ("            img = cv2.GaussianBlur(img, (3, 3), 0)\n        return img\n",
  "            img = cv2.GaussianBlur(img, (3, 3), 0)\n        return img, mask\n"),
 ("            img = self._augment(img)\n", "            img, mask = self._augment(img, mask)\n"),
]

EDIT[44] = [("Adaptive Cross-Attention Feature Fusion", "Adaptive Attention-weighted Feature Fusion")]

# ---------------------------------------------------------------- 43: backbone names
expect(43, 'make_backbone("convnext_tiny")')
EDIT[43] = [('convnext, convnext_dim, convnext_pretrained = make_backbone("convnext_tiny")',
             'convnext, convnext_dim, convnext_pretrained = make_backbone(BACKBONE_CNN)'),
            ('swin, swin_dim, swin_pretrained = make_backbone("swin_tiny_patch4_window7_224")',
             'swin, swin_dim, swin_pretrained = make_backbone(BACKBONE_TF)')]

# ---------------------------------------------------------------- 53: loss tolerates no mask head
expect(53, "def compute_total_loss")
EDIT[53] = [('    l_mask = dice_loss(out["mask_logits"], y_mask) + F.binary_cross_entropy_with_logits(out["mask_logits"], y_mask)',
             '    if out.get("mask_logits") is not None:\n'
             '        l_mask = dice_loss(out["mask_logits"], y_mask) + F.binary_cross_entropy_with_logits(out["mask_logits"], y_mask)\n'
             '    else:  # ablation variant without a localization head\n'
             '        l_mask = torch.zeros((), device=DEVICE)')]

# ---------------------------------------------------------------- 55: experiment utilities
expect(55, "optimizer = torch.optim.AdamW")
REPLACE[55] = code(r"""
# Experiment utilities (revision 2): one resumable training routine shared by the main model,
# baselines, ablation variants and cross-validation folds, so all use identical early stopping.

def make_lr_lambda(max_epochs):
    def lr_lambda(epoch):
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / cfg.warmup_epochs
        progress = (epoch - cfg.warmup_epochs) / max(1, max_epochs - cfg.warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return lr_lambda

def multitask_loss(model, batch):
    total, parts, _ = compute_total_loss(model, batch, cfg)
    return total, parts

cls_only_criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
def classifier_loss(model, batch):
    logits = model(batch["image"].to(DEVICE))
    loss = cls_only_criterion(logits, batch["cls_label"].to(DEVICE))
    return loss, {"total": loss.item()}

def run_epoch_generic(model, loader, loss_fn, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    sums, n = {}, 0
    with (torch.enable_grad() if train else torch.no_grad()):
        for batch in loader:
            if train:
                optimizer.zero_grad()
                with autocast(enabled=(DEVICE.type == "cuda")):
                    total, parts = loss_fn(model, batch)
                scaler.scale(total).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer); scaler.update()
            else:
                total, parts = loss_fn(model, batch)
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
    return {k: v / max(1, n) for k, v in sums.items()}

def train_resumable(model, tag, loss_fn, train_loader, val_loader, max_epochs=None, patience=None):
    # Early stopping on validation total loss; state saved to PERSIST after every epoch.
    max_epochs = max_epochs or cfg.epochs; patience = patience or cfg.patience
    ck_dir = PERSIST / "checkpoints"
    best_path, last_path, done_path = ck_dir / f"{tag}_best.pth", ck_dir / f"{tag}_last.pth", ck_dir / f"{tag}_DONE.json"
    if done_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=False)["model_state"])
        info = json.load(open(done_path)); print(f"[{tag}] already trained — loaded best checkpoint (epoch {info['best_epoch']})")
        return info
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, make_lr_lambda(max_epochs))
    scaler = GradScaler(enabled=(DEVICE.type == "cuda"))
    start, best, best_epoch, wait, hist = 0, float("inf"), -1, 0, {"train": [], "val": []}
    if last_path.exists():
        st = torch.load(last_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(st["model_state"]); optimizer.load_state_dict(st["opt"])
        scheduler.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start, best, best_epoch, wait, hist = st["epoch"] + 1, st["best"], st["best_epoch"], st["wait"], st["hist"]
        print(f"[{tag}] resuming at epoch {start + 1}")
    for epoch in range(start, max_epochs):
        if wait >= patience:
            break
        t0 = time.time()
        tr = run_epoch_generic(model, train_loader, loss_fn, optimizer, scaler)
        va = run_epoch_generic(model, val_loader, loss_fn)
        scheduler.step(); hist["train"].append(tr); hist["val"].append(va)
        improved = va["total"] < best
        if improved:
            best, best_epoch, wait = va["total"], epoch + 1, 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_loss": best}, best_path)
        else:
            wait += 1
        torch.save({"model_state": model.state_dict(), "opt": optimizer.state_dict(), "sched": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "best_epoch": best_epoch,
                    "wait": wait, "hist": hist}, last_path)
        print(f"[{tag}] epoch {epoch+1}/{max_epochs} | train={tr['total']:.4f} | val={va['total']:.4f}"
              f"{' (best)' if improved else ''} | {time.time()-t0:.1f}s", flush=True)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    info = {"tag": tag, "best_val_loss": best, "best_epoch": best_epoch, "epochs_run": len(hist["train"]), "history": hist}
    json.dump(info, open(done_path, "w"))
    if last_path.exists():
        last_path.unlink()
    model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=False)["model_state"])
    return info

@torch.no_grad()
def predict_multitask(model, loader):
    model.eval()
    r = {"cls_true": [], "cls_prob": [], "t_true": [], "t_prob": [], "m_true": [], "m_pred": [], "ttype": []}
    for b in loader:
        out = model(b["image"].to(DEVICE))
        r["cls_true"].append(b["cls_label"].numpy()); r["cls_prob"].append(F.softmax(out["cls_logits"].float(), 1).cpu().numpy())
        r["t_true"].append(b["tamper_label"].numpy()); r["t_prob"].append(torch.sigmoid(out["tamper_logits"].float()).cpu().numpy())
        if out.get("mask_logits") is not None:
            r["m_pred"].append(torch.sigmoid(out["mask_logits"].float()).cpu().numpy()); r["m_true"].append(b["mask"].numpy())
        r["ttype"].extend(b["tamper_type"])
    return {k: (np.concatenate(v) if (len(v) and k != "ttype") else np.array(v)) for k, v in r.items()}

@torch.no_grad()
def predict_classifier(model, loader):
    model.eval(); yt, yp = [], []
    for b in loader:
        yp.append(F.softmax(model(b["image"].to(DEVICE)).float(), 1).cpu().numpy()); yt.append(b["cls_label"].numpy())
    return np.concatenate(yt), np.concatenate(yp)

def cls_metrics(y_true, prob):
    pred = prob.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y_true, pred, average="macro", zero_division=0)
    try:
        auc_ = roc_auc_score(y_true, prob, multi_class="ovr")
    except Exception:
        auc_ = float("nan")
    return {"accuracy": accuracy_score(y_true, pred), "macro_precision": p, "macro_recall": r, "macro_f1": f,
            "roc_auc": auc_, "mcc": matthews_corrcoef(y_true, pred)}

def select_threshold(y_true, prob):
    # Threshold maximizing F1 on the given (validation) data.
    if len(np.unique(y_true)) < 2:
        return 0.5
    pc, rc, th = precision_recall_curve(y_true, prob)
    f1c = 2 * pc * rc / (pc + rc + 1e-9)
    return float(th[int(np.nanargmax(f1c[:-1]))])

def evaluate_multitask(model, val_loader, test_loader):
    # Classification, tamper detection (validation-selected threshold) and localization on the test loader.
    v, t = predict_multitask(model, val_loader), predict_multitask(model, test_loader)
    thr = select_threshold(v["t_true"], v["t_prob"])
    res = {f"cls_{k}": val for k, val in cls_metrics(t["cls_true"], t["cls_prob"]).items()}
    t_pred = (t["t_prob"] > thr).astype(int)
    tp_, tr_, tf_, _ = precision_recall_fscore_support(t["t_true"], t_pred, average="binary", zero_division=0)
    try:
        t_auc = roc_auc_score(t["t_true"], t["t_prob"])
    except Exception:
        t_auc = float("nan")
    res.update({"tamper_threshold": thr, "tamper_precision": tp_, "tamper_recall": tr_, "tamper_f1": tf_, "tamper_roc_auc": t_auc})
    if len(t["m_pred"]):
        idx = np.where(t["ttype"] != "authentic")[0]
        lm = localization_metrics(t["m_pred"][idx], t["m_true"][idx]) if len(idx) else {"iou": float("nan"), "dice": float("nan")}
        res.update({"loc_iou": lm["iou"], "loc_dice": lm["dice"]})
    else:
        res.update({"loc_iou": float("nan"), "loc_dice": float("nan")})
    res["cls_correct"] = (t["cls_prob"].argmax(1) == t["cls_true"]).astype(int).tolist()
    return res

def mcnemar_exact(correct_a, correct_b):
    from scipy.stats import binomtest
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n_a_only, n_b_only = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n_a_only, n_a_only + n_b_only, 0.5).pvalue if (n_a_only + n_b_only) > 0 else 1.0
    return n_a_only, n_b_only, p

def build_full_model():
    cn, cn_dim, _ = make_backbone(BACKBONE_CNN)
    sw, sw_dim, _ = make_backbone(BACKBONE_TF)
    return SecureMedXAI(cn, sw, FFTBranch(256), ACAFF([cn_dim, sw_dim, 256], 512),
                        MaskDecoder(in_dim=512, skip_dim=cn_dim, image_size=IMG_SIZE)).to(DEVICE)

print("Experiment utilities ready (resumable training, shared early stopping, McNemar test).")
""")

# ---------------------------------------------------------------- 57: main training
expect(57, "def run_epoch(model, loader, train=True):")
REPLACE[57] = code(r"""
print(f"Training SecureMed-XAI for up to {cfg.epochs} epochs (early stopping, patience {cfg.patience})...")
main_info = train_resumable(model, "main", multitask_loss, train_loader, val_loader)
history = main_info["history"]
epochs_run = main_info["epochs_run"]
ckpt_path = PERSIST / "checkpoints" / "main_best.pth"
print(f"Training complete. Best val loss {main_info['best_val_loss']:.4f} at epoch {main_info['best_epoch']} "
      f"({epochs_run} epochs run).")
""")

# ---------------------------------------------------------------- 61: evaluation + val arrays
expect(61, "ckpt = torch.load(ckpt_path, map_location=DEVICE)")
EDIT[61] = [("ckpt = torch.load(ckpt_path, map_location=DEVICE)", "ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)")]
APPEND_61 = r"""

# --- Revision 2 additions -------------------------------------------------------------------
# (1) Validation-set tamper probabilities, needed for threshold selection in the next cell
#     (these were used but never defined in the previous notebook).
all_tamper_true, all_tamper_prob = np.array(all_tamper_true), np.array(all_tamper_prob)  # arrays needed below
_v = predict_multitask(model, val_loader)
val_tamper_true, val_tamper_prob = _v["t_true"], _v["t_prob"]

# (2) Classification separately on authentic vs tampered test images.
_tt = np.array(all_tamper_true)
subset_rows = []
for name, sel in [("authentic", _tt == 0), ("tampered", _tt == 1), ("all", np.ones_like(_tt, bool))]:
    m = cls_metrics(all_cls_true[sel], all_cls_prob[sel]); m["subset"] = name; m["n"] = int(sel.sum()); subset_rows.append(m)
subset_df = pd.DataFrame(subset_rows)
print("\nClassification by test subset"); print(subset_df.to_string(index=False))
subset_df.to_csv(Path(cfg.root, "tables", "table5b_classification_by_subset.csv"), index=False)

# (3) Converged ACAFF branch weights on the test set.
bw = []
with torch.no_grad():
    for b in test_loader:
        bw.append(model(b["image"].to(DEVICE))["branch_weights"].float().cpu().numpy())
bw = np.concatenate(bw)
branch_weights_summary = {"convnext_mean": float(bw[:, 0].mean()), "swin_mean": float(bw[:, 1].mean()),
                          "fft_mean": float(bw[:, 2].mean()), "convnext_sd": float(bw[:, 0].std()),
                          "swin_sd": float(bw[:, 1].std()), "fft_sd": float(bw[:, 2].std())}
print("Converged ACAFF branch weights (test set):", branch_weights_summary)

main_cls_correct = (all_cls_pred == all_cls_true).astype(int)
save_result("main_eval", {"classification": classification_results, "by_subset": subset_rows,
                          "branch_weights": branch_weights_summary, "cls_correct": main_cls_correct.tolist(),
                          "training": {k: v for k, v in main_info.items() if k != "history"}})
"""

# ---------------------------------------------------------------- 71: Grad-CAM (own implementation)
expect(71, "from grad_cam import GradCAM")
REPLACE[71] = code(r"""
# Grad-CAM (Selvaraju et al.) implemented directly with hooks on the last ConvNeXt stage.
# The full model passes the image through ConvNeXt twice (pooled vector + spatial skip map), so the
# hook records two identical activations; their gradients are summed, which is Grad-CAM for the
# shared feature map.
GRADCAM_STATUS = "not run"

class GradCAMHook:
    def __init__(self, model, layer):
        self.model, self.acts = model, []
        self.handle = layer.register_forward_hook(lambda m, i, o: self.acts.append(o))
    def __call__(self, x, head="cls"):
        self.acts = []
        out = self.model(x)
        if head == "cls":
            logits = out["cls_logits"]
            score = logits.gather(1, logits.argmax(1, keepdim=True)).sum()
        else:
            score = out["tamper_logits"].sum()
        grads = torch.autograd.grad(score, self.acts, allow_unused=True)
        A = self.acts[0].detach()
        G = sum(g for g in grads if g is not None)
        cam = F.relu((G.mean(dim=(2, 3), keepdim=True) * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / (cam.flatten(1).max(1)[0].view(-1, 1, 1) + 1e-8)
        self.acts = []  # release the autograd graph
        return cam.detach().cpu().numpy()
    def close(self):
        self.handle.remove()

def batched_cam(cam_fn, X, head="cls", bs=None):
    bs = bs or cfg.batch_size
    return np.concatenate([cam_fn(X[i:i+bs].to(DEVICE), head) for i in range(0, len(X), bs)])

def collect_test(kind):
    xs, ys, ms = [], [], []
    for b in test_loader:
        sel = (b["tamper_label"] == (1 if kind == "tampered" else 0))
        xs.append(b["image"][sel]); ys.append(b["cls_label"][sel]); ms.append(b["mask"][sel])
    return torch.cat(xs), torch.cat(ys), torch.cat(ms)

@torch.no_grad()
def deletion_test(X, attr, fracs=(0.05, 0.10, 0.20), seed=cfg.seed):
    # Faithfulness: remove the top-k most-attributed pixels (set to 0 = dataset mean after normalization)
    # and compare the drop in predicted-class probability with removing k random pixels.
    model.eval(); g = np.random.default_rng(seed)
    base = torch.cat([F.softmax(model(X[i:i+cfg.batch_size].to(DEVICE))["cls_logits"].float(), 1).cpu()
                      for i in range(0, len(X), cfg.batch_size)])
    pred = base.argmax(1); p0 = base.gather(1, pred.view(-1, 1))[:, 0].numpy()
    rows = []
    hw = X.shape[-1] * X.shape[-2]
    for frac in fracs:
        k = int(frac * hw)
        drops = {"attribution": [], "random": []}
        for mode in drops:
            Xm = X.clone()
            for j in range(len(X)):
                idx = np.argsort(-attr[j].ravel())[:k] if mode == "attribution" else g.choice(hw, k, replace=False)
                flat = Xm[j].view(3, -1); flat[:, torch.as_tensor(idx)] = 0.0
            pm = torch.cat([F.softmax(model(Xm[i:i+cfg.batch_size].to(DEVICE))["cls_logits"].float(), 1).cpu()
                            for i in range(0, len(Xm), cfg.batch_size)])
            drops[mode] = p0 - pm.gather(1, pred.view(-1, 1))[:, 0].numpy()
        from scipy.stats import wilcoxon
        try:
            p_w = wilcoxon(drops["attribution"], drops["random"], alternative="greater").pvalue
        except Exception:
            p_w = float("nan")
        rows.append({"fraction_removed": frac, "drop_attribution_mean": float(np.mean(drops["attribution"])),
                     "drop_random_mean": float(np.mean(drops["random"])), "wilcoxon_p_greater": float(p_w), "n": len(X)})
    return pd.DataFrame(rows)

try:
    target_layer = model.convnext.stages[-1]
    gc = GradCAMHook(model, target_layer)
    model.eval()

    # (a) Figure: 3 authentic test examples per class
    Xa, ya, _ = collect_test("authentic")
    per_class = 3
    picks = [np.where(ya.numpy() == c)[0][:per_class] for c in range(len(CLASS_NAMES))]
    fig, axes = plt.subplots(len(CLASS_NAMES), per_class, figsize=(3.2 * per_class, 3.2 * len(CLASS_NAMES)))
    for c, idxs in enumerate(picks):
        for j in range(per_class):
            ax = axes[c, j]; ax.axis("off")
            if j >= len(idxs):
                continue
            x1 = Xa[idxs[j]:idxs[j]+1]
            cam1 = gc(x1.to(DEVICE), "cls")[0]
            rgb = (x1[0].permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)
            ax.imshow(rgb); ax.imshow(cam1, cmap="jet", alpha=0.4)
            if j == 0:
                ax.set_title(CLASS_NAMES[c], loc="left")
    plt.tight_layout()
    plt.savefig(Path(cfg.root, "figures", "figure11_gradcam.png"), dpi=300); plt.show()

    # (b) Faithfulness on all authentic test images
    cams_auth = batched_cam(gc, Xa, "cls")
    gradcam_deletion_df = deletion_test(Xa, cams_auth)
    print("Grad-CAM deletion test (authentic test images):"); print(gradcam_deletion_df.to_string(index=False))
    gradcam_deletion_df.to_csv(Path(cfg.root, "tables", "table15_gradcam_deletion.csv"), index=False)

    # (c) Tamper-head Grad-CAM vs ground-truth tamper masks
    Xt, yt, Mt = collect_test("tampered")
    cams_t = batched_cam(gc, Xt, "tamper")
    masks = (Mt[:, 0].numpy() > 0.5)
    hits, energy, area = [], [], []
    for cmap_, m in zip(cams_t, masks):
        hits.append(bool(m.ravel()[np.argmax(cmap_)]))
        energy.append(float((cmap_ * m).sum() / (cmap_.sum() + 1e-8))); area.append(float(m.mean()))
    gradcam_tamper_summary = {"n": len(hits), "pointing_game_hit_rate": float(np.mean(hits)),
                              "mean_energy_in_mask": float(np.mean(energy)), "mean_mask_area_fraction": float(np.mean(area)),
                              "share_energy_above_area": float(np.mean(np.array(energy) > np.array(area)))}
    print("Tamper-head Grad-CAM vs ground-truth masks:", gradcam_tamper_summary)
    gc.close()
    GRADCAM_STATUS = "completed"
    save_result("gradcam", {"deletion": gradcam_deletion_df.to_dict("records"), "tamper_localization": gradcam_tamper_summary})
except Exception as e:
    import traceback; traceback.print_exc()
    GRADCAM_STATUS = f"failed: {e}"
print("Grad-CAM status:", GRADCAM_STATUS)
import gc as _gc
for _n in ["Xa", "Xt", "cams_auth", "cams_t"]:
    globals().pop(_n, None)
_gc.collect()
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
""")

# ---------------------------------------------------------------- 73: SHAP + frequency figure
expect(73, "RUN_SHAP = True")
REPLACE[73] = code(r"""
RUN_SHAP = True
SHAP_PER_CLASS = 2 if SMOKE_TEST else 15          # 15 x 4 classes = 60 stratified test images
SHAP_BACKGROUND_PER_CLASS = 1 if SMOKE_TEST else 4  # 16 stratified training images (GPU-memory bound)
SHAP_NSAMPLES = 4 if SMOKE_TEST else 50
SHAP_STATUS, SHAP_METHOD = "not run", None

class ClsLogits(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        return self.m(x)["cls_logits"]

def stratified_images(loader, per_class, authentic_only=True):
    xs, ys = [], []
    counts = {c: 0 for c in range(len(CLASS_NAMES))}
    for b in loader:
        for x, y, t in zip(b["image"], b["cls_label"], b["tamper_label"]):
            if authentic_only and t.item() == 1:
                continue
            if counts[y.item()] < per_class:
                xs.append(x); ys.append(y); counts[y.item()] += 1
        if all(v >= per_class for v in counts.values()):
            break
    return torch.stack(xs), torch.stack(ys)

if RUN_SHAP:
    try:
        Xs, ys_ = stratified_images(test_loader, SHAP_PER_CLASS)
        bg_loader = DataLoader(SecureMedDataset(tamper_df, "train", augment=False), batch_size=cfg.batch_size, shuffle=False)
        Xbg, _ = stratified_images(bg_loader, SHAP_BACKGROUND_PER_CLASS)
        wrapper = ClsLogits(model).to(DEVICE).eval()
        with torch.no_grad():
            preds = torch.cat([wrapper(Xs[i:i+cfg.batch_size].to(DEVICE)).argmax(1).cpu() for i in range(0, len(Xs), cfg.batch_size)])
        chunk = 1
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        sv = None
        try:
            import shap
            explainer = shap.GradientExplainer(wrapper, Xbg.to(DEVICE), batch_size=10)
            parts = []
            for i in range(0, len(Xs), chunk):
                vals, _ = explainer.shap_values(Xs[i:i+chunk].to(DEVICE), ranked_outputs=1, nsamples=SHAP_NSAMPLES)
                arr = np.asarray(vals)
                target_shape = tuple(Xs[i:i+chunk].shape)
                # one ranked output: only singleton axes differ between shap versions / batch sizes
                assert arr.size == int(np.prod(target_shape)), f"unexpected SHAP shape {arr.shape}"
                arr = arr.reshape(target_shape)
                parts.append(arr)
            sv = np.concatenate(parts); SHAP_METHOD = f"shap.GradientExplainer (shap {shap.__version__})"
        except Exception as e_shap:
            print(f"shap.GradientExplainer unavailable ({e_shap}); using Captum GradientShap (same expected-gradients estimator).")
            from captum.attr import GradientShap
            gs = GradientShap(wrapper)
            parts = []
            for i in range(0, len(Xs), chunk):
                xi = Xs[i:i+chunk].to(DEVICE)
                parts.append(gs.attribute(xi, baselines=Xbg.to(DEVICE), target=preds[i:i+chunk].to(DEVICE),
                                          n_samples=SHAP_NSAMPLES, stdevs=0.0).detach().cpu().numpy())
            sv = np.concatenate(parts); SHAP_METHOD = "captum.GradientShap"
        np.savez_compressed(PERSIST / "results" / "shap_values.npz", shap=sv, labels=ys_.numpy(), preds=preds.numpy())
        shap_mag = np.abs(sv).sum(1)  # (n, H, W)
        shap_deletion_df = deletion_test(Xs, shap_mag)
        print(f"SHAP ({SHAP_METHOD}) on {len(Xs)} stratified authentic test images, background {len(Xbg)}, nsamples {SHAP_NSAMPLES}")
        print("SHAP deletion test:"); print(shap_deletion_df.to_string(index=False))
        shap_deletion_df.to_csv(Path(cfg.root, "tables", "table16_shap_deletion.csv"), index=False)

        fig, axes = plt.subplots(2, len(CLASS_NAMES), figsize=(3.4 * len(CLASS_NAMES), 6.6))
        for c in range(len(CLASS_NAMES)):
            j = int(np.where(ys_.numpy() == c)[0][0])
            rgb = (Xs[j].permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)
            s = sv[j].sum(0); lim = np.abs(s).max() + 1e-12
            axes[0, c].imshow(rgb); axes[0, c].set_title(CLASS_NAMES[c]); axes[0, c].axis("off")
            axes[1, c].imshow(s, cmap="bwr", vmin=-lim, vmax=lim); axes[1, c].axis("off")
        plt.tight_layout(); plt.savefig(Path(cfg.root, "figures", "figure12_shap.png"), dpi=300); plt.show()
        SHAP_STATUS = "completed"
        save_result("shap", {"method": SHAP_METHOD, "n_explained": len(Xs), "n_background": len(Xbg),
                             "nsamples": SHAP_NSAMPLES, "deletion": shap_deletion_df.to_dict("records")})
    except Exception as e:
        import traceback; traceback.print_exc()
        SHAP_STATUS = f"failed: {e}"
print("SHAP status:", SHAP_STATUS)

# Frequency-domain explanation figure (Figure 14), now on a *tampered* test image with its true mask
Xt_f, _, Mt_f = collect_test("tampered")
x_sample = Xt_f[:1].to(DEVICE)
with torch.no_grad():
    tamper_map = torch.sigmoid(model(x_sample)["mask_logits"])[0, 0].float().cpu().numpy()
freq_stack = FFTBranch.to_frequency_stack(x_sample)[0].cpu().numpy()
rgb_img = (x_sample[0].permute(1, 2, 0).cpu().numpy() * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)
fig, axes = plt.subplots(1, 5, figsize=(22, 5))
for ax, im, title, cm in [(axes[0], rgb_img, "Tampered MRI", None), (axes[1], freq_stack[0], "FFT magnitude", "inferno"),
                          (axes[2], freq_stack[2], "High-frequency residual", "inferno"),
                          (axes[3], Mt_f[0, 0].numpy(), "Ground-truth mask", "gray"),
                          (axes[4], tamper_map, "Predicted tamper probability", "hot")]:
    ax.imshow(im, cmap=cm, **({"vmin": 0, "vmax": 1} if title.startswith(("Ground", "Predicted")) else {}))
    ax.set_title(title); ax.axis("off")
plt.tight_layout()
plt.savefig(Path(cfg.root, "figures", "figure14_frequency.png"), dpi=300)
plt.show()
""")

# ---------------------------------------------------------------- 79: seeded noise
expect(79, "def add_gaussian_noise(img, sigma=15):")
EDIT[79] = [("def add_gaussian_noise(img, sigma=15):\n    noise = rng.normal(0, sigma, img.shape)",
             "_noise_rng = np.random.default_rng(cfg.seed)\n"
             "def add_gaussian_noise(img, sigma=15):\n    noise = _noise_rng.normal(0, sigma, img.shape)"),
            ("    subset = tamper_df[tamper_df.split == \"test\"].sample(",
             "    global _noise_rng\n    _noise_rng = np.random.default_rng(cfg.seed)  # same noise draws in every evaluation\n"
             "    subset = tamper_df[tamper_df.split == \"test\"].sample(")]

# ---------------------------------------------------------------- 81: adversarial in pixel space
expect(81, "def fgsm_attack(model, x, y_cls, eps=2/255):")
REPLACE[81] = code(r"""
RUN_ADVERSARIAL = True
# Revision 2: the L-infinity budget is defined in *pixel* space (0-1 scale) and converted per channel to
# the ImageNet-normalized space the model sees; adversarial images are clipped to the valid pixel range.
_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1).to(DEVICE)
_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1).to(DEVICE)
_lo, _hi = (0 - _mean) / _std, (1 - _mean) / _std

def _project(x_adv, x0, eps_n):
    return torch.max(torch.min(torch.max(torch.min(x_adv, x0 + eps_n), x0 - eps_n), _hi), _lo).detach()

def attack(model, x, loss_fn, eps=2/255, alpha=0.5/255, steps=1):
    eps_n, alpha_n = eps / _std, (alpha if steps > 1 else eps) / _std
    x0 = x.clone().detach(); x_adv = x0.clone()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        grad = torch.autograd.grad(loss_fn(model(x_adv)), x_adv)[0]
        x_adv = _project(x_adv.detach() + alpha_n * grad.sign(), x0, eps_n)
    return x_adv

ADV_EPS, PGD_ALPHA, PGD_STEPS = 2/255, 0.5/255, 10
adv_results = {}
if RUN_ADVERSARIAL:
    model.eval()
    # (a) Classification head, all test images
    c_clean = c_fgsm = c_pgd = n = 0
    for b in test_loader:
        x, y = b["image"].to(DEVICE), b["cls_label"].to(DEVICE)
        lf = lambda out: cls_criterion(out["cls_logits"], y)
        xf = attack(model, x, lf, ADV_EPS, steps=1); xp = attack(model, x, lf, ADV_EPS, PGD_ALPHA, PGD_STEPS)
        with torch.no_grad():
            c_clean += (model(x)["cls_logits"].argmax(1) == y).sum().item()
            c_fgsm += (model(xf)["cls_logits"].argmax(1) == y).sum().item()
            c_pgd += (model(xp)["cls_logits"].argmax(1) == y).sum().item()
        n += y.numel()
    adv_results["classification"] = {"n": n, "clean_acc": c_clean / n, "fgsm_acc": c_fgsm / n, "pgd_acc": c_pgd / n}
    # (b) Tamper head, evasion attack on tampered test images (attacker pushes towards "authentic")
    thr = CALIBRATED_TAMPER_THRESHOLD
    d_clean = d_fgsm = d_pgd = m = 0
    for b in test_loader:
        sel = b["tamper_label"] == 1
        if sel.sum() == 0:
            continue
        x = b["image"][sel].to(DEVICE); ones = torch.ones(x.shape[0], device=DEVICE)
        lf = lambda out: F.binary_cross_entropy_with_logits(out["tamper_logits"], ones)
        xf = attack(model, x, lf, ADV_EPS, steps=1); xp = attack(model, x, lf, ADV_EPS, PGD_ALPHA, PGD_STEPS)
        with torch.no_grad():
            d_clean += (torch.sigmoid(model(x)["tamper_logits"]) > thr).sum().item()
            d_fgsm += (torch.sigmoid(model(xf)["tamper_logits"]) > thr).sum().item()
            d_pgd += (torch.sigmoid(model(xp)["tamper_logits"]) > thr).sum().item()
        m += x.shape[0]
    adv_results["tamper_detection_recall"] = {"n": m, "clean": d_clean / max(m, 1), "fgsm": d_fgsm / max(m, 1), "pgd": d_pgd / max(m, 1)}
    adv_results["settings"] = {"eps_pixel": ADV_EPS, "pgd_alpha_pixel": PGD_ALPHA, "pgd_steps": PGD_STEPS}
    print("Adversarial robustness (L-inf, pixel-space eps = 2/255):")
    print(json.dumps(adv_results, indent=2))
    save_result("adversarial", adv_results)
""")

# ---------------------------------------------------------------- 83: baselines with early stopping
expect(83, "def build_classifier_baseline(name):")
REPLACE[83] = code(r"""
def build_classifier_baseline(timm_name):
    return timm.create_model(timm_name, pretrained=True, num_classes=len(CLASS_NAMES)).to(DEVICE)

BASELINE_NAMES = ({"convnext_tiny": BACKBONE_CNN, "resnet": "resnet18"} if SMOKE_TEST else {
    "resnet50": "resnet50", "densenet121": "densenet121", "efficientnet_b0": "efficientnet_b0",
    "swin_tiny": "swin_tiny_patch4_window7_224", "convnext_tiny": "convnext_tiny"})

RUN_BASELINES = True
baseline_rows = []
if RUN_BASELINES:
    for model_name, timm_name in BASELINE_NAMES.items():
        row = load_result(f"baseline_{model_name}")
        if row is None:
            print(f"Training baseline: {model_name} (early stopping, same protocol as SecureMed-XAI) ...")
            bmodel = build_classifier_baseline(timm_name)
            info = train_resumable(bmodel, f"baseline_{model_name}", classifier_loss, train_loader, val_loader)
            y_true_b, prob_b = predict_classifier(bmodel, test_loader)
            row = {"model": model_name, **cls_metrics(y_true_b, prob_b), "best_epoch": info["best_epoch"],
                   "cls_correct": (prob_b.argmax(1) == y_true_b).astype(int).tolist()}
            save_result(f"baseline_{model_name}", row)
            del bmodel
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        n_b, n_s, p = mcnemar_exact(row["cls_correct"], main_cls_correct)
        row.update({"mcnemar_baseline_only_correct": n_b, "mcnemar_secmed_only_correct": n_s, "mcnemar_p": p})
        baseline_rows.append({k: v for k, v in row.items() if k != "cls_correct"})

baseline_rows.append({"model": "SecureMed-XAI (proposed)", **classification_results})
baseline_df = pd.DataFrame(baseline_rows)
print("\nTABLE 5 — Baseline classification performance (same split, same early stopping)")
print(baseline_df.to_string(index=False))
baseline_df.to_csv(Path(cfg.root, "tables", "table5_baselines_full.csv"), index=False)
""")

# ---------------------------------------------------------------- 85: proper ablation
expect(85, "class AblationModel(nn.Module):")
REPLACE[85] = code(r"""
RUN_ABLATION = True

class AblationModel(nn.Module):
    # Same heads and loss as SecureMed-XAI; branches and fusion vary. The mask decoder uses the
    # ConvNeXt spatial skip connection whenever the ConvNeXt branch is present.
    def __init__(self, use_convnext=True, use_swin=True, use_fft=True, fusion="acaff", use_mask_head=True):
        super().__init__()
        dims, self.branch_names = [], []
        self.cnn = self.tf = self.fft = None
        if use_convnext:
            self.cnn, d, _ = make_backbone(BACKBONE_CNN); dims.append(d); self.branch_names.append("convnext"); self.cnn_dim = d
        if use_swin:
            self.tf, d, _ = make_backbone(BACKBONE_TF); dims.append(d); self.branch_names.append("swin")
        if use_fft:
            self.fft = FFTBranch(256); dims.append(256); self.branch_names.append("fft")
        self.fusion = fusion if len(dims) > 1 else "single"
        if self.fusion == "acaff":
            self.fuse = ACAFF(dims, common_dim=512)
        else:  # concatenation (or single branch) -> linear projection
            self.fuse = nn.Sequential(nn.Linear(sum(dims), 512), nn.LayerNorm(512))
        self.cls_head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(256, len(CLASS_NAMES)))
        self.tamper_head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(128, 1))
        self.mask_decoder = (MaskDecoder(in_dim=512, skip_dim=(self.cnn_dim if use_convnext else None), image_size=IMG_SIZE)
                             if use_mask_head else None)

    def forward(self, x):
        feats, fmap = [], None
        if self.cnn is not None:
            fmap = self.cnn.forward_features(x); feats.append(self.cnn.forward_head(fmap))
        if self.tf is not None:
            feats.append(self.tf(x))
        if self.fft is not None:
            feats.append(self.fft(x))
        fused = self.fuse(feats)[0] if self.fusion == "acaff" else self.fuse(torch.cat(feats, dim=1))
        out = {"cls_logits": self.cls_head(fused), "tamper_logits": self.tamper_head(fused).squeeze(-1)}
        out["mask_logits"] = self.mask_decoder(fused, fmap) if self.mask_decoder is not None else None
        return out

ABLATION_CONFIGS = {
    "A_convnext_only":          dict(use_convnext=True,  use_swin=False, use_fft=False),
    "B_swin_only":              dict(use_convnext=False, use_swin=True,  use_fft=False),
    "C_fft_only":               dict(use_convnext=False, use_swin=False, use_fft=True),
    "D_convnext_fft":           dict(use_convnext=True,  use_swin=False, use_fft=True),
    "E_convnext_swin":          dict(use_convnext=True,  use_swin=True,  use_fft=False),
    "F_swin_fft":               dict(use_convnext=False, use_swin=True,  use_fft=True),
    "G_all_concat":             dict(use_convnext=True,  use_swin=True,  use_fft=True, fusion="concat"),
    "J_all_acaff_no_mask_head": dict(use_convnext=True,  use_swin=True,  use_fft=True, use_mask_head=False),
}
ABLATION_CONFIGS_TO_RUN = ["A_convnext_only", "J_all_acaff_no_mask_head"] if SMOKE_TEST else list(ABLATION_CONFIGS)

ablation_rows = []
if RUN_ABLATION:
    full_eval = load_result("ablation_H_full_secmedxai")
    if full_eval is None:
        full_eval = evaluate_multitask(model, val_loader, test_loader); full_eval["branches"] = "convnext+swin+fft (ACAFF, = main model)"
        save_result("ablation_H_full_secmedxai", full_eval)
    for name in ABLATION_CONFIGS_TO_RUN:
        res = load_result(f"ablation_{name}")
        if res is None:
            print(f"Ablation config: {name}")
            variant = AblationModel(**ABLATION_CONFIGS[name]).to(DEVICE)
            info = train_resumable(variant, f"abl_{name}", multitask_loss, train_loader, val_loader)
            res = evaluate_multitask(variant, val_loader, test_loader)
            res.update({"branches": "+".join(variant.branch_names) + f" ({variant.fusion})", "best_epoch": info["best_epoch"]})
            save_result(f"ablation_{name}", res)
            del variant
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        _, _, p = mcnemar_exact(res["cls_correct"], full_eval["cls_correct"])
        ablation_rows.append({"config": name, **{k: v for k, v in res.items() if k != "cls_correct"}, "mcnemar_p_vs_full": p})
    ablation_rows.append({"config": "H_full_secmedxai", **{k: v for k, v in full_eval.items() if k != "cls_correct"}, "mcnemar_p_vs_full": float("nan")})
    ablation_df = pd.DataFrame(ablation_rows)
    cols = ["config", "branches", "cls_accuracy", "cls_macro_f1", "cls_mcc", "tamper_f1", "tamper_roc_auc", "loc_iou", "loc_dice", "mcnemar_p_vs_full"]
    print("TABLE 8 — Ablation study (identical multi-task training and early stopping)")
    print(ablation_df[cols].to_string(index=False))
    ablation_df.to_csv(Path(cfg.root, "tables", "table8_ablation.csv"), index=False)
""")

# ---------------------------------------------------------------- 87: proper CV
expect(87, "RUN_CV = True")
REPLACE[87] = code(r"""
RUN_CV = True
N_FOLDS = 2 if SMOKE_TEST else 5
from sklearn.model_selection import StratifiedGroupKFold
from scipy.stats import ttest_rel, wilcoxon

cv_rows = []
if RUN_CV:
    # Pool = train+val sources (the test split stays untouched); folds never split a near-duplicate group.
    gid = dict(zip(split_df.source_hash, split_df.group_id))
    pool_auth = tamper_df[(tamper_df.split != "test") & (tamper_df.tampered == 0)].reset_index(drop=True)
    pool_auth["group_id"] = pool_auth.source_hash.map(gid)
    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=cfg.seed)
    for fold, (tr_i, te_i) in enumerate(outer.split(pool_auth, pool_auth["class"], pool_auth["group_id"])):
        res = load_result(f"cv_fold{fold}")
        if res is None:
            print(f"=== CV fold {fold+1}/{N_FOLDS} ===")
            tr_src = pool_auth.iloc[tr_i].reset_index(drop=True)
            inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=cfg.seed + fold)
            itr, iva = next(inner.split(tr_src, tr_src["class"], tr_src["group_id"]))
            role = {**{h: "train" for h in tr_src.iloc[itr].source_hash}, **{h: "val" for h in tr_src.iloc[iva].source_hash},
                    **{h: "test" for h in pool_auth.iloc[te_i].source_hash}}
            fold_meta = tamper_df[tamper_df.split != "test"].copy()
            fold_meta["split"] = fold_meta.source_hash.map(role)
            mk = lambda s, aug, sh: DataLoader(SecureMedDataset(fold_meta, s, augment=aug), batch_size=cfg.batch_size,
                                              shuffle=sh, num_workers=cfg.num_workers, drop_last=(s == "train"))
            f_tr, f_va, f_te = mk("train", True, True), mk("val", False, False), mk("test", False, False)
            res = {"fold": fold, "n_test": len(f_te.dataset)}
            m_full = build_full_model()
            train_resumable(m_full, f"cv{fold}_full", multitask_loss, f_tr, f_va)
            ev = evaluate_multitask(m_full, f_va, f_te)
            res.update({"secmed_acc": ev["cls_accuracy"], "secmed_f1": ev["cls_macro_f1"], "secmed_tamper_f1": ev["tamper_f1"],
                        "secmed_loc_iou": ev["loc_iou"]})
            del m_full
            for bname, tname in [("convnext", BACKBONE_CNN), ("resnet50", "resnet18" if SMOKE_TEST else "resnet50")]:
                bm = build_classifier_baseline(tname)
                train_resumable(bm, f"cv{fold}_{bname}", classifier_loss, f_tr, f_va)
                yt_, pb_ = predict_classifier(bm, f_te); mm = cls_metrics(yt_, pb_)
                res.update({f"{bname}_acc": mm["accuracy"], f"{bname}_f1": mm["macro_f1"]})
                del bm
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
            save_result(f"cv_fold{fold}", res)
        cv_rows.append(res)
    cv_df = pd.DataFrame(cv_rows)
    print("TABLE 13 — Cross-validation (StratifiedGroupKFold, multi-task training per fold)")
    print(cv_df.to_string(index=False))
    cv_df.to_csv(Path(cfg.root, "tables", "table13_cv.csv"), index=False)
    summary_rows = []
    for col in [c for c in cv_df.columns if c.endswith(("_acc", "_f1", "_iou"))]:
        summary_rows.append({"metric": col, "mean": cv_df[col].mean(), "sd": cv_df[col].std(ddof=1)})
    print(pd.DataFrame(summary_rows).to_string(index=False))
    stat_rows = []
    for other in ["convnext", "resnet50"]:
        for metric in ["acc", "f1"]:
            a, b = cv_df[f"secmed_{metric}"].values, cv_df[f"{other}_{metric}"].values
            try:
                p_t = ttest_rel(a, b).pvalue
            except Exception:
                p_t = float("nan")
            try:
                p_w = wilcoxon(a, b).pvalue
            except Exception:
                p_w = float("nan")
            stat_rows.append({"comparison": f"SecureMed-XAI vs {other}", "metric": metric, "mean_diff": float(np.mean(a - b)),
                              "paired_t_p": p_t, "wilcoxon_p": p_w, "n_folds": len(a)})
    stats_df = pd.DataFrame(stat_rows)
    print("TABLE 14 — Paired tests across folds (note: with 5 folds the smallest attainable two-sided Wilcoxon p is 0.0625)")
    print(stats_df.to_string(index=False))
    stats_df.to_csv(Path(cfg.root, "tables", "table14_statistics.csv"), index=False)
    save_result("cv_summary", {"folds": cv_rows, "summary": summary_rows, "tests": stat_rows})
""")

# ---------------------------------------------------------------- 93: MC-dropout significance
expect(93, "RUN_MC_DROPOUT = True")
APPEND_93 = r"""

if RUN_MC_DROPOUT and len(unc_tampered) and len(unc_authentic):
    from scipy.stats import mannwhitneyu
    mc_p = mannwhitneyu(unc_tampered, unc_authentic, alternative="greater").pvalue
    try:
        mc_auc = roc_auc_score(np.array(is_tampered), np.array(uncertainties))
    except Exception:
        mc_auc = float("nan")
    print(f"Mann-Whitney U (tampered > authentic) p = {mc_p:.4g}; ROC-AUC of MC-dropout variance as a tamper score = {mc_auc:.4f}")
    save_result("mc_dropout", {"passes": N_MC_PASSES, "mean_tampered": float(unc_tampered.mean()),
                               "mean_authentic": float(unc_authentic.mean()), "mannwhitney_p": float(mc_p), "roc_auc": float(mc_auc)})
"""

# ---------------------------------------------------------------- 95: env info
expect(95, "env_info = {")
EDIT[95] = [('    "fast_mode": FAST_MODE,', '    "fast_mode": FAST_MODE,\n    "smoke_test": SMOKE_TEST,\n    "split_hash": SPLIT_HASH,\n'
             '    "backbones": [BACKBONE_CNN, BACKBONE_TF],\n    "shap_method": SHAP_METHOD,\n'
             '    "pip_freeze": __import__("subprocess").run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines(),')]

# ---------------------------------------------------------------- 97: honest summary
expect(97, "Grad-CAM: generated (Figure 11)")
EDIT[97] = [("  Grad-CAM: generated (Figure 11)", "  Grad-CAM: {GRADCAM_STATUS}"),
            ("  SHAP: {'computed on ' + str(min(SHAP_SAMPLE_SIZE, cfg.batch_size)) + ' samples' if RUN_SHAP else 'skipped'}",
             "  SHAP: {SHAP_STATUS} ({SHAP_METHOD})"),
            ("Data leakage:\n  {'PASSED' if leak_ok else 'FAILED'}",
             "Data leakage:\n  Exact-hash / tamper-derivative check: {'PASSED' if leak_ok else 'FAILED'}\n"
             "  Near-duplicate groups spanning splits: 0 (group-aware split, asserted when the split is built)\n\n"
             "Ablation / CV:\n  Ablation configs completed: {len(ablation_rows) if 'ablation_rows' in dir() else 0}\n"
             "  CV folds completed: {len(cv_rows) if 'cv_rows' in dir() else 0}")]

# ---------------------------------------------------------------- 99: export to Drive
expect(99, 'zip_path = Path(cfg.root, "SecureMed_XAI_Results.zip")')
EDIT[99] = [('zip_path = Path(cfg.root, "SecureMed_XAI_Results.zip")',
             '# Keep only the main checkpoint; per-experiment results are already saved as JSON.\n'
             'for _f in (PERSIST / "checkpoints").glob("*.pth"):\n'
             '    if _f.name != "main_best.pth":\n'
             '        _f.unlink()\n'
             'zip_path = PERSIST / "SecureMed_XAI_v2_Results.zip"'),
            ('    for d in ["tables", "figures", "final_results", "statistics", "metadata"]:',
             '    for f in (PERSIST / "results").rglob("*"):\n        if f.is_file():\n            zf.write(f, arcname=str(Path("results") / f.name))\n'
             '    for d in ["tables", "figures", "final_results", "statistics", "metadata"]:')]

# ---------------------------------------------------------------- 101: report wording
expect(101, "Adaptive Cross-Attention Feature Fusion (ACAFF)")
EDIT[101] = [("Adaptive Cross-Attention Feature Fusion (ACAFF)", "Adaptive Attention-weighted Feature Fusion (ACAFF)"),
             ("Grad-CAM generated for all classes (Figure 11); SHAP computed on a stratified subset\n({'RUN_SHAP=True' if RUN_SHAP else 'skipped'}); frequency-domain explanations shown in Figure 14.",
              "Grad-CAM: {GRADCAM_STATUS}. SHAP: {SHAP_STATUS} ({SHAP_METHOD}). Frequency-domain explanation in Figure 14."),
             ("`shreyag1103/brain-mri-scans-for-brain-tumor-classification`, validated, de-duplicated (SHA-256 +\nperceptual hash), and split 70/15/15 (stratified, seed={cfg.seed}) before any synthetic",
              "`shreyag1103/brain-mri-scans-for-brain-tumor-classification` (a re-upload of the Testing split of\nNickparvar's Brain Tumor MRI Dataset), validated, de-duplicated (SHA-256), and split 70/15/15\n(stratified and near-duplicate-group-aware, seed={cfg.seed}) before any synthetic")]

# ================================================================ build
new_cells = []
for i, c in enumerate(cells):
    c = copy.deepcopy(c)
    if i in REPLACE:
        c = REPLACE[i]
    elif i in EDIT:
        s = "".join(c["source"])
        for old, new in EDIT[i]:
            assert old in s, f"cell {i}: {old[:70]!r} not found"
            s = s.replace(old, new)
        c["source"] = s.splitlines(keepends=True)
    if i == 61:
        c["source"] = ("".join(c["source"]) + APPEND_61).splitlines(keepends=True)
    if i == 93:
        c["source"] = ("".join(c["source"]) + APPEND_93).splitlines(keepends=True)
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
    new_cells.append(c)
    for extra in INSERT_AFTER.get(i, []):
        new_cells.append(extra)

nb2 = copy.deepcopy(nb); nb2["cells"] = new_cells
nb2.setdefault("metadata", {})["accelerator"] = "GPU"
json.dump(nb2, open(DST, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", DST, "cells:", len(new_cells))
