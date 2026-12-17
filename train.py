"""Step 3: transfer learning, case vs control.

For each model (ResNet50, VGG16, EfficientNet) and each data fraction
(10% .. 60% by default):
  * a random, label-stratified fraction of PATIENTS (default; see --split-by)
    is taken for training; that part is split again into train / validation
    (--val-ratio); every remaining patient is the test set,
  * an ImageNet-pretrained network is loaded, every layer is frozen and only
    the last (classification) layer is replaced and trained,
  * training images get random rotation / translation (--rotation, --translate),
  * the best epoch on the validation set (AUC) is kept.

Outputs in --out:
  results.csv                       one row per (views, model, fraction, repeat):
                                    test AUC (+95% bootstrap CI), sensitivity,
                                    specificity at two thresholds, sizes
  features_<views>_<model>_f<frac>_r<rep>.csv one row per image (train, val AND test):
                                    sample_id, patient_id, view, label, split,
                                    prob, then f0..fN = the vector that goes INTO
                                    the last layer (penultimate features:
                                    2048 for ResNet50, 4096 for VGG16,
                                    1280 for EfficientNet-B0)
  head_<model>_f<frac>_r<rep>.pt    the trained last-layer weights
  splits_<model>_f<frac>_r<rep>.csv which sample went to which split

Example
  python train.py --manifest /path/work_cpr_flipped/manifest.csv --out runs/cpr \
      --models resnet50,vgg16,efficientnet_b0 --fractions 0.1,0.2,0.3,0.4,0.5,0.6 \
      --rotation 10 --translate 0.05 --repeats 3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2 as T

from common import load_gray

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# --------------------------------------------------------------------------- data
def load_cache(paths, size_hw):
    """Load every image once, resized, kept in memory as float16 (1 x H x W)."""
    cache = []
    t0 = time.time()
    for i, p in enumerate(paths):
        arr = torch.from_numpy(load_gray(p))[None, None]
        arr = F.interpolate(arr, size=size_hw, mode="bilinear", antialias=True, align_corners=False)
        cache.append(arr[0].half())
        if (i + 1) % 200 == 0:
            print(f"  loaded {i + 1}/{len(paths)} images ({time.time() - t0:.0f}s)")
    return cache


class MammoDataset(Dataset):
    def __init__(self, cache, labels, augment=None):
        self.cache, self.labels, self.augment = cache, labels, augment

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, i):
        x = self.cache[i].float()
        if self.augment is not None:
            x = self.augment(x)
        x = x.expand(3, -1, -1)  # grayscale -> 3 channels for ImageNet models
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x, torch.tensor(self.labels[i], dtype=torch.float32)


def split_indices(man, frac, val_ratio, seed, by):
    """Return train, val, test index arrays (positions in man)."""
    if by == "patient":
        pats = man.groupby("patient_id").label.first()
        tr_pats, te_pats = train_test_split(pats.index.values, train_size=frac,
                                            stratify=pats.values, random_state=seed)
        trv = pats.loc[tr_pats]
        tr_pats, va_pats = train_test_split(trv.index.values, test_size=val_ratio,
                                            stratify=trv.values, random_state=seed)
        pid = man.patient_id.values
        return (np.where(np.isin(pid, tr_pats))[0], np.where(np.isin(pid, va_pats))[0],
                np.where(np.isin(pid, te_pats))[0])
    idx = np.arange(len(man))
    y = man.label.values
    tr, te = train_test_split(idx, train_size=frac, stratify=y, random_state=seed)
    tr, va = train_test_split(tr, test_size=val_ratio, stratify=y[tr], random_state=seed)
    return tr, va, te


# --------------------------------------------------------------------------- models
def build_model(name, pretrained):
    """ImageNet model with everything frozen and a new 1-output last layer."""
    weights = "DEFAULT" if pretrained else None
    model = models.get_model(name, weights=weights)
    for p in model.parameters():
        p.requires_grad = False
    if name.startswith("resnet"):
        parent, key = model, "fc"
    elif name.startswith("vgg"):
        parent, key = model.classifier, "6"
    elif name.startswith("efficientnet") or name.startswith("mobilenet"):
        parent, key = model.classifier, str(len(model.classifier) - 1)
    elif name.startswith("densenet"):
        parent, key = model, "classifier"
    else:
        raise ValueError(f"Don't know where the last layer of {name} is")
    old = getattr(parent, key) if not key.isdigit() else parent[int(key)]
    head = nn.Linear(old.in_features, 1)  # new layer: trainable
    if key.isdigit():
        parent[int(key)] = head
    else:
        setattr(parent, key, head)
    return model, head


# --------------------------------------------------------------------------- metrics
def sens_spec(y, prob, thr):
    pred = prob >= thr
    tp = np.sum(pred & (y == 1)); fn = np.sum(~pred & (y == 1))
    tn = np.sum(~pred & (y == 0)); fp = np.sum(pred & (y == 0))
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return sens, spec


def youden_threshold(y, prob):
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, prob)
    return float(thr[np.argmax(tpr - fpr)])


def safe_auc(y, prob):
    return roc_auc_score(y, prob) if len(np.unique(y)) == 2 else float("nan")


def bootstrap_auc_ci(y, prob, groups, n, seed):
    """95% CI for AUC, resampling patients (groups) with replacement."""
    if n <= 0 or len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    by_g = {g: np.where(groups == g)[0] for g in ug}
    aucs = []
    for _ in range(n):
        idx = np.concatenate([by_g[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], prob[idx]))
    return (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))) if aucs else (float("nan"),) * 2


# --------------------------------------------------------------------------- train / predict
@torch.no_grad()
def predict(model, head, loader, device):
    feats, probs = [], []
    captured = {}
    hook = head.register_forward_hook(lambda m, inp, out: captured.__setitem__("f", inp[0].detach()))
    model.eval()
    for x, _ in loader:
        out = model(x.to(device)).squeeze(1)
        probs.append(torch.sigmoid(out).float().cpu())
        feats.append(captured["f"].float().cpu())
    hook.remove()
    return torch.cat(probs).numpy(), torch.cat(feats).numpy()


def train_one(model, head, tr_loader, va_loader, y_va, args, device):
    n_pos = sum(tr_loader.dataset.labels); n_neg = len(tr_loader.dataset.labels) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_state, bad = -np.inf, None, 0
    for ep in range(1, args.epochs + 1):
        # Whole net stays in eval mode: frozen BatchNorm statistics, no dropout.
        model.eval()
        tot, n = 0.0, 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x).squeeze(1), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); n += len(y)
        p_va, _ = predict(model, head, va_loader, device)
        auc = safe_auc(y_va, p_va)
        score = auc if not np.isnan(auc) else -float(F.binary_cross_entropy(
            torch.tensor(p_va), torch.tensor(y_va, dtype=torch.float32)))
        print(f"    epoch {ep:3d}  train loss {tot / n:.4f}  val AUC {auc:.3f}")
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"    early stop (no val improvement for {args.patience} epochs)")
                break
    head.load_state_dict(best_state)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", default="resnet50,vgg16,efficientnet_b0",
                    help="torchvision model names, comma separated")
    ap.add_argument("--fractions", default="0.1,0.2,0.3,0.4,0.5,0.6",
                    help="share of data used for train+val; the rest is test")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="share of the train part kept for validation")
    ap.add_argument("--split-by", default="patient", choices=["patient", "image"],
                    help="patient (default): both views of a person stay in the same set")
    ap.add_argument("--repeats", type=int, default=1, help="random splits per fraction")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--view-setups", default="LCC+RCC,LCC,RCC",
                    help="experiments to run, comma separated: LCC+RCC pools both views in one model, "
                         "LCC or RCC trains on that view alone (default all three)")
    ap.add_argument("--img-size", default="512", help="H or H,W after resizing (default 512 -> 512x512)")
    ap.add_argument("--rotation", type=float, default=10.0, help="max random rotation in degrees (0 = off)")
    ap.add_argument("--translate", type=float, default=0.05, help="max random shift as share of size (0 = off)")
    ap.add_argument("--hflip", action="store_true", help="also random horizontal flips (off by default)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--bootstrap", type=int, default=1000, help="bootstrap rounds for the AUC CI (0 = off)")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    ap.add_argument("--no-pretrained", action="store_true", help="random weights; only for testing the code")
    args = ap.parse_args(argv)

    device = (("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
              if args.device == "auto" else args.device)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    full_man = pd.read_csv(args.manifest).reset_index(drop=True)
    y_full = full_man.label.values.astype(int)
    print(f"{len(full_man)} images, {full_man.patient_id.nunique()} patients, "
          f"{int(y_full.sum())} case / {int((1 - y_full).sum())} control images. Device: {device}")

    hw = [int(s) for s in args.img_size.split(",")]
    size_hw = (hw[0], hw[-1])
    print(f"Loading and resizing images to {size_hw} ...")
    full_cache = load_cache(full_man.path.tolist(), size_hw)

    aug = []
    if args.rotation > 0 or args.translate > 0:
        aug.append(T.RandomAffine(degrees=args.rotation, translate=(args.translate, args.translate)))
    if args.hflip:
        aug.append(T.RandomHorizontalFlip())
    augment = T.Compose(aug) if aug else None

    results_path = args.out / "results.csv"
    fractions = [float(f) for f in args.fractions.split(",")]
    for setup in [v.strip().upper() for v in args.view_setups.split(",") if v.strip()]:
        views = setup.split("+")
        keep = full_man.view.isin(views).values
        man = full_man[keep].reset_index(drop=True)
        cache = [c for c, k in zip(full_cache, keep) if k]
        y_all = man.label.values.astype(int)
        if man.empty:
            print(f"\n##### views {setup}: no images, skipped")
            continue
        print(f"\n##### views {setup}: {len(man)} images, {man.patient_id.nunique()} patients")
        for name in [m.strip() for m in args.models.split(",") if m.strip()]:
            for frac in fractions:
                for rep in range(args.repeats):
                    seed = args.seed + rep
                    tag = f"{setup.replace('+', '-')}_{name}_f{int(round(frac * 100)):02d}_r{rep}"
                    tr, va, te = split_indices(man, frac, args.val_ratio, seed, args.split_by)
                    print(f"\n=== {tag}: train {len(tr)}  val {len(va)}  test {len(te)} images")
                    torch.manual_seed(seed)
                    model, head = build_model(name, not args.no_pretrained)
                    model.to(device)

                    def loader(idx, aug_, shuffle):
                        ds = MammoDataset([cache[i] for i in idx], y_all[idx].tolist(), aug_)
                        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                                          num_workers=args.num_workers)

                    t0 = time.time()
                    train_one(model, head, loader(tr, augment, True), loader(va, None, False),
                              y_all[va], args, device)

                    probs, feats = {}, {}
                    for split, idx in (("train", tr), ("val", va), ("test", te)):
                        probs[split], feats[split] = predict(model, head, loader(idx, None, False), device)

                    thr_y = youden_threshold(y_all[va], probs["val"])
                    yt, pt = y_all[te], probs["test"]
                    s05, sp05 = sens_spec(yt, pt, 0.5)
                    sy, spy = sens_spec(yt, pt, thr_y)
                    lo, hi = bootstrap_auc_ci(yt, pt, man.patient_id.values[te], args.bootstrap, seed)
                    row = {
                        "views": setup, "model": name, "fraction": frac, "repeat": rep, "seed": seed,
                        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                        "train_auc": safe_auc(y_all[tr], probs["train"]),
                        "val_auc": safe_auc(y_all[va], probs["val"]),
                        "test_auc": safe_auc(yt, pt), "test_auc_ci_low": lo, "test_auc_ci_high": hi,
                        "test_sens_at_05": s05, "test_spec_at_05": sp05,
                        "youden_threshold_from_val": thr_y,
                        "test_sens_at_youden": sy, "test_spec_at_youden": spy,
                        "rotation": args.rotation, "translate": args.translate,
                        "minutes": round((time.time() - t0) / 60, 2),
                    }
                    print("    TEST  AUC {test_auc:.3f} [{test_auc_ci_low:.3f}-{test_auc_ci_high:.3f}]  "
                          "sens/spec@0.5 {test_sens_at_05:.3f}/{test_spec_at_05:.3f}  "
                          "sens/spec@youden {test_sens_at_youden:.3f}/{test_spec_at_youden:.3f}".format(**row))
                    pd.DataFrame([row]).to_csv(results_path, mode="a", index=False,
                                               header=not results_path.exists())

                    # one file per run: every train / val / test image with label and features
                    parts = []
                    for split, idx in (("train", tr), ("val", va), ("test", te)):
                        meta = man.iloc[idx][["sample_id", "patient_id", "view", "label"]].reset_index(drop=True)
                        meta.insert(4, "split", split)
                        meta.insert(5, "prob", probs[split])
                        f = pd.DataFrame(feats[split], columns=[f"f{i}" for i in range(feats[split].shape[1])])
                        parts.append(pd.concat([meta, f], axis=1))
                    pd.concat(parts).to_csv(args.out / f"features_{tag}.csv", index=False, float_format="%.6g")
                    torch.save(head.state_dict(), args.out / f"head_{tag}.pt")
                    pd.concat([pd.DataFrame({"sample_id": man.sample_id.values[idx], "split": s})
                               for s, idx in (("train", tr), ("val", va), ("test", te))]
                              ).to_csv(args.out / f"splits_{tag}.csv", index=False)

    print(f"\nDone. Summary: {results_path}")


if __name__ == "__main__":
    main()
