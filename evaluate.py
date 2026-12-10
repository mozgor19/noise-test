"""
Hattın 4. adımı: tüm yöntemler aynı fonksiyonlarla, aynı anda ölçülür (run_pipeline.m'den sonra).

Veri setleri (prepare_data.py → data/<ds>/):
  imagenet    sınıflandırma: ImageNet ağırlıklı ResNet-18 (ince ayar yok)  + piksel metrikleri
  caltech256  sınıflandırma: Caltech-256'ya ince ayarlı ResNet-18 (train_caltech.py) + piksel metrikleri
  cbsd68, div2k_valid   yalnız piksel metrikleri

Metrikler (görsel başına hesaplanıp ortalanır):
  PSNR (dB, RGB, MSE=0 ise 100'e sabitlenir), SSIM (RGB, data_range=255), MAE, RMSE
  Piksel Precision / Recall / F1:
    bozuk piksel   = gürültülü görselde en az bir kanalı orijinalden farklı olan piksel (kanal bazlı imnoise)
    düzeltilmiş    = çıktının tüm kanalları orijinale <= RESTORE_THR yakın
    TP = bozuk & düzeltilmiş, FN = bozuk & düzeltilmemiş, FP = temiz & bozulmuş (yöntem zarar vermiş)
  Top1-Acc%: sınıflandırıcının gerçek etikete göre top-1 doğruluğu (+ %95 Wilson aralığı).
  Kurtarma%: (Acc_yöntem − Acc_gürültülü) / (Acc_temiz − Acc_gürültülü) — gürültünün yok ettiği doğruluğun
             ne kadarının geri kazanıldığı. "Clean" satırı temiz görsellerin doğruluğudur (Seviye 0).

Kullanım:
  python evaluate.py                         # hazır olan tüm veri setleri
  python evaluate.py --datasets imagenet
Çıktılar: results/summary.csv, results/per_image.csv (stats.py girdisi), results/curves.{png,pdf}
Varsayılan cihaz CPU (bu makinede GPU kullanımı WSL'i çökertiyor); --device cuda ile değiştirilebilir.
"""
import os, glob, argparse, multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
NOISE_LEVELS = [10, 30, 50, 70, 90]
RESTORE_THR = 10
PSNR_CAP = 100.0

METHODS = ["Noisy", "SMF", "AMF", "MDBUTMF", "DAMF", "EMPR", "HDMR"]
DATASETS = {  # anahtar: sınıflandırıcı (None = yalnız piksel metrikleri)
    "imagenet": "imagenet",
    "caltech256": "caltech256",
    "cbsd68": None,
    "div2k_valid": None,
}
CALTECH_WEIGHTS = os.path.join(ROOT, "weights", "resnet18_caltech256.pth")

METRIC_COLS = ["PSNR(dB)", "SSIM", "MAE", "RMSE", "Precision", "Recall", "F1"]


def method_dir(ds, method, lv):
    return os.path.join(DATA, ds, f"noisy_{lv}" if method == "Noisy" else f"{method}_{lv}")

def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))

def image_metrics(paths):
    orig_p, noisy_p, out_p = paths
    clean, noisy, out = load_rgb(orig_p), load_rgb(noisy_p), load_rgb(out_p)
    if not (clean.shape == noisy.shape == out.shape):
        raise ValueError(f"Boyut uyuşmazlığı: {orig_p} {clean.shape}, {noisy_p} {noisy.shape}, {out_p} {out.shape}")

    diff = out.astype(np.float64) - clean.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    psnr = PSNR_CAP if mse == 0 else min(PSNR_CAP, 10 * np.log10(255.0 ** 2 / mse))
    ssim = float(structural_similarity(clean, out, data_range=255, channel_axis=2))
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(mse))

    corrupted = (noisy != clean).any(axis=2)
    restored = (np.abs(diff) <= RESTORE_THR).all(axis=2)
    tp = int(np.sum(corrupted & restored))
    fn = int(np.sum(corrupted & ~restored))
    fp = int(np.sum(~corrupted & ~restored))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return psnr, ssim, mae, rmse, prec, rec, f1


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


class Classifier:
    """Girdi zaten 224×224 (prepare_data.py ön işlemesi); burada yalnız tensöre çevirip normalize edilir."""
    def __init__(self, kind, device):
        import torch
        from torchvision import models, transforms as T
        self.torch = torch
        self.device = torch.device(device)
        if kind == "imagenet":
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            from train_caltech import build_model
            if not os.path.exists(CALTECH_WEIGHTS):
                raise FileNotFoundError(f"{CALTECH_WEIGHTS} yok: önce train_caltech.py çalıştırılmalı")
            model = build_model()
            model.load_state_dict(torch.load(CALTECH_WEIGHTS, map_location="cpu"))
        self.model = model.to(self.device).eval()
        self.tf = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def predict(self, paths, bs=128):
        preds = []
        with self.torch.no_grad():
            for i in range(0, len(paths), bs):
                imgs = [Image.open(p).convert("RGB") for p in paths[i:i+bs]]
                if any(im.size != (224, 224) for im in imgs):
                    raise ValueError("Sınıflandırma girdisi 224×224 olmalı (prepare_data.py)")
                x = self.torch.stack([self.tf(im) for im in imgs])
                preds.append(self.model(x.to(self.device)).argmax(1).cpu().numpy())
        return np.concatenate(preds) if preds else np.array([], dtype=int)


def acc_row(row, correct):
    k, n = int(np.sum(correct)), len(correct)
    lo, hi = wilson(k, n)
    row.update({"Top1-Acc%": 100.0 * k / n, "CI95-alt": lo, "CI95-üst": hi})


def evaluate_dataset(key, pool, clf):
    clean_dir = os.path.join(DATA, key, "clean")
    origs = sorted(glob.glob(os.path.join(clean_dir, "*.png")))
    stems = [os.path.splitext(os.path.basename(p))[0] for p in origs]
    orig_by_stem = dict(zip(stems, origs))
    print(f"\n[{key}] {len(stems)} temiz görsel", flush=True)

    rows, per_image, problems = [], [], []
    labels = None
    if clf:
        lab = pd.read_csv(os.path.join(DATA, key, "labels.csv"), dtype={"img": str}).set_index("img")["label"]
        labels = lab.loc[stems].to_numpy()
        pos = {s: i for i, s in enumerate(stems)}
        correct = clf.predict(origs) == labels
        row = {"Dataset": key, "Yöntem": "Clean", "Seviye": 0, "n": len(stems), "eksik": 0}
        acc_row(row, correct)
        rows.append(row)
        per_image += [{"Dataset": key, "Yöntem": "Clean", "Seviye": 0, "img": s, "Top1": float(c)}
                      for s, c in zip(stems, correct)]
        print(f"  Clean      : Acc={row['Top1-Acc%']:5.2f}", flush=True)

    for lv in NOISE_LEVELS:
        noisy_dir = method_dir(key, "Noisy", lv)
        for method in METHODS:
            folder = method_dir(key, method, lv)
            if not os.path.isdir(folder):
                problems.append(f"{key} {method} %{lv}: klasör yok")
                continue
            tasks, used = [], []
            for s in stems:
                out_p, noisy_p = os.path.join(folder, s + ".png"), os.path.join(noisy_dir, s + ".png")
                if os.path.exists(out_p) and os.path.exists(noisy_p):
                    tasks.append((orig_by_stem[s], noisy_p, out_p))
                    used.append(s)
            missing = len(stems) - len(tasks)
            if missing:
                problems.append(f"{key} {method} %{lv}: {missing} görsel eksik")
            if not tasks:
                continue

            m = np.array(list(pool.map(image_metrics, tasks, chunksize=8)))
            row = {"Dataset": key, "Yöntem": method, "Seviye": lv, "n": len(tasks), "eksik": missing}
            row.update(dict(zip(METRIC_COLS, m.mean(axis=0))))
            if clf:
                correct = clf.predict([t[2] for t in tasks]) == labels[[pos[s] for s in used]]
                acc_row(row, correct)
            else:
                correct = np.full(len(tasks), np.nan)
            rows.append(row)
            for s, mi, c in zip(used, m, correct):
                per_image.append({"Dataset": key, "Yöntem": method, "Seviye": lv, "img": s,
                                  **dict(zip(METRIC_COLS, mi)), "Top1": float(c)})
            print(f"  {method:8s} %{lv}: n={len(tasks):4d}  PSNR={row['PSNR(dB)']:6.2f}  SSIM={row['SSIM']:.4f}"
                  f"  F1={row['F1']:.4f}  Acc={row.get('Top1-Acc%', np.nan):5.2f}", flush=True)
    return rows, per_image, problems


def add_recovery(summary):
    """Kurtarma% = (Acc_yöntem − Acc_gürültülü) / (Acc_temiz − Acc_gürültülü), aynı veri seti ve seviyede."""
    summary["Kurtarma%"] = np.nan
    for ds, g in summary[summary["Top1-Acc%"].notna()].groupby("Dataset"):
        clean = g.loc[g["Yöntem"] == "Clean", "Top1-Acc%"]
        if clean.empty:
            continue
        for lv in NOISE_LEVELS:
            noisy = g.loc[(g["Yöntem"] == "Noisy") & (g["Seviye"] == lv), "Top1-Acc%"]
            if noisy.empty:
                continue
            idx = g.index[g["Seviye"] == lv]
            gap = clean.iloc[0] - noisy.iloc[0]
            if gap <= 0:
                continue
            summary.loc[idx, "Kurtarma%"] = 100 * (summary.loc[idx, "Top1-Acc%"] - noisy.iloc[0]) / gap
    return summary


def plot(summary, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(summary["Dataset"].unique())
    metrics = ["PSNR(dB)", "SSIM", "Top1-Acc%"]
    fig, axes = plt.subplots(len(keys), 3, figsize=(18, 4.5 * len(keys)), squeeze=False)
    colors = plt.cm.tab10.colors
    for r, key in enumerate(keys):
        sub = summary[summary["Dataset"] == key]
        for c, metric in enumerate(metrics):
            ax = axes[r, c]
            if sub[metric].isna().all():
                ax.axis("off")
                continue
            for i, method in enumerate(METHODS):
                s = sub[sub["Yöntem"] == method].sort_values("Seviye")
                ax.plot(s["Seviye"], s[metric], marker="o", color=colors[i % 10],
                        linestyle="--" if method == "Noisy" else "-", label=method)
            clean = sub.loc[sub["Yöntem"] == "Clean", metric]
            if metric == "Top1-Acc%" and len(clean):
                ax.axhline(clean.iloc[0], color="k", linestyle=":", label="Clean")
            ax.set(title=f"{key} — {metric}", xlabel="Gürültü Seviyesi (%)", ylabel=metric, xticks=NOISE_LEVELS)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"curves.{ext}"), dpi=150, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", choices=list(DATASETS),
                    default=[k for k in DATASETS if glob.glob(os.path.join(DATA, k, "clean", "*.png"))])
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    all_rows, all_per_image, all_problems = [], [], []
    # spawn: sınıflandırıcı CUDA'yı başlatırsa fork güvenli değil
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for key in args.datasets:
            clf = Classifier(DATASETS[key], args.device) if DATASETS[key] else None
            rows, per_image, problems = evaluate_dataset(key, pool, clf)
            all_rows += rows
            all_per_image += per_image
            all_problems += problems

    summary = add_recovery(pd.DataFrame(all_rows))
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    pd.DataFrame(all_per_image).to_csv(os.path.join(args.out, "per_image.csv"), index=False)
    plot(summary, args.out)

    print(f"\nÇıktılar: {os.path.relpath(args.out, ROOT)}/")
    if all_problems:
        print("\n⚠ EKSİKLER:\n  " + "\n  ".join(all_problems))
    else:
        print("Eksik yok: tüm yöntem/seviye klasörleri tam.")


if __name__ == "__main__":
    main()
