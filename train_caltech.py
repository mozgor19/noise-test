"""
Hattın 3. adımı (yalnız Caltech-256): ImageNet ağırlıklı ResNet-18'i temiz Caltech-256 ile ince ayarlar.
Pei ve ark. (TPAMI 2019) "temiz veriyle eğitilmiş sınıflandırıcı" koluna karşılık gelir; gürültülü ya da
filtrelenmiş görsel eğitimde hiç kullanılmaz. ImageNet seti için ince ayar yok (ağırlıklar zaten ImageNet).

Girdi : data/splits/caltech256.csv (prepare_data.py caltech256)
Çıktı : weights/resnet18_caltech256.pth           en iyi doğrulama doğruluğundaki ağırlıklar (evaluate.py okur)
        weights/resnet18_caltech256_last.pth      her epoch sonunda devam noktası (--resume)
        results/training/caltech256_resnet18.csv  epoch günlüğü
Kullanım: python -u train_caltech.py [--resume]
Varsayılan cihaz CPU: bu makinede GPU kullanımı WSL'i çökertiyor.
"""
import os, csv, time, random, argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms as T
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLIT = os.path.join(ROOT, "data", "splits", "caltech256.csv")
W_BEST = os.path.join(ROOT, "weights", "resnet18_caltech256.pth")
W_LAST = os.path.join(ROOT, "weights", "resnet18_caltech256_last.pth")
LOG = os.path.join(ROOT, "results", "training", "caltech256_resnet18.csv")
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class Split(Dataset):
    def __init__(self, split, tf):
        with open(SPLIT) as f:
            self.rows = [(os.path.join(ROOT, r["path"]), int(r["label"])) for r in csv.DictReader(f) if r["split"] == split]
        self.tf = tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        p, y = self.rows[i]
        return self.tf(Image.open(p).convert("RGB")), y


def build_model(n_classes=257):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def run_epoch(model, loader, opt=None):
    model.train(opt is not None)
    loss_sum, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(opt is not None):
        for x, y in loader:
            out = model(x)
            loss = nn.functional.cross_entropy(out, y)
            if opt:
                opt.zero_grad()
                loss.backward()
                opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return loss_sum / n, 100.0 * correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    train_tf = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(), NORM])
    eval_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), NORM])
    train = DataLoader(Split("train", train_tf), a.bs, shuffle=True, num_workers=a.workers, persistent_workers=True)
    val = DataLoader(Split("val", eval_tf), a.bs, num_workers=a.workers, persistent_workers=True)
    print(f"train={len(train.dataset)}  val={len(val.dataset)}  cihaz=CPU  iş parçacığı={torch.get_num_threads()}")

    model = build_model()
    # yeni sınıflandırma katmanı 10× öğrenme oranıyla, gövde ince ayar oranıyla
    head = list(model.fc.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.SGD([{"params": body, "lr": a.lr}, {"params": head, "lr": 10 * a.lr}],
                          momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    start, best = 0, -1.0

    os.makedirs(os.path.dirname(W_BEST), exist_ok=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    if a.resume and os.path.exists(W_LAST):
        ck = torch.load(W_LAST, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng"].cpu()); random.setstate(ck["py_rng"]); np.random.set_state(ck["np_rng"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"Devam: epoch {start + 1}, en iyi val={best:.2f}")
    elif os.path.exists(LOG):
        os.remove(LOG)

    for ep in range(start, a.epochs):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train, opt)
        va_loss, va_acc = run_epoch(model, val)
        sched.step()
        if va_acc > best:
            best = va_acc
            torch.save(model.state_dict(), W_BEST)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng": torch.get_rng_state(), "py_rng": random.getstate(), "np_rng": np.random.get_state(),
                    "epoch": ep, "best": best}, W_LAST)
        new = not os.path.exists(LOG)
        with open(LOG, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"])
            w.writerow([ep + 1, f"{tr_loss:.4f}", f"{tr_acc:.2f}", f"{va_loss:.4f}", f"{va_acc:.2f}", f"{time.time() - t0:.0f}"])
        print(f"epoch {ep + 1:2d}/{a.epochs}  train {tr_loss:.3f}/{tr_acc:5.2f}%  val {va_loss:.3f}/{va_acc:5.2f}%"
              f"  ({time.time() - t0:.0f} s)", flush=True)
    print(f"Bitti. En iyi doğrulama doğruluğu: {best:.2f}% → {os.path.relpath(W_BEST, ROOT)}")


if __name__ == "__main__":
    main()
