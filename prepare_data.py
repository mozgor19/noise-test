"""
Hattın 1. adımı: veri setlerini ortak biçime getirir (gürültü ve filtreler MATLAB'de, run_pipeline.m).

Her veri seti için çıktı:
  data/<ds>/clean/<img>.png      temiz görseller (kayıpsız PNG, RGB)
  data/<ds>/labels.csv           img,label,wnid   (yalnız sınıflandırma setlerinde)

Veri setleri:
  imagenet    ILSVRC2012 val'den sınıf başına --per-class görsel (seed'li, iç içe: 1 ⊂ 5 ⊂ ...),
              kısa kenar 256 → merkez 224×224 (ResNet-18'in standart değerlendirme girdisi).
              Kaynak otomatik tanınır: HF ILSVRC/imagenet-1k val parquet'leri (+ classes.py), dosya adında
              wnid olan JPEG'ler, Kaggle LOC_val_solution.csv ya da image-net.org devkit.
  caltech256  Pei ve ark. (TPAMI 2019) bölmesi: sınıf başına 60 eğitim (bunun %20'si doğrulama),
              kalanı test; testten sınıf başına --test-per-class görsel 224×224 olarak yazılır.
              Eğitim/doğrulama listesi: data/splits/caltech256.csv (train_caltech.py okur).
  cbsd68      68 renkli görsel, olduğu gibi (yalnız piksel metrikleri).
  div2k_valid DIV2K valid 100 görsel, 854×480 Lanczos (yalnız piksel metrikleri).

Kullanım:
  python prepare_data.py imagenet --src <val klasörü|parquet klasörü> [--labels <csv|devkit|classes.py>] --per-class 1
  python prepare_data.py caltech256 --src data/raw/caltech256/256_ObjectCategories.tar
  python prepare_data.py cbsd68 --src data/raw/cbsd68
  python prepare_data.py div2k_valid
"""
import os, re, glob, csv, random, tarfile, argparse

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
SEED = 0


def classifier_input(path):
    """Kısa kenar 256 (bilinear, antialias) → merkez 224×224; torchvision değerlendirme ön işlemesiyle aynı."""
    from torchvision import transforms as T
    tf = T.Compose([T.Resize(256), T.CenterCrop(224)])
    return tf(Image.open(path).convert("RGB"))


def write_set(ds, items, size_fn):
    """items: [(img_adı, kaynak_yol, label, wnid)]; mevcut PNG'ler atlanır (iç içe seçimde yeniden yazılmaz)."""
    out = os.path.join(DATA, ds, "clean")
    os.makedirs(out, exist_ok=True)
    for k, (name, src, _, _) in enumerate(items):
        dst = os.path.join(out, name + ".png")
        if not os.path.exists(dst):
            size_fn(src).save(dst)
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(items)}", flush=True)
    if items[0][2] is not None:
        with open(os.path.join(DATA, ds, "labels.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["img", "label", "wnid"])
            w.writerows((n, l, wn) for n, _, l, wn in items)
    print(f"{ds}: {len(items)} görsel → {os.path.relpath(out, ROOT)}")


def pick(rng_key, files, n):
    files = sorted(files)
    random.Random(f"{SEED}-{rng_key}").shuffle(files)
    return files[:n]


# ---------------------------------------------------------------- ImageNet
def imagenet_labels(files, labels):
    stem = lambda p: os.path.splitext(os.path.basename(p))[0]
    found = {stem(p): re.search(r"_(n\d{8})", stem(p)) for p in files}
    if all(found.values()):                                   # HF: ILSVRC2012_val_00000001_n01751748.JPEG
        return {s: m.group(1) for s, m in found.items()}
    if labels is None:
        raise SystemExit("Dosya adlarında wnid yok: --labels ile LOC_val_solution.csv ya da devkit verin.")
    if labels.endswith(".csv"):                               # Kaggle: ImageId,PredictionString
        with open(labels) as f:
            return {r["ImageId"]: r["PredictionString"].split()[0] for r in csv.DictReader(f)}
    from scipy.io import loadmat                              # image-net.org devkit (ILSVRC2012_devkit_t12)
    if labels.endswith((".tar.gz", ".tgz")):
        dst = os.path.join(DATA, "raw", "imagenet")
        with tarfile.open(labels) as t:
            t.extractall(dst, filter="data")
        labels = os.path.join(dst, "ILSVRC2012_devkit_t12")
    meta = loadmat(os.path.join(labels, "data", "meta.mat"), squeeze_me=True)["synsets"]
    id2wnid = {int(m["ILSVRC2012_ID"]): str(m["WNID"]) for m in meta if int(m["num_children"]) == 0}
    gt = np.loadtxt(os.path.join(labels, "data", "ILSVRC2012_validation_ground_truth.txt"), dtype=int)
    return {f"ILSVRC2012_val_{i + 1:08d}": id2wnid[g] for i, g in enumerate(gt)}


def unpack_hf_parquet(src, classes_py):
    """HF ILSVRC/imagenet-1k val parquet'leri → <src>/../val/<ad>_<wnid>.JPEG (bir kez; görsel baytları aynen)."""
    import pyarrow.parquet as pq
    wnids = re.findall(r'"(n\d{8})"\s*:', open(classes_py).read())  # IMAGENET2012_CLASSES: etiket sırası
    if len(wnids) != 1000 or len(set(wnids)) != 1000:
        raise SystemExit(f"{classes_py}: 1000 farklı wnid bekleniyordu, {len(wnids)} bulundu")
    dst = os.path.join(os.path.dirname(os.path.abspath(src)), "val")
    os.makedirs(dst, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(src, "*.parquet"))):
        t = pq.read_table(f, columns=["image", "label"]).to_pylist()
        for r in t:
            stem, wnid = os.path.splitext(os.path.basename(r["image"]["path"]))[0], wnids[r["label"]]
            m = re.search(r"_(n\d{8})$", stem)
            if m and m.group(1) != wnid:                        # ad ve etiket sütunu çelişirse dur
                raise SystemExit(f"{stem}: dosya adındaki wnid etiketle ({wnid}) uyuşmuyor")
            out = os.path.join(dst, (stem if m else f"{stem}_{wnid}") + ".JPEG")
            if not os.path.exists(out):
                with open(out, "wb") as o:
                    o.write(r["image"]["bytes"])
        print(f"  {os.path.basename(f)}: {len(t)} görsel", flush=True)
    return dst


def prep_imagenet(a):
    if glob.glob(os.path.join(a.src, "*.parquet")):           # Hugging Face ILSVRC/imagenet-1k
        a.src = unpack_hf_parquet(a.src, a.labels or os.path.join(os.path.dirname(os.path.abspath(a.src)), "classes.py"))
    files = [p for p in glob.glob(os.path.join(a.src, "**", "*"), recursive=True)
             if p.lower().endswith((".jpeg", ".jpg", ".png"))]
    wnid = imagenet_labels(files, a.labels)
    by_class = {}
    for p in files:
        s = os.path.splitext(os.path.basename(p))[0]
        by_class.setdefault(wnid[s], []).append(p)
    classes = sorted(by_class)                               # torchvision sınıf sırası = sıralı wnid
    if len(classes) != 1000:
        raise SystemExit(f"1000 sınıf bekleniyordu, {len(classes)} bulundu")
    items = [(os.path.splitext(os.path.basename(p))[0], p, i, c)
             for i, c in enumerate(classes) for p in pick(c, by_class[c], a.per_class)]
    write_set("imagenet", items, classifier_input)


# ---------------------------------------------------------------- Caltech-256
def prep_caltech(a):
    src = a.src
    if src.endswith(".tar"):
        dst = os.path.dirname(src)
        if not os.path.isdir(os.path.join(dst, "256_ObjectCategories")):
            print("Arşiv açılıyor...")
            with tarfile.open(src) as t:
                t.extractall(dst, filter="data")
        src = os.path.join(dst, "256_ObjectCategories")
    classes = sorted(d for d in os.listdir(src) if re.match(r"\d{3}\.", d))
    if len(classes) != 257:
        raise SystemExit(f"257 sınıf bekleniyordu, {len(classes)} bulundu")

    rows, items = [], []
    for i, c in enumerate(classes):
        files = pick(c, glob.glob(os.path.join(src, c, "*.jpg")), None)
        train, test = files[:60], files[60:]
        n_val = round(0.2 * len(train))
        for k, p in enumerate(files):
            split = "val" if k < n_val else "train" if k < 60 else "test" if k < 60 + a.test_per_class else "test_unused"
            rows.append((os.path.relpath(p, ROOT), i, split))
        items += [(os.path.splitext(os.path.basename(p))[0], p, i, c) for p in test[:a.test_per_class]]

    os.makedirs(os.path.join(DATA, "splits"), exist_ok=True)
    with open(os.path.join(DATA, "splits", "caltech256.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split"])
        w.writerows(rows)
    counts = {s: sum(r[2] == s for r in rows) for s in ("train", "val", "test", "test_unused")}
    print(f"Caltech-256 bölmesi: {counts}")
    write_set("caltech256", items, classifier_input)


# ---------------------------------------------------------------- piksel setleri
def prep_cbsd68(a):
    files = sorted(glob.glob(os.path.join(a.src, "*.png")))
    if len(files) != 68:
        raise SystemExit(f"68 görsel bekleniyordu, {len(files)} bulundu")
    write_set("cbsd68", [(os.path.splitext(os.path.basename(p))[0], p, None, None) for p in files],
              lambda p: Image.open(p).convert("RGB"))


def prep_div2k(a):
    import cv2
    files = sorted(glob.glob(os.path.join(a.src, "*.png")))
    if len(files) != 100:
        raise SystemExit(f"100 görsel bekleniyordu, {len(files)} bulundu")

    def resize(p):  # legacy/root_scripts/resize_to_480p.py ile aynı: 854×480, Lanczos
        img = cv2.resize(cv2.imread(p), (854, 480), interpolation=cv2.INTER_LANCZOS4)
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    write_set("div2k_valid", [(os.path.splitext(os.path.basename(p))[0], p, None, None) for p in files], resize)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="ds", required=True)
    p = sub.add_parser("imagenet")
    p.add_argument("--src", required=True)
    p.add_argument("--labels")
    p.add_argument("--per-class", type=int, default=1)
    p = sub.add_parser("caltech256")
    p.add_argument("--src", default=os.path.join(DATA, "raw", "caltech256", "256_ObjectCategories.tar"))
    p.add_argument("--test-per-class", type=int, default=20)
    p = sub.add_parser("cbsd68")
    p.add_argument("--src", default=os.path.join(DATA, "raw", "cbsd68"))
    p = sub.add_parser("div2k_valid")
    p.add_argument("--src", default=os.path.join(ROOT, "480p-Test", "Originals", "DIV2K_valid_HR"))
    a = ap.parse_args()
    {"imagenet": prep_imagenet, "caltech256": prep_caltech,
     "cbsd68": prep_cbsd68, "div2k_valid": prep_div2k}[a.ds](a)


if __name__ == "__main__":
    main()
