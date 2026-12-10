import cv2
import os
import numpy as np

NOISE_LEVELS = [10, 30, 50, 70, 90]
METHODS = ['Noisy', 'SMF', 'AMF', 'MDBUTMF', 'DAMF', 'EMPR', 'HDMR']

DATASET     = "data/div2k_valid"
EXAMPLE_IMG = "0801.png"
OUT_DIR     = "docs/examples/v3"
THUMB_W     = 320
THUMB_H     = 180

os.makedirs(OUT_DIR, exist_ok=True)

def thumb(img):
    return cv2.resize(img, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)

orig = cv2.imread(os.path.join(DATASET, "clean", EXAMPLE_IMG))

for method in METHODS:
    row_imgs = []
    for lv in NOISE_LEVELS:
        folder = f"noisy_{lv}" if method == 'Noisy' else f"{method}_{lv}"
        p = os.path.join(DATASET, folder, EXAMPLE_IMG)
        img = cv2.imread(p) if os.path.exists(p) else np.zeros_like(orig)
        row_imgs.append(thumb(img))

    strip = np.hstack(row_imgs)
    out_path = os.path.join(OUT_DIR, f"{method}.png")
    cv2.imwrite(out_path, strip)
    print(f"Kaydedildi: {out_path}")

orig_path = os.path.join(OUT_DIR, "Original.png")
orig_strip = np.hstack([thumb(orig)] * 5)
cv2.imwrite(orig_path, orig_strip)
print(f"Kaydedildi: {orig_path}")
print("\nBitti. README için docs/examples/v3/ klasörünü kullan.")
