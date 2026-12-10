# Tuz-Biber Gürültü Giderme ve Sınıflandırma — Öğrenme Gerektirmeyen Klasik Yöntemler

Bu depo, renkli görüntülerde **tuz-biber (salt & pepper, S&P) gürültüsünü** gideren 6 klasik / karar-tabanlı
yöntemin, gürültülü görselin sınıflandırılmasını ne ölçüde düzelttiğini ölçer. Soru şudur: *Eğitim gerektirmeyen bir
ön işleme (filtre), sabit bir CNN sınıflandırıcının gürültü yüzünden kaybettiği doğruluğu geri kazandırır mı ve
hangi filtre en çok kazandırır?* Piksel kalitesi (PSNR, SSIM, MAE, RMSE, piksel-F1) ayrıca ölçülür; tüm farklar
görsel bazında eşleştirilmiş istatistik testleriyle sınanır.

Derin öğrenme tabanlı gürültü gidericiler (DnCNN, DnCNN-SP, SeConvUNet) danışman kararıyla çalışmadan çıkarılmıştır;
eski hat ve sonuçları `legacy/` altındadır (bkz. §8).

## İçindekiler

1. [Hat](#1-hat)
2. [Veri setleri](#2-veri-setleri)
3. [Gürültü modeli ve yöntemler](#3-gürültü-modeli-ve-yöntemler)
4. [Sınıflandırıcılar](#4-sınıflandırıcılar)
5. [Değerlendirme ve istatistik](#5-değerlendirme-ve-istatistik)
6. [Yeniden üretme (adım adım)](#6-yeniden-üretme-adım-adım)
7. [Klasör yapısı](#7-klasör-yapısı)
8. [Sürüm geçmişi](#8-sürüm-geçmişi)
9. [Bilinen sınırlamalar](#9-bilinen-sınırlamalar)

---

## 1. Hat

```
 ┌─────────────────────────┐   ┌──────────────────────────┐   ┌──────────────────────────┐   ┌─────────────────────────┐
 │ 1. Veri hazırlama       │   │ 2. Gürültü + temizleme   │   │ 3. Sınıflandırıcı        │   │ 4–5. Değerlendirme      │
 │ prepare_data.py         │──▶│ run_pipeline.m (MATLAB)  │──▶│ ImageNet: hazır ResNet-18│──▶│ evaluate.py → stats.py  │
 │ data/<ds>/clean/*.png   │   │ noisy_<lv>/  <YÖNTEM>_<lv>│   │ Caltech: train_caltech.py│   │ results/                │
 └─────────────────────────┘   └──────────────────────────┘   └──────────────────────────┘   └─────────────────────────┘
```

Her veri setinde aynı akış uygulanır: temiz görsel → 5 yoğunlukta gürültü → 6 filtre → (sınıflandırma setlerinde)
sınıflandırıcı. Karşılaştırılan girdiler: **Clean** (üst sınır), **Noisy** (filtresiz; alt sınır) ve 6 filtrenin
çıktısı. Sınıflandırıcı yalnızca temiz görsellerle eğitilmiştir; gürültülü ya da filtrelenmiş görsel eğitimde hiç
kullanılmaz.

## 2. Veri setleri

| Veri seti | Kullanım | Görsel | Çözünürlük | Etiket | Kaynak / ön işleme |
|---|---|---|---|---|---|
| `imagenet` | Sınıflandırma + piksel | 1.000 pilot (1/sınıf), sonra 5.000 (5/sınıf) | 224×224 | 1000 sınıf | ILSVRC2012 val; sınıf başına seed'li seçim (pilot ⊂ tam set); kısa kenar 256 → merkez 224 |
| `caltech256` | Sınıflandırma + piksel | 5.140 test (20/sınıf) | 224×224 | 257 sınıf | Caltech-256 (CC BY 4.0); Pei ve ark. (TPAMI 2019) bölmesi: sınıf başına 60 eğitim (bunun %20'si doğrulama), kalanı test |
| `cbsd68` | Yalnız piksel | 68 | 481×321 / 321×481 | — | Renkli BSD68 (impulse gürültü literatürünün standart renkli seti) |
| `div2k_valid` | Yalnız piksel | 100 | 854×480 | — | DIV2K valid (0801–0900), Lanczos ile 854×480 |

Gürültü, sınıflandırıcının gördüğü 224×224 görsele eklenir (ImageNet-C ile aynı kurgu); yani filtre ile
sınıflandırıcı aynı pikselleri görür. ImageNet'in 5 görsel/sınıf boyutu, eşleştirilmiş McNemar testinde birbirine
yakın filtreleri ayırt edebilmek için seçildi; pilot (1/sınıf) MATLAB süresini ölçmek ve güç analizini gerçek
veriyle yenilemek içindir.

## 3. Gürültü modeli ve yöntemler

**Gürültü.** MATLAB `imnoise(I, 'salt & pepper', d)`, d ∈ {0.1, 0.3, 0.5, 0.7, 0.9}. `imnoise` RGB görselde **her
kanalı bağımsız** bozar: her kanal değeri d/2 olasılıkla 0, d/2 olasılıkla 255 olur. Gürültü, yalnızca (görsel adı,
seviye) çiftine bağlı bir seed ile üretilir (`run_pipeline.m`, `noise_seed`); sıra, yeniden başlatma ya da sete
görsel eklenmesi mevcut gürültülü görselleri değiştirmez.

**Ortak gürültü tespit kuralı.** Karar-tabanlı yöntemler (MDBUTMF, DAMF, EMPR, HDMR) bozuk değeri aynı kuralla
tespit eder: kanal değeri 0 veya 255 ise şüpheli.

| Yöntem | Tür | Kısa açıklama | Dosya |
|---|---|---|---|
| SMF | Klasik | 3×3 standart medyan filtresi (kanal başına, simetrik kenar dolgusu) | `filters/filt_SMF.m` |
| AMF | Klasik | Uyarlamalı medyan filtresi, en büyük pencere 7×7 | `filters/filt_AMF.m` |
| MDBUTMF | Karar-tabanlı | Modified Decision Based Unsymmetric Trimmed Median Filter: 3×3 pencerede 0/255 olmayan değerlerin medyanı | `filters/filt_MDBUTMF.m` |
| DAMF | Karar-tabanlı | Bozuk değeri, büyüyen pencerede (3×3 → 9×9) bozuk olmayan komşuların medyanıyla değiştirir | `filters/filt_DAMF.m` |
| EMPR | Karar-tabanlı | Enhanced Multivariance Products Representation tabanlı yeniden yapılandırma (3×3 → 7×7 pencere) | `filters/filt_EMPR.m` + `EMPR0.m`, `EMPR1.m`, `mysupports.m`, `standartiki.m` |
| HDMR | Karar-tabanlı | High Dimensional Model Representation tabanlı yeniden yapılandırma (3×3 → 7×7 pencere) | `filters/filt_HDMR.m` + `hdmr.m`, `standartiki.m` |

Filtreler kanal başına uygulanır. EMPR ve HDMR uygulamaları danışmandan alınmıştır. `filters/filt_<YÖNTEM>.m`
dosyalarındaki filtre kodları eski `run_<YÖNTEM>_levels.m` betiklerinden **değiştirilmeden** taşınmıştır
(betikler `legacy/matlab/` altında); yalnızca klasör döngüsü `run_pipeline.m`'e alınmıştır.

## 4. Sınıflandırıcılar

| Veri seti | Model | Eğitim |
|---|---|---|
| `imagenet` | torchvision ResNet-18, `IMAGENET1K_V1` ağırlıkları | Yok (hazır ağırlıklar; temiz ImageNet val top-1 ≈ %69.8) |
| `caltech256` | Aynı ResNet-18, son katman 257 sınıf | `train_caltech.py`: temiz Caltech-256 eğitim bölmesiyle ince ayar (Pei ve ark.'nın "temiz veriyle eğitilmiş" kolu) |

`train_caltech.py` ayarları: SGD (momentum 0.9, ağırlık azaltımı 1e-4), öğrenme oranı 0.01 (yeni son katmanda
0.1), kosinüs azaltımı, 15 epoch, batch 64, seed 0; eğitimde `RandomResizedCrop(224)` + yatay çevirme,
doğrulamada kısa kenar 256 → merkez 224. Doğrulama doğruluğu en yüksek epoch'un ağırlıkları kullanılır; test seti
hiçbir seçimde kullanılmaz. Epoch kaydı: `results/training/caltech256_resnet18.csv`.

## 5. Değerlendirme ve istatistik

Tüm yöntemler **tek betikle, aynı fonksiyonlarla** ölçülür (`evaluate.py`). Metrikler görsel başına hesaplanıp
ortalanır:

| Metrik | Tanım |
|---|---|
| PSNR (dB) | RGB, `10·log10(255²/MSE)`; MSE = 0 ise 100 dB'e sabitlenir |
| SSIM | RGB, `skimage` `structural_similarity`, `data_range=255` |
| MAE, RMSE | RGB, 0–255 ölçeğinde |
| Piksel Precision / Recall / F1 | *Bozuk piksel*: gürültülü görselde en az bir kanalı orijinalden farklı. *Düzeltilmiş*: çıktının tüm kanalları orijinale ±10 içinde. TP = bozuk ∧ düzeltilmiş, FN = bozuk ∧ ¬düzeltilmiş, FP = temiz ∧ ¬düzeltilmiş (yöntem zarar vermiş) |
| Top-1 doğruluk (%) | Gerçek etikete göre top-1 doğruluk, %95 Wilson güven aralığıyla. `Clean` satırı temiz görsellerin doğruluğudur |
| Kurtarma (%) | (Acc_yöntem − Acc_gürültülü) / (Acc_temiz − Acc_gürültülü): gürültünün yok ettiği doğruluğun geri kazanılan oranı |

**İstatistik** (`stats.py`). Görsel bazında eşleştirilmiş testler: sürekli metriklerde Wilcoxon işaretli sıra
testi, Top-1'de kesin McNemar testi. Testler iki aileye ayrılır ve Holm düzeltmesi her ailenin içinde uygulanır
(α = 0.05):

- **iddia** — her filtre vs. gürültülü girdi: temizleme sonucu iyileştiriyor mu?
- **sıralama** — filtre çiftleri (15 çift): hangi filtre daha iyi?

Ayrıca her veri seti ve seviyede 6 filtrenin ortalama PSNR/SSIM sırası ile doğruluk sırası arasındaki Spearman
korelasyonu hesaplanır (Pei ve ark. TPAMI 2019, Tablo 4–5 ile karşılaştırma için).

Çıktılar: `results/summary.csv`, `results/per_image.csv` (git'te yok; yeniden üretilir), `results/curves.{png,pdf}`,
`results/stats_pairwise.csv`, `results/stats_spearman.csv`; MATLAB süreleri `data/<ds>/timing.csv`.

## 6. Yeniden üretme (adım adım)

### Ortam

- **MATLAB** (Image Processing Toolbox, Parallel Computing Toolbox — `parfor`)
- **Python 3.12**: torch, torchvision, numpy, scipy, scikit-image, pandas, opencv, pillow, matplotlib
  (kullanılan sürümler: torch 2.10.0, torchvision 0.25.0, numpy 2.3.5, scipy 1.17.1, scikit-image 0.26.0,
  pandas 3.0.2, opencv 4.13.0, pillow 12.0.0, matplotlib 3.10.9)
- Ham veri (git'te yok, `data/raw/` altına):
  - **ImageNet val**: image-net.org (`ILSVRC2012_img_val.tar` + `ILSVRC2012_devkit_t12.tar.gz`), Kaggle
    (`ILSVRC/Data/CLS-LOC/val/` + `LOC_val_solution.csv`) ya da Hugging Face `ILSVRC/imagenet-1k`
    (`data/validation-*.parquet` + `classes.py`; kullanılan kaynak bu). Erişim için kayıt gerekir.
  - **Caltech-256**: https://data.caltech.edu/records/nyy15-4j048 (`256_ObjectCategories.tar`)
  - **CBSD68**: https://github.com/cszn/FFDNet/tree/master/testsets/CBSD68
  - **DIV2K valid**: `480p-Test/Originals/DIV2K_valid_HR/` (https://data.vision.ee.ethz.ch/cvl/DIV2K/)

### Adımlar

```
1. Veri hazırlama (Python)
   python prepare_data.py imagenet --src data/raw/imagenet/parquet --per-class 1   # pilot
   python prepare_data.py caltech256
   python prepare_data.py cbsd68
   python prepare_data.py div2k_valid
   → data/<ds>/clean/*.png, data/<ds>/labels.csv, data/splits/caltech256.csv

2. Gürültü + 6 filtre (MATLAB, proje kökünde)
   run_pipeline.m
   → data/<ds>/noisy_{10..90}/, data/<ds>/{SMF,AMF,MDBUTMF,DAMF,EMPR,HDMR}_{10..90}/, data/<ds>/timing.csv
   (kaldığı yerden devam eder; ImageNet 5/sınıf'a büyütülünce yalnızca yeni görseller işlenir)

3. Caltech-256 sınıflandırıcısı (Python, CPU, ~2.5 saat)
   python -u train_caltech.py [--resume]
   → weights/resnet18_caltech256.pth, results/training/caltech256_resnet18.csv

4. Değerlendirme
   python evaluate.py          → results/summary.csv, per_image.csv, curves.{png,pdf}
5. İstatistik
   python stats.py             → results/stats_pairwise.csv, stats_spearman.csv

Pilottan tam sete geçiş: prepare_data.py imagenet --per-class 5 → run_pipeline.m → 4 → 5
```

Notlar:
- **WSL + GPU uyarısı:** Bu makinede WSL2 içinde GPU kullanımı sanal makineyi `dxg` bellek ayırma hatalarıyla
  çökertti. Bu yüzden `train_caltech.py` ve `evaluate.py` varsayılan olarak CPU'da çalışır; uzun işler
  yeniden başlatmaya dayanıklı bir systemd kullanıcı servisiyle (`--resume`) çalıştırıldı.
- `make_readme_examples.py`, DIV2K valid'den bir görselin tüm yöntem/seviye çıktılarını `docs/examples/v3/`
  altına şerit olarak yazar.

## 7. Klasör yapısı

```
noise-test/
├── README.md
├── prepare_data.py             ← 1. veri hazırlama
├── run_pipeline.m              ← 2. gürültü + 6 filtre (MATLAB)
├── filters/                    ← filt_{SMF,AMF,MDBUTMF,DAMF,EMPR,HDMR}.m + EMPR/HDMR yardımcıları
├── train_caltech.py            ← 3. Caltech-256 ince ayarı
├── evaluate.py                 ← 4. tüm yöntemlerin değerlendirmesi
├── stats.py                    ← 5. eşleştirilmiş istatistik testleri
├── make_readme_examples.py     ← örnek şeritler (docs/examples/v3/)
├── data/                       ← veri ve tüm ara çıktılar (git'te yok)
│   ├── raw/                    ←   indirilen ham arşivler
│   ├── splits/caltech256.csv   ←   Pei bölmesi (train / val / test / test_unused)
│   └── <ds>/clean, noisy_<lv>, <YÖNTEM>_<lv>, labels.csv, timing.csv
├── weights/                    ← resnet18_caltech256.pth (git'te yok)
├── results/                    ← evaluate.py / stats.py çıktıları, training/ (epoch kaydı)
├── reports/                    ← literatür ve yayın hedefi raporları
├── ai_based_models/            ← çıkarılan DL gürültü gidericileri (kod; güncel hatta kullanılmaz)
└── legacy/                     ← eski betikler ve sonuçlar (bkz. legacy/README.md)
```

## 8. Sürüm geçmişi

| Sürüm | Tarih | Açıklama |
|---|---|---|
| v5 (DL dahil) | Ekim 2026 | 6 klasik yöntem + 3 DL modeli; Tiny ImageNet test (1000 görsel, 64×64) ve 480p (900 DIV2K). Sınıflandırma ölçütü gerçek-etiket doğruluğu değil, ResNet-18'in temiz görseldeki tahminiyle uyumdu (test etiketleri yayınlanmıyor). Sonuçlar ve DL epoch kayıtları: `legacy/old_results/v5_tiny_480p_dl/`. |
| **Güncel hat** | Kasım 2026 | DL modelleri danışman kararıyla çıkarıldı. Sınıflandırma gerçek etiketli ImageNet val ve Caltech-256 üzerinde; piksel kalitesi CBSD68 ve DIV2K valid'de. Gürültü görsel başına sabit seed'li; filtreler tek sürücü betikle. |

Ekim 2026 denetiminde klasik tarafta düzeltilenler: MDBUTMF kenar piksellerini hiç işlemiyordu; SMF kenarlarda sıfır
dolgu kullanıyordu. Ayrıntılar ve eski dosyalar: `legacy/README.md`.

## 9. Bilinen sınırlamalar

- **Sınıflandırıcı sabittir.** Soru, hazır (ya da temiz veriyle ince ayarlanmış) bir sınıflandırıcının önüne konan
  eğitimsiz bir filtrenin etkisidir; gürültülü veriyle yeniden eğitilmiş bir sınıflandırıcıyla karşılaştırma bu
  hattın kapsamında değildir.
- **ImageNet alt kümesi:** 50.000 val görselinin sınıf dengeli bir alt kümesi kullanılır (1 ya da 5 görsel/sınıf).
- **F1 tanımında** FP "temiz pikseli bozmak" anlamına gelir; bu yüzden hiçbir şey yapmayan gürültülü girdi bile
  yüksek precision alır. Yorumlarken recall ve F1 birlikte değerlendirilmelidir.
- `div2k_valid` görselleri farklı en-boy oranlarındaki DIV2K görsellerinin 854×480'e zorlanmasıyla elde edilir
  (önceki 480p setiyle aynı ön işleme).
