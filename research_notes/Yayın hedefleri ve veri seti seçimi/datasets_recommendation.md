# Dataset selection for a classical color S&P-filter study (PSNR/SSIM + effect on a CNN classifier): ranked recommendation

Date: 2026-11-06. These notes build on two earlier files in `research_notes/Tuz biber giderme ve sınıflandırma/`:
- `datasets.md`: verified links, licenses and sizes; ImageNet-C impulse definition; Tiny-ImageNet-C = Tiny *test* photos.
- `degradation_classification.md`: Nazaré 2017, Dodge & Karam 2016, Liu 2018, Lin 2021, Xu 2018, Hosseini 2017.

They also use the Pei TPAMI full-text summary in `reports/Tuz biber giderme ve sınıflandırma (sade anlatım).md` §1. Facts already verified there are cited to the same primary URLs and are not re-fetched.

New in this pass:
- Geirhos et al. NeurIPS 2018, read in full text.
- Imagenette repo, the Hugging Face ImageNet card, and the torchvision ResNet-18 card.
- The Connor/Miettinen McNemar power formulas (SAS documentation).
- A power analysis computed from this project's own `results/per_image.csv`.

Labels: **[UNVERIFIED]** = from general knowledge or a search-engine summary, not read in a primary source. **[OWN DATA]** = computed in this session from the project's result files.

---

## Q1. Tiny ImageNet *validation* split vs. the *test* split: does switching give true-label accuracy, and who reports on Tiny ImageNet / Tiny-ImageNet-C?

### Takeaway
Yes: switching to `val/` gives true-label top-1 accuracy at once (10,000 labeled images, 50 per class, labels in `val_annotations.txt`). But Tiny ImageNet keeps the study's two biggest weaknesses:
- **64×64 inputs** for an ImageNet-224 classifier.
- A **floor effect**: in our data, even the best filter gives under 4% clean-agreement at 70% density and under 1% at 90%.

So the filters cannot be told apart at the densities the paper is about. Tiny ImageNet is fine as a secondary or ablation set, not as the primary labeled evaluation set.

### Cited Findings
- **Splits:** Tiny ImageNet-200 has 200 classes; each class has 500 train, 50 val and 50 test images, all 64×64×3. Train and val come with labels and boxes; test labels were never released. — [Le & Yang 2015, CS231n report](http://cs231n.stanford.edu/reports/2015/pdfs/yle_project.pdf); zip counted in earlier notes as 100,000 / 10,000 / 10,000 — [tiny-imagenet-200.zip](http://cs231n.stanford.edu/tiny-imagenet-200.zip)
- **Tiny-ImageNet-C source:** the generation script reads `./imagenet_val_bbox_crop/` (ImageNet *val* images cropped to their boxes) and resizes them to 64×64. The released files are `test_<N>.JPEG` in class folders. Matching one class (50 images) showed they are the Tiny ImageNet *test* photos, not the val photos. — [make_tinyimagenet_c.py](https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_tinyimagenet_c.py); [Zenodo 2536630](https://zenodo.org/records/2536630) (details in `datasets.md` Q4)
- **Tiny-ImageNet-C impulse levels and format:** `amount` = 0.01/0.02/0.05/0.08/0.14 for severities 1–5, saved as JPEG quality 85. These are far below our 10–90% and not exact 0/255 values. — [make_tinyimagenet_c.py](https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_tinyimagenet_c.py)
- **Prior Tiny-ImageNet-C report for ResNet-18 [UNVERIFIED, search summary only]:** about 21.4% average top-1 on impulse noise (5 severities, 4 seeds) vs 57.7% clean, with ResNet-18 *trained on Tiny ImageNet*. — [arXiv 2310.10575](https://arxiv.org/pdf/2310.10575)
- **NoisyNN [UNVERIFIED, search summary only]:** reports ResNet-18 on Tiny ImageNet with S&P added during training. That is a training-time setting, not a filter study. — [arXiv 2309.10625](https://arxiv.org/pdf/2309.10625)
- **Floor effect in our data [OWN DATA]** (`results/summary.csv`, Tiny ImageNet test, 1,000 images, top-1 agreement with the clean prediction, %):

  | Density | Noisy | Best classical filter |
  |---|---|---|
  | 10% | 1.5 | DAMF 46.4 / HDMR 46.2 |
  | 30% | — | HDMR 24.9 |
  | 50% | — | HDMR 10.3 |
  | 70% | — | EMPR 3.8 / HDMR 3.7 |
  | 90% | — | HDMR 0.6 |

  At 90% all six filters fall between 0.0 and 0.6%.
- **ResNet-18 input pipeline:** torchvision `IMAGENET1K_V1` weights expect Resize 256 → CenterCrop 224 and score 69.758% acc@1 on ImageNet-1k val. — [torchvision ResNet-18 docs](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- **No prior work found** that combines Tiny ImageNet, S&P at 10–90% and classical filters. The search for ResNet on Tiny ImageNet with S&P plus a denoising filter returned nothing directly comparable. — WebSearch, 2026-11-06 (no qualifying source)

### Inferences
- Switching to `val` replaces "agreement" with true accuracy, but the resolution mismatch stays: 64→224 upsampling is 12.25× in pixel count. Most of the problem is not the label. At ≥70% density the per-filter accuracy differences would be fractions of a percent on 10k images, and they cannot be detected (see Q6 power table).
- **Leakage risk.** Tiny ImageNet *train* images come from ImageNet train. Where *val* came from is not documented in the sources read. If val images were drawn from ImageNet **train**, an ImageNet-pretrained ResNet-18 has seen them and clean accuracy is inflated. Before using Tiny `val` with ImageNet weights, check overlap: match a few hundred Tiny val images against ImageNet val/train by image similarity.
- To evaluate a 1000-way ImageNet head on a 200-class subset, restrict the logits to the 200 wnids before taking the argmax. This is the standard practice for ImageNet-R/A-style subsets **[UNVERIFIED: general knowledge, not re-read here]**. State it in the methods section.
- If Tiny is kept, the most defensible role is a "low-resolution regime" ablation: 10k val images, true labels, cheap MATLAB cost. Its main value is showing that conclusions hold across resolutions.

### Gaps
- Origin of Tiny ImageNet `val` images (ImageNet train vs val) was not documented in any source read.
- Clean true-label accuracy of ImageNet-pretrained ResNet-18 on upsampled Tiny `val` was not found in literature. It needs one quick run.
- The 2310.10575 and 2309.10625 numbers come from search summaries, not full-text reads.

---

## Q2. ImageNet-1k (ILSVRC2012) validation subset: fit, precedent, licensing, and whether a class-balanced subset is accepted

### Takeaway
**This is the strongest primary evaluation set.**
- It is the exact distribution and preprocessing that the frozen ResNet-18 weights were trained and benchmarked on (69.76% top-1).
- It has true labels.
- It is the base of ImageNet-C. ResNet-18 has a published impulse-noise Corruption Error of 91 there, which allows a direct comparison point.
- Class-balanced subsets of the val set have clear precedent: Dodge & Karam used 10 per class (10,000 images), and Geirhos et al. used a 16-class subset with S&P up to 95%.
- Access is gated, but free for non-commercial research.

### Cited Findings
- **Size and access:** 1000 classes; 1,281,167 train / 50,000 val / 100,000 test. Login plus agreement to the terms of access; also on Kaggle. — [image-net.org download](https://www.image-net.org/download.php); [Kaggle ILSVRC](https://www.kaggle.com/c/imagenet-object-localization-challenge)
- **Hugging Face copy:** `ILSVRC/imagenet-1k` is gated ("accept the conditions to access its files"). License "other" under the ImageNet Terms of Access: "Researcher shall use the Database only for non-commercial research and educational purposes". Same split sizes; test labels are −1, while val labels are present. — [HF ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k)
- **Citation:** ILSVRC asks for Russakovsky et al., IJCV 2015 plus Deng et al., CVPR 2009. — [ILSVRC2012](https://www.image-net.org/challenges/LSVRC/2012/)
- **ImageNet-C (Hendrycks & Dietterich, ICLR 2019):**
  - Built on the ImageNet **val** images with Resize 256 / CenterCrop 224.
  - Impulse noise = `skimage random_noise(mode='s&p')` per channel, amount 0.03–0.27.
  - Models evaluated as-is.
  - Impulse CE (AlexNet = 100): ResNet-18 91, ResNet-50 83.
  - NLM preprocessing *raised* mCE from 76.7 to 82.1.
  - Data on Zenodo under CC BY 4.0.
  — [arXiv 1903.12261](https://arxiv.org/abs/1903.12261); [make_imagenet_c.py](https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_imagenet_c.py); [Zenodo 2235448](https://zenodo.org/records/2235448)
- **Dodge & Karam 2016:** pretrained Caffe networks, no fine-tuning, on **a 10,000-image subset of ILSVRC-2012 val (10 per class)**. Distortions: JPEG, JPEG2000, Gaussian noise, blur, contrast. No S&P. Venue (QoMEX 2016) **[UNVERIFIED]**. — [arXiv 1604.04004](https://arxiv.org/abs/1604.04004)
- **Liu et al. (IJCAI 2018):** VGG-16 on the ILSVRC2012 val set under Gaussian noise. The classical CBM3D denoiser restores top-1 from 11.4% to 50.0% at σ=60. — [arXiv 1706.04284](https://arxiv.org/abs/1706.04284)
- **Xu et al. (NDSS 2018, feature squeezing):** median filtering of clean ImageNet inputs costs accuracy without retraining (69.70% → 65.40% for 2×2, 62.10% for 3×3). — [arXiv 1704.01155](https://arxiv.org/abs/1704.01155)
- **Hosseini et al. 2017:** impulse noise on ImageNet images against the Google Cloud Vision API. A classical weighted-average impulse filter restores the outputs (qualitative only). — [arXiv 1704.05051](https://arxiv.org/abs/1704.05051)
- **Geirhos et al., "Generalisation in humans and deep neural networks", NeurIPS 2018** (read in full text) — [arXiv 1808.08750](https://arxiv.org/abs/1808.08750):
  - Uses "16-class-ImageNet", a WordNet mapping of ImageNet classes into 16 entry-level categories (airplane, bicycle, boat, car, chair, dog, keyboard, oven, bear, bird, bottle, cat, clock, elephant, knife, truck).
  - For pretrained DNNs, the softmax values mapping to each category are summed.
  - **S&P noise "drawn pixelwise with a certain probability p, p ∈ {0, 10, 20, 35, 50, 65, 80, 95}%"**, applied to greyscale images first reduced to 30% contrast.
  - S&P was used in the DNN-training experiments. There is no human data for S&P.
  - ResNet-50 trained **from scratch** on a single distortion beat humans on that distortion ("above 70%"). S&P-trained networks did not generalise to uniform noise, and vice versa: networks trained on all other distortions scored about 11–14% on the left-out S&P (chance ≈ 6.25%).
  - Human experiments used 70–80 images per category per experiment.
- **ResNet-18 reference accuracy:** 69.758% top-1 / 89.078% top-5 on full ImageNet val. — [torchvision docs](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

### Inferences
- **Class-balanced subsets are accepted practice.** The 10 per class (10k) design has direct precedent in Dodge & Karam. Hendrycks and Liu used the full 50k. A 5 per class (5k) subset has no found precedent but is the same design at half the size. Fix the subset with a published seed and list of file names, and report that the subset's clean accuracy is close to 69.76%.
- **Apply noise after Resize 256 / CenterCrop 224**, as ImageNet-C does, then filter, then classify. The filters then act on exactly what the network sees, and every image costs a fixed 224×224 = 50,176 px.
- **MATLAB cost compared with work already done [OWN arithmetic]:**

  | Workload | Pixels per density per method |
  |---|---|
  | DIV2K at 854×480 (900 images, already done) | 900 × 409,920 ≈ **369 M** |
  | 5,000 ImageNet val crops at 224² | ≈ **251 M** (≈ 0.68× DIV2K) |
  | 10,000 ImageNet val crops at 224² | ≈ **502 M** (≈ 1.36× DIV2K) |

  This assumes runtime scales roughly with pixel count, which is not exactly true for adaptive-window filters at 90%.
- **Comparison with ImageNet-C.** ImageNet-C's impulse noise is the same per-channel S&P model as MATLAB channel-wise `imnoise`, so reporting severity-matched amounts (e.g., 0.03–0.27) next to our 10–90% connects the paper to ImageNet-C. Generate the noise yourself, losslessly. Do *not* filter the released ImageNet-C JPEGs: JPEG-85 destroys the exact 0/255 values the switching filters detect (see `datasets.md` Q3).
- **Redistribution.** ImageNet terms forbid redistributing images, so release code, seeds and the subset file list only.

### Gaps
- No precedent was found for exactly 5 per class. 10 per class (Dodge & Karam) is the citable design.
- Geirhos's S&P is greyscale and contrast-reduced, with networks trained from scratch on 16 classes. Its test-image source split (ImageNet val vs train) was not extracted from the PDF.

---

## Q3. Other candidate classification datasets: who used them with S&P/impulse noise, and would reviewers accept them?

### Takeaway
Ranking for our setup, a frozen ImageNet ResNet-18 with an optional fine-tune:
1. **Caltech-256** (Pei comparability, CC BY 4.0).
2. **Imagenette** (cheap, ImageNet-native classes, Apache-2.0, true labels, no head change needed).
3. **CIFAR-10 / CIFAR-10-C** (most-used in S&P + CNN papers, but 32×32 makes it weak for color median filters at high density).
4. **MNIST / Fashion-MNIST**, which reviewers increasingly see as toy data and which are grayscale.

STL-10, Oxford-IIIT Pets and Flowers-102 have **no S&P-filter precedent found** and would need a new head. Low priority.

### Cited Findings

**Caltech-256** — [CaltechDATA](https://data.caltech.edu/records/nyy15-4j048)
- 256 categories + clutter, 30,607 images, at least 80 per category, CC BY 4.0, DOI 10.22002/D1.20087.
- Griffin et al. 2007 tech report citation **[UNVERIFIED on page]**.
- **Pei et al. TPAMI 2019** (full text, summarized in `reports/... (sade anlatım).md` §1):
  - All 257 classes; 60 random training images per class, 20% of them used for validation, the rest test.
  - AlexNet / VGG-16 / ResNet-50 ImageNet-pretrained and fine-tuned.
  - **S&P s ∈ {0, .05, .10, .15, .20, .25}**, following Flusser et al. CAIP 2015.
  - **No S&P removal method was tested.** Retraining on mixed S&P levels gives 69.5% at s=0.25.
  - DOI [10.1109/TPAMI.2019.2950923](https://doi.org/10.1109/TPAMI.2019.2950923).
- **Lin 2021 (EPFL report):** torchvision AlexNet/GoogLeNet/VGG-16/ResNet-50 fine-tuned on Caltech-256 (60 per class), plus channel-independent S&P p=0–0.5 in the appendix, with no S&P denoising. — [arXiv 2101.09606](https://arxiv.org/abs/2101.09606)

**Caltech-101** — [CaltechDATA](https://data.caltech.edu/records/mzrjq-6wc02)
- 101 categories, about 40–800 images per category (most ~50), ~300×200 px, CC BY 4.0, DOI 10.22002/D1.20086.
- Paranhos da Costa et al. 2016 show Caltech-101 example images in a noise study (Gaussian, Poisson, S&P; an 11×11 median among the denoisers; LBP/HOG features, not a CNN). Full protocol not read. — [arXiv 1609.02781](https://arxiv.org/abs/1609.02781) (abstract only; dataset names from a search snippet **[UNVERIFIED]**)

**CIFAR-10/100 and CIFAR-10-C/100-C**
- 32×32, 50k/10k (C10); 100 classes with 500/100 per class (C100). — [CIFAR page](https://www.cs.toronto.edu/~kriz/cifar.html)
- CIFAR-C impulse amount 0.01–0.07, lossless `.npy`, CC BY 4.0. — [make_cifar_c.py](https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_cifar_c.py); [Zenodo 2535967](https://zenodo.org/records/2535967)
- **Nazaré et al. CIARP 2017**, DOI [10.1007/978-3-319-75193-1_50](https://doi.org/10.1007/978-3-319-75193-1_50) — [author PDF](https://sites.icmc.usp.br/moacir/papers/Nazare_CIARP2017_DNN-Noise.pdf):
  - MNIST, CIFAR-10 and SVHN; S&P p=0.1–0.5 with a 3×3 median; one network retrained per data version.
  - CIFAR-10 at p=0.5: 0.5398 noisy → 0.6627 with median.
- **Xu et al. 2018:** CIFAR-10 + median, adversarial setting. — [arXiv 1704.01155](https://arxiv.org/abs/1704.01155)
- **Ramírez-Agudelo et al. 2026** (SPIE Applications of ML 2025): ResNet-18 on CIFAR-10 with Gaussian noise, S&P and blur in training; 10% noisy training data "sufficient to significantly reduce test loss". No denoising filter. — [arXiv 2601.08043](https://arxiv.org/abs/2601.08043)

**Imagenette / Imagewoof (fast.ai)** — [github.com/fastai/imagenette](https://github.com/fastai/imagenette)
- 10 ImageNet classes each:
  - Imagenette: tench, English springer, cassette player, chain saw, church, French horn, garbage truck, gas pump, golf ball, parachute.
  - Imagewoof: 10 dog breeds.
- Full / 320 px / 160 px versions; 70/30 train/val split (since Dec 2019); Apache-2.0.
- Downloads: `https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz`, `.../imagewoof2.tgz`.
- Counts for imagenette2 (160/320): **9,469 train / 3,925 val**. — [TFDS catalog](https://www.tensorflow.org/datasets/catalog/imagenette?hl=pl); [HF frgfm/imagenette](https://huggingface.co/datasets/frgfm/imagenette/blob/main/README.md?code=true)
- **Count conflict:** TFDS lists the full-size config as 12,894 / 500, which looks like the older v1 split, and one HF metadata entry lists 9,470 train. Count the files yourself after download.
- No S&P/impulse paper found that uses Imagenette **[gap]**.

**MNIST / Fashion-MNIST / MNIST-C**
- MNIST-C impulse noise is the same skimage s&p call; grayscale; CC BY 4.0. — [arXiv 1906.02337](https://arxiv.org/abs/1906.02337); [Zenodo 3239543](https://zenodo.org/records/3239543)
- Nazaré 2017: MNIST S&P differences were negligible (0.9437 vs 0.9426 at p=0.5). — [author PDF](https://sites.icmc.usp.br/moacir/papers/Nazare_CIARP2017_DNN-Noise.pdf)

**Other degradation studies**
- Roy et al. use S&P d=0–1 on their own synthetic-digit and 8-class natural-image sets, with no denoising. — [arXiv 1807.10108](https://arxiv.org/abs/1807.10108)

### Inferences
- **Reviewer acceptance.**
  - ImageNet val and Caltech-256 are the two sets a TPAMI/SPL/SIVP reviewer would accept without argument: ImageNet for the frozen-classifier claim, Caltech-256 for the head-to-head with Pei.
  - CIFAR-10 is accepted but is a weak fit for *color median filters at 10–90%*: at 32×32 a 3×3–7×7 window covers a large fraction of the object.
  - MNIST and Fashion-MNIST are grayscale and saturated, which defeats the "color" claim.
- **Imagenette** is attractive for the *fine-tuning* experiment:
  - The 10 classes are ImageNet classes, so the frozen ResNet-18 can be evaluated with a 10-logit restriction and no new head.
  - Fine-tuning is fast (9.5k training images).
  - Its val set (3,925) is large enough for paired tests at low and medium densities.
  - Weakness: no prior impulse-noise use, and it is easy (10 dissimilar classes), which inflates accuracy. Imagewoof is the harder sibling.
- **STL-10 (96×96, 10 classes), Oxford-IIIT Pets (37 classes) and Flowers-102** were not verified in this pass and have no S&P-filter precedent found. They add cost (a new head) and little reviewer value **[UNVERIFIED specs; general knowledge]**.

### Gaps
- No paper was found that evaluates *multiple classical S&P filters* by classification on any of these datasets. This confirms the gap reported in `degradation_classification.md` Q3.
- Fashion-MNIST, STL-10, Pets and Flowers-102 S&P usage was not searched in depth.

---

## Q4. Pixel-fidelity benchmarks for color impulse-noise papers: which do classical S&P filter papers use?

### Takeaway
Classical S&P filter papers (BPDF, DAMF, ARmF, NAMF, IAWMF, DAMRmF, HDMR-MF) mostly use **individual grayscale classics** (Lena, Cameraman, Barbara, Boat, Peppers, Baboon…) and **TESTIMAGES (40)**. Only papers that also compare against deep learning use **BSD68 / CBSD68**.

**CBSD68 is the only color set found with published classical-filter PSNRs** (ARmF, IAWMF, DAMRmF in SeConvNet). No verified classical S&P paper uses Kodak24 or McMaster. DIV2K is not a classical-filter benchmark; it is a deep-learning training set.

Recommendation:
- **CBSD68 (68 images, cszn/FFDNet copy)** as the comparable color pixel benchmark.
- Keep **DIV2K-valid (100)** or a smaller DIV2K subset as the high-resolution set.
- Add **the 4 grayscale classics of Kaçar & Tunga** as an implementation sanity check.

### Cited Findings
- **Dominant test images in classical S&P papers:** two tiers.
  1. Classic 512×512 grayscale images, typically 12–20 of them.
  2. TESTIMAGES (40) and Berkeley BSD (BSD68/CBSD68 or 200 BSD RGB).

  Kodak, McMaster and UC Merced appeared in none of the verified classical S&P papers. — `classical_filters.md` Q1, citing [NAMF arXiv 1910.07787](https://arxiv.org/abs/1910.07787), [SeConvNet arXiv 2302.05435](https://arxiv.org/abs/2302.05435), [Kumar et al. 2024 SJEE](https://doi.org/10.2298/SJEE2403429K)
- **DAMF** (Erkan, Gökrem, Enginoğlu, Comput. Electr. Eng. 70:789–798, 2018): test images include Cameraman and Lena; compared with PSMF, DBA, MDBUTMF, NAFSM. DOI [10.1016/j.compeleceng.2018.01.019](https://doi.org/10.1016/j.compeleceng.2018.01.019)
- **NAMF:** 16 grayscale classics + 40 TESTIMAGES. — [arXiv 1910.07787](https://arxiv.org/abs/1910.07787)
- **SeConvNet** (Applied Soft Computing 145:110535, 2023):
  - Test sets: 20 traditional 512×512 grayscale images, BSD68 and **CBSD68**; densities 10–95%.
  - Mean CBSD68 PSNR: ARmF 27.43, IAWMF 28.00, DAMRmF 26.94 dB.
  - Notes that classical filters "introduce false color artifacts".
  - DOI [10.1016/j.asoc.2023.110535](https://doi.org/10.1016/j.asoc.2023.110535); [arXiv 2302.05435](https://arxiv.org/abs/2302.05435)
- **Kumar, Kumar & Kar 2024 review:** spatial filters (AMF, MDBUTMF, AWMF…) re-implemented on Lena, Cameraman, Barbara, Goldhill (512×512). For example, Lena @20%: AMF 26.88, MDBUTMF 32.67, AWMF 34.98 dB. — [DOI 10.2298/SJEE2403429K](https://doi.org/10.2298/SJEE2403429K)
- **Kaçar & Tunga 2024** (HDMR median filter, SIVP): grayscale, classic test images only (Lena, Cameraman, Boat, Barbara), densities 0.2–0.9. Baselines: PSMF, DBA, MDBUTMF, NAFSM, DAMF, MDAMF, NDBA, NDBA2, IAWMF, BPDF. No dataset and no runtime. — `hdmr_empr_green.md` Q1 (full text read via the Istinye repository)
- **Islam 2025 (AWMRmF):** chose 26 Pixabay color photos "instead of using a standard benchmark dataset". — [DOI 10.1186/s43067-025-00266-1](https://doi.org/10.1186/s43067-025-00266-1)
- **CBSD68:** 68 RGB images, 481×321 / 321×481, from the BSDS300 test set; non-commercial research terms. — [cszn/FFDNet testsets/CBSD68](https://github.com/cszn/FFDNet/tree/master/testsets/CBSD68); [BSDS300](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/)
- **Kodak24:**
  - 24 images, 768×512, on r0k.us; the FFDNet copy is 500×500 center crops, so PSNRs are not comparable across the two copies.
  - McMaster: 18 images at 500×500.
  - Both are standard in color *Gaussian* denoising (FFDNet).
  — [r0k.us Kodak](https://r0k.us/graphics/kodak/); [FFDNet arXiv 1710.04026](https://arxiv.org/abs/1710.04026); [PolyU McMaster](https://www4.comp.polyu.edu.hk/~cslzhang/CDM_Dataset.htm)
- **Kodak24 S&P leaderboard:** a hyper.ai leaderboard "Salt And Pepper Noise Removal On Kodak24" exists. Its entries were not visible in the snippet **[UNVERIFIED content]**. — [hyper.ai](https://next.hyper.ai/en/sota/tasks/salt-and-pepper-noise-removal/benchmark/salt-and-pepper-noise-removal-on-kodak24-3)
- **DIV2K:** 1000 2K images, 800/100/100, academic research only. — [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)
- **TESTIMAGES:** CC BY-NC-SA 4.0. — [testimages.org](https://testimages.org/)

### Inferences
- **CBSD68** gives the most comparability per unit cost: 68 × ~154k px ≈ 10.5 M px per density per method, which is about 3% of the current DIV2K workload. It also has published numbers for three classical filters (via SeConvNet), and the noise model must be stated (SeConvNet's color-noise model is unspecified).
- **Kodak24** (full 768×512, r0k.us copy) is a sensible optional second color set. It is cheap (24 images) and standard in color restoration, but no classical-S&P precedent was verified.
- **DIV2K's 900 images (800 train + 100 valid)** are not a standard in this literature and are the most expensive part of the pipeline. Cut them to **DIV2K valid (100)**, which is the conventional DIV2K evaluation split. This gives about 9× less MATLAB time at almost no loss in reviewer acceptance; 100 images is still far more than the 4–40 typical in the filter papers.
- **Sanity check.** Running HDMR-MF on grayscale Lena/Cameraman/Boat/Barbara at 20–90% and matching Kaçar & Tunga's tables validates the re-implementation cheaply. Lena is withdrawn by USC-SIPI and discouraged by some venues, so report it only as a reproduction check.

### Gaps
- No classical *color* S&P filter paper was verified to use Kodak24 or McMaster. The search for 2023-era color switching-median papers on Kodak/McMaster/CBSD68 returned only older or non-benchmark work.

---

## Q5. If Pei's "trained-on-noisy" baseline is added: which dataset to fine-tune on, and what is the minimal credible protocol?

### Takeaway
There are two defensible options:
- **(A) Caltech-256 with Pei's exact split.** Best comparability with the closest prior work, CC BY 4.0, moderate cost.
- **(B) Imagenette.** Cheapest, ImageNet-native, so the frozen and fine-tuned models share a label space.

**Prefer (A) if the paper targets TPAMI/TIP-level reviewers** who will compare against Pei. Use (B) if compute is the binding constraint.

Minimal credible protocol:
- ResNet-18 from ImageNet weights, with three arms:
  1. Fine-tuned on clean images.
  2. Fine-tuned on mixed-density S&P (the Pei/Lin "trained on degraded" arm).
  3. Optionally, fine-tuned on filtered images (Lin Setup 3 / Nazaré).
- Evaluate each arm on the clean, noisy and every-filter test sets.
- Use 3 seeds and report mean ± sd.

### Cited Findings
- **Pei protocol (full text):**
  - Caltech-256, 257 classes; 60 random training images per class with 20% held out for validation; remaining images = test.
  - ImageNet-pretrained networks fine-tuned; accuracy = R/N.
  - S&P s ∈ {0, …, 0.25} in steps of 0.05.
  - Training on mixed S&P levels reaches 69.5% at s=0.25.
  - — `reports/Tuz biber giderme ve sınıflandırma (sade anlatım).md` §1; DOI [10.1109/TPAMI.2019.2950923](https://doi.org/10.1109/TPAMI.2019.2950923)
- **Lin 2021**, same split, three setups — [arXiv 2101.09606](https://arxiv.org/abs/2101.09606):
  1. Train on clean (restoration helps).
  2. Fine-tune on mixed-level degraded images ("greatly increases" accuracy; restoration then "hurts").
  3. Fine-tune on restored images (improves over Setup 1).
- **Nazaré 2017:**
  - One network per data version (noisy or median-restored).
  - S&P-trained + median-restored models beat noisy-trained ones on CIFAR-10/SVHN.
  - In the cross-version table, training at p=0.3–0.4 gave the best mean accuracy over all test versions.
  - — [author PDF](https://sites.icmc.usp.br/moacir/papers/Nazare_CIARP2017_DNN-Noise.pdf)
- **Geirhos 2018:** networks trained on S&P exceed 70% on S&P but generalise poorly to other noise. Trained from scratch, 100 epochs. — [arXiv 1808.08750](https://arxiv.org/abs/1808.08750)
- **Vasiljevic et al.:** fine-tuning a pretrained model with degraded images "allows it to regain much of the lost accuracy" (blur). — [arXiv 1611.05760](https://arxiv.org/abs/1611.05760)
- **Caltech-256 size:** 30,607 images, CC BY 4.0. — [CaltechDATA](https://data.caltech.edu/records/nyy15-4j048)
- **Imagenette size:** 9,469 / 3,925 (160/320 versions), Apache-2.0. — [fastai/imagenette](https://github.com/fastai/imagenette); [TFDS](https://www.tensorflow.org/datasets/catalog/imagenette?hl=pl)

### Inferences
- **Training on noisy data needs no MATLAB.** Channel-wise S&P can be generated on the fly in PyTorch (per-element Bernoulli mask, half salt and half pepper, as in skimage/`imnoise`). Only the *test* images go through the MATLAB filters.
  - Arm 3 (train on filtered images) does need MATLAB on the training set: about 12k–15k images × 6 filters × densities, which is the costliest arm. Make it optional, or restrict it to the 2 best filters.
- **Caltech-256 cost under Pei's split [OWN arithmetic].** 257 × 60 = 15,420 training (incl. validation) images and 30,607 − 15,420 = **15,187 test images**.
  - Filtering all of them at 224² = 762 M px per density per method, about 2× DIV2K.
  - To cut cost, evaluate on a **fixed class-balanced test subset** (e.g., 20 per class = 5,140 images, ≈ 258 M px) and state it. This departs from Pei's "all remaining" test set.
- **Fine-tune compute (rough, unverified estimate):**
  - Full ResNet-18 fine-tuning on ~12k images at 224², 10–15 epochs, is feasible overnight on CPU, and about 1 hour on a consumer GPU.
  - A cheaper credible variant is to fine-tune only `layer4` and `fc`.
  - Pei fine-tuned whole networks, so say which variant was used.
- **Noise schedule for arm 2:** sample density uniformly from {0, 10, 30, 50, 70, 90}% per image (mixed level), following Pei/Lin. Optionally add one "matched" model per density (Pei's "Diag." arm), which costs ×5 training runs.
- **Interpretation.** If arm 2 beats every filter + frozen-classifier combination, the paper's claim must shift to the "classifier cannot be retrained" deployment scenario plus filter cost. This is exactly the reviewer objection anticipated in the earlier report. Also report arm 2 on *clean* inputs, since the clean-accuracy cost of noisy training is part of the trade-off.

### Gaps
- Whether Pei added S&P per channel is not stated in the text (the figure suggests colored specks).
- No published wall-clock numbers for ResNet-18 fine-tuning on Caltech-256 on CPU were found; the estimate above is rough.

---

## Q6. Final ranked recommendation and minimum sample size per noise level

### Takeaway

**Ranked recommendation**

| Role | Rank | Dataset | Notes |
|---|---|---|---|
| Primary labeled evaluation | 1 | **ImageNet-1k val, class-balanced 10/class = 10,000 images** | 5/class = 5,000 as the minimum fallback. Resize 256 → CenterCrop 224 → own lossless channel-wise S&P → filter → frozen ResNet-18. Report true top-1 and agreement-with-clean. |
| Secondary / fine-tuning | 2 | **Caltech-256 with Pei's split** | Fine-tune ResNet-18: clean vs mixed-S&P (vs filtered); test on a class-balanced test subset. |
| | 2-alt | **Imagenette** | Cheaper alternative, ImageNet-native. |
| | 3 | **Tiny ImageNet val (10k)** | Low-resolution ablation only, after the leakage check. |
| Pixel fidelity | 1 | **CBSD68** | Comparable to published classical-filter PSNRs. |
| | 2 | **DIV2K valid (100)** | High-resolution; replaces the 900-image DIV2K set. |
| | 3 | Optional: Kodak24 full-size | |
| | — | 4 grayscale classics (Kaçar & Tunga) | Reproduction check only. |

**Minimum sample size.** With 1,000 images per level, only large filter gaps are detectable. Close pairs need several thousand images:
- From our own data, ≥5,000 per level with Holm correction is needed to resolve 2–3-point differences when 5–10% of images are discordant.
- **10,000** gives about 80% power for a 2-point difference at 10% discordance (α=0.05/15).

### Cited Findings
- **McNemar power (Connor 1987, as given in SAS PROC POWER):**
  - Formula: N = [z₁₋α·√(p₁₀+p₀₁) + z_power·√(p₁₀+p₀₁ − (p₀₁−p₁₀)²)]² / (p₀₁−p₁₀)².
  - Connor is slightly conservative; Miettinen is slightly anticonservative.
  - — [SAS/STAT PROC POWER, paired-proportions formulas](https://support.sas.com/documentation/cdl/en/statug/66103/HTML/default/statug_power_details55.htm). Connor RJ, *Biometrics* 43(1):207–211, 1987 (citation from the search result; paper not read).
- **Empirical discordance on the current 1,000 Tiny-test images [OWN DATA]** (`results/per_image.csv`, top-1 agreement; required N uses Connor two-sided, 80% power):

  | Density | Pair | Acc A / B | Discordant | N (α=.05) | N (α=.05/15, Holm-worst) |
  |---|---|---|---|---|---|
  | 10% | AMF vs MDBUTMF | 31.1 / 45.5 | 22.8% | 84 | 154 |
  | 10% | HDMR vs EMPR | 46.2 / 42.9 | 7.5% | 538 | 979 |
  | 10% | HDMR vs MDBUTMF | 46.2 / 45.5 | 8.9% | 14,254 | 25,906 |
  | 10% | HDMR vs DAMF | 46.2 / 46.4 | 8.6% | ≈170k (equivalent) | — |
  | 30% | HDMR vs DAMF | 24.9 / 22.5 | 6.8% | 924 | 1,681 |
  | 50% | HDMR vs DAMF | 10.3 / 9.3 | 3.8% | 2,980 | 5,417 |
  | 50% | HDMR vs MDBUTMF | 10.3 / 6.7 | 5.4% | 325 | 591 |
  | 70% | HDMR vs DAMF | 3.7 / 3.4 | 1.9% | 16,567 | 30,111 |
  | 90% | HDMR vs DAMF | 0.6 / 0.2 | 0.4% | 1,960 | 3,563 |

- **Generic table [OWN arithmetic, same formula]** — required N for 80% power, two-sided:

  | Discordance | Difference | N (α=.05) | N (α=.05/15) |
  |---|---|---|---|
  | 5% | 1 pt | 3,922 | 7,129 |
  | 5% | 2 pt | 979 | 1,780 |
  | 10% | 1 pt | 7,847 | 14,261 |
  | 10% | 2 pt | 1,960 | 3,563 |
  | 10% | 3 pt | 870 | 1,582 |
  | 10% | 5 pt | 312 | 567 |
  | 20% | 2 pt | 3,922 | 7,129 |
  | 20% | 3 pt | 1,742 | 3,167 |
  | 20% | 5 pt | 626 | 1,138 |

- **Precedent for 10k:** Dodge & Karam used 10,000 ImageNet val images (10 per class). — [arXiv 1604.04004](https://arxiv.org/abs/1604.04004)

### Inferences
- **Why ImageNet val is primary.**
  1. True labels.
  2. The native distribution of the frozen weights, with no 64→224 upsampling artefact.
  3. Higher baseline accuracy, which lifts the 50–90% conditions off the floor seen in Tiny. On Tiny, all filters reach ≤4% at 70% and below 1% at 90%, so ranking is impossible.
  4. Direct link to ImageNet-C (same per-channel impulse model, ResNet-18 CE published) and to Dodge & Karam (same 10/class design).
  5. MATLAB cost of 0.7–1.4× the DIV2K work already done.
- **Why Caltech-256 is secondary.** It is the only route to a like-for-like comparison with Pei at s=0.1 (the shared level) and extends Pei to 10–90% with removal methods, which Pei never tested. CC BY 4.0 allows releasing the noisy and filtered copies.
- **Pixel set.** CBSD68 makes PSNR/SSIM comparable with SeConvNet's classical-filter numbers. DIV2K-valid keeps a high-resolution regime at a ninth of the current cost.
- **Sample size guidance.**
  - Use **≥5,000 images per density** as the floor and 10,000 as the target.
  - With 15 filter pairs, report Holm-adjusted exact McNemar p-values *and* 95% CIs of the paired accuracy difference.
  - For pairs that are practically identical (e.g., HDMR vs DAMF at 10%), use an equivalence test (TOST with a ±1-point margin) instead of saying "no difference".
  - Discordance on ImageNet-224 is likely higher than on Tiny, which raises the required N somewhat (see the generic table). Re-run the power calculation on a 1,000-image pilot before committing to 5k vs 10k.
- **Continuous metrics.** For PSNR/SSIM (paired Wilcoxon), even 68 (CBSD68) or 100 (DIV2K-valid) images give very large power. The current p≈1e-148 at n=900 shows that n can be cut without losing significance.

### Gaps
- The power numbers are computed from Tiny-ImageNet agreement data. ImageNet-224 true-label discordance rates are unknown until a pilot is run.
- The Connor 1987 paper itself was not read; the formula was taken from SAS documentation.
- Actual MATLAB per-image runtimes at 224² vs 854×480 for each filter (especially adaptive-window filters at 90%) were not measured here. The pixel-count scaling is an approximation.
