# Effects of image noise (especially salt-and-pepper / impulse) and classical denoising on CNN classification accuracy

Scope note: Primary sources were read as full text (arXiv PDFs, author PDFs, official code) wherever possible. Numbers below were taken directly from those texts. Anything not seen in a primary source is marked **UNVERIFIED**.

---

## Q1. Pei et al., TPAMI 2019/2021: what exactly was done for salt-and-pepper?

### Takeaway
The TPAMI paper is **closed access**. Unpaywall reports `is_oa: false` and no repository copy, and no open PDF was found. Its salt-and-pepper levels, the removal method used, and the accuracy numbers therefore **could not be verified**. What can be verified: S&P is one of 9 degradations; the classifiers were AlexNet, VGG-16 and ResNet-50 on Caltech-256 (all 257 classes), per a secondary source; and the paper's overall conclusion is that degradation removal helps little compared with training on degraded images.

### Cited Findings
- Full citation (verified via Semantic Scholar/DBLP metadata): Yanting Pei, Yaping Huang, Qi Zou, Xingyuan Zhang, Song Wang, "Effects of Image Degradation and Degradation Removal to CNN-Based Image Classification," IEEE TPAMI, DOI 10.1109/TPAMI.2019.2950923, PubMed 31689183, published online Nov 2019. The vol. 43, pp. 1239–1253 (2021) print details come from the task brief and match the DBLP key `PeiHZZ021`. — [Semantic Scholar API record](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/TPAMI.2019.2950923?fields=title,openAccessPdf,externalIds,abstract); [Semantic Scholar page](https://www.semanticscholar.org/paper/Effects-of-Image-Degradation-and-Degradation-to-Pei-Huang/971267ee7c962924fc66b26c63680c3d78b04d64)
- Abstract (verified): the paper studies 9 degradations: hazy, motion-blurred, fish-eye, underwater, low-resolution, **salt-and-peppered**, white Gaussian noise, Gaussian-blurred and out-of-focus. It asks three questions: (1) whether accuracy drops, (2) whether including degraded images in training avoids the drop, and (3) whether existing removal algorithms help. — [Semantic Scholar API record](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/TPAMI.2019.2950923?fields=title,openAccessPdf,externalIds,abstract)
- Open-access status: Unpaywall returns `"is_oa": false`, `"oa_status": "closed"`, `"has_repository_copy": false`. First author's affiliation: Beijing Key Laboratory of Traffic Data Analysis and Mining, Beijing Jiaotong University. — [Unpaywall API](https://api.unpaywall.org/v2/10.1109/TPAMI.2019.2950923?email=research@example.org)
- Secondary source (Lin 2021, EPFL report) describing the TPAMI protocol:
  - Its Table 2.1 lists the TPAMI paper's classifiers as **AlexNet, VGG-16, ResNet-50**.
  - Lin writes "We follow [30] to use all 257 categories" of Caltech-256, which has 30,607 images. With 60 training images per class, that split is Lin's; whether TPAMI used the same 60/class split is **UNVERIFIED**.
  - Gaussian blur uses "Gaussian kernel of size 13 following [30]".
  - "In [30], the authors noticed that training classification networks on degraded images can also improve their performance on degraded images, and the restoration network does not have improvements in this situation."
  - "the restoration network hurts the final performance, which is also noticed in [30]".
  — [Lin 2021, arXiv 2101.09606](https://arxiv.org/abs/2101.09606)
- arXiv preprint (Pei, Huang, Zou, **Zang**, Zhang, Wang, "Effects of Image Degradations to CNN-based Image Classification," arXiv:1810.05552, Oct 2018). Note that the preprint has one extra author, Hao Zang.
  - It covers only 4 degradations: hazy, underwater, motion blur and fish-eye. There is **no salt-and-pepper**.
  - Classifiers: AlexNet and VGGNet-16 on Caffe. Degraded images were synthesized from all of Caltech-256 at 7 degradation levels. The authors also collected real hazy datasets: Haze-20 (4,610 images, 20 classes) and HazeClear-20 (150 images per class).
  - Removal methods tested on test images: one haze-removal algorithm, one deblurring algorithm, and one fish-eye distortion-correction algorithm.
  - Conclusion: removal "can sometimes help ... especially for hazy and motion-blurred images. But the degradation removal could never lead to a classification accuracy close to the level of training and testing both on original clear images ... for degraded images, training and testing directly without degradation removal actually produces the best accuracy."
  — [arXiv 1810.05552](https://arxiv.org/abs/1810.05552) ([PDF](https://arxiv.org/pdf/1810.05552))
- Preprint Table VI example rows, as extracted from the PDF text. Subtable and network labels are partly garbled in the extraction, so treat the row assignment as approximate.
  - One subtable (motion blur, by order): clean accuracy 81.0; at the first degraded level, w/o DM 45.1, w DM 50.3, Diag. (train and test at the same level) 72.6.
  - Fish-eye subtable: w/o DM 25.4 vs w DM 20.0 vs Diag. 73.7, so removal *hurt* there.
  — [arXiv 1810.05552 PDF](https://arxiv.org/pdf/1810.05552)

### Inferences
- Lin (2021) states the TPAMI paper found that restoration does not help, or hurts, once the classifier is trained on degraded images. The preprint shows "Diag." far above "w DM". Together these suggest the TPAMI S&P result probably follows the same pattern, but that is an inference, not a verified S&P number.
- The TPAMI paper's specific S&P removal method (median filter or otherwise) is unknown. It should be cited for S&P only at the level of the abstract: "S&P was among the 9 degradations studied."

### Gaps
- S&P density levels, the S&P removal algorithm, and S&P accuracy tables in TPAMI: **UNVERIFIED**. The paper is paywalled at IEEE Xplore, not open access per Unpaywall, and no author or academia.edu copy was found. ResearchGate lists it ([link](https://www.researchgate.net/publication/336969335_Effects_of_Image_Degradation_and_Degradation_Removal_to_CNN-Based_Image_Classification)) but was not fetched. Institutional IEEE Xplore access is needed.

---

## Q2. Other studies measuring classification on noisy and/or denoised images

### Takeaway
Most large studies (Dodge & Karam, ImageNet-C, Roy et al., Lin) measure **as-is** pretrained or clean-trained classifiers on degraded inputs and find large drops. Only a few apply a **classical denoiser before classification**:
- Nazaré et al. 2017: 3×3 median for S&P, NLM for Gaussian.
- ImageNet-C appendix: NLM.
- Feature squeezing: 2×2/3×3 median on clean and adversarial inputs.
- Hosseini et al. 2017: a weighted-average impulse filter.

The consistent pattern: median filtering helps against S&P, NLM/Gaussian-type smoothing often *hurts* through blur, and filtering clean images costs some accuracy unless the model is trained on filtered data.

### Cited Findings

**(a) Roy, Ghosh, Bhattacharya, Pal: "Effects of Degradations on Deep Neural Network Architectures," arXiv:1807.10108 (v1 Jul 2018, v6 18 Feb 2025; no venue listed, Indian Statistical Institute Kolkata). Code: github.com/prasunroy/cnn-on-degraded-images** — [arXiv](https://arxiv.org/abs/1807.10108)
- Classifiers: VGG-16, VGG-19, ResNet-50, Inception-v3, MobileNet, CapsuleNet. The CNN backbones get new FC heads (1024-1024-n). — [PDF v6](https://arxiv.org/pdf/1807.10108v6)
- Datasets:
  - "Synthetic digits": MNIST digits on COCO backgrounds, 12,000 images, 10 classes.
  - "Natural images": 8 classes, 5,724 train and 1,175 validation images.
  — [PDF v6](https://arxiv.org/pdf/1807.10108v6)
- Degradations: Gaussian white noise, Gaussian color noise, **salt-and-pepper (density d = 0 to 1, step 0.1)**, Gaussian blur (kernel 3×3 to 51×51), motion blur (1 to 31), JPEG (q 30 to 0). — [PDF v6](https://arxiv.org/pdf/1807.10108v6)
- Protocol: "we first train the network with the original noise-free training split. Then we evaluate ... on the validation split ... degrade the validation images". That makes this a **clean-trained, as-is test**. **No denoising filter is used.** — [PDF v6](https://arxiv.org/pdf/1807.10108v6)
- S&P result: CapsuleNet is slightly worse on clean images but "begins to outperform other CNNs when noise density d ≥ 0.2" and "retains its superior recognition rate up to d ≤ 0.8". Deeper networks are more sensitive to perturbations. Per-level accuracies appear only in figures (Figs. 3–4) and could not be extracted as numbers. — [PDF v6](https://arxiv.org/pdf/1807.10108v6)
- Proposed NTT (non-trainable/trainable) layer: "introducing the NTT layer in VGG-19 trades off 6% baseline accuracy in favor of up to 68% improvement in the presence of Gaussian color and salt-and-pepper noise." — [PDF v6](https://arxiv.org/pdf/1807.10108v6)

**(b) Nazaré, Paranhos da Costa, Contato, Ponti: "Deep Convolutional Neural Networks and Noisy Images," CIARP 2017, LNCS 10657, pp. 416–424, DOI 10.1007/978-3-319-75193-1_50. Code: tiagosn/dnnnoise2017.** This is the most directly relevant S&P plus classical-filter study. — [Author PDF](https://sites.icmc.usp.br/moacir/papers/Nazare_CIARP2017_DNN-Noise.pdf); [Springer](https://link.springer.com/chapter/10.1007/978-3-319-75193-1_50)
- Datasets: MNIST, CIFAR-10, SVHN, each with its standard train/test split. Networks: a LeNet-5-like CNN for MNIST and a CNN based on "base model C" for CIFAR-10/SVHN, in Keras. — [Author PDF](https://sites.icmc.usp.br/moacir/papers/Nazare_CIARP2017_DNN-Noise.pdf)
- Noise and restoration:
  - Gaussian σ = {10, 20, 30, 40, 50}, restored with NLM (7×7 patch, 11×11 window, h = σ).
  - **S&P p = {0.1, 0.2, 0.3, 0.4, 0.5}, restored with a 3×3 median filter.**
  - This gives 21 dataset versions. **A separate network is trained on each version** (trained on degraded or restored data, not as-is), and every model is tested on all versions. — [Author PDF](https://sites.icmc.usp.br/moacir/papers/Nazare_CIARP2017_DNN-Noise.pdf)
- Table 2 (train and test on the same version), S&P, noisy → median-restored:
  - CIFAR-10 (clean 0.8192): p=0.1 0.7227→0.7613; p=0.2 0.6902→0.7508; p=0.3 0.6088→0.7138; p=0.4 0.5610→0.6921; p=0.5 0.5398→0.6627.
  - SVHN (clean 0.9438): p=0.1 0.9308→0.9418; p=0.3 0.9095→0.9301; p=0.5 0.8889→0.9228.
  - MNIST (clean 0.9903): p=0.1 0.9799→0.9861; p=0.5 0.9437→0.9426, so differences are negligible.
  — [Author PDF](https://sites.icmc.usp.br/moacir/papers/Nazare_CIARP2017_DNN-Noise.pdf)
- Gaussian with NLM: "Despite the increase in PSNR when employing NLM for denoising, accuracy decreased when classifying data restored by this method", which the authors attribute to blur. Example: CIFAR-10 at σ=50, noisy 0.6608 vs NLM 0.6277. — [Author PDF](https://sites.icmc.usp.br/moacir/papers/Nazare_CIARP2017_DNN-Noise.pdf)
- Average PSNR for S&P (CIFAR-10, noisy → median-restored): p=0.1 15.23→25.89 dB; p=0.5 9.23→17.04 dB. — [Author PDF](https://sites.icmc.usp.br/moacir/papers/Nazare_CIARP2017_DNN-Noise.pdf)
- Cross-version generalization (Table 3, mean accuracy over all 21 test versions):
  - CIFAR-10: the clean-trained model gets 43.50±21.84%; the best, trained on S&P p=0.4 + median, gets 57.83±13.71%.
  - MNIST: clean-trained 93.13% vs best 97.27% (trained on S&P p=0.3).
  - SVHN: 68.21% vs best 83.41% (trained on S&P p=0.2).
  — [Author PDF](https://sites.icmc.usp.br/moacir/papers/Nazare_CIARP2017_DNN-Noise.pdf)

**(c) Hendrycks & Dietterich: "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations" (ImageNet-C), ICLR 2019, arXiv:1903.12261** — [arXiv](https://arxiv.org/abs/1903.12261)
- 15 corruptions × 5 severities. "Impulse noise is a color analogue of salt-and-pepper noise and can be caused by bit errors." — [PDF](https://arxiv.org/pdf/1903.12261)
- Official code: `impulse_noise` uses `skimage.util.random_noise(mode='s&p', amount=c)` with c = [.03, .06, .09, 0.17, 0.27] for severities 1–5. — [make_imagenet_c.py](https://raw.githubusercontent.com/hendrycks/robustness/master/ImageNet-C/create_c/make_imagenet_c.py)
- Models are evaluated as-is, being standard ImageNet-trained. Table 1 gives Corruption Error normalized to AlexNet = 100. Impulse CE: SqueezeNet 105, VGG-11 100, VGG-19 95, VGG-19+BN 88, ResNet-18 91, ResNet-50 83. Clean top-1 error: AlexNet 43.5, ResNet-50 23.9. — [PDF](https://arxiv.org/pdf/1903.12261)
- Classical denoising preprocessing (Appendix F): NLM with Donoho–Johnstone noise estimation "increased the mCE from 76.7% to 82.1%". The authors attribute this to NLM stripping subtle details (blur) even on noise-free images. By contrast, CLAHE preprocessing slightly lowered errors (ResNet-50 clean error 23.87→23.55%). — [PDF](https://arxiv.org/pdf/1903.12261)

**(d) Dodge & Karam: "Understanding How Image Quality Affects Deep Neural Networks," arXiv:1604.04004 (2016)** — [arXiv](https://arxiv.org/abs/1604.04004)
- Venue: QoMEX 2016 (8th Int. Conf. on Quality of Multimedia Experience). This comes from general knowledge and is **not confirmed in the fetched text**.
- Networks: Caffe Reference (AlexNet), VGG-CNN-S, VGG-16, GoogLeNet, using **pretrained Caffe weights with no fine-tuning**. — [PDF](https://arxiv.org/pdf/1604.04004)
- Data: a 10,000-image subset of the ILSVRC-2012 validation set (10 per class).
- Distortions: JPEG (q 2–20), JPEG2000 (PSNR 20–40), additive Gaussian noise (σ 10–100), Gaussian blur (σ 1–9) and contrast. **No salt-and-pepper and no denoising.** — [PDF](https://arxiv.org/pdf/1604.04004)
- Findings: networks are "very sensitive to blur" and to noise. "At a noise standard deviation of 90 the networks performance becomes less than 20% on average", while the images remain recognizable to humans. VGG-16 and GoogLeNet degrade more slowly under noise. Networks are resilient to JPEG/JP2K except at very low quality (JPEG q<10, JP2K PSNR<30). — [PDF](https://arxiv.org/pdf/1604.04004)

**(e) Vasiljevic, Chakrabarti, Shakhnarovich: "Examining the Impact of Blur on Recognition by Convolutional Networks," arXiv:1611.05760 (v2 May 2017)** — [arXiv](https://arxiv.org/abs/1611.05760)
- Blur only (defocus, camera and subject motion). **No noise or S&P.** Networks trained on sharp images "suffer a significant degradation in performance" on blurred images. "Fine-tuning a pre-trained model with blurred images added to the training set allows it to regain much of the lost accuracy", with good generalization across blur types and degrees. — [PDF](https://arxiv.org/pdf/1611.05760)

**(f) Liu, Wen, Liu, Wang, Huang: "When Image Denoising Meets High-Level Vision Tasks: A Deep Learning Approach," IJCAI 2018, arXiv:1706.04284** — [arXiv](https://arxiv.org/abs/1706.04284)
- **Gaussian noise only** (σ = 15/30/45/60 for the classification experiments). **No S&P.**
- Setup: VGG-16 trained on clean ImageNet, evaluated on the ILSVRC2012 validation set. Compared: noisy input; CBM3D (a classical denoiser) + VGG; a separately trained denoiser + VGG; and joint training. — [PDF](https://arxiv.org/pdf/1706.04284)
- Table 2, top-1 accuracy (noisy→VGG / CBM3D+VGG / Joint):
  - σ=15: 62.4 / 68.2 / 69.9
  - σ=30: 44.4 / 62.3 / 67.0
  - σ=45: 24.3 / 55.2 / 63.0
  - σ=60: 11.4 / 50.0 / 59.2
  - Top-5 at σ=60: 26.3 / 74.2 / 81.8.
- Here a classical denoiser (CBM3D) gives **large recoveries** for an as-is classifier. — [PDF](https://arxiv.org/pdf/1706.04284)

**(g) Lin, X.: "Learning degraded image classification with restoration data fidelity," arXiv:2101.09606 (Jan 2021; EPFL semester project report, not peer reviewed)** — [arXiv](https://arxiv.org/abs/2101.09606)
- Classifiers: AlexNet, GoogLeNet, VGG-16, ResNet-50, from torchvision with ImageNet pretraining, then fine-tuned on clean Caltech-256: 257 classes, 30,607 images, 60 training images per class, 20% of those held out for validation, the rest used for test. — [PDF](https://arxiv.org/pdf/2101.09606)
- Main degradation: AWGN σ 0–0.5, restored by DnCNN (a learned denoiser). Appendix A adds **salt-and-pepper (channel-independent, p = 0–0.5)**, Gaussian blur, motion blur and rectangle crop. These are tested only in Setup 1 (trained on clean, as-is), with results shown only as a plot (Fig. A.2). **No S&P denoising.** — [PDF](https://arxiv.org/pdf/2101.09606)
- Setups:
  1. Train on clean: the restoration network (DnCNN) raises accuracy.
  2. Fine-tune on mixed-level degraded images: this "greatly increases" accuracy, and the restoration network then "hurts the final performance, which is also noticed in [Pei TPAMI]".
  3. Fine-tune on restored images: performance improves over Setup 1.
  — [PDF](https://arxiv.org/pdf/2101.09606)

**(h) Xu, Evans, Qi: "Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks," NDSS 2018, arXiv:1704.01155.** This is median smoothing as a classical preprocessing step. — [arXiv](https://arxiv.org/abs/1704.01155)
- Uses the median filter because it "is particularly effective at removing sparsely-occurring black and white pixels in an image (descriptively known as salt-and-pepper noise), whilst preserving edges". Window sizes are 2×2 and 3×3. — [PDF](https://arxiv.org/pdf/1704.01155)
- Table 3, accuracy on **legitimate (clean) inputs** after median smoothing, with the model **not retrained**:
  - MNIST: 99.43% → 99.28% (2×2) and 98.95% (3×3).
  - CIFAR-10: 94.84% → 89.29% (2×2).
  - ImageNet: 69.70% → 65.40% (2×2) and 62.10% (3×3).
  - Accuracy on adversarial inputs rises sharply. For example, CIFAR-10 "All attacks" goes from 2.27% to 77.27% with 2×2 median, and ImageNet from 2.78% to 68.11%.
  - The specific model architectures per dataset (reportedly a 7-layer CNN, DenseNet and MobileNet) were seen only partially in the extracted text. The 7-layer CNN for MNIST is visible; **DenseNet/MobileNet are UNVERIFIED** here.
  — [PDF](https://arxiv.org/pdf/1704.01155)

**(i) Hosseini, Xiao, Poovendran: "Google's Cloud Vision API Is Not Robust To Noise," arXiv:1704.05051 (2017)** — [arXiv](https://arxiv.org/abs/1704.05051)
- Adds impulse (salt-and-pepper) noise to images queried against the black-box Google Cloud Vision API. "On average 14.25% impulse noise" was enough to change labels on ImageNet images, and at 35% the attack always succeeded. — [PDF](https://arxiv.org/pdf/1704.05051)
- Classical restoration: the weighted-average impulse filter of Hosseini, Hessar & Marvasti, IEEE SPL 22(8):1050–1054, 2015. With it the API "generates mostly the same outputs for restored images as for the original images". The example in Fig. 5 is a 10% impulse noise image restored to PSNR = 33 dB. The results are qualitative, with no accuracy table. — [PDF](https://arxiv.org/pdf/1704.05051)

### Inferences
- **Fine-tuned versus as-is matters most.**
  - With as-is classifiers, classical denoising tends to help a lot: CBM3D on Gaussian noise in Liu et al., the weighted-average filter on impulse noise in Hosseini et al., and DnCNN in Lin.
  - When classifiers are trained on degraded data, restoration gives little benefit or even hurts (Pei preprint; Lin's report of Pei TPAMI).
  - Nazaré et al. is an exception *for S&P*. There, models trained on 3×3-median-restored S&P data beat models trained on noisy S&P data on CIFAR-10 and SVHN. Median filtering removes impulses with relatively little blur, while NLM on Gaussian noise hurt.
- Median filtering is not free on clean images. Feature squeezing shows a 4–8 point top-1 loss on ImageNet and about 5.5 points on CIFAR-10 without retraining. A non-switching median applied blindly to clean or lightly corrupted inputs can therefore cost accuracy, which motivates decision-based or switching filters that only alter detected impulses. This is an inference: no study found tests switching filters for classification.
- ImageNet-C "impulse noise" is per-channel S&P (skimage `s&p` on an RGB array) at densities 0.03–0.27. That is much lower than the 0.1–0.9 densities common in the classical S&P filter literature.

### Gaps
- Exact S&P per-level accuracies for Roy et al. and Lin are only in figures and were not extracted as numbers.
- The Dodge & Karam venue (QoMEX 2016) was not confirmed from a fetched page.
- Not fetched or verified, but possibly relevant leads:
  - Ghosh, Shet, Amon, Hutter, Kaup, "Robustness of deep convolutional neural networks for image degradations" (ICASSP 2018; cited as ref [18] in Lin 2021). Whether it includes S&P is unknown.
  - "A Degradation Type Adaptive and Deep CNN-Based Image Classification Model for Degraded Images" (ResearchGate listing, ~2024; [link](https://www.researchgate.net/publication/377035428_A_Degradation_Type_Adaptive_and_Deep_CNN-Based_Image_Classification_Model_for_Degraded_Images)).

---

## Q3. Are there works comparing multiple classical S&P filters by downstream classification effect (not only PSNR/SSIM)?

### Takeaway
**No study was found that compares several classical S&P filters by downstream CNN classification accuracy.** Examples of the filters in question: standard median, adaptive median (AMF), decision-based (DBA), MDBUTMF, NAMF and others. The S&P filter literature evaluates almost exclusively with PSNR/SSIM/MSE, and the classification studies above each use at most one classical impulse filter. This looks like a genuine gap in the literature.

### Cited Findings
- Classification studies that use a single classical impulse filter:
  - 3×3 median (Nazaré et al. 2017) — [PDF](https://sites.icmc.usp.br/moacir/papers/Nazare_CIARP2017_DNN-Noise.pdf)
  - 2×2/3×3 median for adversarial defense, measured on clean and adversarial accuracy (Xu et al. 2018) — [PDF](https://arxiv.org/pdf/1704.01155)
  - Weighted-average impulse filter, qualitative only (Hosseini et al. 2017) — [PDF](https://arxiv.org/pdf/1704.05051)
  - NLM only, a non-impulse-specific filter applied to all ImageNet-C corruptions (Hendrycks & Dietterich 2019) — [PDF](https://arxiv.org/pdf/1903.12261)
- Typical S&P filter papers report only restoration metrics:
  - The DCNN S&P-removal paper lists MF, AMF, DBA and MDBUTMF as "the most famous traditional median-based filter methods" and evaluates by restoration quality. — [arXiv 2302.05435](https://arxiv.org/pdf/2302.05435)
  - NAMF (non-local adaptive mean filter) is evaluated on restoration quality. — [arXiv 1910.07787](https://arxiv.org/pdf/1910.07787)
  - A PLOS ONE two-stage S&P filter notes the standard median is effective only at low density and needs larger windows above 50%, which blurs edges. — [PLOS ONE 2018](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0205736)
- In the PSNR-versus-accuracy evidence, PSNR gains do not necessarily translate into accuracy:
  - Nazaré: NLM raised PSNR but lowered accuracy. — [PDF](https://sites.icmc.usp.br/moacir/papers/Nazare_CIARP2017_DNN-Noise.pdf)
  - ImageNet-C: NLM worsened mCE from 76.7% to 82.1%. — [PDF](https://arxiv.org/pdf/1903.12261)
  - Pei preprint: removal makes images "more visually pleasant to human eyes, but may not help much for CNN-based classification". — [arXiv 1810.05552 PDF](https://arxiv.org/pdf/1810.05552)

### Inferences
- A study that ranks several classical S&P filters by both PSNR/SSIM and downstream accuracy would be novel relative to the literature found here. It should cover a fixed clean-trained classifier and a classifier fine-tuned on noisy data, across densities of about 0.1–0.9. The evidence that PSNR and accuracy can diverge (Nazaré, ImageNet-C, Pei) is the main motivation.
- Decision-based or switching filters alter only detected impulse pixels. They plausibly avoid the clean-image accuracy penalty that a plain median filter shows in feature squeezing, but this is **untested in the literature found**.

### Gaps
- The search coverage was limited: several web searches plus full-text reading of about 9 papers. Domain-specific works such as medical imaging, remote sensing or OCR that apply median or adaptive-median filtering before a CNN classifier may exist, but no verifiable quantitative one was found in this pass.
- The S&P section of Pei TPAMI could not be checked. If it compares more than one S&P removal method, it would partially answer Q3.
