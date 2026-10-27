# Classical (non-learning) salt-and-pepper / impulse noise removal filters: comparative studies, surveys, benchmark protocols

Verification legend: **[V-full]** = full text read (PDF/HTML); **[V-abs]** = abstract / repository record / publisher metadata read; **[V-snip]** = only search-engine snippet seen (treat with caution); **[UNVERIFIED]** = from background knowledge, not confirmed in this session. Do not cite UNVERIFIED items without checking.

## Q0. Catalogue of key papers (citation, methods compared, noise range, color handling, metrics, test images)

### Takeaway
The "Erkan / Enginoğlu / Memiş / Thanh" group (Çanakkale Onsekiz Mart Univ.) produced a tightly connected chain of filters (BPDF 2018 → DAMF 2018 → ARMF 2019 → ARmF 2019 → IMF 2019 → ACmF 2020 → AFMF 2020 → IAWMF 2020 → DAMRmF 2021), each benchmarked against the "classic" baselines AMF (1995), DBA (2007), NAFSM (2010), MDBUTMF (2011), AWMF (2014). Protocols are similar across papers: synthetic SPN at 10–90% (sometimes 95%), PSNR + SSIM (often IEF, sometimes VIF), mostly 8-bit grayscale "traditional" images plus TESTIMAGES and BSD subsets; runtime reported in some.

### Cited Findings

**Classic baselines**
- **SMF** — standard median filter; usually cited to Tukey JW (1977) *Exploratory Data Analysis*, Addison-Wesley (citation as used in AWMRmF reference list). [V-full: ref. list] — [Islam 2025, refs](https://doi.org/10.1186/s43067-025-00266-1)
- **AMF** — Hwang H., Haddad R.A. (1995) "Adaptive median filters: new algorithms and results", *IEEE Trans. Image Process.* 4(4):499–502. [V-full: cited in ref. list] — [Islam 2025, refs](https://doi.org/10.1186/s43067-025-00266-1). (DOI 10.1109/83.370679 [UNVERIFIED])
- **DBA** — Srinivasan K.S., Ebenezer D. (2007) "A new fast and efficient decision-based algorithm for removal of high-density impulse noises", *IEEE Signal Process. Lett.* 14(3):189–192, DOI 10.1109/LSP.2006.884018. **[UNVERIFIED — not confirmed this session]**. The SJEE 2024 review describes DBA as replacing corrupted pixels and showing "consistent and stable performance across a wide" range of densities — [Kumar et al. 2024](https://doi.org/10.2298/SJEE2403429K)
- **NAFSM** — Toh K.K.V., Isa N.A.M., "Noise Adaptive Fuzzy Switching Median Filter for Salt-and-Pepper Noise Reduction", IEEE Xplore doc 5356178, date of (online) publication 18 Dec 2009; two-stage: histogram-based noise detection + fuzzy reasoning in filtering. [V-abs] — [IEEE Xplore](https://ieeexplore.ieee.org/document/5356178). Print citation usually given as *IEEE Signal Process. Lett.* 17(3):281–284, 2010 (one reference list mis-attributes it to IEEE Trans. Consumer Electron.) [V-snip; venue not confirmed on Xplore page].
- **MDBUTMF** — "Removal of high density salt and pepper noise through modified decision based unsymmetric trimmed median filter", *IEEE Signal Process. Lett.* 18(5):287–290, May 2011, DOI 10.1109/LSP.2011.2122333. Replaces noisy pixel by trimmed median (0s and 255s removed), or window mean if all pixels are 0/255; evaluated with PSNR and IEF on **grayscale and color** images. [V-snip of abstract] — [unpaywall record](https://unpaywall.org/10.1109%2FLSP.2011.2122333). Authors Esakkirajan S., Veerakumar T., Subramanyam A.N., PremChand C.H. [UNVERIFIED — search results did not list authors].
- **AWMF** — Zhang P., Li F. (2014) "A new adaptive weighted mean filter for removing salt-and-pepper noise", *IEEE Signal Process. Lett.* 21(10):1280–1283. [V-full: ref. list] — [Islam 2025, refs](https://doi.org/10.1186/s43067-025-00266-1)

**Erkan / Enginoğlu / Memiş / Thanh group**
- **BPDF** — Erkan U., Gökrem L. (2018) "A new method based on pixel density in salt and pepper noise removal", *Turkish J. Electr. Eng. Comput. Sci.* 26(1):162–171, DOI 10.3906/elk-1705-256. Detects noisy pixel, adaptive window, replaces with most frequent noise-free value. Compared vs SMF, AMF, AFM, PSMF, DBA, MDBUTMF, NAFSM on **18 test images**; metrics **PSNR, SSIM, IEF**; better at low/medium density. [V-abs] — [TÜBİTAK journal page](https://journals.tubitak.gov.tr/elektrik/vol26/iss1/15)
- **DAMF** — Erkan U., Gökrem L., Enginoğlu S. (2018) "Different applied median filter in salt and pepper noise", *Computers & Electrical Engineering* 70:789–798, DOI 10.1016/j.compeleceng.2018.01.019. Two consecutive median filters; compared with PSMF, DBA, MDBUTMF, NAFSM; PSNR, SSIM; test images incl. Cameraman, Lena. Cameraman @30%: PSMF 28.27/0.9044, DBA 29.28/0.9324, MDBUTMF 29.44/0.7740, NAFSM 32.09/0.9494, **DAMF 36.83/0.9844** (PSNR/SSIM). [V-abs] — [ÇOMÜ açık erişim](https://acikerisim.comu.edu.tr/items/f83193c1-696e-4174-9b7e-286c98471226/full); [AVESİS](https://avesis.ankara.edu.tr/yayin/1337d003-c089-4f8f-a887-ed29e21c56b9/different-applied-median-filter-in-salt-and-pepper-noise). DAMF description ("uses two consecutive median filters") also in [SeConvNet arXiv](https://arxiv.org/abs/2302.05435).
- **ARMF (Adaptive Right Median Filter)** — Erkan U., Gökrem L., Enginoğlu S. (2019), *Uluslararası Mühendislik Araştırma ve Geliştirme Dergisi (UMAGD)* 11(2):542–550, DOI 10.29137/umagd.495904 (open access, TR-Dizin). New "right median"; **12 test images**; PSNR, SSIM; outperforms others except at 80% and 90%. Compared methods not named in abstract. [V-abs] — [ÇOMÜ açık erişim](https://acikerisim.comu.edu.tr/items/ca37f4a5-8611-46c9-b94c-84d6276d1eec/full)
- **ARmF (Adaptive Riesz mean Filter)** — Enginoğlu S., Erkan U., Memiş S. (2019) "Pixel similarity-based adaptive Riesz mean filter for salt-and-pepper noise removal", *Multimedia Tools and Applications* 78(24):35401–35418, DOI 10.1007/s11042-019-08110-1. Compared vs **AWMF, DAMF, NAFSMF, BPDF, MDBUTMF, DBA** (7 methods incl. one more per abstract) using **PSNR, SSIM, IEF, VIF**, on **20 traditional images + 40 TESTIMAGES images + 200 RGB UC Berkeley images**, densities **10–90%**; **running times also compared**. MATLAB code on File Exchange ("ARmF for Salt and Pepper noise removal", by U. Erkan). [V-abs] — [AVESİS](https://avesis.ankara.edu.tr/yayin/ae908020-73c5-47dc-8011-ce7a43860f6a/pixel-similarity-based-adaptive-riesz-mean-filter-for-salt-and-pepper-noise-removal); [MATLAB File Exchange](https://se.mathworks.com/matlabcentral/fileexchange/74363-armf-for-salt-and-pepper-noise-removal). How RGB images were noised (per channel vs per pixel) — not verified (full text paywalled).
- **IMF (Iterative Mean Filter)** — Erkan U., Thanh D.N.H., Hieu L.M., Enginoğlu S. (2019) "An Iterative Mean Filter for Image Denoising", *IEEE Access* 7:167847–167859, DOI 10.1109/ACCESS.2019.2953924. Fixed 3×3 window, mean of noise-free pixels, iterated for high density. Reported on TESTIMAGES ("IMAGESTEST") vs NAFSMF etc.; sources disagree on headline number (30.04 dB/0.8753 vs 33.67 dB/0.9252). Code: github.com/uerkan80/IMF, MATLAB FEX 73647. [V-snip/V-abs] — [AVESİS](https://avesis.comu.edu.tr/yayin/ada4bfb8-1de7-4689-84d3-6c68d5f7a744/an-iterative-mean-filter-for-image-denoising); [MATLAB FEX](https://www.mathworks.com/matlabcentral/fileexchange/73647-imf)
- **ACmF (Adaptive Cesàro mean Filter)** — Enginoğlu S., Erkan U., Memiş S. (2020) "Adaptive Cesáro mean filter for salt-and-pepper noise removal", *El-Cezeri J. Sci. Eng.* 7(1):304–314. [V-full: ref. list] — [Islam 2025, refs](https://doi.org/10.1186/s43067-025-00266-1); [ÇOMÜ record](https://acikerisim.comu.edu.tr/items/78c7f025-91ca-4362-99b3-972dfa79a34e/full)
- **AFMF (Adaptive Frequency Median Filter)** — Erkan U., Enginoğlu S., Thanh D.N.H., Hieu L.M. (2020) "Adaptive frequency median filter for the salt and pepper denoising problem", *IET Image Processing* 14(7):1291–1302, DOI 10.1049/iet-ipr.2019.0398. AMF-style adaptive window, frequency-based estimate instead of median. Tested on "natural images of the MATLAB library" and **TESTIMAGES**. [V-abs] — [ÇOMÜ açık erişim](https://acikerisim.comu.edu.tr/items/4654f17c-4781-46dc-bdb2-05aaf17e401c/full). A search snippet says the paper has a runtime table on 40 images where MF and ACWMF are fastest and TVL1 slowest [V-snip] — [ResearchGate](https://www.researchgate.net/publication/337831284_Adaptive_Frequency_Median_Filter_for_the_Salt_and_Pepper_Denoising_Problem)
- **IAWMF (Improved AWMF)** — Erkan U., Thanh D.N.H., Enginoğlu S., Memiş S. (2020) "Improved adaptive weighted mean filter for salt-and-pepper noise removal", *2020 Int. Conf. on Electrical, Communication, and Computer Engineering (ICECCE)*, Istanbul, 14–15 Apr 2020, pp. 1–5; Scopus EID 2-s2.0-85091900048. [V-abs] — [AVESİS](https://avesis.comu.edu.tr/yayin/f3d745a9-ee58-4718-9657-23b7d49e038e/improved-adaptive-weighted-mean-filter-for-salt-and-pepper-noise-removal). DOI 10.1109/ICECCE49384.2020.9179351 [UNVERIFIED]. Abstract/datasets not available on record page.
- **DAMRmF** — Memiş S., Erkan U. (2021) "Different adaptive modified Riesz mean filter for high-density salt-and-pepper noise removal in grayscale images", *Avrupa Bilim ve Teknoloji Dergisi / Eur. J. Sci. Technol.* 23:359–367. [V-full: ref. list] — [Islam 2025, refs](https://doi.org/10.1186/s43067-025-00266-1)
- Note: the user's list item "ARmF/ACmF/ARMF" covers three distinct filters: ARmF (Riesz mean, 2019 MTAP), ACmF (Cesàro mean, 2020 El-Cezeri), ARMF (Right Median, 2019 UMAGD).

**Other**
- **NAMF** — Zhang H., Zhu Y., Zheng H. (2019, rev. 2020) "NAMF: A Non-local Adaptive Mean Filter for Salt-and-Pepper Noise Removal", arXiv:1910.07787 (no journal venue listed on arXiv). **Not** from the Erkan group. Compared vs **AMF, NAFSMF, AWMF, AFSWMF [ref 15], BPDF, DAMF**; **PSNR, SSIM** (no IEF); **16 typical images** (Barbara, Elaine, Goldhill, Lena, Man, Peppers, Yacht, Zelda, Baboon, House, Boat, Cameraman, Einstein, Face, Straw, Couple) + **40 TESTIMAGES**; 8-bit grayscale only; runtime in Fig. 7 (i7 2.2 GHz, 16 GB). Example Lena @90%: AMF 20.06, NAFSMF 23.77, AWMF 26.12, BPDF 10.87, DAMF 25.91, **NAMF 27.57 dB**; Barbara @10%: NAMF 41.31 dB vs DAMF 33.68. [V-full HTML] — [arXiv abs](https://arxiv.org/abs/1910.07787); [arXiv HTML v2](https://arxiv.org/html/1910.07787v2)
- **AWMRmF** — Islam M.J. (2025) "Adaptive weight-modified Riesz mean filter for high-density salt-and-pepper noise removal", *J. Electr. Syst. Inf. Technol.* 12:76, DOI 10.1186/s43067-025-00266-1 (open access; arXiv 2504.18251). Compared vs AFMF, AWMF, ACmF, ARmF, IAWMF, DAMRmF; **26 color photos from Pixabay** (e.g. 427×640, 397×640, 476×640) + Lena; densities **60–95%**; PSNR, SSIM (SSIM defined with L=255 "for 8-bit grayscale" — unclear whether color images were converted to gray); MATLAB R2023b, i7-8665U. Mean PSNR over 26 images: AFMF 22.05, AWMF 24.79, ACmF 24.75, ARmF 24.84, IAWMF 24.34, DAMRmF 24.88, AWMRmF 25.47 dB. Authors explicitly chose Pixabay "instead of using a standard benchmark dataset". [V-full] — [Islam 2025](https://doi.org/10.1186/s43067-025-00266-1); [arXiv PDF](https://arxiv.org/pdf/2504.18251)
- **SeConvNet (DL, but benchmarks classical filters)** — Rafiee A.A., Farhang M. (2023) "A deep convolutional neural network for salt-and-pepper noise removal using selective convolutional blocks", *Applied Soft Computing* 145:110535, DOI 10.1016/j.asoc.2023.110535; arXiv:2302.05435. Compared vs ADKIF, NLSF-MLP, NLSF-CNN, **ARmF, ACmF, IAWMF**, NAHAT, **DAMRmF**; densities **10–95%**; PSNR, SSIM; test sets: **20 traditional 512×512 gray images** (Baboon, Barbara, Blonde Woman, Boat, Bridge, Cameraman, Dark Haired Woman, Einstein, Elaine, Flintstones, Flower, Hill, House, Jet Plane, Lake, Lena, Living Room, Parrot, Peppers, Pirate), **BSD68** (gray, 321×481), **CBSD68** (color); trained on 400 180×180 gray images and 432 BSD color images. Mean PSNR (10–95%) BSD68: ARmF 27.95, ACmF 27.69, IAWMF 28.71, DAMRmF 27.67, SeConvNet 31.08; CBSD68: ARmF 27.43, IAWMF 28.00, DAMRmF 26.94, SeConvNet 34.73. Notes classical filters "introduce false color artifacts" on color images. Code: github.com/AliRafiee7/SeConvNet. **No runtime comparison** in the paper (no timing table found in full text). [V-full] — [arXiv](https://arxiv.org/abs/2302.05435)
- **Xing et al. (2019) "Deep CNN for removal of salt and pepper noise"**, *IET Image Processing*, DOI 10.1049/iet-ipr.2018.6004 — snippet claims the CNN denoises faster than DBA, NAFSM, FDBA, DBUTMF, NTF, AWMF, DAMF (Table 7) and gives AWMF/DAMF PSNR on Bridge at 10–90%. [V-snip only; full text 403; volume/pages/authors not verified] — [Wiley](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/iet-ipr.2018.6004)

**Color noise modelling (how S&P is applied to RGB)**
- Two models exist in tooling: (a) **independent per channel** — each pixel *and channel* gets its own salt/pepper draw, producing colored speckles (Julia Noise `salt_pepper`; NVIDIA DALI `per_channel=True`); (b) **per pixel / correlated** — one draw applied to all channels, giving pure black/white dots (Julia `salt_pepper_chn`, DALI default). — [Julia Noise docs](https://docs.juliahub.com/Noise/qByhT/0.2.0/man/salt_pepper); [NVIDIA DALI docs](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/dali_dynamic/operations/nvidia.dali.experimental.dynamic.noise.salt_and_pepper.html)
- Stupák (Radioengineering 2001) calls these "non-correlated" vs "full-correlated" models; a USPTO patent describes intermediate models where 1, 2 or 3 channels may be corrupted. — [Radioengineering 2001 PDF](https://www.radioeng.cz/fulltexts/2001/01_03_21_27.pdf); [USPTO 10572978](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10572978) [V-snip]
- None of the classical-filter papers whose text I read (NAMF, AWMRmF, SeConvNet) state explicitly which color model they used; SeConvNet treats C=3 channels jointly in the network. [V-full, absence]

### Inferences
- Because MATLAB `imnoise(...,'salt & pepper')` operates element-wise on arrays, papers that noise RGB images with it are very likely using the independent-per-channel model — but this is an inference; no paper in this set confirms it (MATLAB doc not fetched).
- Classical filters in this family are typically applied channel-by-channel to RGB, which explains the "false color artifacts" SeConvNet reports.

### Gaps
- Full texts of DAMF, ARmF, AFMF, BPDF, IAWMF, ACmF, DBA, MDBUTMF, NAFSM, AWMF not read (paywalled / 403). Their exact image lists, sizes, runtime tables and color handling are unverified.
- DBA citation and MDBUTMF author list not confirmed this session.
- IAWMF DOI not confirmed.

## Q1. Which test images / datasets dominate this literature?

### Takeaway
Two tiers dominate: (1) the classic 512×512 grayscale "traditional" images (Lena, Cameraman, Barbara, Baboon/Mandrill, Peppers, Boat, House, Goldhill, Elaine, Bridge, Lake, Jet Plane, Pirate, Einstein…), typically 12–20 of them; and (2) TESTIMAGES (40 images) and Berkeley BSD (BSD68/CBSD68 or 200 BSD RGB images). Kodak, McMaster, UC Merced did not appear in any of the classical S&P papers verified here.

### Cited Findings
- ARmF: 20 traditional images + 40 TESTIMAGES + 200 RGB UC Berkeley images. — [AVESİS ARmF](https://avesis.ankara.edu.tr/yayin/ae908020-73c5-47dc-8011-ce7a43860f6a/pixel-similarity-based-adaptive-riesz-mean-filter-for-salt-and-pepper-noise-removal)
- NAMF: 16 typical grayscale images (Barbara, Elaine, Goldhill, Lena, Man, Peppers, Yacht, Zelda, Baboon, House, Boat, Cameraman, Einstein, Face, Straw, Couple) + 40 TESTIMAGES. — [arXiv HTML](https://arxiv.org/html/1910.07787v2)
- AFMF: MATLAB library natural images + TESTIMAGES. — [ÇOMÜ](https://acikerisim.comu.edu.tr/items/4654f17c-4781-46dc-bdb2-05aaf17e401c/full)
- IMF: TESTIMAGES ("IMAGESTEST"). — [AVESİS IMF](https://avesis.comu.edu.tr/yayin/ada4bfb8-1de7-4689-84d3-6c68d5f7a744/an-iterative-mean-filter-for-image-denoising)
- BPDF: 18 test images; ARMF: 12 test images; DAMF: Cameraman, Lena among others. — [TÜBİTAK](https://journals.tubitak.gov.tr/elektrik/vol26/iss1/15); [ÇOMÜ ARMF](https://acikerisim.comu.edu.tr/items/ca37f4a5-8611-46c9-b94c-84d6276d1eec/full); [ÇOMÜ DAMF](https://acikerisim.comu.edu.tr/items/f83193c1-696e-4174-9b7e-286c98471226/full)
- SeConvNet: "20 traditional test images" (512×512 gray, list above), BSD68 (gray, 321×481/481×321), CBSD68 (color). — [arXiv 2302.05435](https://arxiv.org/abs/2302.05435)
- SJEE 2024 review: spatial filters compared on Lena, Cameraman, Barbara, Goldhill (512×512); CNNs on Set12 (12 gray 512×512 incl. Lena, Cameraman, Boat). — [Kumar et al. 2024](https://doi.org/10.2298/SJEE2403429K)
- AWMRmF: 26 Pixabay color photos (deliberately non-standard) + Lena. — [Islam 2025](https://doi.org/10.1186/s43067-025-00266-1)
- MDBUTMF: grayscale and color images (names not verified). — [unpaywall](https://unpaywall.org/10.1109%2FLSP.2011.2122333)

### Inferences
- Lena and Cameraman are near-universal; TESTIMAGES (40) is the Erkan group's de-facto "larger" set; BSD68/CBSD68 enters when DL methods are compared.
- Test-set sizes are small (tens of images), and only a few papers (ARmF, SeConvNet) use ≥68 images, so statistical claims are weak; a study using a remote-sensing set (e.g. UC Merced) would be novel in this niche.

### Gaps
- TESTIMAGES source link (commonly testimages.org, Asuni & Giachetti) not fetched — [UNVERIFIED].
- USC-SIPI is the traditional source of Lena/Baboon/Peppers but no paper here explicitly cites it as source (not verified).
- No verified use of Kodak24, McMaster, or UC Merced in classical S&P papers.

## Q2. Do these papers evaluate downstream tasks (classification, segmentation, OCR)?

### Takeaway
No. None of the classical S&P filter papers verified here evaluate downstream tasks; all evaluate only image-fidelity metrics (PSNR, SSIM, IEF, VIF) plus sometimes runtime. Downstream evidence comes from separate noise-robustness studies.

### Cited Findings
- DAMF, BPDF, ARMF, ARmF, NAMF, AWMRmF, SeConvNet report only PSNR/SSIM (+IEF/VIF/runtime). — [ÇOMÜ DAMF](https://acikerisim.comu.edu.tr/items/f83193c1-696e-4174-9b7e-286c98471226/full); [TÜBİTAK BPDF](https://journals.tubitak.gov.tr/elektrik/vol26/iss1/15); [AVESİS ARmF](https://avesis.ankara.edu.tr/yayin/ae908020-73c5-47dc-8011-ce7a43860f6a/pixel-similarity-based-adaptive-riesz-mean-filter-for-salt-and-pepper-noise-removal); [arXiv NAMF](https://arxiv.org/html/1910.07787v2); [Islam 2025](https://doi.org/10.1186/s43067-025-00266-1); [arXiv SeConvNet](https://arxiv.org/abs/2302.05435)
- "An empirical study on the effects of different types of noise in image classification tasks" (arXiv:1609.02781) tests Gaussian, Poisson and S&P noise on classification and restores images with median filter and Non-Local Means before classification (results not seen; snippet says linear SVM-type pipeline). [V-snip] — [arXiv 1609.02781](https://arxiv.org/pdf/1609.02781)
- arXiv:2404.10664 (industrial defect detection) reports accuracy gains after denoising with autoencoder + median filter: VGG16 94.6%→97.0%, InceptionV3 84.7%→90.0% (combined pipeline; median contribution not isolated). [V-snip] — [arXiv 2404.10664](https://www.arxiv.org/abs/2404.10664)

### Inferences
- A "denoise-then-classify" evaluation of DAMF/AWMF/ARmF-type filters vs DL denoisers is a genuine gap in this literature.

### Gaps
- No verified paper in this filter family measures segmentation or OCR performance after S&P removal.

## Q3. Surveys / reviews of S&P removal (2018–2025) and recommended benchmark protocols

### Takeaway
Dedicated S&P surveys are few. The most relevant verified one is Kumar, Kumar & Kar (2024, SJEE), a technical review covering spatial, fuzzy and CNN methods with its own MATLAB re-implementation. Broader impulse/Gaussian surveys by Mafi et al. (2019 Signal Processing; 2020/21 IET IP mixed noise) exist. None prescribes a formal standard protocol; de-facto protocol = synthetic SPN 10–90/95%, PSNR+SSIM(+IEF), standard 512×512 gray images, BSD68/Set12 for DL.

### Cited Findings
- Kumar A., Kumar S., Kar A. (2024) "Salt and Pepper Denoising Filters for Digital Images: A Technical Review", *Serbian J. Electr. Eng.* 21(3):429–466, DOI 10.2298/SJEE2403429K (open access). Categories: spatial, fuzzy-logic, deep-learning. Re-implemented in MATLAB: AMF, NASMF, MDBUTMF, SNLM, AWMF, ASWMF, FASMF, EHGA (spatial), NAFSM etc. (fuzzy), Blind CNN, CNN-PSO, DCNN, DNINR, NLSF-CNN, SeConvNet (CNN). Spatial filters tested on **Lena, Cameraman, Barbara, Goldhill 512×512**; CNNs on **Set12** gray 512×512; metrics **PSNR, SSIM** only. Table 10: non-linear filters = low-to-moderate computational complexity, "no training required", "suitable for real-time applications"; CNN = "high" complexity, "challenging for real-time deployment", needs large training sets. Challenges listed: correct noisy-pixel detection, blurring/edge loss at high density, tuning/optimization, fuzzy rule design, CNN memory needs, network complexity. Lena @20%: AMF 26.88, MDBUTMF 32.67, AWMF 34.98 dB. [V-full] — [SJEE article page](https://sjee.ftn.kg.ac.rs/index.php/sjee/article/view/2003); [DOI](https://doi.org/10.2298/SJEE2403429K)
- Mafi M., Martin H., Cabrerizo M., Andrian J., Barreto A., Adjouadi M. (2019) "A comprehensive survey on impulse and Gaussian denoising filters for digital images", *Signal Processing* 157:236–260 — surveys and compares impulse (S&P) and Gaussian filters. [V-snip; DOI not confirmed, 10.1016/j.sigpro.2018.12.006 UNVERIFIED] — [DBLP](https://dblp.org/pid/226/0328); [Scinapse](https://www.scinapse.io/papers/2905517584)
- Mafi M., Izquierdo W., Cabrerizo M., Barreto A., Andrian J., Rishe N.D., Adjouadi M. (2020) "Survey on mixed impulse and Gaussian denoising filters", *IET Image Processing* 14(16):4027–4038, DOI 10.1049/iet-ipr.2018.6335 — focus on mixed noise; cites tables on 12 test images (Lena, FG, Boat, Hill, Peppers, Man, Couple, …). [V-full] — [NSF PAR](https://par.nsf.gov/biblio/10275851)
- "An overview of multi-filters for eliminating impulse noise for digital images", *TELKOMNIKA* — another review (year/authors not verified). [V-snip] — [TELKOMNIKA](https://telkomnika.uad.ac.id/index.php/TELKOMNIKA/article/view/12888)
- Izadi S., Sutton D., Hamarneh G. "Image denoising in the deep learning era", *Artificial Intelligence Review* (2022) — general, not S&P-specific (cited as ref [1] in SJEE review). — [Kumar et al. 2024 refs](https://doi.org/10.2298/SJEE2403429K)

### Inferences
- The SJEE review supports a "green / low-cost" framing qualitatively (no training, real-time capable) but gives no measured energy/runtime numbers.

### Gaps
- No verified 2018–2025 review proposes a standardized S&P benchmark (fixed dataset + density grid + seeds + runtime protocol).
- Mafi 2019 Signal Processing full text not read; its benchmark details unverified.

## Q4. Runtime / computational cost: classical filters vs deep learning

### Takeaway
Runtime is reported in several classical-filter papers (ARmF, NAMF, AFMF, AWMRmF), usually in MATLAB on CPU; magnitudes range from milliseconds to tens of seconds per image depending on algorithm and implementation. Direct, verified classical-vs-DL timing comparisons are rare; SeConvNet reports none, and the one claim found (Xing 2019: CNN faster than DBA/NAFSM/AWMF/DAMF) could not be verified.

### Cited Findings
- AWMRmF paper, Table 5, mean execution time per image (s), 26 Pixabay images (~427×640), 60–95% SPN, MATLAB R2023b, i7-8665U 1.9 GHz, 16 GB: **ARmF 1.007, ACmF 1.506, AWMF 3.491, AWMRmF 5.657, DAMRmF 8.755, AFMF 9.923, IAWMF 23.237**; IAWMF grows from 14.3 s (60%) to 46.6 s (95%). [V-full] — [Islam 2025](https://doi.org/10.1186/s43067-025-00266-1)
- NAMF: runtime vs noise level in Fig. 7 (i7 2.2 GHz, 16 GB); AFSWMF fastest, NAMF mid, faster than NAFSMF, similar to DAMF at high noise. [V-full] — [arXiv HTML](https://arxiv.org/html/1910.07787v2)
- ARmF abstract states running times were compared. [V-abs] — [AVESİS](https://avesis.ankara.edu.tr/yayin/ae908020-73c5-47dc-8011-ce7a43860f6a/pixel-similarity-based-adaptive-riesz-mean-filter-for-salt-and-pepper-noise-removal)
- AFMF: runtime table on 40 images; MF and ACWMF fastest, TVL1 slowest (iterative). [V-snip] — [ResearchGate](https://www.researchgate.net/publication/337831284_Adaptive_Frequency_Median_Filter_for_the_Salt_and_Pepper_Denoising_Problem)
- Iterative Weighted-Mean Filter (Symmetry 2020, DOI 10.3390/sym12121990) reportedly gives per-density times of ~23.7–28.4 ms (AWMF) and ~2.5–9.2 ms (DAMF). [V-snip; full text 403] — [MDPI DOI](https://doi.org/10.3390/sym12121990)
- Xing et al. 2019 (IET IP, DOI 10.1049/iet-ipr.2018.6004): claims CNN faster than DBA, NAFSM, FDBA, DBUTMF, NTF, AWMF, DAMF (Table 7). [V-snip only] — [Wiley](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/iet-ipr.2018.6004)
- SeConvNet trained on i9-9900K + RTX 2070, 50 epochs; no inference runtime comparison with ARmF/IAWMF etc. reported. [V-full] — [arXiv](https://arxiv.org/abs/2302.05435)
- SJEE review qualitative: non-linear filters low–moderate complexity, real-time suitable, no training; CNN high complexity, extensive training needed. [V-full] — [Kumar et al. 2024](https://doi.org/10.2298/SJEE2403429K)

### Inferences
- Reported classical runtimes are dominated by implementation (MATLAB loops, adaptive window growth at high density) — e.g. DAMF ms-level in one paper vs adaptive mean filters at seconds-level in another — so cross-paper runtime comparisons are unreliable; a single-hardware re-measurement is needed for a "green" argument.
- Claims that CNNs are "faster" typically ignore training cost and GPU energy; no paper here reports energy (J) or CO2.

### Gaps
- No verified paper reports energy consumption / carbon cost for S&P denoising (classical vs DL).
- Xing 2019 Table 7 numbers and the Symmetry 2020 IWMF timing table could not be read (403).
