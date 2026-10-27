# HDMR / EMPR Decomposition Methods in Image Processing, and the "Green" Low-Cost Argument for Classical Denoisers

Notes compiled 2026-10-27. Language: English (final report will be Turkish).
Verification legend: **[VERIFIED-FULLTEXT]** = read in the full paper PDF; **[VERIFIED-ABSTRACT/METADATA]** = confirmed from abstract, publisher, repository or Semantic Scholar metadata only; **[UNVERIFIED]** = seen only in a search-engine snippet or secondary listing.

---

## Q1. What did Kaçar & Tunga (2024) and other HDMR/EMPR imaging papers use (method, task, noise, baselines, images/datasets, metrics)?

### Takeaway
I read the full text of Kaçar & Tunga (2024), using the institutional repository copy at Istinye University. It is a MATLAB, gray-level, switching-type filter tested only on classic standard test images with S&P density 0.2–0.9. There is no dataset such as BSD68 or Set12, no deep-learning baseline and no runtime or complexity figures. Its baselines are classical median/decision filters (PSMF, DBA, MDBUTMF, NAFSM, DAMF, MDAMF, NDBA, NDBA2, IAWMF, BPDF) plus fractional-calculus filters. The other HDMR/EMPR imaging papers by the ITU group cover contrast enhancement, retrieval, inpainting, pansharpening, hyperspectral (HSI) denoising, compression, feature extraction, anomaly detection and image enlargement. Only Kaçar & Tunga 2024 targets impulse/S&P noise.

### Cited Findings

#### A. Kaçar & Tunga 2024: HDMR Median Filter (HDMRMF) [VERIFIED-FULLTEXT]
- **Citation:** Sena Kaçar, Burcu Tunga. "High dimensional model representation median filter for removing salt and pepper noise." *Signal, Image and Video Processing* 18:5787–5795 (2024). DOI 10.1007/s11760-024-03271-5. Received 17 Dec 2023, revised 11 Mar 2024, accepted 5 May 2024, published online 31 May 2024. Affiliations: ITU Mathematics Engineering Department; Kaçar is also at Istinye University, Computer Programming. — [Istinye open archive record (PDF bitstream)](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full); [DOI](https://doi.org/10.1007/s11760-024-03271-5)
- **Repository metadata:** issue 8-9; WoS Q3, Scopus Q2; WOS:001236137900006; Scopus 2-s2.0-85194726963; listed as closedAccess (the PDF was nonetheless downloadable from the repository). Keywords: Image denoising, Salt and pepper noise, Median filter, HDMR. — [Istinye record](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full)
- **Semantic Scholar:** 33 references, 4 citations as of the query. The citing works are a multi-camera length-measurement paper (2026), an approximate median filter architecture on FPGA (2025), a full fractional total variation method for S&P (2025), and a hybrid adaptive/modified decision-based filter (2025). — [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1007/s11760-024-03271-5?fields=title,citations.title,citations.year)
- **Method (full text):** a two-stage nonlinear switching filter on gray-level images.
  1. Pad the image by 3 pixels on each side using symmetric extension, giving (n1+6)×(n2+6).
  2. Detection: any pixel equal to 0 or 255 is treated as noisy.
  3. For each noisy pixel, open a 3×3 window. If the window holds noise-free pixels, replace the noisy pixels in the window with the mean of the noise-free ones. Then apply HDMR to the window and set the centre pixel to the constant term f0 plus the average of the medians of the univariate terms.
  4. If the 3×3 window has no noise-free pixel, grow it to 5×5 and then 7×7.
  5. After the full pass, run three more 3×3 passes to catch remaining noisy pixels.
  6. Only the constant and univariate HDMR terms are used, with Dirac-delta weights, so each term is a mean over the other axes. The formulas are written for a 3-axis array (n1×n2×3).
  The authors claim this is "the first instance of HDMR being utilized in the field of image filtering." — [Istinye PDF](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full)
- **Implementation:** MATLAB. Noise is added with MATLAB `imnoise` (salt & pepper). — [same](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full)
- **Noise densities:** 0.2, 0.4, 0.6 and 0.8 in all tables; 0.9 in one qualitative and quantitative figure. — [same](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full)
- **Test images:** individual classic gray test images only. There is no dataset in the BSD, Set12 or Kodak sense. Data-availability statement: "The image datasets used in the study are publicly available" (no source named).
  - Cameraman: Fig. 1 and Tables 1, 2, 8.
  - Peppers, Plane: Tables 1, 2.
  - Barbara, Boat, House, Bridge, Pirate, Livingroom: Tables 3, 4, 7, against DAMF.
  - Elaine: Fig. 3.
  - Airplane, Bridge, Boat: Table 5, against MDAMF, DBA, NDBA, NDBA2, DAMF.
  - Lena: Table 6.
  - Cameraman, Lena, Boat, Barbara at 0.2: Table 8.
  - Barbara, Boat, House/Goldhill, Bridge at 0.9: Fig. 2.
  Image size and source database (e.g., USC-SIPI) are not stated. — [same](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full)
- **Internal inconsistency:** the text says the 0.9 experiment used Barbara, Boat, **House** and Bridge, but the Fig. 2 caption says Barbara, Boat, **Goldhill** and Bridge. "Bridge" is misspelled "Brigde" in Tables 3–4. — [same](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full)
- **Compared methods:**
  - Table 1/2: PSMF, DBA, MDBUTMF, NAFSM, DAMF.
  - Table 3/4: DAMF.
  - Table 5: DBA, NDBA, NDBA2, DAMF, MDAMF.
  - Table 6 (Lena): PSMF, DBA, MDBUTMF, NAFSM, NDBA, NDBA2, MDAMF, IAWMF.
  - Table 8: MF, GLF (Grünwald–Letnikov), GAFIA, AFC-SPS, EN-AFC, BPDF.
  AMF and AFSWMF are discussed in the introduction but not tabulated. **No CNN or deep-learning method is compared.** Baseline numbers appear to be taken "from results of recent studies," per the abstract; the paper does not say whether baselines were re-run. — [same](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full)
- **Metrics:** PSNR, SSIM and MS-SSIM (Table 7). **No runtime, complexity or energy figures are reported.** — [same](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full)
- **Key numbers (HDMRMF, PSNR dB / SSIM):**

  | Image | 0.2 | 0.4 | 0.6 | 0.8 |
  |---|---|---|---|---|
  | Cameraman | 40.78 / 0.9918 | 36.01 / 0.9789 | 32.21 / 0.9552 | 27.98 / 0.9011 |
  | Lena (PSNR only, Table 6) | 40.73 | 36.67 | 33.40 | 29.90 |

  - Same Cameraman PSNRs for DAMF: 39.37, 34.72, 31.27, 27.75.
  - At density 0.9: Barbara 21.25, Boat 23.45, House 25.41, Bridge 20.85 dB (SSIM 0.62, 0.65, 0.65, 0.52).
  - On Plane, DAMF beats HDMRMF at 0.6 and 0.8 (30.63 vs 30.29; 27.16 vs 26.65).
  - On Peppers at 0.8, DAMF 28.29 vs HDMRMF 28.20.
  So HDMRMF is not uniformly best, even though the abstract claims superiority. — [same](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full)
- **Future work stated by the authors:** "there are plans to design a similar filter using Enhanced Multivariate Product Representation (EMPR)," and to apply HDMR denoising to other noise types. — [same](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full)

#### B. Other HDMR / EMPR imaging papers (ITU group and related)

| # | Citation | Method | Task | Data / images | Verification |
|---|---|---|---|---|---|
| 1 | Özay (Korkmaz Özay), E. & Tunga, B. "Hyperspectral image denoising with enhanced multivariance product representation." *SIViP* 16:1127–1133 (2022). DOI 10.1007/s11760-021-02062-6 | EMPR tensor decomposition (derived from HDMR) | HSI denoising; "different types of noise" (specific types not stated in abstract) | "simulated and real experiments on different HSI data sets"; compared with "state-of-the-art tensor-based methods" (names not in abstract) | [VERIFIED-ABSTRACT] — [Semantic Scholar](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1007/s11760-021-02062-6?fields=title,abstract); [ITU research](https://research.itu.edu.tr/en/publications/hyperspectral-image-denoising-with-enhanced-multivariance-product/); [Beykent record](https://earsiv.beykent.edu.tr/items/56eb8b95-a0b9-4a03-a80c-24d1c3a01503/full) |
| 2 | Tunga, B. & Koçanaoğulları, A. "Digital image decomposition and contrast enhancement using high-dimensional model representation." *SIViP* 12(2):299–306 (2018; online 2017). DOI 10.1007/s11760-017-1158-8 | HDMR decomposition of image array | contrast enhancement | abstract elided by publisher in S2; 19 citations | [VERIFIED-METADATA] — [Semantic Scholar](https://api.semanticscholar.org/graph/v1/author/3282267/papers); vol/pages from Kaçar & Tunga ref. 31 |
| 3 | Karcılı, A. & Tunga, B. "High dimensional model representation (HDMR) with clustering for image retrieval." AIP Conf. Proc. (ICNPAA 2016), 2017. DOI 10.1063/1.4972664 | HDMR + clustering | content-based image retrieval | not accessible | [VERIFIED-METADATA] — [Semantic Scholar](https://api.semanticscholar.org/graph/v1/author/3282267/papers) |
| 4 | Tunga, B. "Logarithmic high dimensional model representation in image processing." AIP Conf. Proc., 2014. DOI 10.1063/1.4904687 | Logarithmic HDMR | image processing (general) | not accessible | [VERIFIED-METADATA] — [Semantic Scholar](https://api.semanticscholar.org/graph/v1/author/3282267/papers) |
| 5 | Altın, E.M. & Tunga, B. "High dimensional model representation in image processing." Int. Conf. Comput. Math. Meth. Sci. Eng. (CMMSE) 1:55–64 (2014) | HDMR | image processing | not accessible | [VERIFIED only as reference 27 in Kaçar & Tunga 2024] — [Istinye PDF](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full) |
| 6 | Özay, E. & Tunga, B. "A novel method for multispectral image pansharpening based on high dimensional model representation." *Expert Syst. Appl.* 170:114512 (2021). DOI 10.1016/j.eswa.2020.114512 | HDMR within IHS-type fusion | pansharpening (MS + PAN) | not stated in snippet | [VERIFIED-ABSTRACT] — [Semantic Scholar](https://api.semanticscholar.org/graph/v1/author/3282267/papers) |
| 7 | Tuna, S., Özay, E.K., Tunga, B., Gürvit, E., Tunga, M.A. "An efficient feature extraction approach for hyperspectral images using Wavelet High Dimensional Model Representation." *Int. J. Remote Sens.* 43(19–24):6899–6920 (2022). DOI 10.1080/01431161.2022.2147036 | W-HDMR (HDMR + DWT); search summary says HDMR decorrelates dimensions and DWT denoises spectra | HSI feature extraction / classification | not accessible | [VERIFIED-METADATA]; denoising description [UNVERIFIED snippet] — [Semantic Scholar](https://api.semanticscholar.org/graph/v1/author/3282267/papers) |
| 8 | Tuna, S., Töreyin, B.U., Demiralp, M., Ren, J., Zhao, H., Marshall, S. "Iterative enhanced multivariance products representation for effective compression of hyperspectral images." *IEEE TGRS* (2020/2021). DOI 10.1109/TGRS.2020.3031016 | Iterative EMPR (truncated expansion) | lossy HSI compression | datasets not named on page; metrics PSNR + classification accuracy; author-accepted PDF on Strathprints | [VERIFIED-ABSTRACT] — [Strathprints](https://strathprints.strath.ac.uk/75347) |
| 9 | Şen, M.E. & Tuna, S. "A new feature extraction scheme based on support optimization in Enhanced Multivariance Products Representation for Hyperspectral Imagery." *J. Franklin Inst.* 362(2):107464 (2025). DOI 10.1016/j.jfranklin.2024.107464 | EMPR with ADMM-optimised support vectors | HSI feature extraction; claims noise and artefact reduction | datasets not named in abstract | [VERIFIED-ABSTRACT] — [ITU research](https://research.itu.edu.tr/en/publications/a-new-feature-extraction-scheme-based-on-support-optimization-in-/); [ITU VBA seminar Dec 2025](https://vba.itu.edu.tr/en/news/2025/12/22/seminar-efficient-feature-extraction-in-hyperspectral-imaging-via-admm-optimized-enhanced-multivariance-products-representation) |
| 10 | Bodur, D., Özay, E., Tunga, B. "Anomaly Detection in Hyperspectral Images with High Dimensional Model Representation." SIU 2024. DOI 10.1109/SIU61531.2024.10600813 | HDMR | HSI anomaly detection | "a sample image" | [VERIFIED-ABSTRACT] — [Semantic Scholar](https://api.semanticscholar.org/graph/v1/author/3282267/papers) |
| 11 | Kaçar, S., Tunga, B., Tunga, M.A. "Image Enlargement technique using HDMR with Lagrange Interpolation." ISAS 2025. DOI 10.1109/ISAS66241.2025.11101719 | HDMR + Lagrange polynomials | image upscaling; compared with nearest-neighbour, bilinear, bicubic, Lanczos | not stated | [VERIFIED-ABSTRACT] — [Semantic Scholar (Kaçar)](https://api.semanticscholar.org/graph/v1/author/2304179937/papers) |
| 12 | Kahraman, E. & Tuna, S. "Enhancing Hyperspectral and Multispectral Image Fusion Using High Dimensional Model Representation." ISAS 2025. DOI 10.1109/ISAS66241.2025.11101753 | HDMR + coupled NMF (CNMF) | HSI–MSI fusion | not stated | [VERIFIED-ABSTRACT] — [Semantic Scholar search](https://api.semanticscholar.org/graph/v1/paper/search?query=high+dimensional+model+representation+image) |
| 13 | Karaca, E. & Tunga, M.A. "Interpolation-based image inpainting in color images using HDMR." EUSIPCO 2016 (DOI 10.1109/EUSIPCO.2016.7760684); also SIU 2016 (DOI 10.1109/SIU.2016.7495998); and Karaca & Tunga, *Expert Syst. Appl.* 91:223–234 (2018) | HDMR + Lagrange interpolation | inpainting | — | [VERIFIED-METADATA] — [Semantic Scholar search](https://api.semanticscholar.org/graph/v1/paper/search?query=high+dimensional+model+representation+image); ESWA from Kaçar & Tunga ref. 22 |
| 14 | Dere, N. & Tunga, B. "License Plate Recognition System by Using HDMR." ISMSIT 2018. DOI 10.1109/ISMSIT.2018.8567286 | HDMR | license plate recognition | — | [VERIFIED-METADATA] — [Semantic Scholar](https://api.semanticscholar.org/graph/v1/author/3282267/papers) |
| 15 | Taşkın, G., Kaya, H., Bruzzone, L. "Feature Selection Based on HDMR for Hyperspectral Images." *IEEE TIP* (2017). DOI 10.1109/TIP.2017.2687128; Taşkın & Camps-Valls, "Graph Embedding via HDMR for Hyperspectral Images," *IEEE TGRS* (2021). DOI 10.1109/TGRS.2021.3133957 | HDMR (Sobol-type) | HSI feature selection / manifold learning | — | [VERIFIED-METADATA] — [Semantic Scholar search](https://api.semanticscholar.org/graph/v1/paper/search?query=high+dimensional+model+representation+image) |
| 16 | Kuş & Tunga. "Image Restoration Through Tridiagonal Matrix Enhanced Multivariance Products Representation (TMEMPR)." IWW 2016 | TMEMPR | image restoration | — | [UNVERIFIED — search snippet only] — [avesis citation page](https://avesis.itu.edu.tr/activitycitation/index/1/7116dabc-d26b-40a6-9a3c-ac84b2c3e4e8) |
| 17 | Thesis (YÖK) "Çokdeğişkenliliği yükseltilmiş çarpımlar üçköşegencil dizey gösterilimi ile görüntü işleme uygulamaları" (TMEMPR image processing applications). Snippet: noise from acquisition/transfer handled with TMEMPR, and compression compared with SVD | TMEMPR vs SVD | restoration + compression | — | [UNVERIFIED — page fetch failed (ECONNRESET); snippet only] — [YÖK Açık Bilim](https://acikbilim.yok.gov.tr/handle/20.500.12812/128750) |
| 18 | "Face Recognition using Tridiagonal Matrix Enhanced Multivariance Products Representation." Uses the ORL database and compares against SVD | TMEMPR | face recognition | ORL | [UNVERIFIED — snippet only] — [Beykent record](https://earsiv.beykent.edu.tr/items/fed2e1af-7f0c-474a-81e8-9e0166d8509f/full) |
| 19 | Demiralp, E. "Applications of flexibly initialized high dimensional model representation in computer vision" (2009) | FIHDMR | computer vision | — | [VERIFIED-METADATA, title only] — [Semantic Scholar search](https://api.semanticscholar.org/graph/v1/paper/search?query=high+dimensional+model+representation+image) |

- **Theoretical background papers cited by Kaçar & Tunga:**
  - Sobol (1993)
  - Demiralp, "HDMR and its application varieties," *Math. Res.* 9:146–159 (2003)
  - Tunga, M.A. & Demiralp, "data partitioning through HDMR," *Int. J. Comput. Math.* 85(12):1779–1792 (2008)
  - Tunga & Demiralp, "Constancy maximization based weight optimization in HDMR," *Numer. Algorithms* 52(3):435–459 (2009)
  - Tunga & Demiralp, the same title for multivariate functions, *J. Math. Chem.* 49(9):1996–2012 (2011)

  The Tunga–Demiralp EMPR theory papers are "The influence of the support functions on the quality of EMPR" (*J. Math. Chem.*, 2010, DOI 10.1007/s10910-010-9714-2) and "Support function influences on the univariance of EMPR" (AIP 2012, DOI 10.1063/1.4771814). — [Istinye PDF refs](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full); [Semantic Scholar Tunga list](https://api.semanticscholar.org/graph/v1/author/3282267/papers)

### Inferences
- Kaçar & Tunga's protocol uses individual standard test images, `imnoise` S&P, PSNR/SSIM and classical median-family baselines with numbers reproduced from the literature. That is typical of the impulse-noise filter literature (e.g., DAMF by Erkan et al.). It is weaker than a dataset-level protocol such as BSD68, Set12 or Kodak24 with re-run baselines and DL comparisons. A study that runs BSD68/Set12 with re-run baselines, DL denoisers and runtime figures would fill a clear gap.
- Detection uses exact 0/255 equality, so like other switching filters it assumes fixed-value S&P. Random-valued impulse noise is outside its scope.
- In practice HDMRMF is a mean-replace-then-separable-mean/median estimator inside an adaptive 3/5/7 window. The constant and first-order HDMR terms with Dirac weights reduce to row, column and channel means. Per-pixel cost should therefore be similar to DAMF/AMF-class filters, but **the paper gives no runtime data to confirm this**.

### Gaps
- Özay & Tunga 2022: specific HSI datasets (e.g., Washington DC Mall, Pavia, Indian Pines), noise types and the names of compared tensor methods. The Beykent repository record has no bitstreams and the Springer page redirects to a login.
- Tunga & Koçanaoğulları 2017 (contrast enhancement), Karcılı & Tunga 2017 (retrieval) and Altın & Tunga 2014: the abstracts are elided and the full texts were not accessible.
- Burcu Tunga's ITU personal publication page (web.itu.edu.tr/tungab) refused connections (ECONNREFUSED). The YÖK thesis page reset the connection. I found no YÖK thesis by Sena Kaçar on HDMR denoising; I could not confirm whether the 2024 paper derives from a thesis.
- Image resolution, image source (USC-SIPI and so on) and whether the baselines were re-implemented are not stated in Kaçar & Tunga 2024.

---

## Q2. Has EMPR ever been applied to salt-and-pepper / impulse noise removal?

### Takeaway
**No evidence found, and the absence is now strongly supported.** Kaçar & Tunga (2024) list an EMPR-based S&P filter explicitly as *future work*. No later paper by Kaçar or Tunga does this: the only later Kaçar paper is HDMR image enlargement (2025). A targeted search for EMPR combined with salt-and-pepper noise returned no matches. The only EMPR denoising paper is Özay & Tunga 2022, which is about hyperspectral images, not impulse noise.

### Cited Findings
- Kaçar & Tunga 2024 conclusion: "there are plans to design a similar filter using Enhanced Multivariate Product Representation (EMPR)." — [Istinye PDF](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full)
- Sena Kaçar's Semantic Scholar author profile lists only two papers: the 2024 HDMR median filter and the 2025 HDMR-Lagrange image enlargement paper. — [Semantic Scholar (Kaçar)](https://api.semanticscholar.org/graph/v1/author/2304179937/papers)
- Burcu Tunga's Semantic Scholar list (34 papers to 2024) contains no EMPR impulse-noise paper. Its only EMPR denoising item is the 2022 hyperspectral paper. — [Semantic Scholar (Tunga)](https://api.semanticscholar.org/graph/v1/author/3282267/papers)
- EMPR HSI denoising (Özay & Tunga 2022) covers "different types of noise" in HSI. The abstract does not mention impulse or S&P noise. — [Semantic Scholar](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1007/s11760-021-02062-6?fields=title,abstract)
- A web search for "Enhanced Multivariance Products Representation" together with "salt and pepper noise" returned no paper combining the two. The only EMPR hit was the TGRS compression paper. — [search result: Strathclyde portal](https://pureportal.strath.ac.uk/en/publications/iterative-enhanced-multivariance-products-representation-for-effe)
- The TMEMPR "image restoration" works (Kuş & Tunga, IWW 2016, and a YÖK thesis) mention noise from acquisition and transfer. Snippets do not say whether that noise is impulse noise. — [YÖK Açık Bilim (snippet)](https://acikbilim.yok.gov.tr/handle/20.500.12812/128750) [UNVERIFIED]

### Inferences
- An EMPR-based (or TMEMPR-based) S&P/impulse filter appears to be an open niche that the original authors have announced. A project working in this space should check for a 2025–2026 Kaçar/Tunga EMPR paper just before submission, since one may be in press.

### Gaps
- Not verified: whether the TMEMPR restoration thesis or IWW 2016 paper used impulse noise. Neither full text was accessible.
- Google Scholar and ResearchGate were not queried directly (no API access). Coverage relies on Semantic Scholar and web search.

---

## Q3. What quantitative evidence exists on runtime/energy of classical filters vs CNN denoisers, and who frames classical filters as "green"/low-cost?

### Takeaway
The strongest quantitative evidence is **runtime**, not energy. The DnCNN and FFDNet papers give CPU and GPU timings against BM3D. A 2026 *AIP Advances* paper gives per-image runtime and memory for median, mean and bilateral filters versus DnCNN, autoencoder and GAN denoisers, and explicitly recommends classical filters for low-power settings. I found **no paper reporting measured energy (joules) for median filters versus CNN denoisers**. Energy framing comes from general Green AI (Schwartz et al.) and Green Learning (Kuo & Madni). No HDMR/EMPR paper reports runtime or energy.

### Cited Findings

#### General Green AI / Green Learning framing
- Schwartz, R., Dodge, J., Smith, N.A., Etzioni, O. "Green AI." arXiv:1907.10597 (v1 22 Jul 2019; v3 13 Aug 2019). The abstract states:
  - DL compute has been "doubling every few months," an estimated **300,000× increase from 2012 to 2018**, with "a surprisingly large carbon footprint."
  - Efficiency should be "an evaluation criterion for research alongside accuracy," and the "price tag" (cost) of training and running models should be reported.
  - Accessibility matters for researchers in emerging economies.

  The published version appeared in *Communications of the ACM* 63(12), 2020. The arXiv page does not show the CACM volume and pages, so verify them. — [arXiv](https://arxiv.org/abs/1907.10597)
- Kuo, C.-C. Jay & Madni, A.M. "Green Learning: Introduction, Examples and Outlook." arXiv:2210.00965 (3 Oct 2022); journal ref *Journal of Visual Communication and Image Representation* (2022/2023). The abstract says GL is "characterized by low carbon footprints, small model sizes, low computational complexity, and logical transparency." It covers Saab transform, PixelHop, subspace approximation and feature selection without backpropagation, and examples with performance comparable to DL. — [arXiv](https://arxiv.org/abs/2210.00965)
- I found no Kuo-group green-learning paper specifically on image denoising. Related Kuo-group items found are a green-learning approach to demosaicking (authorship not confirmed from snippet) and GUSL-Dehaze (2025, green U-shaped learning for dehazing). — [ResearchGate: Green Learning Demosaicking](https://www.researchgate.net/publication/388087997_A_Green_Learning_Approach_to_Efficient_Image_Demosaicking) [authorship UNVERIFIED]

#### Runtime numbers: CNN vs classical/model-based denoisers (AWGN)
- **DnCNN paper** (Zhang, Zuo, Chen, Meng, Zhang, *IEEE TIP* 26(7), 2017; arXiv:1608.03981), Table IV. Noise σ=25, MATLAB R2015b, i7-5820K CPU 3.3 GHz, Nvidia Titan X, cuDNN v5. Seconds; CPU / GPU where given:

  | Method | 256² | 512² | 1024² |
  |---|---|---|---|
  | BM3D | 0.65 | 2.85 | 11.89 |
  | WNNM | 203.1 | 773.2 | 2536.4 |
  | EPLL | 25.4 | 45.5 | 422.1 |
  | MLP | 1.42 | 5.51 | 19.4 |
  | TNRD | 0.45 / 0.010 | 1.33 / 0.032 | 4.61 / 0.116 |
  | DnCNN-S | 0.74 / 0.014 | 3.41 / 0.051 | 12.1 / 0.200 |
  | DnCNN-B | 0.90 / 0.016 | 4.11 / 0.060 | 14.1 / 0.235 |

  GPU time excludes CPU↔GPU memory transfer. The authors say DnCNN on CPU "is slower than BM3D and TNRD." — [ar5iv 1608.03981](https://ar5iv.labs.arxiv.org/html/1608.03981)
- **FFDNet paper** (Zhang, Zuo, Zhang, *IEEE TIP* 27(9), 2018; arXiv:1710.04026), Table VI. i7-5820K six-core, 32 GB RAM, Titan X Pascal, cuDNN 5.1, MATLAB R2015b; **memory transfer time included**. Seconds, gray / color:

  | Method | 256² | 512² | 1024² |
  |---|---|---|---|
  | BM3D CPU(ST) | 0.59/0.98 | 2.52/3.57 | 10.77/20.15 |
  | DnCNN CPU(ST) | 2.14/2.44 | 8.63/9.85 | 32.82/38.11 |
  | DnCNN CPU(MT) | 0.74/0.98 | 3.41/4.10 | 12.10/15.48 |
  | DnCNN GPU | 0.011/0.014 | 0.033/0.040 | 0.124/0.167 |
  | FFDNet CPU(ST) | 0.44/0.62 | 1.81/2.51 | 7.24/10.17 |
  | FFDNet CPU(MT) | 0.18/0.21 | 0.73/0.98 | 2.96/3.95 |
  | FFDNet GPU | 0.006/0.008 | 0.012/0.017 | 0.038/0.057 |

  — [arXiv PDF 1710.04026](https://arxiv.org/pdf/1710.04026)

#### Runtime numbers: median/classical filters vs DL, with an explicit low-cost framing
- **Subbulakshmi M., Mohammad Malik Mubeen S., Mohamed Ali E.A.** "Evaluation of noise reduction methods in digital images: Classical filtering vs adaptive learning-based models." *AIP Advances* 16, 085115 (2026). DOI 10.1063/5.0332993.
  - Noise types: Gaussian, S&P, speckle and Poisson.
  - Datasets: BSD500, Set12, Kodak, Urban100, DIV2K.
  - Hardware: RTX 3060, i7-12700, 32 GB RAM.
  - Table VI, average runtime and memory:

    | Method | Runtime (s) | Memory |
    |---|---|---|
    | Mean | 0.012 | 45 MB |
    | **Median** | **0.018** | **48 MB** |
    | Bilateral | 0.035 | ~60 MB |
    | DnCNN | 0.215 | 280 MB |
    | Autoencoder | 0.198 | 260 MB |
    | GAN | 0.325 | 310 MB |

  - Statements: classical filters "can be more cost effective because of the low cost/performance ratio"; they are recommended for low-power/embedded/real-time use (runtime <0.02 s); adaptive models "may limit their applicability in low-power or real-time settings."
  - **No energy measurements.** Internal inconsistencies: bilateral runtime is 0.035 s in Table VI but 0.85 s in the text, and DnCNN is described with both 17 and 20 layers. Image size per runtime is not confirmed.

  — [AIP Advances](https://pubs.aip.org/aip/adv/article/16/8/085115/3401067/Evaluation-of-noise-reduction-methods-in-digital)
- **AT-2FF**, an adaptive type-2 fuzzy S&P filter (arXiv:2401.05392). Per a search snippet, Table II reports the plain median filter at ~1.30 s and AT-2FF at ~6–19 s across 10–90% density, with no DL comparison. **[UNVERIFIED — snippet only; not fetched]** — [arXiv 2401.05392](https://arxiv.org/pdf/2401.05392)
- **Framelet + non-convex sparsity S&P method** (arXiv:2110.09113). Per a snippet, the authors concede their method "is time-consuming compared with the other methods," which included median-filter variants. **[UNVERIFIED — snippet only]** — [arXiv 2110.09113](https://arxiv.org/pdf/2110.09113)
- A GitHub comparison (SamirMitha/Denoising) reports DnCNN at ~7.13 s, FFDNet at ~9.37 s and median at 28.82 s per image. These are informal and implausible (median slowest), so do not cite them as evidence. — [GitHub](https://github.com/SamirMitha/Denoising) [LOW QUALITY]

#### Energy measurements
- A carbon-footprint methodology guide trains a DnCNN denoiser (80 epochs, ~2 h) as a worked example and reports its training energy in kWh. I did not fetch it, so the exact kWh value is unverified. — [PMC10661046 / arXiv 2306.08323](https://pmc.ncbi.nlm.nih.gov/articles/PMC10661046/) [figure UNVERIFIED]
- I found no paper that measures joules for BM3D or median filters against DnCNN at inference. A spiking point-cloud denoiser paper (arXiv 2502.19660) reports energy only relative to DnCNN, as a ~20% reduction, and for point clouds, not 2D images. — [arXiv 2502.19660](https://arxiv.org/pdf/2502.19660) [snippet]

### Inferences
- On published numbers, a median-class filter is roughly 10× faster than DnCNN and uses about 6× less memory per image (0.018 s vs 0.215 s; 48 MB vs 280 MB, *AIP Advances* 2026). It also needs no GPU and no training phase. DnCNN's CPU inference on 512×512 is 3.4–8.6 s (DnCNN/FFDNet papers), whereas a 3×3 median on 512² typically runs in milliseconds. That last figure is my own expectation, not taken from a cited source, so it should be measured in this project.
- Energy is in practice a proxy argument (runtime × device power, plus training cost). A project can make a defensible "green" contribution by measuring the following on the same hardware for median/decision filters (and HDMRMF) versus DnCNN-type denoisers on S&P:
  - wall-clock time
  - CPU/GPU energy (e.g., via RAPL or nvidia-smi / CodeCarbon)
  - training cost

  The literature has no such impulse-noise-specific measurement.
- The Schwartz et al. "efficiency as an evaluation criterion" argument and Kuo's GL characteristics (small model, low complexity, transparency) apply directly to HDMR/median filters. Neither source discusses impulse-noise filters, so this link is an inference.

### Gaps
- No verified study reports measured inference **energy** for classical impulse filters versus CNN denoisers.
- No Kuo-group green-learning paper on image *denoising* was found and confirmed.
- CACM volume and pages for Green AI were not confirmed from a primary page in this session.
- The AT-2FF and framelet runtime numbers were not verified from full text.
- Kaçar & Tunga 2024 and all other HDMR/EMPR imaging papers give no runtime or complexity data, so a "low-cost" claim for HDMRMF is not supported by its authors and would need new measurement.
