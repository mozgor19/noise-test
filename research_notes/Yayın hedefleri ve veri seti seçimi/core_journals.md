# Core image/signal-processing and pattern-recognition journals for the S&P color-denoising + downstream-classification paper (status as of 2026-11-06)

Notes compiled 2026-11-06. Method and source caveats, read first:
- **Publisher pages could not be read.** Direct fetches of link.springer.com, sciencedirect.com (journal insights), scimagojr.com, ooir.org and wos-journal.info returned 403 or login redirects. Because of that, most review-speed and acceptance-rate numbers are **unverified**.
- **Scopus 2025 metrics** (CiteScore 2025, SJR 2025, SNIP 2025, and CiteScore category quartiles/ranks) were taken from the University of Twente/WUR "Journal Browser". It reproduces Elsevier's Scopus Journal Metrics, labelled "Scopus Journal Metrics (2025)". CiteScore 2025 was released by Scopus on about 2026-06-04 ([Scopus release notes 2026](https://www.elsevier.support/scopus/answer/scopus-release-notes-2026)). The **quartiles shown are CiteScore percentile quartiles, not SCImago SJR quartiles.**
- **JIF 2025** (JCR 2026 release, published 2026-06-17 per [Clarivate press release](https://www.prnewswire.com/news-releases/clarivate-releases-journal-citation-reports-2026-302802576.html)) comes from the **third-party aggregator BioxBio**, labelled "2025 (2026 update)". The only exceptions are IEEE Access (taken from IEEE's own page) and SIVP (cross-checked against a Springer page snippet). I had no access to Clarivate JCR, so **JCR quartiles are unverified** for every journal.
- **Web of Science status** was checked with MIAR (Univ. Barcelona), which reports whether a journal is found in SCIE/ESCI.
- **APC list prices** come from OpenAlex `apc_prices`, which mirrors publisher price lists. The year of each price is not stated, so re-check on the publisher page.
- **Precedent papers** come from the Crossref API, filtered by ISSN and by "salt/impulse" in the title, 2022 onward. The DOIs resolve.

---

## Q1. Is each journal currently indexed in Scopus (active) and in Web of Science (SCIE/ESCI)?

### Takeaway
All 21 candidates have Scopus 2025 metrics, so all are active in Scopus. Two journals have **lost Web of Science indexing**: **Multimedia Tools and Applications (MTAP)** and **Neural Computing and Applications (NCA)**. Both are absent from SCIE/ESCI in MIAR and have no JIF 2024 or 2025. Drop them if the authors' institutions require a WoS/JIF journal. They are still Scopus-indexed.

### Cited Findings
- SIVP: MIAR finds it in **Science Citation Index Expanded and Scopus**, not in ESCI — [MIAR 1863-1703](https://miar.ub.edu/issn/1863-1703)
- MTAP, WoS:
  - MIAR lists Scopus as the only citation database where MTAP is found. SCIE, ESCI, SSCI and AHCI are all checked and "not found". MIAR data was updated via OpenAlex on 2026-10-31 — [MIAR 1573-7721](https://miar.ub.edu/issn/1573-7721)
  - Clarivate paused indexing of MTAP in early 2024, pending re-evaluation for content-quality concerns — [X post by M. Al-Amr, ~Mar 2024](https://x.com/mohd_alamr/status/1773494746431857043)
  - Retraction Watch reported that a monthly WoS update "kicked off 11 titles, including Springer Nature's Multimedia Tools and Applications" — [Retraction Watch, 2024-10-24](https://retractionwatch.com/2024/10/24/elife-latest-in-string-of-major-journals-put-on-hold-from-web-of-science/)
  - BioxBio shows no JIF for MTAP in 2024 or 2025. The last JIF is 3.0, for 2023 — [BioxBio MTAP](https://www.bioxbio.com/journal/MULTIMED-TOOLS-APPL)
- MTAP, Scopus: still covered. Scopus 2025 metrics are SJR 0.798, CiteScore 9.6 — [WUR/UT Journal Browser 26936](https://library.wur.nl/WebQuery/utbrowser/26936). SCImago lists coverage of 1995–2026 — [SCImago (search snippet)](https://www.scimagojr.com/journalsearch.php?q=25627&tip=sid&clean=0)
- MTAP output has collapsed. OpenAlex counts 3,450 works in 2023, 2,547 in 2024, 620 in 2025 and 835 so far in 2026 — [OpenAlex source 1380-7501](https://api.openalex.org/sources/issn:1380-7501)
- NCA:
  - MIAR finds NCA only in Scopus. SCIE and ESCI are "not found". MIAR's summary shows two citation databases for 2022–2023 but only one for 2024–2025, which is consistent with WoS removal in about 2024 — [MIAR 0941-0643](https://miar.ub.edu/issn/0941-0643)
  - BioxBio shows no JIF for 2024 or 2025; the last JIF is 4.5, for 2023 — [BioxBio NCA](https://www.bioxbio.com/journal/NEURAL-COMPUT-APPL)
  - An aggregator lists NCA's WoS core status as "Discontinued", but I found no official Clarivate notice — [search results via researcher.life / wos-journal.info](https://wos-journal.info/journalid/13195)
- All other candidates have Scopus 2025 metrics in the WUR/UT browser, meaning they were active in Scopus for 2025: SIVP, DSP, SPIC, JVCIR, IET IP, PRL, JEI, IEEE SPL, CSSP, CEE, IVC, TVC, MSSP, JRTIP, PAA, MVA, JIST, Signal Processing and NCA. URLs are in the Q2 table below.
- IEEE Access: its JIF 2025 of 4.2 (JCR 2025) and CiteScore 2025 of 9.3 are stated by IEEE, which implies it is indexed in both WoS and Scopus — [IEEE Open, IEEE Access page](https://open.ieee.org/publishing-options/ieee-access/)

### Inferences
- Apart from MTAP and NCA, every candidate has a 2025 JIF on BioxBio. That implies they are still in a JCR edition, almost certainly SCIE, since all have long JIF histories. I verified SCIE directly only for SIVP.
- MTAP still counts for Scopus-only requirements. For Turkish academic-promotion (Doçentlik/ÜAK) or university-incentive rules that require SCIE/WoS, it is now risky. NCA is in the same position, and NCA is also a weak fit (no S&P precedent found).

### Gaps
- I could not open the Clarivate Master Journal List or JCR, so SCIE/ESCI membership for 19 of the journals rests on the JIF-present inference. Verify on [mjl.clarivate.com](https://mjl.clarivate.com).
- I could not open the Scopus "discontinued titles" list itself. Coverage is inferred from the existence of 2025 metrics.

---

## Q2. Latest metrics (JIF 2025 / CiteScore 2025 / SJR 2025 / h-index)

### Takeaway
On the 2025 numbers, the strongest fits are **Signal Processing** (JIF 3.7, CiteScore 8.3), **PRL** (JIF 3.5, CS 7.8), **IVC** (JIF 5.0, CS 7.7), **DSP** (JIF 3.4, CS 6.9), **JVCIR** (JIF 2.8, CS 6.6) and **SPIC** (JIF 2.1, CS 7.3). The middle tier is **SIVP** (JIF 2.7, CS 3.9, Q2), **IET Image Processing** (JIF 2.4, CS 5.9) and **CSSP** (JIF 2.5, CS 4.8). **JEI** (JIF 1.0) and **JIST** (JIF 0.6) are weak. **CEE** (JIF 5.5, CS 12.2) and **JRTIP** (JIF 4.9) have high metrics but a narrower scope fit.

### Cited Findings
Fact-sheet table. All Scopus figures are for 2025 and come from the WUR/UT Journal Browser; "CS-Q" is the CiteScore-percentile quartile in the stated Scopus category. JIF 2025 comes from BioxBio (third party), except where noted. h-index and 2-year mean citedness come from OpenAlex, not Scopus or SCImago.

| Journal (publisher) | JIF 2025 (JIF 2024) | CiteScore 2025 | SJR 2025 | SNIP 2025 | Best Scopus CS-Q (rank) | OpenAlex h | Sources |
|---|---|---|---|---|---|---|---|
| Signal, Image and Video Processing (Springer) | 2.7 (2.1) | 3.9 | 0.561 | 0.882 | Q2 Signal Processing (76/203) | 74 | [WUR 9618](https://library.wur.nl/WebQuery/utbrowser/9618), [BioxBio](https://www.bioxbio.com/journal/SIGNAL-IMAGE-VIDEO-P), [OpenAlex](https://api.openalex.org/sources/issn:1863-1703) |
| Digital Signal Processing (Elsevier) | 3.4 (3.0) | 6.9 | 0.713 | 1.180 | Q1 Signal Processing (38/203), Q1 CV&PR (39/183) | 106 | [WUR 3997](https://library.wur.nl/WebQuery/utbrowser/3997), [BioxBio](https://www.bioxbio.com/journal/DIGIT-SIGNAL-PROCESS) |
| Signal Processing: Image Communication (Elsevier) | 2.1 (2.7) | 7.3 | 0.607 | 1.031 | Q1 Signal Processing (30/203), Q1 CV&PR (34/183) | 117 | [WUR 2825](https://library.wur.nl/WebQuery/utbrowser/2825), [BioxBio](https://www.bioxbio.com/journal/SIGNAL-PROCESS-IMAGE) |
| J. Visual Communication & Image Representation (Elsevier) | 2.8 (3.1) | 6.6 | 0.573 | 0.896 | Q1 Media Tech (14/83), Q1 Signal Processing (40/203) | 118 | [WUR 3198](https://library.wur.nl/WebQuery/utbrowser/3198), [BioxBio](https://www.bioxbio.com/journal/J-VIS-COMMUN-IMAGE-R) |
| IET Image Processing (IET/Wiley, full OA) | 2.4 (2.2) | 5.9 | 0.569 | 0.858 | Q1 Signal Processing (51/203), Q2 CV&PR | 78 | [WUR 6290](https://library.wur.nl/WebQuery/utbrowser/6290), [BioxBio](https://www.bioxbio.com/journal/IET-IMAGE-PROCESS) |
| Pattern Recognition Letters (Elsevier) | 3.5 (3.3) | 7.8 | 0.793 | 1.143 | Q1 Signal Processing (26/203), Q1 CV&PR (29/183) | 222 | [WUR 2281](https://library.wur.nl/WebQuery/utbrowser/2281), [BioxBio](https://www.bioxbio.com/journal/PATTERN-RECOGN-LETT) |
| Journal of Electronic Imaging (SPIE) | 1.0 (1.0) | 2.4 | 0.249 | 0.315 | Q3 Elec. Eng. (554/1030) | 90 | [WUR 8745](https://library.wur.nl/WebQuery/utbrowser/8745), [BioxBio](https://www.bioxbio.com/journal/J-ELECTRON-IMAGING) |
| IEEE Signal Processing Letters (IEEE) | 3.6 (3.9) | 6.3 | 0.783 | 1.253 | Q1 Signal Processing (43/203) | 185 | [WUR 1888](https://library.wur.nl/WebQuery/utbrowser/1888), [BioxBio](https://www.bioxbio.com/journal/IEEE-SIGNAL-PROC-LET) |
| IEEE Access (IEEE, full OA) | **4.2 (JCR 2025, per IEEE)** | 9.3 (per IEEE) | n/a (not retrieved) | n/a | n/a | 389 | [IEEE Open](https://open.ieee.org/publishing-options/ieee-access/) |
| Multimedia Tools and Applications (Springer) | **none, out of WoS** (last JIF 3.0, 2023) | 9.6 | 0.798 | 1.249 | Q1 Media Tech (6/83) | 164 | [WUR 26936](https://library.wur.nl/WebQuery/utbrowser/26936), [BioxBio](https://www.bioxbio.com/journal/MULTIMED-TOOLS-APPL) |
| Circuits, Systems, and Signal Processing (Springer/Birkhäuser) | 2.5 (2.0) | 4.8 | 0.398 | 0.866 | Q1 Applied Math (110/680), Q2 Signal Processing (64/203) | 80 | [WUR 5936](https://library.wur.nl/WebQuery/utbrowser/5936), [BioxBio](https://www.bioxbio.com/journal/CIRC-SYST-SIGNAL-PR) |
| Computers & Electrical Engineering (Elsevier) | 5.5 (4.9) | 12.2 | 1.102 | 1.517 | Q1 top 10% Elec. Eng. (76/1030) | 130 | [WUR 5416](https://library.wur.nl/WebQuery/utbrowser/5416), [BioxBio](https://www.bioxbio.com/journal/COMPUT-ELECTR-ENG) |
| Image and Vision Computing (Elsevier) | 5.0 (4.2) | 7.7 | 0.881 | 1.314 | Q1 Signal Processing (28/203), Q1 CV&PR (30/183) | 183 | [WUR 1629](https://library.wur.nl/WebQuery/utbrowser/1629), [BioxBio](https://www.bioxbio.com/journal/IMAGE-VISION-COMPUT) |
| The Visual Computer (Springer) | 3.4 (2.9) | 6.2 | 0.599 | 1.061 | Q1 Graphics/CAD (29/131), Q1 CV&PR (43/183) | 103 | [WUR 7277](https://library.wur.nl/WebQuery/utbrowser/7277), [BioxBio](https://www.bioxbio.com/journal/VISUAL-COMPUT) |
| Multidimensional Systems and Signal Processing (Springer) | 2.0 (1.8) | 7.3 | 0.406 | 0.805 | Q1 Signal Processing (31/203) | 57 | [WUR 6841](https://library.wur.nl/WebQuery/utbrowser/6841), [BioxBio](https://www.bioxbio.com/journal/MULTIDIM-SYST-SIGN-P) |
| Journal of Real-Time Image Processing (Springer) | 4.9 (3.0) | 7.6 | 0.847 | 1.444 | Q1 Information Systems (119/519) | 62 | [WUR 7007](https://library.wur.nl/WebQuery/utbrowser/7007), [BioxBio](https://www.bioxbio.com/journal/J-REAL-TIME-IMAGE-PR) |
| Pattern Analysis and Applications (Springer) | 2.6 (2.0) | 4.0 | 0.662 | 0.770 | Q2 CV&PR (64/183) | 77 | [WUR 7910](https://library.wur.nl/WebQuery/utbrowser/7910), [BioxBio](https://www.bioxbio.com/journal/PATTERN-ANAL-APPL) |
| Machine Vision and Applications (Springer) | 2.0 (2.3) | 4.9 | 0.496 | 0.789 | Q2 CV&PR (55/183) | 101 | [WUR 3585](https://library.wur.nl/WebQuery/utbrowser/3585), [BioxBio](https://www.bioxbio.com/journal/MACH-VISION-APPL) |
| J. Imaging Science and Technology (IS&T) | 0.6 (0.5) | 1.3 | 0.194 | 0.293 | Q4 in all categories | 44 | [WUR 14805](https://library.wur.nl/WebQuery/utbrowser/14805), [BioxBio](https://www.bioxbio.com/journal/J-IMAGING-SCI-TECHN) |
| Signal Processing (Elsevier) | 3.7 (3.6) | 8.3 | 0.797 | 1.346 | Q1 Signal Processing (22/203), Q1 CV&PR (28/183) | 204 | [WUR 2087](https://library.wur.nl/WebQuery/utbrowser/2087), [BioxBio](https://www.bioxbio.com/journal/SIGNAL-PROCESS) |
| Neural Computing and Applications (Springer) | **none, out of WoS** (last JIF 4.5, 2023) | 12.7 | 1.067 | 1.610 | Q1 top 10% Software (45/503) | 196 | [WUR 5063](https://library.wur.nl/WebQuery/utbrowser/5063), [BioxBio](https://www.bioxbio.com/journal/NEURAL-COMPUT-APPL) |

- SIVP JIF 2025 = 2.7 is cross-checked by a Springer journal-page snippet that shows a "2025 Journal Impact Factor of 2.7" — [Springer SIVP page (search snippet)](http://www.springer.com/engineering/signals/journal/11760). Other aggregators give conflicting values: 3.56 and 2.1 — [research.com](https://research.com/journal/signal-image-and-video-processing), [askbisht](https://askbisht.com/journals/signal-image-and-video-processing)
- DSP: the ScienceDirect insights page (via search snippet) still showed IF 3.0 and CiteScore 6.3, which are the older 2024 values. BioxBio gives 3.4 for 2025 — [ScienceDirect DSP insights](https://www.sciencedirect.com/journal/digital-signal-processing/about/insights), [BioxBio](https://www.bioxbio.com/journal/DIGIT-SIGNAL-PROCESS)
- IEEE Access: a search snippet from journalmetrics.org listed 3.6, but that is JCR 2024. IEEE's own page states 4.2 for JCR 2025 — [IEEE Open](https://open.ieee.org/publishing-options/ieee-access/), [journalmetrics.org](https://www.journalmetrics.org/journal/ieee-access)

### Inferences
- From memory of JCR category structure (unverified this session), most of these journals sit in "Engineering, Electrical & Electronic" and/or "Imaging Science & Photographic Technology" and/or "Computer Science, AI". On that assumption, the 2025 JIFs suggest roughly:
  - Q1/Q2: IVC, CEE, JRTIP
  - Q2: Signal Processing, PRL, SPL, DSP
  - Q2–Q3: SIVP (2.7), JVCIR, IET IP, CSSP, PAA
  - Q3–Q4: SPIC (2.1), MVA, MSSP
  - Q4: JEI, JIST

  Treat this strictly as an estimate. Verify each quartile in JCR before quoting it.
- SIVP's JIF rose from 2.1 to 2.7, and DSP's from 3.0 to 3.4. JRTIP jumped from 3.0 to 4.9, which may be volatile.

### Gaps
- No JCR quartile or category was verified for any journal (JCR is paywalled; ooir.org and wos-journal.info returned 403).
- SCImago SJR quartiles were not retrieved (scimagojr.com returned 403). The SJR values match Scopus, but the SJR-based quartiles may differ from the CiteScore quartiles above. A single SCImago snippet gives MTAP SJR 2025 = 0.798, Q1 — [SCImago snippet](https://www.scimagojr.com/journalsearch.php?q=25627&tip=sid&clean=0).
- The IEEE Access SJR and SNIP were not retrieved.
- The h-index values are from OpenAlex, not SCImago, so the numbers differ from SCImago's h-index.

---

## Q3. Publication model, APC, and free OA for Turkish authors (EKUAL/ULAKBİM 2026)

### Takeaway
All candidates except IEEE Access and IET Image Processing are **subscription/hybrid**. Authors can publish there **at no cost under the closed (subscription) route**, so the APC matters only if gold OA is wanted.

Turkish national read-and-publish (R&P) status for 2026:
- **Springer Nature:** 2024–2026 agreement covering only **Q1/Q2 hybrid** journals. The **2026 quota is exhausted**, and 2027 negotiations have started.
- **Wiley:** 2026–2028 agreement covering Q1/Q2 WoS hybrid and gold journals. The **2026 quota is exhausted**.
- **Elsevier, IEEE, SPIE, IS&T:** no Turkish R&P agreement found.

In practice, free OA is not available for any candidate in late 2026. Submit under the subscription route, or wait for the 2027 Springer/Wiley quotas if OA is desired.

### Cited Findings
- **Springer Nature (TÜBİTAK ULAKBİM R&P):**
  - Terms: period 2024–2026; covers only Q1 and Q2 hybrid journals; eligible types are original, review and continuing-education articles; 2026 quota of 3,094 articles nationally, first-come first-served. The corresponding author must be employed at an EKUAL member institution — [İstanbul Medeniyet Univ. Library](https://library.medeniyet.edu.tr/oku-ve-yayimla-anlasmalari/)
  - Status: "2026 quota is exhausted", and negotiations for 2027 onward have started. Articles outside the quota must pay the APC or publish closed in hybrid journals — [Ankara Univ. Library, Oku & Yayımla](https://kutuphane.ankara.edu.tr/oku-yayimla-rp/)
- **Wiley (EKUAL R&P 2026–2028):**
  - Terms: active from 2026-02-17; covers hybrid and gold journals in the WoS SCIE/SSCI/AHCI Q1/Q2 bands (Hindawi excluded) — [İstanbul Medeniyet Univ. Library](https://library.medeniyet.edu.tr/oku-ve-yayimla-anlasmalari/)
  - Quotas: 2026 quota exhausted; 2027 quota is 1,885 and 2028 quota is 1,888 — [Ankara Univ. Library](https://kutuphane.ankara.edu.tr/oku-yayimla-rp/)
- **Other Turkish R&P agreements in 2026:** CUP, IOP, OUP, RSC, De Gruyter, ACS and (via ANKOS) SAGE/BMJ/Bentham. **Elsevier, IEEE and IET do not appear** on the list — [Ankara Univ. Library](https://kutuphane.ankara.edu.tr/oku-yayimla-rp/). Searches for an EKUAL–IEEE or EKUAL–Elsevier OA agreement for 2026 returned nothing — [search: Yeditepe/Atatürk Univ. pages](https://bilgimerkezi.yeditepe.edu.tr/oku-ve-yayinla-anlasmasi-makale-islem-ucreti-apc-muafiyeti)
- **APC list prices** recorded by OpenAlex (current-year status not stated):

  | Journal | APC (USD / EUR) |
  |---|---|
  | SIVP | 3,390 / 2,790 |
  | MTAP | 3,190 / 2,590 |
  | CSSP | 3,190 / 2,590 |
  | TVC | 3,190 / 2,590 |
  | MSSP | 3,190 / 2,590 |
  | JRTIP | 3,290 / 2,690 |
  | PAA | 3,390 / 2,790 |
  | MVA | 3,490 / 2,790 |
  | NCA | 3,290 / 2,690 |
  | DSP | 2,580 / 2,410 |
  | SPIC | 2,470 / 2,310 |
  | JVCIR | 2,450 / 2,290 |
  | PRL | 2,500 / 2,340 |
  | CEE | 2,880 / 2,630 |
  | IVC | 2,100 / 1,960 |
  | Signal Processing | 3,190 / 2,980 |
  | IEEE SPL (hybrid) | 2,645 USD |
  | IEEE Access (gold) | 2,075 USD |
  | IET Image Processing (gold, DOAJ) | 2,740 / 2,500 |
  | JEI, JIST | no APC recorded |

  — [OpenAlex sources API](https://api.openalex.org/sources/issn:1863-1703) (same endpoint per ISSN)
- **IET Image Processing** is flagged by OpenAlex as fully OA and in DOAJ — [OpenAlex 1751-9659](https://api.openalex.org/sources/issn:1751-9659). The WUR browser also notes that it charges APCs per DOAJ — [WUR 6290](https://library.wur.nl/WebQuery/utbrowser/6290)
- **IEEE Access** is gold OA and charges an APC. The IEEE page does not state the figure; OpenAlex records 2,075 USD — [IEEE Open](https://open.ieee.org/publishing-options/ieee-access/), [OpenAlex](https://api.openalex.org/sources/issn:2169-3536)
- **SPIE JEI:** the Dutch UT deal gives a 100% APC discount for UT authors only, so it is irrelevant for Turkey — [WUR 8745](https://library.wur.nl/WebQuery/utbrowser/8745)

### Inferences
- **Springer journals and the Q1/Q2 requirement:** the Springer Nature R&P covers only Q1/Q2 hybrid journals. SIVP (JIF 2.7) and other mid-tier Springer titles may fall outside it even when quota exists, depending on their JCR quartile. This could not be verified.
- **IET Image Processing** is gold OA, so publishing there costs about 2.7k USD unless the 2027 Wiley quota covers it. That requires it to be WoS Q1/Q2, which is unlikely at JIF 2.4 but unverified.
- For a no-cost route, **subscription publication** is the realistic default. It is available in every Elsevier, Springer, IEEE (SPL), SPIE and IS&T title.

### Gaps
- The official EKUAL page could not be reached (DNS failure for ekual.ulakbim.gov.tr). Status comes from university library mirrors dated 2026.
- Whether the Springer Nature agreement will be renewed for 2027 is unknown. Only "negotiations started" is reported.
- APC prices were not confirmed on publisher pages for 2026.

---

## Q4. Speed (time to first decision, submission to acceptance, acceptance rate)

### Takeaway
Only scattered numbers could be verified, because publisher "journal insights" pages were blocked.
- **SIVP:** Springer reports a median of **4 days** to first decision, which reflects many desk decisions. A third-party sample puts median received-to-accepted time at ~107 days.
- **IEEE Access:** 4–6 weeks from submission to publication, as advertised.

### Cited Findings
- SIVP: "Submission to first decision (median): 4 days", on Springer's journal and subject pages (snippet). An older 2022-data page showed 25 days — [Springer SIVP page](http://www.springer.com/engineering/signals/journal/11760), [Springer subject page](https://link.springer.com/subjects/signal-speech-and-image-processing)
- SIVP: CrushSci reports a median review time (accepted minus received) of 106.5 days over 20 sampled papers. This is third-party data — [CrushSci](https://www.crushsci.com/en/journal/962)
- IEEE Access: "submission-to-publication time of 4 to 6 weeks"; acceptance rate not stated on the page — [IEEE Open](https://open.ieee.org/publishing-options/ieee-access/)

### Inferences
- A 4-day median to first decision at SIVP implies a high desk-rejection share. A clear "what's new" statement in the cover letter therefore matters, since the precedent paper by Kaçar & Tunga is in the same journal.

### Gaps
- Time to first decision, review time and acceptance rate are **unverified** for DSP, SPIC, JVCIR, PRL, IVC, CEE and Signal Processing (ScienceDirect insights returned 403). They are also unverified for the Springer journals other than SIVP, and for IET IP, JEI, SPL and JIST. Check each on the publisher's "Journal insights" / "Journal metrics" page.

---

## Q5. Scope fit: recent precedent S&P/impulse-noise papers (2022–2026)

### Takeaway
Strongest direct precedent for **training-free S&P filters**:
- **SIVP**, which includes the supervisors' own HDMR median-filter paper
- **IET Image Processing**, including a color S&P paper
- **CSSP**, **IEEE Access** (two 2026 color/extreme-density S&P papers) and **CEE** (including a color impulsive-noise filter)
- **MTAP** (many papers, but WoS-delisted)

Signal Processing, SPIC and DSP publish S&P papers that are more variational/model-based. PRL, JVCIR, MVA, MSSP and JIST show **no** S&P-filter precedent since 2022. PRL/IVC/PAA fit only if the paper is framed around the downstream-classification/robustness angle.

### Cited Findings
- **SIVP:**
  - Kaçar & Tunga et al., "High dimensional model representation median filter for removing salt and pepper noise" (2024) — [10.1007/s11760-024-03271-5](https://doi.org/10.1007/s11760-024-03271-5)
  - "DIBS: distance- and intensity-based separation filter for high-density impulse noise removal" (2023) — [10.1007/s11760-023-02650-8](https://doi.org/10.1007/s11760-023-02650-8)
  - "Full fractional total variation method for eliminating salt and pepper noise" (2025) — [10.1007/s11760-025-04047-1](https://doi.org/10.1007/s11760-025-04047-1)
- **DSP:** "Salt and pepper noise removal method based on graph signal reconstruction" (2023) — [10.1016/j.dsp.2023.103941](https://doi.org/10.1016/j.dsp.2023.103941)
- **SPIC:**
  - "Structure-aware local consistency energy filtering for robust salt-and-pepper noise removal" (2026 online, 2027 volume) — [10.1016/j.image.2026.117727](https://doi.org/10.1016/j.image.2026.117727)
  - "An improved Siamese network-based tracking method for UAV video with salt-and-pepper noise" (2025). A downstream-task precedent — [10.1016/j.image.2025.117366](https://doi.org/10.1016/j.image.2025.117366)
- **IET Image Processing:**
  - "Salt-and-pepper denoising method for colour images based on tensor low-rank prior and implicit regularization" (2022) — [10.1049/ipr2.12680](https://doi.org/10.1049/ipr2.12680)
  - "A New Weighted Nuclear Norm Regularization Model for Removing Salt and Pepper Noise With Applications" (2025) — [10.1049/ipr2.70138](https://doi.org/10.1049/ipr2.70138)
  - "Salt-and-pepper denoising based on lightweight convolutional neural networks for flexible AMOLED" (2024) — [10.1049/ipr2.13307](https://doi.org/10.1049/ipr2.13307)
- **JEI:** "Salt-and-pepper impulse noise removal method considering line structure for monochrome image" (2022) — [10.1117/1.jei.31.1.013024](https://doi.org/10.1117/1.jei.31.1.013024)
- **IEEE SPL:** "Color Random Valued Impulse Noise Removal Based on Quaternion Convolutional Attention Denoising Network" (2022) — [10.1109/lsp.2021.3135803](https://doi.org/10.1109/lsp.2021.3135803). This is the only S&P/impulse image paper found since 2022.
- **IEEE Access:**
  - "Denoising Colour Images Corrupted by Salt-and-Pepper Noise: Weighted Mean Filter With Iterative Approach and Deep Learning Modeling" (2026) — [10.1109/access.2026.3661859](https://doi.org/10.1109/access.2026.3661859)
  - "Structural Image Recovery Based on Connectivity for Extreme (90%) Salt and Pepper Noise Removal" (2026) — [10.1109/access.2026.3708617](https://doi.org/10.1109/access.2026.3708617)
  - "An Exploratory Analysis of Impulse Noise Filters on X-Ray Phantom Images" (2026). A comparison-study precedent — [10.1109/access.2026.3684809](https://doi.org/10.1109/access.2026.3684809)
- **MTAP** (Crossref found 18+ hits since 2022):
  - "A modified form of different applied median filter for removal of salt & pepper noise" (2022) — [10.1007/s11042-022-13289-x](https://doi.org/10.1007/s11042-022-13289-x)
  - "An effective method for salt and pepper noise removal based on algebra and fuzzy logic function" (2023) — [10.1007/s11042-023-15469-9](https://doi.org/10.1007/s11042-023-15469-9)
- **CSSP:**
  - "Improved Adaptive Type-2 Fuzzy Detection and Simple Linear Regression-Based Filter for Removing Salt & Pepper Noise" (2024) — [10.1007/s00034-024-02804-0](https://doi.org/10.1007/s00034-024-02804-0)
  - "Impulse noise image restoration using ℓ0-norm fidelity model and hybrid regularizers" (2025) — [10.1007/s00034-025-03358-5](https://doi.org/10.1007/s00034-025-03358-5)
  - "FPGA-Accelerated Median Filter Design for Removing Random-Valued Impulse Noise in Images" (2026) — [10.1007/s00034-026-03691-3](https://doi.org/10.1007/s00034-026-03691-3)
- **CEE:**
  - "A novel Laplacian vector directional filter designed for real-time removal of impulsive noise from color images" (2024) — [10.1016/j.compeleceng.2024.109396](https://doi.org/10.1016/j.compeleceng.2024.109396)
  - "A Neighborhood Expansion Weighted Mean–Median Filter for salt-and-pepper noise removal in grayscale images" (2026 online / 2027 volume) — [10.1016/j.compeleceng.2026.111644](https://doi.org/10.1016/j.compeleceng.2026.111644)
  - "Fuzzy logic approach in salt and pepper noise" (2022) — [10.1016/j.compeleceng.2022.108264](https://doi.org/10.1016/j.compeleceng.2022.108264)
- **IVC:** "Extended neighborhood-based road and median filter for impulse noise removal from depth map" (2023) — [10.1016/j.imavis.2023.104709](https://doi.org/10.1016/j.imavis.2023.104709). Also related to the robustness angle: "Detecting adversarial samples by noise injection and denoising" (2024) — [10.1016/j.imavis.2024.105238](https://doi.org/10.1016/j.imavis.2024.105238)
- **TVC:**
  - "Multiclass CNN-based adaptive optimized filter for removal of impulse noise from digital images" (2022) — [10.1007/s00371-022-02697-7](https://doi.org/10.1007/s00371-022-02697-7)
  - "Image denoising using difference classifier and trimmed global mean filter adaptive approach" (2023) — [10.1007/s00371-023-03106-3](https://doi.org/10.1007/s00371-023-03106-3)
- **JRTIP:** "HSMF: hardware-efficient single-stage feedback mean filter for high-density salt-and-pepper noise removal" (2024) — [10.1007/s11554-024-01475-z](https://doi.org/10.1007/s11554-024-01475-z)
- **PAA:** "A Judicious way to restore random impulse noise using iterative weighted total variation diffusion technique" (2024) — [10.1007/s10044-024-01296-7](https://doi.org/10.1007/s10044-024-01296-7)
- **Signal Processing:**
  - "A deep image prior-based hybrid non-convex variation model for high-density impulse noise removal" (2026) — [10.1016/j.sigpro.2026.110732](https://doi.org/10.1016/j.sigpro.2026.110732)
  - "Impulsive noise removal via a blind CNN enhanced by an iterative post-processing" (2022) — [10.1016/j.sigpro.2021.108378](https://doi.org/10.1016/j.sigpro.2021.108378)
- **PRL:** no S&P/impulse paper found since 2022. Closest is "Deep learning-based intelligent system for fingerprint identification using decision-based median filter" (2023), which pairs median filtering with a downstream recognition task — [10.1016/j.patrec.2023.08.006](https://doi.org/10.1016/j.patrec.2023.08.006)
- **JVCIR, MVA, MSSP, JIST, NCA:** the Crossref title search found no S&P/impulse-noise paper since 2022. They publish general denoising only. Example for JIST: "Tensor Nuclear Norm Minus Frobenius Norm Minimization for Color Image Denoising" (2025) — [10.2352/j.imagingsci.technol.2025.69.6.060506](https://doi.org/10.2352/j.imagingsci.technol.2025.69.6.060506)
- **MSSP** shows very low recent output in OpenAlex (24, 10, 2 and 10 works for 2023–2026). This may be a data gap or a real slowdown — [OpenAlex 0923-6082](https://api.openalex.org/sources/issn:0923-6082)

### Inferences
- **Best scope × metric balance:**
  1. **SIVP:** the natural home. It extends the supervisors' HDMR work, has strong precedent, is mid-tier (JIF 2.7) and is quick to first decision.
  2. **Signal Processing** or **DSP:** higher tier. They accept S&P work but tend to want a methodological novelty. A pure comparison study is a risk.
  3. **IET Image Processing:** strong precedent, including color S&P, but it is APC-only.
  4. **PRL / IVC:** the downstream-classification + statistical-testing angle (Wilcoxon/McNemar + Holm) could be pitched as a pattern-recognition contribution. They have no direct S&P precedent, so this is a riskier scope match.
  5. **CEE / CSSP:** both accept S&P filter papers. CEE has high metrics.
- **IEEE SPL** is a poor fit: its only precedent is a deep CNN, and a comparison study of classical filters is unlikely to meet its novelty bar for a letter.
- The "comparison study, no new method" nature of the paper favours journals that publish evaluation or benchmark work. IEEE Access's 2026 "Exploratory Analysis of Impulse Noise Filters" is a direct analogue.

### Gaps
- Crossref title matching misses papers whose titles say only "noise removal" or "denoising", so precedent counts are lower bounds.
- Desk-rejection policies on "comparison-only" papers were not checked for any journal.

---

## Q6. Open special issues / topical collections with deadlines after 2026-11-06

### Takeaway
I found **no relevant open special issue** in any candidate journal (image denoising, robust classification, green/efficient vision) with a deadline after 2026-11-06. Regular submission is the default.

### Cited Findings
- A broad search found no Elsevier or Springer special issue on image denoising/restoration with a 2027 deadline. The only hits were MDPI issues (closed, and outside scope), a Computers & Graphics VSI on graphics tools (deadline 2027-04-16, off-topic) and a conference (AAIP 2027) — [ScienceDirect calls for papers](https://www.sciencedirect.com/browse/calls-for-papers), [MDPI Electronics SI (closed 2026-05-15)](https://www.mdpi.com/journal/electronics/special_issues/FX72I52TAI)
- SIVP's Springer listing shows an "SIU 2026 Conference – By Invitation Only" collection, which is not open to general submission — [Springer collection](https://link.springer.com/collections/ecihihfefb)

### Inferences
- SIU (the Turkish Signal Processing and Communications Applications Conference) has an invitation-only SIVP collection. If the authors present at SIU 2027, a similar invited route to SIVP may arise. This is speculative.

### Gaps
- The calls-for-papers pages of the individual journals could not be read (Springer and ScienceDirect blocked). They need a manual check, in particular SIVP, DSP, Signal Processing, PRL, IVC and JRTIP.

---

## Q7. Article types and page limits

### Takeaway
- **IEEE SPL** does not publish overlength papers and limits letters to about 5 pages, with no overlength option. That is too tight for a 6-method × 9-density × 2-dataset study with statistical tests.
- **PRL** has a short-paper format. Its limits were not verified.
- The other journals accept full-length regular papers.

### Cited Findings
- IEEE Signal Processing Society FAQ: "For Signal Processing Letters, we do not publish overlength manuscripts" — [SPS publications FAQ](https://signalprocessingsociety.org/publications-resources/publications-faq)
- A third-party copy of IEEE's 2026 APC table lists SPL with "Max Letters 5 pages" and overlength "N/A" — [IEEE 2026 APC table (NCUE copy)](https://jumper.ncue.edu.tw/file/downloadFile/2026%20IEEE%20Publication's%20APCs_Fully&Hybrid%20OA-2025.12.pdf)
- The WUR browser lists the PRL publication types covered by the NL deal: "Full Length Article, Review Article, Short Communication…" — [WUR 2281](https://library.wur.nl/WebQuery/utbrowser/2281)

### Inferences
- If PRL is targeted, expect a compact page budget. From memory, PRL historically used a 7–8 page short-paper limit, but this is unverified here. The full results tables would likely go to supplementary material.

### Gaps
- Page and word limits for PRL, JEI and the Springer/Elsevier regular papers were not verified from author guidelines (pages blocked).
