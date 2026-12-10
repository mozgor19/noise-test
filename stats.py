"""
Hattın 5. adımı: görsel bazında eşleştirilmiş istatistik testleri (evaluate.py'den sonra çalıştırılır).

Girdi : results/per_image.csv
Çıktı : results/stats_pairwise.csv — her (veri seti, seviye, metrik, A, B) için:
          Aile      : "iddia"   = filtre vs. gürültülü görsel (temizleme sonucu iyileştiriyor mu?)
                      "sıralama"= filtre vs. filtre (hangisi daha iyi?)
          ort_fark  : A − B (işaret, "pozitif = A daha iyi" olacak şekilde ayarlı; MAE/RMSE'de düşük iyi);
                      Top1'de doğruluk farkı (yüzde puan)
          A_kazanir%: A'nın daha iyi olduğu görsel oranı,  B_kazanir%: tersi
          p         : sürekli metriklerde Wilcoxon işaretli sıra testi,
                      Top1 (0/1) için kesin McNemar testi (uyuşmayan çiftlerde binom testi)
          p_holm    : aynı aile içindeki tüm testler üzerinden Holm düzeltmeli p
        results/stats_spearman.csv — her veri seti ve seviyede 6 filtrenin ortalama PSNR/SSIM sırası ile
          doğruluk sırası arasındaki Spearman korelasyonu (Pei ve ark. TPAMI 2019 Tablo 4–5 ile karşılaştırma)
Kullanım: python stats.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest, spearmanr

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FILTERS = ["SMF", "AMF", "MDBUTMF", "DAMF", "EMPR", "HDMR"]
METRICS = {"PSNR(dB)": 1, "SSIM": 1, "MAE": -1, "RMSE": -1, "F1": 1, "Top1": 1}
ALPHA = 0.05


def paired_test(a, b, binary):
    if binary:
        n_a, n_b = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
        return binomtest(n_a, n_a + n_b, 0.5).pvalue if n_a + n_b else 1.0
    d = a - b
    return wilcoxon(d).pvalue if np.any(d != 0) else 1.0


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def main():
    d = pd.read_csv(os.path.join(RES, "per_image.csv"), dtype={"img": str})
    d = d[d["Yöntem"] != "Clean"]
    pairs = [("iddia", f, "Noisy") for f in FILTERS] + \
            [("sıralama", A, B) for i, A in enumerate(FILTERS) for B in FILTERS[i + 1:]]
    rows = []
    for (ds, lv), g in d.groupby(["Dataset", "Seviye"]):
        for met, sign in METRICS.items():
            w = g.pivot(index="img", columns="Yöntem", values=met)
            if w.isna().all().all():
                continue
            if w[FILTERS + ["Noisy"]].isna().any().any():
                raise ValueError(f"{ds} %{lv} {met}: eksik değer var")
            for fam, A, B in pairs:
                a, b = w[A].to_numpy(), w[B].to_numpy()
                diff = sign * (a - b)
                rows.append({"Aile": fam, "Dataset": ds, "Seviye": lv, "Metrik": met, "A": A, "B": B,
                             "n": len(diff), "ort_fark": diff.mean() * (100 if met == "Top1" else 1),
                             "A_kazanir%": 100 * np.mean(diff > 0), "B_kazanir%": 100 * np.mean(diff < 0),
                             "p": paired_test(a, b, met == "Top1")})
    st = pd.DataFrame(rows)
    st["p_holm"] = np.nan
    for fam, g in st.groupby("Aile"):
        st.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
    st.to_csv(os.path.join(RES, "stats_pairwise.csv"), index=False)
    print(f"{len(st)} test → results/stats_pairwise.csv")

    claim = st[(st.Aile == "iddia") & (st.Metrik == "Top1")]
    if len(claim):
        print(f"\nİDDİA — temizleme sınıflandırmayı iyileştiriyor mu? (Top-1 farkı, yüzde puan; * = Holm p<{ALPHA})")
        for ds, g in claim.groupby("Dataset"):
            print(f"  {ds}")
            for lv, h in g.groupby("Seviye"):
                cells = [f"{r.A} {r.ort_fark:+5.1f}{'*' if r.p_holm < ALPHA and r.ort_fark > 0 else ' '}"
                         for r in h.itertuples()]
                print(f"    %{lv:2d}  " + "  ".join(cells))

    print("\nSıralama — en iyi ve ikinci filtre (* = ikinciden anlamlı biçimde iyi, Holm p<0.05):")
    filt = d[d["Yöntem"].isin(FILTERS)]
    for (ds, lv), g in filt.groupby(["Dataset", "Seviye"]):
        parts = []
        for met, sign in METRICS.items():
            mean = g.groupby("Yöntem")[met].mean()
            if mean.isna().all():
                continue
            ranked = (sign * mean).sort_values(ascending=False).index
            b1, b2 = ranked[0], ranked[1]
            r = st[(st.Aile == "sıralama") & (st.Dataset == ds) & (st.Seviye == lv) & (st.Metrik == met) &
                   (((st.A == b1) & (st.B == b2)) | ((st.A == b2) & (st.B == b1)))].iloc[0]
            parts.append(f"{met}: {b1}{'*' if r.p_holm < ALPHA else ''} (2.: {b2})")
        print(f"  {ds:11s} %{lv:2d}  " + " | ".join(parts))

    sp = []
    for (ds, lv), g in filt.groupby(["Dataset", "Seviye"]):
        mean = g.groupby("Yöntem")[["PSNR(dB)", "SSIM", "Top1"]].mean()
        if mean["Top1"].isna().all():
            continue
        sp.append({"Dataset": ds, "Seviye": lv,
                   "rho_PSNR_Top1": spearmanr(mean["PSNR(dB)"], mean["Top1"]).statistic,
                   "rho_SSIM_Top1": spearmanr(mean["SSIM"], mean["Top1"]).statistic})
    if sp:
        sp = pd.DataFrame(sp)
        sp.to_csv(os.path.join(RES, "stats_spearman.csv"), index=False)
        print("\nPSNR/SSIM sırası ile doğruluk sırası (Spearman, 6 filtre) → results/stats_spearman.csv")
        print(sp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
