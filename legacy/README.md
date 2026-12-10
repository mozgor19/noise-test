# legacy/ — artık kullanılmayan dosyalar

Bu klasördeki hiçbir dosya güncel hatta kullanılmaz ve **makalede kullanılmamalıdır**.
Geçmişi görmek / eski sonuçlarla karşılaştırmak için saklanmıştır. Buradaki betikler
taşındıkları için göreli yolları artık çalışmayabilir.

| Klasör | İçerik | Neden geçersiz |
|---|---|---|
| `root_scripts/` | `resize_to_480p.py` (yerini `prepare_data.py div2k_valid` aldı), `evaluate_all_metrics.ipynb`, `evaluate_classification.ipynb`, `recompute_f1.py`, `dncnn_sp_noisy.py` (+ `dncnn_sp_noise.pth`), `emprcolor.m`, `adaptive_deneme.m` | Değerlendirme artık `evaluate.py` ile; notebook F1 maskesi kanal bazlı gürültüyü kaçırıyordu. `dncnn_sp_noisy.py` mavi kanalı hiç bozmuyordu. İki `.m` dosyasını hiçbir betik çağırmıyordu. |
| `old_results/` | Eski `results_*.csv`, PDF/HTML raporlar, `psnr_ssim_comparison.*`, `results_after_step2/`, `results_v3/` | DL sonuçları hatalı v2 modellerinden (≈ gürültülü girdi düzeyinde); SMF/MDBUTMF kenar hataları düzeltilmeden önce. |
| `test/`, `diagnostics/` | `full_eval_v2.py`, `run_tests.py`, teşhis betikleri ve çıktıları (`test/dl_outputs/` silindi, aşağıya bakın) | v2 modelleri için yazıldı; SeConvUNet'e tamamı-1 maske veriyordu (sabit renk çıktısı). |
| `matlab/` | `run_{SMF,AMF,MDBUTMF,DAMF,EMPR,HDMR}_levels.m`, `generate_all_noise_levels.m`, `generate_480p_noise.m` | Klasör yolları elle değiştirilen ayrı betiklerdi. Filtre kodları **değiştirilmeden** `filters/filt_<YÖNTEM>.m` fonksiyonlarına taşındı; gürültü + filtreleme artık tek betik `run_pipeline.m` ile (görsel başına sabit seed, kaldığı yerden devam). |
| `old_results/v5_tiny_480p_dl/` | DL modelleri (v5) dahil Tiny ImageNet (1000 test görseli, 64×64) ve 480p (900 DIV2K) sonuçları, DL epoch kayıtları | Danışman kararıyla DL modelleri çalışmadan çıkarıldı (2026-10-27). Tiny'de ölçüt gerçek-etiket doğruluğu değil, temiz tahminle uyumdu; yeni hat gerçek etiketli ImageNet val ve Caltech-256 kullanıyor. |
| `docs_examples_v1/` | README'nin ilk sürüm örnek şeritleri | README yalnız `docs/examples/v2/` kullanır. |
| `ai_based_models/configs/` | v1/v2 config'leri, harici model config'leri, v3 (sabit LR, 30 ep) ve v4 (kosinüs, 30 ep) config'leri | v1/v2: piksel bazlı gürültüyle eğitim. v3/v4: geçerli ama yakınsamamış ara sürümler; v4 makalede yalnızca yakınsama kontrolü. Güncel: `configs/*_v5.yaml`. |
| `ai_based_models/weights/` | v1/v2, v3, v4 ağırlıkları | v1/v2: test gürültüsüyle uyumsuz (`infer.py` reddeder). v3/v4: ara sürümler. |
| `ai_based_models/noisy_copies/` | `Tiny_Noisy_*` kopyaları | `Tiny-Imagenet/Tiny_Noisy_*` ile birebir aynı, kullanılmıyordu. |

Eski DL çıktı görselleri 2026-10-24'te disk yeri için **silindi** (~33 GB): `Tiny-Imagenet/_legacy_v2/`,
`480p-Test/_legacy_v2/` (geçersiz v2), `Tiny-Imagenet/_legacy_v3/`, `480p-Test/_legacy_v3/` (v3; hocaya ilk gönderilen
paragraf bu sonuçlara dayanıyordu) ve `test/dl_outputs/` (v2, `full_eval_v2.py` çıktısı). Bu çıktılardan türetilen
tablolar `old_results/` altında, ilgili ağırlıklar `ai_based_models/weights/` altında duruyor.
