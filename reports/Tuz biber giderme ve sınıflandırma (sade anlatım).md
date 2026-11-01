# Tuz-Biber Gürültü Giderme ve Sınıflandırma: Literatür Taraması

*Sade anlatımlı sürüm. Aynı içeriğin ilk hâli: `Tuz biber giderme ve sınıflandırma.md`. Bu sürümde hiçbir bilgi, sayı, tablo veya kaynak çıkarılmadı; yalnızca anlatım sadeleştirildi.*

Bu rapor iki soruya cevap veriyor:

1. Öğrenme gerektirmeyen (klasik/matematiksel) tuz-biber gürültü giderme yöntemlerini karşılaştıran ve bu işlemin CNN ile görüntü sınıflandırmaya etkisini inceleyen benzer çalışmalar var mı?
2. Bu çalışmalar hangi veri setlerini kullanmış?

Rapordaki her bilgi kaynağından kontrol edildi. Kaynağına ulaşılamayan ya da yalnızca özetinden görülen bilgiler **(doğrulanmadı)** veya **(yalnızca özet)** diye işaretlendi.

## Terimler ve kısaltmalar

| Terim | Anlamı |
|---|---|
| S&P | Salt-and-pepper, yani tuz-biber gürültüsü |
| Dürtü gürültüsü (impulse noise) | Piksel değerlerinin aniden 0 veya 255 olması; tuz-biber bunun bir türü |
| Öğrenmesiz yöntem | Eğitim verisi gerektirmeyen yöntem (medyan filtreleri, HDMR, EMPR vb.) |
| Anahtarlamalı / karar tabanlı filtre | Önce gürültülü pikseli tespit edip yalnızca onu değiştiren filtre (MDBUTMF, DAMF, HDMRMF) |
| PSNR, SSIM | Temizlenmiş görüntünün orijinale benzerliğini ölçen kalite ölçütleri |
| IEF, VIF, MS-SSIM | Diğer görüntü kalitesi ölçütleri |
| NLM | Non-Local Means, Gauss gürültüsü için yaygın bir klasik giderme yöntemi |
| CBM3D, BM3D | Güçlü klasik gürültü giderme yöntemleri |
| DnCNN, FFDNet | Derin öğrenme tabanlı gürültü gidericiler |
| mCE / CE | ImageNet-C'de kullanılan "bozulma hatası" ölçütü; düşük olan daha iyi |
| Aşağı akış görevi | Gürültü gidermeden sonra yapılan asıl iş (sınıflandırma, bölütleme, OCR) |
| "Olduğu gibi" sınıflandırıcı | Önceden eğitilmiş ve yeniden eğitilmeden kullanılan sınıflandırıcı (sizin ResNet-18'iniz) |
| wnid | ImageNet'teki sınıf kimliği (ör. n01443537 = japon balığı) |

## Kısa özet

- **Literatürde bir boşluk var ve çalışmanız onu dolduruyor.** Renkli görüntülerde birden fazla öğrenmesiz tuz-biber filtresini (SMF, AMF, MDBUTMF, DAMF, HDMR/EMPR) **hem görüntü kalitesiyle hem de CNN sınıflandırma başarısıyla** karşılaştıran bir çalışma bulunamadı.
- **Klasik filtre makaleleri** yalnızca görüntü kalitesi ölçüyor: PSNR, SSIM, IEF; bazen VIF ve çalışma süresi.
- **Gürültü → sınıflandırma çalışmaları** ise en fazla tek bir klasik filtre kullanıyor: 3×3 medyan, NLM ya da ağırlıklı ortalama dürtü filtresi.
- **Pei ve ark. (TPAMI)** kapsam ve kurgu bakımından en yakın çalışma: tuz-biber dahil 9 bozulma, bozulma giderme ve CNN sınıflandırması, Caltech-256. Tam metin incelendi: **tuz-biber yalnızca s=0–0,25 aralığında ve yalnızca hasar olarak ölçülmüş; tuz-biber için hiçbir giderme yöntemi denenmemiş** (giderme deneyleri yalnızca pus ve hareket bulanıklığında). Yani boşluk tam metinle doğrulandı. Açık erişimli ön sürümde tuz-biber hiç yok.
- **Sayıları tam metinden doğrulanmış en yakın çalışma Nazaré ve ark. (2017).** 3×3 medyan filtre, CIFAR-10 ve SVHN'de doğruluğu belirgin biçimde geri kazandırıyor. Ama bu çalışma her veri sürümü için ağı yeniden eğitiyor. Sizin protokolünüzde ise ResNet-18 hiç değiştirilmeden kullanılıyor; yani iki çalışma farklı koşullarda.
- **HDMR** tuz-biber gürültüsü için yalnızca danışmanlarınızın 2024 makalesinde kullanılmış: gri görüntüler, klasik test görselleri, çalışma süresi verisi yok.
- **EMPR'nin tuz-biber gürültüsüne uygulandığı hiçbir çalışma bulunamadı.** Yazarlar bunu kendi gelecek çalışmaları olarak duyurmuş.
- **"Yeşil / düşük maliyet" argümanı** literatürde ölçülmüş enerjiye değil, yalnızca çalışma süresine ve eğitim gerektirmemeye dayanıyor.
- **Veri setlerindeki en önemli bulgu:** Tiny-ImageNet-C, Tiny ImageNet'in `val` bölümünden değil, etiketleri yayımlanmamış `test` bölümüyle **aynı fotoğraflardan** oluşuyor gibi görünüyor. Bu yalnızca bir sınıfta doğrulandı. Doğruysa, çalışmanızdaki "gerçek etiket yok" sorununa bir çözüm sunuyor.

---

## 1. Pei ve ark.: çerçeveyi kuran çalışma; tuz-biberde yalnızca hasarı ölçüyor

### Makale hakkında bilinenler
- **Künye:** Pei, Huang, Zou, Zhang ve Wang, "Effects of Image Degradation and Degradation Removal to CNN-Based Image Classification", IEEE TPAMI. Çevrimiçi yayın: Kasım 2019. DOI: 10.1109/TPAMI.2019.2950923.
- **İncelenen 9 bozulma (makale özetinden):** puslu, hareket bulanıklığı, balık gözü, su altı, düşük çözünürlük, **tuz-biber**, beyaz Gauss gürültüsü, Gauss bulanıklığı, odak dışı.
- **Sorduğu üç soru:**
  1. Bozulma doğruluğu düşürüyor mu?
  2. Bozulmuş görüntülerle eğitmek bu düşüşü önler mi?
  3. Mevcut giderme algoritmaları işe yarıyor mu?

  ([Semantic Scholar kaydı](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/TPAMI.2019.2950923?fields=title,openAccessPdf,externalIds,abstract))
- **Basılı künye:** cilt 43, s. 1239–1253, 2021. Bu bilgi görev tanımından alındı ve DBLP anahtarı `PeiHZZ021` ile uyumlu; ancak birincil kaynak sayfasında görülmedi.
- **Erişim:** Makale kapalı erişimli. Unpaywall onu `is_oa: false`, `oa_status: closed` olarak işaretliyor; açık bir depo kopyası yok ([Unpaywall](https://api.unpaywall.org/v2/10.1109/TPAMI.2019.2950923?email=research@example.org)). ResearchGate kaydı var ([ResearchGate](https://www.researchgate.net/publication/336969335_Effects_of_Image_Degradation_and_Degradation_Removal_to_CNN-Based_Image_Classification)).
- **Bu bölüm tam metne dayanıyor:** IEEE'nin kabul edilmiş, son düzenlemesi yapılmamış sürümü; dergiye geliş tarihi 22 Ağustos 2019.
- **İlk sürüm:** Pus odaklı kısa sürüm ECCV 2018'de "Does haze removal help CNN-based image classification?" başlığıyla yayımlanmış (makalenin [82] numaralı kaynağı).
- **Amaç:** Yeni yöntem önermiyorlar; mevcut durumu ölçüyorlar.

### Veri ve modeller
- **Caltech-256:** 257 sınıf, 30.607 görüntü. Her bozulmanın her düzeyi için 30.607 görüntünün tamamı ayrı ayrı bozuluyor.
- **Bölünme:** Sınıf başına rastgele 60 eğitim görüntüsü (VGG makalesini izleyerek), kalanı test. Eğitim görüntülerinin sınıf başına %20'si doğrulama.
- **Gerçek puslu veri:** Haze-20 (20 sınıf, 4.610 puslu görüntü, sınıf başına 204–279) ve HazeClear-20 (aynı 20 sınıf, 3.000 temiz görüntü, sınıf başına 150). Sınıf başına 100 eğitim görüntüsü. İndirme bağlantısı makalede verilmiyor.
- **Sınıflandırıcılar:** AlexNet, VGGNet-16, ResNet-50; Caffe üzerinde. ImageNet'te (1.000 sınıf, 1,2 milyon görüntü) önceden eğitilmiş, eğitim görüntüleriyle **ince ayar** yapılmış.
- **Ölçüt:** Doğruluk = R/N (doğru sınıflanan / toplam test görüntüsü).

### Bozulmalar ve düzeyleri (her biri 6 düzey)
- Pus: β∈{0,1,2,3,4,5}
- Hareket bulanıklığı: l∈{0,5,10,15,20,25}
- Balık gözü: e∈{1; 1,25; 1,5; 1,75; 2; 2,25}
- Su altı: (τ,ω)∈{(0,0),(8;0,6),(9;0,7),(10;0,8),(11;0,9),(12;1)}
- Düşük çözünürlük: f∈{0,2,4,6,8,10}
- **Tuz-biber: s∈{0; 0,05; 0,1; 0,15; 0,2; 0,25}**, yani en fazla piksellerin dörtte biri.
- Beyaz Gauss gürültüsü: v∈{0; 0,05; …; 0,25}
- Gauss bulanıklığı: g∈{0,…,5}
- Odak dışı: r∈{0,3,6,9,12,15}
- **Tuz-biber nasıl eklenmiş:** Flusser ve ark. (CAIP 2015) prosedürü izlenerek. Kanalların ayrı ayrı mı bozulduğu metinde yazmıyor. Şekil 1'deki örnekte noktalar renkli; bu, kanal başına bozulmayı düşündürüyor ama **doğrulanmadı.**

### Deney kurguları
- Altı tür deney: farklı düzeylerde eğitip test; aynı düzeyde eğitip test; temiz/bozulmuş/onarılmış görüntüyle aynı türde eğitip test; gerçek puslu veriyle eğitip test; düzeyleri karıştırarak eğitip her düzeyde test; temizle eğitip temiz/bozulmuş/onarılmış görüntüyle test.
- **Durum 1:** Aynı bozulma türü ve düzeyiyle eğitip test.
- **Durum 2:** Temizle eğitip bozulmuş görüntüyle test.

### Bozulmanın etkisi
- Durum 2'de doğruluk düzey arttıkça hızla düşüyor; Durum 1 daha iyi, ama o da düşüyor.
- **Örnek (VGGNet-16, pus):** temizle eğitip temizle test %81,0; β=5'te eğitip test %67,8; temizle eğitip β=5'te test %33,0.
- Düzeyler arası tam çapraz tablolar (Tablo 1) yalnızca pus, hareket bulanıklığı, balık gözü ve su altı için var; **tuz-biber için yok.**
- VGGNet-16 genelde AlexNet'ten iyi ve bozulmadan daha az etkileniyor.
- **Karışık düzeylerle eğitim (Tablo 2, VGGNet-16):** temiz görüntüdeki doğruluk dokuz bozulmada 79,7; 77,9; 78,7; 80,2; 76,2; 76,9; 74,8; 78,8 ve 77,0'a düşüyor (yalnızca temizle eğitimde 81,0); ama bozulmuş düzeylerde tek düzeyli eğitimden genellikle yüksek.
- **Gerçek pus (Tablo 3; AlexNet ve VGGNet, test sırasıyla HazeClear-20 / Haze-20):** HazeClear-20 ile eğitim 97,2/49,9 ve 98,0/62,3; Haze-20 ile eğitim 82,0/75,4 ve 88,7/81,2; birleşik eğitim 96,7/75,9 ve 97,9/81,4.
- **Gizli katmanlar (VGGNet-16 pool1–pool5):** Bozulma, ilk katmanlardaki düşük düzey öznitelikleri (renk, doku) bozuyor.

### Tuz-biber sonuçları
- **Tek sayısal tablo, karışık düzeyli eğitim (Tablo 2, VGGNet-16):** s=0; 0,05; 0,1; 0,15; 0,2; 0,25 için %76,9; 75,5; 73,9; 72,7; 71,2; 69,5.
- **Tek düzey sonuçları** yalnızca Şekil 4(f)'deki grafikte. Göz kararı okunan **yaklaşık** değerler:
  - Temizle eğitilen VGG ve ResNet: yaklaşık %81–82'den s=0,25'te yaklaşık %23–24'e. AlexNet: yaklaşık %72'den %7–8'e.
  - Aynı düzeyde eğitilen VGG ve ResNet: s=0,25'te yaklaşık %67–68. AlexNet: yaklaşık %53.

### Giderme deneyleri (yalnızca pus ve hareket bulanıklığı)
- **Pus için 10 yöntem:** DCP, FVR, IV, BCCR, CAP, NLD, DehazeNet, MSCNN, IDCGAN, EPDN.
- **Hareket bulanıklığı için 5 yöntem:** D-DCP, DeepDeblur, DGF, DeblurGAN, SRN.
- **β=5 pus, temizle eğitilen AlexNet:** %71,7'den %21,7'ye düşüş; en iyi giderici (MSCNN) ile %42,5; puslu görüntüyle eğitip test edince %51,9.
- Hem eğitim hem test görüntülerine giderme uygulamak, hiç uygulamamakla benzer sonuç veriyor. Yazarların açıklaması: "giderme görüntüye yeni bilgi eklemiyor".
- Seyrek kodlamaya dayalı CNN dışı bir sınıflandırıcıda da aynı sonuç.
- **Algısal kayıplı yöntemler üstün değil:** Şekil 6(a)'da AlexNet/VGGNet/ResNet için IDCGAN/EPDN 69,6/69,3, 78,6/79,2, 80,5/80,9; diğerlerinin en iyisi DehazeNet ile 70,3, 79,6, 80,8.
- Karışık düzeyli puslu eğitimde de giderme açıkça yardım etmiyor.

### PSNR/SSIM sınıflandırmayı öngörüyor mu?
- **Pus (Tablo 4, β=1–5), sıra korelasyonu:** PSNR için 0,3455; −0,0545; 0,4061; 0,0667; 0,2485. SSIM için −0,0909; −0,2970; −0,3333; 0,1636; −0,2606.
- **Hareket bulanıklığı (Tablo 5, l=5–25):** PSNR için 0,3; 0,3; 0,3; 0,3; 0,1. SSIM için 0,3; 0,1; 0,3; 0,3; 0,3.
- **Yani düşük:** Bu iki bozulmada kalite ölçütleri sınıflandırma başarısını iyi öngörmüyor.
- **Öznel deney:** β=3, sınıf başına 10, toplam 2.570 görüntü; insanların "iyi" ve "kötü" temizlenmiş diye ayırdığı 1.285'er görüntü arasında doğruluk farkı yok.
- AlexNet katmanlarından geri çatma: ağ örtük olarak pus gidermiyor.
- Bulanıklığa değişmez yöntemler (MI, LFT, BI), 10 sınıflı alt kümede (480 eğitim, 698 test) %30'un altında.

### Tuz-biber giderme hiç denenmemiş
- İlgili çalışmalar bölümünde dört tuz-biber giderme çalışmasına atıf var: Dong ve ark. çift yeniden ağırlıklı Lp-norm (arXiv 1811.09173); Fu ve ark. yama tabanlı kontur önseli; Fu ve ark. CNN tabanlı yerel olmayan anahtarlamalı filtre; Fu ve ark. üretken sınıflandırma.
- **Bunların hiçbiri deneylerde kullanılmıyor; medyan filtre de yok.**

### Lin'in (2021) aktardıkları
Lin'in EPFL dönem projesi raporu ([Lin 2021, arXiv 2101.09606](https://arxiv.org/abs/2101.09606)) TPAMI çalışması hakkında şunları aktarıyordu; tam metin hepsini doğruluyor:
- **AlexNet, VGG-16 ve ResNet-50** kullanılmış.
- **Caltech-256'nın 257 sınıfının tamamı** kullanılmış; sınıf başına 60 eğitim görüntüsü.
- Bozulmuş görüntüyle eğitilen modelde onarım iyileşme sağlamıyor, hatta "nihai başarımı düşürüyor". **Ancak bu gözlem yalnızca pus ve hareket bulanıklığı için yapılmış.**

### Açık erişimli ön sürüm (arXiv:1810.05552)
Ön sürüm, TPAMI makalesinin yerine geçmiyor:
- Başlığı biraz farklı: "Effects of Image Degradations to CNN-based Image Classification". Fazladan bir yazar (Hao Zang) içeriyor.
- **Yalnızca dört bozulma** var: puslu, su altı, hareket bulanıklığı, balık gözü. **Tuz-biber yok.**
- **Sonucu:** Giderme "bazen yardımcı olabiliyor", ama hiçbir zaman temiz görüntülerle eğitip test etme düzeyine ulaşmıyor. Bozulmuş görüntülerde en iyi doğruluk, giderme yapmadan doğrudan bozulmuş görüntülerle eğitip test ederek elde ediliyor ([arXiv 1810.05552](https://arxiv.org/pdf/1810.05552)).
- **Örnek (Tablo VI, balık gözü):** giderme olmadan 25,4; giderme ile 20,0; aynı düzeyde eğitip test edince 73,7. Yani burada giderme başarıyı düşürmüş. Ancak PDF'ten metin çıkarılırken alt tablo etiketleri kısmen bozulduğu için **satırların eşleştirmesi yaklaşık kabul edilmeli.**

### Peki "en yakın çalışma" Pei mi? Bizim çalışmayla ilişkisi
- **Evet, kurgu bakımından:** "Bozulma ve giderme → CNN sınıflandırması" çerçevesini tuz-biber dahil kuran en yakın çalışma.
- **Ama tuz-biberde yalnızca hasarı ölçüyor** (s≤0,25) ve gidermeyi hiç denemiyor. Boşluk tam metinle doğrulandı.
- **Atıf için güvenli ifade:** "Pei ve ark., S&P'nin s≤0,25'te CNN doğruluğunu ciddi biçimde düşürdüğünü gösterdi, ancak S&P giderme yöntemlerinin etkisini incelemedi."
- **Sizin deneyiniz Pei'nin Durum 2'sine karşılık geliyor:** temizle eğitilmiş, olduğu gibi kullanılan sınıflandırıcı.
- **Gürültü aralıkları birbirini tamamlıyor:** Pei en fazla %25; sizde %10–90. Ortak düzey yalnızca %10.
- **Sizin sonuçlarınız Pei'den iki noktada ayrışıyor** (`results/summary.csv`, bu konuşmada hesaplandı):
  1. **Giderme işe yarıyor:** Tiny ImageNet'te %10 tuz-biberde temiz tahminle uyum gürültülü görüntüde %1,5; HDMR sonrası %46,2; DAMF sonrası %46,4. Olası açıklama: pus her pikseli kısmen bozuyor; tuz-biber ise bazı pikselleri tamamen yok edip diğerlerini sağlam bırakıyor. Medyan tabanlı filtreler kayıpları sağlam komşulardan tahmin edebiliyor.
  2. **PSNR sınıflandırmayı iyi öngörüyor:** Altı klasik filtrenin PSNR sıralaması ile uyum sıralaması arasındaki Spearman korelasyonu %10, 30, 50, 70, 90'da 0,94; 0,94; 0,99; 0,94; 0,90. SSIM için 0,94; 1,0; 0,99; 0,94; 0,90.
- **Bu karşılaştırmanın sınırları:** Yalnızca altı yöntem var ve aralarındaki kalite farkları büyük; ölçüt gerçek etiket değil temiz tahminle uyum; ResNet-18 ince ayarsız; görüntüler 64×64. Pei ince ayarlı ağlar ve gerçek etiketler kullanıyor. **Yüzdeler değil, eğilimler karşılaştırılmalı.**
- **Olası hakem itirazı:** Pei'nin Tablo 2'si, sınıflandırıcıyı karışık tuz-biber düzeyleriyle yeniden eğitmenin s=0,25'te bile %69,5 verdiğini gösteriyor. Cevabınız: sınıflandırıcının değiştirilemediği hazır kullanım senaryosu ve eğitimsiz filtrelerin düşük maliyeti.
- **Ek ipucu:** Pei'nin kaynakçasındaki Karahan ve ark. (BIOSIG 2016, H. K. Ekenel) bozulmaların derin CNN tabanlı yüz tanımaya etkisini inceliyor. İçeriği okunmadı; Türkiye'den ilgili bir çalışma olarak not edilebilir.
- **Tuz-biber + klasik filtre + sınıflandırmayı birleştiren, sayıları doğrulanmış en yakın çalışma:** Nazaré ve ark. (2017); bir sonraki bölümde.

---

## 2. Gürültü giderme, sınıflandırıcı "olduğu gibi" kullanıldığında doğruluğu geri kazandırıyor

### Ana örüntü
Literatürdeki en tutarlı bulgu şu: **Sonucu belirleyen asıl şey, sınıflandırıcının nasıl eğitildiği.**
- **Sınıflandırıcı temiz veriyle eğitilip olduğu gibi kullanılıyorsa:** Klasik gürültü giderme büyük kazanç sağlıyor.
- **Sınıflandırıcı bozulmuş ya da onarılmış veriyle eğitiliyorsa:** Gidermenin katkısı küçülüyor, hatta başarıyı düşürebiliyor.

Sizin tasarımınız (önceden eğitilmiş ve ince ayar yapılmamış ResNet-18) **birinci gruba** giriyor.

### Tam metinden doğrulanan çalışmalar

| Çalışma | Gürültü | Giderme | Sınıflandırıcı rejimi | Veri | Ana bulgu |
|---|---|---|---|---|---|
| Pei ve ark., IEEE TPAMI 2019 | 9 bozulma; S&P s=0–0,25 | Yalnızca pus (10 yöntem) ve hareket bulanıklığı (5 yöntem); **S&P için yok** | İnce ayarlı AlexNet, VGGNet-16, ResNet-50; temizle ve bozukla eğitilen kurulumlar | Caltech-256; Haze-20, HazeClear-20 | Giderme pus ve bulanıklıkta pek yardım etmiyor; PSNR/SSIM–doğruluk sıra korelasyonu düşük |
| Nazaré ve ark., CIARP 2017 | S&P p=0,1–0,5; Gauss σ=10–50 | **3×3 medyan** (S&P), NLM (Gauss) | Her sürüm için ayrı eğitim | MNIST, CIFAR-10, SVHN | Medyan, S&P'de doğruluğu artırıyor; NLM, PSNR'ı artırmasına rağmen doğruluğu düşürüyor |
| Hendrycks & Dietterich, ICLR 2019 (ImageNet-C) | 15 bozulma; dürtü = kanal başına S&P | NLM (Ek F) | Olduğu gibi (ImageNet eğitimli) | ImageNet doğrulama | NLM mCE'yi %76,7'den %82,1'e kötüleştiriyor |
| Liu ve ark., IJCAI 2018 | Yalnızca Gauss | CBM3D | Olduğu gibi (VGG-16) | ILSVRC2012 doğrulama | CBM3D büyük geri kazanım sağlıyor |
| Xu ve ark., NDSS 2018 (Feature Squeezing) | Karşıt örnekler | 2×2 / 3×3 medyan | Olduğu gibi | MNIST, CIFAR-10, ImageNet | Temiz görüntüde doğruluk kaybı, karşıt örnekte büyük kazanç |
| Hosseini ve ark., 2017 | Dürtü (S&P) | Ağırlıklı ortalama dürtü filtresi | Kara kutu Google Cloud Vision | ImageNet görüntüleri | Onarılan görüntülerde çıktılar büyük ölçüde temizle aynı (nitel) |
| Roy ve ark., arXiv 1807.10108 | S&P d=0–1 dâhil 6 bozulma | Yok | Temizle eğitilip olduğu gibi test | Sentetik rakamlar, 8 sınıflı doğal görüntüler | CapsuleNet d≥0,2'den itibaren CNN'leri geçiyor |
| Lin, arXiv 2101.09606 | AWGN; Ek A'da kanal bağımsız S&P | DnCNN (öğrenen) | Üç kurulum | Caltech-256 | S&P için giderme yok; sonuçlar yalnızca grafikte |
| Dodge & Karam, arXiv 1604.04004 | Gauss, JPEG, bulanıklık vb. | Yok | Önceden eğitilmiş, ince ayarsız | ILSVRC2012 doğrulamadan 10.000 görüntü | S&P yok; σ=90'da ortalama doğruluk %20'nin altında |

### Nazaré ve ark. (2017): tuz-biberle ilgili en doğrudan çalışma
Kaynak: [Nazaré ve ark., yazar PDF'i](https://sites.icmc.usp.br/moacir/papers/Nazare_CIARP2017_DNN-Noise.pdf)

Aynı veri sürümünde eğitip test edildiğinde doğruluk (gürültülü → medyanla temizlenmiş):

| Veri seti | Gürültü | Gürültülü | Medyanla temizlenmiş |
|---|---|---|---|
| CIFAR-10 (temiz: 0,8192) | p=0,1 | 0,7227 | 0,7613 |
| CIFAR-10 | p=0,3 | 0,6088 | 0,7138 |
| CIFAR-10 | p=0,5 | 0,5398 | 0,6627 |
| SVHN | p=0,5 | 0,8889 | 0,9228 |
| MNIST | p=0,5 | 0,9437 | 0,9426 (fark ihmal edilebilir) |

- **PSNR:** CIFAR-10'da p=0,1 için ortalama PSNR 15,23 dB'den 25,89 dB'e çıkıyor.
- **Gauss gürültüsünde NLM:** PSNR'ı artırdığı hâlde doğruluğu düşürüyor; σ=50'de 0,6608'e karşı 0,6277. Yazarlar bunu NLM'nin görüntüyü bulanıklaştırmasına bağlıyor.
- **Önemli fark:** Bu çalışma her veri sürümü için **ayrı bir ağ eğitiyor.** Bu yüzden sayıları, sınıflandırıcının hiç değiştirilmediği sizin protokolünüzle doğrudan karşılaştırılamaz.

### "Olduğu gibi" sınıflandırıcıyla yapılan çalışmalarda kanıt güçlü
- **Liu ve ark.:** VGG-16 top-1 doğruluğu (gürültülü / CBM3D ile temizlenmiş): σ=15'te 62,4 / 68,2; σ=60'ta 11,4 / 50,0 ([Liu ve ark., arXiv 1706.04284](https://arxiv.org/pdf/1706.04284)).
- **Hosseini ve ark.** ([arXiv 1704.05051](https://arxiv.org/pdf/1704.05051)):
  - Ortalama %14,25 dürtü gürültüsü, Google Cloud Vision'ın etiketlerini değiştirmeye yetiyor.
  - %35 gürültüde saldırı her seferinde başarılı oluyor.
  - Ağırlıklı ortalama dürtü filtresiyle onarılan görüntülerde servis "çoğunlukla orijinalle aynı çıktıları" veriyor. Bu nitel bir sonuç; doğruluk tablosu yok.
- **ImageNet-C:** Dürtü gürültüsünde, AlexNet'e göre normalleştirilmiş bozulma hatası (CE) değerleri: **ResNet-18 için 91**, ResNet-50 için 83, VGG-11 için 100 ([Hendrycks & Dietterich, arXiv 1903.12261](https://arxiv.org/pdf/1903.12261)). Bu değer, sizin kullandığınız ResNet-18'in dürtü gürültüsüne ne kadar duyarlı olduğu için doğrudan bir referans noktası.

### Bu literatürden çalışmanız için çıkan iki uyarı
1. **PSNR'ın artması doğruluğun artması demek değil.** Üç örnek:
   - Nazaré'de NLM,
   - ImageNet-C'de NLM (mCE kötüleşiyor),
   - Pei ön sürümündeki şu tespit: "insan gözüne daha hoş, ama CNN için pek yardımcı olmayabilir" ([arXiv 1810.05552](https://arxiv.org/pdf/1810.05552)).
   - Pei TPAMI'de pus ve hareket bulanıklığı için PSNR/SSIM–doğruluk sıra korelasyonları düşük (en yüksek 0,4061).

   **Ama dikkat:** Sizin tuz-biber verinizde bu korelasyon yüksek çıktı (bkz. Bölüm 1); ayrışma tuz-bibere özgü olabilir.

   Bu, kalite ölçütlerini ve sınıflandırma etkisini ayrı ayrı ölçmenizi doğrudan haklı çıkarıyor.
2. **Klasik medyan filtrenin temiz görüntüde bir bedeli var.** Feature Squeezing çalışmasında, sınıflandırıcı yeniden eğitilmeden temiz görüntülere medyan uygulanınca doğruluk düşüyor ([Xu ve ark., arXiv 1704.01155](https://arxiv.org/pdf/1704.01155)):
   - **ImageNet:** %69,70'ten 2×2 medyanla %65,40'a, 3×3 medyanla %62,10'a.
   - **CIFAR-10:** 2×2 medyanla %94,84'ten %89,29'a.
   - **Kullanılan mimariler:** Bu veri setlerinde hangi mimarilerin kullanıldığına bakıldığında yalnızca MNIST için 7 katmanlı bir CNN görüldü. **DenseNet/MobileNet doğrulanmadı.**

**Bundan çıkan çıkarım (test edilmemiş bir hipotez):** Yalnızca tespit edilen gürültülü pikselleri değiştiren anahtarlamalı filtreler (MDBUTMF, DAMF, HDMRMF), düşük gürültüde bu "temiz görüntü bedelinden" kaçınabilir. Bu, bulunan literatürde **test edilmemiş** bir hipotez. Sizin %10'luk deney koşulunuz bunu tam olarak sınayabilir.

### Atıf yapmadan önce okunması gereken diğer adaylar
Bunlar yalnızca arama özetinde görüldü; **(yalnızca özet, doğrulanmadı)**:
- **arXiv:1609.02781:** Gauss, Poisson ve tuz-biber gürültüsünü sınıflandırmada test ediyor; onarım için medyan ve NLM kullanıyor. Sonuçlar görülmedi; SVM türü bir sınıflandırma hattı olduğu belirtiliyor ([arXiv 1609.02781](https://arxiv.org/pdf/1609.02781)).
- **arXiv:2404.10664:** Otokodlayıcı ile medyan filtreyi birlikte kullanan bir endüstriyel kusur tespiti çalışması; medyanın katkısı ayrı ölçülmemiş ([arXiv 2404.10664](https://www.arxiv.org/abs/2404.10664)).
- **Ghosh ve ark. (ICASSP 2018)** ve **bozulma türüne uyarlanan bir CNN modeli** ([ResearchGate](https://www.researchgate.net/publication/377035428_A_Degradation_Type_Adaptive_and_Deep_CNN-Based_Image_Classification_Model_for_Degraded_Images)): Bunlara erişilemedi; tuz-biber içerip içermedikleri bilinmiyor.
- **Dodge & Karam:** QoMEX 2016 künyesi, alınan metinde doğrulanmadı.

---

## 3. Klasik filtre literatürü yalnızca görüntü kalitesiyle yarışıyor

### Sizin kullandığınız yöntemlerin künyeleri
| Yöntem | Künye | Notlar |
|---|---|---|
| **SMF** | Genellikle Tukey (1977), *Exploratory Data Analysis* kitabına atfediliyor | |
| **AMF** | Hwang & Haddad (1995), *IEEE TIP* 4(4):499–502 ([Islam 2025, kaynakça](https://doi.org/10.1186/s43067-025-00266-1)) | DOI **doğrulanmadı** |
| **MDBUTMF** | *IEEE SPL* 18(5):287–290 (2011), DOI 10.1109/LSP.2011.2122333 ([Unpaywall kaydı](https://unpaywall.org/10.1109%2FLSP.2011.2122333)) | Gürültülü pikseli, penceredeki 0 ve 255'ler çıkarılmış medyanla değiştiriyor; penceredeki tüm pikseller 0/255 ise pencere ortalamasını kullanıyor. **Gri ve renkli** görüntülerde PSNR/IEF ile değerlendirilmiş. Yazar listesi (Esakkirajan ve ark.) **doğrulanmadı** |
| **DAMF** | Erkan, Gökrem & Enginoğlu (2018), *Computers & Electrical Engineering* 70:789–798, DOI 10.1016/j.compeleceng.2018.01.019 ([ÇOMÜ açık erişim](https://acikerisim.comu.edu.tr/items/f83193c1-696e-4174-9b7e-286c98471226/full)) | Art arda iki medyan filtre uyguluyor |
| **DBA** | Srinivasan & Ebenezer (2007) | Künye **doğrulanmadı** |
| **NAFSM** | — | Basılı yayın yeri yalnızca arama özetinden biliniyor |

**DAMF makalesinden örnek sonuç (Cameraman, %30 gürültü, PSNR/SSIM):** MDBUTMF 29,44/0,7740 · NAFSM 32,09/0,9494 · **DAMF 36,83/0,9844**

### Türk literatüründeki yoğun çalışma zinciri
Çanakkale Onsekiz Mart Üniversitesi merkezli **Erkan, Enginoğlu, Memiş ve Thanh** grubu sırasıyla şu filtreleri geliştirdi: BPDF (2018), DAMF (2018), ARMF (2019), ARmF (2019), IMF (2019), ACmF (2020), AFMF (2020), IAWMF (2020) ve DAMRmF (2021).
- **Karşılaştırma tabanları:** Her biri AMF, DBA, NAFSM, MDBUTMF ve AWMF gibi "klasik" filtrelerle karşılaştırılıyor.
- **Ortak protokol:** %10–90 yapay tuz-biber gürültüsü; PSNR ve SSIM, çoğu zaman IEF, bazen VIF.
- **Test görselleri:** Çoğunlukla gri klasik görseller, TESTIMAGES ve BSD alt kümeleri.
- **En geniş test kümesi ARmF'de** ([AVESİS ARmF](https://avesis.ankara.edu.tr/yayin/ae908020-73c5-47dc-8011-ce7a43860f6a/pixel-similarity-based-adaptive-riesz-mean-filter-for-salt-and-pepper-noise-removal)):
  - 20 klasik görsel, 40 TESTIMAGES görseli ve **200 renkli Berkeley görseli**.
  - %10–90 yoğunluk.
  - PSNR, SSIM, IEF, VIF ve çalışma süresi.
  - Renkli görsellere gürültünün nasıl eklendiği (kanal başına mı, piksel başına mı) tam metin ücretli olduğu için **doğrulanmadı.**

### Güncel bir derleme
Kumar, Kumar & Kar (2024) teknik derlemesi yöntemleri MATLAB'da yeniden uyguluyor ([Kumar ve ark. 2024, SJEE](https://doi.org/10.2298/SJEE2403429K)):
- **Lena, %20 gürültü:** AMF 26,88 dB · MDBUTMF 32,67 dB · AWMF 34,98 dB.
- **Değerlendirmesi:** Doğrusal olmayan filtreleri "eğitim gerektirmeyen" ve "gerçek zamanlı uygulamalara uygun" olarak niteliyor.

### Hiçbir klasik filtre makalesi sınıflandırma gibi bir alt görevi ölçmüyor
- **Yalnızca görüntü kalitesi:** DAMF, BPDF, ARMF, ARmF, NAMF, AWMRmF ve SeConvNet makaleleri sınıflandırma, bölütleme ya da OCR değerlendirmiyor ([TÜBİTAK BPDF](https://journals.tubitak.gov.tr/elektrik/vol26/iss1/15); [arXiv NAMF](https://arxiv.org/html/1910.07787v2); [Islam 2025](https://doi.org/10.1186/s43067-025-00266-1)).
- **Test kümeleri küçük:** Çoğu onlarca görsel. 68 ve üzeri görsel kullanan yalnızca ARmF ve SeConvNet. Bu da istatistiksel iddiaları zayıflatıyor.
- **Sizin farkınız:** Sizin 1000 ve 900 görsellik kümeleriniz ile görsel bazında eşleştirilmiş Wilcoxon/McNemar testleri ve Holm düzeltmesi, bu literatürde **alışılmadık bir titizlik düzeyi.**

### Renkli gürültü modeli: karşılaştırılabilirlik için kritik
Renkli bir görüntüye tuz-biber gürültüsü eklemenin iki yolu var ([Julia Noise belgeleri](https://docs.juliahub.com/Noise/qByhT/0.2.0/man/salt_pepper); [NVIDIA DALI belgeleri](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/dali_dynamic/operations/nvidia.dali.experimental.dynamic.noise.salt_and_pepper.html)):
1. **Kanal başına bağımsız:** Her renk kanalı ayrı ayrı bozulur, renkli benekler oluşur.
2. **Piksel başına (korelasyonlu):** Pikselin üç kanalı birlikte bozulur, saf siyah/beyaz noktalar oluşur.

Stupák (2001) bunlara "korelasyonsuz" ve "tam korelasyonlu" model diyor ([Radioengineering 2001](https://www.radioeng.cz/fulltexts/2001/01_03_21_27.pdf)).

- **Literatürde belirtilmiyor:** Tam metni okunan klasik filtre makalelerinin (NAMF, AWMRmF, SeConvNet) **hiçbiri hangi modeli kullandığını açıkça yazmıyor.**
- **Dolaylı bir ipucu:** SeConvNet, klasik filtrelerin renkli görüntüde "yanlış renk artefaktları" ürettiğini not ediyor ([SeConvNet, arXiv 2302.05435](https://arxiv.org/abs/2302.05435)). Bu, filtrelerin kanal kanal uygulandığıyla tutarlı.
- **`imnoise` hakkında:** MATLAB `imnoise` fonksiyonunun diziye öğe öğe uygulandığı, yani renkli görüntüde kanal başına model ürettiği bir **çıkarım**; MATLAB belgesine bakılmadı.
- **Öneri:** Sizin protokolünüz bu modeli açıkça seçtiği için, yöntem bölümünde bunu yazmanız sizi literatürün çoğundan ayıracak.

---

## 4. HDMR yalnızca bir tuz-biber makalesinde var; EMPR hiç uygulanmamış

### Kaçar & Tunga (2024): HDMR Median Filter
- **Künye:** "High dimensional model representation median filter for removing salt and pepper noise", *SIViP* 18:5787–5795, DOI 10.1007/s11760-024-03271-5.
- **Tam metin:** İstinye Üniversitesi deposundan okundu ([İstinye açık arşiv](https://acikerisim.istinye.edu.tr/items/8e2456de-0ec2-46fc-9d26-e6d03ea57671/full)).
- **Yöntem:** Gri görüntüler için iki aşamalı, doğrusal olmayan, anahtarlamalı bir filtre.

**Algoritmanın adımları:**
1. Görüntünün her kenarı simetrik olarak 3 piksel genişletiliyor.
2. Değeri tam olarak 0 ya da 255 olan pikseller gürültülü sayılıyor.
3. Her gürültülü piksel için 3×3 pencere açılıyor. Penceredeki gürültülü pikseller, gürültüsüz piksellerin ortalamasıyla dolduruluyor. Sonra merkez piksel şuna eşitleniyor: HDMR'ın sabit terimi (f0) + tek değişkenli terimlerin medyanlarının ortalaması.
4. Pencerede hiç gürültüsüz piksel yoksa pencere 5×5'e, o da yetmezse 7×7'ye büyütülüyor.
5. Ana geçişten sonra üç ek 3×3 geçiş yapılıyor.

**Diğer ayrıntılar:**
- **HDMR terimleri:** Yalnızca sabit ve tek değişkenli HDMR terimleri, Dirac-delta ağırlıklarıyla kullanılıyor. Formüller 3 eksenli bir dizi (n1×n2×3) için yazılmış.
- **Yazarların iddiası:** Bu "HDMR'ın görüntü filtrelemede ilk kullanımı".
- **Gürültü:** MATLAB `imnoise` ile 0,2, 0,4, 0,6 ve 0,8 yoğunluklarında ekleniyor; 0,9 yalnızca bir şekilde var.
- **Ölçütler:** PSNR, SSIM, MS-SSIM.
- **Olmayanlar:** **Çalışma süresi, karmaşıklık ya da enerji verisi yok; derin öğrenme karşılaştırması yok.**
- **Karşılaştırılan yöntemler:** PSMF, DBA, MDBUTMF, NAFSM, DAMF, MDAMF, NDBA, NDBA2, IAWMF, BPDF ve kesirli analiz tabanlı filtreler. Bu sayıların "son çalışmaların sonuçlarından" alındığı belirtiliyor; yöntemlerin yeniden çalıştırılıp çalıştırılmadığı yazılmamış.
- **AMF:** Yalnızca girişte tartışılıyor, tablolarda yok.

### HDMRMF her koşulda en iyi değil
| Görsel | Yoğunluk | HDMRMF PSNR (dB) | DAMF PSNR (dB) |
|---|---|---|---|
| Cameraman | 0,2 / 0,4 / 0,6 / 0,8 | 40,78 / 36,01 / 32,21 / 27,98 | 39,37 / 34,72 / 31,27 / 27,75 |
| Plane | 0,6 | 30,29 | **30,63** |
| Plane | 0,8 | 26,65 | **27,16** |
| Peppers | 0,8 | 28,20 | **28,29** |

Yani özetteki üstünlük iddiasına rağmen **HDMRMF her durumda en iyi değil.**

**Makaledeki küçük tutarsızlıklar:**
- 0,9 deneyi için metinde "House", şekil altyazısında "Goldhill" yazıyor.
- Tablolarda "Bridge" kelimesi "Brigde" olarak yazılmış.

**Test görselleri:** Tek tek klasik görseller kullanılmış: Cameraman, Lena, Peppers, Barbara, Boat, House, Bridge, Pirate, Livingroom, Elaine, Airplane/Plane. Boyutları ve kaynak veritabanı (örneğin USC-SIPI) belirtilmemiş.

### Çalışmanız açısından üç önemli sonuç
1. **Tespit adımı tam 0/255 değerine dayanıyor.** Sizin `imnoise` ile ürettiğiniz kayıpsız gürültü buna uygun. Ama JPEG ile kaydedilmiş gürültülü görsellerde (aşağıda Tiny-ImageNet-C'ye bakın) gürültülü pikseller artık tam 0/255 olmadığı için tespit çöker.
2. **Makale yalnızca gri görüntülerde test edilmiş.** Renkli ve kanal başına bağımsız gürültüde HDMRMF'nin **ilk sistematik değerlendirmesi muhtemelen sizin çalışmanız olacak.** (Bu, literatür taramasından çıkan bir çıkarım.)
3. **Hesaplama maliyeti muhtemelen düşük.** Dirac ağırlıklı sabit ve birinci derece HDMR terimleri satır, sütun ve kanal ortalamalarına indirgendiği için piksel başına maliyetin DAMF/AMF ile benzer olması beklenir. Ancak **makale bunu doğrulayacak çalışma süresi vermiyor.**

### İTÜ grubunun diğer HDMR/EMPR görüntü çalışmaları
Bunlar farklı görevlere yönelik:
- **Karşıtlık iyileştirme:** Tunga & Koçanaoğulları, *SIViP* 2018.
- **İçerik tabanlı görüntü erişimi:** Karcılı & Tunga, AIP 2017.
- **Pankeskinleştirme:** Özay & Tunga, *ESWA* 2021.
- **Hiperspektral görüntü (HSI) öznitelik çıkarımı ve sıkıştırma:** Tuna ve ark., *IJRS* 2022 ve *IEEE TGRS* 2020/21; Şen & Tuna, *J. Franklin Inst.* 2025.
- **HSI anomali tespiti:** Bodur ve ark., SIU 2024.
- **İçboyama (inpainting):** Karaca & Tunga, EUSIPCO 2016 ve *ESWA* 2018.
- **Görüntü büyütme:** Kaçar, Tunga & Tunga, ISAS 2025.

Bu künyelerin çoğu Semantic Scholar kayıtlarıyla doğrulandı ([Semantic Scholar, Tunga yayın listesi](https://api.semanticscholar.org/graph/v1/author/3282267/papers)).

**Tek EMPR gürültü giderme makalesi:** Özay & Tunga (2022), **hiperspektral** görüntülerde. Özetinde "farklı gürültü türleri" geçiyor, ama dürtü ya da tuz-biber anılmıyor ([Semantic Scholar](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1007/s11760-021-02062-6?fields=title,abstract)). Kullanılan HSI veri setleri ve karşılaştırılan yöntemler **doğrulanmadı.**

### EMPR tuz-biber gürültüsüne hiç uygulanmamış
Bunu destekleyen kanıtlar güçlü:
- **Yazarların kendi beyanı:** Kaçar & Tunga (2024), sonuç bölümünde "EMPR kullanarak benzer bir filtre tasarlama planı" olduğunu açıkça yazıyor.
- **Yayın listesi:** Sena Kaçar'ın Semantic Scholar profilinde yalnızca iki makale var: 2024 HDMR medyan filtresi ve 2025 HDMR-Lagrange görüntü büyütme ([Semantic Scholar, Kaçar](https://api.semanticscholar.org/graph/v1/author/2304179937/papers)).
- **Hedefli arama:** "Enhanced Multivariance Products Representation" ve "salt and pepper noise" birlikte arandığında ortak sonuç çıkmadı.
- **Belirsiz bir aday:** TMEMPR ile görüntü onarımı yapan IWW 2016 bildirisi ve bir YÖK tezi "edinim ve aktarım sırasında oluşan gürültüden" söz ediyor, ama bunun dürtü gürültüsü olup olmadığı **doğrulanmadı** ([YÖK Açık Bilim, yalnızca özet](https://acikbilim.yok.gov.tr/handle/20.500.12812/128750)).
- **Taramanın sınırı:** Google Scholar ve ResearchGate doğrudan sorgulanmadı.

**Bu yüzden:** Makaleyi göndermeden hemen önce Kaçar/Tunga imzalı, 2025–2026 tarihli, baskıda olan bir EMPR makalesi olup olmadığı yeniden kontrol edilmeli.

---

## 5. "Yeşil" argüman ölçülmüş enerjiye değil, çalışma süresine dayanıyor

### Genel çerçeve
- **Schwartz ve ark., "Green AI":** Derin öğrenmede kullanılan hesaplamanın 2012–2018 arasında **yaklaşık 300.000 kat** arttığını söylüyor ve verimliliğin doğrulukla birlikte bir değerlendirme ölçütü olması gerektiğini savunuyor ([arXiv 1907.10597](https://arxiv.org/abs/1907.10597)). CACM 63(12) künyesindeki cilt ve sayfa bilgisi **doğrulanmadı.**
- **Kuo & Madni, "Green Learning":** Yaklaşımı "düşük karbon ayak izi, küçük model, düşük hesaplama karmaşıklığı ve mantıksal şeffaflık" ile tanımlıyor ([arXiv 2210.00965](https://arxiv.org/abs/2210.00965)).
- **Dikkat:** **İki kaynak da dürtü filtrelerinden söz etmiyor.** Bu argümanları HDMR ve medyan filtre ailesine bağlamak sizin yapacağınız bir çıkarım.

### Somut sayılar (yalnızca çalışma süresi)
| Kaynak | Yöntem | Süre | Bellek | Not |
|---|---|---|---|---|
| DnCNN makalesi ([ar5iv 1608.03981](https://ar5iv.labs.arxiv.org/html/1608.03981)), 512² görüntü | BM3D (CPU) | 2,85 s | — | Yazarlar DnCNN'in CPU'da BM3D'den yavaş olduğunu kabul ediyor |
| | DnCNN-S (CPU) | 3,41 s | — | |
| | DnCNN-S (GPU) | 0,051 s | — | |
| Subbulakshmi ve ark. 2026, *AIP Advances* ([bağlantı](https://pubs.aip.org/aip/adv/article/16/8/085115/3401067/Evaluation-of-noise-reduction-methods-in-digital)) | Medyan | **0,018 s** | **48 MB** | Klasik filtreleri düşük güçlü ve gerçek zamanlı ortamlar için öneriyor |
| | DnCNN | **0,215 s** | **280 MB** | |
| AWMRmF makalesi ([Islam 2025](https://doi.org/10.1186/s43067-025-00266-1)), ~427×640'lık 26 görüntü | ARmF | 1,007 s | — | Ortalama süreler |
| | AWMF | 3,491 s | — | |
| | DAMRmF | 8,755 s | — | |
| | IAWMF | 23,237 s | — | |

**Bu sayılarla ilgili uyarılar:**
- **Subbulakshmi ve ark. (2026):** Enerji ölçümü yok ve iç tutarsızlıklar var. Bilateral filtrenin süresi tabloda 0,035 s, metinde 0,85 s; DnCNN hem 17 hem 20 katmanlı diye anılıyor.
- **DAMF'nin süresi:** Symmetry 2020'den aktarılan milisaniye düzeyindeki süre **yalnızca arama özetinden** biliniyor.

### Bu dağınık tablodan çıkan iki sonuç
1. **Makaleler arası süre karşılaştırması güvenilir değil.** Süreler uygulamaya göre çok değişiyor: MATLAB döngüleri, yüksek gürültüde pencerenin büyümesi gibi.
2. **Medyan filtre ile CNN gürültü gidericiler için ölçülmüş enerji (joule) değeri veren hiçbir çalışma bulunamadı.**

**Sizin çalışmanız için anlamı:** Danışmanınız DL gidericileri çıkardığı için "yeşil" argüman artık bir **karşılaştırma değil, bir konumlandırma.** Altı yönteminizin hepsi eğitim gerektirmiyor. Bunu savunmanın en sağlam yolu şu:
- aynı donanımda yöntem başına çalışma süresini ve mümkünse CPU enerjisini ölçmek (RAPL ya da CodeCarbon gibi araçlarla),
- yayımlanmış DnCNN/FFDNet sürelerini ise yalnızca bağlam olarak anmak.

---

## 6. Doğrulanmış veri setleri ve bağlantıları

Aşağıdaki bağlantıların erişilebilir olduğu `curl` ile (Zenodo ve CaltechDATA için API üzerinden) kontrol edildi. "Kim kullandı" sütunu yalnızca bu raporda geçen çalışmaları kapsıyor.

| Veri seti | Kim kullandı | İçerik (doğrulanmış) | Lisans / erişim | Bağlantı |
|---|---|---|---|---|
| Caltech-256 | Pei ve ark. TPAMI (tam metinden doğrulandı), Lin 2021 | 256 kategori + clutter, 30.607 görüntü, kategori başına en az 80 | **CC BY 4.0**, DOI 10.22002/D1.20087 | [CaltechDATA](https://data.caltech.edu/records/nyy15-4j048) |
| Haze-20 / HazeClear-20 | Pei ve ark. TPAMI | 20 sınıf; 4.610 puslu / 3.000 temiz görüntü | Belirtilmemiş | Makalede bağlantı verilmiyor |
| Caltech-101 | Bu rapordaki çalışmalarda yok (alternatif) | 101 kategori, çoğu ~50 görüntü, ~300×200 | **CC BY 4.0** | [CaltechDATA](https://data.caltech.edu/records/mzrjq-6wc02) |
| ImageNet ILSVRC2012 | Dodge & Karam, Liu ve ark., Xu ve ark., ImageNet-C kaynağı | 1000 sınıf; 1.281.167 eğitim / 50.000 doğrulama / 100.000 test | Giriş ve kullanım koşulları; Kaggle'da da var | [image-net.org](https://www.image-net.org/download.php); [Kaggle](https://www.kaggle.com/c/imagenet-object-localization-challenge) |
| ImageNet-C | Hendrycks & Dietterich | 15+4 bozulma × 5 şiddet; JPEG kalite 85 | **CC BY 4.0** | [Zenodo 2235448](https://zenodo.org/records/2235448); [kod](https://github.com/hendrycks/robustness) |
| Tiny ImageNet-200 | **Sizin çalışmanız** | 200 sınıf, 64×64; 100.000 / 10.000 / 10.000; test etiketleri yayımlanmamış | Lisans dosyası yok | [cs231n zip](http://cs231n.stanford.edu/tiny-imagenet-200.zip); [Le & Yang 2015](http://cs231n.stanford.edu/reports/2015/pdfs/yle_project.pdf) |
| Tiny-ImageNet-C | Hendrycks & Dietterich | Bozulma×şiddet başına 10.000 görüntü (sınıf başına 50) | **CC BY 4.0** | [Zenodo 2536630](https://zenodo.org/records/2536630) |
| CIFAR-10 / CIFAR-100 | Nazaré ve ark., Xu ve ark. (CIFAR-10) | 60.000 adet 32×32; 50k/10k | Serbest | [Toronto](https://www.cs.toronto.edu/~kriz/cifar.html) |
| CIFAR-10-C / CIFAR-100-C | Hendrycks & Dietterich | Test kümesi üzerinde, kayıpsız .npy | **CC BY 4.0** | [Zenodo 2535967](https://zenodo.org/records/2535967); [Zenodo 3555552](https://zenodo.org/records/3555552) |
| MNIST / MNIST-C | Nazaré ve ark., Xu ve ark. / Mu & Gilmer | 28×28 gri; MNIST-C dürtü gürültüsü içeriyor | Serbest / **CC BY 4.0** | [MNIST](http://yann.lecun.com/exdb/mnist/); [Zenodo 3239543](https://zenodo.org/records/3239543) |
| SVHN | Nazaré ve ark. | — | — | **Notlarda doğrulanmış bağlantı yok** |
| BSD68 / CBSD68 | SeConvNet (klasik filtrelerle karşılaştırma dâhil); DnCNN/FFDNet | 68 görüntü, 481×321 / 321×481; CBSD68 renkli | BSDS koşulları (ticari olmayan) | [cszn/DnCNN testsets](https://github.com/cszn/DnCNN/tree/master/testsets); [cszn/FFDNet CBSD68](https://github.com/cszn/FFDNet/tree/master/testsets/CBSD68) |
| BSDS300 / BSDS500 | ARmF (200 RGB Berkeley), BSD68 kaynağı | 300 (200/100); 500 | Ticari olmayan araştırma | [BSDS300](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/); [BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) |
| Set12 | SJEE derlemesi (CNN'ler), DnCNN | 12 gri (7×256², 5×512²), Lena dâhil | Lisans yok | [cszn/DnCNN testsets](https://github.com/cszn/DnCNN/tree/master/testsets) |
| Kodak24 | Subbulakshmi ve ark. 2026 | 24 renkli, 768×512; FFDNet kopyası 500×500 kırpılmış | Barındırıcıya göre kısıtsız | [r0k.us](https://r0k.us/graphics/kodak/); [FFDNet kopyası](https://github.com/cszn/FFDNet/tree/master/testsets/Kodak24) |
| McMaster | — (renkli giderme ölçütü) | 18 renkli, 500×500 | Parola sayfada; lisans yok | [PolyU](https://www4.comp.polyu.edu.hk/~cslzhang/CDM_Dataset.htm) |
| TESTIMAGES | ARmF, NAMF, AFMF, IMF | 2 milyondan fazla görüntü, 8/16 bit, RGB/gri | **CC BY-NC-SA 4.0** | [testimages.org](https://testimages.org/) |
| USC-SIPI Misc | Klasik görüntülerin geleneksel kaynağı | 44 görüntü; **Lena artık dağıtılmıyor** | Yalnızca araştırma | [USC-SIPI](https://sipi.usc.edu/database/database.php?volume=misc) |
| Gonzalez & Woods "standard" | Cameraman, Lena, Peppers kaynağı | 18 TIFF; **Barbara ve Boat yok** | Lisans belirtilmemiş | [imageprocessingplace.com](https://www.imageprocessingplace.com/root_files_V3/image_databases.htm) |
| DIV2K | **Sizin çalışmanız**; Subbulakshmi ve ark. 2026 | 1000 2K görüntü, 800/100/100 | Yalnızca akademik araştırma | [ETH DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) |
| Urban100 | Subbulakshmi ve ark. 2026 | 100 kentsel görüntü | Belirtilmemiş | [SelfExSR deposu](https://github.com/jbhuang0604/SelfExSR) (README'deki Box zip bağlantısı **ölü, 404**) |

### Klasik test görselleriyle ilgili uyarılar
Kaçar & Tunga (2024) bir veri seti değil, tek tek klasik görseller kullanıyor ve kaynaklarını belirtmiyor. Bu görsellerin kökeniyle ilgili şunlara dikkat:
- **Barbara için resmî bir kaynak bulunamadı.** Ne USC-SIPI Misc'te ne de Gonzalez & Woods zip dosyasında var.
- **Klasik Cameraman'in kökeni de bulunamadı.** scikit-image'deki `data.camera()` görseli telif nedeniyle v0.18'de CC0 lisanslı başka bir fotoğrafla değiştirildi; yani artık klasik Cameraman değil ([skimage _fetchers.py](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/_fetchers.py)).
- **Islam (2025)** ise standart bir veri seti yerine bilinçli olarak 26 Pixabay fotoğrafı kullanıyor.
- **Genel bilgiden alınan künyeler:** Caltech-101/256, PASCAL VOC ve ImageNet-C-bar'ın künyeleri genel bilgiden geliyor; alınan sayfalarda görülmedi. Kullanmadan önce doğrulanmalı.
- **ImageNet-C-bar'da dürtü/tuz-biber gürültüsü yok.**

---

## 7. Çalışmanızın literatürdeki yeri

### Doldurduğunuz boşluk
Çalışmanız şunları **bir arada** yapıyor:
- renkli görüntülerde, kanal başına bağımsız ve kayıpsız tuz-biber gürültüsü altında,
- altı öğrenmesiz filtreyi,
- dört kalite ölçütüyle (PSNR, SSIM, MAE, piksel F1)
- ve önceden eğitilmiş, hiç değiştirilmemiş bir CNN'in kararı üzerinden,
- görsel bazında eşleştirilmiş istatistik testleriyle karşılaştırıyor.

İncelenen çalışmaların **hiçbiri** bu birleşimi yapmıyor:
- **Filtre literatüründe** alt görev (ör. sınıflandırma) değerlendirmesi yok.
- **Sınıflandırma literatüründe** en fazla bir klasik filtre var.
- **HDMR** yalnızca gri görüntülerde test edilmiş; **EMPR** tuz-biber gürültüsüne hiç uygulanmamış.

**En yakın çalışmalar ve sizden farkları:**
| Çalışma | Ortak nokta | Fark |
|---|---|---|
| Pei ve ark. TPAMI | Kurgu (bozulma + giderme → sınıflandırma), tuz-biber dahil | Tuz-biberde yalnızca hasar ölçülmüş (s≤0,25); tuz-biber giderme yok |
| Nazaré ve ark. 2017 | Tuz-biber + medyan + sınıflandırma | Her veri sürümü için yeniden eğitim; küçük görüntüler |
| ImageNet-C | Gürültü modeli aynı (kanal başına) | Giderme olarak yalnızca NLM; düşük yoğunluklar |
| Feature Squeezing | Medyanın temiz görüntüde bedeli | Karşıt örnekler, tuz-biber değil |
| Kaçar & Tunga 2024 | HDMRMF | Yalnızca gri görüntü |

### Gürültü yoğunluğu aralığınız da farklı
- **Sınıflandırma kıyaslamalarındaki dürtü gürültüsü `amount` değerleri** ([make_tinyimagenet_c.py](https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_tinyimagenet_c.py); [make_imagenet_c.py](https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_imagenet_c.py)):
  - ImageNet-C: 0,03–0,27
  - Tiny-ImageNet-C: 0,01–0,14
  - CIFAR-C: 0,01–0,07
- **Sizin aralığınız:** %10–90 aralığı sınıflandırma kıyaslamalarının değil, klasik filtre literatürünün aralığı.
- **Gürültü modeli aynı:** Bu kıyaslamalarda gürültü maskesi H×W×3 boyutunda üretildiği için gürültü, sizinki gibi kanal başına ([skimage noise.py](https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/util/noise.py)).
- **Önemli bir hesap:** Kanal başına gürültüde, en az bir kanalı bozulmuş piksel oranı p değil, **1−(1−p)³** olur. Örneğin p=0,27'de piksellerin yaklaşık **%61**'i etkilenir.
- **Yöntem bölümüne yazılması gerekenler:**
  - Piksel başına yoğunluk tanımlayan filtre makaleleriyle sayısal karşılaştırma yaparken bu fark açıkça belirtilmeli.
  - Piksel F1 ölçütünüzün hangi tanıma göre (kanal mı, piksel mi) hesaplandığı yazılmalı.

### Tiny-ImageNet-C bulgusu
**Önceki bir iddianın düzeltilmesi:** Daha önce "Tiny-ImageNet-C, Tiny ImageNet'in `val` bölümünden üretilmiştir" denmişti. **Bu düzeltilmeli.**

**Kanıtlar:**
- **Üretim betiği:** Betik `./imagenet_val_bbox_crop/` klasörünü okuyor. Bu klasör, ImageNet *doğrulama* görüntülerinin nesne kutularına göre kırpılmış ve 64×64'e küçültülmüş hâllerini içeriyor ([make_tinyimagenet_c.py](https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_tinyimagenet_c.py)).
- **Dosya düzeni:** Yayımlanan dosyalar **sınıf klasörlerine ayrılmış**: `Tiny-ImageNet-C/<bozulma>/<şiddet>/<wnid>/test_<N>.JPEG` ([Zenodo 2536630](https://zenodo.org/records/2536630)).
- **Eşleştirme deneyi:** Japon balığı sınıfının (n01443537) 50 görseli, en iyi eşleşen Tiny ImageNet görseliyle karşılaştırıldı:
  - **`test` bölümüyle** benzerlik (normalleştirilmiş korelasyon) **0,73–0,99** arasında; medyan ≈0,94.
  - **`val` bölümüyle** benzerlik 0,29–0,89 arasında kaldı ve en iyi eşleşme her seferinde **farklı bir sınıftandı.**
  - Gözle karşılaştırmada da aynı fotoğraflar görüldü.
- **Dosya numaraları eşleşmiyor:** Örneğin Tiny-ImageNet-C'deki test_6061, Tiny ImageNet'teki test_7752'ye karşılık geliyor.

**Sınırlar:** Bu sonuç **yalnızca bir sınıf, 50 görsel ve bir bozulma türü için** doğrulandı. 10.000 görselin hepsinin birebir eşleştiği kontrol edilmedi. Hendrycks'ten kaynak bölümü açıklayan yazılı bir ifade de bulunamadı.

**Doğruysa çalışmanıza üç etkisi var:**
1. **Gerçek etiketlere ulaşılabilir.**
   - **Nasıl:** Tiny-ImageNet-C'de hafif bir bozulmanın 1. şiddetteki görselleri, sizin 1000 test görselinizle görsel benzerliği üzerinden eşleştirilirse, bulunduğu sınıf klasörünün adı (wnid) gerçek etiket olarak kullanılabilir.
   - **Kazanç:** "Temiz görüntüdeki tahminle uyum" ölçütünün yanında **gerçek top-1 doğruluğu** da raporlayabilirsiniz.
   - **Dikkat edilecekler:**
     - Eşleştirme dosya adıyla değil, görsel benzerliğiyle yapılmalı.
     - JPEG-85 sıkıştırması ve bozulma nedeniyle benzerlik 0,73'e kadar düşebiliyor.
     - Her eşleşmenin tekil olduğu kontrol edilmeli.
2. **Veri sızıntısı beklenmez.**
   - Kaynak görseller ImageNet *doğrulama* kırpımları olduğuna göre, ImageNet *eğitim* setiyle eğitilmiş ResNet-18 için eğitim-test sızıntısı beklenmez.
   - Tiny ImageNet'in 200 wnid'i ImageNet sınıf kimlikleri olduğundan, ResNet-18'in 1000 sınıflı çıktısını 200 sınıfa eşlemek de mümkün olmalı.
   - Bu nokta bir çıkarım; ayrıca doğrulanmalı.
3. **Tiny-ImageNet-C'nin hazır gürültülü görsellerini filtrelerinize girdi olarak vermeyin.**
   - Bu görseller JPEG kalite 85 ile kaydedilmiş, yani gürültülü pikseller artık tam 0/255 değil.
   - HDMRMF, MDBUTMF ve DAMF gibi tam değer tespitine dayanan filtreler bu görsellerde gürültüyü zayıf tespit eder.
   - Tiny-ImageNet-C'yi **yalnızca etiket kaynağı** olarak kullanın; gürültüyü kendi `imnoise` hattınızla kayıpsız üretmeye devam edin.

### Ek veri seti önerileri
- **Caltech-256 (CC BY 4.0):** Pei ve ark. ile Lin ile doğrudan karşılaştırma imkânı verir. Ancak:
  - Pei'nin tuz-biber protokolü artık biliniyor (s=0,05–0,25, sınıf başına 60 eğitim görüntüsü, ince ayarlı sınıflandırıcı). Ortak düzey yalnızca s=0,1 ve Pei tuz-biberde yalnızca hasar ölçüyor.
  - 257 sınıf için ResNet-18'e ince ayar gerekir. Bu, "olduğu gibi" protokolünüzden bir sapma; ayrı bir deney olarak sunulmalı.
- **CBSD68:** Renkli gürültü giderme literatürüyle karşılaştırılabilirlik sağlar.
  - SeConvNet bu kümede ARmF, IAWMF ve DAMRmF için ortalama PSNR veriyor ([SeConvNet](https://arxiv.org/abs/2302.05435)).
  - Ama SeConvNet'in renk gürültüsü modeli belirtilmediği için sayılar ancak yaklaşık karşılaştırılabilir.
  - cszn/FFDNet kopyasını kullandığınızı belirtmelisiniz.
- **Kodak24:** Eklenirse hangi kopyanın (768×512 tam ya da 500×500 kırpılmış) kullanıldığı mutlaka yazılmalı; iki kopyanın PSNR değerleri karşılaştırılamaz.
- **Klasik görseller:** USC-SIPI'nin artık dağıtmadığı Lena yerine lisansı temiz TESTIMAGES ya da Kodak tercih edilebilir.
- **DIV2K:** 900 görseliniz büyük olasılıkla 800 eğitim ve 100 doğrulama görselinden oluşuyor; test görüntüleri yarışma için ayrılmıştı. Bu bir çıkarım; hangi bölümlerin kullanıldığını yöntem bölümünde açıkça belirtin.

---

## 8. Sonuç

**Asıl soru değişiyor.** Bu tarama şunu gösteriyor: Önemli olan "klasik filtre gürültüyü ne kadar iyi siliyor?" sorusu değil. Asıl soru şu: **"Hangi filtre, sınıflandırıcının kararını temiz görüntüdeki karara geri döndürüyor ve bunu temiz kısımlara zarar vermeden yapabiliyor mu?"**

Literatür bu soruya iki ipucu veriyor ama cevap vermiyor:
1. PSNR ile sınıflandırma doğruluğu birbirinden ayrışabiliyor.
2. Anahtarlamasız medyan filtre, temiz görüntüde ölçülebilir bir doğruluk kaybına yol açıyor.

Bu iki ipucu birlikte şu **test edilebilir hipotezi** doğuruyor: Anahtarlamalı filtreler (MDBUTMF, DAMF, HDMRMF), düşük gürültüde, anahtarlamasız SMF'ye göre sınıflandırmada avantajlıdır. Çalışmanızdaki %10 koşulu ve eşleştirilmiş McNemar testi bunu doğrudan sınayabilir.

**EMPR tarafında bir öncelik fırsatı var.** Yazarların duyurduğu EMPR tabanlı tuz-biber filtresi henüz yayımlanmamış görünüyor. Bu çalışma, onu renkli görüntüde ve sınıflandırma görevinde değerlendiren ilk çalışma olabilir.

### Öncelikli adımlar
1. **Tiny-ImageNet-C eşleştirmesini 10.000 görselin tamamında doğrulamak (en yüksek getirili adım).**
   - Başarılı olursa çalışmanız "temiz tahminle uyum" ölçütünden gerçek etiketli doğruluğa geçer ve hakem itirazlarının önemli bir kısmı ortadan kalkar.
   - Başarısız olursa, düzeltilmiş "val değil test" bulgusuyla birlikte yöntem bölümünde dürüstçe raporlanacak bir sınırlama olur.
2. **"Yeşil" argüman için kendi ölçümünüzü yapmak.** Literatürde ölçülmüş enerji yok; tek bir donanımda ölçülmüş süre ve enerji, başka makalelerden alıntılanan süre tablolarından çok daha güçlü bir katkı olur.
3. **Pei ile doğrudan karşılaştırmayı makaleye koymak.** Pei TPAMI tam metni okundu ve "en yakın çalışma" iddiası kesinleşti (kalan küçük belirsizlikler: tuz-biberin kanal başına eklenip eklenmediği ve basılı künye). Pei'nin Tablo 4–5'teki PSNR/SSIM–doğruluk sıra korelasyonu analizini kendi sonuçlarınız için raporlamak, iki çalışma arasında doğrudan ve dikkat çekici bir karşılaştırma sağlar.
