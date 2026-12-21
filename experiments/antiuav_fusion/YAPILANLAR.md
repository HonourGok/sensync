# Görünür + Termal Kamera Füzyonu ile Dron Tespiti — Yapılanlar

TUSAŞ sensör füzyonu projesi kapsamında 20–21 Aralık 2026 tarihlerinde yapılan çalışmanın özeti. Kod bu klasörde
(`experiments/antiuav_fusion/`) ve `sensync/sensync/align/image_map.py` içinde. Ayrıntılı tablolar: `RESULTS_v1.md`,
`RESULTS_v2.md`.

## 1. Amaç

Görünür (RGB) ve termal (IR) kameradan gelen görüntüleri birleştirerek hava hedeflerini (dron) tespit eden bir sistem
kurmak ve füzyonun tek sensöre göre ne kazandırdığını sızıntısız, gerçekçi bir testle ölçmek.

## 2. Veri setine nasıl karar verdik

| Veri seti | Sensörler | Durum |
|---|---|---|
| Halmstad (Svanström vd. 2021) | RGB + IR, 4 sınıf (dron, kuş, uçak, helikopter) | **Bırakıldı.** IR ve RGB videoları aynı anı göstermiyor (eşli değil) → füzyon yapılamıyor. Tek sensörlü sınıflandırmada sahne ayrık testte IR makro-F1 0,61, RGB 0,43; rastgele bölmedeki %90+ başarının çoğu sahne ezberi çıktı. |
| MMAUD | Kamera + radar + lidar | **Park edildi.** Dron tipi sınıflandırması oturum sızıntısı nedeniyle geçersiz. |
| **Anti-UAV RGB-T** (Jiang vd. 2021) | **RGB + IR, gerçekten eşli** | **Seçildi.** 318 eşli video, iki kameranın ayrı kutu etiketleri, gündüz ve akşam kayıtları. |

Anti-UAV RGB-T ayrıntıları:
- RGB 1920×1080, IR 640×512, 20 fps; her dizide iki kamera aynı sayıda kare.
- Hugging Face aynası `CornBac0n/Anti-UAV-RGBT` (lisans CC BY-NC 4.0).
- Diziler 37 uzun kayıttan kesilmiş. Resmi **test** (10 kayıt, 91 dizi) eğitimle hiçbir kaydı paylaşmıyor → temiz.
  Resmi **val** eğitimle aynı kayıtları paylaşıyor → kullanmadık; doğrulama için 5 kaydı (26 dizi) ayırdık.
- Test: 73 gündüz, 18 akşam dizisi; öznitelikler TC (termal geçiş, IR'nin zorlandığı durum), LI (düşük ışık) vb.

## 3. Geometrik hizalama — sensync'e eklenen modül

İki kamera farklı lens, çözünürlük ve zoom'a sahip; pikselleri doğrudan örtüşmüyor. Füzyondan önce RGB görüntüsünü IR
görüntüsünün üzerine doğru taşımak gerekiyor. Bunun için `sensync/sensync/align/image_map.py` yazıldı:

- **`fit_image_map`**: RGB→IR dönüşümü (benzerlik, afin, homografi veya 2. derece polinom), RANSAC ile aykırı
  değerlere dayanıklı.
- **`select_image_map`**: dönüşüm türünü eğitim hatasına göre değil, zaman bloklu çapraz doğrulamayla seçer.
- **`OffsetTracker`**: zamanla değişen kaymayı izler; nedensel (yalnız geçmiş kareler, canlı kullanılabilir) veya
  ortalanmış (çevrimdışı) çalışır, yanlış tespitleri kapıyla eler.
- **`self_calibrate`**: **etiket kullanmadan** kalibrasyon — her kameranın kendi dron tespitlerinden eşleşme kurar.
  Hedef hareket etmiyorsa ölçeği tahmin etmeyi reddeder (uydurmaz).
- **`transfer_metrics`**: hizalamayı merkez hatası ve aktarılan kutunun IoU'su ile puanlar.
- 18 birim testi (`sensync/tests/test_image_map.py`), hepsi geçiyor.

### Hizalama doğrulaması (318 dizi, her ölçüm ayrılmış veride; `sensync/bench/antiuav_geom.py`)

| Yöntem | Merkez hatası (IR piksel, test) | Aktarılan kutu IoU≥0,5 |
|---|---|---|
| Düz yeniden boyutlandırma | 45,9 | %0,9 |
| Kayıt başına sabit kalibrasyon (etiketle) | 10,6 | %41,5 |
| Etiketsiz öz-kalibrasyon (benzetimli tespitler) | 6,4 | %57,5 |
| + nedensel kayma izleme | 4,0 | %62,5 |
| **Gerçek dedektörlerle etiketsiz (Kaggle, test)** | **5,3** | **%58,9** |
| Üst sınır (iki etiket seti kutuyu farklı çiziyor) | 0 | %83,6 |

Hizalamadan öğrendiklerimiz:
- Düz yeniden boyutlandırma kullanılamaz; hizalama olmadan füzyon imkânsız.
- Zoom kayıttan kayda değişiyor (ölçek 0,35–0,65) → tek sabit dönüşüm yetmiyor.
- Hatanın çoğu, kamera hızlı döndüğünde iki kamera arasındaki ~1 karelik zaman farkından geliyor; sabit bir zaman
  ofseti bunu açıklamıyor.
- Görüntü tabanlı eşleme (kenar haritası faz korelasyonu) başarısız: gökyüzü ağırlıklı karelerde hata 8 → 141 piksel.
  Bu yüzden etiketsiz yöntem hedefin kendisine dayanıyor.

## 4. Model ve eğitim

- Omurga: ImageNet ön eğitimli **ResNet-18**; başlık: CenterNet tarzı (ısı haritası + kutu boyutu + alt piksel kayması).
- Tüm füzyon modelleri IR ızgarasında (640×512) çalışır; RGB sensync dönüşümüyle oraya taşınır.
- Eğitimde hizalama etiketlerden; **testte hizalama etiketsiz** (eğitilmiş IR ve RGB dedektörlerinin çıktılarıyla
  öz-kalibrasyon). Test kayıtları eğitimde hiç görülmedi.
- Füzyon eğitiminde ±6 piksel rastgele RGB kayması ve %15 olasılıkla bir sensörü karartma (sensör kaybına dayanıklılık).
- Eğitim Kaggle'da (2× T4 GPU), iki model paralel, model başına zaman bütçesi.

| Tur | Modeller |
|---|---|
| 1 | Yalnız IR, yalnız RGB, RGB'nin IR ızgarasına taşınmışı, erken füzyon (4 kanal), orta füzyon (iki akış, kapılı özellik birleştirme), geç füzyon (tespitleri birleştirme) |
| 2 | Orta füzyon + RGB'nin kendi etiketiyle yardımcı hedef; komşu kare (t ve t−1); ikisi birden; IR + komşu kare |

## 5. Sonuçlar

Test: resmi test bölmesi, 28.511 kare, IR etiketleri. AP50 = tespit doğruluğu (1 en iyi). Parantez içi: etiketle
yapılan ideal hizalama.

| Model | AP50 | Doğru tespit (top-1) | Boş karede yanlış alarm | Gündüz | Akşam | TC |
|---|---|---|---|---|---|---|
| Yalnız IR | 0,896 | 0,878 | %12,9 | 0,878 | 0,971 | 0,854 |
| Geç füzyon | 0,853 | 0,837 | %36,6 | 0,825 | 0,968 | 0,813 |
| Erken füzyon | 0,898 (0,906) | 0,876 | %9,9 | 0,883 | 0,957 | 0,858 |
| Orta füzyon | 0,906 (0,912) | 0,890 | %12,4 | 0,892 | 0,964 | 0,869 |
| **Orta füzyon + RGB kendi etiketi** | **0,909 (0,918)** | **0,895** | %13,4 | **0,895** | 0,967 | **0,874** |
| Orta füzyon + komşu kare | 0,904 (0,912) | 0,879 | %11,1 | 0,888 | 0,969 | 0,866 |
| İkisi birden | 0,905 (0,918) | 0,886 | %11,1 | 0,890 | 0,968 | 0,871 |
| IR + komşu kare | 0,889 | 0,851 | %9,9 | 0,872 | 0,961 | 0,844 |

Dayanıklılık (RGB'ye yapay kayma eklenince AP50 düşüşü, 20 piksel): erken füzyon −2,3; orta füzyon −0,9;
orta füzyon + RGB etiketi −1,3; ikisi birden −1,8.

Modelin iki kameraya verdiği ağırlık (orta füzyon + RGB etiketi, kapı ağırlıkları): orta seviye özelliklerde
(stride 16) ağırlığın **%82'si RGB'den**; ince konum seviyelerinde (stride 4–8) ağırlık neredeyse tamamen IR'de.

## 6. Ana bulgular

1. **Hizalama olmadan füzyon olmaz**; sensync ile etiketsiz hizalama 5,3 piksel hataya iniyor ve ideal hizalamaya göre
   yalnızca 0,6–0,9 AP50 puanı kaybettiriyor. Projenin özgün katkısı bu.
2. **En iyi model: orta füzyon + RGB'nin kendi etiketi** — yalnız IR'ye göre +1,3 AP50 (ideal hizalamayla +2,2);
   gündüz ve termalin zorlandığı TC sahnelerinde kazanç en belirgin.
3. **RGB "ne", IR "tam nerede" sorusuna katkı veriyor** (kapı ağırlıkları).
4. **Erken füzyon ve komşu kare yanlış alarmı azaltıyor** (IR'de %12,9 → %9,9).
5. **Geç füzyon zararlı**: RGB tespitleri IR'ye taşınınca tam oturmuyor, yanlış alarm %36,6.

## 7. Sınırlamalar

- Her model bir kez eğitildi; 0,3–0,6 puanlık farkların bir kısmı rastgele dalgalanma olabilir.
- Komşu kareli modeller veri okuma iki kat yavaş olduğu için yarı sayıda epoch (3) eğitildi; kıyas tam adil değil.
- Testteki "akşam" dizileri alacakaranlıkta; RGB hâlâ görüyor, gerçek gece testi yok.
- İki kameranın etiketleri kutuları farklı çiziyor; RGB'yi IR etiketleriyle puanlamak bu yüzden yanıltıcı (yalnız RGB
  kendi etiketleriyle 0,935, ama farklı etiket seti olduğu için doğrudan kıyaslanamaz).
- Tek sınıf (dron); çok sınıflı sınıflandırma bu veri setinde yok.

## 8. Sonraki adımlar

1. Füzyon modelinin kendi tespitleriyle öz-kalibrasyonu yinelemek (etiketsiz ↔ ideal hizalama arasındaki 0,9 puan).
2. En iyi modeli birkaç farklı başlangıçla tekrar eğitip farkların anlamlılığını göstermek.
3. Komşu kare modellerini eşit epoch ile eğitmek.
4. Çok sınıflı sınıflandırma için Halmstad IR sınıflandırıcısını füzyon tespitlerine uygulamak.

## 9. Yeniden üretme

Kaggle notebook (GPU T4 ×2, Internet açık), tek hücre:

```bash
%%bash
pip install -q huggingface_hub timm
git clone -q -b antiuav-fusion https://github.com/HonourGok/sensync /kaggle/temp/sensync
cd /kaggle/temp/sensync/experiments/antiuav_fusion
WORKERS=4 bash run_all.sh /kaggle/temp/full /kaggle/working/results          # 1. tur, ~4 saat
# 2. tur: 1. turun çıktısını Input olarak ekleyip
V1=$(dirname $(find /kaggle/input -name align_selfcal.json | head -1))
WORKERS=4 bash run_v2.sh /kaggle/temp/full /kaggle/working/results_v2 $V1     # ~6 saat
```

Yerelde küçük deneme: `bash run_all.sh WORK RESULTS smoke`.

| Dosya | Görev |
|---|---|
| `common.py` | Yollar, etiket okuma, bölmeler (doğrulama kayıtları), gündüz/akşam |
| `prepare.py` | Kare çıkarma (`--temporal` ile t−1), etiketlerden eğitim hizalaması |
| `data.py` | Veri yükleyici: RGB'yi IR ızgarasına taşıma, artırmalar, CenterNet hedefleri, yardımcı RGB hedefi |
| `model.py` | ResNet-18 + CenterNet; erken ve orta (kapılı) füzyon; kayıp ve çözümleme |
| `train.py` | Eğitim, zaman bütçesi, doğrulama AP50 ile en iyi model seçimi |
| `infer.py` | 1. tur testi: etiketsiz öz-kalibrasyon, geç füzyon, oracle karşılaştırma, kayma dayanıklılığı |
| `infer_v2.py` | 2. tur testi + kapı ağırlıkları |
| `evaluate.py` | AP50/AP25, top-1 recall, yanlış alarm, alt kümeler |
| `run_all.sh`, `run_v2.sh` | Uçtan uca çalıştırma (iki GPU'da paralel eğitim) |

Eğitilmiş ağırlıklar Kaggle çıktılarında: `notebook68647c255e` (1. tur: ir, rgb, rgbw, early, mid) ve
`notebooka5b1f292c8` (2. tur: ir_t, mid_aux, mid_t, mid_aux_t).

## Kaynaklar

- Jiang vd., *Anti-UAV: A Large Multi-Modal Benchmark for UAV Tracking*, arXiv:2101.08466.
- Svanström vd., *Real-Time Drone Detection and Tracking With Visible, Thermal and Acoustic Sensors*, arXiv:2007.07396;
  *A dataset for multi-sensor drone detection*, arXiv:2111.01888.
- Svanström vd., *Drone Detection and Tracking in Real-Time by Fusion of Different Sensing Modalities*, arXiv:2207.01927.
