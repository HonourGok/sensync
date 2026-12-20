# sensync

Sensör türünden bağımsız çok sensörlü kayıt hizalama, standartlaştırma ve etiket üretimi.
Durum: **uçtan uca çalışıyor; sentetik veride (111 test) ve gerçek veride (MMAUD radar, OctoSense, MM-AntiUAV) ölçüldü. Ölçümler: FINDINGS.md**

```
python -m sensync inspect manifest.yaml     # yeni verinin ilk bakışı: akışlar, hız, saat/poz durumu, uyarılar
python -m sensync run recipe.yaml           # manifest + aşamalar -> kanonik çıktı
```

## Mimari

| Katman | Yer | Sorumluluk |
|---|---|---|
| Okuyucu | `readers/` | Dosya biçimi: `npz`, `csv`, `image_folder`. Çıktı: sütun tablosu |
| Sürücü | `drivers/` | Sensör anlamı: RGB, termal, olay, radar. Ortak gösterim, ölçüm modeli, görüş hattı |
| Manifest | YAML | Hangi akış hangi okuyucu + sürücü + `kind`; bilinen/bilinmeyen kalibrasyon. Bilinmeyen anahtar = hata |
| Aşama | `align/`, `spatial.py`, `labels.py`, `resample.py`, `export.py` | `recipe.yaml` içinde ada göre çağrılır |

**Akış türleri** (`kind`): `track` (hedef izi: piksel merkezi / radar noktası), `events` (ham olay, dilimleme görünüm döndürür,
kopya yok), `frames` (diskte görüntü, `read(i)` ile tembel). **Saat modeli:** ham zaman damgaları asla yeniden yazılmaz;
her akışın `clock` (ofset + durum: unknown/reference/given/ok/weak) ve `pose` (referanstan sensöre dönüş) alanı var.
Manifestte verilen (`given`) ofset ve poz hiçbir aşama tarafından ezilmez (testli).

Yeni sensör: `@DRIVERS.register("ad")` + `ingest`/`los`; yeni biçim: `@READERS.register("ad")`; yeni aşama: `@STAGES.register("ad")`.

## Aşamalar ve ölçülen doğrulukları (hepsi sentetik veri: ölçüm düzeyinde, beyaz Gauss gürültü)

**`time_align`** — hedefin görüş hattı açısal hızıyla maskeli FFT çapraz korelasyon; her akış kendi göreli ekseninde (saat başlangıcı önemsiz).
Zorlama düzeneği (`bench/stress.py`, 8 senaryo, tolerans 33 ms), eski sürüm → yeni sürüm:

| | Eski (tohum 0–3) | Yeni (görülmemiş tohum 10–15) |
|---|---|---|
| "ok" denip yanlış çıkan | 36/96 (%38) | 1/144 (hata 36 ms, sınırda), şema yenilemesinden sonra bağımsız ikinci koşu: 0/144 |
| Hiç sonuç vermeyen | 12 | 0 |
| Doğru sonuçlardan kabul edilen | — | 64/91 (%70); ikinci koşu 68/87 (%78) |

Sabit hız, radyal yaklaşma, asılı hedef: hepsi "güvenilmez". Kamera ortanca hata 1,4 ms, radar 7–14 ms.
Güven kapısı: Fisher σ ≤ 30 ms ve blok tutarlılığı ≤ 50 ms (korelasyon tepesi ve ikinci tepe yanlışı **ayırt etmiyor**, ölçüldü).
Ortak sabit yumuşatma (2 Hz) denendi, çok kötü (ortanca 2,6 → 199 ms); GCV kaldı.

**`spatial_align`** — görüş hattı vektörlerinden dönüş (Kabsch, kırpmalı). Uzak hedef varsayımı: paralaks yok sayılır.

| Hedef görüş hattı yayılımı | Gerçek dönüş hatası (ortanca / maks) |
|---|---|
| ~10° (sert manevra) | 0,07–0,18° / 0,25° |
| ~2,7° | 0,09–0,23° / 0,32° |
| ~1° | 0,2–0,5° / 0,8° |
| ~0,4° (neredeyse hareketsiz) | 0,4–1,7° / 2,9° |

Kapı: yayılım ≥ 1° ve zamanın iki yarısında ayrı kestirilen dönüşlerin farkı ≤ 0,5°. Altında "weak", poz atanmaz.
Radarın artık hatası kendi gürültüsünü gösterir (kapıda kullanılmıyor; sadece makullük sınırı).

**`label_fill`** — seyrek GT etiketler arasını doldurma (`bench/label_fill.py`, 30 Hz RGB, hedef ~2,8×1,1 px):

| Etiket aralığı | Merkez hatası, sert manevra (ortanca / p90, kübik) |
|---|---|
| ≤ 0,5 s | 0,65 / 1,2 px (etiketin kendi gürültüsü) |
| 1 s | 0,9 / 1,7 px (doğrusal: 1,5 / 3,7) |
| **3,3 s (MM-UAV eğitim etiketi: her 100 kare)** | **7,8 / 21,6 px ≈ 3 hedef boyu: kullanılamaz** (yavaş manevrada ~2 px) |

Varsayılan: kübik, `max_gap_s=1.0` (daha uzun aralıklar etiketsiz kalır). Güven = exp(−aralık/1,5 s): **sıralayıcı bir skordur, olasılık değil.**

**`label_transfer`** — kutu merkezi görüş hattından, boyut odak uzaklığı oranıyla (RGB/IR → olay): olay kamerasında (hedef 1,4 px)
merkez hatası ortanca 0,34 px (yoğun GT) / 0,31 px (0,5 s aralıklı GT + doldurma), kapsama %99–100. Birden çok kaynak aynı anı
etiketlerse en güvenilir olan tutulur. İç parametre bilinmiyorsa (varsayım) uyarı verilir.

**`resample`, `export`** — ortak hızda (referans saatinde) yeniden örnekleme (boşluk > 0,5 s veya saati uygulanmamış akış → NaN/dışarıda);
kanonik yazıcı (kendisi geçerli bir manifest: ham zaman + ofset + poz + etiket CSV), MOT, COCO.

**`track_fill`** — etiketsiz anları yumuşatılmış izle doldurur (sabit ivmeli Kalman + RTS; süreç gürültüsü q olabilirlik ile seçilir,
aykırı ölçümler geçitlenir). Diğer sensörlerin hedef izini görüş hattı üzerinden hedef piksel düzlemine taşıyıp ölçüm olarak kullanır.
Ölçüm (`bench/track_gap.py`, 4 tohum × 60 s, zor manevra, RGB etiketi her 100 karede bir, merkez hatası px):

| yöntem | kapsama | ortanca | p90 | max | 1σ/2σ içinde (ideal 0,68/0,95) |
|---|---|---|---|---|---|
| kübik interpolasyon | %98 | 7,45 | 21,7 | 110 | – |
| iz, yalnız etiketler | %98 | 7,25 | 20,9 | 110 | 0,66 / 0,86 |
| iz, yalnız etiketler, std ≤ 3 px kapısı | %23 | 2,29 | 7,0 | 19 | 0,60 / 0,86 |
| **iz + olay kamerası (hizalaması gerçek aşamalarla)** | %100 | **0,17** | 0,32 | 0,6 | 0,59 / 0,88 |
| iz + olay + IR | %100 | 0,16 | 0,29 | 0,6 | 0,58 / 0,88 |

Sonuç: **izleyici bilgi uyduramaz.** Tek seyrek sensörle interpolasyondan farksızdır; kazanç, aralıkta başka bir sensör hedefi gerçekten
gördüğünde gelir. Sonsuz güven verme: bildirilen std biraz iyimser (2σ içinde %86–88, ideal %95), bu yüzden `max_std_px` kapısı var.
Sentetik veride tüm sensörler aynı gürültü modeliyle üretildiği için bu sayılar gerçek veride daha kötü olacaktır.

**`consensus`** — birkaç kaynağın etiketini ayrı ayrı hedef akışa taşır, anlık başına birleştirir (güven ağırlıklı merkez, medyan boyut);
adaylar `max_disagree_px`'ten fazla ayrışırsa `disputed` yazar. Tek hedefli kayıtlar içindir (iz kimlikleri sensöre özgü; sensörler arası
ilişkilendirme yok, çok izli etiketlerde reddeder). `export format: index` eğitim indeksi yazar: kayıt başına `split` (kareye göre değil
kayda göre, deterministik), `eval_ok` yalnız kaynağı `gt` olanlar için doğru (doldurulmuş/izlenmiş kutular eğitimde kullanılabilir,
başarım ölçümünde kullanılmaz).

**`fuse_tracks`** — füzyonun kendisi: her izleyen sensörün (kamera pikseli, radar açısı) hedefini referans çerçevede görüş hattına çevirir
(zaman + dönüş hizalaması gerekir), hepsini aynı Kalman/RTS yumuşatıcıyla tek bir ize birleştirir. Devir özel bir durum değil: hedef bir
sensörün görüş alanından çıkınca diğerleri izi sürdürür; geri girişte `FusedTrack.pixels_in(rec, id)` hedefin o kamerada nerede çıkacağını
belirsizliğiyle verir. `viz.write_replay` ile tekrar oynatıcı sayfası üretilir. Tek hedef içindir; çok hedefte veri ilişkilendirme gerekir
(yok), "aynı hedef mi" sorusu şimdilik "aynı iz mi" demektir. Ölçüm (`bench/handoff.py 8 1500`; olay kamerası uzun merceklidir, ±6,6°, hedefi
zamanın %73'ünde görmez; 7/8 koşuda hizalama geçti, 1 koşuda reddedildi: dar görüş alanında örtüşme az):

| durum | hata (mrad) | not |
|---|---|---|
| olay kör, başka sensör görüyor (30 101 düğüm) | ortanca 0,36 / p99 1,7 / max 2,4 | ≈ 0,5 olay pikseli |
| hiçbir sensör görmüyor (%1,1) | ortanca 11 / max 17 | bildirilen std ortalama 22: izle birlikte büyüyor |
| geri giriş (30 olay, ≥0,5 s dışarıda, ortanca 8,5 s) | tahmin–ilk ölçüm: ortanca 1,2 px / p90 2,9 / max 3,7 | iz yalnız RGB+IR'dan; ölçümün kendi gürültüsü 1 px; hedef ~8 px |

Dikkat: geri giriş sınaması çevrimdışı yumuşatıcıyla (sonraki RGB/IR örneklerini de görür); gerçek zamanlı nedensel tahmin değildir, ayrıca ölçülmedi.
İlk ölçümümde olay kameranın kendi ölçümü ize girdiği için tahmin sahte iyiydi (0,1 px bildirilen std); olay verisi hariç tutularak düzeltildi.

**`associate_tracks`** — birden çok hedef, birden çok sensör, tek kimlik kümesi; **nedensel (gerçek zamanlı)**, gelecek veriyi kullanmaz.
Ölçümler zaman sırasıyla, (sensör, zaman damgası) gruplarıyla işlenir: tüm izler tahmin edilir → grup ölçümleri onaylı izlere Macar algoritmasıyla
atanır (maliyet = Mahalanobis² + log det) → artanlar geçici izlere → artanlar yeni geçici iz açar (3 isabetle onay). Onaylı iz ölçümsüz 60 s'ye
kadar sürer (devir budur). Aynı yerde aynı hızla giden iki onaylı iz birleştirilir; az isabetli (<30) ve 2 s sessiz kalan iz budanır.
Ölçüm (`bench/multi_target.py 4`, dar olay merceği ±6,6°, yanlış alarm saniyede sensör başına 0,6 / 3,0, 4 koşu × 60 s; zaman/dönüş hizalaması
bağımsız tek hedefli kalibrasyon uçuşunda kestirilip kopyalanır; hakikat kimlikleri yalnız puanlamada):

| senaryo | onaylı iz / hedef | kimlik değişimi (2 s penceresi) | yanlış kimlikli tespit | olay kamerasına geri girişte aynı kimlik |
|---|---|---|---|---|
| 2 hedef uzak | 10 / 8 | 2 | %0,11 | 14/14 |
| 2 hedef yakın (≥6 mrad) | 8 / 8 | 0 | %0,00 | 30/30 |
| 2 hedef kesişen (min 0 mrad, zamanın %1,7'si <10 mrad) | 8 / 8 | 0 | %0,86 | 30/30 |
| 3 hedef + yoğun yanlış alarm | 13 / 12 | 1 | %1,69 | 31/32 (97%) |

Bulunup düzeltilenler (ölçerek): (1) yanlış alarmı örnek başına modellemek olay kamerasında saniyede 20 yanlış alarm üretiyordu (gerçekçi değil) →
saniye başına yapıldı; (2) budama olmadan 12 hedef için 33 onaylı iz, 38 kimlik değişimi → budamayla 18, birleştirmeyle 1 (iz sayısı 13);
(3) iki iz aynı hedefi ikiye bölüyordu (gürültü bulutunu paylaşarak) → birleştirme adımı (ham kimlik değişimi 1322 → 80).
Sınırlar: örnekler küçük (her senaryoda 4 koşu, geri giriş 14–32 olay); hedefler aynı yönde aynı hızla uçarsa (birleştirme kuralı) tek hedef sayılır;
sabit hızlı model: ölçümsüz kalan izin belirsizliği hızla büyür, saniyeler süren körlükten sonra dönen hedefin kimliği tahmindir; görünüş bilgisi yok;
radar dahil değil (hizalaması güvenilir değil); sentetik veride gürültü modeli bilinen, yoğun kümeleme (swarm) yok.

**`rosbag` okuyucusu** (ROS1 `.bag`, `pip install rosbags`): PointCloud / PointCloud2 (nokta başına ya da kare başına medyan),
PoseStamped / PointStamped / Odometry / TransformStamped (konum), özel alan yolları. Sentetik bag ile testli; gerçek MMAUD bag'i görülmedi.

## Gerçek veri: MMAUD V1 (Mavic2, Mavic3; Hugging Face `Yuan-Shenghai/MMAUD`, CC BY-NC-SA 4.0)
İndirilen: `V1/filesystem_format/{Mavic2,Mavic3}/{radar_enhance_pcl,ground_truth}` (tümü) + birkaç görüntü, ~84 MB. Okuyucu: `npy_folder`
(dosya adı = Unix saniyesi, tamsayı ns'ye tam çevrilir; `allow_pickle=False`). Gözlenenler:
* **Radar** (`radar_enhance_pcl`): her tarama bir `(N,3)` dizisi, tam 15,00 Hz, 160–630 satır; yalnız ~%15'i benzersiz (satırlar tekrarlı), menzil ortancası
  6,6 m: çoğu sabit sahne yansıması. Sütunlar `[-y,-z,x]` (veri kartı) = sağ, aşağı, ileri: `radar_4d` sürücüsünün çerçevesiyle aynı, eksen dönüşümü gerekmedi.
* **Yer gerçeği** (Leica): tek `(3,)` konum, ~4,9 Hz; konumlar 4–25 m, **hız ortanca 0,8 (Mavic3) / 0,3 (Mavic2) m/s**: veri kartındaki 30–70 m bu dizilere uymuyor.
* **Radar → hedef:** `radar_detect` (statik harita + küme) taramaların yalnız ~%19–30'unda hedef buluyor ve bu **dedektörün kaçırdığı pay değil**: drone radarın
  ~40–48° üstünde, radarın dikey görüş alanı ~+14°'de bitiyor (iki dizide de keskin sınır), yani taramaların %70–81'inde hedef görünemez. Görüş alanındayken radar hedefi hemen her
  taramada, 30–55 noktayla görüyor (Mavic2 %99, Mavic3 %82–96 ham nokta 0,5–1 m içinde). Bu yüzden `estimate_fov` / `in_fov` eklendi: görüş alanı verinin kendisinden öğrenilir
  (yüzdelikler; veri sayfasıyla doğrulanmadı), alan dışında "tespit yok" kaçırma sayılmaz. Statik harita da değişti: genel kalıcılık haritası yavaş/duran hedefi siliyordu
  (Mavic2'de tüm taramaların %7'sinde hedef noktaları haritada silinmişti), varsayılan artık zaman bloklarına göre (`static="blocks"`: voksel 10 bloğun ≥6'sında yoğunsa sahne).
  Ölçüm (`bench/radar_real.py`, dönüşüm öteki diziden alınır): Mavic2 doğru tespit 383→622 (kesinlik 0,75→0,85, görüş alanındaki taramalarda hedef bulma 0,43→0,70),
  Mavic3 646→679 (0,81→0,79; 0,64→0,67). Eşikler bu iki dizide seçildi, sayılar iyimser; görüş alanı dışında hâlâ 91–103 tespit var (kaynağı bilinmiyor: çoklu yol, FOV kenarı
  ya da kalan zaman hatası olabilir).
  **Düzeltme (sonraki inceleme):** görüş alanı dışındaki tespitler tek sabit gürültü kümesi değil, zaman içinde sürekli ve hedefi izliyor: hareket süzgeçleri hiçbirini elemedi.
  Neden bir saat kayması değil, **radar bulutunun birikmesi** (aşağıya bakın).
* **Radar↔yer gerçeği dönüşümü** (iki dizide ayrı ayrı Umeyama + sağlam eleme): dönme açısı 163,2° / 163,7°, eksen radarın ileri ekseni; diziler arası fark 1,6°, 0,34 m.
  Bir dizinin dönüşümü ötekine uygulanınca yer gerçeği anlarının %17–24'ünde 0,5 m içinde radar noktası var; zaman kaydırılmış karşılaştırmada %1 (en çok %6):
  radar hedefi gerçekten görüyor ve kalibrasyon diziler arasında tutarlı.
* **Zaman:** `time_align` iki dizide de reddetti (`weak`), `bench/slow_target.py` bunun doğru olduğunu gösteriyor (0,3 m/s'de 0/6, 0,8 m/s'de 1/6 kabul, hiç yanlış kabul yok;
  ≥2 m/s'de 6/6, hata ~16 ms). Ama hedefin radar görüş alanındaki konumu, dönüşümle birlikte ortak kestirilirse (`estimate_lag`, kayma ve sert dönüşüm aynı tespitlerden) radar damgası
  yer gerçeğinden **geç** çıkıyor: Mavic3'te +1,7 s (eğri ±0,1 s'de keskin düşüyor: +1,4…+2,0 s arası tepenin %1'i içinde), Mavic2'de +0,9 s ama eğri +0,8…+2,3 s arasında düz:
  yalnız "yaklaşık 1–2 s" denebilir. Kayma ve dönüşüm aynı veriden çıktığı için kısmen döngüsel; bu yüzden eğri de döndürülüyor ve düz eğri "gözlenemez" demektir.
  **Önceki sürümde burada "kayma zamanla değişiyor, saat modeli parçalı olmalı" yazıyordu; bu yanlıştı.** Pencere başına konum-isabeti kayması, radarın açı ölçümündeki sıkıştırmayı
  (yükseliş kazancı ~0,28, azimut 0,72–0,98) gecikme sanıyordu. Doğrusu: radar zaman damgası temiz (15,00 Hz, dt 63,6–69,4 ms, artık std 0,6–0,7 ms, sıçrama/tekrar/boşluk yok),
  ama `radar_enhance_pcl` bulutu **~3,5 s boyunca nokta biriktiriyor**: ardışık taramaların %64–66'sı içerik olarak aynı, yeni içerik ortalama ~5 Hz geliyor, bir noktanın bulutta kalma süresi en çok
  ~3,5–4,1 s. Tespit kümesinin ortanca nokta yaşı 1,9 s (Mavic2) / 1,5 s (Mavic3): tespit hedefi o kadar geriden anlatıyor. Bu yaş gecikmenin kendisi ve yer gerçeği olmadan bulunuyor:
  `detect_scans(..., return_age=True)` / `radar_detect` (`data["age_s"]`), `stamp="age_corrected"` ile `t - yaş` (yaş ~1 s ortancayla yumuşatılır, sonuç monoton kalacak şekilde kısıtlanır).
  Ölçüm (`estimate_lag`, kayma + sert dönüşüm ortak): ham damgalarda en iyi kayma +0,9 / +1,7 s, inlier 573/736 ve 547/856; yaş düzeltmesinden sonra +0,4 / +0,4 s, inlier 736/736 ve 720/856, tepe dar
  (+0,0…+0,7 / +0,2…+0,6 s). Kalan ~0,4 s tek bir sabit ofsetle tutarlı; kaynağı (yer gerçeği Leica+bag zamanı mı, radar iletimi mi) ayrılamıyor. `dedupe=True` tekrar taramaları atar.
  Yalnız radar varken mutlak ofset kestirilemez; yaş gibi akışın kendi iç ipuçları kullanılır. 5 görüntü (≈33 s arayla) ve LOS açısal hız korelasyonu bu veride kayma için işe yaramadı.
  Eski "kaydırınca ≤%6" bulgusu çok büyük kaymaları kapsıyordu; ±1 s içinde isabet artıyor.
* Veri kartı: V1'de ortak zaman referansı var, ama bazı akışlar sensör başlık zamanı, GT betikleri bag kayıt zamanı kullanıyor; radar zaman damgası ayrıca denetlenmeli.
  Doppler dışarı verilmemiş.

## Gerçek veri: başka sensörler (ayrıntı ve sayılar: `FINDINGS.md`)
* **OctoSense tekne kaydı** (RGB, IR, olay, LiDAR, IMU, GPS; HF `Voxel51/OctoSense`): IMU gyro büyüklüğü ↔ olay aktivitesi +16 ms (peak_r 0,96, sigma 3,9 ms); gerçek sinyale enjekte edilen
  ±0,37…6 s ofsetler ±3 ms'de geri bulundu. Kapı kötü kanalları (RGB/olay faz korelasyonu, peak_r 0,15–0,28) reddetti, ama IR dy kanalında çelişkili bir tepeyi kabul eder (uyarı).
  RGB damgaları bu pakette nominal (tam 100 ms ızgara, sabit başlık) → RGB eşzamanlılığı bu dosyayla ölçülemez.
* **MM-AntiUAV** (termal video, ~46 drone/kare, GT kimlikli kutular; HF `yifwang/MM-AntiUAV`): `bench/mmanti.py`. Yeni `stabilize` aşaması kamera ötelemesini çıkarıyor (GT'ye göre ortanca hata 0,00 px);
  `associate_tracks`'te yoğun sürüyü bozan bir birleştirme hatası bulunup düzeltildi (`merge_max_coast_s`). GT kutularıyla kimlik değişimi 3–24 (001: 232); gerçek dedektörle 12–442:
  darboğaz ilişkilendirme değil dedektör (geri çağırma 0,72–0,89, kesinlik 0,56–0,94). Dedektör parametreleri yalnız video 001'de seçildi.

## Gerçek veride bilinenler / bilinmeyenler
* **Hizalama bir hedef izi ister.** MM-UAV'de kutu etiketleri seyrek (100 karede bir) olduğu için o veriden zaman hizalama yapılamaz;
  izler bir dedektör/izleyiciden gelmeli. Olay akışından iz çıkarma (dedektör) henüz yok.
* Sensörler arası mesafe ≪ hedef menzili varsayımı: MMAUD'da menzil 30–70 m, paralaks denenmedi.
* Yazılmış ama gerçek biçimle denenmemiş: `events`/`frames` okuyucuları (sentetik dosyalarla testli). rosbag (ROS1) okuyucusu var (yukarıda). Yok: MCAP, HDF5, AEDAT, PCD, MM-UAV biçimi.
* Radar sürücüsü kartezyen z-ileri varsayar; kutupsal/eksen eşlemesi yok.
* Sentetik veride olmayanlar: lens bozulması, gimbal, aykırı değer, yanlış tespit, yuvarlanan perde, gerçek sensör gecikmesi.
* Kapı %100 değil (1/144 yanlış kabul). Radarda zaman hizalama kabul oranı ~%50.

## Henüz yok
Olaydan/görüntüden hedef dedektörü, çok hedefte zaman/dönüş hizalaması (şimdi tek hedefli kalibrasyon uçuşu gerekir), uzun (saniyeler) kayıp
sonrası kimlik koruma ölçümü, çok hedefli `consensus`/`track_fill`, radarın ilişkilendirmeye katılması, zamanla değişen poz (hareketli platform),
büyük dosyalar için bellek-haritalı okuma (şu an tüm diziler belleğe alınır), kapalı `SensorType` enum'unun açılması.

## Çalıştırma
```
pip install numpy scipy pyyaml pillow pytest rosbags
python -m pytest                                              # 111 test, ~3 dk
PYTHONPATH=. python bench/track_gap.py 4 100                  # iz ile doldurma vs interpolasyon (~4 dk)
PYTHONPATH=. python bench/handoff.py 8 1500                   # sensörden çıkış/giriş devri (~5 dk)
PYTHONPATH=. python bench/multi_target.py 4                   # çok hedef + kimlik (~5 dk)
PYTHONPATH=. python bench/mmanti.py /yol/mmanti_raw 001 002        # gerçek çok-hedefli termal video (~2 dk/video)
PYTHONPATH=. python bench/radar_real.py /yol/mmaud_raw          # gerçek veri: radar dedektörü, FOV, zaman kayması (~2 dk)
PYTHONPATH=. python bench/slow_target.py 6                    # yavaş hedefte zaman ofseti ne zaman ölçülür (~2 dk)
SEED0=10 PYTHONPATH=. python bench/stress.py etiket 6         # hizalama zorlama düzeneği
PYTHONPATH=. python bench/label_fill.py 10                    # etiket doldurma hatası
PYTHONPATH=. python bench/spatial_transfer.py 6               # dönüş + etiket aktarımı
```

## Saat modeli ve varsayılanlar (özet)
`ClockModel`: sabit ofset + (anlamlıysa) doğrusal drift (`drift`, `t_ref_ns`). `TimeAlignStage(estimate_drift=True, closure=False)`: drift yalnız ≥45 s kayıtta,
3σ üstünde ve ≤2000 ppm ise uygulanır; `estimate_drift=False` sabit-ofset modeline döner. `closure=True` üçlü A–B+B–C≈A–C kontrolüyle tutarsız akışı `weak` yapar (raporda da).
MOT için ölçülen ayar (yalnız video 001): `AssociateTracksStage(default_sigma_px=3, max_coast_s=1)`; varsayılanlar (σ=1, coast=60) değişmedi.
