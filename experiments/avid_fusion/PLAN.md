# Arızaya dayanıklı, çok sensörlü tespit ve sınıflandırma: plan (2026-12-29, eğitimden önce)

**Soru:** Sensörlerden biri bozulsa ya da hiç olmasa bile sistem hava hedefini bulup türünü söyleyebilir mi, emin olmadığında bunu
önceden verilmiş bir hata sınırıyla bildirebilir mi?

## Veri kontrolü: AVID (`Dharini24/AVID`, arXiv 2610.40949)
- 115 video, 32.040 termal + görünür çift, dron / kuş. Her 12. kareden örnek alındı.
- **Çiftler eşzamanlı görünüyor:** hedefin iki görüntüdeki yer farkı ölçülebilen 101 videoda tipik (ortanca) 1,1 piksel (`check_pairs.py`).
  Termalin gerçek çekim olduğu kaynağın beyanı; bağımsız olarak kanıtlanmadı.
- **Resmi bölme sınıflandırma için güvenilir değil** (`shortcut_test.py`, `shortcut_control.py`): dron ve kuş videoları çoğunlukla farklı
  yerlerde çekilmiş. Hedef hiç gösterilmeden, yalnız görüntünün hedef içermeyen alt şeridiyle eğitilen basit sınıflandırıcı resmi
  doğrulamada AUC 1,000 alıyor (12 video, 3'ü kuş). Yani yüksek skor, modelin hedefi tanıdığını göstermez.

| Girdi (ResNet-18 özellikleri + lojistik regresyon) | Resmi doğrulama, dengeli doğruluk | Çekim yerine göre ayrık, dengeli doğruluk |
|---|---|---|
| Yalnız zemin şeridi, görünür (hedef yok) | 1,000 | 0,467 |
| Yalnız zemin şeridi, termal (hedef yok) | 1,000 | 0,558 |
| Hedef kırpması, görünür | 0,854 | 0,748 |
| Hedef kırpması, termal | 0,824 | 0,685 |
| Hedef kırpması, iki kamera | 0,911 | 0,712 |

İlk taban sonuçtur. 12 çekim yeri otomatik eşlemeden başlanıp gözle ayrıldı (`scenes.py`): 4 grup, hiçbir yer iki grupta değil.
Hedefi silinmiş termal görüntünün tamamıyla ayrık testte hâlâ 0,772 alınıyor; yani yer ayrımı kestirmeyi azaltıyor ama tümüyle bitirmiyor
(ışık, mevsim, silme izi olabilir). Bu yüzden eğitimde hedefler başka sahnelere taşınıyor (`data.py`, transplant).

## Yapılacaklar
1. **Kestirmesiz test:** sahneye göre ayrık bölme; arka plan kontrolü her modelle birlikte raporlanır.
2. **Tek model, herhangi bir sensör kümesi:** her sensör kendi kodlayıcısından belirteç (token) üretir, eksik ya da bozuk sensör maskelenir ve
   ağırlığı öğrenilir. Çıktı: kutu + dron / kuş. Zaman bilgisi (ardışık kareler) eklenir, çünkü kuş ve dron hareketi farklıdır.
3. **Garantili karar:** çıktı "dron", "kuş" ya da "emin değilim". Hata sınırı uyumlu (conformal) kalibrasyonla sensör durumuna göre ayrı ayarlanır.
   Yakın iş: Conformal Fusion Under Missing Modalities (arXiv 2608.07183) yalnız eksik sensörü ve yalnız sınıflandırmayı ele alıyor;
   bozuk sensör ve nesne tespiti açık.
4. **Üçüncü ve dördüncü sensör:** MMAUD (kamera, radar, lidar, ses) üzerinde aynı model. Burada yalnız tespit ve takip; dron tipi
   sınıflandırması çekim sızıntısı nedeniyle geçersiz.
5. Karşılaştırma: tek sensör, basit birleştirme, ortalama alma, kanıta dayalı (evidential) füzyon, önceki `RobustFusion`.

## İlk deney (eğitimden önce sabitlendi)
5 model x 4 yer grubu, 1 tohum, model başına 12 dk: `any` (önerilen), `concat` (düz birleştirme, aynı veri ve arızalarla), `rgb`, `ir`,
`any_notransplant` (sahne taşıma olmadan). Ölçüt `joint`: kutu hedefte ve sınıf doğru; önce video, sonra sınıf ortalaması. `evaluate.py` değişmez.
Hata sınırı 0,10 = "karar verdi ve yanıldı" oranı (video başına ortalama, uyumlu risk kontrolü); eşik diğer grupların videolarından.
Bu eşik kalibrasyonunda diğer grupların modelleri kullanılır, bu yüzden garanti yaklaşıktır. `gain`, `black`, `noise`, `blur`, `freeze`
eğitimde görülür; `stripe`, `fog`, `salt` görülmez.

**Ek (2026-12-29, sonuç görülmeden):** GPU sırası ilerlemediği için eğitim Kaggle CPU'suna alındı. Model başına 95 dk (yaklaşık 960 adım, 32'lik
grup), hedef çevresinden 160 piksellik kırpılmış parçalarla; test tam karede, her 4. karede. Beş model de aynı süre ve ayarla eğitilir.
Modeller, süre dolarsa en önemlileri tamamlansın diye any, concat, rgb, ir, any_notransplant sırasında çalışır. Ölçüt ve başarı koşulları aynıdır.

**Ek (2026-12-29, 22:05):** Sıradaki GPU sürümü beklenmedik biçimde bitti: yukarıda sabitlenen ilk deney (12 dk, tam kare, 20/20 model). Asıl sonuç
budur. CPU'daki kırpılmış eğitim, sonucu görülmeden, ikinci ve ayrı bir doğrulama sayılmıştır; ikisi de raporlanır, iyi olan seçilmez.

**Ek (2026-12-29, 22:20), GPU sonucu görüldükten sonra:** Termal bozulunca füzyon, yalnız RGB ile eğitilen modelin altında kaldı (0,671 / 0,743). Fikir:
modelin kendi sağlık tahmini tek kamerayı sağlam buluyorsa kararı o kameranın tek başına eğitilmiş modeline bırakmak (`switch.py`). GPU verisinde bu
keşiftir; sınanması, henüz sonucu görülmemiş CPU eğitimiyle yapılacaktır.

**CPU eğitimi için sabitlenen sınama (2026-12-29, 22:45, sonucu görülmeden):** Yöntem `sw_top`. (S1) Termal bozukken `sw_top` - `any` > 0 ve %95 aralığı
sıfırın üstünde. (S2) 18 arızanın ortalamasında `sw_top` >= `concat`. (S3) Sağlam durumda `sw_top` - `any` >= 0. GPU keşfinde üçü de tutmuştu
(+0,054/+0,061; +0,016; +0,019).

**Sınama sonucu (2026-12-30):** S1 tutmadı: termal bozukken `sw_top` - `any` = +0,039, %95 aralığı -0,001 ile +0,071 (yön aynı, sınır sıfıra değiyor).
S2 tutmadı: 18 arızada `sw_top` 0,702, `concat` 0,710. S3 tuttu: +0,020 (+0,004 ile +0,039). Bu yüzden önerilen yöntem, arızalarla eğitilen düz birleştirmedir.

## Başarı koşulları
- Sahneye göre ayrık testte iki sensör, en iyi tek sensörden iyi (%95 güven aralığı sıfırın üstünde).
- Bir sensör bozulunca, kalan tek sensörün düzeyinin altına düşmez.
- Verilen hata sınırı, eğitimde görülmeyen arızalarda da tutar. Tutmazsa olduğu gibi yazılır.

## Riskler
- Bağımsız sahne az (12 çekim yeri; dronlar için 5); güven aralıkları geniş olur ve garanti ancak sahneler benzer oldukça geçerlidir.
- AVID'de iki sınıf var. MMAUD yaklaşık 373 GB; yalnız gereken bölümler indirilecek.
- Eğitim Kaggle GPU ister.
