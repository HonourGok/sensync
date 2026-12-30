# Dört sensörle 3B dron takibi: deney planı

Yazıldı: 29 Aralık 2026, füzyon kodu çalıştırılmadan önce. Sonuca göre değiştirilmez; sonradan yapılan ekler ayrı başlıkta tarihle yazılır.

## Soru
Sensörlerin her biri gökyüzünün başka bir bölümünü görüyor: Livox Avia yukarı bakıyor, radar alçağı görüyor, kamera öne bakıyor, Mid-360 çevreyi
tarıyor. Tek bir takipçi (a) bunları birleştirince dronu ne kadar daha uzun süre ve daha doğru izler, (b) bir sensör sessizce bozulunca
bunu dışarıdan bilgi almadan fark edip onarabilir mi, (c) verdiği "dron şu yarıçapın içinde" sözü tutuyor mu?

## Veri
MMAUD V1, beş uçuş (Avata, M300, Mavic2, Mavic3, Pham4). Yer gerçeği: Leica lazer takip cihazı.
Her uçuş için konum dönüşümleri, saat farkları, öğrenilen güven modeli ve hata sınırı DİĞER DÖRT uçuştan alınır.
Kamera ölçümü depodaki eski görüntü takibidir (`mmaud_v1/track_*.csv`, `img_u/img_v`); algılayıcısı uçuş dışarıda bırakılarak eğitilmişti,
ama saat farkı kendi uçuşunun kalibrasyonundan geliyor (bilinen küçük iyimserlik).

## Yöntemler
1. Tek sensör (dördü ayrı ayrı; kamera tek başına uzaklık vermediği için 3B'de yalnız eklenti).
2. Sade füzyon: sabit gürültülü genişletilmiş Kalman süzgeci, en yakın aday, sabit kapı.
3. + öğrenilen güven: her adaya "dron mu" olasılığı ve hata büyüklüğü veren küçük model; olasılıksal veri ilişkilendirme.
4. + öz denetim: her sensör, diğerlerinin kestirimiyle karşılaştırılır; sürekli çelişen sensör ayrılır, saat kayması ya da konum kayması
   ise düzeltilip geri alınır.

## Arızalar (uçuşun %30'unda başlar, sonuna kadar sürer; her sensöre ayrı ayrı)
yok olma, donma (son ölçümü tekrarlama), saat +0,5 s, yerinden oynama 1,5 m, dönme 5°, sahte hedefler (tarama başına 3).

## Ölçüler (0,1 s'lik ızgarada, yer gerçeği olan her an)
- **Ana ölçü: bulunma@1m** = dronun 1 m içinde izlendiği sürenin, yer gerçeği olan TÜM süreye oranı (takip yoksa bulunmadı sayılır).
- Kapsama, medyan ve P90 hata, 3 m'den büyük hatalı takip oranı (yanlış yer bildirme).
- Hata sınırı: %90 hedefli uyumlu (conformal) yarıçap; tutma oranı ve medyan yarıçap, son 1 s'de hangi sensörlerin katkı verdiğine göre.

## Beklentiler (tutmazsa da yazılacak)
- K1: Yöntem 3, sağlam sensörlerle her uçuşta en iyi tek sensörden yüksek bulunma@1m verir.
- K2: Yöntem 3, beş uçuş ortalamasında yöntem 2'den yüksek bulunma@1m verir.
- K3: Arızalarda yöntem 4, yöntem 3'ten ortalamada en az 0,05 yüksek; sağlam durumda kaybı en çok 0,01.
- K4: Hata sınırı her uçuşta en az %85 tutar (hedef %90; dört uçuşla biçimsel garanti verilemez, deneysel sınamadır).

Ayar seçimi yalnız Avata ve Mavic2'de yapılır; M300, Mavic3, Pham4 sonuçları ayrıca verilir.

## Ek (29 Aralık 2026): ayar uçuşlarında (Avata, Mavic2) yapılan değişiklikler, diğer üç uçuş çalıştırılmadan önce
- Kamera ölçümünün gürültüsü 6'dan 25 piksele çıkarıldı (kamera girdisi zaten süzülmüş bir iz, ardışık hataları bağımlı).
- Öz denetim "diğer üçünün izi" yerine ikili karşılaştırmaya çevrildi: hangi sensör çiftinin çeliştiğine bakılır, suçluyu üçüncü sensör belirler;
  üçüncü görüş yoksa kimse ayrılmaz, sonuç "çekişmeli" diye işaretlenir. Ayrılan sensör ancak başka bir sensör onu doğrularsa geri alınır.
- Kamera için çelişki sınırı 20 piksel.
- Saat farkı seçimindeki hata düzeltildi: yalnız 0,5 m içindeki nokta SAYISINA bakıyordu, yavaş hedefte eşitlik olunca yanlış farkı seçiyordu
  (sentetik testte yakalandı). Artık yakınlığı da sayıyor. Üç uçuşun sonuçları görülmeden önce düzeltildi.
