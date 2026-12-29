# Test planı (eğitimden önce sabitlendi: 2026-12-23)

Bu dosya öğrenen model eğitilmeden ve test edilmeden önce yazıldı. Sonuçlar görüldükten sonra değişiklik olursa "Sapmalar" bölümüne yazılır.

**Soru:** Bozulmayı öğrenen füzyon, "en yüksek skoru seç" kuralını geçiyor mu ve sağlam durumda düz füzyondan geri kalmıyor mu?

**Veri:** Eğitim: eğitim kayıtları. Eşik, kalibrasyon ve model seçimi: 5 ayrık doğrulama kaydı. Test: resmi test, 91 dizi, her 18. kare.
Önceki prototipte bakılan 10 dizi ayrıca raporlanır; **ana sonuç diğer 81 dizidendir** (aynı 10 kayıttan geldikleri için tam bağımsız değildir).

**Eğitimde görülen bozulma aileleri:** karartma, gürültü, Gauss bulanıklığı, donma, pozlama, blok kaybı, kamera kayması (rastgele şiddet).
**Eğitimde hiç görülmeyenler:** `ir_lowcontrast`, `ir_stripe`, `rgb_fog`, `rgb_motion`.

**Karşılaştırılanlar**
1. `ir`, `rgb`, `mid_aux` (mevcut modeller)
2. `max_score` (basit kural) ve `health_gate` (önceki prototip)
3. `augment`: mid_aux + aynı bozulma verisi, yeni modül yok
4. `reliability`: 3 + öğrenilen sensör güvenilirliği
5. `full`: 4 + öğrenilen yerel hizalama

`augment` ve `full` 3 tohumla, `reliability` 1 tohumla eğitilir.

**Çalışma eşiği:** her yöntem için ayrı, doğrulamada (sağlam + eğitim aileleri) (bulunan - yanlış kutu) farkını en büyük yapan eşik.
İlk taslakta "yanlış en çok %2" yazıyordu. Tam eğitimden önce, 90 adımlık yazılım denemesinde görüldü ki donan sensörü tanıyamayan basit
yöntemler bu sınırla neredeyse hiç kutu vermiyor ve haksız yere kötü görünüyor; karşılaştırma adil olsun diye değiştirildi.

**Ölçütler (hepsi 10 IR pikseli tolerans)**
- `ir_frame`: hedefin yeri TERMAL görüntü koordinatında doğru.
- `located`: hedefin yeri termal ya da görünür görüntüde doğru (tek kamera ölüyken anlamlı).

**Başarı koşulları**
- H1: sağlam durumda `full`, `ir_frame` ölçütünde `mid_aux`'tan en çok 0,01 düşük.
- H2: bozulmaların ortalamasında `full`, `located` ölçütünde `max_score`'dan yüksek (%95 GA sıfırın üstünde).
- H2b: aynı ortalamada `full`'ün yanlış kutu oranı `max_score`'unkinden yüksek değil. H2 ancak H2b ile birlikte geçerli sayılır.
- H3: bozulmaların ortalamasında `full`, `ir_frame` ölçütünde `max_score`'dan yüksek (%95 GA sıfırın üstünde).
- H4 (katkı bileşenden mi, veriden mi): `full`, `augment`'ten yüksek (`ir_frame`, bozulma ortalaması).

Güven aralığı: 10 kayıt üzerinden eşli bootstrap; tohumlar önce ortalanır. Tutmayan koşul olduğu gibi yazılır.

`mid_aux` yayımlanan hizalamasını (sağlam termalden gelen kare ofsetleri dahil) kullanır; bu onun lehinedir. Öğrenen modeller yalnız sabit
haritayı kullanır.

## Sapmalar
- Eğitimden önce, hiçbir sonuç görülmeden: model başına süre 70 dakikadan 35 dakikaya indirildi (haftalık Kaggle GPU kotası, kullanıcının kararı, 2026-12-23).
- Eğitim çalıştırması süre sınırında kesildi: 7 model de eğitildi, test durumlarının 7/13'ü tamamlandı. Kalan 6 durum aynı ağırlık ve kodla ayrı çalıştırılıyor
  (`make_test_notebook.py`). İlk plan dördünü CPU'da çalıştırmaktı; CPU çok yavaş kaldığı için altısı da diğerleri gibi GPU'da tamamlandı. Karar kuralı, eşikler ve test dizileri değişmedi.
- Kısa yazılım denemesinin (5 adımlık, eğitilmemiş modeller, her 20. kare) tablosu 2026-12-24'te görüldü; orada `max_score` ve `health_gate` test dizilerinde de vardı.
- `explore.py` ve `results/OZET.md` içindeki "keşif" bölümü bu planda yoktu; sonuçlar görüldükten sonra yapıldı.
