# Sensör bozulmasına dayanıklı füzyon

Soru: iki kameradan biri bozulursa füzyon ne yapar, sistem bunu fark edip ayakta kalabilir mi?

## Yöntem
1. Üç dedektör paralel çalışır: yalnız termal (`ir`), yalnız görünür (`rgb`, kendi görüntüsünde), orta füzyon (`mid_aux`).
2. **Sağlık:** keskinlik, gürültü, kontrast ve kareler arası değişim, sağlam doğrulama karelerinin aralığıyla kıyaslanır.
   Donmuş ya da sinyalsiz sensör "ölü" sayılır; ona dayanan her dedektör kuralla dışlanır.
3. Kalan dedektörlerden skoru en yüksek olan seçilir. Güven değeri doğrulama kayıtlarında lojistik regresyonla kalibre edilir.
4. `Recalibrator`: sağlam geçmiş karelerdeki termal-görünür farkından kamera kaymasını (yalnız öteleme) düzeltir.

Bu bölümdeki ağırlıklar yeniden eğitilmedi; yeniden eğitilen model aşağıda "Öğrenen sürüm" başlığında.

## Sonuç (resmi testten 10 kayıt, kayıt başına 1 dizi, 557 kare)
Her hücre: hedefin yerini bulma oranı / yanlış kutu oranı.

| Durum | Yalnız termal | Yalnız görünür | Füzyon | En yüksek skor | Öğrenilmiş hakem | **Sağlık denetimli** | Kazanç %95 GA |
|---|---|---|---|---|---|---|---|
| Bozulma yok | 0,888 / 0,027 | 0,892 / 0,013 | 0,895 / 0,020 | 0,955 / 0,023 | 0,933 / 0,066 | 0,955 / 0,023 | [+0.01, +0.15] |
| Termal karardı | 0,000 / 0,000 | 0,893 / 0,011 | 0,018 / 0,000 | 0,893 / 0,011 | 0,872 / 0,011 | 0,893 / 0,011 | [+0.80, +0.93] |
| Termal gürültülü | 0,564 / 0,129 | 0,893 / 0,011 | 0,783 / 0,023 | 0,897 / 0,048 | 0,902 / 0,104 | 0,897 / 0,048 | [+0.05, +0.19] |
| Termal bulanık | 0,181 / 0,002 | 0,893 / 0,011 | 0,488 / 0,002 | 0,895 / 0,011 | 0,875 / 0,036 | 0,895 / 0,011 | [+0.24, +0.58] |
| Termal dondu | 0,268 / 0,637 | 0,892 / 0,013 | 0,271 / 0,632 | 0,479 / 0,508 | 0,895 / 0,031 | 0,901 / 0,020 | [+0.54, +0.71] |
| Görünür karardı | 0,888 / 0,027 | 0,000 / 0,000 | 0,888 / 0,025 | 0,895 / 0,038 | 0,906 / 0,101 | 0,888 / 0,027 | [-0.01, +0.01] |
| Görünürde sis | 0,888 / 0,027 | 0,000 / 0,000 | 0,888 / 0,014 | 0,893 / 0,034 | 0,058 / 0,941 | 0,893 / 0,034 | [+0.00, +0.01] |
| Görünür dondu | 0,888 / 0,027 | 0,271 / 0,711 | 0,886 / 0,016 | 0,805 / 0,197 | 0,904 / 0,056 | 0,904 / 0,029 | [+0.00, +0.05] |
| Görünür kamera kaydı | 0,886 / 0,029 | 0,897 / 0,014 | 0,886 / 0,020 | 0,960 / 0,016 | 0,911 / 0,077 | 0,960 / 0,016 | [+0.01, +0.19] |
| Hafif termal gürültü * | 0,763 / 0,115 | 0,893 / 0,011 | 0,801 / 0,023 | 0,911 / 0,054 | 0,904 / 0,102 | 0,911 / 0,054 | [+0.04, +0.20] |
| Hafif termal bulanıklık * | 0,736 / 0,016 | 0,893 / 0,011 | 0,826 / 0,004 | 0,917 / 0,022 | 0,892 / 0,115 | 0,917 / 0,022 | [+0.02, +0.20] |
| Termal kontrast düşük * | 0,450 / 0,005 | 0,893 / 0,011 | 0,443 / 0,000 | 0,895 / 0,013 | 0,837 / 0,151 | 0,895 / 0,013 | [+0.21, +0.68] |
| Görünür bulanık * | 0,888 / 0,027 | 0,224 / 0,005 | 0,886 / 0,014 | 0,899 / 0,036 | 0,910 / 0,081 | 0,899 / 0,036 | [+0.00, +0.03] |

\* Hiçbir uydurma adımında kullanılmadı. Diğer bozulmalarda model, o bozulma dışarıda bırakılarak uyduruldu.
Güven kalibrasyon hatası (ECE): füzyon skoru 0,385, sağlık denetimli 0,039.

**"Bulundu" ölçütü:** kutu merkezi termal görüntüde 10 piksel içinde VEYA görünür görüntüde aynı (ölçeklenmiş) tolerans içinde.
Aynı kural bütün yöntemlere uygulanır. Bu ölçüt ilk sonuçlar görüldükten sonra seçildi, çünkü ölü bir kameranın görüntüsünde konum
yargılanamıyor. Yalnız termal görüntüde ölçülünce (`found_ir_frame`) sağlam durumda sağlık denetimli 0,797, füzyon 0,884;
yani görünürden termale konum aktarımı hâlâ zayıf.

## Dürüst notlar
- Kazancın çoğu görünür dedektörü ayrı tutup en yüksek skoru seçmekten geliyor. Sağlık denetiminin kendi katkısı donmuş sensörde:
  0,479 → 0,901.
- Daha karmaşık öğrenilmiş hakem elendi: doğrulamada görmediği siste çöktü (0,000).
- Doğrulama kayıtlarında gürültülü termalde düz füzyon daha iyiydi (0,983 / 0,938).
- Bozulmalar yapay, 10 dizi az, gerçek gece yok. Kamera kayması düzeltmesi sınırlı: termal karede bulma 0,000 → 0,251.
- Üç dedektör birlikte işlemcide yaklaşık 120 ms/kare.

## Öğrenen sürüm
`learned/`: bozulmayı eğitimde gören, sensör güvenilirliğini ve yerel hizalamayı öğrenen füzyon. Kurallar testten önce
`learned/PROTOCOL.md` içinde sabitlendi. Önceden bakılmamış 81 dizide, 12 bozulmanın ortalaması:

| Yöntem | Termalde doğru yer | Herhangi bir kamerada doğru yer | Yanlış kutu |
|---|---|---|---|
| En yüksek skor kuralı | 0,712 | 0,850 | 0,104 |
| Öğrenen model | 0,799 | 0,874 | 0,048 |
| Öğrenen model + sağlık denetimi (test görüldükten sonra denendi) | 0,836 | 0,903 | 0,039 |

Beş koşuldan biri tutmadı: termaldeki kazanç yeni modüllerden değil, bozulmuş verilerle eğitimden geliyor.
Ayrıntı ve zayıf yanlar: `learned/results/OZET.md`. Demo son satırdaki birleşimi kullanır (yaklaşık 70 ms/kare, 4 çekirdekli işlemci).

## Çalıştırma
```bash
pip install -r requirements.txt
python export_ov.py WEIGHTS                       # .pt -> OpenVINO
python learned/export_ov.py full_s0.pt WEIGHTS    # öğrenen model -> OpenVINO (learned.xml)
python demo.py --prep DEMO_DATA --weights WEIGHTS # http://127.0.0.1:8080
python run_experts.py --prep PREP --weights WEIGHTS --out CACHE   # tam ölçüm (PREP: ../antiuav_fusion/prepare.py, stride 3)
python evaluate_faults.py CACHE WEIGHTS/align_selfcal.json PREP/align_label.json results/faults_test.json
```
Veri: `CornBac0n/Anti-UAV-RGBT` (CC BY-NC 4.0), depoda yok.
