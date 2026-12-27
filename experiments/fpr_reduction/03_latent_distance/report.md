# Latent Space Distance and Reconstruction Error Fusion

**Tarih:** 2026-12-27  
**Taban paket/model:** `bundle-e6-connection-history-log1p` / `model-9481ca0d87aa`  
**Girdi:** 18 özellik, `connection_history_v1`, `log1p`; encoder latent boyutu 8  
**Çıktılar:** `artifacts/experiments/latent_distance_experiment/`

## Amaç ve yöntem

Dondurulmuş E6 encoder çıktısının normal verideki dağılımını modelleyip reconstruction MSE ile uzaklık skorlarının katkısını karşılaştırdım. Normal eğitimde 253.634, normal doğrulamada 83.554 ve normal kalibrasyonda 84.216 kayıt kullanıldı. İstatistiksel modeller yalnızca `normal_training` latent vektörlerine fit edildi; GMM bileşeni ve K-Means küme sayısı normal doğrulama verisiyle seçildi. Skorlar `normal_calibration` ampirik dağılımına göre yüzde sıra skoruna dönüştürüldü. Dört hedef kalibrasyon FPR eşiği (`0,10%`, `0,25%`, `0,50%`, `1,00%`) önceden hesaplandı.

GMM seçimi 8 bileşen; K-Means seçimi 16 küme oldu. GMM seçimi normal doğrulamadaki ortalama negatif log-olabilirliği, K-Means seçimi ortalama en yakın merkez mesafesini en aza indirdi. Adayların tamamı ve üç alpha değeri çıktı tablolarında tutuldu. PCA yalnızca görselleştirme içindir. `reference_validation` etiketleri model/hyperparametre/alpha/eşik seçmek için kullanılmadı; raporlanan sonuç metrikleri ve keşifsel grup dağılımları için kullanıldı.

## L0: C0 yeniden üretim kapısı

Mevcut `evaluate_tiered_m05` koşucusu UTF-8 konsol ayarıyla çalıştırıldı. Dengeli adaptif profil şu referans değerlerini yeniden üretti:

| Ölçüm | Referans | Yeniden üretim |
|---|---:|---:|
| Recall | 98,8580% | 98,8580% |
| F1 | 0,905612 | 0,905612 |
| Pazartesi FP / FPR | 329 / 0,3112% | 329 / 0,3112% |
| Salı FP / FPR | 2.693 / 0,6233% | 2.693 / 0,6233% |
| TP / FN | 13.677 / 158 | 13.677 / 158 |
| FTP TP / toplam | 7.927 / 7.938 | 7.927 / 7.938 |
| SSH TP / toplam | 5.750 / 5.897 | 5.750 / 5.897 |

Eşleşme sağlandığından dondurulmuş E6 analizine geçildi. C0'ın Salı alarm dağılımı: kırmızı 899 alarm (565 FP), turuncu 11.060 (1.237 FP), turuncu-DDoS 60 (60 FP), sarı 4.351 (831 FP). Canlı C0 replay ölçümü yaklaşık 0,0458 ms/kayıttır; bu değer latent ekleme gecikmesi değildir.

## L1–L4: Dondurulmuş model sonuçları

Aşağıdaki tablo, normal kalibrasyon hedefi %0,10 iken Salı `reference_validation` üzerinde ölçülen gerçek FPR'yi gösterir. Hedef kalibrasyon FPR'si gerçekleşen değerlendirme FPR'si değildir.

| Senaryo | Eşik | Gerçek FPR | Recall | F1 | TP | FP | TN | FN | FTP recall | SSH recall | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 Mahalanobis | 0,999003 | 0,2229% | 0,00% | 0,000 | 0 | 963 | 431.094 | 13.835 | 0,00% | 0,00% | 0,9280 | 0,1850 |
| L2 GMM-8 | 0,999003 | 0,2220% | 24,05% | 0,3673 | 3.328 | 959 | 431.098 | 10.507 | 41,92% | 0,00% | 0,9582 | 0,4011 |
| L3 K-Means-16 | 0,999003 | 0,3046% | 0,00% | 0,000 | 0 | 1.316 | 430.741 | 13.835 | 0,00% | 0,00% | 0,9566 | 0,2576 |
| L4 Mahalanobis, α=0,25 | 0,988734 | 0,3812% | 16,57% | 0,2579 | 2.292 | 1.647 | 430.410 | 11.543 | 0,00% | 38,87% | 0,9674 | 0,4178 |
| L4 Mahalanobis, α=0,50 | 0,988316 | 0,3844% | 19,49% | 0,2964 | 2.696 | 1.661 | 430.396 | 11.139 | 0,00% | 45,72% | 0,9752 | 0,5229 |
| L4 Mahalanobis, α=0,75 | 0,990711 | 0,3592% | 45,70% | 0,5825 | 6.323 | 1.552 | 430.505 | 7.512 | 43,37% | 48,84% | 0,9759 | 0,5668 |
| L4 GMM, α=0,25 | 0,991528 | 0,3502% | 29,69% | 0,4223 | 4.108 | 1.513 | 430.544 | 9.727 | 50,82% | 1,25% | 0,9799 | 0,5839 |
| L4 GMM, α=0,50 | 0,989984 | 0,3668% | 29,82% | 0,4221 | 4.125 | 1.585 | 430.472 | 9.710 | 50,83% | 1,53% | 0,9815 | 0,6289 |
| L4 GMM, α=0,75 | 0,992009 | 0,3252% | 29,30% | 0,4202 | 4.054 | 1.405 | 430.652 | 9.781 | 50,47% | 0,81% | 0,9776 | 0,6318 |
| L4 K-Means, α=0,25 | 0,991676 | 0,3081% | 1,35% | 0,0244 | 187 | 1.331 | 430.726 | 13.648 | 2,04% | 0,42% | 0,9850 | 0,5690 |
| L4 K-Means, α=0,50 | 0,989420 | 0,3650% | 29,64% | 0,4203 | 4.101 | 1.577 | 430.480 | 9.734 | 50,21% | 1,95% | 0,9852 | 0,6215 |
| L4 K-Means, α=0,75 | 0,990162 | 0,3817% | 50,78% | 0,6243 | 7.026 | 1.649 | 430.408 | 6.809 | 50,44% | 51,25% | 0,9811 | 0,6208 |

Pazartesi `previous_distribution_test` üzerinde bu kalibrasyon eşikleriyle tüm dondurulmuş adaylarda 0 FP ölçüldü. Bu, Salı saldırı/normal dağılım kaymasının sonuçlarını ortadan kaldırmıyor: Salı'daki gerçek FPR'ler %0,2220–%0,3844 aralığında kaldı.

En yüksek L4 recall/F1 bu önceden tanımlı listede K-Means birleşimi α=0,75 oldu (50,78% recall, F1 0,6243). C0'a göre recall farkı −48,07 yüzde puanı, F1 farkı −0,2814'tür. Bu sonuç başarılı hedef sayılmaz; yalnızca listedeki en iyi L4 dengesi olarak raporlanmıştır. Başarı hedefleri olan genel recall ≥95%, FTP recall ≥95%, SSH recall ≥95% ve Pazartesi/Salı FPR ≤0,10% karşılanmadı. L4 alpha adaylarının hiçbirinde yeniden ağırlık araması yapılmadı.

`normal_calibration` hedefi %0,10 iken eşikler ve gerçekleşen FPR'ler tüm senaryolar için `comparison.csv` içindedir; diğer üç hedef de aynı dosyada ayrı satırlardadır. Normal kalibrasyon yüzdelik eşikleri veri kayması altındaki Salı FPR'sini garanti etmez.

## Latent dağılımı ve yorum

8-D gerçek encoder çıktıları kullanıldı. PCA grafiği benign, FTP-PATATOR ve SSH-PATATOR örneklerini keşifsel olarak gösterir. Benign/TP/FP/TN/FN ve FTP/SSH latent ortalama-standart sapma özetleri `metrics.json` içindedir; TP/FP/TN/FN grupları yalnızca bu tanımlayıcı özet için L2 GMM-8'in %0,10 kalibrasyon hedefindeki kararlarıyla oluşturulmuştur. Bu etiketli görünüm karar kuralı seçmekte kullanılmadı. UMAP çalıştırılmadı.

## Kapsam sınırı

Bu deney, orijinal E6 modeli üzerinde skor ayrışmasını ölçer; latent modeller normal veriden fit edilir ve E6 ağırlıkları değiştirilmez. DAGMM veya CAEAID'in birebir uygulaması değildir: DAGMM'deki uçtan uca AE/yoğunluk ortak eğitimi, CAEAID'deki kontrast öğrenme/artan güncelleme uygulanmadı. Burada sabit encoder arkasında ayrı Ledoit-Wolf Mahalanobis, GMM ve K-Means skorları ile ampirik normal kalibrasyon kullanıldı.

C0 canlı alarm/adaptasyon replay'i yeniden üretildi, ancak latent skor ikinci aşama onay sinyali olarak C0 kırmızı/turuncu/sarı alarm durum makinesine bağlanmadı. C0'ın kırmızı alarmı doğrudan koruyan latent doğrulama varyantı ve güncellenmiş encoder kimliklerine bağlı online latent istatistikleri bu çalıştırmada değerlendirilmedi. Dolayısıyla L5 ve C0 adaptif pipeline üzerindeki uçtan uca latent birleşimi tamamlanmış sayılmaz; bu rapor için adaptasyon güncelleme istatistikleri C0 replay'inden ayrı, latent modeli için geçerli değil.

## Veri ayrımı ve tekrar çalıştırma

Yalnızca `normal_training`, `normal_validation`, `normal_calibration`, `previous_distribution_test` ve `reference_validation` matrisleri okundu. `adaptation_stream` ve `final_test` açılmadı. Etiketler fit, normal validation seçim, kalibrasyon ve eşik belirleme adımlarına dahil edilmedi. Başlangıçta kirli bulunan çalışma ağacındaki dosyalar olduğu gibi korundu; yeni çalışma dosyaları ve deney çıktıları ayrı yollara yazıldı.

```powershell
.venv\Scripts\python.exe -m experiments.fpr_reduction.03_latent_distance.evaluate_latent_distance
.venv\Scripts\python.exe -m pytest experiments/fpr_reduction/03_latent_distance/tests -q
```

## Literatür

1. Bo Zong, Qi Song, Martin Renqiang Min, Wei Cheng, Cristian Lumezanu, Dae-ki Cho, and Haifeng Chen. “Deep Autoencoding Gaussian Mixture Model for Unsupervised Anomaly Detection.” *International Conference on Learning Representations (ICLR)*, Vancouver, Canada, 2018. https://openreview.net/forum?id=BJJLHbb0-
2. Zinuo Yin, Hongchang Chen, Hailong Ma, Tao Hu, and Luxin Bai. “CAEAID: An incremental contrast learning-based intrusion detection framework for IoT networks.” *Computer Networks*, vol. 262, article 111161, 2025. https://doi.org/10.1016/j.comnet.2025.111161
