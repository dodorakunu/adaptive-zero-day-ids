# False Positive Reduction Experiments

## Amaç

Bu çalışma, Adaptive Zero-Day IDS'in yanlış pozitiflerini azaltırken saldırı recall'ını koruyabilecek veri analizi, bağlam eşikleri ve latent alarm doğrulamasını karşılaştırır. Dört tamamlanmış deney `experiments/fpr_reduction/` altında düzenlenmiştir. Deneylerde `reference_validation` etiketleri yalnızca metrik raporlamak için kullanılır; `adaptation_stream` ve `final_test` mühürlü tutulur.

## C0 referansı

Taban C0, `bundle-e6-connection-history-log1p` için dengeli adaptif median profilidir.

| Kesit | FP / benign | FPR | TP / FN | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Pazartesi `previous_distribution_test` | 329 / 105.734 | 0,3112% | — | — | — |
| Salı `reference_validation` | 2.693 / 432.057 | 0,6233% | 13.677 / 158 | 98,8580% | 0,9056 |

Salı FTP recall %99,8614 (7.927/7.938), SSH recall %97,5072 (5.750/5.897). Bağlam eşikleri FPR ≤%0,10 ve recall ≥%95 hedeflerini birlikte sağlamadı.

## Deneyler

| Klasör | Kapsam | Durum | Ana sonuç |
|---|---|---|---|
| `01_false_positive_analysis/` | C0 katmanları, özellik/servis/protokol grupları ve FP kök neden incelemesi | Tamamlandı | Salı FP'lerin çoğu turuncu alarmda; C0 FPR %0,6233. |
| `02_context_aware_thresholds/` | C0–C3 protokol, servis ve birleşik bağlam kalibrasyonu | Tamamlandı | C1 %73,2056 recall / %0,7735 FPR; C2 %97,4196 / %1,0052; C3 %97,4196 / %1,1158. C0'dan iyi FPR/recall dengesi sağlamadı. |
| `03_latent_distance/` | Donmuş E6 latent vektörlerinde Mahalanobis, GMM, K-Means; reconstruction-score füzyonu L0–L4 | Tamamlandı | En yüksek raporlanan L4 F1: K-Means α=0,75; recall %50,78, F1 0,6243, FPR %0,3817. |
| `04_latent_alarm_confirmation/` | C0 alarmından sonra model-uyumlu latent ikinci aşama (L5a–L5d) | Tamamlandı | Raporlanan GMM-8 L5b: recall %53,92, F1 0,6518, FPR %0,3689. En yüksek L5 F1 iddiası için aşağıdaki doğrulama notuna bakın. |

## Karşılaştırmalı performans

Salı `reference_validation` sonuçları. C0 satırı tüm karşılaştırmalar için ortak referanstır. FP analizi ve bağlam deneyleri aynı C0 akışını yeniden üretir; L4/L5 sonuçları eski konumlarındaki tamamlanmış deneylerden alınmıştır.

| Deney / profil | FPR | Recall | Precision | F1 | FTP recall | SSH recall |
|---|---:|---:|---:|---:|---:|---:|
| C0 dengeli adaptif median | 0,6233% | 98,8580% | 83,5492% | 0,9056 | 99,8614% | 97,5072% |
| Bağlam C1 protokol | 0,7735% | 73,2056% | 75,1893% | 0,7418 | 59,1207% | 92,1655% |
| Bağlam C2 servis | 1,0052% | 97,4196% | 75,6299% | 0,8515 | 99,8614% | 94,1326% |
| Bağlam C3 protokol+servis | 1,1158% | 97,4196% | 73,6543% | 0,8389 | 99,8614% | 94,1326% |
| L4 Mahalanobis + reconstruction, α=0,75 | 0,3592% | 45,7029% | 80,2921% | 0,5825 | 43,3736% | 48,8384% |
| L4 GMM + reconstruction, α=0,50 | 0,3668% | 29,8157% | 72,2417% | 0,4221 | 50,8314% | 1,5262% |
| L4 K-Means + reconstruction, α=0,75 | 0,3817% | 50,7842% | 80,9914% | 0,6243 | 50,4409% | 51,2464% |
| L5a Mahalanobis, sarı | 0,4335% | 73,4153% | 84,4306% | 0,7854 | 55,6311% | 97,3546% |
| L5b GMM-8, turuncu | 0,3689% | 53,9212% | 82,3945% | 0,6518 | 93,8524% | 0,1696% |
| L5c GMM-8, sarı+turuncu | 0,1798% | 28,4857% | 83,5312% | 0,4248 | 49,6347% | 0,0170% |
| L5d Mahalanobis, tüm katmanlar | 0,0856% | 0,0000% | 0,0000% | 0,0000 | 0,0000% | 0,0000% |

L5a–L5c kırmızı alarmları korur. Bu durumda red katmanındaki 565 benign alarm nedeniyle teorik FPR tabanı 565/432.057 = %0,13077'dir; %0,10 hedefi bu konfigürasyonlarda erişilebilir değildir. L5d kırmızıyı doğruladığı için taban sınırını aşabilir, fakat Mahalanobis örneğinde TP'lerin tamamını kaybetmiştir. L5 latency, katman ve adaptasyon ölçümleri `04_latent_alarm_confirmation/report.md` ve `artifacts/experiments/latent_distance_l5/metrics.json` içinde yer alır.

**Doğrulama notu:** L5 için en yüksek F1'in GMM-8 L5b olduğu iddiası rapor ve orijinal metrik çıktıları arasında ayrıca doğrulanmalıdır. Bu kontrol yapılmadan iddia değiştirilmemiştir.

## Literatür

1. Bo Zong, Qi Song, Martin Renqiang Min, Wei Cheng, Cristian Lumezanu, Dae-ki Cho, and Haifeng Chen. “Deep Autoencoding Gaussian Mixture Model for Unsupervised Anomaly Detection.” *ICLR*, 2018. https://openreview.net/forum?id=BJJLHbb0-
2. Zinuo Yin, Hongchang Chen, Hailong Ma, Tao Hu, and Luxin Bai. “CAEAID: An incremental contrast learning-based intrusion detection framework for IoT networks.” *Computer Networks*, 262, article 111161, 2025. https://doi.org/10.1016/j.comnet.2025.111161
3. Damiano Bolzoni, Bruno Crispo, and Sandro Etalle. “ATLANTIDES: An Architecture for Alert Verification in Network Intrusion Detection Systems.” *Proceedings of the 21st Large Installation System Administration Conference (LISA ’07)*, 141–152, 2007. https://www.usenix.org/legacy/event/lisa07/tech/full_papers/bolzoni/bolzoni_html/

## Klasör yapısı

```text
experiments/fpr_reduction/
├── 01_false_positive_analysis/
├── 02_context_aware_thresholds/
├── 03_latent_distance/
├── 04_latent_alarm_confirmation/
└── README.md
```

## Çalıştırma komutları

Her komut yeni bir çıktı klasörü kullanır; önceki deney çıktılarının üzerine yazmaz.

```powershell
.venv\Scripts\python.exe -m experiments.fpr_reduction.01_false_positive_analysis.analyze_m05_false_positives --output-dir artifacts/experiments/m05_false_positive_analysis_rerun
.venv\Scripts\python.exe -m experiments.fpr_reduction.02_context_aware_thresholds.run_context_aware_thresholds --output-dir artifacts/experiments/context_aware_threshold_c1_c3_rerun
.venv\Scripts\python.exe -m experiments.fpr_reduction.03_latent_distance.evaluate_latent_distance --output-dir artifacts/experiments/latent_distance_experiment_rerun
.venv\Scripts\python.exe -m experiments.fpr_reduction.04_latent_alarm_confirmation.evaluate_latent_distance_l5 --output-dir artifacts/experiments/latent_distance_l5_rerun
```

Her komut ayrı çıktı dizini seçer ve önceki çıktıları ezmez. Pytest kök komutu `pytest` dört deney klasöründeki testleri keşfeder. Deney başına test komutları:

```powershell
.venv\Scripts\python.exe -m pytest experiments/fpr_reduction/01_false_positive_analysis/tests -q
.venv\Scripts\python.exe -m pytest experiments/fpr_reduction/02_context_aware_thresholds/tests -q
.venv\Scripts\python.exe -m pytest experiments/fpr_reduction/03_latent_distance/tests -q
.venv\Scripts\python.exe -m pytest experiments/fpr_reduction/04_latent_alarm_confirmation/tests -q
```

## Gelecekteki işler

- Yalnızca önceden belirlenmiş normal veride kalibre edilen, bağımsız kronolojik değerlendirmeli eşik stabilitesi çalışması.
- Kırmızı katman FP tabanını düşürebilecek ek, alarmdan bağımsız normal-only doğrulama sinyallerinin analizi.
- Yeni saldırı aileleri için değerlendirme; bu iş ancak veri bölümü yönetişimi izin verdiğinde mühürlü kesitlerde yürütülmeli.
