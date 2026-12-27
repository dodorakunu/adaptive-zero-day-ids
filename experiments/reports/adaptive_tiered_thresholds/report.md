# Adaptif 3-Basamaklı (Tiered) Alarm Eşikleri — Ana Sistem Deney Raporu

**Tarih:** 2026-12-26  
**Ana Sistem Profili:** `Tam — Adaptif (Median)` ([config/tam_adaptif.json](../../../config/tam_adaptif.json))  
**Kod Modülleri:** [adaptive_threshold.py](../../../src/threshold/adaptive_threshold.py), [alarm_confirmation.py](../../../src/threshold/alarm_confirmation.py), [model_adapter.py](../../../src/adaptation/model_adapter.py), [adaptive_model_pipeline.py](../../../src/application/adaptive_model_pipeline.py), [unified_pipeline.py](../../../src/application/unified_pipeline.py)  
**Konfigürasyon:** [m05_tiered_q80.json](../../configs/m05_tiered_q80.json)  
**Ham Metrikler:** [metrics.json](metrics.json)  

---

## 1. Yöntem Özeti

Sabit 3-basamaklı alarm sistemi (Kırmızı / Turuncu / Sarı), hem M05 model adaptasyonu sırasında hem de model ağırlıkları değişmeden gerçekleşen temiz drift durumlarında **katmana özel asimetrik EMA + adım sınırı + güvenlik bandı + anti-forgetting zarfı (`max(anchor, post_drift)`) + onaylı burst kilidi** ile tam adaptif hale getirilmiştir:

- **Kırmızı (`tau_high`, `Q99.9`):** `alpha=0.12`, adım `±%10`, bant `[0.6x, 1.8x]`
- **Turuncu (`tau_mid`, `Q97.5`):** `alpha=0.20`, adım `±%10`, bant `[0.6x, 1.6x]`
- **Sarı (`tau_low`, `Q88.0`):** `alpha=0.12`, adım `±%8`, sıkı üst bant `[0.7x, 1.3x]`
- **Monotonluk & Atomik Rollback:** Her adımda `0 < epsilon <= tau_low <= tau_mid <= tau_high` korunur ve `threshold.json` içine SHA-256 korumalı olarak kaydedilir.

---

## 2. Pazartesi ve Salı Açık Veri Karşılaştırması (SDD 9.1)

| Profil | Salı Yakalanan (`13.835`) | Recall | `FTP` (`7.938`) | `SSH` (`5.897`) | Salı `FP` (`432K`) | Pzt `FP` (`105K`) | Precision | **F1** | Act / Frz / Eşik Günc. | Çöken FTP (`≤0.002`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Eski M05 (Tek Eşik)** *(referans)* | `963` | `%7,0` | `870` | `93` | `1.825` (`%0,42`) | `114` (`%0,11`) | `%34,5` | `0.1159` | `11 / 0 / 0` | `1.653` |
| **Tam — Sabit** | `13.648` | `%98,65` | `7.927` | `5.721` | `3.112` (`%0,72`) | `400` (`%0,38`) | `%81,43` | `0.8922` | `6 / 36 / 0` | `0` |
| **Tam — Adaptif (Hybrid)** | `13.613` | `%98,40` | `7.929` | `5.684` | `3.385` (`%0,78`) | `438` (`%0,41`) | `%80,09` | `0.8830` | `6 / 36 / 10` | `0` |
| **Tam — Adaptif (Median)** *(Ana Sistem)* | **`13.709`** | **`%99,09`** | `7.929` | **`5.780`** | `3.641` (`%0,84`) | `436` (`%0,41`) | `%79,01` | `0.8792` | `6 / 37 / 10` | **`0`** |
| **Dengeli — Sabit** | `13.409` | `%96,92` | `7.927` | `5.482` | **`2.464`** (`%0,57`) | `278` (`%0,26`) | **`%84,48`** | `0.9027` | `6 / 33 / 0` | `0` |
| **Dengeli — Adaptif (Hybrid)** | `13.408` | `%96,91` | `7.927` | `5.481` | `2.689` (`%0,62`) | `335` (`%0,32`) | `%83,30` | `0.8959` | `6 / 34 / 10` | `0` |
| **Dengeli — Adaptif (Median)** | `13.677` | `%98,86` | `7.927` | `5.750` | `2.693` (`%0,62`) | `329` (`%0,31`) | `%83,55` | `0.9056` | `6 / 35 / 10` | **`0`** |
| **Dengeli — Sadece Adaptif Eşik** *(M05 kapalı)* | `13.602` | `%98,32` | `7.927` | `5.675` | `2.599` (`%0,60`) | **`242`** (`%0,23`) | `%83,96` | **`0.9057`** | `0 / 32 / 9` | **`0`** |

---

## 3. Yakalanan Saldırılar Grafiği

![Adaptif 3-Basamaklı Sistem Yakalanan Saldırılar](figures/adaptive_tiered_detected_attacks.png)
