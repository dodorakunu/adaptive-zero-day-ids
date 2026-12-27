# Adaptive Zero-Day Intrusion Detection System

An adaptive Autoencoder-based Intrusion Detection System (IDS) for detecting previously unseen network attacks. The system integrates concept drift detection (ADWIN), safe adaptive model updates, adaptive 3-tier alarm confirmation (`Red / Orange / Yellow / Green`), false positive reduction (Per-Protocol + SPOT + Latent Mahalanobis), Explainable AI (Integrated Gradients), and an interactive Streamlit dashboard.

---

## 1. Kurulum (Installation)

```powershell
git clone https://github.com/dodorakunu/adaptive-zero-day-ids.git
cd adaptive-zero-day-ids
```

### Windows (PowerShell)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
```

*(PowerShell betik çalıştırma izni kısıtlıysa `.venv` aktifleştirmeden doğrudan `.\.venv\Scripts\python.exe` ve `.\.venv\Scripts\streamlit.exe` kullanılabilir.)*

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
```

---

## 2. Web Arayüzünü (Siteyi) Çalıştırma — M09 Dashboard

Proje kök klasöründeyken şu komutu çalıştırın:

```powershell
# Sanal ortam aktifken
streamlit run src/ui/streamlit_app.py

# Veya PowerShell'de aktivasyon olmadan tek satırda
.\.venv\Scripts\streamlit.exe run src/ui/streamlit_app.py
```

Varsayılan olarak tarayıcıda `http://localhost:8501` adresinde açılır.

### Arayüzdeki 4 Ana Panel
1. **1. Anomali Özeti:** Veri setinde en son modelimizde (`Üçlü Akıllı Koruma`) ve diğer modellerde yakalanan anomali sayıları, doğru tespit/yanlış alarm özetleri ve dairesel dağılım grafikleri. *(Repodaki `experiments/reports/` dosyalarıyla kurulumdan hemen sonra çalışır.)*
2. **2. FP & Metrik Tabloları:** Tüm modellerin yanlış alarm (`FP / FPR`), doğru tespit (`TP`), kaçırılan (`FN`), `Recall`, `Precision`, `F1`, `ROC-AUC`, alarm katmanı ve saldırı türü tabloları.
3. **3. XAI Açıklamaları:** Integrated Gradients (M07) ile anomalileri tetikleyen ağ özelliklerinin grafiksel açıklamaları. *(SQLite telemetri veritabanı için önce `python -m scripts.run_adaptive_ids` çalıştırılmalıdır.)*
4. **4. Adaptif Eşik & Alarm:** Yeşil, Sarı, Turuncu ve Kırmızı alarm sınırlarının zaman içinde nasıl otomatik güncellendiği, saldırı anında nasıl kilitlendiği ve adım adım değişim geçmişi.

---

## 3. Ana Sistem Hattı (Eğitim ve Çalıştırma — `scripts/`)

Ham CICIDS2017 veri seti (`data/raw/cicids2017/GeneratedLabelledFlows.zip`) yerleştirildikten sonra tüm komutlar proje kökünden modül olarak çalıştırılır:

```powershell
# 1. Keşifsel veri analizi (EDA)
python -m scripts.inspect_dataset

# 2. Kronolojik ve oturum-ayrık veri bölme (data/manifests/cicids2017/ üretir)
python -m scripts.split_dataset

# 3. Normal eğitim trafiği üzerinde ön işleme (M02) parametrelerini çıkarma
python -m scripts.fit_preprocessing

# 4. Başlangıç Tam Adaptif (Median) Autoencoder paketini eğitme (bundle-tam-adaptif-median)
python -m scripts.train_static_prototype

# 5. Birleşik adaptif IDS hattını çalıştırıp SQLite WAL veritabanına (artifacts/telemetry/ids.sqlite3) yazma
python -m scripts.run_adaptive_ids

# 6. Web arayüzünü başlatma
streamlit run src/ui/streamlit_app.py
```

### Ek Değerlendirme & Analiz Betikleri (`scripts/`)
```powershell
# Statik Autoencoder değerlendirmesi
python -m scripts.evaluate_static_prototype

# Statik eşik duyarlılık analizi
python -m scripts.analyze_static_threshold

# ADWIN concept drift değerlendirmesi ve parametre analizi
python -m scripts.evaluate_drift_detector
python -m scripts.analyze_drift_parameters

# Sabit ve adaptif eşik karşılaştırması
python -m scripts.evaluate_adaptive_threshold
```

---

## 4. Deneyleri Çalıştırma (`experiments/runners/`)

Tüm deneyler **SDD 9.1 veri sızıntısı politikasına** uygun olarak yalnızca kilitsiz `previous_distribution_test` (Pazartesi) ve `reference_validation` (Salı) kesitlerinde çalışır; `adaptation_stream` ve `final_test` mühürlü kalır. Önceden `python -m scripts.split_dataset` çalıştırılmış olmalıdır.

```powershell
# 1) En Son Model / 2. Yöntem — Yanlış Alarm (FP) Düşürme Çalışması
#    (Per-Protocol + SPOT/DSPOT + Latent Mahalanobis — 4c Üçlü Kombo)
python -m experiments.runners.evaluate_fpr_reduction_methods

# 2) Ana Sistem — 3-Basamaklı (Kırmızı/Turuncu/Sarı) Adaptif Eşik + M05 Deneyi
python -m experiments.runners.evaluate_tiered_m05

# 3) M05 Model Adaptasyonu Kontrollü Karşılaştırması (static / recalibrated / fixed_carryover)
python -m experiments.runners.evaluate_model_adaptation

# 4) Autoencoder Darboğaz (Bottleneck) Genişliği Ablasyonu (k=8, 4, 3, 2)
python -m experiments.runners.run_bottleneck_ablation
```

### Bağımsız 2. Veri Seti Deneyi — UNSW-NB15 (2 Günlük Genelleme)

CICIDS2017 hiperparametreleri hiç değiştirilmeden (zero-shot transfer) bağımsız **UNSW-NB15** veri setinde (27 gün arayla yakalanmış 2 gün, **9 farklı saldırı ailesi**, `1.036.218` test akışı) uçtan uca eğitim ve değerlendirme yapmak için:

```powershell
# 1. UNSW-NB15 2 günlük ham akış dosyasını indir (~183.4 MB, SHA-256 doğrulamalı)
python -m experiments.runners.download_unsw_nb15

# 2. 2 günlük oturum-ayrık bölme, eğitim ve 4 profilli uçtan uca değerlendirme
python -m experiments.runners.evaluate_unsw_nb15_2days
```

- **Özet Sonuç (`Tam Adaptif Median`):** Gün 2 `Recall: %88.5` (`75.572 / 85.365` saldırı, `Eski M05`'e göre `+33.7` puan artış), `ROC-AUC: 0.9530`, `PR-AUC: 0.4859`, `F1: 0.6830`, Gün 1 temiz `FPR: %0.42` (Dengeli Adaptif: `%0.23`).
- **Ayrıntılı Rapor:** [experiments/reports/unsw_nb15_2days/report.md](experiments/reports/unsw_nb15_2days/report.md)

Tüm deney sonuçları, grafikler ve karşılaştırma tabloları için [experiments/README.md](experiments/README.md) dosyasına bakabilirsiniz.

---

## 5. Testleri Çalıştırma

```powershell
# Tüm birim, entegrasyon ve senaryo testleri
pytest

# Yalnızca web arayüzü ve servis testleri
pytest tests/unit/test_dashboard_service.py -v
```

---

## 6. Aktif Sistem Profilleri

- **Ana Sistem (`Tam — Adaptif Median`):** `config/tam_adaptif.json` · `connection_history_v1` (18 özellik, `log1p`), Simetrik Autoencoder (`18 → 64 → 32 → 8`), 3-basamaklı nedensel alarm onayı (`Kırmızı Q99.9 / Turuncu Q97.5 / Sarı Q88.0`), medyan ölçekli adaptif eşikler ve saldırı patlamasında anti-zehirlenme kilidi (`Salı Recall: %99.09`, `F1: 0.8792`).
- **2. Yöntem (`4c` Üçlü Kombo — Düşük FP / Yüksek F1):** `experiments/configs/fpr_reduction_combo_v2.json` · Taban korumalı protokol eşikleri + `SPOT` kuyruk eşiği + gizli uzay Mahalanobis skoru (`Salı Recall: %97.58`, `Salı FPR: %0.46`, `Pzt FPR: %0.19`, `F1: 0.9207`, `ROC-AUC: 0.9668`).

---

## Technology Stack

- Python 3.13 · PyTorch · NumPy · Pandas · Scikit-learn · River (ADWIN) · Streamlit · Altair · Matplotlib · SQLite (WAL) · Psutil · Pytest

## Project Status

Under active development. This system is a research-oriented intrusion detection prototype, not a production-ready intrusion prevention system.

## Authors

- Feyza Sapan
- Yiğit Ünal

## Academic Information

Gazi University  
Faculty of Engineering  
Department of Computer Engineering  
Graduation Project — 2026–2027
