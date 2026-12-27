# UNSW-NB15 (2 Gün) — En Son Tam Adaptif (Median) 3-Basamaklı Mimari Uçtan Uca Değerlendirme Raporu

**Tarih:** 2026-12-27  
**Veri Seti:** **UNSW-NB15** (`UNSW_Flow.parquet`, ACCS Cyber Range Lab — UNSW Canberra, `2.059.415` akış, 2 ayrı yakalama günü)  
**Mimari / Profil:** Ana sistem profili **`Tam — Adaptif (Median)`** ([tam_adaptif.json](../../../config/tam_adaptif.json)) — CICIDS2017 hiperparametreleri **hiç değiştirilmeden (zero-shot transfer)** doğrudan UNSW-NB15 üzerinde sıfırdan eğitilip test edilmiştir.  
**Taban Model:** `bundle-unsw-nb15-conn-hist-log1p-k8` (`connection_history_v1`, `log1p`, `18 → 64-32 → 8`, `seed = 42`, [base_bundle_k8_store/](base_bundle_k8_store/))  
**Koşucular:** [download_unsw_nb15.py](../../runners/download_unsw_nb15.py), [evaluate_unsw_nb15_2days.py](../../runners/evaluate_unsw_nb15_2days.py)  
**Metrikler ve Grafikler:** [metrics.json](metrics.json), [unsw_nb15_tiered_results.png](unsw_nb15_tiered_results.png), [unsw_nb15_attack_breakdown.png](unsw_nb15_attack_breakdown.png)

---

## 1. Neden CICIDS2017 Yerine UNSW-NB15 Seçildi?

CICIDS2017 dışındaki halka açık IDS veri setleri değerlendirildiğinde (`CSE-CIC-IDS2018`, `HIKARI-2021`, `CIDDS-001`, `UNSW-NB15`), **UNSW-NB15** en son mimarimizin tüm bileşenleriyle birebir uyumlu ve bilimsel olarak en güçlü bağımsız genelleme testi olarak öne çıkmıştır:

1. **Tam Bağımsız Laboratuvar ve Saldırı Aileleri:** CICIDS2017 (UNB, Kanada) yerine UNSW Canberra (Avustralya) ACCS Cyber Range ortamında IXIA PerfectStorm ile üretilmiştir ve CICIDS2017 Salı günündeki 2 brute-force sınıfı yerine **9 farklı sıfır-gün saldırı ailesi** (`Exploits`, `Generic`, `Fuzzers`, `Reconnaissance`, `DoS`, `Analysis`, `Backdoor`, `Shellcode`, `Worms`) içerir.
2. **Gerçek 2 Günlük Kronolojik Yapı (27 Günlük Dağılım Kayması):**
   - **Gün 1 (`22 Ocak 2015`):** `13:49:29 – 00:25:24 UTC` arasındaki kesintisiz `10,6` saatlik pencere doğal olarak **`%100 BENIGN`** (`846.956` akış, sıfır saldırı) içerir; pencere içinden etiket bazlı tek bir satır bile ayıklanmamıştır.
   - **Gün 2 (`18 Şubat 2015`):** Gün 1'den **27 gün sonra** yakalanmış kesintisiz `12,0` saatlik dokunulmamış akış (`1.036.218` akış = `950.853 BENIGN` + `85.365 Saldırı`, `%8,24` saldırı yoğunluğu).
3. **Birebir `connection_history_v1` ve 3-Basamaklı Onay Uyumluluğu:** Ham akışlar tam 5-demet (`source_ip`, `source_port`, `destination_ip`, `destination_port`, `protocol`), saniye hassasiyetli UNIX zaman damgası (`stime`, `ltime`) ve iki yönlü paket/bayt/süre alanlarını taşır. Ayrıca teleskopik özdeşlik sayesinde:
   $$\text{Flow IAT Mean} = \frac{1}{N-1}\sum_{i=1}^{N-1}(t_i - t_{i-1}) = \frac{\text{Flow Duration}}{(\text{spkts} + \text{dpkts}) - 1}$$
   `Flow Packets/s`, `Flow Bytes/s`, `Packet Length Mean` ve `Flow IAT Mean` değerleri CICFlowMeter tanımıyla matematiksel olarak birebir üretilir. Gün 1 temiz trafiğinde `TCP`, `UDP` ve `UNKNOWN` (`arp`/`ospf`/`others`) protokolleri yer aldığı için girdi boyutu CICIDS2017 ile **birebir `18` özellik** olarak oluşmuş ve vektörel dönüşümün üretim `FeatureTransformer` çıktısıyla bit-düzeyinde eşleştiği doğrulanmıştır.

---

## 2. Kronolojik Oturum-Ayrık 2 Günlük Veri Bölmesi (CICIDS2017 Protokolü ile Birebir)

Gün 1 temiz penceresi (`2015-01-22 13:49:29 .. 2015-01-23 00:25:24 UTC`, son Gün 1 saldırısından `+120 sn` sonrası) CICIDS2017 Pazartesi kuralıyla birebir **`48% / 16% / 16% / 20%`** oranında ve çift yönlü `(endpoint_a, endpoint_b, protocol, idle=120s)` oturum-ayrık olarak bölünmüştür (`103` sınır aşan oturum / `4.147` satır sızıntıyı önlemek için elenmiştir).

| Kesit | Gün / Rol | Zaman Penceresi (UTC) | Kayıt Sayısı | Sınıf Dağılımı |
|---|---|---|---:|---|
| `normal_training` | Gün 1 (Eğitim, `18.358` kopya elendi) | `22 Oca 13:49 – 18:48` | `386.163` | `%100 BENIGN` |
| `normal_validation` | Gün 1 (Erken durdurma) | `22 Oca 18:48 – 20:43` | `134.833` | `%100 BENIGN` |
| `normal_calibration` | Gün 1 (Eşik kalibrasyonu & çapa) | `22 Oca 20:43 – 22:20` | `134.861` | `%100 BENIGN` |
| `previous_distribution_test` | Gün 1 (Temiz gün FPR & unutma) | `22 Oca 22:20 – 23 Oca 00:25` | `168.594` | `%100 BENIGN` |
| `reference_validation` | **Gün 2 (Tam canlı akış testi)** | `18 Şub 00:23 – 12:21` | **`1.036.218`** | `950.853 BENIGN` + `85.365 Saldırı` (9 sınıf) |

---

## 3. Canlı Uçtan Uca Deney Sonuçları

![UNSW-NB15 3-Basamaklı Adaptif M05 Karşılaştırması](unsw_nb15_tiered_results.png)

### A) Ana Profil Karşılaştırması (Gün 1 Temiz & Gün 2 Saldırı Akışı)

| Profil | Yakalanan Saldırı (`85.365`) | Gün 2 Recall | Gün 2 Precision | Gün 2 F1 | Gün 2 FP (`950.853`) | Gün 2 FPR | Gün 1 Temiz FP (`168.594`) | Gün 1 FPR | ROC-AUC | PR-AUC | G1 / G2 Akt. | G2 Donma | Hız (`ms/kayıt`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Eski M05 (`Q99.9` tek eşik)** | `46.739` | `%54,8` | `%47,6` | `0.5093` | `51.455` | `%5,41` | `106` | `%0,06` | `0.9499` | `0.4783` | `6 / 11` | `0` | `0.049` |
| **3 Basamaklı Dengeli (Sabit)** | `72.968` | `%85,5` | `%55,0` | `0.6692` | `59.742` | `%6,28` | `1.055` | `%0,63` | **`0.9530`** | **`0.4859`** | `6 / 0` | `98` | `0.066` |
| **3 Basamaklı Dengeli (Adaptif Median)** | `72.968` | `%85,5` | `%55,0` | `0.6692` | `59.742` | `%6,28` | **`391`** | **`%0,23`** | **`0.9530`** | **`0.4859`** | `6 / 0` | `98` | `0.063` |
| **Tam Adaptif (Median — Ana Sistem)** | **`75.572`** | **`%88,5`** | **`%55,6`** | **`0.6830`** | `60.344` | `%6,35` | `709` | `%0,42` | **`0.9530`** | **`0.4859`** | `6 / 0` | `98` | **`0.059`** |

### B) 9 Sıfır-Gün Saldırı Ailesi Bazında Tespit Oranları

![UNSW-NB15 9 Saldırı Ailesi Bazında Tespit Oranları](unsw_nb15_attack_breakdown.png)

| Saldırı Sınıfı | Toplam (Gün 2) | Eski M05 Recall | Dengeli Adaptif Recall | **Tam Adaptif (Median) Recall** | Kırmızı TP | Turuncu TP | Turuncu-DDoS TP | Sarı TP | Kaçan (FN) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EXPLOITS` | `23.557` | `%25,1` | `%72,2` | **`%77,5`** (`+52,4 puan`) | `4.855` | `7.134` | `0` | `6.278` | `5.290` |
| `GENERIC` | `22.545` | `%89,1` | `%96,4` | **`%97,1`** (`+8,0 puan`) | `19.882` | `1.213` | `1` | `784` | `665` |
| `FUZZERS` | `17.804` | `%59,8` | `%89,1` | **`%91,1`** (`+31,3 puan`) | `9.678` | `4.655` | `0` | `1.894` | `1.577` |
| `RECONNAISSANCE` | `11.617` | `%33,4` | `%84,0` | **`%88,5`** (`+55,1 puan`) | `2.705` | `4.946` | `0` | `2.628` | `1.338` |
| `DOS` | `4.840` | `%51,2` | `%82,4` | **`%86,1`** (`+34,9 puan`) | `2.308` | `1.058` | `0` | `799` | `675` |
| `ANALYSIS` | `1.883` | `%97,5` | `%99,4` | **`%99,8`** (`+2,3 puan`) | `1.819` | `24` | `0` | `37` | `3` |
| `BACKDOOR` | `1.684` | `%84,4` | `%94,6` | **`%96,6`** (`+12,2 puan`) | `1.407` | `100` | `0` | `120` | `57` |
| `SHELLCODE` | `1.288` | `%33,5` | `%80,5` | **`%86,8`** (`+53,3 puan`) | `297` | `484` | `0` | `337` | `170` |
| `WORMS` | `147` | `%37,4` | `%81,6` | **`%87,8`** (`+50,4 puan`) | `44` | `49` | `1` | `35` | `18` |
| **TOPLAM** | **`85.365`** | **`%54,8`** | **`%85,5`** | **`%88,5`** (**`+33,7 puan`**) | **`42.995`** | **`19.663`** | **`2`** | **`12.912`** | **`9.793`** |

### C) CICIDS2017 vs. UNSW-NB15 Çapraz Veri Seti Karşılaştırması (`Tam Adaptif Median`)

| Metrik | CICIDS2017 (2 Gün) | UNSW-NB15 (2 Gün — Zero-Shot Transfer) |
|---|---:|---:|
| Mimari & Özellik Profili | `18 → 64-32 → 8`, `connection_history_v1` (`log1p`) | `18 → 64-32 → 8`, `connection_history_v1` (`log1p`) |
| Gün 1 → Gün 2 Zaman Aralığı | `1 gün` (Pazartesi → Salı) | **`27 gün`** (`22 Ocak → 18 Şubat`) |
| Gün 2 Saldırı Çeşitliliği & Yoğunluğu | `2` sınıf (`%3,10` saldırı) | **`9` sınıf (`%8,24` saldırı, 12 saat kesintisiz)** |
| Gün 1 Temiz FPR (`Tam` / `Dengeli Adaptif`) | `%0,41` / `%0,31` | **`%0,42`** / **`%0,23`** |
| Gün 2 **ROC-AUC** | `0.9618` | **`0.9530`** |
| Gün 2 **PR-AUC** | `0.4560` | **`0.4859`** *(daha yüksek)* |
| Gün 2 **Recall** (`Eski M05 → Tam Adaptif`) | `%7,0 → %99,1` | **`%54,8 → %88,5`** (`+33,7 puan`) |
| Gün 2 **F1** (`Eski M05 → Tam Adaptif`) | `0.1159 → 0.8792` | **`0.5093 → 0.6830`** (`+0.1737`) |
| Gün 2 **FPR** | `%0,84` | `%6,35` *(Saldırgan alt ağı `175.45.176.x` hariç Kırmızı FPR `%2,85`)* |
| Akış Hızı (`ms/kayıt`) | `0.055 ms` | **`0.059 ms`** (`~17.000 akış/sn`, tek CPU) |

---

## 4. Temel Teknik Bulgular ve Kök Neden Analizi

1. **Hiperparametre Değiştirmeden Güçlü Genelleme:** CICIDS2017 üzerinde sabitlenmiş tüm parametreler (`Q99.9 / Q97.5 / Q88`, `Q80`, `18 → 64-32 → 8`) UNSW-NB15'te `0.9530` ROC-AUC ve `0.4859` PR-AUC üretti; 3-basamaklı onay mekanizması düşük-orta skorlu `Exploits` (`%25,1 → %77,5`), `Reconnaissance` (`%33,4 → %88,5`), `Shellcode` (`%33,5 → %86,8`) ve `Worms` (`%37,4 → %87,8`) saldırılarını özellikle Turuncu (`+19.663 TP`) ve Sarı (`+12.912 TP`) katmanlarıyla kurtardı.
2. **Medyan-Ölçekli Adaptif Eşiklerin Temiz Drift Üzerindeki Kazancı:** Gün 1 temiz test penceresinde (`previous_distribution_test`, `168.594` BENIGN) 6 normal dağılım kayması gerçekleştiğinde:
   - Sabit eşikli `uc_basamak_dengeli` **`1.055` FP (`%0,63`)** üretirken,
   - Medyan-ölçekli **`dengeli_adaptif_median`** eşikleri (`0.0411 → 0.0479`, `0.0105 → 0.0128`, `0.0028 → 0.0032`) otomatik uyarlayarak yanlış alarmları **`391` FP (`%0,23` — `-%62,9` azalma)** düzeyine indirdi.
3. **Anti-Zehirlenme ve Burst Kilidinin Stres Testi:** Gün 2'de saldırılar `12` saatin her dakikasında kesintisiz (`%8,24` yoğunluk) devam ettiği için:
   - `eski_m05` saldırı altında `11` güvensiz adaptasyon yaparak hafifçe zehirlendi (`ROC-AUC: 0.9530 → 0.9499`, Gün 1 unutma FPR `%0,06 → %0,15`).
   - `tam_adaptif_median` ise `98` drift penceresinin tamamında onaylı saldırı kümesini algılayıp adaptasyonu dondurdu (`Act=0`, `Freeze=98`), böylece **sıfır zehirlenme** ile `ROC-AUC = 0.9530` ve Gün 1 unutma FPR = `%0,055` korundu.
4. **Gün 2 Kırmızı Katman FP'lerinin (`48.620 / 950.853`) Kök Nedeni:** Yapılan kaynak IP / protokol teşhisinde Gün 2 Kırmızı FP'lerinin:
   - **`22.488`'i (`%46,3`)** doğrudan Gün 1 temiz penceresinde hiç görülmeyen 4 saldırgan makinenin (`175.45.176.0–3`) saldırılarıyla iç içe ürettiği `33.257` "benign" arka plan akışından,
   - Kalanların büyük kısmı ise 27 gün sonra ortaya çıkan yeni protokol (`ARP: 3.375`, `ICMP: 359`, `UNAS/OSPF: 1.414`) ve saldırı altındaki kurban sunucuların (`149.171.126.10–18`) yüksek bağlantı geçmişi gösteren yanıt trafiğinden kaynaklanmıştır.
   - `175.45.176.x` saldırgan alt ağı dışarıda bırakıldığında Gün 2 Kırmızı FPR `%5,11`'den **`%2,85`**'e düşmektedir. Ayrıca kesintisiz saldırı altındaki uzun dönem kaymalarda, saldırgan olmayan temiz kaynak IP'lerden izole bir kalibrasyon penceresi beslenmesi gelecek çalışma olarak FPR'yi daha da düşürebilir.

---

## 5. Tekrar Çalıştırma (Reproducibility)

```bash
# 1. UNSW-NB15 2 günlük ham akış dosyasını indir (183.4 MB, SHA-256 doğrulamalı)
python -m experiments.runners.download_unsw_nb15

# 2. 2 günlük bölme, 18 -> 64-32 -> 8 eğitim ve 4 profilli uçtan uca değerlendirme
python -m experiments.runners.evaluate_unsw_nb15_2days
```
