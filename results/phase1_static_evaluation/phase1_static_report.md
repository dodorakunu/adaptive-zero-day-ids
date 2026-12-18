# Faz 1 — Statik Anomali Tespit Prototipi Değerlendirme ve Ön Deney Raporu

**Tarih:** 2026-12-18  
**Dal / Commit:** `develop` (`ec1f72b`)  
**Ortam:** Windows (CPU), Python `3.13.17`, PyTorch `2.15.0`, NumPy `2.5.5`, Pandas `3.1.2`, Scikit-learn `1.9.1`, River `0.27.0`, Pytest `9.2.0`  
**Birim & Entegrasyon Test Durumu:** `43 / 43` test geçti (`0` uyarı, `16.20s`)  
**Veri Sızıntısı Politikası (SDD 9.1):** Bu rapordaki tüm eğitim, kalibrasyon ve ön deneyler yalnızca `normal_training`, `normal_validation`, `normal_calibration`, `previous_distribution_test` ve `reference_validation` kesitleri üzerinde gerçekleştirilmiştir. `adaptation_stream` (Çarşamba–Perşembe) ve `final_test` (Cuma) kesitlerine **dokunulmamıştır**.

---

## 1. Veri Seti EDA ve Kronolojik Oturum-Ayrık Bölme Özeti

**Kaynak Veri Seti:** CICIDS2017 (`data/raw/cicids2017/GeneratedLabelledFlows.zip`)  
**SHA-256:** `7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a`

### 1.1. Keşifsel Veri Analizi (EDA)
* **CSV Dosya Sayısı:** `8`
* **Toplam CSV Satırı:** `3.119.345` (`288.602` tamamen boş satır, `2.830.743` geçerli kayıt)
* **Dosya İçi Yinelenen Kayıt:** `203`
* **Sonsuz (`Inf`) Değer Sayısı:** `4.376`
* **Ayrıştırılamayan Zaman Damgası:** `0` (`original_cicids2017_capture_local_time` politikasıyla 1–5 arası AM/PM içermeyen öğleden sonra kayıtları düzeltildi)
* **Etiket Dağılımı (15 sınıf):** `BENIGN` (`2.273.097`), `DoS Hulk` (`231.073`), `PortScan` (`158.930`), `DDoS` (`128.027`), `DoS GoldenEye` (`10.293`), `FTP-Patator` (`7.938`), `SSH-Patator` (`5.897`), `DoS slowloris` (`5.796`), `DoS Slowhttptest` (`5.499`), `Bot` (`1.966`), `Web Attack – Brute Force` (`1.507`), `Web Attack – XSS` (`652`), `Infiltration` (`36`), `Web Attack – Sql Injection` (`21`), `Heartbleed` (`11`).

### 1.2. Yedi Kesitli Kronolojik ve Oturum-Ayrık Bölme (`data/manifests/cicids2017`)
* **Atanan Kayıt:** `2.827.897`
* **Dışlanan Satır:** `291.448` (`288.602` boş satır, `2.731` bölme sınırını kesen oturum satırı [`966` oturum], `115` negatif süreli satır)
* **Oturum Politikası:** Çift yönlü `(IP:Port) + Protocol`, `120 sn` hareketsizlik sınırı; sınır kesen oturumların tamamı dışlanır.

| Kesit | Zaman Aralığı (Capture-Local) | Kayıt Sayısı | Oturum Sayısı | Kullanım Amacı (SDD Tablo 16) |
| :--- | :--- | ---: | ---: | :--- |
| `normal_training` | `2017-07-03 08:55:58` – `12:02:54` | `253.668` | `167.022` | Ön işleme fit ve başlangıç AE eğitimi (salt BENIGN) |
| `normal_validation` | `2017-07-03 12:02:56` – `13:39:41` | `83.554` | `50.193` | Erken durdurma ve model seçimi (salt BENIGN) |
| `normal_calibration` | `2017-07-03 13:39:43` – `15:12:36` | `84.216` | `62.301` | Başlangıç karar eşiği $\tau_0$ kalibrasyonu (salt BENIGN) |
| `previous_distribution_test` | `2017-07-03 15:12:38` – `17:01:34` | `105.734` | `74.555` | Önceki normal dağılım koruması / aynı gün FPR testi |
| `reference_validation` | `2017-07-04 08:53:00` – `17:00:00` | `445.892` | `300.367` | Ön deney, hiperparametre ve aday doğrulama (Salı: BENIGN + FTP/SSH-Patator) |
| `adaptation_stream` | `2017-07-05 08:42:00` – `07-06 17:04:00` | `1.151.635` | `666.496` | Sıralı adaptasyon akışı (Faz 2/3 — bu raporda kullanılmadı) |
| `final_test` | `2017-07-07 08:59:00` – `17:02:00` | `703.198` | `494.322` | Nihai değerlendirme (dokunulmadı) |

---

## 2. Faz 1 Statik Prototip Eğitimi ve Artefakt Özeti

`scripts/train_static_prototype.py` ile `config/default.json` (`device=cpu`, `lr=0.001`, `batch_size=256`, `max_epochs=50`, `early_stopping_patience=5`, `threshold_quantile=0.999`, `seed=42`) kullanılarak ilk etkin paket oluşturuldu:

* **Aktif Paket (`bundle_id`):** `bundle-0560a7453ca2`
* **Ön İşleme (`preprocessing_id`):** `prep-35562fb9f5fd` (`SHA-256: 8a98f355...254accd`)
  * Kullanılan normal eğitim satırı: `253.634` (`34` yinelenen satır elendi, `0` temizleme reddi)
  * Giriş boyutu `d = 12`: `9` sayısal özellik + `3` one-hot protokol (`protocol=TCP`, `protocol=UDP`, `protocol=UNKNOWN`)
* **Model (`model_id`):** `model-36276c47d638` (`weights.npz SHA-256: 22000b23...e23a35`)
  * Mimari: `SymmetricAutoencoder` (`12 → 64 → 32 → 8 → 32 → 64 → 12`, ReLU gizli, doğrusal çıkış)
  * Eğitim: `18` epoch çalıştı (erken durdurma), en iyi epoch `13`, `best_val_loss = 0.0002177`, `final_train_loss = 0.0019937`
* **Eşik (`threshold_id`):** `thr-4f019a15503f` (`SHA-256: 5366b3dc...5c28a`)
  * Kalibrasyon örneği: `84.216` (`reliability_warning: null`, SDD Tablo 9'daki `≥ 10.000` koşulu sağlandı)
  * $\tau_0 = Q_{0.999} = 0.0184549$, izin verilen aralık $[0.5\tau_0, 2\tau_0] = [0.009227, 0.036910]$
  * $Q_{0.95} = 0.0005046$ (M05 güven eşiği), ADWIN üst sınırı $u = 0.0184549$
  * Kalibrasyon skorları: medyan `0.0000246`, ortalama `0.0002784`, maksimum `0.4372402`, kalibrasyon anomali oranı `%0,101`

### 2.1. Normal Eğitim Sayısal İstatistikleri (Ağır Kuyruk Gözlemi)

| Özellik | Medyan | Ortalama | Standart Sapma (`scale`) | Eksik (`Imputed`) |
| :--- | ---: | ---: | ---: | ---: |
| `duration_us` | `36.348` | `10.102.978` | `27.774.134` | `0` |
| `fwd_packets` | `2` | `14,73` | `1.288,58` | `0` |
| `bwd_packets` | `2` | `17,26` | `1.694,45` | `0` |
| `fwd_bytes` | `68` | `593,84` | `8.558,03` | `0` |
| `bwd_bytes` | `140` | `31.134,20` | `3.863.522,57` | `0` |
| `packet_rate` | `97,39` | `69.409,99` | `246.155,56` | `248` |
| `byte_rate` | `5.379,53` | `1.371.912,02` | `15.620.701,30` | `248` |
| `mean_pkt_len` | `59,71` | `103,65` | `161,68` | `0` |
| `flow_iat_mean` | `12.240,5` | `1.166.069,17` | `5.061.114,27` | `0` |

> Medyan ile standart sapma arasındaki `100× – 27.000×` uçurum, saf `StandardScaler` altında tipik akışların sıfır etrafında aşırı sıkışmasına ve $\tau_0$'ın medyan skorun `750` katına çıkmasına yol açmaktadır.

---

## 3. Faz 1 Statik Prototip Performans ve Gecikme Sonuçları

### 3.1. Kesit Bazlı Değerlendirme (`bundle-0560a7453ca2`, $\tau_0 = 0.0184549$)

| Kesit | Toplam / Geçerli | TN / FP / FN / TP | FPR | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `previous_distribution_test` (Pzt öğl., salt BENIGN) | `105.734 / 105.734` | `105.626 / 108 / 0 / 0` | **%0,102** | — | — | — | — |
| `reference_validation` (Salı: BENIGN + FTP/SSH-Patator) | `445.892 / 445.892` | `431.048 / 1.009 / 13.835 / 0` | **%0,234** | `0,000` | **%0,00** | `0,000` | `0,5943` |

### 3.2. Sınıf Bazlı Skor Dağılımı (`reference_validation` & `previous_distribution_test`)

| Kesit / Sınıf | Kayıt | Tahmin Anomali | Oran / Recall | `p50` | `p95` | `p99` | `p99.9` | `max` |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pzt Öğl. — `BENIGN` | `105.734` | `108` | %0,102 | `0.000024` | `0.000518` | `0.001847` | `0.019130` | `5.8809` |
| Salı — `BENIGN` | `432.057` | `1.009` | %0,234 | `0.000023` | `0.000625` | `0.002747` | **`0.118677`** | `1315.2250` |
| Salı — `FTP-Patator` | `7.938` | `0` | %0,000 | `0.000457` | `0.000919` | `0.000934` | `0.000949` | `0.005432` |
| Salı — `SSH-Patator` | `5.897` | `0` | %0,000 | `0.000083` | `0.000556` | `0.000625` | `0.001228` | `0.001542` |

### 3.3. CPU İşlem Gecikmesi Ölçümleri (PR-08 & PR-10 Ön Kontrolü)

| Kesit | Toplu Ön İşleme (`ms/kayıt`) | Model Çıkarım `batch=1024` (`ms/kayıt`) | Model Çıkarım `batch=128` (`ms/kayıt`) | Tekil Uçtan Uca `batch=1` (`ms/kayıt`) |
| :--- | :---: | :---: | :---: | :---: |
| `previous_distribution_test` | `0.01514` | **`0.000915`** | **`0.005079`** | `0.46117` |
| `reference_validation` | `0.01468` | **`0.000723`** | **`0.003434`** | `0.41752` |

> SRS PR-08 hedefi (`≤ 0,010 ms/kayıt` ortalama model çıkarım süresi) CPU üzerinde `batch=128` ve `batch=1024` modlarında rahatça karşılanmaktadır. Tekil `batch=1` çıkarımda Python/PyTorch çağrı yükü baskın olduğundan Faz 3 akış hattında SDD 4.7'de önerilen `micro-batch (≤ 128 kayıt / 5 ms)` tasarımı kritik önem taşımaktadır.

### 3.4. Örnek Kayıt İzleri (Salı `reference_validation`)

| Kayıt Kimliği (`Tuesday-WorkingHours.pcap_ISCX.csv`) | Gerçek Sınıf | Öne Çıkan Ham Değerler | En Yüksek Karesel Hata Üreten Özellik | MSE Skoru $s(x)$ | Karar ($\tau_0 = 0.01845$) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `:24673` | `BENIGN` (medyan) | TCP, `dur=1.06s`, `fwd=9`, `bwd=6`, `pkt_len=243` | `flow_iat_mean` (`sq_err=0.000090`) | `0.000023` | `normal` |
| `:11384` | `BENIGN` (FP) | TCP, `dur=119.8s`, `fwd=1219`, `bwd=1836`, `bwd_B=3.17MB` | `flow_iat_mean` (`0.2576`), `bwd_packets` (`0.1854`) | `0.082079` | `anomaly` (FP) |
| `:66168` | `FTP-Patator` (FN) | TCP, `dur=4.02s`, `fwd=6`, `bwd=6`, `fwd_B=30`, `bwd_B=76` | `duration_us` (`sq_err=0.002215`) | `0.000457` | `normal` (FN) |
| `:167595` | `SSH-Patator` (FN) | TCP, `dur=119.8s`, `fwd=16`, `bwd=16`, `fwd_B=1304`, `bwd_B=2153` | `duration_us` (`sq_err=0.000332`) | `0.000083` | `normal` (FN) |

---

## 4. Kök Neden Teşhisi

Faz 1 statik prototipinin Salı saldırılarında `%0` yakalama oranında kalmasının dört teknik nedeni saptanmıştır:

1. **Ağır Kuyruk + Saf `StandardScaler` Ezilmesi:** Nadir büyük normal dosya transferleri standart sapmayı ve $Q_{0.999}$ eşiğini aşırı büyütürken, tipik akış ve saldırıların sayısal değerlerini sıfır etrafına sıkıştırmaktadır.
2. **Aşırı Geniş Darboğaz (`12 → 8`):** Girişin 3 boyutu one-hot protokol olduğundan etkin serbestlik derecesi ~10, gizil boyut ise `8`'dir. Model normal manifold yerine neredeyse birim fonksiyonu (identity mapping) öğrenmiş, hiç görmediği `SSH-Patator` akışını bile `0.000083` MSE ile yeniden oluşturmuştur.
3. **Tek-Akış Temsilinin Brute-Force Kısıtı:** `FTP-Patator` ve `SSH-Patator`, tek bir TCP bağlantısı düzeyinde normal kullanıcı oturumlarına çok benzemektedir; asıl ayırt edici sinyal, aynı hedef servise kısa aralıklarla tekrarlanan bağlantı yoğunluğudur (SDD Ref [4] Kitsune yaklaşımı).
4. **Doğal Kavram Kayması (Pazartesi → Salı):** `BENIGN` $Q_{0.999}$ skoru Pazartesi öğleden sonra `0.0191` (`FPR = %0,102`) iken Salı günü `0.1187`'ye (`6,4×`), `FPR` ise `%0,234`'e (`2,3×`) yükselmiştir.

---

## 5. Kontrollü Ön Deneyler — Ablasyon Çalışması (SDD 11.4)

Tüm deneyler yalnızca `normal_training` / `normal_validation` / `normal_calibration` ile eğitilip kalibre edilmiş; `previous_distribution_test` ve `reference_validation` üzerinde karşılaştırılmıştır (`seed=42`, `final_test` kullanılmadı).

### 5.1. Deney Sonuçları Karşılaştırması

| Kod | Özellik Kümesi & Ön İşleme | Mimari (`d → hidden → k`) | Salı ROC-AUC | Salı PR-AUC | Pzt Öğl. FPR (`Q99.9`) | Salı Normal FPR (`Q99.9`) | Salı Recall (`Q99.9`) | Salı F1 (`Q99.9`) | Salı Recall (`Q99.0`) | Salı F1 (`Q99.0`) | Çıkarım `b=128` (`ms`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | 10 temel, ham `Standard` (`b=256`, 30 ep) | `12 → 64-32 → 8` | `0.6700` | `0.0578` | %0,11 | %0,23 | %0,00 | `0.0000` | %0,02 | `0.0003` | `0.0034` |
| **B** | 10 temel, `log1p` + `Standard` | `12 → 64-32 → 8` | `0.7816` | `0.0903` | %0,08 | %0,49 | %0,00 | `0.0000` | %0,12 | `0.0014` | — |
| **C** | 10 temel, `log1p` + `Standard`, dar darboğaz | `12 → 32-16 → 3` | `0.7597` | `0.1494` | %0,07 | %0,24 | %0,02 | `0.0004` | %13,72 | `0.1646` | — |
| **D** | 56 davranışsal, `log1p` + `Standard` | `59 → 64-32 → 8` | `0.7686` | `0.0856` | %0,09 | %1,22 | %0,14 | `0.0020` | %0,20 | `0.0024` | `0.0062` |
| **E** | 56 davranışsal, `log1p` + `MinMax` | `59 → 64-32 → 8` | `0.7500` | `0.0665` | %0,06 | %0,22 | %0,00 | `0.0000` | %0,15 | `0.0015` | `0.0041` |
| **F** | 56 davranışsal, `log1p` + `Standard` | `59 → 64-32 → 4` | `0.7989` | `0.0899` | %0,09 | %1,32 | %0,01 | `0.0001` | %0,10 | `0.0012` | `0.0042` |
| **G** | 56 davranışsal, `log1p` + `MinMax` | `59 → 64-32 → 4` | `0.7689` | `0.0995` | %0,07 | %1,45 | %0,00 | `0.0000` | %0,02 | `0.0002` | `0.0053` |
| **W1** | **10 temel + 10 nedensel pencere**, `log1p` + `Standard` | `22 → 64-32 → 8` | `0.9477` | `0.4035` | %0,07 | %0,29 | %6,72 (`FTP %11,4`) | `0.1162` | **%54,61** (`FTP %88,2`) | `0.4678` | `0.0035` |
| **W2** | **10 temel + 10 nedensel pencere**, `log1p` + `Standard` | `22 → 64-32 → 4` | `0.9662` | `0.3501` | %0,06 | %0,41 | %1,45 (`SSH %2,0`) | `0.0253` | %53,34 (`SSH %35,6`) | `0.4659` | `0.0042` |
| **W3** | **10 temel + 10 nedensel pencere**, `log1p` + `Standard` | **`22 → 32-16 → 3`** | **`0.9779`** | **`0.5758`** | **%0,05** | %0,31 | **%24,70** (`FTP %43,0`, `Prec %71,7`) | **`0.3674`** | %48,75 (`FTP %66,0`, `SSH %25,5`) | **`0.4779`** | **`0.0033`** |

### 5.2. Nedensel Kayan Pencere Özelliklerinin Ayrıştırıcılığı (Kayıt Sayısı Tabanlı: `W=200` ve `W=1000`)

Pazartesi (`1 sn`) ve Salı–Cuma (`1 dk`) zaman damgası hassasiyet farkından etkilenmemesi ve `event_time=None` akışlarında da çalışabilmesi için kayan pencere **kayıt sayısı tabanlı** (`O(1)` kuyruk) tasarlanmıştır. Ham IP/port değerleri modele verilmemiş, yalnızca pencere anahtarı olarak kullanılmıştır. `445.892` Salı kaydının pencere hesabı toplam `5,7 sn` (`~0,013 ms/kayıt`) sürmüştür.

| Pencere Özelliği | Pzt Kalibrasyon (`p50 / p95`) | Salı `BENIGN` (`p50 / p95`) | Salı `FTP-Patator` (`p50 / p95`) | Salı `SSH-Patator` (`p50 / p95`) |
| :--- | :---: | :---: | :---: | :---: |
| `win_src_dst_port_cnt_200` | `8.0 / 105.0` | `4.0 / 134.0` | **`65.0 / 125.0`** | **`47.0 / 93.0`** |
| `win_src_dst_cnt_200` | `9.0 / 105.0` | `6.0 / 134.0` | **`65.0 / 125.0`** | **`47.0 / 93.0`** |
| `win_src_uniq_dports_200` | `3.0 / 5.0` | `2.0 / 6.0` | **`1.0 / 1.0`** | **`1.0 / 1.0`** |
| `win_src_dst_port_cnt_1000` | `14.0 / 316.0` | `6.0 / 261.0` | **`87.0 / 228.0`** | **`84.0 / 189.0`** |
| `win_src_svc_concentration_200` | `0.5 / 1.0` | `0.7 / 1.0` | **`1.0 / 1.0`** | **`1.0 / 1.0`** |
| `win_svc_dur_dev` | `1.0 / 5.7` | `0.4 / 5.7` | **`5.9 / 8.8`** | **`6.0 / 7.4`** |
| `win_svc_pktlen_dev` | `0.1 / 2.3` | `0.1 / 2.9` | `0.2 / 0.3` | **`2.3 / 2.7`** |

---

## 6. SDD / SRS Ön Doğrulama Durumu ve Faz 2 Aksiyonları

| Gereksinim | Hedef | Faz 1 / Ön Deney Gözlemi | Durum |
| :--- | :--- | :--- | :--- |
| **FR-01 – FR-10, FR-23** | Veri okuma, M02 ön işleme, M03 AE eğitim/skor, M06 başlangıç eşiği, M10 paket | `43/43` test + gerçek CICIDS2017 (`2,83M` kayıt) üzerinde uçtan uca doğrulandı | **Karşılandı** |
| **PR-03** | `ROC-AUC ≥ 0,96` | Mevcut 10 özellikte `0.594`; `W3` (10 temel + 10 pencere) ile **`0.9779`** | **Ön deneyde sağlandı** |
| **PR-05** | `FPR ≤ %0,1` | Pazartesi öğleden sonra (`previous_distribution_test`): `A: %0,102`, **`W3: %0,046`**; Salı drift sonrası `%0,234 – %0,312` | **Aynı dağılımda sağlandı; drift sonrası Faz 2 adaptif eşik gerekli** |
| **PR-08** | Çıkarım `≤ 0,010 ms/kayıt` | CPU `batch=128`: `0.0033 – 0.0051 ms/kayıt`, `batch=1024`: `0.00070 – 0.00092 ms/kayıt` | **Karşılandı** |
| **PR-02** | `Recall ≥ %98`, `F1 ≥ 0,94` | Salı brute-force kesitinde statik `W3` henüz `Q99.9`'da `%24,7` (`Q99`'da `%48,8`); çok-günlü saldırılar ve Faz 2 adaptasyon ile tekrar değerlendirilecek | **Açık (Faz 2/3)** |
| **DC-01, DC-02, DC-06, DC-07, DC-08** | Yerel CPU çalışma, uyumluluk ve bütünlük kontrolleri | Tamamen yerel CPU üzerinde doğrulandı; SHA-256 + `allow_pickle=False` aktif | **Karşılandı** |
| **QA-01, QA-05, QA-09, QA-14** | Hata yalıtımı, yeniden başlatma, bütünlük ve rollback | Birim/entegrasyon testleriyle doğrulandı (`save_threshold` `created_at` idempotency ve `history` kenar durumu Faz 2 öncesi düzeltilmeli) | **Büyük ölçüde karşılandı** |

### Faz 2'ye Geçiş İçin Önerilen Teknik Adımlar
1. **Ön Düzeltmeler (M06 / M10):** `BundleStore.save_threshold` idempotency kontrolünden `created_at` dışlanmalı; `activate_bundle` geçmiş listesinde aktif paketin tekrar yer alması engellenmeli; E3 (adaptif model + sabit eşik) için yeni `model_id`'ye bağlı `fixed_carryover` eşik kaydı desteklenmeli.
2. **M02 / M03 Güncellemesi (SDD 11.4 Kararı):** `log1p` sayısal dönüşümü, `O(1)` nedensel kayan pencere özellik çıkarıcı (`W=200`, `W=1000`, `feature_schema_version="cicids2017-v2"`) ve yapılandırılabilir darboğaz genişliği (`latent_dim`, `hidden_dims`) eklenerek statik temel model `ROC-AUC ~ 0.98` düzeyine taşınmalı.
3. **Faz 2 Modül Geliştirme Sırası:** `M08 (SQLite WAL + güvenli dışa aktarım)` → `M04 (River ADWIN + 2-pencere doğrulama)` → `M06 (EMA + ±%10 + [0.5τ₀, 2τ₀] adaptif eşik)` → `M05 (ReplayBuffer + seçici havuz + Tablo 8 kabul politikası)` → `M07 (PyTorch Autograd Integrated Gradients)` → `Birleşik Adaptif Hat (E1–E4)` ve `tests/scenarios/` testleri.
