# M05/M06 False Positive Root Cause Analysis

**Scope:** `dengeli_adaptif_median` is primary; `tam_adaptif_median` is comparison; `uc_basamak_dengeli` is the same balanced tier configuration without adaptive tier threshold updates. Model adaptation remains enabled per the reference runner for all three profiles.

## Data and reproducibility

Only `normal_training`, `normal_validation`, `normal_calibration`, `previous_distribution_test`, and `reference_validation` were used. `adaptation_stream` and `final_test` were not opened or loaded. Existing model/config/pipeline code was not modified. All row/event/figure outputs are under `artifacts/experiments/m05_false_positive_analysis/`.

## Reference validation results

| Profile | TN | FP | TP | FN | FPR | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| uc_basamak_dengeli | 429,593 | 2,464 | 13,409 | 426 | 0.5703% | 84.4768% | 96.9209% |
| dengeli_adaptif_median | 429,364 | 2,693 | 13,677 | 158 | 0.6233% | 83.5492% | 98.8580% |
| tam_adaptif_median | 428,416 | 3,641 | 13,709 | 126 | 0.8427% | 79.0144% | 99.0893% |

The measured totals match the supplied reference values. On `previous_distribution_test`, balanced adaptive recorded 329 FP / 105,734 (0.3112%); full adaptive recorded 436 (0.4124%). The balanced adaptive `reference_validation` FPR is 0.6233%; full adaptive is 0.8427%. Both exceed the SRS target of 0.10%.

## Alarm tier analysis (balanced adaptive, reference validation)

| Tier | FP | FTP TP | SSH TP |
|---|---:|---:|---:|
| Red | 565 | 333 | 1 |
| Orange | 1,237 | 4,083 | 5,740 |
| Orange-DDoS | 60 | 0 | 0 |
| Yellow | 831 | 3,511 | 9 |

Orange contributes the most FPs, followed by Yellow and Red. Orange also provides the most attack detections, so tightening Orange is likely to affect recall. Orange-DDoS contributes relatively few FPs here.

## Traffic context

### Protocol FPR (benign denominator)

| Protocol number | FP | Total records | Benign denominator (FP + TN) | FPR |
|---:|---:|---:|---:|
| 6 | 1,557 | 245,764 | 231,929 | 0.6713% |
| 17 | 820 | 199,812 | 199,812 | 0.4104% |
| 0 | 316 | 316 | 316 | 100.0000% |

Protocol 0 has only 316 benign records and all 316 are FP; treat this as a small-group diagnostic, not a broad protocol conclusion. TCP and UDP carry most of the records and have lower but nonzero FPR.

### Coarsened service group FPR

| Service group | FP | Total records | Benign denominator (FP + TN) | FPR |
|---|---:|---:|---:|
| other | 1,031 | 94,962 | 94,962 | 1.0857% |
| https | 734 | 97,268 | 97,268 | 0.7546% |
| dns | 595 | 190,939 | 190,939 | 0.3116% |
| http | 239 | 45,694 | 45,693 | 0.5231% |
| ssh | 78 | 8,033 | 2,136 | 3.6517% |
| ftp | 16 | 8,996 | 1,059 | 1.5109% |

The `other` group has the largest FP count (1,031); SSH has the highest broad-bucket FPR (3.6517%, 78 FP / 2,136 benign rows), followed by FTP (1.5109%, 16 / 1,059). `other` is heterogeneous, so port-level output in `groups_*_dst_port.csv` is needed before proposing any service-conditioned behavior. SSH and FTP records here include both benign and labeled attack traffic; their FPR denominator is only benign rows.

The most frequent FP source addresses and each port/protocol/service group?s own denominator are preserved in row/group outputs. Source intensity can reflect dataset-specific repeated flows; it is not by itself evidence of a general production pattern. The record CSV also contains destination, port, duration/packet/byte/rate and connection-history input features, plus causal availability time for clustering and follow-up analysis.

## Score, threshold, drift, and adaptation

Balanced adaptive reconstruction-score quantiles (median / p90 / p99):

| Outcome | Median | P90 | P99 |
|---|---:|---:|---:|
| TN | 0.000201671 | 0.00375697 | 0.0139264 |
| FP | 0.0131845 | 0.170814 | 0.220035 |
| TP | 0.0161065 | 0.028221 | 0.0573647 |
| FN | 0.0063378 | 0.00986794 | 0.0240703 |

FP and TN overlap in their lower tails, while FP scores have a much heavier upper tail. This supports a score/calibration contribution, but it does not distinguish representation error from threshold or alarm confirmation effects.

In the balanced adaptive Tuesday stream, the pipeline logged 225 drift events, 6 model activations, 10 tier-threshold updates, and 35 burst freezes. The static-tier counterpart logged the same underlying model-adaptation policy but 0 tier-threshold updates. The balanced adaptive profile yielded +229 FPs and +268 TPs versus that static-tier run. This is a controlled profile comparison, but the two stateful streams can diverge after decisions; it is not proof that tier updates alone caused the difference.

Per-row records include the global active decision threshold, active bundle ID and the most recent high/mid/low threshold state mapped from the recorded causal threshold history. Event JSON contains drift, adaptation, freeze and threshold-update records. FPs occur in multiple tiers, including Red (which is based on the high score threshold), so adaptive tier threshold updates cannot explain all FPs.

## Feature and latent-space analysis

The largest mean squared per-feature residual gaps (FP minus TN) are: `protocol=UNKNOWN` (0.098964), `fwd_packets` (0.095398), `protocol=TCP` (0.093296), `packet_rate` (0.074808), `hist_src_15m_count` (0.054241). These are squared reconstruction-error components from the unchanged base autoencoder, not Integrated Gradients. The latent projection and row-level latent coordinates are exploratory; no latent-distance decision rule was applied. `service_fpr.png` and `service_fp.png` show per-port service counts and rates; `adaptation_events_vs_fp.png` overlays tier-threshold updates and model bundle transitions on hourly FP rate. Where model activations occur, the residual/latent fields are explicitly labeled as base-model diagnostics rather than a row-wise decomposition from each active model.

## Answers and next-step priorities

1. **Alarm levels:** Orange is the largest FP source; Yellow and Red follow. Per-tier TP/FTP/SSH counts are above.
2. **Normal traffic:** FP counts are spread across protocols and destination services. Broad service `other` leads count and rate here; destination-port and source tables show the finer distribution. Small groups should not be overinterpreted.
3. **Likely source:** Measured evidence implicates upper-tail score overlap plus tier confirmation and stateful adaptation behavior. The current run does not isolate AE, thresholding, alarm confirmation, or adaptation as the unique cause. The event chronology enables targeted follow-up, not causal proof.
4. **Protocol/service thresholds:** Worth testing as a hypothesis with minimum sample-size safeguards, normal-only calibration, and an independent chronological validation slice. Avoid deploying a rule based on the protocol-0 group alone.
5. **EVT:** A plausible threshold-tail experiment. Fit on normal calibration only, report tail uncertainty and stability, and compare at matched recall.
6. **Latent distance:** Exploratory only. Test its incremental separation and recall/FPR trade-off before adding it to decisions.
7. **Priority:** First examine high-residual benign groups and Orange/Yellow burst composition; then compare calibrated global, protocol, service and EVT thresholds on allowed normal data while maintaining attack recall. Keep FPR ?0.10% and recall as joint acceptance measures. The current profiles do not meet the FPR goal.

## Files

- Runner: `experiments/fpr_reduction/01_false_positive_analysis/analyze_m05_false_positives.py`
- Config: `experiments/fpr_reduction/01_false_positive_analysis/m05_false_positive_analysis.json`
- Record-level compressed CSVs, events, summary JSON, group CSVs and PNGs: `artifacts/experiments/m05_false_positive_analysis/`
- Feature-level reconstruction residuals are not Integrated Gradients.
