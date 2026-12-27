# Context-Aware Adaptive Tiered Threshold Experiment (C0-C3)

## Scope and data separation

C0 re-runs the balanced adaptive median reference. C1 uses protocol-encoded thresholds, C2 service thresholds, and C3 protocol/service pair thresholds. The E6 bundle `bundle-e6-connection-history-log1p`, its initial AE weights, three-tier alarm rules, model adaptation config, anti-poisoning checks, and burst-freeze settings were reused. The model was not retrained.

All context threshold selection used only `normal_calibration` (84,216 normal flows). Performance was measured separately on `previous_distribution_test` (Monday benign) and `reference_validation` (Tuesday benign + FTP/SSH attacks). `adaptation_stream` and `final_test` were not opened or loaded. Labels were used after streaming for metrics only. Threshold selection and performance evaluation were kept separate.

Minimum context calibration count was set to 10,000 before evaluation. Smaller groups used the global C0 calibration thresholds. Context thresholds were estimated from normal-only empirical score quantiles q=(0.89, 0.98, 0.9995) and repaired only for strict order if tied. During the stream they were not learned from current labels or scores. Existing globally gated M05 tier-threshold updates were applied as per-tier multiplicative scale ratios to context thresholds; burst freeze stayed enabled.

Protocol mapping follows the model's one-hot categories: raw 6 = TCP, raw 17 = UDP, all others including raw 0 = UNKNOWN. Protocol 0/UNKNOWN was scored and passed to the tier confirmer; it was never forced to normal. Service mapping follows destination port: FTP (20/21), SSH (22), DNS (53), HTTP (80/8080), HTTPS (443), otherwise other.

## Tuesday results (`reference_validation`)

| Scenario | TN | FP | TP | FN | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | 429,364 | 2,693 | 13,677 | 158 | 99.3606% | 83.5492% | 98.8580% | 90.5612% | 0.961792 | 0.6233% |
| C1 | 428,715 | 3,342 | 10,128 | 3,707 | 98.4191% | 75.1893% | 73.2056% | 74.1842% | 0.962160 | 0.7735% |
| C2 | 427,714 | 4,343 | 13,478 | 357 | 98.9459% | 75.6299% | 97.4196% | 85.1529% | 0.961793 | 1.0052% |
| C3 | 427,236 | 4,821 | 13,478 | 357 | 98.8387% | 73.6543% | 97.4196% | 83.8862% | 0.961793 | 1.1158% |

C0 exactly reproduces the supplied balanced reference: recall 98.8580%, F1 90.5612%, Tuesday FPR 0.6233%. The <=0.10% FPR goal is missed in all scenarios. C1 reduces recall by 25.6523 percentage points versus C0 and also increases FPR. C2 and C3 keep recall closer to C0 but increase FPR by 0.3819 and 0.4925 percentage points respectively.

## Monday benign FPR

| Scenario | FP / benign records | FPR |
|---|---:|---:|
| C0 | 329 / 105,734 | 0.3112% |
| C1 | 883 / 105,734 | 0.8351% |
| C2 | 1,044 / 105,734 | 0.9874% |
| C3 | 1,051 / 105,734 | 0.9940% |

## Attack-family recall

| Scenario | FTP recall | SSH recall |
|---|---:|---:|
| C0 | 99.8614% | 97.5072% |
| C1 | 59.1207% | 92.1655% |
| C2 | 99.8614% | 94.1326% |
| C3 | 99.8614% | 94.1326% |

## Alarm tier FP and TP counts

| Scenario | Tier | FP | TP |
|---|---|---:|---:|
| C0 | red | 565 | 334 |
| C0 | orange | 1,237 | 9,823 |
| C0 | orange_ddos | 60 | 0 |
| C0 | yellow | 831 | 3,520 |
| C1 | red | 825 | 3 |
| C1 | orange | 1,400 | 7,350 |
| C1 | orange_ddos | 45 | 20 |
| C1 | yellow | 1,072 | 2,755 |
| C2 | red | 429 | 333 |
| C2 | orange | 2,445 | 9,612 |
| C2 | orange_ddos | 65 | 8 |
| C2 | yellow | 1,404 | 3,525 |
| C3 | red | 1,053 | 333 |
| C3 | orange | 2,390 | 9,612 |
| C3 | orange_ddos | 72 | 8 |
| C3 | yellow | 1,306 | 3,525 |

C1's protocol-specific thresholds particularly reduce FTP recall (59.1207%). C2/C3 retain FTP recall at 99.8614% but SSH recall falls to 94.1326%. Changes are reported as measured; no scenario is tuned on `reference_validation` to force the FPR target.

## Adaptation counts and cost

| Scenario | Drift events | Model activations | Tier threshold updates | Burst freezes |
|---|---:|---:|---:|---:|
| C0 | 225 | 6 | 10 | 35 |
| C1 | 226 | 9 | 12 | 22 |
| C2 | 225 | 7 | 10 | 34 |
| C3 | 225 | 7 | 10 | 35 |

| Scenario | Mean stream latency (ms/record) | Peak process RSS (MiB) | Peak RSS increase during stream (MiB) |
|---|---:|---:|---:|
| C0 | 0.0253 | 904.7 | 35.4 |
| C1 | 0.0495 | 1100.2 | 134.9 |
| C2 | 0.0553 | 1110.1 | 61.5 |
| C3 | 0.0565 | 1127.4 | 59.6 |

RSS was sampled with psutil every 20 ms and is process-level; peak increase is the observed stream-phase delta. Latencies are measured separately for each data split and the table shows Tuesday. The policies/settings stayed fixed, but confirmation outcomes change which bursts are frozen and which global tier updates occur; this is expected stateful feedback, not a change in M05 policy.

## Context coverage and UNKNOWN handling

| Scenario | Protocol-0 records | Protocol-0 alarms | Evaluation rows using global fallback |
|---|---:|---:|---:|
| C0 | 316 | 316 | 0 |
| C1 | 316 | 316 | 316 |
| C2 | 316 | 288 | 17029 |
| C3 | 316 | 316 | 26228 |

C1 calibration had TCP=40,409, UDP=43,796, UNKNOWN=11; UNKNOWN fell back to global because it was below 10,000. Thus all 316 Tuesday protocol-0 records used fallback and were still processed, with 316 alarms. C2 fell back for FTP (214 calibration records) and SSH (540); C3 fell back for the sparse TCP/FTP, TCP/SSH, UDP/other, and UNKNOWN/other pairs. Full group counts and FPRs are in the `groups_C*_*.csv` files. Context fallback is explicit, not a normal classification.

## Interpretation and risk

- **C1:** Protocol-level empirical tails differ across the two high-volume protocol groups. The resulting tier confirmation behavior loses many FTP detections while not reducing Tuesday FPR; protocol bucketing alone does not solve the FP problem here.
- **C2:** Service thresholds preserve most attack recall but increase false alarms. Several service groups have less than 10,000 normal calibration records and therefore fall back to global; `other` remains a broad, mixed bucket.
- **C3:** Pair groups are sparse and create more fallback, while FPR is highest of the three context candidates. This suggests the interaction of high empirical quantiles with sparse/heterogeneous groups is not beneficial in this run.
- **Attack normalization risk:** Current design never admits online scores into group calibration and labels never enter the stream. However, attacks that share a service/protocol context can still sit below a context threshold and look normal. C1's FTP recall loss demonstrates that risk. Adaptive global scaling can also move context thresholds; it is gated by the unchanged anti-poisoning and burst-freeze policy, but it is not a guarantee against every poisoning scenario.
- **Conclusion:** Do not promote C1-C3 based on this experiment. C0 remains the strongest FPR/recall trade-off among these four, although it misses the FPR target. Further work should investigate a different normal-only calibration strategy with independent chronological validation, without selecting thresholds on the attack-bearing reference set.

## Artifacts

- Runner: `experiments/fpr_reduction/02_context_aware_thresholds/run_context_aware_thresholds.py`
- Config: `experiments/fpr_reduction/02_context_aware_thresholds/context_aware_threshold_c1_c3.json`
- Metrics and row-level/group CSVs: `artifacts/experiments/context_aware_threshold_c1_c3/`
