# Experiment 05: EVT based adaptive thresholds

## Goal and protocol

This experiment compares normal calibration quantiles (E1) with static Peaks Over Threshold / Generalized Pareto Distribution thresholds (E2), then evaluates a causal adaptive POT threshold (E3). The existing C0 M05 model adaptation and burst freeze logic are retained. Thresholds are fitted from `normal_calibration`; labels are read only after stream decisions for metric calculation. The runner only loads the cached allowed matrices and metadata. `adaptation_stream` and `final_test` remain sealed.

The run is conditional on reproducing C0 first. The recorded reproduction matched the reference: Monday FPR 0.3112%; Tuesday FPR 0.6233%, recall 98.8580%, F1 0.9056%, with 13,677 detected attacks (FTP 7,927; SSH 5,750). See `artifacts/experiments/fpr_reduction/05_evt_thresholds/c0_reproduction.json`.

## Methods

- **E1:** empirical upper quantiles for risk profiles A and B. Thresholds are recalibrated after every activated encoder using normal calibration.
- **E2:** GPD fits at POT quantiles 0.90, 0.95, 0.975, and 0.99, for both risk profiles. If the fit is unstable, has fewer than 50 tail samples, or cannot support the requested tail probability, it falls back to E1 thresholds and records the reason. Each fit is rebound to the active encoder with normal calibration.
- **E3:** profile A, POT quantile 0.95. Threshold updates use only past unlabelled records accepted as reliable normal candidates. The current decision is made before any update. On every activated model, normal calibration is scored again with the new encoder and the online buffer is reset before the next record.

Risk profile A uses low/mid/high tail risks 1.0%/0.5%/0.2%. Profile B uses 0.5%/0.2%/0.1%. Tier thresholds preserve low ≤ mid ≤ high. The online reliable-normal buffer is selected by the existing alarm outcome, so it is subject to selection bias; results should be read as this causal policy's measured behavior, not as an unbiased estimate of the full normal distribution.

## Reference validation results

The encoder-aligned final run is in `artifacts/experiments/fpr_reduction/05_evt_thresholds/encoder_rebound/metrics.json`; its compact table is `encoder_rebound/comparison.csv`. The earlier first pass remains intact in the parent artifact directory. The main comparison below gives the C0 reproduction separately because its FPR/recall are from the established C0 run, while the candidates report reference-validation stream metrics.

| Candidate | FPR | Recall | Precision | F1 | FTP recall | SSH recall | ms/record |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 reference | 0.6233% (Tuesday) | 98.8580% | — | 90.5612% | 99.861% | 97.507% | recorded in C0 artifact |
| E1 A | 0.4423% | 47.900% | 77.618% | 59.241% | 50.743% | 44.073% | 0.0326 |
| E2 POT .90 A | 0.3865% | 41.764% | 77.578% | 54.297% | 50.655% | 29.795% | 0.0324 |
| E2 POT .95 A | 0.3807% | 42.089% | 77.973% | 54.668% | 50.655% | 30.558% | 0.0322 |
| E2 POT .975 A | 0.3877% | 44.828% | 78.736% | 57.130% | 50.693% | 36.934% | 0.0318 |
| E2 POT .99 A | 0.4423% | 47.900% | 77.618% | 59.241% | 50.743% | 44.073% | 0.0322 |
| E1 B | 0.2229% | 26.982% | 79.493% | 40.289% | 44.545% | 3.341% | 0.0313 |
| E2 POT .90 B | 0.1919% | 7.915% | 56.913% | 13.897% | 11.665% | 2.866% | 0.0320 |
| E2 POT .95 B | 0.1784% | 7.749% | 58.166% | 13.675% | 11.464% | 2.747% | 0.0320 |
| E2 POT .975 B | 0.1743% | 7.770% | 58.807% | 13.727% | 11.640% | 2.561% | 0.0278 |
| E2 POT .99 B | 0.1754% | 27.951% | 83.611% | 41.896% | 46.548% | 2.917% | 0.0283 |
| E3 adaptive A | 40.1206% | 99.718% | 7.372% | 13.729% | 100.000% | 99.339% | 0.0704 |

FPR values above are reference-validation normal-row FPR. Candidate decisions have substantially lower recall than C0 in most static settings. E3's online threshold update became too permissive on this stream: its recall was high but precision fell sharply. None satisfies both FPR ≤ 0.10% and recall ≥ 95% on this validation stream. C0 remains the best recall reference; the experiment did not improve the requested joint target.

## Alarm layers and adaptation

Per-candidate red/orange/orange-DDoS/yellow/normal counts and TP/FP are recorded under each candidate's `alarm_layers` field. C0's established values are available in its prior tiered report and reproduction artifact. The artifact also records per-run drift events, model activations, rejections, cooldown skips, burst freezes, thresholds and threshold history. E3 adds online buffer and fallback counts. Each candidate's `threshold_model_ids` records encoder bindings. Since threshold decisions affect the confirmation stream, candidate runs preserve the C0 adaptation implementation and safeguards, but their update outcomes can differ from C0.

Previous-distribution test results are included in the final metrics JSON and CSV as benign-only measurements. FTP/SSH recalls are under `attack_type_results` for each reference-validation candidate.

## Limitations and status

The E3 trusted-normal rule conditions on the live alarm result and score, which may truncate the observed tail. Rebinding corrects encoder mismatch, while the online buffer is cleared after each activation; this avoids mixing scores from distinct encoders. C0 reproduction succeeded and all 22 E1/E2/E3 stream runs completed. The EVT approaches did not meet the joint FPR/recall target.

The implementation is inspired by Peaks Over Threshold stream anomaly detection, but is not a one-to-one implementation of SPOT. The final run uses `normal_calibration`, `previous_distribution_test`, and `reference_validation` only.

## Literature

Siffer, A., Fouque, P.-A., Termier, A., & Largouët, C. (2017). “Anomaly Detection in Streams with Extreme Value Theory.” *Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1067–1075. DOI: [10.1145/3097983.3098144](https://doi.org/10.1145/3097983.3098144).

## Run

```powershell
python -m experiments.fpr_reduction.05_evt_thresholds.run_evt_thresholds --help
python -m experiments.fpr_reduction.05_evt_thresholds.run_evt_thresholds
```
