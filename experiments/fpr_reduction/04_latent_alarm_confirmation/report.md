# L5: Latent Second-Stage Alarm Verification

**Run date:** 2026-12-27  
**Base:** C0 balanced adaptive E6, `model-9481ca0d87aa`  
**Runner/config:** `experiments/fpr_reduction/04_latent_alarm_confirmation/evaluate_latent_distance_l5.py`, `experiments/fpr_reduction/04_latent_alarm_confirmation/latent_distance_l5.json`  
**Data:** unsealed Monday `previous_distribution_test` and Tuesday `reference_validation`; `adaptation_stream` and `final_test` stayed sealed.

## Design

This is a second-stage alarm gate. C0 reconstruction scoring, causal tier confirmation, adaptation eligibility/update decisions, model activations, and tier-threshold updates run as before. The gate changes only the final emitted alarm for the configured tier(s): if C0 raised an alarm in a selected tier, retain it when its model-matched latent score exceeds a threshold; otherwise suppress it. This keeps C0 adaptation feedback independent of the latent filter.

Three detectors were evaluated separately: Ledoit-Wolf Mahalanobis, GMM-8, and K-Means-16. These model sizes were fixed from the earlier normal-validation-only L1–L4 study. Each detector was fit on `normal_training` re-encoded by the active encoder. Its cutoff was the 99.9th percentile of `normal_calibration` scores encoded by that same model. Whenever C0 activated a new model, allowed normal training and calibration records were re-encoded and the latent statistics/cutoff were associated with that exact model ID. The runner rejects any score segment without a matching model ID.

The four predefined variants are: L5a yellow only; L5b orange and orange-DDoS only; L5c yellow plus orange; L5d all tiers. Each method/split replay started from a fresh clone of the same original C0 bundle. The outputs retain every predeclared variant; no parameter was chosen using `reference_validation` labels.

## C0 replay check

The independent L5 runner reproduced C0 on Tuesday exactly: TP 13,677, FP 2,693, TN 429,364, FN 158; recall 98.8580%, precision 83.5492%, F1 0.905612, FPR 0.6233%; FTP recall 99.8614%, SSH recall 97.5072%. Monday reproduced 329 FP / 105,734 benign records (0.3112%). Adaptation had 225 drift events, 6 model activations, 45 rejections, 174 cooldown skips, 35 burst freezes, and 10 tier-threshold updates on Tuesday.

## Tuesday `reference_validation` comparison

Each row uses the same C0 baseline above. `Blocked FP` and `Lost TP` count C0 outcomes suppressed by the second stage. FPR is against 432,057 benign records.

| Detector | Variant | FPR | Recall | Precision | F1 | FTP recall | SSH recall | Blocked FP | Lost TP | ms/record |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mahalanobis | L5a yellow | 0.4335% | 73.42% | 84.43% | 0.7854 | 55.63% | 97.35% | 820 | 3,520 | 0.0349 |
| Mahalanobis | L5b orange | 0.3486% | 27.86% | 71.90% | 0.4016 | 48.43% | 0.17% | 1,187 | 9,823 | 0.0359 |
| Mahalanobis | L5c yellow+orange | 0.1588% | 2.41% | 32.75% | 0.0450 | 4.20% | 0.02% | 2,007 | 13,343 | 0.0370 |
| Mahalanobis | L5d all | **0.0856%** | 0.00% | 0.00% | 0.0000 | 0.00% | 0.00% | 2,323 | 13,677 | 0.0380 |
| GMM-8 | L5a yellow | 0.4342% | 73.42% | 84.41% | 0.7853 | 55.64% | 97.35% | 817 | 3,519 | 0.3522 |
| GMM-8 | L5b orange | 0.3689% | 53.92% | 82.39% | 0.6518 | 93.85% | 0.17% | 1,099 | 6,217 | 0.3532 |
| GMM-8 | L5c yellow+orange | 0.1798% | 28.49% | 83.53% | 0.4248 | 49.63% | 0.02% | 1,916 | 9,736 | 0.3542 |
| GMM-8 | L5d all | 0.1095% | 26.69% | 88.64% | 0.4102 | 46.51% | 0.00% | 2,220 | 9,985 | 0.3552 |
| K-Means-16 | L5a yellow | 0.4587% | 73.42% | 83.67% | 0.7821 | 55.63% | 97.35% | 711 | 3,520 | 0.0635 |
| K-Means-16 | L5b orange | 0.3701% | 27.86% | 70.68% | 0.3996 | 48.43% | 0.17% | 1,094 | 9,823 | 0.0644 |
| K-Means-16 | L5c yellow+orange | 0.2055% | 2.41% | 27.33% | 0.0444 | 4.20% | 0.02% | 1,805 | 13,343 | 0.0653 |
| K-Means-16 | L5d all | 0.1289% | 0.00% | 0.00% | 0.0000 | 0.00% | 0.00% | 2,136 | 13,677 | 0.0662 |

L5b GMM gave the best F1 among these runs (0.6518), while L5a preserved the most recall (73.42%). Neither approaches C0 recall 98.86%. Only L5d Mahalanobis reached the ≤0.10% FPR target; it lost every TP. No method/variant met both goals (FPR ≤0.10%, recall ≥95%).

On Monday, C0 had 329 FP and no attacks. L5a reduced this to 275–275 FP (54 blocked); L5b to 106–108 FP (221–223 blocked); L5c to 52–54 FP (275–277 blocked); L5d to 1–4 FP (325–328 blocked). Monday has no attack records, so it cannot establish recall preservation. Full split metrics are in `comparison.csv`.

## Alarm-layer results

C0 Tuesday layers were: red 899 alarms (565 FP, 334 TP), orange 11,060 (1,237 FP, 9,823 TP), orange-DDoS 60 (60 FP), yellow 4,351 (831 FP, 3,520 TP). For the GMM-8 results, L5a retained 15 of 4,351 yellow alarms, suppressing 817 FP and 3,519 TP. L5b retained 3,804 of 11,060 orange alarms and no orange-DDoS alarms; it suppressed 1,099 FP and 6,217 TP. L5c combined those effects, suppressing 1,916 FP and 9,736 TP. L5d additionally suppressed 553 red alarms (304 FP and 249 TP), for 2,220 FP and 9,985 TP suppressed overall. Per-method, per-variant tier details are in `metrics.json` and `tier_metrics.csv`.

## Red-preserving theoretical FPR floor

When red alarms are retained, even a perfect filter of every non-red benign alarm cannot reduce Tuesday FPR below the red-tier false alarms: **565 / 432,057 = 0.13077%**. This is already above the 0.10% target. On Monday the analogous floor is 52 / 105,734 = 0.04918%. Thus L5a–L5c cannot satisfy Tuesday FPR ≤0.10% while preserving all red alarms, regardless of latent detector quality. L5d can filter red too, but did not preserve enough attack recall.

## Latency and adaptation

Measured end-to-end second-stage latency per record on the Tuesday run was 0.0349–0.0380 ms for Mahalanobis, 0.3522–0.3552 ms for GMM-8, and 0.0635–0.0662 ms for K-Means-16. GMM is materially slower in this implementation. These values include the C0 stream plus latent second-stage scoring and model-matched statistic refresh work.

Adaptation statistics are identical across L5 variants within each method/split because filtering occurs after C0 has completed its decision/update logic. On Tuesday all methods had 225 drift events, 6 activations, 45 rejections, 174 cooldown skips, 35 burst freezes, and 10 tier-threshold updates. Monday each had 2 activations. The generated latent cutoff inventory contains distinct model IDs and calibration cutoffs for every encoder version encountered.

## Interpretation and limits

This follows the second-stage verification idea of ATLANTIDES, but is not ATLANTIDES itself. ATLANTIDES correlates input alarms with anomalies in service output traffic; this flow-only experiment uses latent anomaly evidence from the same flow features. It also is not a DAGMM or CAEAID implementation. DAGMM jointly trains its autoencoder and mixture density; CAEAID uses incremental contrast learning. Here the original E6 is frozen as the initial model, C0 may update it, and independent latent detectors are re-fit on normal data after each update.

The largest limitation is the severe TP loss from requiring a high (99.9th normal-calibration percentile) latent confirmation. Orange confirmation particularly removes SSH detections; yellow confirmation removes many FTP detections. The measured results do not support adding this gate to the C0 decision path under the requested recall goal.

## Data policy and reproduction

Only cached allowed matrices for `normal_training`, `normal_calibration`, `previous_distribution_test`, and `reference_validation` were read. `adaptation_stream` and `final_test` were not opened. Labels were used only after streaming for metrics and layer accounting. No existing source, config, report, output, model, or C0 logic was edited; the L0–L4 outputs were left untouched. New artifacts are under `artifacts/experiments/latent_distance_l5/`.

```powershell
.venv\Scripts\python.exe -m experiments.fpr_reduction.04_latent_alarm_confirmation.evaluate_latent_distance_l5
.venv\Scripts\python.exe -m pytest experiments/fpr_reduction/04_latent_alarm_confirmation/tests -q
```

## References

1. Bo Zong, Qi Song, Martin Renqiang Min, Wei Cheng, Cristian Lumezanu, Dae-ki Cho, and Haifeng Chen. “Deep Autoencoding Gaussian Mixture Model for Unsupervised Anomaly Detection.” *International Conference on Learning Representations (ICLR)*, Vancouver, Canada, 2018. https://openreview.net/forum?id=BJJLHbb0-
2. Zinuo Yin, Hongchang Chen, Hailong Ma, Tao Hu, and Luxin Bai. “CAEAID: An incremental contrast learning-based intrusion detection framework for IoT networks.” *Computer Networks*, vol. 262, article 111161, 2025. https://doi.org/10.1016/j.comnet.2025.111161
3. Damiano Bolzoni, Bruno Crispo, and Sandro Etalle. “ATLANTIDES: An Architecture for Alert Verification in Network Intrusion Detection Systems.” *Proceedings of the 21st Large Installation System Administration Conference (LISA ’07)*, pp. 141–152. USENIX Association, 2007. https://www.usenix.org/legacy/event/lisa07/tech/full_papers/bolzoni/bolzoni_html/
