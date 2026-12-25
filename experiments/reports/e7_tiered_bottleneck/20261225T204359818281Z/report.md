# E7 — Balanced tiered M05 bottleneck comparison

Only unsealed development splits were evaluated. Adaptation stream and final test remain sealed.
All tiered alarm and anti-poisoning parameters are identical. Each model uses its own normal calibration scores.
Both architectures were trained afresh using the same preprocessing, training matrices, configuration and seed.
A single seed is not evidence of robustness across random initializations.

| Metric | k8 | k4 |
|---|---:|---:|
| recall_pct | 75.330683 | 97.340080 |
| precision_pct | 80.268022 | 84.559839 |
| accuracy_pct | 98.659989 | 99.365990 |
| f1 | 0.777210 | 0.905010 |
| roc_auc | 0.957357 | 0.956522 |
| pr_auc | 0.470111 | 0.445723 |
| average_precision | 0.470181 | 0.445773 |
| previous_fpr_pct | 0.264815 | 0.575028 |
| reference_fpr_pct | 0.592977 | 0.569138 |
| previous_fp | 280 | 608 |
| reference_fp | 2562 | 2459 |
| tp | 10422 | 13467 |
| fn | 3413 | 368 |
| ftp_recall_pct | 60.783573 | 99.811036 |
| ssh_recall_pct | 94.912667 | 94.013905 |
| activations | 5 | 5 |
| rejections | 50 | 50 |
| burst_freezes | 31 | 40 |
| stream_ms_per_record | 0.034964 | 0.035008 |

PR-05 development target (Monday): FPR <= 0.10%.
A lower FPR does not imply a better detector if recall or detection delay degrades.
The stream processing time excludes feature preparation and is not a live-network latency measurement.
No architecture is selected automatically; compare the trade-offs and repeat with additional seeds before making a final claim.
