# ML methodology and limitations

1. Generate 10,500 synthetic windows across seven illustrative classes with a reproducible seed.
2. Give each simulated operating run its own `run_id`; hold out whole runs using `GroupShuffleSplit`, not randomly separated adjacent windows.
3. Fit a median imputer + Random Forest on the training groups only.
4. Fit an Isolation Forest using only the training group's normal rows.
5. Evaluate the classifier on held-out groups and persist the actual class report, weighted metrics, confusion matrix and feature importances.
6. Use the same feature column order for inference and expose the predicted condition and an uncalibrated class score, alongside the separate anomaly score.

## Before using real data

- Record known healthy and controlled abnormal runs at documented speed/load and stable sensor mounting.
- Label each run with a defensible ground truth; don't label data just because a model predicts a fault.
- Keep test sessions separate by run, day, device or other meaningful grouping.
- Check sensor conversion, calibration, missing values, drift, noise and feature units.
- Calibrate probabilities and operational thresholds with a representative validation set.
- Evaluate false negatives as well as false positives and ask a qualified person to review the fault taxonomy.
- Re-run held-out evaluation whenever training data, feature engineering or thresholds change.

The synthetic generator is a software demonstration only. Its classes represent patterns, and class names such as `misalignment_like` are not a guarantee of a physical root cause. Vibration alone generally cannot conclusively diagnose every failure mode.
