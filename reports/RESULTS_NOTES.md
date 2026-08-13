# Reference run notes

Using the supplied CSVs and `random_state=42`, the internal validation comparison selected **Hist Gradient Boosting** by ROC-AUC.

Validation results from the reference run:

```text
        accuracy  precision  recall      f1  roc_auc  training_seconds
logreg    0.8946     0.9394  0.8703  0.9035    0.959            1.6568
rf        0.9927     0.9999  0.9871  0.9935    1.000            6.4965
hgb       0.9997     0.9999  0.9996  0.9997    1.000            3.8092
```

The supplied test file produced:

```text
{
  "accuracy": 0.5032777208189642,
  "precision": 0.4881156539996474,
  "recall": 0.9987538123503755,
  "f1": 0.6557500592123678,
  "roc_auc": 0.6988711814218466,
  "training_seconds": 4.072987794876099
}
```

The large difference between validation and test performance is worth discussing in the viva as a possible train/test distribution shift. Do not hide this result.

The single all-null row in the training CSV was removed by the notebook.
