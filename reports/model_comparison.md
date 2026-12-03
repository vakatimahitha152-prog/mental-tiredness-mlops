## Model comparison (5-fold CV on training set)

| model | val_r2 | val_r2_std | train_r2 | gap | val_rmse | train_time_s | latency_ms | size_mb | passed_overfit_filter | finalist | cost | champion |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ridge | 0.7641 | 0.006 | 0.7655 | 0.0014 | 5.9204 | 0.0866 | 4.7483 | 0.0055 | True | True | 0.0 | True |
| KNN | 0.6254 | 0.0058 | 0.6628 | 0.0374 | 7.4613 | 0.0513 | 5.8982 | 2.5689 | True | False | nan | False |
| DecisionTree | 0.4828 | 0.0175 | 0.5344 | 0.0516 | 8.7655 | 0.1157 | 4.5273 | 0.0147 | False | False | nan | False |
| RandomForest | 0.5995 | 0.017 | 0.65 | 0.0505 | 7.7119 | 0.9413 | 24.0312 | 0.9394 | False | False | nan | False |
| GradientBoosting | 0.7358 | 0.0084 | 0.7947 | 0.0589 | 6.2641 | 3.5849 | 4.3966 | 0.3054 | False | False | nan | False |
| HistGradientBoosting | 0.7357 | 0.0099 | 0.7962 | 0.0605 | 6.2653 | 0.2311 | 6.6118 | 0.1933 | False | False | nan | False |
