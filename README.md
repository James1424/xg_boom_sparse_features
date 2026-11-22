# Boom Momentum XGBoost Classifier

This project builds a clean monthly momentum panel and trains an XGBoost classifier to identify stocks with future 1–3 month boom potential.

The project intentionally removes noisy cross-sectional/categorical features: `rank_*`, `pct_*`, `sector_group`, `industry_group`, `theme`, `universe_tag`, `market_cap`, and `size_bucket`. The model is forced to learn momentum shape, especially 4/5/6-month momentum, plus a small number of trend, pullback, volatility, volume, and QQQ regime features.

## Pipeline
```bash
pip install -r requirements.txt
python src/download_data.py
python src/build_clean_panel.py
python src/check_panel.py
python src/train_boom_classifier.py
python src/backtest_boom_strategy.py
python src/update_readme.py
```

## Target
```text
future_max_return_1_3m = max(future_return_1m, future_return_2m, future_return_3m)
boom_label = 1 if future_max_return_1_3m is in the monthly top 10%, otherwise 0
```

## Clean panel summary
| metric      | value      |
|:------------|:-----------|
| rows        | 5993       |
| columns     | 63         |
| tickers     | 54         |
| months      | 131        |
| first_month | 2016-01-31 |
| last_month  | 2026-11-30 |

## Train / validation / test metrics
| dataset   |   rows |   months |   positive_rate |    auc |   pr_auc |   accuracy_at_0_5 |   precision_at_0_5 |   recall_at_0_5 |   precision_at_top3_monthly |   precision_at_top5_monthly |   precision_at_top10_monthly |   top3_future_return_1m |   top3_future_return_2m |   top3_future_return_3m |   top3_future_max_return_1_3m |   top_decile_future_max_return |   bottom_decile_future_max_return |   top_minus_bottom_spread |
|:----------|-------:|---------:|----------------:|-------:|---------:|------------------:|-------------------:|----------------:|----------------------------:|----------------------------:|-----------------------------:|------------------------:|------------------------:|------------------------:|------------------------------:|-------------------------------:|----------------------------------:|--------------------------:|
| train     |   3253 |       84 |          0.1039 | 0.9842 |   0.8827 |            0.9164 |             0.5569 |          0.9556 |                      0.881  |                      0.7    |                       0.3952 |                  0.1318 |                  0.2511 |                  0.3554 |                        0.4108 |                         0.393  |                            0.0734 |                    0.3196 |
| valid     |   1247 |       24 |          0.1051 | 0.6881 |   0.2197 |            0.6937 |             0.1723 |          0.5038 |                      0.25   |                      0.2417 |                       0.2208 |                  0.0494 |                  0.096  |                  0.1591 |                        0.3108 |                         0.2973 |                            0.0943 |                    0.203  |
| test      |   1078 |       20 |          0.1104 | 0.6543 |   0.1755 |            0.6067 |             0.1604 |          0.605  |                      0.2333 |                      0.2    |                       0.2    |                  0.0588 |                  0.1162 |                  0.1172 |                        0.3233 |                         0.303  |                            0.0912 |                    0.2119 |

## Latest live boom candidates
| month      | ticker   | boom_probability   | mom_4m   | mom_5m   | mom_6m   | core_mom_456_avg   |   ma_trend_score | drawdown_3m   |
|:-----------|:---------|:-------------------|:---------|:---------|:---------|:-------------------|-----------------:|:--------------|
| 2026-11-30 | FLNC     | 81.62%             | -75.16%  | -82.60%  | -81.67%  | -79.81%            |                0 | -69.73%       |
| 2026-11-30 | BILL     | 74.81%             | 36.14%   | 69.91%   | 65.96%   | 57.34%             |                3 | -6.92%        |
| 2026-11-30 | FSLY     | 72.73%             | -34.20%  | -18.79%  | -16.07%  | -23.02%            |                0 | -49.71%       |
| 2026-11-30 | MRVL     | 69.48%             | -34.79%  | -58.93%  | -40.32%  | -44.68%            |                0 | -57.39%       |
| 2026-11-30 | PLTR     | 67.27%             | 16.60%   | 22.99%   | -8.34%   | 10.42%             |                0 | -31.36%       |
| 2026-11-30 | NVDA     | 64.56%             | -37.40%  | -37.19%  | -40.41%  | -38.33%            |                0 | -47.53%       |
| 2026-11-30 | NOW      | 63.52%             | -21.24%  | -11.75%  | -29.56%  | -20.85%            |                0 | -44.89%       |
| 2026-11-30 | SMR      | 63.43%             | -60.10%  | -66.50%  | -73.48%  | -66.69%            |                0 | -69.95%       |
| 2026-11-30 | MU       | 63.35%             | -27.75%  | -48.48%  | -38.75%  | -38.33%            |                0 | -45.82%       |
| 2026-11-30 | ZS       | 61.94%             | 28.85%   | 38.02%   | 39.43%   | 35.43%             |                1 | -25.20%       |
| 2026-11-30 | SMCI     | 61.11%             | -23.77%  | -26.18%  | -53.03%  | -34.33%            |                0 | -51.82%       |
| 2026-11-30 | SOUN     | 57.70%             | -57.42%  | -59.66%  | -71.00%  | -62.69%            |                0 | -63.85%       |
| 2026-11-30 | OKLO     | 56.29%             | -48.88%  | -62.07%  | -70.32%  | -60.42%            |                0 | -55.16%       |
| 2026-11-30 | LRCX     | 54.91%             | -37.39%  | -57.66%  | -42.30%  | -45.78%            |                0 | -47.26%       |
| 2026-11-30 | ARM      | 54.42%             | -36.50%  | -57.07%  | -56.92%  | -50.17%            |                0 | -54.32%       |

## Strategy and baseline comparison
| strategy                     |   months | total_return_1m_rebalanced   | annualized_return_1m_rebalanced   | avg_monthly_return_1m   | monthly_win_rate_1m   | max_drawdown_1m_rebalanced   | avg_future_max_return_1_3m   | avg_boom_hit_rate   |
|:-----------------------------|---------:|:-----------------------------|:----------------------------------|:------------------------|:----------------------|:-----------------------------|:-----------------------------|:--------------------|
| baseline_core_mom_456_avg    |       20 | 240.87%                      | 108.71%                           | 8.25%                   | 65.00%                | -26.15%                      | 38.16%                       | 30.00%              |
| baseline_mom_4m              |       20 | 214.30%                      | 98.80%                            | 7.67%                   | 65.00%                | -26.10%                      | 33.09%                       | 28.33%              |
| baseline_mom_5m              |       20 | 200.60%                      | 93.55%                            | 7.65%                   | 65.00%                | -25.15%                      | 33.07%                       | 28.33%              |
| baseline_mom_6m              |       20 | 178.35%                      | 84.82%                            | 7.24%                   | 70.00%                | -33.70%                      | 35.53%                       | 30.00%              |
| xgb_boom_probability         |       20 | 132.50%                      | 65.90%                            | 5.88%                   | 65.00%                | -26.42%                      | 32.33%                       | 23.33%              |
| baseline_mom_6m_acceleration |       20 | 120.31%                      | 60.63%                            | 5.06%                   | 70.00%                | -33.30%                      | 32.41%                       | 26.67%              |
| baseline_mom_3m              |       20 | 40.14%                       | 22.44%                            | 3.44%                   | 65.00%                | -39.40%                      | 32.76%                       | 26.67%              |

## Recent XGB Top-3 backtest months
| month      | selected_tickers   | avg_score   | return_1m   | future_max_return_1_3m   | boom_hit_rate   |
|:-----------|:-------------------|:------------|:------------|:-------------------------|:----------------|
| 2025-09-30 | SOUN, OKLO, FLNC   | 83.05%      | 40.99%      | 40.99%                   | 33.33%          |
| 2025-10-31 | LRCX, ORCL, ARM    | 83.01%      | -14.73%     | 1.75%                    | 33.33%          |
| 2025-11-30 | FSLY, SMR, FLNC    | 80.20%      | -13.71%     | 36.02%                   | 66.67%          |
| 2025-12-31 | FLNC, OKLO, SMR    | 82.30%      | 29.96%      | 29.96%                   | 33.33%          |
| 2026-01-31 | FLNC, SNOW, MU     | 77.35%      | -20.90%     | -12.47%                  | 0.00%           |
| 2026-02-28 | FSLY, FLNC, INTC   | 87.99%      | 12.43%      | 74.97%                   | 33.33%          |
| 2026-03-31 | FLNC, MU, FSLY     | 81.41%      | 9.50%       | 91.02%                   | 33.33%          |
| 2026-04-30 | FSLY, ARM, AOSL    | 73.10%      | 14.25%      | 22.43%                   | 0.00%           |
| 2026-05-31 | FSLY, GEV, VRT     | 71.51%      | 10.27%      | 18.58%                   | 0.00%           |
| 2026-06-30 | FSLY, FLNC, SMCI   | 84.22%      | -3.23%      | 16.64%                   | 0.00%           |
| 2026-07-31 | ARM, MRVL, MU      | 94.39%      | 10.09%      | 30.38%                   | 33.33%          |
| 2026-08-31 | DELL, MRVL, SMCI   | 88.77%      | 17.65%      | 17.65%                   | 33.33%          |

## Top feature importance
| feature             |   importance | is_core_momentum   |
|:--------------------|-------------:|:-------------------|
| volatility_6m       |    0.0410857 | False              |
| volatility_3m       |    0.0280414 | False              |
| mom_7m              |    0.0263273 | False              |
| core_mom_456_max    |    0.0256386 | True               |
| mom_6m_last3m       |    0.025522  | False              |
| mom_12m             |    0.0253647 | False              |
| drawdown_12m        |    0.0252065 | False              |
| qqq_mom_12m         |    0.02456   | False              |
| drawdown_3m         |    0.0243192 | False              |
| core_mom_456_avg    |    0.0230647 | True               |
| drawdown_6m         |    0.0227905 | False              |
| drawdown_12m_abs    |    0.0222597 | False              |
| mom_3m              |    0.0221605 | False              |
| ma30_slope_1m       |    0.0219951 | False              |
| mom_2m              |    0.0218238 | False              |
| qqq_mom_3m          |    0.0216058 | False              |
| drawdown_3m_abs     |    0.0212352 | False              |
| core_mom_456_std    |    0.0209975 | True               |
| core_mom_456_min    |    0.0209059 | True               |
| price_ma20_ratio    |    0.0204796 | False              |
| price_ma30_ratio    |    0.0203607 | False              |
| mom_6m              |    0.0203539 | True               |
| mom_6m_acceleration |    0.0202492 | True               |
| mom_6m_first3m      |    0.0202448 | False              |
| mom_1m              |    0.020237  | False              |

## Feature design note
See `outputs/feature_manifest.txt` for the exact clean feature list.

## Correctness notes
- The model does not try to predict exact return size; it predicts probability of joining the future monthly top-10% boom group.
- The split is time-based: train <= 2022, validation 2023–2024, test >= 2025.
- The latest live candidates table does not use future returns; it only uses the newest available panel features.
- This is a research backtest, not investment advice.