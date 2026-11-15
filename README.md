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
| train     |   3253 |       84 |          0.1039 | 0.9841 |   0.8837 |            0.9158 |             0.555  |          0.9556 |                      0.881  |                      0.7024 |                       0.3952 |                  0.1311 |                  0.251  |                  0.3547 |                        0.411  |                         0.3934 |                            0.074  |                    0.3194 |
| valid     |   1247 |       24 |          0.1051 | 0.6888 |   0.2198 |            0.6961 |             0.1788 |          0.5267 |                      0.2778 |                      0.2667 |                       0.2167 |                  0.0608 |                  0.1151 |                  0.1858 |                        0.3407 |                         0.3063 |                            0.1004 |                    0.2059 |
| test      |   1078 |       20 |          0.1104 | 0.6518 |   0.1766 |            0.603  |             0.1619 |          0.6218 |                      0.2333 |                      0.2    |                       0.21   |                  0.0561 |                  0.1196 |                  0.1272 |                        0.3263 |                         0.3018 |                            0.0889 |                    0.2129 |

## Latest live boom candidates
| month      | ticker   | boom_probability   | mom_4m   | mom_5m   | mom_6m   | core_mom_456_avg   |   ma_trend_score | drawdown_3m   |
|:-----------|:---------|:-------------------|:---------|:---------|:---------|:-------------------|-----------------:|:--------------|
| 2026-11-30 | ZS       | 74.44%             | 27.29%   | 36.36%   | 37.74%   | 33.80%             |                1 | -26.10%       |
| 2026-11-30 | FLNC     | 73.88%             | -66.40%  | -76.46%  | -75.21%  | -72.69%            |                0 | -61.23%       |
| 2026-11-30 | SOUN     | 69.46%             | -43.07%  | -46.06%  | -61.22%  | -50.12%            |                0 | -52.32%       |
| 2026-11-30 | DELL     | 69.40%             | -14.89%  | -19.91%  | -17.90%  | -17.56%            |                0 | -41.37%       |
| 2026-11-30 | SMR      | 67.46%             | -44.66%  | -53.54%  | -63.22%  | -53.81%            |                1 | -58.32%       |
| 2026-11-30 | FSLY     | 66.84%             | -26.65%  | -9.48%   | -6.45%   | -14.19%            |                0 | -43.95%       |
| 2026-11-30 | SMCI     | 59.59%             | -5.39%   | -8.39%   | -41.70%  | -18.49%            |                0 | -40.21%       |
| 2026-11-30 | NVDA     | 59.26%             | -18.79%  | -18.52%  | -22.69%  | -20.00%            |                0 | -31.93%       |
| 2026-11-30 | BILL     | 58.88%             | 20.72%   | 50.66%   | 47.16%   | 39.52%             |                3 | 0.00%         |
| 2026-11-30 | MRVL     | 57.15%             | -16.40%  | -47.35%  | -23.50%  | -29.08%            |                1 | -45.37%       |
| 2026-11-30 | PATH     | 56.70%             | 4.00%    | 22.08%   | 13.23%   | 13.10%             |                1 | -28.92%       |
| 2026-11-30 | ANET     | 52.80%             | 9.39%    | 16.13%   | 23.72%   | 16.41%             |                2 | -8.97%        |
| 2026-11-30 | MU       | 52.22%             | -5.42%   | -32.55%  | -19.82%  | -19.26%            |                1 | -29.07%       |
| 2026-11-30 | AOSL     | 51.20%             | -14.30%  | -42.53%  | -40.02%  | -32.29%            |                2 | -11.86%       |
| 2026-11-30 | PLTR     | 47.57%             | 36.51%   | 43.99%   | 7.31%    | 29.27%             |                1 | -19.64%       |

## Strategy and baseline comparison
| strategy                     |   months | total_return_1m_rebalanced   | annualized_return_1m_rebalanced   | avg_monthly_return_1m   | monthly_win_rate_1m   | max_drawdown_1m_rebalanced   | avg_future_max_return_1_3m   | avg_boom_hit_rate   |
|:-----------------------------|---------:|:-----------------------------|:----------------------------------|:------------------------|:----------------------|:-----------------------------|:-----------------------------|:--------------------|
| baseline_core_mom_456_avg    |       20 | 240.87%                      | 108.71%                           | 8.25%                   | 65.00%                | -26.15%                      | 38.16%                       | 30.00%              |
| baseline_mom_4m              |       20 | 214.30%                      | 98.80%                            | 7.67%                   | 65.00%                | -26.10%                      | 33.09%                       | 28.33%              |
| baseline_mom_5m              |       20 | 200.60%                      | 93.55%                            | 7.65%                   | 65.00%                | -25.15%                      | 33.07%                       | 28.33%              |
| baseline_mom_6m              |       20 | 178.35%                      | 84.82%                            | 7.24%                   | 70.00%                | -33.70%                      | 35.53%                       | 30.00%              |
| baseline_mom_6m_acceleration |       20 | 120.31%                      | 60.63%                            | 5.06%                   | 70.00%                | -33.30%                      | 32.18%                       | 26.67%              |
| xgb_boom_probability         |       20 | 112.01%                      | 56.97%                            | 5.61%                   | 65.00%                | -36.56%                      | 32.63%                       | 23.33%              |
| baseline_mom_3m              |       20 | 40.14%                       | 22.44%                            | 3.44%                   | 65.00%                | -39.40%                      | 32.76%                       | 26.67%              |

## Recent XGB Top-3 backtest months
| month      | selected_tickers   | avg_score   | return_1m   | future_max_return_1_3m   | boom_hit_rate   |
|:-----------|:-------------------|:------------|:------------|:-------------------------|:----------------|
| 2025-09-30 | SOUN, OKLO, FLNC   | 82.83%      | 40.99%      | 40.99%                   | 33.33%          |
| 2025-10-31 | ORCL, LRCX, SMR    | 83.44%      | -26.48%     | -10.01%                  | 33.33%          |
| 2025-11-30 | FSLY, SMR, FLNC    | 81.18%      | -13.71%     | 36.02%                   | 66.67%          |
| 2025-12-31 | FLNC, OKLO, SMR    | 82.86%      | 29.96%      | 29.96%                   | 33.33%          |
| 2026-01-31 | FLNC, SNOW, MU     | 77.16%      | -20.90%     | -12.47%                  | 0.00%           |
| 2026-02-28 | FSLY, FLNC, INTC   | 88.16%      | 12.43%      | 74.97%                   | 33.33%          |
| 2026-03-31 | FLNC, MU, FSLY     | 82.39%      | 9.50%       | 91.02%                   | 33.33%          |
| 2026-04-30 | FSLY, ARM, VECO    | 72.14%      | 17.98%      | 36.79%                   | 0.00%           |
| 2026-05-31 | FSLY, GEV, VRT     | 71.53%      | 10.27%      | 18.58%                   | 0.00%           |
| 2026-06-30 | FSLY, FLNC, SMCI   | 83.57%      | -3.23%      | 16.64%                   | 0.00%           |
| 2026-07-31 | ARM, MRVL, MU      | 94.65%      | 10.09%      | 30.38%                   | 33.33%          |
| 2026-08-31 | DELL, MRVL, SMCI   | 88.77%      | 17.65%      | 17.65%                   | 33.33%          |

## Top feature importance
| feature             |   importance | is_core_momentum   |
|:--------------------|-------------:|:-------------------|
| volatility_6m       |    0.0411326 | False              |
| volatility_3m       |    0.0279447 | False              |
| mom_7m              |    0.0264821 | False              |
| core_mom_456_max    |    0.0260282 | True               |
| mom_12m             |    0.0253853 | False              |
| drawdown_12m        |    0.025278  | False              |
| drawdown_3m         |    0.025124  | False              |
| qqq_mom_12m         |    0.024601  | False              |
| mom_6m_last3m       |    0.0232107 | False              |
| drawdown_6m         |    0.0230754 | False              |
| drawdown_12m_abs    |    0.0228884 | False              |
| core_mom_456_avg    |    0.0226486 | True               |
| mom_2m              |    0.0224124 | False              |
| ma30_slope_1m       |    0.0223066 | False              |
| mom_3m              |    0.0220872 | False              |
| qqq_mom_3m          |    0.0219267 | False              |
| core_mom_456_min    |    0.0212964 | True               |
| core_mom_456_std    |    0.0212661 | True               |
| mom_6m              |    0.0211787 | True               |
| drawdown_3m_abs     |    0.0206375 | False              |
| price_ma30_ratio    |    0.0205162 | False              |
| ma5_slope_1m        |    0.0204514 | False              |
| price_ma20_ratio    |    0.0204389 | False              |
| mom_6m_first3m      |    0.0201493 | False              |
| mom_6m_acceleration |    0.0201052 | True               |

## Feature design note
See `outputs/feature_manifest.txt` for the exact clean feature list.

## Correctness notes
- The model does not try to predict exact return size; it predicts probability of joining the future monthly top-10% boom group.
- The split is time-based: train <= 2022, validation 2023–2024, test >= 2025.
- The latest live candidates table does not use future returns; it only uses the newest available panel features.
- This is a research backtest, not investment advice.