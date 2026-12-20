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
| rows        | 6047       |
| columns     | 63         |
| tickers     | 54         |
| months      | 132        |
| first_month | 2016-01-31 |
| last_month  | 2026-12-31 |

## Train / validation / test metrics
| dataset   |   rows |   months |   positive_rate |    auc |   pr_auc |   accuracy_at_0_5 |   precision_at_0_5 |   recall_at_0_5 |   precision_at_top3_monthly |   precision_at_top5_monthly |   precision_at_top10_monthly |   top3_future_return_1m |   top3_future_return_2m |   top3_future_return_3m |   top3_future_max_return_1_3m |   top_decile_future_max_return |   bottom_decile_future_max_return |   top_minus_bottom_spread |
|:----------|-------:|---------:|----------------:|-------:|---------:|------------------:|-------------------:|----------------:|----------------------------:|----------------------------:|-----------------------------:|------------------------:|------------------------:|------------------------:|------------------------------:|-------------------------------:|----------------------------------:|--------------------------:|
| train     |   3253 |       84 |          0.1039 | 0.9841 |   0.8837 |            0.9158 |             0.555  |          0.9556 |                      0.881  |                      0.7024 |                       0.3952 |                  0.1311 |                  0.251  |                  0.3547 |                        0.411  |                         0.3934 |                            0.074  |                    0.3194 |
| valid     |   1247 |       24 |          0.1051 | 0.6888 |   0.2198 |            0.6961 |             0.1788 |          0.5267 |                      0.2778 |                      0.2667 |                       0.2167 |                  0.0608 |                  0.1151 |                  0.1858 |                        0.3407 |                         0.3063 |                            0.1004 |                    0.2059 |
| test      |   1132 |       21 |          0.1104 | 0.6384 |   0.1654 |            0.5928 |             0.1571 |          0.616  |                      0.2063 |                      0.181  |                       0.1952 |                  0.0419 |                  0.0937 |                  0.1009 |                        0.2992 |                         0.2763 |                            0.0862 |                    0.1901 |

## Latest live boom candidates
| month      | ticker   | boom_probability   | mom_4m   | mom_5m   | mom_6m   | core_mom_456_avg   |   ma_trend_score | drawdown_3m   |
|:-----------|:---------|:-------------------|:---------|:---------|:---------|:-------------------|-----------------:|:--------------|
| 2026-12-31 | SMR      | 80.46%             | -66.56%  | -63.18%  | -69.09%  | -66.28%            |                0 | -65.13%       |
| 2026-12-31 | FSLY     | 80.31%             | -7.11%   | -6.58%   | 15.31%   | 0.54%              |                3 | -28.60%       |
| 2026-12-31 | SOUN     | 74.26%             | -62.01%  | -55.63%  | -57.96%  | -58.53%            |                0 | -55.56%       |
| 2026-12-31 | DELL     | 74.18%             | -22.21%  | -12.49%  | -17.65%  | -17.45%            |                0 | -39.47%       |
| 2026-12-31 | PANW     | 73.95%             | 27.56%   | 46.90%   | 42.94%   | 39.13%             |                3 | 0.00%         |
| 2026-12-31 | AI       | 69.48%             | -55.55%  | -47.60%  | -47.08%  | -50.08%            |                0 | -62.39%       |
| 2026-12-31 | HPE      | 67.87%             | -6.93%   | 1.50%    | 7.78%    | 0.78%              |                2 | -33.98%       |
| 2026-12-31 | ZS       | 67.77%             | 50.99%   | 88.13%   | 101.52%  | 80.22%             |                2 | -6.04%        |
| 2026-12-31 | MRVL     | 64.75%             | -17.21%  | -6.57%   | -41.16%  | -21.65%            |                2 | -38.94%       |
| 2026-12-31 | PLTR     | 63.40%             | 9.59%    | 65.98%   | 75.07%   | 50.22%             |                3 | -2.29%        |
| 2026-12-31 | NET      | 62.71%             | 22.85%   | 34.36%   | 52.82%   | 36.68%             |                3 | -2.39%        |
| 2026-12-31 | AOSL     | 60.49%             | 13.38%   | -11.91%  | -40.93%  | -13.15%            |                1 | -9.40%        |
| 2026-12-31 | PATH     | 58.51%             | -51.15%  | -28.53%  | -16.10%  | -31.93%            |                0 | -36.22%       |
| 2026-12-31 | KLAC     | 58.43%             | -12.77%  | -16.19%  | -49.21%  | -26.06%            |                1 | -26.02%       |
| 2026-12-31 | CRWD     | 58.22%             | 10.45%   | 33.68%   | 33.73%   | 25.95%             |                2 | -8.51%        |

## Strategy and baseline comparison
| strategy                     |   months | total_return_1m_rebalanced   | annualized_return_1m_rebalanced   | avg_monthly_return_1m   | monthly_win_rate_1m   | max_drawdown_1m_rebalanced   | avg_future_max_return_1_3m   | avg_boom_hit_rate   |
|:-----------------------------|---------:|:-----------------------------|:----------------------------------|:------------------------|:----------------------|:-----------------------------|:-----------------------------|:--------------------|
| baseline_core_mom_456_avg    |       21 | 195.19%                      | 85.62%                            | 7.22%                   | 61.90%                | -29.00%                      | 35.76%                       | 28.57%              |
| baseline_mom_4m              |       21 | 183.77%                      | 81.49%                            | 6.84%                   | 61.90%                | -26.10%                      | 31.10%                       | 26.98%              |
| baseline_mom_5m              |       21 | 164.24%                      | 74.24%                            | 6.71%                   | 61.90%                | -26.96%                      | 30.97%                       | 26.98%              |
| baseline_mom_6m              |       21 | 126.93%                      | 59.72%                            | 6.01%                   | 66.67%                | -33.70%                      | 33.01%                       | 26.98%              |
| baseline_mom_6m_acceleration |       21 | 111.72%                      | 53.52%                            | 4.64%                   | 66.67%                | -35.90%                      | 31.07%                       | 26.98%              |
| xgb_boom_probability         |       21 | 60.68%                       | 31.13%                            | 4.19%                   | 61.90%                | -36.56%                      | 29.92%                       | 20.63%              |
| baseline_mom_3m              |       21 | 32.89%                       | 17.64%                            | 3.03%                   | 61.90%                | -42.53%                      | 31.15%                       | 25.40%              |

## Recent XGB Top-3 backtest months
| month      | selected_tickers   | avg_score   | return_1m   | future_max_return_1_3m   | boom_hit_rate   |
|:-----------|:-------------------|:------------|:------------|:-------------------------|:----------------|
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
| 2026-08-31 | DELL, MRVL, SMCI   | 88.77%      | 17.65%      | 17.65%                   | 0.00%           |
| 2026-09-30 | MRVL, SMCI, LRCX   | 85.73%      | -24.21%     | -24.21%                  | 0.00%           |

## Top feature importance
| feature             |   importance | is_core_momentum   |
|:--------------------|-------------:|:-------------------|
| volatility_6m       |    0.0411327 | False              |
| volatility_3m       |    0.0279446 | False              |
| mom_7m              |    0.0264821 | False              |
| core_mom_456_max    |    0.0260283 | True               |
| mom_12m             |    0.0253854 | False              |
| drawdown_12m        |    0.0252781 | False              |
| drawdown_3m         |    0.0251239 | False              |
| qqq_mom_12m         |    0.0246011 | False              |
| mom_6m_last3m       |    0.0232108 | False              |
| drawdown_6m         |    0.0230751 | False              |
| drawdown_12m_abs    |    0.0228884 | False              |
| core_mom_456_avg    |    0.0226487 | True               |
| mom_2m              |    0.0224125 | False              |
| ma30_slope_1m       |    0.0223068 | False              |
| mom_3m              |    0.0220872 | False              |
| qqq_mom_3m          |    0.0219267 | False              |
| core_mom_456_min    |    0.0212964 | True               |
| core_mom_456_std    |    0.0212662 | True               |
| mom_6m              |    0.0211787 | True               |
| drawdown_3m_abs     |    0.0206376 | False              |
| price_ma30_ratio    |    0.0205163 | False              |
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