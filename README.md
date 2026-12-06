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
| train     |   3253 |       84 |          0.1039 | 0.9842 |   0.8825 |            0.9164 |             0.5569 |          0.9556 |                      0.8889 |                      0.7    |                       0.3952 |                  0.1328 |                  0.2515 |                  0.357  |                        0.4121 |                         0.3943 |                            0.0735 |                    0.3208 |
| valid     |   1247 |       24 |          0.1051 | 0.6881 |   0.2197 |            0.6937 |             0.1723 |          0.5038 |                      0.2639 |                      0.2417 |                       0.2208 |                  0.0506 |                  0.0958 |                  0.1636 |                        0.3152 |                         0.2973 |                            0.0942 |                    0.2031 |
| test      |   1132 |       21 |          0.1104 | 0.6372 |   0.1638 |            0.5981 |             0.1562 |          0.6    |                      0.2063 |                      0.181  |                       0.1857 |                  0.0445 |                  0.0905 |                  0.0965 |                        0.2963 |                         0.2774 |                            0.0914 |                    0.186  |

## Latest live boom candidates
| month      | ticker   | boom_probability   | mom_4m   | mom_5m   | mom_6m   | core_mom_456_avg   |   ma_trend_score | drawdown_3m   |
|:-----------|:---------|:-------------------|:---------|:---------|:---------|:-------------------|-----------------:|:--------------|
| 2026-12-31 | NET      | 75.73%             | 25.86%   | 37.65%   | 56.56%   | 40.02%             |                3 | 0.00%         |
| 2026-12-31 | AI       | 73.40%             | -37.80%  | -26.69%  | -25.96%  | -30.15%            |                0 | -47.38%       |
| 2026-12-31 | SOUN     | 73.11%             | -58.38%  | -51.39%  | -53.94%  | -54.57%            |                1 | -54.64%       |
| 2026-12-31 | ORCL     | 72.90%             | -34.36%  | -24.63%  | -32.98%  | -30.66%            |                0 | -39.77%       |
| 2026-12-31 | SMR      | 72.69%             | -61.60%  | -57.72%  | -64.51%  | -61.27%            |                1 | -68.16%       |
| 2026-12-31 | PANW     | 70.94%             | 22.11%   | 40.62%   | 36.83%   | 33.18%             |                2 | 0.00%         |
| 2026-12-31 | CRWD     | 70.75%             | 15.72%   | 40.06%   | 40.11%   | 31.96%             |                2 | -4.14%        |
| 2026-12-31 | BILL     | 66.35%             | 25.92%   | 37.36%   | 71.43%   | 44.90%             |                3 | -6.09%        |
| 2026-12-31 | PATH     | 63.00%             | -44.08%  | -18.18%  | -3.96%   | -22.07%            |                0 | -28.79%       |
| 2026-12-31 | SMCI     | 57.43%             | -34.20%  | -13.63%  | -16.37%  | -21.40%            |                1 | -45.42%       |
| 2026-12-31 | CRM      | 55.04%             | -29.90%  | -1.89%   | 15.25%   | -5.51%             |                0 | -30.41%       |
| 2026-12-31 | NOW      | 53.32%             | -42.93%  | -24.07%  | -14.93%  | -27.31%            |                0 | -46.87%       |
| 2026-12-31 | ARM      | 53.10%             | -33.29%  | -32.67%  | -54.48%  | -40.15%            |                1 | -51.56%       |
| 2026-12-31 | PLTR     | 51.23%             | -4.54%   | 44.58%   | 52.50%   | 30.85%             |                2 | -14.89%       |
| 2026-12-31 | MSFT     | 50.87%             | -11.12%  | -2.80%   | 21.10%   | 2.39%              |                0 | -18.88%       |

## Strategy and baseline comparison
| strategy                     |   months | total_return_1m_rebalanced   | annualized_return_1m_rebalanced   | avg_monthly_return_1m   | monthly_win_rate_1m   | max_drawdown_1m_rebalanced   | avg_future_max_return_1_3m   | avg_boom_hit_rate   |
|:-----------------------------|---------:|:-----------------------------|:----------------------------------|:------------------------|:----------------------|:-----------------------------|:-----------------------------|:--------------------|
| baseline_core_mom_456_avg    |       21 | 195.19%                      | 85.62%                            | 7.22%                   | 61.90%                | -29.00%                      | 35.83%                       | 28.57%              |
| baseline_mom_4m              |       21 | 183.77%                      | 81.49%                            | 6.84%                   | 61.90%                | -26.10%                      | 31.18%                       | 26.98%              |
| baseline_mom_5m              |       21 | 164.24%                      | 74.24%                            | 6.71%                   | 61.90%                | -26.96%                      | 31.05%                       | 26.98%              |
| baseline_mom_6m              |       21 | 126.93%                      | 59.72%                            | 6.01%                   | 66.67%                | -33.70%                      | 32.98%                       | 26.98%              |
| baseline_mom_6m_acceleration |       21 | 111.72%                      | 53.52%                            | 4.64%                   | 66.67%                | -35.90%                      | 30.89%                       | 26.98%              |
| xgb_boom_probability         |       21 | 76.21%                       | 38.23%                            | 4.45%                   | 61.90%                | -26.42%                      | 29.63%                       | 20.63%              |
| baseline_mom_3m              |       21 | 32.89%                       | 17.64%                            | 3.03%                   | 61.90%                | -42.53%                      | 30.98%                       | 25.40%              |

## Recent XGB Top-3 backtest months
| month      | selected_tickers   | avg_score   | return_1m   | future_max_return_1_3m   | boom_hit_rate   |
|:-----------|:-------------------|:------------|:------------|:-------------------------|:----------------|
| 2025-10-31 | LRCX, ORCL, ARM    | 82.97%      | -14.73%     | 1.75%                    | 33.33%          |
| 2025-11-30 | FSLY, SMR, FLNC    | 80.18%      | -13.71%     | 36.02%                   | 66.67%          |
| 2025-12-31 | FLNC, OKLO, SMR    | 82.30%      | 29.96%      | 29.96%                   | 33.33%          |
| 2026-01-31 | FLNC, SNOW, MU     | 77.29%      | -20.90%     | -12.47%                  | 0.00%           |
| 2026-02-28 | FSLY, FLNC, INTC   | 88.00%      | 12.43%      | 74.97%                   | 33.33%          |
| 2026-03-31 | FLNC, MU, FSLY     | 81.38%      | 9.50%       | 91.02%                   | 33.33%          |
| 2026-04-30 | FSLY, ARM, AOSL    | 73.04%      | 14.25%      | 22.43%                   | 0.00%           |
| 2026-05-31 | FSLY, GEV, VRT     | 71.51%      | 10.27%      | 18.58%                   | 0.00%           |
| 2026-06-30 | FSLY, FLNC, SMCI   | 84.21%      | -3.23%      | 16.64%                   | 0.00%           |
| 2026-07-31 | ARM, MRVL, MU      | 94.39%      | 10.09%      | 30.38%                   | 33.33%          |
| 2026-08-31 | DELL, MRVL, SMCI   | 88.77%      | 17.65%      | 17.65%                   | 0.00%           |
| 2026-09-30 | MRVL, SMCI, LRCX   | 86.20%      | -24.21%     | -24.21%                  | 0.00%           |

## Top feature importance
| feature             |   importance | is_core_momentum   |
|:--------------------|-------------:|:-------------------|
| volatility_6m       |    0.0410879 | False              |
| volatility_3m       |    0.0280408 | False              |
| mom_7m              |    0.0263278 | False              |
| core_mom_456_max    |    0.0256397 | True               |
| mom_6m_last3m       |    0.0255228 | False              |
| mom_12m             |    0.0253013 | False              |
| drawdown_12m        |    0.0251019 | False              |
| qqq_mom_12m         |    0.0245611 | False              |
| drawdown_3m         |    0.0243457 | False              |
| core_mom_456_avg    |    0.0230653 | True               |
| drawdown_6m         |    0.0227884 | False              |
| drawdown_12m_abs    |    0.0222572 | False              |
| mom_3m              |    0.0221607 | False              |
| ma30_slope_1m       |    0.0219983 | False              |
| mom_2m              |    0.0218969 | False              |
| qqq_mom_3m          |    0.0216052 | False              |
| drawdown_3m_abs     |    0.021234  | False              |
| core_mom_456_std    |    0.0209982 | True               |
| core_mom_456_min    |    0.0209064 | True               |
| price_ma20_ratio    |    0.020482  | False              |
| price_ma30_ratio    |    0.0203621 | False              |
| mom_6m              |    0.0203554 | True               |
| mom_6m_acceleration |    0.0202495 | True               |
| mom_6m_first3m      |    0.0202461 | False              |
| mom_1m              |    0.0202384 | False              |

## Feature design note
See `outputs/feature_manifest.txt` for the exact clean feature list.

## Correctness notes
- The model does not try to predict exact return size; it predicts probability of joining the future monthly top-10% boom group.
- The split is time-based: train <= 2022, validation 2023–2024, test >= 2025.
- The latest live candidates table does not use future returns; it only uses the newest available panel features.
- This is a research backtest, not investment advice.