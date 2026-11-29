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
| train     |   3253 |       84 |          0.1039 | 0.9844 |   0.8855 |            0.9139 |             0.5492 |          0.9586 |                      0.8889 |                      0.7071 |                       0.3952 |                  0.1337 |                  0.2526 |                  0.3571 |                        0.4127 |                         0.3962 |                            0.0756 |                    0.3206 |
| valid     |   1247 |       24 |          0.1051 | 0.6883 |   0.2205 |            0.6961 |             0.1771 |          0.5191 |                      0.2778 |                      0.2583 |                       0.2167 |                  0.0506 |                  0.0955 |                  0.1735 |                        0.3267 |                         0.3052 |                            0.1017 |                    0.2035 |
| test      |   1078 |       20 |          0.1104 | 0.6502 |   0.1714 |            0.6039 |             0.1608 |          0.6134 |                      0.2167 |                      0.19   |                       0.195  |                  0.0601 |                  0.1179 |                  0.1228 |                        0.325  |                         0.3057 |                            0.0743 |                    0.2315 |

## Latest live boom candidates
| month      | ticker   | boom_probability   | mom_4m   | mom_5m   | mom_6m   | core_mom_456_avg   |   ma_trend_score | drawdown_3m   |
|:-----------|:---------|:-------------------|:---------|:---------|:---------|:-------------------|-----------------:|:--------------|
| 2026-11-30 | BILL     | 75.95%             | 36.78%   | 70.71%   | 66.75%   | 58.08%             |                3 | -6.48%        |
| 2026-11-30 | DELL     | 71.66%             | -21.70%  | -26.31%  | -24.47%  | -24.16%            |                0 | -46.06%       |
| 2026-11-30 | PATH     | 71.09%             | -0.86%   | 16.38%   | 7.94%    | 7.82%              |                0 | -32.24%       |
| 2026-11-30 | FLNC     | 67.51%             | -62.74%  | -73.89%  | -72.51%  | -69.72%            |                1 | -52.99%       |
| 2026-11-30 | SMCI     | 63.45%             | -16.34%  | -18.99%  | -48.45%  | -27.93%            |                0 | -47.13%       |
| 2026-11-30 | ZS       | 62.98%             | 58.39%   | 69.67%   | 71.39%   | 66.49%             |                2 | -8.05%        |
| 2026-11-30 | NVDA     | 61.40%             | -24.95%  | -24.70%  | -28.56%  | -26.07%            |                0 | -37.10%       |
| 2026-11-30 | PANW     | 60.75%             | 10.53%   | 7.55%    | 30.20%   | 16.09%             |                2 | -12.66%       |
| 2026-11-30 | SOUN     | 60.10%             | -54.65%  | -57.03%  | -69.11%  | -60.26%            |                0 | -61.17%       |
| 2026-11-30 | QCOM     | 58.47%             | 22.11%   | -2.46%   | -27.93%  | -2.76%             |                0 | -11.24%       |
| 2026-11-30 | MU       | 58.08%             | -21.38%  | -43.94%  | -33.35%  | -32.89%            |                0 | -41.04%       |
| 2026-11-30 | AMD      | 50.80%             | -10.84%  | -26.92%  | -17.74%  | -18.50%            |                0 | -34.63%       |
| 2026-11-30 | PLTR     | 43.30%             | 39.91%   | 47.57%   | 9.98%    | 32.49%             |                1 | -17.64%       |
| 2026-11-30 | INTC     | 42.36%             | -36.36%  | -58.89%  | -49.95%  | -48.40%            |                0 | -54.94%       |
| 2026-11-30 | TSLA     | 41.33%             | 28.53%   | -4.90%   | -8.21%   | 5.14%              |                0 | -1.83%        |

## Strategy and baseline comparison
| strategy                     |   months | total_return_1m_rebalanced   | annualized_return_1m_rebalanced   | avg_monthly_return_1m   | monthly_win_rate_1m   | max_drawdown_1m_rebalanced   | avg_future_max_return_1_3m   | avg_boom_hit_rate   |
|:-----------------------------|---------:|:-----------------------------|:----------------------------------|:------------------------|:----------------------|:-----------------------------|:-----------------------------|:--------------------|
| baseline_core_mom_456_avg    |       20 | 240.87%                      | 108.71%                           | 8.25%                   | 65.00%                | -26.15%                      | 38.16%                       | 30.00%              |
| baseline_mom_4m              |       20 | 214.30%                      | 98.80%                            | 7.67%                   | 65.00%                | -26.10%                      | 33.09%                       | 28.33%              |
| baseline_mom_5m              |       20 | 200.60%                      | 93.55%                            | 7.65%                   | 65.00%                | -25.15%                      | 33.07%                       | 28.33%              |
| baseline_mom_6m              |       20 | 178.35%                      | 84.82%                            | 7.24%                   | 70.00%                | -33.70%                      | 35.53%                       | 28.33%              |
| xgb_boom_probability         |       20 | 138.11%                      | 68.29%                            | 6.01%                   | 65.00%                | -26.42%                      | 32.50%                       | 21.67%              |
| baseline_mom_6m_acceleration |       20 | 120.31%                      | 60.63%                            | 5.06%                   | 70.00%                | -33.30%                      | 32.44%                       | 28.33%              |
| baseline_mom_3m              |       20 | 40.14%                       | 22.44%                            | 3.44%                   | 65.00%                | -39.40%                      | 32.76%                       | 26.67%              |

## Recent XGB Top-3 backtest months
| month      | selected_tickers   | avg_score   | return_1m   | future_max_return_1_3m   | boom_hit_rate   |
|:-----------|:-------------------|:------------|:------------|:-------------------------|:----------------|
| 2025-09-30 | SOUN, OKLO, FLNC   | 81.59%      | 40.99%      | 40.99%                   | 33.33%          |
| 2025-10-31 | LRCX, ORCL, ARM    | 83.56%      | -14.73%     | 1.75%                    | 33.33%          |
| 2025-11-30 | FSLY, SMR, FLNC    | 80.45%      | -13.71%     | 36.02%                   | 66.67%          |
| 2025-12-31 | FLNC, OKLO, SMR    | 82.39%      | 29.96%      | 29.96%                   | 33.33%          |
| 2026-01-31 | FLNC, MU, SNOW     | 77.67%      | -20.90%     | -12.47%                  | 0.00%           |
| 2026-02-28 | FSLY, FLNC, INTC   | 88.66%      | 12.43%      | 74.97%                   | 33.33%          |
| 2026-03-31 | FLNC, MU, FSLY     | 82.04%      | 9.50%       | 91.02%                   | 33.33%          |
| 2026-04-30 | FSLY, ARM, AOSL    | 73.44%      | 14.25%      | 22.43%                   | 0.00%           |
| 2026-05-31 | FSLY, GEV, VRT     | 71.02%      | 10.27%      | 18.58%                   | 0.00%           |
| 2026-06-30 | FSLY, FLNC, SMCI   | 82.99%      | -3.23%      | 16.64%                   | 0.00%           |
| 2026-07-31 | ARM, MRVL, MU      | 94.72%      | 10.09%      | 30.38%                   | 33.33%          |
| 2026-08-31 | DELL, MRVL, SMCI   | 87.90%      | 17.65%      | 17.65%                   | 0.00%           |

## Top feature importance
| feature             |   importance | is_core_momentum   |
|:--------------------|-------------:|:-------------------|
| volatility_6m       |    0.0409636 | False              |
| volatility_3m       |    0.0276567 | False              |
| core_mom_456_max    |    0.0262328 | True               |
| mom_7m              |    0.0261293 | False              |
| mom_12m             |    0.0254207 | False              |
| drawdown_12m        |    0.0251475 | False              |
| drawdown_3m         |    0.0249839 | False              |
| qqq_mom_12m         |    0.0245578 | False              |
| mom_6m_last3m       |    0.0233444 | False              |
| drawdown_12m_abs    |    0.0232047 | False              |
| core_mom_456_avg    |    0.0229752 | True               |
| drawdown_6m         |    0.0228392 | False              |
| mom_3m              |    0.0223768 | False              |
| ma30_slope_1m       |    0.0221851 | False              |
| mom_2m              |    0.0221622 | False              |
| qqq_mom_3m          |    0.0218756 | False              |
| core_mom_456_min    |    0.0213712 | True               |
| mom_6m              |    0.0211243 | True               |
| core_mom_456_std    |    0.0211034 | True               |
| drawdown_3m_abs     |    0.0207423 | False              |
| price_ma30_ratio    |    0.0205449 | False              |
| price_ma20_ratio    |    0.0204216 | False              |
| mom_6m_acceleration |    0.0203838 | True               |
| mom_9m              |    0.0203669 | False              |
| mom_4m              |    0.0201742 | True               |

## Feature design note
See `outputs/feature_manifest.txt` for the exact clean feature list.

## Correctness notes
- The model does not try to predict exact return size; it predicts probability of joining the future monthly top-10% boom group.
- The split is time-based: train <= 2022, validation 2023–2024, test >= 2025.
- The latest live candidates table does not use future returns; it only uses the newest available panel features.
- This is a research backtest, not investment advice.