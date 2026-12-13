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
| train     |   3253 |       84 |          0.1039 | 0.9844 |   0.8855 |            0.9139 |             0.5492 |          0.9586 |                      0.8889 |                      0.7071 |                       0.3952 |                  0.1337 |                  0.2526 |                  0.3571 |                        0.4127 |                         0.3962 |                            0.0756 |                    0.3206 |
| valid     |   1247 |       24 |          0.1051 | 0.6883 |   0.2205 |            0.6961 |             0.1771 |          0.5191 |                      0.2778 |                      0.2583 |                       0.2167 |                  0.0506 |                  0.0955 |                  0.1735 |                        0.3267 |                         0.3052 |                            0.1017 |                    0.2035 |
| test      |   1132 |       21 |          0.1104 | 0.635  |   0.1641 |            0.5936 |             0.1561 |          0.608  |                      0.2063 |                      0.181  |                       0.1857 |                  0.0457 |                  0.0921 |                  0.0962 |                        0.298  |                         0.2798 |                            0.0724 |                    0.2074 |

## Latest live boom candidates
| month      | ticker   | boom_probability   | mom_4m   | mom_5m   | mom_6m   | core_mom_456_avg   |   ma_trend_score | drawdown_3m   |
|:-----------|:---------|:-------------------|:---------|:---------|:---------|:-------------------|-----------------:|:--------------|
| 2026-12-31 | SMR      | 77.43%             | -70.44%  | -67.46%  | -72.68%  | -70.19%            |                0 | -69.69%       |
| 2026-12-31 | AI       | 75.98%             | -53.97%  | -45.75%  | -45.21%  | -48.31%            |                0 | -61.06%       |
| 2026-12-31 | DELL     | 71.53%             | -33.95%  | -25.69%  | -30.07%  | -29.90%            |                1 | -48.81%       |
| 2026-12-31 | PLTR     | 71.40%             | -3.51%   | 46.13%   | 54.14%   | 32.25%             |                2 | -13.98%       |
| 2026-12-31 | NOW      | 68.93%             | -48.95%  | -32.08%  | -23.90%  | -34.98%            |                0 | -52.47%       |
| 2026-12-31 | PANW     | 68.07%             | 15.10%   | 32.54%   | 28.97%   | 25.54%             |                3 | -6.64%        |
| 2026-12-31 | SOUN     | 67.71%             | -63.83%  | -57.75%  | -59.97%  | -60.51%            |                0 | -58.02%       |
| 2026-12-31 | ORCL     | 66.45%             | -34.59%  | -24.89%  | -33.21%  | -30.90%            |                0 | -35.23%       |
| 2026-12-31 | BILL     | 65.86%             | 25.43%   | 36.83%   | 70.77%   | 44.34%             |                2 | -6.45%        |
| 2026-12-31 | META     | 60.06%             | 20.19%   | 23.56%   | 22.12%   | 21.96%             |                3 | -11.61%       |
| 2026-12-31 | NVDA     | 60.01%             | -42.08%  | -36.30%  | -36.09%  | -38.16%            |                0 | -46.61%       |
| 2026-12-31 | MU       | 59.08%             | -21.06%  | -8.04%   | -34.42%  | -21.17%            |                1 | -31.03%       |
| 2026-12-31 | OKLO     | 57.98%             | -55.31%  | -53.31%  | -65.35%  | -57.99%            |                0 | -55.18%       |
| 2026-12-31 | SMCI     | 57.59%             | -42.11%  | -24.01%  | -26.42%  | -30.85%            |                0 | -51.98%       |
| 2026-12-31 | DDOG     | 56.36%             | -30.24%  | -38.30%  | -36.49%  | -35.01%            |                1 | -43.62%       |

## Strategy and baseline comparison
| strategy                     |   months | total_return_1m_rebalanced   | annualized_return_1m_rebalanced   | avg_monthly_return_1m   | monthly_win_rate_1m   | max_drawdown_1m_rebalanced   | avg_future_max_return_1_3m   | avg_boom_hit_rate   |
|:-----------------------------|---------:|:-----------------------------|:----------------------------------|:------------------------|:----------------------|:-----------------------------|:-----------------------------|:--------------------|
| baseline_core_mom_456_avg    |       21 | 195.19%                      | 85.62%                            | 7.22%                   | 61.90%                | -29.00%                      | 35.73%                       | 28.57%              |
| baseline_mom_4m              |       21 | 183.77%                      | 81.49%                            | 6.84%                   | 61.90%                | -26.10%                      | 31.08%                       | 26.98%              |
| baseline_mom_5m              |       21 | 164.24%                      | 74.24%                            | 6.71%                   | 61.90%                | -26.96%                      | 30.94%                       | 26.98%              |
| baseline_mom_6m              |       21 | 126.93%                      | 59.72%                            | 6.01%                   | 66.67%                | -33.70%                      | 32.98%                       | 26.98%              |
| baseline_mom_6m_acceleration |       21 | 111.72%                      | 53.52%                            | 4.64%                   | 66.67%                | -35.90%                      | 30.89%                       | 26.98%              |
| xgb_boom_probability         |       21 | 80.46%                       | 40.12%                            | 4.57%                   | 61.90%                | -26.42%                      | 29.80%                       | 20.63%              |
| baseline_mom_3m              |       21 | 32.89%                       | 17.64%                            | 3.03%                   | 61.90%                | -42.53%                      | 30.98%                       | 25.40%              |

## Recent XGB Top-3 backtest months
| month      | selected_tickers   | avg_score   | return_1m   | future_max_return_1_3m   | boom_hit_rate   |
|:-----------|:-------------------|:------------|:------------|:-------------------------|:----------------|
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
| 2026-09-30 | MRVL, SMCI, LRCX   | 86.14%      | -24.21%     | -24.21%                  | 0.00%           |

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