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
| train     |   3253 |       84 |          0.1039 | 0.9842 |   0.8827 |            0.9164 |             0.5569 |          0.9556 |                      0.881  |                      0.7    |                       0.3952 |                  0.1318 |                  0.2511 |                  0.3554 |                        0.4108 |                         0.393  |                            0.0734 |                    0.3196 |
| valid     |   1247 |       24 |          0.1051 | 0.6881 |   0.2197 |            0.6937 |             0.1723 |          0.5038 |                      0.25   |                      0.2417 |                       0.2208 |                  0.0494 |                  0.096  |                  0.1591 |                        0.3108 |                         0.2973 |                            0.0943 |                    0.203  |
| test      |   1132 |       21 |          0.1104 | 0.6463 |   0.1655 |            0.5989 |             0.158  |          0.608  |                      0.2063 |                      0.181  |                       0.1857 |                  0.0445 |                  0.0905 |                  0.0973 |                        0.2963 |                         0.2774 |                            0.0893 |                    0.1881 |

## Latest live boom candidates
| month      | ticker   | boom_probability   | mom_4m   | mom_5m   | mom_6m   | core_mom_456_avg   |   ma_trend_score | drawdown_3m   |
|:-----------|:---------|:-------------------|:---------|:---------|:---------|:-------------------|-----------------:|:--------------|
| 2026-12-31 | SMR      | 74.10%             | -67.31%  | -64.01%  | -69.79%  | -67.04%            |                1 | -62.22%       |
| 2026-12-31 | PANW     | 73.30%             | 31.09%   | 50.97%   | 46.90%   | 42.99%             |                3 | 0.00%         |
| 2026-12-31 | NET      | 72.96%             | 30.09%   | 42.28%   | 61.82%   | 44.73%             |                3 | -0.27%        |
| 2026-12-31 | PLTR     | 72.77%             | 11.69%   | 69.15%   | 78.42%   | 53.09%             |                3 | -0.43%        |
| 2026-12-31 | HPE      | 67.10%             | -1.93%   | 6.96%    | 13.57%   | 6.20%              |                3 | -30.43%       |
| 2026-12-31 | CEG      | 64.23%             | 2.30%    | 7.14%    | 13.35%   | 7.59%              |                2 | -6.43%        |
| 2026-12-31 | SOUN     | 56.80%             | -62.99%  | -56.77%  | -59.04%  | -59.60%            |                1 | -56.20%       |
| 2026-12-31 | DELL     | 55.65%             | -18.81%  | -8.67%   | -14.05%  | -13.84%            |                2 | -36.83%       |
| 2026-12-31 | ZS       | 53.44%             | 53.63%   | 91.42%   | 105.04%  | 83.36%             |                3 | -4.40%        |
| 2026-12-31 | META     | 50.94%             | 28.95%   | 32.57%   | 31.02%   | 30.85%             |                3 | -3.28%        |
| 2026-12-31 | ETN      | 49.08%             | -16.32%  | -18.80%  | -20.88%  | -18.67%            |                1 | -24.44%       |
| 2026-12-31 | BILL     | 46.90%             | 25.35%   | 36.74%   | 70.66%   | 44.25%             |                1 | -6.51%        |
| 2026-12-31 | CRWD     | 45.07%             | 12.40%   | 36.04%   | 36.09%   | 28.18%             |                3 | -6.89%        |
| 2026-12-31 | AI       | 43.25%             | -55.73%  | -47.82%  | -47.30%  | -50.29%            |                1 | -62.55%       |
| 2026-12-31 | ARM      | 42.77%             | -23.61%  | -22.90%  | -47.88%  | -31.47%            |                2 | -39.90%       |

## Strategy and baseline comparison
| strategy                     |   months | total_return_1m_rebalanced   | annualized_return_1m_rebalanced   | avg_monthly_return_1m   | monthly_win_rate_1m   | max_drawdown_1m_rebalanced   | avg_future_max_return_1_3m   | avg_boom_hit_rate   |
|:-----------------------------|---------:|:-----------------------------|:----------------------------------|:------------------------|:----------------------|:-----------------------------|:-----------------------------|:--------------------|
| baseline_core_mom_456_avg    |       21 | 195.19%                      | 85.62%                            | 7.22%                   | 61.90%                | -29.00%                      | 35.79%                       | 28.57%              |
| baseline_mom_4m              |       21 | 183.77%                      | 81.49%                            | 6.84%                   | 61.90%                | -26.10%                      | 31.13%                       | 26.98%              |
| baseline_mom_5m              |       21 | 164.24%                      | 74.24%                            | 6.71%                   | 61.90%                | -26.96%                      | 31.00%                       | 26.98%              |
| baseline_mom_6m              |       21 | 126.93%                      | 59.72%                            | 6.01%                   | 66.67%                | -33.70%                      | 32.98%                       | 26.98%              |
| baseline_mom_6m_acceleration |       21 | 111.72%                      | 53.52%                            | 4.64%                   | 66.67%                | -35.90%                      | 31.10%                       | 26.98%              |
| xgb_boom_probability         |       21 | 76.21%                       | 38.23%                            | 4.45%                   | 61.90%                | -26.42%                      | 29.63%                       | 20.63%              |
| baseline_mom_3m              |       21 | 32.89%                       | 17.64%                            | 3.03%                   | 61.90%                | -42.53%                      | 31.18%                       | 25.40%              |

## Recent XGB Top-3 backtest months
| month      | selected_tickers   | avg_score   | return_1m   | future_max_return_1_3m   | boom_hit_rate   |
|:-----------|:-------------------|:------------|:------------|:-------------------------|:----------------|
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
| 2026-08-31 | DELL, MRVL, SMCI   | 88.77%      | 17.65%      | 17.65%                   | 0.00%           |
| 2026-09-30 | MRVL, SMCI, LRCX   | 86.16%      | -24.21%     | -24.21%                  | 0.00%           |

## Top feature importance
| feature             |   importance | is_core_momentum   |
|:--------------------|-------------:|:-------------------|
| volatility_6m       |    0.0410858 | False              |
| volatility_3m       |    0.0280414 | False              |
| mom_7m              |    0.0263273 | False              |
| core_mom_456_max    |    0.0256388 | True               |
| mom_6m_last3m       |    0.0255222 | False              |
| mom_12m             |    0.0253648 | False              |
| drawdown_12m        |    0.0252067 | False              |
| qqq_mom_12m         |    0.0245601 | False              |
| drawdown_3m         |    0.0243192 | False              |
| core_mom_456_avg    |    0.0230648 | True               |
| drawdown_6m         |    0.0227906 | False              |
| drawdown_12m_abs    |    0.0222598 | False              |
| mom_3m              |    0.0221607 | False              |
| ma30_slope_1m       |    0.0219952 | False              |
| mom_2m              |    0.0218239 | False              |
| qqq_mom_3m          |    0.0216059 | False              |
| drawdown_3m_abs     |    0.0212353 | False              |
| core_mom_456_std    |    0.0209977 | True               |
| core_mom_456_min    |    0.0209014 | True               |
| price_ma20_ratio    |    0.0204796 | False              |
| price_ma30_ratio    |    0.0203609 | False              |
| mom_6m              |    0.020354  | True               |
| mom_6m_acceleration |    0.0202494 | True               |
| mom_6m_first3m      |    0.020245  | False              |
| mom_1m              |    0.020237  | False              |

## Feature design note
See `outputs/feature_manifest.txt` for the exact clean feature list.

## Correctness notes
- The model does not try to predict exact return size; it predicts probability of joining the future monthly top-10% boom group.
- The split is time-based: train <= 2022, validation 2023–2024, test >= 2025.
- The latest live candidates table does not use future returns; it only uses the newest available panel features.
- This is a research backtest, not investment advice.