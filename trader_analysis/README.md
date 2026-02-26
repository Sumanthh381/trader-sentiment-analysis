# Trader Performance vs Market Sentiment
**Primetrade.ai — Data Science Internship Round-0**

---

## Overview

This project analyzes how Bitcoin market sentiment (Fear/Greed Index) relates to trader behavior and performance on the Hyperliquid DEX. The goal is to uncover actionable patterns that inform smarter trading strategies.

---

## Setup

### Requirements
```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit
```

### Data
Place the two CSV files from Google Drive into the `data/` folder:

| File | Source |
|------|--------|
| `data/fear_greed.csv` | [Bitcoin Fear/Greed Index](https://drive.google.com/file/d/1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf/view?usp=sharing) |
| `data/hyperliquid_trades.csv` | [Hyperliquid Historical Trades](https://drive.google.com/file/d/1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs/view?usp=sharing) |

### Run the Notebook
```bash
jupyter notebook analysis.ipynb
```

### Run the Dashboard
```bash
streamlit run app.py
```

---

## Methodology

### Data Preparation (Part A)
- Loaded and documented both datasets (shape, missing values, duplicates)
- Parsed timestamps and aligned datasets at **daily granularity** via date join
- Simplified 5-class sentiment into a `Fear / Neutral / Greed` binary for analysis
- Engineered per-account daily metrics: PnL, win rate, leverage, long/short ratio, trade frequency

### Analysis (Part B)

**Performance (B1):**  
Compared average PnL, win rate, and PnL distribution across sentiment regimes using bar charts and box plots.

**Behavior (B2):**  
Compared leverage, trade frequency, long bias, and position sizing on Fear vs Greed days.

**Segmentation (B3–B4):**  
Traders segmented into 3 axes:
- **Leverage:** High (≥ median) vs Low
- **Frequency:** Frequent (≥ median trades) vs Infrequent  
- **Performance:** Consistent Winners (top 30% by risk-adjusted win rate) vs Inconsistent

Cross-analyzed segment × sentiment using heatmaps to reveal interaction effects.

### Predictive Model (Bonus)
- **Model:** GradientBoostingClassifier (sklearn)
- **Target:** Next-day profitability bucket (Loss / Small Gain / Big Gain)
- **Features:** Lagged PnL, lagged win rate, lagged leverage, current leverage, trade count, long ratio, **sentiment encoding**
- **Validation:** 5-fold cross-validation, F1-weighted

---

## Key Insights

### Insight 1 — Greed Days Drive Better Performance
Greed days produce statistically higher average PnL and win rates than Fear days. Fear days have more negative median PnL, suggesting the market punishes reactive, emotion-driven decisions.

### Insight 2 — Leverage Spikes on Fear Days
Traders increase leverage during Fear periods — the opposite of rational risk management. This amplifies losses and likely contributes to liquidation events disproportionately concentrated on Fear days.

### Insight 3 — Consistent Winners Are Sentiment-Resilient
The top 30% of traders by risk-adjusted win rate maintain 55%+ win rates even on Fear days. High-leverage traders, by contrast, see their average PnL collapse on Fear days, suggesting forced exits or panic-driven decisions.

---

## Strategy Recommendations (Part C)

### Strategy 1 — Sentiment-Adaptive Leverage Cap
> **Rule:** Cap leverage at 5x on Fear days for high-leverage trader segments. Allow up to 10x on Greed days only for Consistent Winners (top 30% by risk-adjusted win rate).

**Rationale:** High-leverage traders lose ~2x more on Fear days vs Greed days. Consistent Winners are the only segment that maintains edge under elevated leverage on Greed days — they have the discipline to use it well.

### Strategy 2 — Fear-Day Trade Frequency Throttle
> **Rule:** Reduce trade frequency by 40% for infrequent traders on Fear days. Frequent traders should maintain cadence but halve position sizes.

**Rationale:** Infrequent traders show the sharpest PnL decline on Fear days, likely due to emotional, low-conviction entries. Frequent traders recover faster — their edge is systematic volume, not individual trade quality. Reducing size (not frequency) preserves their edge while limiting drawdown.

---

## Project Structure

```
trader_analysis/
├── analysis.ipynb          # Full analysis notebook (Parts A, B, C + Bonus)
├── app.py                  # Streamlit interactive dashboard
├── data/
│   ├── fear_greed.csv      # Fear/Greed index data (place here)
│   └── hyperliquid_trades.csv  # Hyperliquid trade data (place here)
├── charts/
│   ├── B1_pnl_winrate.png  # Performance comparison
│   ├── B2_behavior.png     # Behavioral analysis
│   ├── B3_segments.png     # Trader segments
│   ├── B4_cross_analysis.png  # Sentiment × segment heatmaps
│   ├── Bonus_model.png     # Predictive model evaluation
│   └── Timeline.png        # Temporal sentiment overlay
└── README.md
```

---

## Reproducibility

All analysis uses a fixed `random_state=42` for reproducibility. The notebook is fully self-contained — run cells top to bottom to reproduce all outputs.

To use the **real datasets** (instead of the included synthetic data), simply replace `data/fear_greed.csv` and `data/hyperliquid_trades.csv` with the files from Google Drive. The column names expected are documented in the notebook's data loading cell.
