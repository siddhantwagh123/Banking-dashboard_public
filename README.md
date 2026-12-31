# Bank Customer Segmentation & Deposit Propensity Dashboard

Interactive Streamlit dashboard summarizing the January 2015 Santander Product Recommendation analysis (unbiased sample of 293,423 customers, real bank products only).

Live demo: (link to add)

## How to Run

From this `dashboard_public/` folder:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Pages
- **Overview:** Project goal, data source, product scope note (gold loan, IPO, and insurance are excluded), and honest limits.
- **Segments:** Summary table plus bar charts for segment sizes and all-customer deposit rates.
- **Recommendations:** Per-segment scheme, evidence, caveat, and key numbers.
- **Model results:** Model comparison table, LightGBM cumulative gains chart, feature ablation table, and split-gain feature importance chart.
- **Target list:** Filterable top-10% look-alike prospect list (held-out test customers only; rank 1 = highest score) when `data/target_list.csv` is present locally; not published in the public version because it comes from competition data.

## Folder Contents
- `app.py` — Streamlit application
- `requirements.txt` — Python dependencies
- `data/` — Precomputed CSVs, JSON recommendations, and feature importance chart
