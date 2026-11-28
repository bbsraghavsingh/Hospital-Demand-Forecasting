# Hospital Demand Forecasting — YuvaIntern

**Data disclosure:** the 500,000-row dataset is synthetic, not real hospital or patient data. It is a method demonstration only.

- `data/`: compressed synthetic event records
- `outputs/`: weekly series, backtest metrics, 13-week forecasts and reconciled totals
- `reports/`: Word report and charts
- `src/run_project.py`: reproducible pipeline

Run `pip install -r requirements.txt` then `python src/run_project.py`. Models: Seasonal Naive, ETS and lag-feature Random Forest. Two expanding origins, 13-week test windows. Never claim synthetic metrics as real-world accuracy.
