# Colombia Electricity Demand Forecasting
Independent research by Paula Montañez, economist. Interactive energy market intelligence based on XM national SIN demand (2020–October 2026).

## Findings
Elastic Net achieved daily WAPE 1.722% and reduced MAE by 40.26% against seasonal naive on 304 test dates. Recursive weekly WAPE was 2.321% across 42 complete weeks (294 dates). The preliminary external comparison (27 October dates) yielded WAPE 1.302% for XM and 1.694% for Elastic Net; publication timestamps and real-time information availability are not verified.

## Method
Seasonal naive, Elastic Net and XGBoost; 14 lagged/calendar features; five expanding-window CV folds within 2020–2024; validation 2025; refit through 2025; test 2026. Absolute-loss DM-style HAC tests, distribution diagnostics and recursive forecasting. Model coefficients are exported in original units; no pickle loading or retraining is required for the app. Not a live forecast or causal study.

## Run
`pip install -r requirements.txt` then `streamlit run app.py`. On Streamlit Community Cloud select `main`, `app.py`, Python 3.12.

## Data and references
Only derived summaries and fitted coefficients are bundled; original XM observations and forecast files are not included pending verification of redistribution permissions. Upload your own authorized daily CSV for forecasts. [XM](https://sinergox.xm.com.co/) · [Forecasting: Principles and Practice](https://otexts.com/fpp3/) · [Elastic Net](https://doi.org/10.1111/j.1467-9868.2005.00503.x) · [XGBoost](https://doi.org/10.1145/2939672.2939785) · [Diebold–Mariano](https://doi.org/10.1080/07350015.1995.10524599).
