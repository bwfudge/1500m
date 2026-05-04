# 1500m Winner Profile Dashboard

Interactive Streamlit dashboard for analysing elite men's 1500m race-analysis data, with a focus on Elliot Giles versus race winners and the field.

## What It Shows

- Winner versus field split and position profiles.
- Elliot Giles comparison against winners and the field.
- Pack movement through the race.
- Final 300m, 200m, and 100m closing metrics.
- Race-by-race and athlete-by-athlete explorer views.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to https://share.streamlit.io.
3. Create a new app from this repository.
4. Set the app entrypoint to:

```text
dashboard.py
```

The deployed dashboard only needs:

- `dashboard.py`
- `analysis.py`
- `output_long.csv`
- `requirements.txt`
- `.streamlit/config.toml`

The raw PDFs are intentionally excluded from the deployed repository.
