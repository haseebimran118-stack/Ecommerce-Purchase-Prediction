# Ecommerce Purchase Prediction

A Streamlit dashboard for exploring the UCI Online Shoppers Purchasing Intention dataset and predicting purchase intent with the included trained model.

## Data source

The dashboard fetches **UCI Machine Learning Repository dataset 468** using the official `ucimlrepo` Python package. The dataset is historical research data (12,330 sessions), not a live feed of current shoppers or transactions. The app caches the response for one hour. Use **Refresh UCI dataset** in the sidebar to request it again. If UCI is temporarily unavailable, the app clearly indicates that it has fallen back to the CSV bundled with this repository.

Dataset: https://archive.ics.uci.edu/dataset/468/online

Citation: Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q. Licensed under CC BY 4.0.

## Setup (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. An internet connection is required to fetch the UCI dataset; the bundled CSV is used as a clearly labelled fallback.

## Project structure

```text
app.py
.streamlit/config.toml
dataset/online_shoppers_intention.csv
models/best_model.pkl
src/
outputs/visualizations/
requirements.txt
```

## Notes

- The UCI dataset describes historical sessions; connecting to UCI does not make the dashboard real-time.
- The prediction page uses the model included in `models/best_model.pkl`.
- Keep the model's compatible scikit-learn version when installing dependencies.
