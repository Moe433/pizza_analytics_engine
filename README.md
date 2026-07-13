# pizza_analytics_engine

I took a basic procedural pizza simulator script from a class project and rebuilt it into an asynchronous, object-oriented pipeline that uses machine learning to forecast daily order volume.

The goal was to move away from simple sequential loops and design a system that mimics how real backend microservices process concurrent data streams and use that data for business analytics.

## What it does

1. **Async Order Pipeline:** Uses `asyncio.Queue` to build a non-blocking producer-consumer setup. One task simulates six months of order history with a realistic weekday/weekend demand pattern, while three concurrent worker tasks pull from the queue, calculate the bill using explicit data schemas (`dataclasses`), and flatten the records.
2. **Demand Forecasting:** A machine learning layer aggregates the processed records into daily totals with `pandas`, engineers time-series features (lag values, rolling averages, calendar trend), and trains/evaluates both a Linear Regression and a Random Forest model on a chronological holdout set — picking whichever generalizes better instead of assuming.

## v2: making the forecasting actually production-minded

The first version trained a regression on 30 days of pure random noise with only `day_of_week` and `is_weekend` as inputs — there wasn't really a pattern in the data for the model to find, and there was no evaluation step to catch that. Here's what changed:

- **Real signal in the data.** Order volume per day is now generated from an actual demand curve (weekend bump + a slow growth trend + noise) instead of being fully random. A forecasting model is only as honest as the data it's trained on.
- **Enough history to train on.** Bumped the simulation window from 30 days to 180. 30 daily data points isn't enough to learn a weekly pattern *and* validate it.
- **Better features.** Added `lag_1` (previous day's order count), `rolling_7` (7-day rolling average), `month`, and a trend index — the kind of features that actually let a model pick up on momentum, not just "what day of the week is it."
- **A real train/test split.** Split chronologically (last 20% of days held out), not shuffled — shuffling a time series before splitting leaks future data into training and makes your metrics lie to you.
- **Evaluation you can show someone.** Reports MAE, RMSE, and R² on the holdout set for both candidate models, and picks the one with the lower holdout error instead of hardcoding a winner.
- **Model persistence.** Trained model is saved with `joblib` so it doesn't need to be retrained from scratch every run.
- **Recursive multi-day forecasting.** Since `lag_1`/`rolling_7` depend on recent order counts, each day's prediction gets fed back in as history to generate the next one, so it can forecast a week out instead of just one day.

Still worth being upfront about: the underlying data is simulated, single-location, and doesn't account for things like holidays, weather, or promotions. In a real deployment this would need actual historical POS data, a scheduled retraining job, and monitoring for model drift over time — this project demonstrates the pipeline and evaluation discipline, not a production forecasting system.

## How to run it

Make sure you have `pandas`, `scikit-learn`, and `joblib` installed in your virtual environment:

```bash
# Set up environment and install packages
python3 -m venv venv
source venv/bin/activate
pip install pandas scikit-learn joblib

# Run the simulation, train/evaluate the models, and generate a forecast
python3 engine.py
```