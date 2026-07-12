# pizza_analytics_engine

I took a basic procedural pizza simulator script from a class project and rebuilt it into an asynchronous, object-oriented pipeline that uses machine learning to forecast daily order volume. 

The goal was to move away from simple sequential loops and design a system that mimics how real backend microservices process concurrent data streams and use that data for business analytics.

## What it does

1. **Async Order Pipeline:** Uses `asyncio.Queue` to build a non-blocking producer-consumer setup. One task creates a stream of orders backdated over a 30-day window, while three concurrent worker tasks pull from the queue, calculate the bill using explicit data schemas (`dataclasses`), and flatten the records.
2. **Demand Forecasting:** A machine learning layer takes the processed records, groups them into daily totals using `pandas`, and trains a `scikit-learn` Linear Regression model. It evaluates calendar features (like days of the week and weekends) to predict future order volume spikes for inventory planning.

## How to run it

Make sure you have `pandas` and `scikit-learn` installed in your virtual environment:

```bash
# Set up environment and install packages
python3 -m venv venv
source venv/bin/activate
pip install pandas scikit-learn

# Run the simulation and model training
python3 engine.py