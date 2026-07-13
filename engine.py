"""
Pizza Order Analytics Engine
-----------------------------
Async order pipeline + ML demand forecasting.

v2 notes: the original version trained a regression on 30 days of pure
random noise, which meant the model wasn't really learning anything -
there was no real signal to find. This version fixes that at the root:
the simulated data now actually has a weekday/weekend pattern and a
slow growth trend baked in (like a real pizza shop would), there's
enough history to train on, and the forecasting layer got a real
feature engineering + evaluation + persistence pass. See README for
the full list of changes.
"""

import asyncio
import logging
import random
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional

warnings.filterwarnings("ignore")  # sklearn whines about feature names on predict, not worth the noise in the logs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("PizzaEngine")


@dataclass(frozen=True)
class PizzaConfig:
    SIZES: List[str] = field(default_factory=lambda: ["Small", "Medium", "Large"])
    BASE_PRICES: Dict[str, float] = field(default_factory=lambda: {
        "Small": 8.00, "Medium": 10.00, "Large": 12.00
    })
    TOPPINGS: List[str] = field(default_factory=lambda: ["Pepperoni", "Mushroom", "Sausage", "Onion"])
    TOPPING_EXTRA_PRICE: float = 1.50
    DELIVERY_MIN: float = 0.0
    DELIVERY_MAX: float = 3.0
    # 30 days was never going to be enough to train on - you need enough history
    # for the model to actually see multiple weekly cycles and a trend
    SIMULATION_DAYS: int = 180
    MODEL_PATH: str = "demand_model.joblib"
    FORECAST_HORIZON_DAYS: int = 7
    TEST_SPLIT_FRACTION: float = 0.2  # last 20% of days held out, chronologically
    RANDOM_SEED: int = 42  # fixed so results are reproducible run to run - no more "wait, it picked a different model this time"

CONFIG = PizzaConfig()


@dataclass
class OrderPayload:
    order_id: int
    size: str
    toppings: List[str]
    delivery_fee: float
    timestamp: datetime


@dataclass
class FinancialReceipt:
    base_cost: float
    extra_toppings_count: int
    extra_toppings_cost: float
    delivery_cost: float
    gross_total: float


class TransactionFactory:
    """Generates mock order data with a believable demand pattern baked in.

    Important bit: the daily order VOLUME is decided first (based on day of
    week + a slow upward trend + some noise), then individual orders get
    spread across that day. This is different from the v1 approach, which
    just spat out orders one after another with random gaps and no real
    structure - looked busy but had nothing for a model to actually learn.
    """

    def __init__(self):
        self._order_id = 0
        self._start_date = datetime.now() - timedelta(days=CONFIG.SIMULATION_DAYS)

    def _expected_orders_for_day(self, day_index: int, weekday: int) -> int:
        base = 25
        weekend_bump = 16 if weekday >= 5 else 0
        # slow growth over the 6 month window, like word of mouth building up
        trend = day_index * 0.12
        noise = random.gauss(0, 4)
        return max(5, int(round(base + weekend_bump + trend + noise)))

    def generate_day(self, day_index: int) -> List[OrderPayload]:
        day_date = self._start_date + timedelta(days=day_index)
        order_count = self._expected_orders_for_day(day_index, day_date.weekday())

        orders = []
        for _ in range(order_count):
            self._order_id += 1
            # spread orders across an 11am-11pm window, weighted toward dinner rush
            minute_offset = int(random.triangular(0, 12 * 60, 8 * 60))
            ts = day_date.replace(hour=11, minute=0, second=0, microsecond=0) + timedelta(minutes=minute_offset)

            size = random.choice(CONFIG.SIZES)
            toppings = random.sample(CONFIG.TOPPINGS, k=random.randint(1, len(CONFIG.TOPPINGS)))
            delivery_fee = float(random.randint(int(CONFIG.DELIVERY_MIN), int(CONFIG.DELIVERY_MAX)))

            orders.append(OrderPayload(
                order_id=self._order_id,
                size=size,
                toppings=toppings,
                delivery_fee=delivery_fee,
                timestamp=ts
            ))
        return orders


class PricingMicroservice:
    @staticmethod
    def compute_financials(order: OrderPayload) -> FinancialReceipt:
        base = CONFIG.BASE_PRICES[order.size]
        extra_count = max(0, len(order.toppings) - 1)
        extra_cost = extra_count * CONFIG.TOPPING_EXTRA_PRICE
        total = base + extra_cost + order.delivery_fee

        return FinancialReceipt(
            base_cost=base,
            extra_toppings_count=extra_count,
            extra_toppings_cost=extra_cost,
            delivery_cost=order.delivery_fee,
            gross_total=total
        )


async def order_ingress_producer(queue: asyncio.Queue, factory: TransactionFactory):
    for day_index in range(CONFIG.SIMULATION_DAYS):
        for order in factory.generate_day(day_index):
            await queue.put(order)
        await asyncio.sleep(0.001)  # let consumers breathe between days

    logger.info(f"Ingress stream closed. Simulated {CONFIG.SIMULATION_DAYS} days of orders.")


async def kitchen_processing_worker(worker_id: int, queue: asyncio.Queue, pipeline_output: List[Dict[str, Any]], stop_event: asyncio.Event):
    processed = 0
    while not (stop_event.is_set() and queue.empty()):
        try:
            order: OrderPayload = await asyncio.wait_for(queue.get(), timeout=0.2)
        except asyncio.TimeoutError:
            continue

        receipt = PricingMicroservice.compute_financials(order)
        processed += 1

        record = {
            "order_id": order.order_id,
            "timestamp": order.timestamp,
            "day_of_week": order.timestamp.weekday(),
            "hour": order.timestamp.hour,
            "is_weekend": 1 if order.timestamp.weekday() >= 5 else 0,
            "size": order.size,
            "toppings_count": len(order.toppings),
            "gross_total": receipt.gross_total
        }
        pipeline_output.append(record)
        queue.task_done()

        if processed % 500 == 0:
            logger.info(f"Worker_{worker_id}: processed {processed} entries.")


class DemandForecaster:
    """Handles feature engineering, training, evaluation, and persistence.

    Kept this separate from the old PredictiveAnalyticsEngine name because
    honestly it wasn't really an "engine" before - it was one regression
    call. This does the things you'd actually need before trusting a
    forecast: real features, a proper holdout, and metrics you can put in
    front of someone.
    """

    FEATURE_COLUMNS = ["day_of_week", "is_weekend", "month", "day_index", "lag_1", "rolling_7"]

    def __init__(self, data_records: List[Dict[str, Any]]):
        import pandas as pd
        self.df_raw = pd.DataFrame(data_records)
        self.daily = None
        self.model = None
        self.model_name = None
        self.metrics = {}

    def build_daily_features(self):
        import pandas as pd

        self.df_raw["date"] = self.df_raw["timestamp"].dt.date
        daily = self.df_raw.groupby("date").agg(
            total_orders=("order_id", "count"),
            day_of_week=("day_of_week", "first"),
            is_weekend=("is_weekend", "first"),
            gross_revenue=("gross_total", "sum")
        ).reset_index()

        daily["date"] = pd.to_datetime(daily["date"])
        daily = daily.sort_values("date").reset_index(drop=True)

        daily["month"] = daily["date"].dt.month
        daily["day_index"] = range(len(daily))  # stand-in for the trend component

        # lag + rolling features - these are what actually make this a time series
        # model instead of a lookup table on calendar day. first week gets dropped
        # since there's no history yet to compute them from.
        daily["lag_1"] = daily["total_orders"].shift(1)
        daily["rolling_7"] = daily["total_orders"].shift(1).rolling(window=7).mean()

        daily = daily.dropna().reset_index(drop=True)
        self.daily = daily
        return daily

    def train_and_evaluate(self):
        from sklearn.linear_model import LinearRegression
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        if self.daily is None:
            self.build_daily_features()

        n = len(self.daily)
        split_idx = int(n * (1 - CONFIG.TEST_SPLIT_FRACTION))

        # chronological split, not a random shuffle - shuffling a time series
        # before splitting leaks future data into training and makes the
        # eval numbers lie to you
        train_df = self.daily.iloc[:split_idx]
        test_df = self.daily.iloc[split_idx:]

        X_train, y_train = train_df[self.FEATURE_COLUMNS], train_df["total_orders"]
        X_test, y_test = test_df[self.FEATURE_COLUMNS], test_df["total_orders"]

        candidates = {
            "LinearRegression": LinearRegression(),
            "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42),
        }

        results = {}
        for name, model in candidates.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            results[name] = {
                "model": model,
                "mae": mean_absolute_error(y_test, preds),
                "rmse": mean_squared_error(y_test, preds) ** 0.5,
                "r2": r2_score(y_test, preds),
            }

        # pick whichever scored lower MAE on the holdout - no reason to
        # hardcode a winner, let the numbers decide
        best_name = min(results, key=lambda k: results[k]["mae"])
        self.model = results[best_name]["model"]
        self.model_name = best_name
        self.metrics = {k: {m: v[m] for m in ("mae", "rmse", "r2")} for k, v in results.items()}

        logger.info(f"Selected model: {best_name} (lowest holdout MAE)")
        return results

    def save_model(self, path: str = CONFIG.MODEL_PATH):
        import joblib
        if self.model is None:
            raise RuntimeError("No trained model to save yet - call train_and_evaluate() first")
        joblib.dump({"model": self.model, "features": self.FEATURE_COLUMNS, "name": self.model_name}, path)
        logger.info(f"Model saved to {path}")

    def forecast_next_days(self, days: int = CONFIG.FORECAST_HORIZON_DAYS) -> List[Dict[str, Any]]:
        """Rolls the model forward day by day. Since lag_1/rolling_7 depend on
        recent order counts, each new prediction gets fed back in as history
        for the next one - can't just batch-predict a week at once when your
        features depend on yesterday's answer.
        """
        import pandas as pd

        if self.model is None:
            raise RuntimeError("Train the model before forecasting")

        history = self.daily.copy()
        forecasts = []

        for step in range(days):
            last_date = history["date"].iloc[-1]
            next_date = last_date + timedelta(days=1)

            row = {
                "day_of_week": next_date.weekday(),
                "is_weekend": 1 if next_date.weekday() >= 5 else 0,
                "month": next_date.month,
                "day_index": history["day_index"].iloc[-1] + 1,
                "lag_1": history["total_orders"].iloc[-1],
                "rolling_7": history["total_orders"].iloc[-7:].mean(),
            }
            X_next = pd.DataFrame([row])[self.FEATURE_COLUMNS]
            predicted = float(self.model.predict(X_next)[0])

            forecasts.append({"date": next_date.date(), "predicted_orders": round(predicted, 1)})

            # append prediction to history so next iteration's lag/rolling features use it
            history = pd.concat([history, pd.DataFrame([{**row, "date": next_date, "total_orders": predicted}])], ignore_index=True)

        return forecasts

    def print_report(self, forecasts: Optional[List[Dict[str, Any]]] = None):
        print("\n" + "-" * 55)
        print("PIZZA DEMAND FORECAST // MODEL EVALUATION REPORT")
        print("-" * 55)
        for name, m in self.metrics.items():
            marker = " <- selected" if name == self.model_name else ""
            print(f"{name:16s} MAE: {m['mae']:.2f}  RMSE: {m['rmse']:.2f}  R2: {m['r2']:.3f}{marker}")

        total_rev = self.df_raw["gross_total"].sum()
        avg_receipt = self.df_raw["gross_total"].mean()
        print(f"\nTotal Records Parsed    : {len(self.df_raw)}")
        print(f"Gross Revenue (sim)     : ${total_rev:,.2f}")
        print(f"Mean Order Value        : ${avg_receipt:.2f}")

        if forecasts:
            print(f"\nNext {len(forecasts)}-day forecast ({self.model_name}):")
            for f in forecasts:
                print(f"  {f['date']}  ->  {f['predicted_orders']} orders")
        print("-" * 55 + "\n")


async def main():
    logger.info("Initializing async event loop pipeline...")

    random.seed(CONFIG.RANDOM_SEED)  # locks in order generation so every run produces the same data/metrics

    order_queue = asyncio.Queue(maxsize=200)
    transaction_records: List[Dict[str, Any]] = []
    stop_event = asyncio.Event()

    factory = TransactionFactory()

    producer_task = asyncio.create_task(order_ingress_producer(order_queue, factory))
    worker_pool = [
        asyncio.create_task(kitchen_processing_worker(i, order_queue, transaction_records, stop_event))
        for i in range(1, 4)
    ]

    await producer_task
    await order_queue.join()
    stop_event.set()  # tell workers no more orders are coming so they can exit
    await asyncio.gather(*worker_pool)

    logger.info("Pipeline processing complete. Handoff to forecasting layer.")

    forecaster = DemandForecaster(transaction_records)
    forecaster.build_daily_features()
    forecaster.train_and_evaluate()
    forecaster.save_model()
    forecasts = forecaster.forecast_next_days()
    forecaster.print_report(forecasts)


if __name__ == "__main__":
    asyncio.run(main())