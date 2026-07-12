import asyncio
import logging
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Dict, Any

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
    def __init__(self):
        self._current_id = 0
        # start timeline 30 days back to generate trend data for the ML model
        self._base_time = datetime.now() - timedelta(days=30)

    def generate_mock_order(self) -> OrderPayload:
        self._current_id += 1
        
        # randomize time gap between orders to make timestamps look organic
        self._base_time += timedelta(minutes=random.randint(5, 45))
        
        size = random.choice(CONFIG.SIZES)
        toppings = random.sample(CONFIG.TOPPINGS, k=random.randint(1, len(CONFIG.TOPPINGS)))
        delivery_fee = float(random.randint(int(CONFIG.DELIVERY_MIN), int(CONFIG.DELIVERY_MAX)))
        
        return OrderPayload(
            order_id=self._current_id,
            size=size,
            toppings=toppings,
            delivery_fee=delivery_fee,
            timestamp=self._base_time
        )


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


async def order_ingress_producer(queue: asyncio.Queue, target_count: int, factory: TransactionFactory):
    for _ in range(target_count):
        order = factory.generate_mock_order()
        await queue.put(order)
        # sleep briefly to let consumer tasks yield control and process
        await asyncio.sleep(0.001) 
    
    logger.info(f"Ingress stream closed. Queued {target_count} items.")


async def kitchen_processing_worker(worker_id: int, queue: asyncio.Queue, pipeline_output: List[Dict[str, Any]], total_orders: int):
    processed = 0
    while len(pipeline_output) < total_orders:
        try:
            # 100ms timeout keeps workers from locking up if queue dries up
            order: OrderPayload = await asyncio.wait_for(queue.get(), timeout=0.1)
        except asyncio.TimeoutError:
            break

        receipt = PricingMicroservice.compute_financials(order)
        processed += 1
        
        # flatten payload features to prepare for pandas df ingestion
        record = {
            "order_id": order.order_id,
            "timestamp": order.timestamp,
            "day_of_week": order.timestamp.weekday(),  # 0=Mon, 6=Sun
            "hour": order.timestamp.hour,
            "is_weekend": 1 if order.timestamp.weekday() >= 5 else 0,
            "size": order.size,
            "toppings_count": len(order.toppings),
            "gross_total": receipt.gross_total
        }
        pipeline_output.append(record)
        queue.task_done()
        
        if processed % 150 == 0:
            logger.info(f"Worker_{worker_id}: processed {processed} entries.")


class PredictiveAnalyticsEngine:
    def __init__(self, data_records: List[Dict[str, Any]]):
        import pandas as pd
        self.df = pd.DataFrame(data_records)

    def run_inference_pipeline(self):
        import pandas as pd
        from sklearn.linear_model import LinearRegression
        
        logger.info("Reshaping pipeline data into daily summary matrices...")
        
        self.df['date'] = self.df['timestamp'].dt.date
        daily_summary = self.df.groupby('date').agg(
            total_orders=('order_id', 'count'),
            day_of_week=('day_of_week', 'first'),
            is_weekend=('is_weekend', 'first'),
            gross_revenue=('gross_total', 'sum')
        ).reset_index()

        X = daily_summary[['day_of_week', 'is_weekend']]
        y = daily_summary['total_orders']

        # simple regression model to pinpoint demand spikes based on calendar day
        model = LinearRegression()
        model.fit(X, y)
        
        logger.info("Regression model converged successfully.")
        
        # forecast target: coming Friday volume patterns
        mock_friday = pd.DataFrame([{"day_of_week": 4, "is_weekend": 0}])
        predicted_volume = model.predict(mock_friday)[0]

        total_rev = self.df['gross_total'].sum()
        avg_receipt = self.df['gross_total'].mean()

        print("\n" + "-"*50)
        print("METRICS_SUMMARY // FORECAST_LOGISTICS_OUTPUT")
        print("-"*50)
        print(f"Total Records Parsed    : {len(self.df)}")
        print(f"Gross Run Revenue       : ${total_rev:,.2f}")
        print(f"Mean Order Value        : ${avg_receipt:.2f}")
        print(f"Target Friday Forecast  : {int(predicted_volume)} units")
        print("-"*50 + "\n")


async def main():
    logger.info("Initializing async event loop pipeline...")
    
    target_simulation_volume = 1200  
    order_queue = asyncio.Queue(maxsize=200)
    transaction_records = []
    
    factory = TransactionFactory()
    
    # split up workload into 1 producer and 3 concurrent queue consumers
    producer_task = asyncio.create_task(
        order_ingress_producer(order_queue, target_simulation_volume, factory)
    )
    
    worker_pool = [
        asyncio.create_task(kitchen_processing_worker(i, order_queue, transaction_records, target_simulation_volume))
        for i in range(1, 4)
    ]

    await producer_task
    await asyncio.gather(*worker_pool)
    await order_queue.join()
    
    logger.info("Pipeline processing complete. Handoff to analytics kernel.")
    
    analytics = PredictiveAnalyticsEngine(transaction_records)
    analytics.run_inference_pipeline()


if __name__ == "__main__":
    asyncio.run(main())