# StockPulse Lite

A vendor inventory dashboard for a clothing seller. FastAPI + Jinja2 + one CSS file, SQLite storage, and a
scikit-learn model that forecasts 7-day demand for every SKU and turns it into Reorder / Watch / OK actions.

## Run it in PyCharm

1. **File > Open** the `stockpulse_lite` folder.
2. **Settings > Project > Python Interpreter > Add Interpreter > Virtualenv** (Python 3.10+).
3. Open the terminal in PyCharm and run `pip install -r requirements.txt`.
4. Right-click `run.py` and choose **Run**, or run `uvicorn app.main:app --reload` from the project root.
5. Open http://127.0.0.1:8000

On first start the app creates `data/stockpulse.db`, loads 48 sample SKUs with 90 days of demo history, and loads `model.joblib`.
If `model.joblib` is missing or was saved by an incompatible scikit-learn version, it trains a quick demo model by itself.

## Use your Kaggle-trained model

1. Run `kaggle/train_on_kaggle.py` in a Kaggle notebook with the *Retail Store Inventory Forecasting Dataset* added as an input.
2. Download `/kaggle/working/model.joblib` and replace the `model.joblib` in the project root. Restart the server.
3. If you see a scikit-learn version warning, retrain locally instead (same result, no version clash):
   `python -m app.ml_model --kaggle path/to/retail_store_inventory.csv`

The footer of the dashboard shows what the loaded model was trained on and its error on held-out data.

## What the vendor can do

| Feature | Where |
|---|---|
| KPI strip: active SKUs, critical alerts, slow movers, forecast weekly sales | top of the page |
| Upload a CSV (adds new SKUs, updates existing ones, or replaces everything) | *Upload inventory CSV* |
| Log a sale or restock, advance the store date by a day | *Log a sale or restock*, *Advance one day* |
| Reorder queue with suggested quantity and **Mark reordered**, then **Receive stock** | *Reorder queue* |
| Slow-mover and dead-stock list with cash tied up | *Slow movers and dead stock* |
| Daily (30 days) and monthly (6 months) sold vs received chart, top sellers, movement log | *How stock is moving* |
| Searchable, filterable table of every SKU with forecast, days until stockout and status | bottom of the page |

## CSV format

Required: `sku`, `current_stock`, `avg_daily_sales`.
Optional: `item_name`, `category`, `size`, `color`, `price`, `lead_time_days` (default 7), `discount` (% off, default 0), `promo` (0/1).
Common alternative headers (`stock`, `qty`, `item`, `colour`, ...) are recognised. Day of week and season are read from the store date,
so a `season` column is accepted but not needed. `data/sample_inventory.csv` is a ready example.

## How it works

* **Model.** `HistGradientBoostingRegressor` predicts a demand multiplier: units sold over the next 7 days divided by
  7 x the 30-day average. Features: recent momentum (7-day vs 30-day average), discount, promo flag, weekday, month,
  and days of stock cover. Forecast = multiplier x 7 x the item's 30-day average, so it works at any shop size.
* **Averages.** Computed from the sales you log. Until a SKU has history, the CSV's `avg_daily_sales` is used.
* **Days until stockout** = current stock / (7-day forecast / 7).
* **Status rules** (constants at the top of `app/ml_model.py`):
  * **Critical**: runs out before a new order could arrive (days left < lead time)
  * **Watch**: runs out within lead time + 7 days
  * **Ordered**: an order is on the way and arrives before stock runs out
  * **Overstock**: at least 60 days of cover and 10+ units on the shelf
  * **Healthy**: everything else
* **Suggested reorder** = forecast demand for (lead time + 14 days) x 1.15 safety, minus stock on hand and on order.
* **Demo history.** The 90 days of sales behind the sample charts are generated, not real. Upload your own CSV with
  "Replace all existing items" to start clean.

## Project layout

```
stockpulse_lite/
├── run.py                    start the server (PyCharm friendly)
├── model.joblib              trained model (replace with the Kaggle one)
├── requirements.txt
├── kaggle/train_on_kaggle.py training script for a Kaggle notebook
├── data/sample_inventory.csv
└── app/
    ├── main.py               FastAPI routes
    ├── ml_model.py           features, training, forecast, reorder rules
    ├── database.py           SQLite, vendor actions, dashboard queries
    ├── charts.py             server-side SVG chart
    ├── templates/index.html
    └── static/style.css
```
