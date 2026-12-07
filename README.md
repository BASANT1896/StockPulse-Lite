<div align="center">

# StockPulse Lite

**A smart stock register for clothing vendors. It forecasts the next 7 days of demand for every item and tells you what to reorder and what to stop buying.**


![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Uvicorn](https://img.shields.io/badge/Uvicorn-499848?logo=gunicorn&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?logo=css3&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![Joblib](https://img.shields.io/badge/Joblib-model%20storage-4B8BBE)
![Kaggle](https://img.shields.io/badge/Kaggle-training-20BEFF?logo=kaggle&logoColor=white)


</div>

---

## What is this?

StockPulse Lite is a small web dashboard for a clothing seller. You give it your stock numbers, and it answers three questions:

1. **What will I sell this week?** A machine learning model predicts the next 7 days of sales for every item.
2. **What do I need to reorder, and how much?** It compares the forecast with your current stock and your supplier's lead time.
3. **What is sitting on my shelf doing nothing?** It flags slow movers so you can see how much money is tied up.

It is built with plain HTML and CSS pages served by FastAPI. There is no React, no Node.js and no build step.

---

## What the dashboard does

| Section | What it gives the vendor |
|---|---|
| **KPI cards** | Total active SKUs, critical low-stock alerts, slow-moving/overstocked items, and estimated weekly unit sales. |
| **Upload inventory CSV** | Upload your stock file. Every row is forecast straight away. You can add or update items, or replace everything. |
| **Log a sale or restock** | A small form (plus a "Sell 1" button on every row) so you can record what happened and watch stock and alerts change live. |
| **Reorder queue** | Items that will run out before a new order can arrive, with a suggested quantity. Click **Mark reordered**, then **Receive stock** when the delivery comes. |
| **Slow movers and dead stock** | Items with far too much stock for how slowly they sell, and the cash tied up in each. |
| **How stock is moving** | Daily (last 30 days) and monthly (last 6 months) charts of units sold vs. units received, plus top sellers and a log of recent stock movements. |
| **Inventory and ML forecast table** | One row per SKU with current stock, 7-day forecast, days until stockout, status and suggested reorder. Searchable and filterable by status. |
| **Advance one day** | A demo button that simulates a day of sales for every item and delivers any orders that are due. |
| **Reset to sample data** | Wipes everything and goes back to the starting demo. |

### Status labels

| Status | Meaning |
|---|---|
| 🔴 **Critical** | You will run out before a new order can arrive. Order now. |
| 🟡 **Watch** | You will run out soon after the lead time. Order soon. |
| 🟢 **Healthy** | Stock is fine. |
| 🔵 **Overstock** | Far too much stock for how slowly it sells. |
| 🟣 **Ordered** | You have already placed an order and it will arrive in time. |

---

## How the machine learning works

1. For every item, the app looks at how fast it has been selling lately (7-day and 30-day averages).
2. It adds context: day of the week, month, discount, promotion, and how many days the current stock will last.
3. A **HistGradientBoostingRegressor** (scikit-learn) predicts next-7-day demand as a **multiplier** of the item's recent average:

   ```
   multiplier = units sold in next 7 days / (7 x average daily sales of last 30 days)
   forecast   = multiplier x 7 x recent average daily sales
   ```

4. Because the target is a multiplier, the model is scale-free. A model trained on Kaggle's large retail numbers still works for a small shop.
5. From the forecast, the app works out:
   - **Days until stockout** = current stock / expected daily sales
   - **Status** by comparing days until stockout with the supplier **lead time**
   - **Suggested reorder** = enough to cover the lead time plus two extra weeks, with a small safety cushion, minus what you already have or have already ordered

The reorder and status thresholds are at the top of `app/ml_model.py` and are easy to change.

---

## Tech stack

| Layer | Tools |
|---|---|
| Web server | FastAPI, Uvicorn |
| Pages | Jinja2 templates, HTML, one static CSS file |
| ML | scikit-learn (HistGradientBoostingRegressor), Pandas, NumPy |
| Model storage | Joblib (`model.joblib`) |
| Database | SQLite |
| Model training | Kaggle notebook (Retail Store Inventory Forecasting Dataset) |
| IDE | PyCharm with a Python virtual environment |

---

## Project layout

```
stockpulse_lite/
├── run.py              # Start the server (python run.py)
├── charts.py           # Builds the daily / monthly chart data
├── model.joblib        # Trained model (demo model included)
├── requirements.txt    # Python dependencies
├── README.md
├── app/
│   ├── ml_model.py     # Features, prediction, status rules, retraining
│   └── ...             # FastAPI routes, database code
├── templates/          # Jinja2 HTML pages
└── static/             # CSS
```

The Kaggle training script is included separately and is meant to be pasted into a Kaggle notebook cell.

---

## Run it locally (PyCharm)

1. Open the `stockpulse_lite` folder in PyCharm.
2. Create a virtual environment (venv) for the project.
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the app:
   ```bash
   python run.py
   ```
5. Open the address printed in the terminal (usually `http://127.0.0.1:8000`).

---

## Using your own data

Upload a CSV with these columns:

| Column | Required? |
|---|---|
| `sku` | Yes |
| `current_stock` | Yes |
| `avg_daily_sales` | Yes |
| `item_name`, `category`, `size`, `color`, `price`, `lead_time_days`, `discount`, `promo` | Optional |

Header names are flexible, and a sample file can be downloaded from the dashboard.

Tick **"Replace all existing items and clear history"** the first time to start clean, then log sales as they happen or re-upload your stock file regularly.

---

## Training the model on Kaggle

1. Create a new Kaggle notebook.
2. Click **+ Add Input** and add the **Retail Store Inventory Forecasting Dataset**.
3. Paste the training script into one cell and run it (it takes seconds).
4. Download `model.joblib` from the notebook's **Output** tab.
5. Put it in the project root, next to `run.py`, replacing the demo model.

You can also retrain locally:

```bash
python -m app.ml_model --kaggle path/to/retail_store_inventory.csv
```

Weather and competitor price are left out on purpose, because a vendor cannot supply them in a stock CSV. By default the script trains on all categories for more data. Set `ONLY_CLOTHING = True` in the script to train on clothing only.

---

## Good to know

- **Forecasts are estimates.** They help you decide what to reorder, but they will not be right every time.
- **The bundled `model.joblib` is a demo model**, trained on generated data with the same shape as the Kaggle dataset.
- **The sample sales history is generated.** The numbers are not real until you upload your own file.
- **Accuracy on the real Kaggle dataset has not been tested here.** The training script prints its error next to a plain 30-day-average baseline when you run it. If the gap is small, that is an honest result, not a bug.
- If you see a scikit-learn version warning after loading a Kaggle-trained model, retrain locally with the command above.
- Until the model has your own sales history, it relies on the `avg_daily_sales` number in your CSV.

---

## License

Add a license of your choice (for example, MIT) before sharing publicly.
