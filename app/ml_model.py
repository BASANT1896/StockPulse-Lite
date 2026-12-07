"""ML layer for StockPulse Lite: features, training, inference and reorder rules.

The model does NOT predict raw units (those depend on how big a shop is).
It predicts a demand multiplier:

    multiplier = units sold in the next 7 days / (7 x average daily sales of the last 30 days)

so a model trained on Kaggle's retail numbers still works for a small clothing shop.
    7-day forecast = multiplier x 7 x recent average daily sales

Retrain locally:
    python -m app.ml_model --kaggle path/to/retail_store_inventory.csv
    python -m app.ml_model --synthetic
"""
from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model.joblib"
FEATURES = ["momentum", "discount", "promo", "dow", "month", "cover_days"]

# ---- business rules (change freely) --------------------------------------
WATCH_BUFFER_DAYS = 7    # "Watch" = runs out within lead time + this many days
SLOW_COVER_DAYS = 60     # "Overstock" = stock covers at least this many days of demand
SLOW_MIN_STOCK = 10      # ...and at least this many units are sitting on the shelf
REVIEW_DAYS = 14         # reorder enough to cover lead time + this many extra days
SAFETY = 1.15            # +15% safety stock


# ---- features --------------------------------------------------------------
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """df needs: avg7, avg30, stock, discount, promo, dow, month."""
    base = df["avg30"].clip(lower=0.05)
    out = pd.DataFrame(index=df.index)
    out["momentum"] = (df["avg7"] / base).clip(0.2, 5)       # is demand speeding up or slowing down?
    out["discount"] = df["discount"].clip(0, 80)
    out["promo"] = df["promo"].clip(0, 1)
    out["dow"] = df["dow"]
    out["month"] = df["month"]
    out["cover_days"] = (df["stock"] / base).clip(0, 60)     # how many days the stock lasts
    return out[FEATURES]


def build_training_frame(raw: pd.DataFrame):
    """raw columns: date, store, product, units, stock, discount, promo (one row per day)."""
    d = raw.sort_values(["store", "product", "date"]).reset_index(drop=True)
    g = d.groupby(["store", "product"])["units"]
    d["avg7"] = g.transform(lambda s: s.rolling(7).mean())
    d["avg30"] = g.transform(lambda s: s.rolling(30).mean())
    d["next7"] = g.transform(lambda s: s.rolling(7).sum().shift(-7))   # units sold over the NEXT 7 days
    d = d.dropna(subset=["avg7", "avg30", "next7"])
    d = d[d["avg30"] >= 0.5].copy()
    d["dow"] = d["date"].dt.dayofweek
    d["month"] = d["date"].dt.month
    X = make_features(d)
    y = (d["next7"] / (7 * d["avg30"])).clip(0, 4)
    return X, y, d


def load_kaggle_csv(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path, parse_dates=["Date"])
    raw = raw.rename(columns={"Date": "date", "Store ID": "store", "Product ID": "product",
                              "Units Sold": "units", "Inventory Level": "stock",
                              "Discount": "discount", "Holiday/Promotion": "promo"})
    return raw[["date", "store", "product", "units", "stock", "discount", "promo"]]


def generate_synthetic_history(n_products: int = 40, days: int = 600, seed: int = 7) -> pd.DataFrame:
    """Demo data with the same shape as the Kaggle dataset (weekday, season and promo effects)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=days)
    dow_f = np.array([0.9, 0.85, 0.9, 1.0, 1.15, 1.3, 1.2])
    frames = []
    for p in range(n_products):
        base = rng.lognormal(1.0, 0.7)
        drift = np.exp(np.cumsum(rng.normal(0, 0.01, days)))
        start = rng.random(days) < 0.03
        promo = np.convolve(start.astype(int), np.ones(5, int))[:days] > 0
        disc = np.where(promo, rng.choice([10, 15, 20], days), rng.choice([0, 0, 0, 5], days))
        season = 1 + 0.25 * np.sin(2 * np.pi * (dates.dayofyear.to_numpy() - 60) / 365)
        lam = base * drift * dow_f[dates.dayofweek] * season * np.where(promo, 1.5, 1.0) * (1 + 0.01 * disc)
        units = rng.poisson(lam)
        stock = np.maximum(0, (lam * rng.uniform(5, 40, days)).round())
        frames.append(pd.DataFrame({"date": dates, "store": "S1", "product": f"P{p:03d}", "units": units,
                                    "stock": stock, "discount": disc, "promo": promo.astype(int)}))
    return pd.concat(frames, ignore_index=True)


# ---- training --------------------------------------------------------------
def train(raw: pd.DataFrame, save: bool = True, label: str = "custom data") -> dict:
    X, y, d = build_training_frame(raw)
    cutoff = d["date"].max() - pd.Timedelta(days=60)
    tr = d["date"] < cutoff - pd.Timedelta(days=7)   # 7-day gap so targets never overlap the test period
    te = d["date"] >= cutoff
    model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_depth=4, random_state=42)
    model.fit(X[tr], y[tr])

    actual = d.loc[te, "next7"].to_numpy()
    naive = 7 * d.loc[te, "avg30"].to_numpy()
    pred = np.clip(model.predict(X[te]), 0.2, 3.0) * naive
    wape = lambda p: float(np.abs(p - actual).sum() / max(actual.sum(), 1e-9))
    metrics = {"rows_train": int(tr.sum()), "rows_test": int(te.sum()),
               "wape_model": round(wape(pred), 4), "wape_naive": round(wape(naive), 4),
               "mae_model": round(float(np.abs(pred - actual).mean()), 3),
               "mae_naive": round(float(np.abs(naive - actual).mean()), 3)}
    bundle = {"model": model, "features": FEATURES, "metrics": metrics, "trained_on": label,
              "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "sklearn_version": sklearn.__version__,
              "target": "next7 / (7 * avg30)"}
    if save:
        joblib.dump(bundle, MODEL_PATH)
    return bundle


_BUNDLE: dict | None = None


def get_bundle() -> dict:
    """Load model.joblib; if it is missing or unreadable, train a quick demo model."""
    global _BUNDLE
    if _BUNDLE is None:
        try:
            b = joblib.load(MODEL_PATH)
            assert b["features"] == FEATURES
            _BUNDLE = b
        except Exception as e:  # noqa: BLE001
            print(f"[StockPulse] No usable model.joblib ({e!r}). Training a quick demo model...")
            _BUNDLE = train(generate_synthetic_history(), label="synthetic demo data")
    return _BUNDLE


def predict_7d(feat: pd.DataFrame) -> np.ndarray:
    """feat needs: avg7, avg30, stock, discount, promo, dow, month. Returns units for the next 7 days."""
    mult = np.clip(get_bundle()["model"].predict(make_features(feat)), 0.2, 3.0)
    return mult * 7.0 * feat["avg30"].to_numpy()


# ---- reorder rules -----------------------------------------------------------
def classify(pred7: float, stock: int, lead: int, pending_qty: int = 0, eta_days: int | None = None):
    """Returns (days_left, status, action, reorder_qty)."""
    daily = pred7 / 7.0
    days_left = min(stock / daily, 999.0) if daily > 0.01 else 999.0

    if pending_qty > 0 and eta_days is not None and days_left >= eta_days:
        return days_left, "Ordered", f"{pending_qty} units due in {max(eta_days, 0)}d", 0
    if days_left < lead:
        status, action = "Critical", "Reorder now"
    elif days_left < lead + WATCH_BUFFER_DAYS:
        status, action = "Watch", "Reorder soon"
    elif days_left >= SLOW_COVER_DAYS and stock >= SLOW_MIN_STOCK:
        status, action = "Overstock", "Slow mover, hold orders"
    else:
        status, action = "Healthy", "OK"

    qty = 0
    if status in ("Critical", "Watch"):
        target = daily * (lead + REVIEW_DAYS) * SAFETY
        qty = max(1, math.ceil(target - stock - pending_qty))
    return days_left, status, action, qty


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the StockPulse model and save model.joblib")
    ap.add_argument("--kaggle", help="path to retail_store_inventory.csv")
    ap.add_argument("--synthetic", action="store_true", help="train on generated demo data")
    a = ap.parse_args()
    if a.kaggle:
        b = train(load_kaggle_csv(a.kaggle), label="Kaggle Retail Store Inventory")
    else:
        b = train(generate_synthetic_history(), label="synthetic demo data")
    print("Saved", MODEL_PATH, b["metrics"])
