"""SQLite setup, inventory operations, forecast refresh and dashboard queries."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from . import ml_model as ml

DATA_DIR = ml.ROOT / "data"
DB_PATH = DATA_DIR / "stockpulse.db"
SAMPLE_CSV = DATA_DIR / "sample_inventory.csv"
DOW_FACTOR = [0.9, 0.85, 0.9, 1.0, 1.15, 1.3, 1.2]   # Mon..Sun demo demand pattern
HISTORY_DAYS = 90
SEVERITY = {"Critical": 0, "Watch": 1, "Ordered": 2, "Healthy": 3, "Overstock": 4}

SCHEMA = """
CREATE TABLE IF NOT EXISTS inventory(
  sku TEXT PRIMARY KEY, item_name TEXT, category TEXT, size TEXT, color TEXT,
  current_stock INTEGER DEFAULT 0, price REAL DEFAULT 0, base_daily REAL DEFAULT 0,
  lead_time_days INTEGER DEFAULT 7, discount REAL DEFAULT 0, promo INTEGER DEFAULT 0,
  tracked_since TEXT, pending_qty INTEGER DEFAULT 0, pending_eta TEXT,
  avg7 REAL DEFAULT 0, avg30 REAL DEFAULT 0, predicted_7d REAL DEFAULT 0, days_left REAL DEFAULT 999,
  status TEXT DEFAULT 'Healthy', action TEXT DEFAULT 'OK', reorder_qty INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, day TEXT, sku TEXT, type TEXT, qty INTEGER, stock_after INTEGER, note TEXT);
CREATE INDEX IF NOT EXISTS ix_events_day ON events(day);
CREATE INDEX IF NOT EXISTS ix_events_sku ON events(sku);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
"""


@contextmanager
def get_conn():
    DATA_DIR.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)
        if not conn.execute("SELECT 1 FROM settings WHERE key='current_day'").fetchone():
            set_day(conn, date.today())
        if conn.execute("SELECT COUNT(*) FROM inventory").fetchone()[0] == 0 and SAMPLE_CSV.exists():
            load_sample(conn)


def get_day(conn) -> date:
    r = conn.execute("SELECT value FROM settings WHERE key='current_day'").fetchone()
    return date.fromisoformat(r["value"]) if r else date.today()


def set_day(conn, d: date) -> None:
    conn.execute("INSERT OR REPLACE INTO settings(key, value) VALUES('current_day', ?)", (d.isoformat(),))


def log_event(conn, day, sku, typ, qty, stock_after, note="") -> None:
    conn.execute("INSERT INTO events(day, sku, type, qty, stock_after, note) VALUES(?,?,?,?,?,?)",
                 (day, sku, typ, int(qty), None if stock_after is None else int(stock_after), note))


# ---- CSV import ------------------------------------------------------------
ALIASES = {
    "sku": ["sku", "sku_id", "product_id", "item_code", "code"],
    "item_name": ["item_name", "item", "name", "product", "product_name"],
    "category": ["category", "type"],
    "size": ["size"],
    "color": ["color", "colour"],
    "current_stock": ["current_stock", "stock", "inventory_level", "quantity", "qty", "on_hand"],
    "price": ["price", "unit_price", "mrp"],
    "avg_daily_sales": ["avg_daily_sales", "avg_sales", "daily_sales", "avg_daily_units", "units_sold_per_day"],
    "lead_time_days": ["lead_time_days", "lead_time", "leadtime"],
    "discount": ["discount", "discount_pct"],
    "promo": ["promo", "promotion", "holiday_promotion"],
}
REQUIRED = ["sku", "current_stock", "avg_daily_sales"]


def normalize_csv(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_").replace("/", "_") for c in df.columns]
    out = pd.DataFrame(index=df.index)
    for target, names in ALIASES.items():
        for n in names:
            if n in df.columns:
                out[target] = df[n]
                break
    missing = [c for c in REQUIRED if c not in out.columns]
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(missing)}. "
                         f"Columns found: {', '.join(df.columns)}.")
    out["sku"] = out["sku"].astype(str).str.strip()
    out = out[~out["sku"].isin(["", "nan", "None"])].copy()

    def num(col, default):
        s = out[col] if col in out.columns else pd.Series(default, index=out.index)
        return pd.to_numeric(s, errors="coerce").fillna(default)

    def txt(col, default):
        s = out[col] if col in out.columns else pd.Series(default, index=out.index)
        return s.fillna(default).astype(str).str.strip()

    out["current_stock"] = num("current_stock", 0).clip(lower=0).round().astype(int)
    out["avg_daily_sales"] = num("avg_daily_sales", 0.0).clip(lower=0).astype(float)
    out["price"] = num("price", 0.0).clip(lower=0).astype(float)
    out["lead_time_days"] = num("lead_time_days", 7).clip(1, 90).round().astype(int)
    out["discount"] = num("discount", 0.0).clip(0, 80).astype(float)
    out["promo"] = (num("promo", 0) > 0).astype(int)
    out["item_name"] = txt("item_name", "")
    out.loc[out["item_name"] == "", "item_name"] = out["sku"]
    out["category"] = txt("category", "Clothing")
    out["size"] = txt("size", "")
    out["color"] = txt("color", "")
    out = out.drop_duplicates("sku", keep="last")
    if out.empty:
        raise ValueError("The CSV has no usable rows.")
    return out.reset_index(drop=True)


def upsert_inventory(conn, df: pd.DataFrame, tracked_since: str | None = None):
    day = get_day(conn).isoformat()
    existing = {r["sku"]: r["current_stock"] for r in conn.execute("SELECT sku, current_stock FROM inventory")}
    added = updated = 0
    for r in df.to_dict("records"):
        vals = (str(r["item_name"]), str(r["category"]), str(r["size"]), str(r["color"]), int(r["current_stock"]),
                float(r["price"]), float(r["avg_daily_sales"]), int(r["lead_time_days"]),
                float(r["discount"]), int(r["promo"]))
        sku = str(r["sku"])
        if sku in existing:
            conn.execute("UPDATE inventory SET item_name=?, category=?, size=?, color=?, current_stock=?, price=?, "
                         "base_daily=?, lead_time_days=?, discount=?, promo=? WHERE sku=?", vals + (sku,))
            delta = int(r["current_stock"]) - existing[sku]
            if delta:
                log_event(conn, day, sku, "ADJUST", delta, r["current_stock"], "CSV upload")
            updated += 1
        else:
            conn.execute("INSERT INTO inventory(item_name, category, size, color, current_stock, price, base_daily, "
                         "lead_time_days, discount, promo, sku, tracked_since) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                         vals + (sku, tracked_since or day))
            log_event(conn, day, sku, "ADJUST", r["current_stock"], r["current_stock"], "CSV upload: new SKU")
            added += 1
    return added, updated


def reset_all(conn) -> None:
    conn.execute("DELETE FROM inventory")
    conn.execute("DELETE FROM events")


# ---- forecast refresh ------------------------------------------------------------
def refresh_predictions(conn) -> None:
    """Recompute rolling averages, ML forecast, days left, status and reorder qty for every SKU."""
    d0 = get_day(conn)
    inv = pd.read_sql("SELECT * FROM inventory", conn)
    if inv.empty:
        return
    sales = pd.read_sql("SELECT sku, day, SUM(qty) AS q FROM events WHERE type='SALE' AND day>=? AND day<? "
                        "GROUP BY sku, day", conn, params=((d0 - timedelta(days=30)).isoformat(), d0.isoformat()))
    since = pd.to_datetime(inv["tracked_since"]).dt.date

    def window_avg(n: int) -> pd.Series:
        # completed days only; days before we started tracking a SKU use the CSV's avg_daily_sales
        ws = d0 - timedelta(days=n)
        sold = sales[sales["day"] >= ws.isoformat()].groupby("sku")["q"].sum()
        total = inv["sku"].map(sold).fillna(0.0)
        before = since.map(lambda t: min(max((t - ws).days, 0), n))
        return (inv["base_daily"] * before + total) / n

    feat = pd.DataFrame({"avg7": window_avg(7), "avg30": window_avg(30), "stock": inv["current_stock"],
                         "discount": inv["discount"], "promo": inv["promo"], "dow": d0.weekday(), "month": d0.month})
    pred = ml.predict_7d(feat)

    rows = []
    for i, r in inv.iterrows():
        eta_days = None
        eta = r["pending_eta"]
        if r["pending_qty"] > 0 and isinstance(eta, str):
            eta_days = (date.fromisoformat(eta) - d0).days
        dl, status, action, qty = ml.classify(float(pred[i]), int(r["current_stock"]), int(r["lead_time_days"]),
                                              int(r["pending_qty"]), eta_days)
        rows.append((float(feat.at[i, "avg7"]), float(feat.at[i, "avg30"]), round(float(pred[i]), 2),
                     round(float(dl), 2), status, action, int(qty), r["sku"]))
    conn.executemany("UPDATE inventory SET avg7=?, avg30=?, predicted_7d=?, days_left=?, status=?, action=?, "
                     "reorder_qty=? WHERE sku=?", rows)


# ---- vendor actions -------------------------------------------------------------
def _row(conn, sku: str):
    r = conn.execute("SELECT * FROM inventory WHERE sku=?", (sku,)).fetchone()
    if not r:
        raise ValueError(f"Unknown SKU: {sku}")
    return r


def record_sale(conn, sku: str, qty: int) -> str:
    r = _row(conn, sku)
    if qty < 1:
        raise ValueError("Quantity must be at least 1.")
    if qty > r["current_stock"]:
        raise ValueError(f"Only {r['current_stock']} units of {sku} in stock.")
    new = r["current_stock"] - qty
    conn.execute("UPDATE inventory SET current_stock=? WHERE sku=?", (new, sku))
    log_event(conn, get_day(conn).isoformat(), sku, "SALE", qty, new, "manual")
    refresh_predictions(conn)
    st = _row(conn, sku)
    return f"Sold {qty} x {sku}. Stock is now {new} and status is {st['status']}."


def record_restock(conn, sku: str, qty: int) -> str:
    r = _row(conn, sku)
    if qty < 1:
        raise ValueError("Quantity must be at least 1.")
    new = r["current_stock"] + qty
    conn.execute("UPDATE inventory SET current_stock=? WHERE sku=?", (new, sku))
    log_event(conn, get_day(conn).isoformat(), sku, "RESTOCK", qty, new, "manual")
    refresh_predictions(conn)
    return f"Added {qty} units to {sku}. Stock is now {new}."


def mark_reordered(conn, sku: str) -> str:
    r = _row(conn, sku)
    if r["pending_qty"] > 0:
        raise ValueError(f"{sku} already has an order on the way.")
    if r["reorder_qty"] <= 0:
        raise ValueError(f"{sku} does not need a reorder right now.")
    day = get_day(conn)
    eta = day + timedelta(days=int(r["lead_time_days"]))
    conn.execute("UPDATE inventory SET pending_qty=?, pending_eta=? WHERE sku=?", (r["reorder_qty"], eta.isoformat(), sku))
    log_event(conn, day.isoformat(), sku, "REORDER", r["reorder_qty"], r["current_stock"], f"due {eta.isoformat()}")
    refresh_predictions(conn)
    return f"Marked {sku} as reordered: {r['reorder_qty']} units due {eta:%d %b}."


def _receive(conn, sku: str, day: str) -> int:
    r = _row(conn, sku)
    q = int(r["pending_qty"])
    new = r["current_stock"] + q
    conn.execute("UPDATE inventory SET current_stock=?, pending_qty=0, pending_eta=NULL WHERE sku=?", (new, sku))
    log_event(conn, day, sku, "RESTOCK", q, new, "order received")
    return q


def receive_pending(conn, sku: str) -> str:
    r = _row(conn, sku)
    if r["pending_qty"] <= 0:
        raise ValueError(f"{sku} has no order on the way.")
    q = _receive(conn, sku, get_day(conn).isoformat())
    refresh_predictions(conn)
    return f"Received {q} units of {sku}."


def next_day(conn) -> str:
    """Demo helper: simulate end-of-day sales, move the calendar forward, deliver due orders."""
    d = get_day(conn)
    rng = np.random.default_rng()
    total = 0
    for r in conn.execute("SELECT sku, base_daily, promo, current_stock FROM inventory").fetchall():
        lam = r["base_daily"] * DOW_FACTOR[d.weekday()] * (1.5 if r["promo"] else 1.0)
        q = min(int(rng.poisson(lam)), r["current_stock"])
        if q > 0:
            conn.execute("UPDATE inventory SET current_stock=current_stock-? WHERE sku=?", (q, r["sku"]))
            log_event(conn, d.isoformat(), r["sku"], "SALE", q, r["current_stock"] - q, "auto")
            total += q
    d2 = d + timedelta(days=1)
    set_day(conn, d2)
    arrived = 0
    for r in conn.execute("SELECT sku, pending_eta FROM inventory WHERE pending_qty>0").fetchall():
        if r["pending_eta"] and r["pending_eta"] <= d2.isoformat():
            _receive(conn, r["sku"], d2.isoformat())
            arrived += 1
    refresh_predictions(conn)
    return f"Now {d2:%a %d %b}. {total} units sold yesterday, {arrived} order(s) arrived."


def load_sample(conn) -> str:
    """Reset to the sample inventory with 90 days of demo sales/restock history."""
    reset_all(conn)
    today = date.today()
    set_day(conn, today)
    start = today - timedelta(days=HISTORY_DAYS)
    upsert_inventory(conn, normalize_csv(pd.read_csv(SAMPLE_CSV)), tracked_since=start.isoformat())
    conn.execute("DELETE FROM events")   # drop the 'new SKU' adjust rows, history is seeded below
    rng = np.random.default_rng(11)
    skus = conn.execute("SELECT sku, base_daily FROM inventory").fetchall()
    rows = []
    for k in range(HISTORY_DAYS):
        day = start + timedelta(days=k)
        for s in skus:
            q = int(rng.poisson(s["base_daily"] * DOW_FACTOR[day.weekday()]))
            if q:
                rows.append((day.isoformat(), s["sku"], "SALE", q, None, "history"))
        if k % 12 == 5:                                   # a supplier delivery roughly every 12 days
            for s in skus:
                if rng.random() < 0.35:
                    rows.append((day.isoformat(), s["sku"], "RESTOCK", int(np.ceil(s["base_daily"] * 18)), None, "history"))
    conn.executemany("INSERT INTO events(day, sku, type, qty, stock_after, note) VALUES(?,?,?,?,?,?)", rows)
    refresh_predictions(conn)
    return "Loaded the sample inventory with 90 days of demo history."


# ---- dashboard queries -----------------------------------------------------------
def dashboard_data(conn) -> dict:
    items = [dict(r) for r in conn.execute("SELECT * FROM inventory")]
    items.sort(key=lambda i: (SEVERITY.get(i["status"], 9), i["days_left"]))
    of = lambda s: [i for i in items if i["status"] == s]
    over = of("Overstock")
    kpis = {"total": len(items), "critical": len(of("Critical")), "watch": len(of("Watch")), "slow": len(over),
            "weekly": int(round(sum(i["predicted_7d"] for i in items))),
            "stock_units": sum(i["current_stock"] for i in items),
            "stock_value": sum(i["current_stock"] * i["price"] for i in items),
            "slow_capital": sum(i["current_stock"] * i["price"] for i in over),
            "ordered": len(of("Ordered"))}
    queue = [i for i in items if i["status"] in ("Critical", "Watch")]
    slow = sorted(over, key=lambda i: -i["current_stock"] * i["price"])
    return {"items": items, "kpis": kpis, "queue": queue, "ordered": of("Ordered"), "slow": slow}


def sales_series(conn, view: str):
    """Units sold and units received per day (last 30 days) or per month (last 6 months)."""
    d = get_day(conn)
    if view == "monthly":
        keys, y, m = [], d.year, d.month
        for _ in range(6):
            keys.append(f"{y}-{m:02d}")
            m -= 1
            if m == 0:
                m, y = 12, y - 1
        keys.reverse()
        labels = [datetime.strptime(k, "%Y-%m").strftime("%b %y") for k in keys]
        rows = conn.execute("SELECT substr(day,1,7) AS k, type, SUM(qty) AS q FROM events "
                            "WHERE type IN ('SALE','RESTOCK') AND substr(day,1,7)>=? GROUP BY k, type", (keys[0],)).fetchall()
    else:
        days = [d - timedelta(days=i) for i in range(29, -1, -1)]
        keys = [x.isoformat() for x in days]
        labels = [x.strftime("%d %b") for x in days]
        rows = conn.execute("SELECT day AS k, type, SUM(qty) AS q FROM events "
                            "WHERE type IN ('SALE','RESTOCK') AND day>=? GROUP BY k, type", (keys[0],)).fetchall()
    sold = {k: 0 for k in keys}
    recv = {k: 0 for k in keys}
    for r in rows:
        if r["k"] in sold:
            (sold if r["type"] == "SALE" else recv)[r["k"]] = int(r["q"])
    return labels, [sold[k] for k in keys], [recv[k] for k in keys]


def top_movers(conn, limit: int = 5):
    since = (get_day(conn) - timedelta(days=30)).isoformat()
    rows = conn.execute("SELECT i.sku, i.item_name, i.size, i.color, i.current_stock, i.days_left, i.status, "
                        "COALESCE(SUM(e.qty),0) AS sold FROM inventory i "
                        "LEFT JOIN events e ON e.sku=i.sku AND e.type='SALE' AND e.day>? "
                        "GROUP BY i.sku ORDER BY sold DESC LIMIT ?", (since, limit)).fetchall()
    return [dict(r) for r in rows]


def recent_events(conn, limit: int = 10):
    rows = conn.execute("SELECT e.*, i.item_name, i.size, i.color FROM events e LEFT JOIN inventory i ON i.sku=e.sku "
                        "ORDER BY e.id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]
