"""StockPulse Lite: FastAPI routes + server-rendered HTML pages (Jinja2)."""
from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import database as db
from . import ml_model as ml
from .charts import grouped_bars

APP_DIR = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()      # creates the SQLite file and loads the sample data on first run
    ml.get_bundle()   # loads model.joblib (or trains a quick demo model if it is missing)
    yield


app = FastAPI(title="StockPulse Lite", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
templates = Jinja2Templates(directory=APP_DIR / "templates")
templates.env.filters["inr"] = lambda v: f"₹{float(v):,.0f}"


def back(msg: str, level: str = "ok") -> RedirectResponse:
    return RedirectResponse("/?" + urlencode({"msg": msg, "level": level}), status_code=303)


def run(fn, *args) -> RedirectResponse:
    """Run one vendor action in a DB transaction and redirect back with a message."""
    try:
        with db.get_conn() as conn:
            return back(fn(conn, *args))
    except ValueError as e:
        return back(str(e), "err")


@app.get("/", response_class=HTMLResponse)
def index(request: Request, view: str = "daily", msg: str = "", level: str = "ok"):
    view = "monthly" if view == "monthly" else "daily"
    with db.get_conn() as conn:
        data = db.dashboard_data(conn)
        day = db.get_day(conn)
        labels, sold, recv = db.sales_series(conn, view)
        movers = db.top_movers(conn)
        events = db.recent_events(conn)
    chart = grouped_bars(labels, [("Units sold", sold, "sold"), ("Units received", recv, "recv")])
    ctx = {**data, "day": day, "view": view, "chart": chart, "movers": movers, "events": events,
           "chart_sold": sum(sold), "chart_recv": sum(recv), "msg": msg[:300],
           "level": "err" if level == "err" else "ok", "model": ml.get_bundle()}
    return templates.TemplateResponse(request, "index.html", ctx)


MAX_CSV_BYTES = 25_000_000  # 25 MB


@app.post("/upload")
async def upload(file: UploadFile = File(...), replace: str = Form("")):
  if not (file.filename or "").lower().endswith(".csv"):
    return back("Please choose a .csv file.", "err")
  content = await file.read()
  if len(content) > MAX_CSV_BYTES:
    return back("That file is over 25 MB. Please upload a smaller CSV.", "err")
  try:
    df = db.normalize_csv(
        pd.read_csv(io.BytesIO(content), encoding_errors="replace")
    )
  except ValueError as e:
    return back(str(e), "err")
  except Exception:  # noqa: BLE001
    return back(
        "Could not read that file as a CSV. Check the delimiter and header row.",
        "err",
    )
  with db.get_conn() as conn:
    if replace:
      db.reset_all(conn)
    added, updated = db.upsert_inventory(conn, df)
    db.refresh_predictions(conn)
  return back(
      f"Imported {len(df)} rows ({added} new, {updated} updated). Forecasts are"
      " refreshed."
  )

@app.post("/simulate")
def simulate(sku: str = Form(...), action: str = Form("sale"), qty: int = Form(1)):
    return run(db.record_restock if action == "restock" else db.record_sale, sku, qty)


@app.post("/reorder/{sku}")
def reorder(sku: str):
    return run(db.mark_reordered, sku)


@app.post("/receive/{sku}")
def receive(sku: str):
    return run(db.receive_pending, sku)


@app.post("/next-day")
def next_day():
    return run(db.next_day)


@app.post("/load-sample")
def load_sample():
    with db.get_conn() as conn:
        db.load_sample(conn)
    return RedirectResponse("/", status_code=303)


@app.get("/sample.csv")
def sample_csv():
    return FileResponse(db.SAMPLE_CSV, media_type="text/csv", filename="sample_inventory.csv")


@app.get("/api/inventory")
def api_inventory():
    with db.get_conn() as conn:
        return JSONResponse(db.dashboard_data(conn)["items"])
