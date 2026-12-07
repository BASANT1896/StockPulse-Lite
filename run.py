"""Run locally in PyCharm or in production (Render) via PORT."""

import os
import uvicorn

if __name__ == "__main__":
  port = int(os.environ.get("PORT", 8000))
  is_dev = os.environ.get("RENDER") is None and os.environ.get("ENV") != "production"
  uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=is_dev)
