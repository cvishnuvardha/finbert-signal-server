import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from prometheus_client import make_asgi_app
from pydantic import BaseModel, Field

from .metrics import HEADLINES_PROCESSED, INFERENCE_LATENCY, REQUEST_COUNT
from .model import FinBERTAnalyzer

analyzer: FinBERTAnalyzer


@asynccontextmanager
async def lifespan(app: FastAPI):
    global analyzer
    analyzer = FinBERTAnalyzer()
    yield


app = FastAPI(
    title="FinBERT Signal Server",
    description=(
        "Financial news sentiment inference using ProsusAI/finbert. "
        "Accepts individual headlines or batches and returns sentiment scores "
        "plus an aggregated market signal (BULLISH / BEARISH / NEUTRAL)."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


class HeadlineRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=512, example="Fed signals rate cuts as inflation eases")


class BatchRequest(BaseModel):
    headlines: list[str] = Field(..., min_length=1, max_length=50)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(req: HeadlineRequest):
    start = time.perf_counter()
    try:
        result = analyzer.analyze([req.text])[0]
        REQUEST_COUNT.labels(endpoint="analyze", status="ok").inc()
        HEADLINES_PROCESSED.inc()
        return result
    except Exception as exc:
        REQUEST_COUNT.labels(endpoint="analyze", status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        INFERENCE_LATENCY.observe(time.perf_counter() - start)


@app.post("/batch")
async def batch_analyze(req: BatchRequest):
    start = time.perf_counter()
    try:
        results = analyzer.analyze(req.headlines)
        signal = analyzer.aggregate_signal(results)
        REQUEST_COUNT.labels(endpoint="batch", status="ok").inc()
        HEADLINES_PROCESSED.inc(len(req.headlines))
        return {"results": results, "aggregate": signal}
    except Exception as exc:
        REQUEST_COUNT.labels(endpoint="batch", status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        INFERENCE_LATENCY.observe(time.perf_counter() - start)
