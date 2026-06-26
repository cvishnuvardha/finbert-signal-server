# finbert-signal-server

Financial news sentiment inference server using [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) — a BERT model fine-tuned on financial communication (earnings calls, analyst reports, financial news).

Accepts individual headlines or batches and returns per-headline sentiment scores plus an aggregated market signal (BULLISH / BEARISH / NEUTRAL). Built with FastAPI async serving and Prometheus instrumentation.

## Why FinBERT

FinBERT is one of the primary NLP tools used by quant researchers to extract sentiment signals from unstructured financial text. News sentiment is a recognised input to market data pipelines — price-moving events (earnings beats, central bank statements, geopolitical developments) appear first as text before they appear in the order book. This server demonstrates how such a signal can be served at low latency with production-grade instrumentation.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness check |
| `POST` | `/analyze` | Single headline → sentiment + confidence |
| `POST` | `/batch` | List of headlines → per-headline results + aggregated signal |
| `GET` | `/metrics` | Prometheus metrics (latency histograms, request counters) |

## Quick start

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Analyze a single headline

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "Fed signals rate cuts as inflation eases"}'
```

```json
{
  "sentiment": "positive",
  "confidence": 0.9312,
  "scores": {
    "positive": 0.9312,
    "negative": 0.0421,
    "neutral": 0.0267
  }
}
```

### Batch + aggregated signal

```bash
curl -X POST http://localhost:8000/batch \
  -H "Content-Type: application/json" \
  -d @examples/sample_headlines.json
```

```json
{
  "results": [...],
  "aggregate": {
    "signal": "BULLISH",
    "positive_pct": 71.4,
    "negative_pct": 14.3,
    "neutral_pct": 14.3,
    "n_headlines": 7
  }
}
```

### Prometheus metrics

```bash
curl http://localhost:8000/metrics
# finbert_inference_duration_seconds — P50/P95/P99 latency
# finbert_requests_total — request counts by endpoint + status
# finbert_headlines_total — cumulative headlines processed
```

## Docker

```bash
docker build -t finbert-signal-server .
docker run -p 8000:8000 finbert-signal-server
```

## Stack

- **Model**: ProsusAI/finbert (HuggingFace Transformers)
- **Serving**: FastAPI + Uvicorn (async)
- **Observability**: Prometheus client (latency histograms, counters)
- **Containerisation**: Docker

## Model output labels

| Label | Meaning |
|-------|---------|
| `positive` | Financially positive sentiment (earnings beat, rate cuts, upgrades) |
| `negative` | Financially negative sentiment (losses, downgrades, macro risk) |
| `neutral` | Factual / no clear directional signal |
