from prometheus_client import Histogram, Counter

INFERENCE_LATENCY = Histogram(
    "finbert_inference_duration_seconds",
    "FinBERT inference latency in seconds",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)

REQUEST_COUNT = Counter(
    "finbert_requests_total",
    "Total number of requests processed",
    ["endpoint", "status"],
)

HEADLINES_PROCESSED = Counter(
    "finbert_headlines_total",
    "Total number of headlines analyzed",
)
