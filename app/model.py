from transformers import pipeline


class FinBERTAnalyzer:
    """
    Thin wrapper around ProsusAI/finbert for financial sentiment classification.
    Labels: positive | negative | neutral
    """

    def __init__(self) -> None:
        self._pipe = pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            return_all_scores=True,
        )

    def analyze(self, texts: list[str]) -> list[dict]:
        raw = self._pipe(texts)
        results = []
        for item in raw:
            scores = {s["label"]: round(s["score"], 4) for s in item}
            top_label = max(scores, key=scores.__getitem__)
            results.append(
                {
                    "sentiment": top_label,
                    "confidence": scores[top_label],
                    "scores": scores,
                }
            )
        return results

    def aggregate_signal(self, results: list[dict]) -> dict:
        n = len(results)
        counts = {"positive": 0, "negative": 0, "neutral": 0}
        for r in results:
            counts[r["sentiment"]] += 1

        pos_pct = counts["positive"] / n
        neg_pct = counts["negative"] / n

        if pos_pct >= 0.6:
            signal = "BULLISH"
        elif neg_pct >= 0.6:
            signal = "BEARISH"
        else:
            signal = "NEUTRAL"

        return {
            "signal": signal,
            "positive_pct": round(pos_pct * 100, 1),
            "negative_pct": round(neg_pct * 100, 1),
            "neutral_pct": round(counts["neutral"] / n * 100, 1),
            "n_headlines": n,
        }
