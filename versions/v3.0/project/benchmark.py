"""Evaluate the saved Python model on the fixed 350-scenario benchmark."""
import csv, json
from pathlib import Path
from sentiment_service.data import ReviewExample
from sentiment_service.model import NaiveBayesSentimentModel
from sentiment_service.train import assess

root = Path(__file__).resolve().parent
with (root / "data/benchmark_350.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = [ReviewExample(**r) for r in csv.DictReader(f)]
model = NaiveBayesSentimentModel.load(root / "artifacts/sentiment_model.json")
report = assess(model, rows)
print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, ensure_ascii=False, indent=2))
