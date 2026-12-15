from pathlib import Path
import sys, json
p=Path(__file__).parent
sys.path.insert(0,str(p/'src'))
from sentiment_service.model import NaiveBayesSentimentModel
from sentiment_service.data import load_reviews
from sentiment_service.train import assess
rows=load_reviews(p/'data/training_10000.csv')
m=NaiveBayesSentimentModel.fit([r.text for r in rows],[r.sentiment for r in rows],version=2)
m.save(p/'artifacts/sentiment_model.json')
print(json.dumps(assess(m,load_reviews(p/'data/benchmark_350.csv')),ensure_ascii=False,indent=2))
