from collections import Counter
from .model import detect_topic
def analyze_one(model,text):
    k,c,p=model.predict(text); return dict(text=text,sentiment=k,confidence=round(c,4),probabilities={k:round(v,4) for k,v in p.items()},topic=detect_topic(text))
def summarize(results):
    n=len(results) or 1; counts=Counter(x['sentiment'] for x in results); neg=[x for x in results if x['sentiment']=='negative']
    return dict(sentiment_distribution=dict(counts),sentiment_share={k:round(v/n,4) for k,v in counts.items()},topic_distribution=dict(Counter(x['topic'] for x in results)),negative_by_topic=dict(Counter(x['topic'] for x in neg)),average_confidence=round(sum(x['confidence'] for x in results)/n,4),flagged_for_support=[x['text'] for x in neg])
def analyze_batch(model,texts):
    results=[analyze_one(model,t) for t in texts]; return dict(count=len(results),results=results,summary=summarize(results))
