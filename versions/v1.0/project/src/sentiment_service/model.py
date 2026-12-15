"""Local reproduction of the published CK_II model (MIT), with equivalent scoring."""
import json, math, re
from collections import Counter
from pathlib import Path
TOKEN_RE = re.compile(r'[a-zа-яё0-9]+', re.I)
TOPICS = dict(delivery='доставка доставили курьер приехал опоздала задержалась упаковка', quality='качество товар поврежденным рабочий соответствует низкое', price='цена деньги завышена ниже стоимость', service='сервис поддержка менеджер отвечает помог грубо')
def tokenize(text):
    words=TOKEN_RE.findall(text.lower()); s=' '.join(words)
    return words+[s[i:i+n] for n in (3,4) for i in range(len(s)-n+1)]
def detect_topic(text):
    tokens=set(tokenize(text)); scores={k:len(tokens & set(v.split())) for k,v in TOPICS.items()}
    k=max(scores,key=scores.get); return k if scores[k] else 'other'
class NaiveBayesSentimentModel:
    def __init__(self, labels,class_log_prior,token_log_prob,unknown_log_prob,vocabulary):
        self.labels=labels; self.class_log_prior=class_log_prior; self.token_log_prob=token_log_prob; self.unknown_log_prob=unknown_log_prob; self.vocabulary=vocabulary
    @classmethod
    def fit(cls,texts,labels):
        counts=Counter(labels); classes=sorted(counts); buckets={k:Counter() for k in classes}
        for t,k in zip(texts,labels): buckets[k].update(tokenize(t))
        vocab=sorted(set().union(*(set(b) for b in buckets.values())))
        den={k:sum(buckets[k].values())+len(vocab) for k in classes}
        return cls(classes,{k:math.log(counts[k]/len(labels)) for k in classes},{k:{t:math.log((buckets[k][t]+1)/den[k]) for t in vocab} for k in classes},{k:math.log(1/den[k]) for k in classes},vocab)
    def predict_proba(self,text):
        tokens=tokenize(text); scores={k:self.class_log_prior[k]+sum(self.token_log_prob[k].get(t,self.unknown_log_prob[k]) for t in tokens) for k in self.labels}
        m=max(scores.values()); e={k:math.exp(v-m) for k,v in scores.items()}; z=sum(e.values()); return {k:v/z for k,v in e.items()}
    def predict(self,text):
        p=self.predict_proba(text); k=max(p,key=p.get); return k,p[k],p
    def explain(self,text,top_k=5):
        k,_,_=self.predict(text); others=[x for x in self.labels if x!=k]
        results=[{'token':w,'weight':round(self.token_log_prob[k][w]-sum(self.token_log_prob[x][w] for x in others)/len(others),4)} for w in dict.fromkeys(TOKEN_RE.findall(text.lower())) if w in self.token_log_prob[k]]
        return sorted(results,key=lambda x:x['weight'],reverse=True)[:top_k]
    def save(self,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(vars(self),ensure_ascii=False,indent=2),encoding='utf-8')
    @classmethod
    def load(cls,path): return cls(**json.loads(Path(path).read_text(encoding='utf-8')))
