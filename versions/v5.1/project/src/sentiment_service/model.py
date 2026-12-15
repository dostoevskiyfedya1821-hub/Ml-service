"""Local CK_II reproduction (MIT): original Naive Bayes and revised hybrid model."""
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
# High-specificity Russian sentiment cues. Mixed cues are left to the ML model.
POS_CUE = re.compile(r'\b(?:спасибо|благодар\w*|отлич\w*|прекрас\w*|великолеп\w*|замечатель\w*|супер|восторг\w*|приятн\w*|удобн\w*|порад\w*|понрав\w*|довол\w*|превосход\w*|идеаль\w*|рекоменд\w*|выгод\w*|любез\w*)\b')
NEG_CUE = re.compile(r'\b(?:ужас\w*|кошмар\w*|отврат\w*|плох\w*|неприят\w*|недовол\w*|разочар\w*|брак\w*|сломан\w*|поврежд\w*|игнорир\w*|груб\w*|хам\w*|бесполез\w*|испорч\w*|завыш\w*|жале\w*|потерял\w*|отказал\w*)\b')
NEG_PHRASE = re.compile(r'\bне\s+(?:(?:очень|особо|совсем)\s+)?(?:совет\w*|рекоменд\w*|понрав\w*|довол\w*|приш[её]л\w*|достав\w*|получ\w*)\b')
POS_PHRASE = re.compile(r'\b(?:раньше\s+(?:срока|обещанного)|без\s+(?:нареканий|повреждений)|буду\s+(?:покупать|заказывать|пользоваться)|ни\s+одной\s+претензии)\b')
def sentiment_cues(text):
    t=text.lower()
    neg=NEG_PHRASE.findall(t)+NEG_CUE.findall(POS_PHRASE.sub(' ',t))
    pos=POS_CUE.findall(NEG_PHRASE.sub(' ',t))+POS_PHRASE.findall(t)
    # Gratitude alone does not outweigh explicit negative feedback.
    if neg:
        pos=[cue for cue in pos if not re.fullmatch(r'(?:спасибо|благодар\w*)',cue)]
    return list(dict.fromkeys(pos)),list(dict.fromkeys(neg))

class NaiveBayesSentimentModel:
    def __init__(self, labels,class_log_prior,token_log_prob,unknown_log_prob,vocabulary,version=1):
        self.version=version; self.labels=labels; self.class_log_prior=class_log_prior; self.token_log_prob=token_log_prob; self.unknown_log_prob=unknown_log_prob; self.vocabulary=vocabulary
    @classmethod
    def fit(cls,texts,labels,version=1):
        counts=Counter(labels); classes=sorted(counts); buckets={k:Counter() for k in classes}
        for t,k in zip(texts,labels): buckets[k].update(tokenize(t))
        vocab=sorted(set().union(*(set(b) for b in buckets.values())))
        den={k:sum(buckets[k].values())+len(vocab) for k in classes}
        return cls(classes,{k:math.log(counts[k]/len(labels)) for k in classes},{k:{t:math.log((buckets[k][t]+1)/den[k]) for t in vocab} for k in classes},{k:math.log(1/den[k]) for k in classes},vocab,version=version)
    def predict_proba(self,text):
        tokens=tokenize(text); scores={k:self.class_log_prior[k]+sum(self.token_log_prob[k].get(t,self.unknown_log_prob[k]) for t in tokens) for k in self.labels}
        if self.version>=2:
            # Ignore out-of-vocabulary features, normalize for text length, then
            # add lexical evidence only when the cues agree. Scores are heuristic,
            # not calibrated estimates of correctness.
            tokens=[t for t in tokens if t in self.token_log_prob[self.labels[0]]]
            scores={k:self.class_log_prior[k]+5*sum(self.token_log_prob[k][t] for t in tokens)/max(1,len(tokens)) for k in self.labels}
            pos,neg=sentiment_cues(text)
            if pos and not neg: scores['positive']+=2
            if neg and not pos: scores['negative']+=2
        m=max(scores.values()); e={k:math.exp(v-m) for k,v in scores.items()}; z=sum(e.values()); return {k:v/z for k,v in e.items()}
    def predict(self,text):
        p=self.predict_proba(text); k=max(p,key=p.get); return k,p[k],p
    def explain(self,text,top_k=5):
        k,_,_=self.predict(text); others=[x for x in self.labels if x!=k]
        results=[{'token':w,'weight':round(self.token_log_prob[k][w]-sum(self.token_log_prob[x][w] for x in others)/len(others),4)} for w in dict.fromkeys(TOKEN_RE.findall(text.lower())) if w in self.token_log_prob[k]]
        if self.version>=2:
            for item in results: item['weight']=round(item['weight']*5/max(1,sum(t in self.token_log_prob[k] for t in tokenize(text))),4)
            pos,neg=sentiment_cues(text)
            active=pos if pos and not neg and k=='positive' else neg if neg and not pos and k=='negative' else []
            if active: results.append({'token':', '.join(active),'weight':2.0,'source':'lexical_cues'})
        return sorted(results,key=lambda x:x['weight'],reverse=True)[:top_k]
    def save(self,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(vars(self),ensure_ascii=False,indent=2),encoding='utf-8')
    @classmethod
    def load(cls,path): return cls(**json.loads(Path(path).read_text(encoding='utf-8')))
