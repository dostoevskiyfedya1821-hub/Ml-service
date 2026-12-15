import json
from collections import Counter
from .config import settings
from .data import load_reviews,stratified_split
from .model import NaiveBayesSentimentModel
def evaluate(truth,preds):
    per={}
    for k in sorted(set(truth)|set(preds)):
        tp=sum(a==b==k for a,b in zip(truth,preds)); p=tp/max(1,preds.count(k)); r=tp/max(1,truth.count(k)); per[k]={'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0}
    return {'accuracy':sum(a==b for a,b in zip(truth,preds))/len(truth),'macro_f1':sum(x['f1'] for x in per.values())/len(per),'per_label':per}
def main():
    rows=load_reviews(settings.data_path); train,test=stratified_split(rows); y=[x.sentiment for x in test]; majority=Counter(x.sentiment for x in train).most_common(1)[0][0]; m=NaiveBayesSentimentModel.fit([x.text for x in train],[x.sentiment for x in train]); p=[m.predict(x.text)[0] for x in test]
    report={'dataset':{'train_size':len(train),'test_size':len(test),'labels':dict(Counter(x.sentiment for x in rows))},'baseline':{'name':'majority_class','majority_label':majority,**evaluate(y,[majority]*len(y))},'final_model':{'name':'multinomial_naive_bayes_bow_char_ngrams',**evaluate(y,p),'predictions':[{'text':x.text,'true':x.sentiment,'predicted':k} for x,k in zip(test,p)]}}
    m.save(settings.model_path); settings.metrics_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
