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

def assess(model,rows):
    y=[r.sentiment for r in rows]; p=[model.predict(r.text)[0] for r in rows]
    return {'size':len(rows),'correct':sum(a==b for a,b in zip(y,p)),**evaluate(y,p),'predictions':[{'text':r.text,'true':r.sentiment,'predicted':k} for r,k in zip(rows,p)]}

def main():
    rows=load_reviews(settings.data_path); train,test=stratified_split(rows)
    data_dir=settings.data_path.parent
    extra=load_reviews(data_dir/'augmentation.csv'); scenarios=load_reviews(data_dir/'scenario_test.csv'); smoke=load_reviews(data_dir/'final_smoke_test.csv')
    combined=train+extra
    def fit(rows,version): return NaiveBayesSentimentModel.fit([r.text for r in rows],[r.sentiment for r in rows],version=version)
    old=fit(train,1); augmented=fit(combined,1); model=fit(combined,2)
    sets={'original':test,'development_scenarios':scenarios,'additional_smoke':smoke}
    report={'dataset':{'original_train_size':len(train),'added_synthetic_train_size':len(extra),'train_size':len(combined),'original_test_size':len(test)},'limitations':'All data are small and synthetic. Original and development tests were consulted during iteration; smoke set is a new authored check, not an external benchmark. Confidence is uncalibrated.', 'comparison':{name:{k:assess(m,rs) for k,rs in sets.items()} for name,m in [('v1',old),('augmented_nb',augmented),('v2_hybrid',model)]},'gratitude':{name:dict(zip(['sentiment','confidence','probabilities'],m.predict('Спасибо!'))) for name,m in [('v1',old),('augmented_nb',augmented),('v2_hybrid',model)]}}
    report['final_model']={'name':'hybrid_naive_bayes_lexical_cues',**report['comparison']['v2_hybrid']['original']}
    model.save(settings.model_path); settings.metrics_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
