import csv
from dataclasses import dataclass
@dataclass(frozen=True)
class ReviewExample:
    text:str
    sentiment:str
def load_reviews(path):
    with open(path,encoding='utf-8',newline='') as f: return [ReviewExample(**r) for r in csv.DictReader(f)]
def stratified_split(examples,test_per_class=3):
    train=[]; test=[]
    for k in sorted({e.sentiment for e in examples}):
        g=[e for e in examples if e.sentiment==k]; test+=g[:test_per_class]; train+=g[test_per_class:]
    return train,test
