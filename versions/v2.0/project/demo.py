import json,sys,threading
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
sys.path.insert(0,str(Path(__file__).parent/'src'))
from sentiment_service.service import RequestHandler
server=ThreadingHTTPServer(('127.0.0.1',0),RequestHandler); threading.Thread(target=server.serve_forever,daemon=True).start()
base=f'http://127.0.0.1:{server.server_port}'
texts=['Отличный товар и быстрая доставка','Заказ получен без особых впечатлений','Ужасное качество и плохой сервис','Цена завышена, покупкой недоволен','Менеджер общался грубо и не помог','Доставка плохая, но качество отличное','Спасибо!','Большое спасибо!','Спасибо за испорченный праздник','Не рекомендую покупать']
cases=[('health','/health',None),*[(f'review_{i+1}','/predict',{'text':t}) for i,t in enumerate(texts)],('batch','/predict_batch',{'texts':texts[:5]}),('explain','/explain',{'text':'Плохой сервис, поддержка не отвечает'}),('empty','/predict',{'text':' '}),('bad_json','/predict',b'{'),('bad_batch','/predict_batch',{'texts':'wrong'}),('wrong_type','/predict',{'text':12}),('unknown','/not_found',None)]
results={}
try:
    for key,path,p in cases:
        body=p if isinstance(p,bytes) else json.dumps(p,ensure_ascii=False).encode() if p is not None else None
        try:r=urlopen(Request(base+path,data=body,headers={'Content-Type':'application/json'}))
        except HTTPError as e:r=e
        with r: results[key]={'path':path,'status':r.status,'request':p.decode() if isinstance(p,bytes) else p,'response':json.load(r)}
finally:server.shutdown();server.server_close()
(Path(__file__).parent/'artifacts/demo_results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(results,ensure_ascii=False,indent=2))
