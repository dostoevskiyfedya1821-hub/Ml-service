import json,threading,unittest,sys
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from sentiment_service.service import RequestHandler,MODEL
from sentiment_service.model import detect_topic
class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),RequestHandler);cls.url=f'http://127.0.0.1:{cls.server.server_port}'; cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
    @classmethod
    def tearDownClass(cls):cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def call(self,path,payload=None,raw=None):
        b=raw if raw is not None else json.dumps(payload,ensure_ascii=False).encode() if payload is not None else None
        try:r=urlopen(Request(self.url+path,data=b,headers={'Content-Type':'application/json'}))
        except HTTPError as e:r=e
        with r:return r.status,json.load(r)
    def test_health(self):self.assertEqual(self.call('/health')[1]['status'],'ok')
    def test_positive(self):self.assertEqual(self.call('/predict',{'text':'Отличный товар и быстрая доставка'})[1]['sentiment'],'positive')
    def test_neutral(self):self.assertEqual(self.call('/predict',{'text':'Заказ получен без особых впечатлений'})[1]['sentiment'],'neutral')
    def test_negative(self):self.assertEqual(self.call('/predict',{'text':'Ужасное качество и плохой сервис'})[1]['sentiment'],'negative')
    def test_gratitude(self):
        for text in ('Спасибо!', 'СПАСИБО!!!', 'Большое спасибо!', 'Благодарю!'):
            with self.subTest(text=text): self.assertEqual(self.call('/predict',{'text':text})[1]['sentiment'],'positive')
    def test_gratitude_in_negative_context(self):
        for text in ('Спасибо, но заказ оказался ужасным','Спасибо за испорченный праздник','Не рекомендую покупать'):
            with self.subTest(text=text): self.assertEqual(self.call('/predict',{'text':text})[1]['sentiment'],'negative')
    def test_gratitude_explanation(self):
        s,r=self.call('/explain',{'text':'Спасибо!'}); self.assertEqual(s,200); self.assertEqual(r['sentiment'],'positive'); self.assertTrue(any(x.get('source')=='lexical_cues' for x in r['keywords']))
    def test_probabilities(self):
        s,r=self.call('/predict',{'text':'Спасибо!'}); self.assertEqual(s,200); self.assertAlmostEqual(sum(r['probabilities'].values()),1,places=3); self.assertEqual(r['confidence'],r['probabilities']['positive'])
    def test_batch(self):
        s,r=self.call('/predict_batch',{'texts':['Отличный товар и быстрая доставка','Заказ получен без особых впечатлений','Ужасное качество и плохой сервис']});self.assertEqual(s,200);self.assertEqual(r['count'],3);self.assertEqual(len(r['summary']['flagged_for_support']),1)
    def test_explain(self):self.assertTrue(self.call('/explain',{'text':'Плохой сервис, поддержка не отвечает'})[1]['keywords'])
    def test_empty(self):self.assertEqual(self.call('/predict',{'text':'   '})[0],400)
    def test_invalid_json(self):self.assertEqual(self.call('/predict',raw=b'{')[0],400)
    def test_invalid_batch(self):self.assertEqual(self.call('/predict_batch',{'texts':'oops'})[0],400)
    def test_not_found(self):self.assertEqual(self.call('/nope')[0],404)
    def test_wrong_type(self):self.assertEqual(self.call('/predict',{'text':12})[0],400)
    def test_topics(self):self.assertEqual(detect_topic('курьер задержал доставку'),'delivery');self.assertEqual(detect_topic('менеджер поддержки помог'),'service')
if __name__=='__main__':unittest.main()
