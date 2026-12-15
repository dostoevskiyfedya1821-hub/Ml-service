import json,logging
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse
from .config import settings
from .model import NaiveBayesSentimentModel
from .analytics import analyze_one,analyze_batch
logging.basicConfig(level=settings.log_level,format='%(asctime)s %(levelname)s %(message)s')
MODEL=NaiveBayesSentimentModel.load(settings.model_path)
class RequestHandler(BaseHTTPRequestHandler):
    def send_json(self,obj,status=200):
        b=json.dumps(obj,ensure_ascii=False).encode(); self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if urlparse(self.path).path=='/health': self.send_json({'status':'ok','model_path':str(settings.model_path)})
        else:self.send_json({'error':'not_found'},404)
    def do_POST(self):
        path=urlparse(self.path).path
        if path not in ('/predict','/predict_batch','/explain'): return self.send_json({'error':'not_found'},404)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if length>1000000:return self.send_json({'error':'payload_too_large'},413)
            payload=json.loads(self.rfile.read(length).decode())
            if not isinstance(payload,dict):return self.send_json({'error':'JSON object required'},400)
            if path=='/predict_batch':
                texts=payload.get('texts',[])
                if not isinstance(texts,list) or any(not isinstance(t,str) for t in texts):return self.send_json({'error':"field 'texts' must be a list of strings"},400)
                texts=[t.strip() for t in texts if t.strip()]
                if not texts:return self.send_json({'error':"field 'texts' must contain at least one non-empty string"},400)
                result=analyze_batch(MODEL,texts)
            else:
                text=payload.get('text','')
                if not isinstance(text,str) or not text.strip():return self.send_json({'error':"field 'text' is required"},400)
                text=text.strip()
                if path=='/predict':result=analyze_one(MODEL,text)
                else:
                    k,c,_=MODEL.predict(text); result=dict(text=text,sentiment=k,confidence=round(c,4),keywords=MODEL.explain(text))
            logging.info('%s success',path); self.send_json(result)
        except (ValueError,UnicodeError): self.send_json({'error':'invalid_json'},400)
        except Exception:logging.exception('request failed');self.send_json({'error':'internal_error'},500)
def main():
    logging.info('Service at http://%s:%s',settings.host,settings.port); ThreadingHTTPServer((settings.host,settings.port),RequestHandler).serve_forever()
if __name__=='__main__':main()
