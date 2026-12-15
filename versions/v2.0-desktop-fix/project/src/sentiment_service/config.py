import os
from pathlib import Path
from dataclasses import dataclass
ROOT=Path(__file__).resolve().parents[2]
@dataclass(frozen=True)
class Settings:
    data_path:Path=Path(os.getenv('DATA_PATH',ROOT/'data/reviews.csv'))
    model_path:Path=Path(os.getenv('MODEL_PATH',ROOT/'artifacts/sentiment_model.json'))
    metrics_path:Path=Path(os.getenv('METRICS_PATH',ROOT/'artifacts/metrics.json'))
    host:str=os.getenv('HOST','127.0.0.1')
    port:int=int(os.getenv('PORT','8000'))
    log_level:str=os.getenv('LOG_LEVEL','INFO')
settings=Settings()
