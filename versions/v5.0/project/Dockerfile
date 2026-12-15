FROM python:3.12-slim
WORKDIR /app
COPY . .
ENV PYTHONPATH=/app/src HOST=0.0.0.0 PORT=8000
RUN python train_10000.py
EXPOSE 8000
CMD ["python","-m","sentiment_service.service"]
