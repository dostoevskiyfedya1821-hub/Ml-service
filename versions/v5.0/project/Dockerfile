FROM python:3.12-slim
WORKDIR /app
COPY . .
ENV PYTHONPATH=/app/src HOST=0.0.0.0 PORT=8000
RUN python -m sentiment_service.train
EXPOSE 8000
CMD ["python","-m","sentiment_service.service"]
