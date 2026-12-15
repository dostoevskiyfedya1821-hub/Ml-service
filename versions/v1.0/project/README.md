# ML-сервис анализа тональности отзывов — локальная демонстрационная версия

Основано на публичном проекте https://github.com/dostoevskiyfedya1821-hub/CK_II/tree/main/project (MIT). Исходный репозиторий не изменён. Модули восстановлены по опубликованным исходникам; алгоритм и данные воспроизводят исходные метрики. Добавлены строгая проверка типов JSON, вычисление baseline macro F1 вместо константы, тесты HTTP и автоматический демонстрационный прогон.

Python 3.10+, сторонние зависимости не нужны. Из папки `project`:

**Windows PowerShell**
```powershell
$env:PYTHONPATH = "src"
python -m sentiment_service.train
python -m unittest discover tests -v
python demo.py
python -m sentiment_service.service
```
**Linux/macOS**: вместо первой строки `export PYTHONPATH=src`.

В другом терминале можно проверить API: `curl http://localhost:8000/health`. Для POST передавайте JSON с `text` (`/predict`, `/explain`) или `texts` (`/predict_batch`). Для Windows можно использовать PowerShell:
```powershell
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType 'application/json; charset=utf-8' -Body ([System.Text.Encoding]::UTF8.GetBytes('{"text":"Отличный товар и быстрая доставка"}'))
```

Артефакты: `artifacts/metrics.json`, `demo_results.json`, `train_log.txt`, `test_log.txt`, `demo_log.txt`, модель JSON. `demo.py` самостоятельно запускает сервер на свободном локальном порту и выполняет 15 HTTP-запросов.

Ограничения: маленькая синтетическая выборка; confidence не калибрована; словарь тем не учитывает контекст. Не предназначено для промышленного использования.
