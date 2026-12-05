# Прогноз цены объявления Airbnb

Учебный ML-проект по ДЗ1. Модель предсказывает цену объявления по местоположению, вместимости, числу спален и другим характеристикам. Данные читаются напрямую через `boto3` из Yandex Object Storage. По умолчанию используется `s3://mlops26-course-bucket/prepared/listings.csv`.

## Обучение

Данные делятся на тренировочную и тестовую выборки по `listing_id` через `GroupShuffleSplit`, чтобы одно объявление не попадало в обе выборки. В `sklearn Pipeline` объединены предобработка через `ColumnTransformer` и `RandomForestRegressor`. Числовые пропуски заполняются медианой, категории кодируются через `OneHotEncoder`. Предобработка обучается на тренировочной выборке. Качество на тестовой выборке оценивается по MAE, RMSE и R².

## Структура проекта

| Файл | Назначение |
| --- | --- |
| `01_training_AmaevS.ipynb` | Чтение данных, обучение модели и оценка качества |
| `02_pipeline_AmaevS.ipynb` | Обучение Pipeline, сохранение модели и сравнение предсказаний после загрузки |
| `train.py` | Пакетное обучение и сохранение Pipeline через `pickle` |
| `api.py` | Загрузка готового Pipeline при старте и обработка `POST /predict` |
| `Dockerfile.train`, `Dockerfile.api` | Образы обучения и API |
| `compose.yaml` | Порядок запуска сервисов и общий volume для модели |
| `requirements-model.txt` | Общие версии библиотек модели для обоих образов |

## Запуск

Понадобятся работающий Docker с Compose и ключи с правом чтения CSV. Создайте локальный файл `.env` рядом с `compose.yaml`:

```dotenv
KEY_ID=идентификатор_ключа
ACCESS_KEY=секретный_ключ
```

Сервис `train` получает переменные через `env_file` и передаёт ключи клиенту `boto3`. При необходимости в `.env` можно задать `S3_ENDPOINT_URL`, `AWS_DEFAULT_REGION`, `S3_BUCKET` и `S3_KEY`.

Из корня проекта выполните:

```powershell
docker compose up --build
```

Сервис `train` читает CSV, обучает Pipeline, выводит метрики и сохраняет `/models/model.pkl` в именованный volume `models`. После завершения `train` с кодом `0` Compose запускает `api`. API загружает Pipeline из того же volume, подключённого только для чтения, и принимает запросы на порту 8000.

## Проверка API

После сообщения `Application startup complete` выполните `docker compose ps -a` в отдельном окне. У `train` ожидается статус `Exited (0)`, у `api` — `Up`.

Отправьте `POST /predict` через Swagger UI по адресу `http://localhost:8000/docs` 

Успешный ответ имеет статус HTTP 200 и содержит числовое поле `prediction` с прогнозом цены.
