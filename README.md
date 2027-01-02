# RelRAG

RAG and full-text search framework around PostgreSQL 18 and pgvector.

## Features

- ACID-compliant operations
- RAG with embeddings and chunking
- Full-text search (tsvector)
- Keycloak OIDC authorization
- RBAC with configurable permissions
- [Inline image descriptions via LiteLLM and source anchors](docs/file-chunking.md)
- [Knowledge memberships, retention and restoration in Open WebUI](docs/knowledge-retention.md)
- [Independent knowledge bases and the RelRAG Compatible API](docs/compatible-api/relrag-compatible-api.md)
- [Development stack with PostgreSQL A/B, SeaweedFS and LiteLLM](docs/knowledge-development.md)
- [Local validation results and limitations](docs/compatible-api/validation.md)

## License

Copyright © 2026 Зубков Андрей Викторович. Starting with version 0.2.0, RelRAG is available under [PolyForm Noncommercial 1.0.0](LICENSE).
See the [required notice](NOTICE). For commercial use, obtain separate
permission from the copyright holder. Earlier GPLv3 copies keep their license.

## Quick Start

```bash
uv sync
uv run python -c "import relrag; print('OK')"
```

## Docker + API smoke test

По умолчанию Docker Compose читает `.env.example`. Для проверки загрузки документов и поиска используется локальный провайдер `hashing`. Он работает без ключа API и подходит только для функциональных тестов. Для оценки качества поиска подключите модель эмбеддингов.

```bash
docker compose up -d --wait
.\scripts\test_rag_api.ps1   # Windows PowerShell
# or
bash scripts/test_rag_api.sh   # Linux/macOS (requires jq)
```

Для семантического поиска скопируйте `.env.example` в `.env`. В локальном файле задайте `EMBEDDING_PROVIDER=openai`, `EMBEDDING_API_URL` (базовый URL совместимого API), `EMBEDDING_API_KEY`, `EMBEDDING_MODEL` и `EMBEDDING_DIMENSIONS`. Укажите фактическую размерность вектора модели. Поддерживаются 1024, 1536 и 2048. При смене модели для уже загруженных документов следуйте [инструкции по переиндексации](docs/embedding-space.md).

Compose 2.24 и новее читает локальный `.env` поверх примера. При запуске без Docker задайте те же параметры в окружении API и воркера.

### Интеграция с Open WebUI

Примените `uv run alembic upgrade head` до запуска. При обновлении с ревизии 002 существующие коллекции остаются закрытыми для пользователей без права чтения. Публичную коллекцию создавайте явно. Если вы тестировали предварительную версию миграции 003, до запуска проверьте значение `classification` для каждой коллекции и установите значение по умолчанию `confidential` для этого столбца. Alembic не повторяет уже применённую миграцию.

Для запуска воркера проверьте параметры доменов. Для S3 нужны два разных бакета и существующая поисковая коллекция. Включите версионирование только для `INGRESS_BUCKET`. У `BLOB_BUCKET` оно должно быть выключено. Начиная с миграции 003 коллекции закрыты по умолчанию. Проверьте права и явно задайте `classification=public` только для действительно общих коллекций. Конфиденциальные коллекции оставьте с `classification=confidential`. Сверьте соответствие с доменом до запуска воркера. Задайте параметры домена с префиксом `RELRAG_PUBLIC_` или `RELRAG_CONFIDENTIAL_`. Используйте суффиксы `S3_ENDPOINT`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `INGRESS_BUCKET`, `BLOB_BUCKET`, `COLLECTION_ID` и `DEDUP_SECRET`. Передавайте секреты через окружение. У каждого домена должны быть собственные бакеты и ключи.

Для локальной проверки установите `RELRAG_S3_POLL_INTERVAL_SECONDS=5` и отдельно запустите `uv run python -m relrag.infrastructure.s3_ingestion.app`. Без этого интервала воркер читает события через `RELRAG_S3_KAFKA_BOOTSTRAP`. Он также обрабатывает очередь удаления. В Compose для разработчика воркер и S3 не запускаются автоматически.

Для делегирования прав настройте `RELRAG_OBO_HMAC_SECRET` отдельно от ключа дедупликации. Оба секрета должны содержать не менее 32 случайных байт. При работе только за шлюзом включите `RELRAG_REQUIRE_PASSTHROUGH=true`. Для Vision укажите `VISION_MODEL`, `VISION_API_BASE` и `VISION_API_KEY` на API и воркере. Без модели обработка изображений не отправляет запросы в LiteLLM.

### Передача эмбеддингов

Для `giga-embeddings` клиент отправляет по 8 текстов, допускает 6 одновременных запросов на экземпляр провайдера и сразу занимает освободившееся место следующим батчем. Для других моделей по умолчанию используются 32 и 3. Переопределить эти значения можно через `EMBEDDING_BATCH_SIZE` и `EMBEDDING_CONCURRENCY`.

Параметр `EMBEDDING_LITELLM_BYPASS_CACHE=true` передаёт `{"cache":{"no-cache":true,"no-store":true}}` только в запросах эмбеддингов. Для `giga-embeddings` это значение включено по умолчанию из-за повторяющихся индексов при частичном попадании в кэш. Для остальных моделей поле по умолчанию отсутствует. Для прямого подключения к провайдеру без расширений LiteLLM задайте `false`.

### Ответы RelRAG через LiteLLM passthrough

Для структурированных ответов на `/v1/external/*`, поиск по коллекции и синхронизацию состава базы знаний RelRAG поддерживает JSON и MessagePack. JSON используется по умолчанию. Для MessagePack клиент передаёт `Accept: application/msgpack, application/json;q=0.5`, а через LiteLLM с отключённой пересылкой обычных заголовков также `X-Pass-Accept` с тем же значением. Формат определяет `Content-Type` полученного ответа. Повторный запрос для совместимости со старым сервером не нужен.

Тела запросов остаются в JSON. Ошибки, двоичный предпросмотр, OpenAI Vector Store API и запросы эмбеддингов сохраняют свои форматы. Ответы этих нативных маршрутов помечаются `Cache-Control: private, no-store`, поскольку права зависят от пользователя. Глобальный кэш LiteLLM менять не требуется.

## Frontend (SSO)

После `docker compose up -d` фронтенд доступен на http://localhost:8081. Вход через Keycloak: тестовые пользователи с правами администратора — **testuser** / **testpass** или **testadmin** / **testadmin**. Локальная разработка: `python -m http.server 8081` в папке `frontend/` (предварительно задать `RELRAG_CONFIG` в index.html или config.js для API и Keycloak).

## Testing

```bash
# Unit and API tests (no Docker required)
pytest tests/ -m "not e2e" -v --cov=src/relrag

# E2E frontend tests (requires docker compose up + playwright install)
playwright install
pytest tests/e2e/ -v -m e2e
```

## Documentation

See [docs/TASKS.md](docs/TASKS.md) for development tasks and [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.
