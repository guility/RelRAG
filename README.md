# RelRAG

RAG and full-text search framework around PostgreSQL 18 and pgvector.

## Features

- ACID-compliant operations
- RAG with embeddings and chunking
- Full-text search (tsvector)
- Keycloak OIDC authorization
- RBAC with configurable permissions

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

При запуске без Docker API читает `.env` напрямую. Для передачи локальных настроек в контейнер создайте рядом с `docker-compose.yml` файл `docker-compose.override.yml` и повторите `docker compose up -d --wait`.

```yaml
services:
  relrag-api:
    env_file: .env
```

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
