# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Инструкции для проекта лежат в AGENTS.md (общие для всех ИИ-ассистентов команды):

@AGENTS.md

## Для Claude Code

- Прежде чем менять папку, прочитайте её `README.md`, если он есть.
- Спрашивайте перед добавлением зависимостей и перед изменением формата координат или схем API.
- Личные заметки, зависящие от компьютера, — в `CLAUDE.local.md` (не попадает в git).

## Дополнительные команды

```bash
cd backend && pytest tests/test_drawings.py::test_health   # один тест
cd backend && SYMSEARCH_DETECTOR=stub uvicorn app.main:app --reload   # только бэкенд, Swagger на :8000/docs
```

Настройки бэкенда читаются из переменных окружения в `backend/app/config.py`: `SYMSEARCH_DATA_DIR`
(по умолчанию `data/`), `SYMSEARCH_FRONTEND_DIST`, `SYMSEARCH_MAX_UPLOAD_MB` (100),
`SYMSEARCH_DETECTOR` (имя ключа в `DETECTORS`, по умолчанию `stub`). Если `frontend/dist` собран,
бэкенд раздаёт его сам на :8000.

## Архитектура в двух словах

- Любой формат (PDF/SVG/DXF/DWG) `converters.py` приводит к постраничным SVG. DXF и DWG идут через
  промежуточный `converted.pdf`, а DWG ещё и через внешний конвертер (ODA File Converter или
  `dwg2dxf`): без него чертёж получает статус «ошибка» до «Повторить обработку».
- Алгоритм получает `PageRef` с тремя представлениями страницы (`svg_path`, `pdf_path` — `None` для SVG,
  `source_path`) и `Template`-образцы, а возвращает `Detection[]`. Поиск выполняется синхронно в запросе.
- Хранилище — JSON и файлы в `data/` (`storage.py`, формат в docstring модуля). `models.py` задаёт
  одновременно схему в памяти и формат JSON на диске, поэтому его правка ломает существующие `data/`.
- Типы фронтенда `frontend/src/api/types.ts` ведутся вручную и расходятся с бэкендом без правки.
- ruff настроен в `backend/pyproject.toml`, но не входит в `requirements-dev.txt` и в CI не запускается.
- CI (`.github/workflows/ci.yml`): `pytest` на Python 3.12; `npm ci`, `npm run lint`, `npm run build` на Node 22.
