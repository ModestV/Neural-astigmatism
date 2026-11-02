# CVAT на другом компьютере

## 1. Установить

- Docker Desktop (Linux: Docker Engine + compose)
- git, [uv](https://docs.astral.sh/uv/) — только для SymSpot
- macOS: `brew install cairo`; Ubuntu: `sudo apt install libcairo2`

## 2. Запустить CVAT

На macOS папка не должна лежать в `~/Documents`, `~/Desktop`, `~/Downloads`.

```bash
git clone --depth 1 --branch v2.79.0 https://github.com/cvat-ai/cvat.git ~/cvat
cd ~/cvat && docker compose up -d
docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'
```

Открыть: http://localhost:8080

Доступ с других компьютеров в сети:

```bash
cd ~/cvat && CVAT_HOST=<IP этого компьютера> docker compose up -d
```

Остановить: `cd ~/cvat && docker compose down` (без `-v`, иначе удалится разметка).

## 3. Перенести проект

1. Старый компьютер: Projects → ⋮ у проекта → Backup Project.
2. Новый компьютер: Projects → + → Create from backup → выбрать zip.

## 4. SymSpot (по желанию)

```bash
git clone <адрес репозитория> Neural-astigmatism
cd Neural-astigmatism && git checkout claude_mvp
uv sync --extra cvat
```

Файл `.env.cvat` в корне проекта:

```
CVAT_USER=логин
CVAT_PASSWORD=пароль
CVAT_URL=http://localhost:8080
```

Проверка:

```bash
set -a && . ./.env.cvat && set +a
uv run symspot cvat pull <id задачи> --out /tmp/check.json
```
