## Telegram Audio Summary Bot (Docker)

Эта папка — готовый переносимый пакет (код бота + Dockerfile), чтобы развернуть Telegram-бота:
**пользователь отправляет аудио → бот возвращает MP3 с озвученной суммаризацией**.

### Что внутри

- `bot.py`: Telegram long-polling бот (stdlib-only, без aiogram/python-telegram-bot)
- `Dockerfile`: образ с Python + `ffmpeg/ffprobe` внутри контейнера
- `requirements.txt`: пустой (pip-зависимости не нужны)
- `env.example`: пример обязательных переменных окружения (переименуйте в `.env`)

### Переменные окружения

Скопируйте `env.example` → `.env` и заполните значения.

Важно: `OPENAI_BASE_URL` должен указывать на **базовый URL OpenAI-совместимого API** (например, оканчивающийся на `/v1`), без каких-либо авто-исправлений со стороны кода.

### Сборка и запуск

Из этой папки:

```bash
docker build -t tg-audio-summary-bot:latest .
```

Запуск (рекомендуется хранить данные/артефакты на volume):

```bash
docker run --rm -it \
  --env-file .env \
  -v "$(pwd)/bot_data:/app/bot_data" \
  tg-audio-summary-bot:latest
```

### Публикация в DockerHub

```bash
docker tag tg-audio-summary-bot:latest YOUR_DOCKERHUB_USER/tg-audio-summary-bot:latest
docker push YOUR_DOCKERHUB_USER/tg-audio-summary-bot:latest
```

