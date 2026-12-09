# faceswap-server — замена лица в видео на своём сервере

Прототип self-hosted сервиса: загружаешь **видео + фото лица** → получаешь видео, где лица заменены.
Одно фото, без обучения (one-shot). Всё работает локально: никаких сторонних API во время работы.

* Движок: **InsightFace `inswapper_128`** + детектор/распознавание из **`buffalo_l`** (SCRFD `det_10g` + ArcFace `w600k_r50`)
* Сервер: **FastAPI** + очередь задач (одна GPU-задача за раз), OpenCV покадрово, ffmpeg (H.264 + исходный звук)
* Клиент: одностраничный веб-интерфейс на русском, работает в Chrome на Android
* Развёртывание: Docker (CUDA 12.8 + cuDNN 9, `onnxruntime-gpu`) или CPU-вариант

![Интерфейс](docs/ui_mobile.png)

Пример (оба лица синтетические, созданы ИИ; слева фото-источник, в центре исходный кадр, справа результат с меткой «AI»):

![До/после](docs/before_after.jpg)

> ⚠️ **Лицензия моделей.** `inswapper_128.onnx` и `buffalo_l` выпущены InsightFace **только для некоммерческого
> исследовательского использования**. Для коммерческого продукта нужна отдельная лицензия от InsightFace
> (или другая модель). Код этого репозитория — MIT, но на веса моделей MIT не распространяется. Веса в репозиторий не входят.

---

## Быстрый старт (локально, Python 3.10+)

```bash
git clone https://github.com/drkorneliuss-art/faceswap-server && cd faceswap-server
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-cpu.txt && pip install --no-deps insightface==2.1   # для GPU: requirements-gpu.txt
scripts/download_models.sh                         # ~860 МБ, проверка sha256
uvicorn app.main:app --host 0.0.0.0 --port 8000    # открыть http://<ip-сервера>:8000
```

CLI без сервера:

```bash
python -m app.cli --video in.mp4 --face face.jpg --out out.mp4 [--mode largest] [--sharpen] [--device cpu]
```

Полный пример end-to-end (CLI + API через curl): `examples/run_e2e.sh in.mp4 face.jpg`

Тесты (движок подменён заглушкой, модели не нужны): `pip install -r requirements-dev.txt && pytest -q`

## Почему inswapper_128, а не FaceFusion

| | inswapper_128 напрямую (этот проект) | FaceFusion |
|---|---|---|
| Что это | одна ONNX-модель + детектор, ~200 строк своего кода | готовое приложение (Gradio UI + CLI) поверх тех же и других моделей |
| Качество «из коробки» | хорошее, лицо 128×128 → может быть мягковатым на крупных планах | выше: улучшатели лица (GFPGAN/CodeFormer), маски окклюзий, другие свапперы (hyperswap, simswap и др.) |
| Встраивание в свой API | просто: полный контроль над очередью, лимитами, удалением файлов | тяжелее: свой пайплайн, свои настройки, много зависимостей |
| Размер и зависимости | ~860 МБ моделей, onnxruntime + OpenCV | несколько ГБ моделей, больше зависимостей |
| Лицензия | код MIT, модели InsightFace — некоммерческие | код OpenRAIL-AS, модели — по своим лицензиям (inswapper те же ограничения) |

**Выбор:** для прототипа сервера с понятным API важнее простота и контроль, поэтому inswapper_128 напрямую.
Если понадобится качество выше — следующий шаг: добавить улучшатель лица (GFPGAN/CodeFormer) и маску
окклюзий после свапа или перейти на FaceFusion в headless-режиме как «движок».

## API

| Метод | Путь | Описание |
|---|---|---|
| `POST` | `/api/swap` | multipart: `video`, `face`, `consent=true` (обязательно), `mode=all\|largest`, `sharpen=false`, `watermark=true` → `202 {id, status, queue_position…}` |
| `GET` | `/api/jobs/{id}` | статус: `queued / processing / done / error`, `progress` 0..1, `stats`, `expires` |
| `GET` | `/api/jobs/{id}/result` | скачать mp4 (`409`, если ещё не готово) |
| `DELETE` | `/api/jobs/{id}` | удалить задачу и файлы сразу |
| `GET` | `/api/health` | модели на месте? какие providers (CUDA/CPU), лимиты |

Swagger: `http://сервер:8000/docs`.

```bash
curl -F video=@in.mp4 -F face=@face.jpg -F consent=true -F mode=all http://localhost:8000/api/swap
curl http://localhost:8000/api/jobs/<id>
curl -o out.mp4 http://localhost:8000/api/jobs/<id>/result
```

### Как работает обработка
1. Фото: детект лица (берётся самое крупное) → эмбеддинг ArcFace.
2. Видео читается OpenCV покадрово; на каждом кадре SCRFD находит лица, `inswapper_128` подставляет новое лицо (все лица или только самое крупное).
3. Опционально — лёгкое повышение резкости области лица (unsharp mask, по умолчанию выкл.); метка «AI» в углу (по умолчанию вкл.).
4. Кадры сразу идут в ffmpeg (libx264, CRF 20), звук берётся из исходника и кодируется в AAC; в метаданные пишется `comment=AI-generated`.
5. Видео больше `FS_MAX_SIDE` (1920) по длинной стороне уменьшается.

### Настройки (переменные окружения)

| Переменная | По умолчанию | Смысл |
|---|---|---|
| `FS_DEVICE` | `auto` | `auto` / `cuda` / `cpu` (если CUDA недоступна — автоматически CPU) |
| `FS_API_TOKEN` | пусто | если задан — нужен заголовок `Authorization: Bearer <токен>` (в веб-интерфейсе поле «API-токен») |
| `FS_MAX_UPLOAD_MB` / `FS_MAX_FACE_MB` | 200 / 15 | лимиты размера видео / фото |
| `FS_MAX_DURATION_S` | 120 | максимальная длина видео |
| `FS_MAX_SIDE` | 1920 | уменьшать видео больше этого размера |
| `FS_MAX_QUEUE` | 10 | максимум задач в очереди (дальше `429`) |
| `FS_JOB_TTL_S` | 3600 | через сколько секунд удаляются результаты |
| `FS_MODELS_DIR` / `FS_DATA_DIR` | `models/` / `data/` | где модели и временные файлы |

## Развёртывание в Docker

### Требования к GPU
* NVIDIA с **6–8 ГБ VRAM** и больше (модели сами занимают ~1,5–2,5 ГБ, запас — на большие кадры и много лиц). Подойдут RTX 3060 12 ГБ, 3070/4060 Ti, T4, A4000, L4 и т.п.
* Драйвер NVIDIA **≥ 570** (образ на CUDA 12.8), Linux x86_64.
* Скорость (ориентировочно, на GPU не замерялось в этом прототипе): 720p с одним лицом — порядка 10–30 кадр/с на картах уровня RTX 3060–4090, т.е. 10-секундный ролик за несколько секунд. Узкое место — детектор и пересылка кадров, а не сама модель.
* **CPU (замерено):** 8 ядер, 720×1280, 1 лицо — **~2,4 кадр/с** (8 с видео / 193 кадра ≈ 80 с).

### Установка NVIDIA Container Toolkit (Ubuntu)
```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi   # проверка
```

### Запуск
```bash
scripts/download_models.sh                 # модели на хосте, монтируются в контейнер read-only
export FS_API_TOKEN=$(openssl rand -hex 16) # по желанию
docker compose up -d --build               # GPU
# или CPU-вариант:
docker compose --profile cpu up -d --build faceswap-cpu
curl localhost:8000/api/health             # providers должен содержать CUDAExecutionProvider
```
Временные файлы в контейнере лежат на `tmpfs` (RAM-диск) — после остановки контейнера ничего не остаётся.

### Арендованный GPU-сервер (RunPod, Vast.ai, Selectel, Immers.cloud, любой VPS с GPU)
1. Берёте машину с Ubuntu 22.04/24.04, NVIDIA 8+ ГБ, драйвер ≥ 570 (часто уже стоит Docker и Toolkit).
2. `git clone …`, `scripts/download_models.sh`, `docker compose up -d --build`.
3. Открываете порт 8000 только для себя или ставите перед ним HTTPS-прокси (ниже). Можно и без Docker: на RunPod/Vast в шаблоне с PyTorch/CUDA сделать «Быстрый старт» с `requirements-gpu.txt`.
4. Арендованный сервер — это «свой сервер» только пока вы доверяете провайдеру; для максимальной приватности — своя машина.

### HTTPS и доступ
* Обязательно задайте `FS_API_TOKEN`, если сервер доступен из интернета.
* HTTPS проще всего через Caddy: `caddy reverse-proxy --from faceswap.example.com --to localhost:8000` (сертификат Let's Encrypt автоматически). Или nginx + certbot; не забудьте `client_max_body_size 250m;`.
* Для доступа только с телефона без открытых портов — Tailscale/WireGuard.

## Android
Веб-интерфейс сделан под телефон: откройте `https://ваш-сервер` в Chrome → меню → «Добавить на главный экран».
Если нужна APK-обёртка (WebView), минимально:

```kotlin
webView.settings.javaScriptEnabled = true
webView.settings.domStorageEnabled = true
webView.webChromeClient = object : WebChromeClient() {
    override fun onShowFileChooser(v: WebView, cb: ValueCallback<Array<Uri>>, p: FileChooserParams): Boolean {
        filePathCallback = cb; fileChooser.launch(p.createIntent()); return true   // ActivityResultLauncher
    }
}
webView.loadUrl("https://faceswap.example.com/")
```
Скачивание результата в WebView идёт через blob — для сохранения в «Загрузки» понадобится `DownloadListener`/JS-мост; в Chrome это работает сразу.

## Приватность
* Все модели локальные, сервер **не обращается к сторонним API** (интернет нужен только один раз для `download_models.sh`).
* Исходные видео и фото удаляются **сразу после обработки**; результат — через `FS_JOB_TTL_S` (1 час) или по `DELETE`; при перезапуске/остановке сервера папка задач очищается.
* В логах только id задач и время, без имён файлов и содержимого; access-лог uvicorn в Docker выключен.
* Токен в веб-интерфейсе хранится в `localStorage` браузера и передаётся заголовком, не в URL.

## Этика и правила
* Используйте только с **согласия** всех людей в видео и того, чьё лицо на фото (в интерфейсе — обязательная галочка, в API — `consent=true`).
* **Запрещено**: выдавать себя за другого человека, обман, мошенничество, политические фейки, интимный контент, травля, обход верификации личности.
* Помечайте результат как созданный ИИ. Метка «AI» в кадре и `comment=AI-generated` в метаданных включены по умолчанию — не отключайте их при публикации.
* Соблюдайте законы своей страны о персональных данных и изображении человека.

## Структура
```
app/engine.py     движок: детект, свап, водяной знак, ffmpeg
app/jobs.py       очередь, фоновый воркер, TTL-очистка
app/main.py       FastAPI: /api/*, веб-интерфейс
app/cli.py        командная строка
app/static/       index.html (интерфейс)
scripts/download_models.sh   скачивание моделей с sha256
examples/run_e2e.sh          пример end-to-end
tests/            pytest (движок подменён)
Dockerfile, Dockerfile.cpu, docker-compose.yml
```

## Ограничения прототипа
* Качество лица ограничено разрешением 128×128 модели; без улучшателя лица крупные планы мягкие. Нет маски окклюзий (руки/волосы перед лицом могут «перекрываться» лицом).
* Нет трекинга: при `all` меняются все найденные лица, выбрать конкретного человека нельзя (только «самое крупное»).
* Задачи хранятся в памяти: при перезапуске сервера очередь теряется.
* GPU-образ собран по документации, на реальной видеокарте в рамках прототипа не проверялся (проверено на CPU).
