# Застосунок «Як розходиться чутка»

Статичний сайт. Наш Python-пакет працює прямо в браузері через Pyodide (numpy, scipy, networkx), сервера немає.

## Запустити локально

```sh
python3 scripts/build_app.py          # копіює пакет у app/py/
python3 -m http.server -d app 8000    # потім відкрити http://localhost:8000
```

Перший запуск вантажить Pyodide з jsDelivr, потрібен інтернет. Після зміни Python-коду в `src/` скрипт збірки треба запустити ще раз.

## Як влаштовано

- `src/rumor_spreading_models/web.py`: одна функція `run_scenario`, повертає граф, події, розв'язок ODE і формули як звичайні списки.
- `app/worker.js`: Web Worker, вантажить Pyodide і викликає `run_scenario`.
- `app/render.js`: малює людей, шепіт і криві; усе залежить лише від моменту часу.
- `app/main.js`: сценарії, повзунки, відтворення, панель «формула проти запуску».
- `app/py/` створюється скриптом збірки і не потрапляє в git.

## Розгортання на Cloudflare Pages

1. Pages → Create → підключити цей репозиторій на GitHub.
2. Build command: `python3 scripts/build_app.py`. Build output directory: `app`.
3. Custom domain: окремий піддомен, наприклад `rumor.<твій домен>`.
4. Піддомен не повинен потрапляти під застосунок Cloudflare Access (той, що пускає лише одну пошту). Інакше сайт відкриється тільки тобі.
