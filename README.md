# FlyOSU для Windows

FlyOSU управляет курсором и нажимает Z/X в локальной игре osu!standard. В этой ветке уже есть обученная модель.

| Что вы хотите сделать | Какую сборку скачать |
| --- | --- |
| Запустить обученную муху | [Скачать обученную версию (main, ZIP)](https://github.com/vinter213/OsuAI_Project/archive/refs/heads/main.zip) |
| Вырастить свою с нуля | [Скачать чистую версию (clean, ZIP)](https://github.com/vinter213/OsuAI_Project/archive/refs/heads/clean.zip) |

## Что установить

1. **osu! для Windows** и хотя бы одну карту режима **osu!standard**. Если карта в формате `.osz`, откройте её с помощью osu! для импорта. [Скачать osu!](https://osu.ppy.sh/home/download)
2. **Python 3.12 x64.** Выберите **Windows installer (64-bit)** и при установке отметьте **Add python.exe to PATH**. После установки откройте новое окно PowerShell и проверьте версию командой `python --version`. [Скачать Python для Windows](https://www.python.org/downloads/release/python-31210/)
3. **tosu для Windows x64.** Скачайте сборку для своей системы, распакуйте архив и запустите `tosu.exe`. Через tosu муха получает текущую карту, время и оценки попаданий. [Релизы tosu](https://github.com/tosuapp/tosu/releases/latest)

## Первый запуск обученной модели

1. Распакуйте ZIP ветки `main`. Откройте папку, где рядом лежат `fly_big_black.py` и `requirements.txt`. В адресной строке Проводника введите `powershell` и нажмите Enter.
2. Один раз создайте окружение и установите зависимости. Для загрузки пакетов нужен интернет.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

3. Запустите муху этой командой. При последующих запусках достаточно повторить только её.

```powershell
.\.venv\Scripts\python.exe fly_big_black.py --evaluate --vision-fps 60 --memory-ms 0 --jump-boost 5.0 --cv-threads 2 --no-modulation
```

Флаг `--evaluate` запускает игру с сохранёнными весами. Чтобы продолжить обучение на своих попытках, уберите этот флаг.

## Как начать игру

1. Запустите osu!, выйдите из учётной записи для офлайн-игры и оставьте tosu работающим. Откройте [локальную проверку tosu](http://127.0.0.1:24050/json/v2). При работающей связке в браузере появится JSON с полями `beatmap` и `play`.
2. Вернитесь в окно osu!, выберите карту osu!standard и нужные моды. Скрипт распознаёт Hidden, Hard Rock и Nightcore через tosu. Для стандартного управления оставьте игровые клавиши **Z/X**.
3. Нажмите **F8** в активном окне osu! перед первыми нотами. В консоли появится `ARMED`. Если у карты уже есть оценки попаданий, начните попытку заново.
4. **F8** переключает управление между запуском и паузой. **F9** завершает скрипт. После прохода строка `Attempt` в консоли показывает точность и промахи.

## Если не запускается

| Что видно | Что сделать |
| --- | --- |
| Windows не находит `python` или открывает Microsoft Store | Включите **Add python.exe to PATH** в установщике Python и заново откройте PowerShell. |
| Ошибка `No module named ...` | В папке с `requirements.txt` выполните `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`, затем запустите скрипт через то же окружение. |
| `Paused: no osu! focus or tosu data` | Проверьте локальную страницу tosu, вернитесь в окно игры и нажмите **F8**. |
| `Log out of osu! first` | Выйдите из аккаунта osu!, вернитесь к карте и нажмите **F8**. |

## Где хранится память

В папке проекта `data/standard_v11_9/` находятся `policy.json` (выученные параметры), `plastic_*.npz` (веса нейросети) и `experience.json` (история попыток). Чтобы перенести обучение на другой компьютер, закройте скрипт и скопируйте эту папку целиком. Для старта с нуля распакуйте ZIP ветки `clean` в отдельную папку.
