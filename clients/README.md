# Клиенты: микрофон → GigaAM

Два самостоятельных консольных скрипта, только стандартная библиотека Python
(3.10+). Запись выполняет системный рекордер: `parecord`, `pw-record` или `arecord`
(что найдётся первым). Ничего устанавливать не нужно.

| Файл | Метод | Что делает |
|---|---|---|
| `record_transcribe_http.py` | `POST /v1/transcribe` | пишет WAV 16 кГц моно, отправляет целиком, печатает JSON с текстом, словами и RTF |
| `record_stream_ws.py` | `WS /v1/stream` | пишет WAV, отправляет его кусками по 100 мс (pcm16), печатает промежуточные гипотезы и финальный текст |
| `stream_continuous.py` | `WS /v1/stream` | непрерывное распознавание с микрофона до Ctrl-C: слова печатаются сразу, как только становятся стабильными |
| `transcribe_file.py` | `POST /v1/transcribe` | mp3/любой файл сервиса -> текст рядом с исходником: `track.mp3` → `track.mp3.txt`; длинные файлы режет по кадрам MP3 |

## Быстрый старт

```sh
# 6 секунд с микрофона по умолчанию, батч-транскрипция
python3 clients/record_transcribe_http.py

# то же через WebSocket-стриминг (видно, как гипотеза меняется по ходу речи)
python3 clients/record_stream_ws.py

# какой микрофон используется и какие есть
python3 clients/record_transcribe_http.py --list

# выбрать USB-микрофон и длительность
python3 clients/record_transcribe_http.py \
  --device alsa_input.usb-Generalplus_Usb_Audio_Device-00.mono-fallback --seconds 10
```

## Файлы: mp3 -> .txt

```sh
python3 clients/transcribe_file.py audio.mp3                    # -> audio.mp3.txt
python3 clients/transcribe_file.py ~/Music/*.mp3 --model rnnt --words
python3 clients/transcribe_file.py long.mp3 --chunk-sec 300     # части по 5 минут
python3 clients/transcribe_file.py audio.mp3 --replace-ext      # audio.txt вместо audio.mp3.txt
python3 clients/transcribe_file.py audio.mp3 --overwrite
```

Сервис декодирует mp3/flac/ogg/opus/wav сам, поэтому ffmpeg не нужен. Имя результата —
исходное имя с добавленным `.txt` (`--replace-ext` меняет расширение). Файлы больше
~60 МиБ (лимит тела запроса 64 МиБ) автоматически режутся по границам MP3-кадров
(разбор заголовков MPEG Layer III, битые участки пропускаются ресинхронизацией),
части транскрибируются по очереди, тексты складываются в один файл по строкам.
`--words` добавляет внизу слова с таймингами, уже сдвинутыми на начало части.

## Непрерывный режим

```sh
python3 clients/stream_continuous.py            # говорить в микрофон, Ctrl-C — стоп
python3 clients/stream_continuous.py --tail     # плюс "… нестабильный хвост" в stderr
python3 clients/stream_continuous.py --silence-ms 2000   # длиннее паузы -> реже режет фразы
```

Микрофон читается непрерывно (`parecord --raw` в pipe), кадры по 100 мс уходят в
WebSocket, стабильные слова сразу печатаются в stdout отдельными строками. По Ctrl-C
скрипт отправляет `{"type":"end"}`, дочитывает финальные события, дописывает остаток
текста и закрывает соединение. `--file audio.wav` стримит файл (для проверки без микрофона).

## Полезные ключи

Общие: `--url` (по умолчанию `http://127.0.0.1:8080`), `--seconds`, `--device`,
`--list`, `--file` (взять готовый файл вместо записи), `--save` (сохранить запись).

`record_transcribe_http.py`: `--model ctc|rnnt` (rnnt даёт пунктуацию, в пакете лежат
e2e-экспорты), `--words` (слова с таймингами).

`record_stream_ws.py`: `--emit words|turns|both`, `--fast` (не ждать реального времени),
`--verbose` (печатать все события сервера: `words`, `stable`, `final`, `end`).

Пример с готовым файлом (удобно проверять без микрофона):

```sh
python3 clients/record_transcribe_http.py --file audio.wav --model rnnt --words
python3 clients/record_stream_ws.py --file audio.wav --fast --verbose
```

## Что учитывать

- Запись идёт в 16 кГц моно PCM16 — это же значение уходит в `rate`/`fmt` при апгрейде WS.
- В WS-режиме объем одного кадра ограничен 16 МиБ, поэтому аудио режется на куски по 100 мс.
- Стриминг использует только CTC (`model=ctc`): RNN-T в `/v1/stream` не поддерживается.
- Времена в ответах — по часам записи, в секундах.
- Сервер отдаёт слова без пробелов (`{"text":"Если"}, {"text":"не"}...`), поэтому скрипт
  сам вставляет пробелы: не перед `.,!?:;)»` и не после `([«`.
- Сравнить поток и батч на одной записи: `--save rec.wav`, затем
  `record_transcribe_http.py --file rec.wav` и `record_stream_ws.py --file rec.wav --fast`.
  Если поток «рвёт» слова, помогает `--emit both` и увеличение `silence_ms`
  (по умолчанию 1200 мс): тишина раньше закрывает фразу.
- Если `text` пустой, а `duration_sec` нормальный — микрофон молчит (проверь громкость
  в `pavucontrol` и источник из `--list`).
