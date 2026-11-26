# GigaAM v3 ASR (`deerayltd/asr`) на GPU

Сервис распознавания речи GigaAM v3 e2e: HTTP-транскрипция, WebSocket-стриминг,
`/health`, `/readyz`, `/metrics`.

Проверено на этой машине (образ `gigaam-asr:cuda12`, CUDA 12.9 + ONNX Runtime 1.25.1):

| Карта | Устройство | Результат |
|---|---|---|
| Tesla V100-SXM2-16GB | `sm_70`, драйвер 580.178.04 | работает, 2.5 ГиБ на карте, RTF 0.048 (CTC) / 0.061 (RNN-T) |
| GeForce RTX 3060 | `sm_86` | работает (официальный образ CUDA 13 тоже) |

## Почему два образа

Официальный `deerayltd/asr:0.1.1-cuda` собран на CUDA 13.0.2 + ONNX Runtime `gpu_cuda13`.
CUDA 13 не содержит кода для Volta, поэтому на V100 он падает:

```
CUBLAS failure 8: the function requires an architectural feature absent from the device
expr=cublasCreate(&cublas_handle_)
```

`Dockerfile.cuda12` собирает локальный образ: берёт готовый `asr-serve` и лицензии из
официального образа, а GPU-часть ставит на CUDA 12.9 + ONNX Runtime 1.25.1 (последняя
сборка ORT под CUDA 12 в PyPI). Работает на обеих картах, поэтому это вариант по умолчанию.

## Файлы

| Файл | Назначение |
|---|---|
| `docker-compose.yml` | `asr` — локальный образ CUDA 12 (обе карты); `asr-cuda13` — профиль `cuda13`, официальный образ (только sm_75+); `asr-cpu` — профиль `cpu` |
| `Dockerfile.cuda12` | образ на CUDA 12.9 + ORT CUDA 12 (нужен `vendor/ort-cuda12`) |
| `.env` | `GPU_DEVICE` (0 = RTX 3060, 1 = Tesla V100), порт, лимиты, политика CUDA |
| `asr.env` | отпечатки CUDA-графа (`verified`), необязательные настройки |
| `asr.env.example` | шаблон для `asr.env` |
| `fetch-all.sh` | образы, модель, ONNX Runtime, сборка образа; на хост ничего не ставит |
| `tools/fetch_model.py` | загрузка ONNX-экспортов (HF `istupakov/gigaam-v3-onnx`, MIT) |
| `tools/make_package.py` | `config.kv`, `stft_window.f32`, `mel_fbank.f32`, vocab → `./model` |
| `tools/extract_ort.py` | распаковка нативных библиотек ORT из wheel → `./vendor/ort-cuda12` |

## Запуск

```sh
./fetch-all.sh                    # ~5 ГБ: модель, CUDA 12.9 base, ORT, сборка образа
docker compose up -d              # карта из GPU_DEVICE (.env), по умолчанию 1 = Tesla V100
docker compose ps                 # STATUS = Up
curl -s http://127.0.0.1:8080/readyz
```

Транскрипция:

```sh
curl --data-binary @audio.wav 'http://127.0.0.1:8080/v1/transcribe?model=ctc&words=true'
curl --data-binary @audio.wav 'http://127.0.0.1:8080/v1/transcribe?model=rnnt&words=true'
```

`model` = `ctc` (быстрее) или `rnnt` (в пакете лежат e2e-экспорты с пунктуацией).
Порт слушается только на `127.0.0.1`: у сервиса нет аутентификации. Логи: `docker compose logs -f asr`.

Официальный образ (только для RTX 3060, ONNX Runtime 1.29):

```sh
docker compose --profile cuda13 up -d asr-cuda13
```

## Выбор карты

Выбор делается через `device_ids` в `docker-compose.yml`: в контейнер попадает только
нужная карта и нумеруется как 0, поэтому в контейнере стоит `CUDA_VISIBLE_DEVICES=0`.

Так сделано потому, что вариант «видны все GPU + `CUDA_VISIBLE_DEVICES=1`» на этой машине
не работает: ONNX Runtime проигнорировал переменную и занял GPU 0 (RTX 3060). Проверка:

```sh
docker compose exec asr nvidia-smi -L     # должна быть только выбранная карта
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
```

## Клиенты: микрофон → сервис

`clients/record_transcribe_http.py`, `clients/record_stream_ws.py`,
`clients/stream_continuous.py` и `clients/transcribe_file.py` — самостоятельные скрипты
на стандартной библиотеке
(запись делает `parecord`/`pw-record`/`arecord`): 6 секунд с микрофона в
`POST /v1/transcribe`, тот же звук в `WS /v1/stream` и непрерывное распознавание
до Ctrl-C с печатью слов по мере готовности.
Подробности — в [clients/README.md](clients/README.md).

```sh
python3 clients/record_transcribe_http.py --list          # источники записи
python3 clients/record_transcribe_http.py --seconds 6
python3 clients/record_stream_ws.py --seconds 6 --verbose
python3 clients/stream_continuous.py --tail      # непрерывно, до Ctrl-C
python3 clients/transcribe_file.py audio.mp3     # mp3 -> audio.mp3.txt
```

## Model package (что внутри `./model`)

Образ не содержит модели; `./model` монтируется только для чтения в `/app/model`.

* `config.kv` — 36 обязательных ключей, включая `rnnt.decoder_fp16` и `rnnt.joint_fp16`
  (без них 0.1.1 отказывается стартовать: `required key ... is missing`);
* `stft_window.f32` — периодическое окно Ханна, 320 значений;
* `mel_fbank.f32` — HTK-мел без нормы, форма `[161, 64]` (частотные бины первыми);
* `vocab_ctc.txt` (257 строк, `<blk>` = 256), `vocab_rnnt.txt` (1025 строк, `<blk>` = 1024);
* имена тензоров из самих графов: `features,feature_lengths → log_probs`,
  `audio_signal,length → encoded,encoded_len`, `x,h.1,c.1 → dec,h,c`, `enc,dec → joint`;
* `rnnt.out_dim=768` — `d_model` выхода RNN-T-энкодера (сверяется по форме), не размер словаря.

FP16-графов нет: ключи `*.encoder_fp16io32` и `rnnt.*_fp16` указывают на fp32-файлы,
поэтому `ASR_CTC_PRECISION`/`ASR_RNNT_PRECISION` переключать нельзя.

## Отпечатки CUDA (`verified`)

В `asr.env` закреплены отпечатки размещения графа для ролей `ctc` и `rnnt` (они не зависят
от карты и версии CUDA — совпали на обоих образах). `.env` ставит
`ASR_CUDA_ASSIGNMENT_POLICY=verified`, сервис сверяет их при каждом старте. После смены
пакета модели, графа, драйвера или карты старт откажет; тогда:

```sh
# .env: ASR_CUDA_ASSIGNMENT_POLICY=allow-unverified, закомментировать оба SHA в asr.env
docker compose up -d --force-recreate asr
docker compose logs asr | grep observed_fingerprint
# вписать новые SHA в asr.env, вернуть verified
```

Пустые значения недопустимы: ненужные ключи держи закомментированными.
