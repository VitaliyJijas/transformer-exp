# Эксперименты с корпусом и обучением Transformer

Проект проверяет, влияет ли дедупликация корпуса на perplexity GPT‑2 при одинаковом числе обучающих токенов. Отдельный эксперимент сравнивает перенос весов из четырёхслойной модели в шестислойную с обучением такой же шестислойной модели с нуля.

## Результаты пилотных прогонов

| Прогон | Токены обучения модели | Токены обучения источника | Perplexity на тесте ↓ | Токенов/с | Пиковый RSS, МиБ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 слоя, базовый корпус | 262 144 | 0 | 407,43 | 24 231 | 364 |
| 4 слоя, после дедупликации | 262 144 | 0 | 414,85 | 24 830 | 364 |
| 4 слоя, контрольный корпус с 256 добавленными копиями | 262 144 | 0 | 410,52 | 23 443 | 365 |
| 6 слоёв с нуля | 262 144 | 0 | 415,28 | 18 592 | 369 |
| 6 слоёв, перенос из 4 | 262 144 | 262 144 | 285,89 | 18 832 | 370 |
| 6 слоёв с нуля, полный бюджет переноса | 524 288 | 0 | 286,53 | 16 091 | 371 |

Из 1 280 статей очистку прошли 1 276. В обучающей части нашлась одна пара документов с Jaccard 0,85 при пороге 0,8. Дедупликация сократила число документов с 1 022 до 1 021. В базовом прогоне среди 4 096 выбранных окон оказалось 0 токенов из удалённого документа. После упаковки и выборки между вариантами не совпало ни одного полного обучающего окна. Этот прогон проверяет работу конвейера. Данных для оценки эффекта дедупликации на естественном срезе недостаточно.

В контрольный набор добавлены 256 точных копий обучающих документов. Он сохранил прежний токенизатор и те же файлы дедуплицированного обучения, валидации и теста. В базовом прогоне на удаляемые документы пришлось 51 276 из 262 144 целевых токенов (19,6%). Один seed и отдельно сформированные обучающие окна дают наблюдение для этой выборки.

В таблице приведены исходные оценки на первых 16 384 тестовых токенах, затронувших 12 из 127 документов. Повторная оценка тех же чекпойнтов на всех 280 832 упакованных тестовых токенах дала perplexity 412,15 для базового корпуса, 417,98 после дедупликации и 413,39 для базового корпуса с добавленными копиями.

Перенос использует эмбеддинги, первые четыре блока и финальную нормализацию исходной модели. Два новых блока имеют ту же начальную инициализацию, что в шестислойном прогоне с нуля. Обучение источника заняло 10,56 с, шестислойный этап 13,92 с. При полном бюджете в 524 288 токенов результаты близки и на срезе, и на полном тесте. На полном тесте perplexity равна 281,07 при переносе и 281,28 при обучении с нуля. На правом графике ось X учитывает токены шестислойного этапа. Числа отражают измерения на CPU в четырёх потоках. RSS включает память процесса, а скорость учитывает шаги оптимизатора и подготовку батчей.

![Perplexity на валидации при обучении на двух версиях корпуса и при переносе весов](reports/validation.png)

[Манифесты и метрики прогонов](reports/results.json).

## Как устроен конвейер

1. `fetch` сохраняет полный текст статей, URL и ID из снимка 2023‑11‑01. Загрузка через Dataset Viewer проверяет ревизию и хеши всех 21 Parquet-шарда, отклоняет усечённый текст и записывает смещения, лицензию и SHA‑256 выборки. [Снимок русской Википедии](https://huggingface.co/datasets/wikimedia/wikipedia/tree/727c5c336521d6b3a47873b029630de3bfd89b97/20231101.ru)
2. `prepare` нормализует Unicode и пробелы, удаляет короткие документы и находит точные копии по хешу текста. Для близких дублей он считает Jaccard по хешам словесных триграмм, используя префиксный фильтр для отбора кандидатов. Связные группы делятся между train, validation и test. Базовый train сохраняет все документы своих групп. В дедуплицированном train и общих holdout-файлах остаётся по одному представителю группы.
3. `pack` один раз обучает byte-level BPE на дедуплицированном train, добавляет EOS между документами и сохраняет контексты без паддинга. Соседние блоки перекрываются на один токен, чтобы сохранить цель на границе. Неполный хвост каждого набора учитывается в манифесте. Обе модели используют тот же токенизатор, размер контекста и количество целевых токенов.
4. `experiment` запускает отдельные процессы обучения. PyTorch считает next-token cross-entropy, perplexity, скорость и пиковую память. Основной прогон оценивает последние чекпойнты на одних и тех же 16 384 тестовых токенах. Сохраняются кривые валидации, конфигурации, веса Safetensors и контрольные суммы.

## Воспроизведение

Python 3.12. Команды запускаются из папки проекта. Ниже CPU-конфигурация PowerShell, использованная для отчёта.

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements-dev.txt
& $py -m pytest -q

& $py -m ru_transformer fetch --limit 1280 --out data/wiki-1280
& $py -m ru_transformer prepare --source data/wiki-1280 --out data/wiki-1280-local
& $py -m ru_transformer pack --corpus data/wiki-1280-local --out data/wiki-1280-packed --context 64 --vocab-size 2048

$settings = @('--device','cpu','--hidden-size','64','--eval-every','128','--eval-blocks','256','--threads','4')
& $py -m ru_transformer experiment --packed data/wiki-1280-packed --out runs/wikipedia --tokens 262144 @settings
& $py -m ru_transformer train --packed data/wiki-1280-packed --out runs/scratch-6l-total-budget --variant dedup --layers 6 --tokens 524288 @settings

& $py -m ru_transformer stress-corpus --source data/wiki-1280 --corpus data/wiki-1280-local --out data/wiki-copies --copies 256
& $py -m ru_transformer prepare --source data/wiki-copies --out data/wiki-copies-local
& $py -m ru_transformer pack --corpus data/wiki-copies-local --out data/wiki-copies-packed --context 64 --vocab-size 2048
& $py -m ru_transformer experiment --packed data/wiki-copies-packed --out runs/controlled --dedup-only --tokens 262144 @settings
```

Существующий каталог результата можно использовать как вход следующего шага. Для нового прогона укажите новый `--out`. Можно подать свой JSONL или Parquet с полями `id`, `text` и необязательными `title`, `url`. Чтобы загрузить первые строки из конкретных шардов снимка, используйте `fetch --transport parquet --shards 0 5 10 15 20`. `--help` показывает параметры каждой команды.

## PySpark

На 1 280 статьях локальный конвейер и Spark дали совпадающие SHA‑256 для всех четырёх Parquet-файлов.

Spark выполняет нормализацию документов, поиск точных копий, префиксное соединение триграмм и проверку Jaccard. Python собирает связные компоненты и записывает стабильные Parquet-файлы для ограниченного исследовательского среза. Для запуска используется Linux или WSL с Java 17 и окружением Python проекта. [Установка PySpark 4.0.1](https://spark.apache.org/docs/4.0.1/api/python/getting_started/install.html)

```bash
python -m pip install -r requirements-spark.txt
python -m ru_transformer prepare --engine spark --source data/wiki-1280 --out data/wiki-1280-spark
```

## DDP

В проверочном прогоне на двух процессах обработано 32 разных блока за четыре шага. SHA‑256 обученных весов совпала между процессами.

Прогон на двух CPU-процессах использует Gloo и `DistributedSampler`. В JSON по каждому rank есть номера блоков и loss. Общий отчёт проверяет отсутствие повторных блоков и совпадение весов после обновлений. Для PyTorch 2.8 запускайте эту команду в Linux или WSL. [Обсуждение поддержки Gloo на Windows](https://github.com/pytorch/pytorch/issues/150381)

```bash
python -m ru_transformer ddp --packed data/wiki-1280-packed --out runs/ddp --processes 2
```

## Инференс

`bench` измеряет p50 и p95 времени обработки батча и суммарное число сгенерированных токенов в секунду. Для каждого размера батча один раз прогревает модель и затем генерирует ровно 16 токенов на запрос. Чекпойнт для сравнения движков имеет две головы по 32 канала на слой, что поддерживает CPU-ядро внимания vLLM. Эта конфигурация обучена на том же корпусе с тем же токенизатором.

```powershell
& $py -m ru_transformer train --packed data/wiki-1280-packed --out runs/serving-6l --variant dedup --layers 6 --heads 2 --tokens 262144 @settings
& $py -m ru_transformer bench --backend transformers --device cpu --checkpoint runs/serving-6l/checkpoint --out runs/bench-transformers
```

Для vLLM на CPU в Linux или WSL нужны отдельный Python-пакет и библиотека libnuma. В Arch Linux она входит в [пакет numactl](https://archlinux.org/packages/extra/x86_64/numactl/). [Установка CPU-сборки vLLM](https://docs.vllm.ai/en/v0.17.1/getting_started/installation/cpu/)

```bash
uv venv --python 3.12 .local/vllm-cpu
source .local/vllm-cpu/bin/activate
uv pip install 'https://github.com/vllm-project/vllm/releases/download/v0.17.1/vllm-0.17.1%2Bcpu-cp38-abi3-manylinux_2_35_x86_64.whl' --torch-backend cpu
iomp=$(find "$VIRTUAL_ENV" -name libiomp5.so -print -quit)
if [ -n "$iomp" ]; then
    export LD_PRELOAD="$iomp"
fi
python -m ru_transformer bench --backend vllm --device cpu --checkpoint runs/serving-6l/checkpoint --out runs/bench-vllm-cpu
python -m ru_transformer bench --backend transformers --device cpu --checkpoint runs/serving-6l/checkpoint --out runs/bench-transformers-linux-cpu
```

Для CUDA в отдельном Linux-окружении установите `vllm==0.10.2` и `transformers==4.55.4`. Команда `bench --backend vllm --device cuda` использует тот же чекпойнт. [Поддержка GPT‑2 в vLLM 0.10.2](https://docs.vllm.ai/en/v0.10.2/models/supported_models.html)

### Замеры в WSL на Intel Core i3‑12100

Оба движка использовали один чекпойнт в FP32. Для каждого размера батча выполнено восемь замеров.

| Движок | Размер батча | p50, мс | p95, мс | Выходных токенов/с |
| --- | ---: | ---: | ---: | ---: |
| vLLM 0.17.1+cpu | 1 | 34,10 | 37,96 | 463,73 |
| vLLM 0.17.1+cpu | 4 | 43,51 | 52,85 | 1 432,36 |
| vLLM 0.17.1+cpu | 8 | 45,68 | 49,44 | 2 780,14 |
| Transformers 4.57.6 | 1 | 28,05 | 39,47 | 530,18 |
| Transformers 4.57.6 | 4 | 98,99 | 120,17 | 616,13 |
| Transformers 4.57.6 | 8 | 99,85 | 107,01 | 1 274,79 |
