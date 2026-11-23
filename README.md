# ДЗ 3. Обучение ранжированию

Автор: **Иван Михнович**. Kaggle: [ivanmikhnovich](https://www.kaggle.com/ivanmikhnovich).
[Соревнование](https://www.kaggle.com/competitions/learning-to-rank-homework-vk-ir-hse-fall-2026) ·
[условия задания](https://github.com/RuslanAllayarov/ir-course-hse-2026/tree/main/homeworks/hw3-learning-to-rank).

Публичный nDCG@10 — **0.62673**, сабмишн **58790523**, статус `COMPLETE`.
Это **+0.01052** к публичному бейзлайну **0.61621**. Приватная оценка пока скрыта.

На пяти локальных фолдах итоговый ансамбль дал **0.62385** против **0.61608**
у того же бейзлайна и улучшил его на каждом фолде.

## Запуск

Нужны Linux x86-64, Python 3.12 и файлы соревнования `train.csv` и `test.csv`.
`PATH-TO-DATA` — каталог с этими файлами. Из каталога распакованного архива:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
./solution.py --train --model_file=model.bin PATH-TO-DATA
./solution.py --model_file=model.bin --submission_file=submission.csv PATH-TO-DATA
```

Обучение читает `train.csv` и сохраняет все три модели в `model.bin`.
Генерация читает `model.bin` и `test.csv`, пишет CSV `ObjectId,Score`
для всех 94 633 объектов в исходном порядке. GPU, размеченный `test.csv`
и заранее обученные веса для запуска не нужны.

Проверка из распакованного ZIP в новом venv на AMD Ryzen 9 5950X (Linux,
Python 3.12.14): обучение — **83.58 с**, пик RSS — **1 815 960 KiB**;
генерация CSV — **3.00 с**. SHA-256 проверенного `submission.csv`:

```text
7a4232b6fc6e9f9de79a8b62fc7afeed8ca9d884911fad3abf2a65804156af1f
```

## Метод

Скоры моделей стандартизируются отдельно внутри каждого `QueryId`, затем
объединяются с весами **25% / 50% / 25%**:

- **CatBoost**: исходные 67 признаков, `YetiRank:mode=NDCG;top=10;dcg_type=Exp;dcg_denominator=LogPosition`,
  800 деревьев, `learning_rate=0.05`.

- **Pairwise MLP**: исходные признаки, знаковый `log1p`, центрирование и масштабирование
  по обучающим строкам. Сеть `67 → 256 → 256 → 128 → 64 → 1`, LayerNorm, ReLU,
  dropout `0.15`, AdamW (`lr=0.001`, `weight_decay=0.0001`), 64 запроса на батч.
  Вес пары — модуль изменения nDCG@10 при перестановке. Лучшую эпоху выбираем
  на 10% train-запросов (`seed=43`). Максимум — 120 эпох, остановка после десяти
  эпох без улучшения. Затем переобучаем сеть с нуля на всём train до выбранной эпохи.

- **LightGBM**: LambdaMART, 1 000 деревьев, `learning_rate=0.03`, `num_leaves=31`,
  `min_data_in_leaf=50`, `lambda_l2=3`, `bagging_fraction=0.85`, `bagging_freq=1`,
  `feature_fraction=0.85`, `label_gain=[0, 1, 3, 7]`, `lambdarank_truncation_level=13`.
  К исходным признакам добавляются 78 рангов и отклонений от среднего внутри запроса.

Seed обучения каждой модели — `0`. `QueryId` задаёт группы, а `ObjectId`
попадает только в выходной CSV. Внешних данных и разметки нет.

## Архив

`make archive` собирает `hw3_Mikhnovich.zip`: только `README.md`,
`solution.py` и `requirements.txt`. Данные, веса и CSV в архив не входят.
Эксперименты и проверки описаны в [REPORT.md](https://github.com/ivan-mikhnovich/ir-hw3-learning-to-rank/blob/main/REPORT.md).
