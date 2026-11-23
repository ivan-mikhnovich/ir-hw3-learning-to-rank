"""Score CatBoost baseline and candidate models on held-out queries."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from solution import NDCG_LOSS, fit_catboost, load_training, ndcg_by_query


SPLIT_SEED = 42
FOLD_COUNT = 5


def query_split(
    data: pd.DataFrame, fold: int = FOLD_COUNT - 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    query_ids = np.unique(data["QueryId"])
    shuffled = np.random.default_rng(SPLIT_SEED).permutation(query_ids)
    folds = np.array_split(shuffled, FOLD_COUNT)
    is_validation = data["QueryId"].isin(folds[fold])
    return data.loc[~is_validation], data.loc[is_validation]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", action="store_true", help="compare two longer runs")
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()

    train, validation = query_split(load_training(args.data_dir))
    print(f"train: {train['QueryId'].nunique()} queries, {len(train)} rows; "
          f"validation: {validation['QueryId'].nunique()} queries, {len(validation)} rows",
          flush=True)

    features = [column for column in train.columns if column not in {"QueryId", "Label"}]
    train_features = train[features]
    validation_features = validation[features]
    labels = validation["Label"].to_numpy()
    groups = validation["QueryId"].to_numpy()
    if args.candidates:
        losses = ("YetiRank", NDCG_LOSS)
        iterations, learning_rate = 1000, 0.05
    else:
        losses = ("YetiRank",)
        iterations, learning_rate = 200, None

    for loss in losses:
        start = perf_counter()
        model = fit_catboost(
            train_features, train["Label"], train["QueryId"],
            loss=loss, iterations=iterations, learning_rate=learning_rate,
        )
        print(f"{loss}: features={len(features)}, fit={perf_counter() - start:.2f}s", flush=True)
        predictions = model.staged_predict(validation_features, eval_period=200)
        for trees, scores in enumerate(predictions, start=1):
            estimate = ndcg_by_query(labels, scores, groups).mean()
            print(f"trees={trees * 200}: nDCG@10={estimate:.8f}", flush=True)


if __name__ == "__main__":
    main()
