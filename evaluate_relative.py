"""Compare models on raw features and additional within-query features."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from evaluate import FOLD_COUNT, query_split
from evaluate_mlp import bootstrap_gain_range, fit_mlp
from solution import (
    NDCG_LOSS,
    TRIPLE_WEIGHTS,
    add_query_features,
    blend_scores,
    fit_catboost,
    fit_lightgbm,
    load_training,
    ndcg_by_query,
)

def compare_triple(
    data: pd.DataFrame, raw: list[str], features: list[str]
) -> None:
    two_model_deltas = []
    three_model_deltas = []
    for fold in range(FOLD_COUNT):
        start = perf_counter()
        train, validation = query_split(data, fold)
        x_train = train[raw]
        x_validation = validation[raw]
        y_train, q_train = train["Label"], train["QueryId"]
        labels = validation["Label"].to_numpy()
        groups = validation["QueryId"].to_numpy()

        baseline = fit_catboost(x_train, y_train, q_train).predict(x_validation)
        catboost = fit_catboost(
            x_train, y_train, q_train,
            loss=NDCG_LOSS, iterations=800, learning_rate=0.05,
        ).predict(x_validation)
        mlp = fit_mlp(train, raw).predict(x_validation)
        lightgbm = fit_lightgbm(train, features).predict(validation[features])
        two = blend_scores((catboost, mlp), groups, (0.5, 0.5))
        three = blend_scores((catboost, mlp, lightgbm), groups, TRIPLE_WEIGHTS)

        base_ndcg = ndcg_by_query(labels, baseline, groups)
        two_ndcg = ndcg_by_query(labels, two, groups)
        three_ndcg = ndcg_by_query(labels, three, groups)
        two_model_deltas.append(two_ndcg - base_ndcg)
        three_model_deltas.append(three_ndcg - base_ndcg)
        print(
            f"fold={fold + 1}: baseline={base_ndcg.mean():.8f}, "
            f"two={two_ndcg.mean():.8f}, three={three_ndcg.mean():.8f}, "
            f"two_delta={two_model_deltas[-1].mean():+.8f}, "
            f"three_delta={three_model_deltas[-1].mean():+.8f}, "
            f"elapsed={perf_counter() - start:.2f}s",
            flush=True,
        )

    for name, deltas in (("two", two_model_deltas), ("three", three_model_deltas)):
        all_queries = np.concatenate(deltas)
        other_folds = np.concatenate(deltas[:-1])
        low, high = bootstrap_gain_range(other_folds)
        print(
            f"{name}: mean_delta_all={all_queries.mean():+.8f}, "
            f"mean_delta_without_tuning_fold={other_folds.mean():+.8f}, "
            f"bootstrap_n1500_p05={low:+.8f}, bootstrap_n1500_p95={high:+.8f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triple-cv", action="store_true")
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()

    data = load_training(args.data_dir)
    raw = [c for c in data if c not in {"QueryId", "Label"}]
    expanded = add_query_features(data, raw)
    features = [c for c in expanded if c not in {"QueryId", "Label"}]
    if args.triple_cv:
        compare_triple(expanded, raw, features)
        return
    train, validation = query_split(expanded)
    labels = validation["Label"].to_numpy()
    groups = validation["QueryId"].to_numpy()
    x_val = validation[features]
    print(f"features: {len(raw)} raw, {len(features) - len(raw)} added",
          flush=True)

    def report(name: str, prediction: np.ndarray, start: float) -> None:
        metric = ndcg_by_query(labels, prediction, groups).mean()
        print(
            f"{name}: nDCG@10={metric:.8f}; "
            f"elapsed={perf_counter() - start:.2f}s",
            flush=True,
        )

    start = perf_counter()
    lgbm = fit_lightgbm(train, features).predict(x_val)
    report("lightgbm_relative", lgbm, start)

    start = perf_counter()
    mlp = fit_mlp(train, features).predict(x_val)
    report("mlp_relative", mlp, start)

    start = perf_counter()
    catboost = fit_catboost(
        train[raw], train["Label"], train["QueryId"],
        loss=NDCG_LOSS, iterations=800, learning_rate=0.05,
    ).predict(validation[raw])
    report(
        "catboost+mlp_relative", blend_scores((catboost, mlp), groups, (0.5, 0.5)),
        start,
    )
    report(
        "catboost+lightgbm_relative",
        blend_scores((catboost, lgbm), groups, (0.5, 0.5)),
        start,
    )


if __name__ == "__main__":
    main()
