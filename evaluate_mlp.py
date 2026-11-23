"""Evaluate a CPU pairwise MLP, optionally blended with CatBoost."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from evaluate import FOLD_COUNT, query_split
from solution import (
    BATCH_QUERIES,
    NDCG_LOSS,
    _delta_ndcg_loss,
    _log_features,
    _pack_queries,
    blend_scores,
    fit_catboost,
    load_training,
    ndcg_by_query,
)


SEED = 0
EPOCHS = 40


def _make_model(feature_count: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(feature_count, 128),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(64, 1),
    )


@dataclass
class PairwiseRanker:
    model: nn.Sequential
    center: np.ndarray
    scale: np.ndarray

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        values = _log_features(features)
        values -= self.center
        values /= self.scale
        self.model.eval()
        with torch.inference_mode():
            return self.model(torch.from_numpy(values)).squeeze(-1).numpy()


def fit_mlp(
    train: pd.DataFrame,
    features: list[str],
    on_checkpoint: Callable[[int, PairwiseRanker], None] | None = None,
) -> PairwiseRanker:
    torch.set_num_threads(8)
    torch.manual_seed(SEED)
    shuffled = torch.Generator().manual_seed(SEED)
    x_train = _log_features(train[features])
    center = x_train.mean(axis=0)
    scale = x_train.std(axis=0).clip(min=1e-6)
    x_train -= center
    x_train /= scale
    train_x = torch.from_numpy(x_train)
    rows, valid, gains, discounts = _pack_queries(
        train["Label"].to_numpy(), train["QueryId"].to_numpy()
    )
    ideal = gains.sort(dim=1, descending=True).values @ discounts
    model = _make_model(len(features))
    ranker = PairwiseRanker(model, center, scale)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-4
    )
    for epoch in range(1, EPOCHS + 1):
        model.train()
        group_order = torch.randperm(len(rows), generator=shuffled)
        for batch in group_order.split(BATCH_QUERIES):
            is_doc = valid[batch]
            prediction = model(train_x[rows[batch][is_doc]]).squeeze(-1)
            padded = prediction.new_zeros(is_doc.shape)
            scores = padded.masked_scatter(is_doc, prediction)
            loss = _delta_ndcg_loss(
                scores, gains[batch], is_doc, discounts, ideal[batch]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if on_checkpoint is not None and epoch % 5 == 0:
            on_checkpoint(epoch, ranker)
    return ranker


def _ensemble_scores(
    train: pd.DataFrame,
    features: list[str],
    x_validation: pd.DataFrame,
    groups: np.ndarray,
) -> dict[str, np.ndarray]:
    mlp = fit_mlp(train, features).predict(x_validation)
    catboost = fit_catboost(
        train[features], train["Label"], train["QueryId"],
        loss=NDCG_LOSS, iterations=800, learning_rate=0.05,
    ).predict(x_validation)
    return {
        "mlp": mlp,
        "catboost": catboost,
        "blend": blend_scores((catboost, mlp), groups, (0.5, 0.5)),
    }


def bootstrap_gain_range(deltas: np.ndarray) -> tuple[float, float]:
    """Return the fifth and 95th percentiles for samples of 1,500 queries."""
    draws = np.random.default_rng(0).choice(deltas, size=(5000, 1500))
    low, high = np.quantile(draws.mean(axis=1), [0.05, 0.95])
    return float(low), float(high)


def _confirm(data: pd.DataFrame) -> None:
    features = [c for c in data.columns if c not in {"QueryId", "Label"}]
    deltas = []
    for fold in range(FOLD_COUNT - 1):
        start = perf_counter()
        train, validation = query_split(data, fold)
        x_validation = validation[features]
        labels = validation["Label"].to_numpy()
        groups = validation["QueryId"].to_numpy()
        baseline = fit_catboost(
            train[features], train["Label"], train["QueryId"]
        ).predict(x_validation)
        blend = _ensemble_scores(train, features, x_validation, groups)["blend"]
        base_ndcg = ndcg_by_query(labels, baseline, groups)
        blend_ndcg = ndcg_by_query(labels, blend, groups)
        diff = blend_ndcg - base_ndcg
        deltas.append(diff)
        print(
            f"fold={fold + 1}: queries={len(diff)}, "
            f"baseline={base_ndcg.mean():.8f}, blend={blend_ndcg.mean():.8f}, "
            f"delta={diff.mean():+.8f}, elapsed={perf_counter() - start:.2f}s",
            flush=True,
        )

    deltas = np.concatenate(deltas)
    low, high = bootstrap_gain_range(deltas)
    print(
        f"confirm: queries={len(deltas)}, mean_delta={deltas.mean():+.8f}, "
        f"bootstrap_n1500_p05={low:+.8f}, bootstrap_n1500_p95={high:+.8f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--blend", action="store_true", help="blend on the tuning fold")
    mode.add_argument("--confirm", action="store_true", help="verify on the other folds")
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()

    data = load_training(args.data_dir)
    if args.confirm:
        _confirm(data)
        return
    train, validation = query_split(data)
    columns = [c for c in train.columns if c not in {"QueryId", "Label"}]
    x_validation = validation[columns]
    labels = validation["Label"].to_numpy()
    groups = validation["QueryId"].to_numpy()
    start = perf_counter()

    def report(epoch: int, ranker: PairwiseRanker) -> None:
        scores = ranker.predict(x_validation)
        metric = ndcg_by_query(labels, scores, groups).mean()
        print(
            f"epoch={epoch}: nDCG@10={metric:.8f}; "
            f"elapsed={perf_counter() - start:.2f}s", flush=True,
        )

    if not args.blend:
        fit_mlp(train, columns, on_checkpoint=report)
        return

    scores = _ensemble_scores(train, columns, x_validation, groups)
    for name, prediction in scores.items():
        metric = ndcg_by_query(labels, prediction, groups).mean()
        print(f"{name}: nDCG@10={metric:.8f}", flush=True)


if __name__ == "__main__":
    main()
