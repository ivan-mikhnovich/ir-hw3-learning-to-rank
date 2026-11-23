#!/usr/bin/env python
# ДЗ 3. Ансамбль для ранжирования документов.
#
# Обучение:  ./solution.py --train --model_file=model.bin PATH-TO-DATA
# Сабмишн:   ./solution.py --model_file=model.bin --submission_file=submission.csv PATH-TO-DATA

import argparse
from dataclasses import dataclass
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRanker
from lightgbm import Booster, Dataset
from lightgbm import train as train_booster
from torch import Tensor, nn
from torch.nn import functional as F


CUTOFF = 10
BATCH_QUERIES = 64
NDCG_LOSS = "YetiRank:mode=NDCG;top=10;dcg_type=Exp;dcg_denominator=LogPosition"

def load_training(data_dir: Path) -> pd.DataFrame:
    data = pd.read_csv(data_dir / "train.csv")
    if not data["QueryId"].is_monotonic_increasing:
        data.sort_values("QueryId", kind="stable", inplace=True)
    return data


def ndcg_by_query(
    labels: np.ndarray, scores: np.ndarray, query_ids: np.ndarray
) -> np.ndarray:
    """Return exponential-gain nDCG@10 for contiguous query groups."""
    gains = np.exp2(labels) - 1.0
    discounts = 1.0 / np.log2(np.arange(2, CUTOFF + 2))
    boundaries = np.r_[0, np.flatnonzero(query_ids[1:] != query_ids[:-1]) + 1, len(query_ids)]
    values = np.zeros(len(boundaries) - 1)
    for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        group_gains = gains[start:end]
        k = min(CUTOFF, end - start)
        ideal = np.sort(group_gains)[::-1][:k] @ discounts[:k]
        if ideal > 0:
            # Stable sorting breaks score ties by input order.
            order = np.argsort(-scores[start:end], kind="stable")[:k]
            values[index] = group_gains[order] @ discounts[:k] / ideal
    return values


def fit_catboost(
    x: pd.DataFrame,
    labels: pd.Series,
    groups: pd.Series,
    *,
    loss: str = "YetiRank",
    iterations: int = 200,
    learning_rate: float | None = None,
) -> CatBoostRanker:
    model = CatBoostRanker(
        loss_function=loss, iterations=iterations, learning_rate=learning_rate,
        random_seed=0, verbose=False, allow_writing_files=False,
    )
    return model.fit(x, labels, group_id=groups)


def _log_features(frame: pd.DataFrame) -> np.ndarray:
    values = frame.to_numpy(dtype=np.float32)
    return np.copysign(np.log1p(np.abs(values)), values)


def _pack_queries(
    labels: np.ndarray, groups: np.ndarray
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    changes = np.flatnonzero(groups[1:] != groups[:-1]) + 1
    boundaries = np.r_[0, changes, len(groups)]
    lengths = np.diff(boundaries)
    positions = torch.arange(int(lengths.max()))
    valid = positions < torch.from_numpy(lengths)[:, None]
    offsets = torch.from_numpy(boundaries[:-1])[:, None]
    rows = (offsets + positions).masked_fill(~valid, 0)
    flat_gains = torch.from_numpy(np.exp2(labels.astype(np.float32)) - 1)
    gains = flat_gains[rows].masked_fill(~valid, 0)
    discounts = torch.where(positions < CUTOFF, 1 / torch.log2(positions + 2), 0)
    return rows, valid, gains, discounts


def _delta_ndcg_loss(
    scores: Tensor,
    gains: Tensor,
    valid: Tensor,
    discounts: Tensor,
    ideal: Tensor,
) -> Tensor:
    """Weight each pair by the absolute change in nDCG@10 if it swaps ranks."""
    masked_scores = scores.detach().masked_fill(~valid, -torch.inf)
    order = masked_scores.argsort(dim=1, descending=True, stable=True)
    scores = scores.gather(1, order)
    gains = gains.gather(1, order)
    valid = valid.gather(1, order)
    k = min(CUTOFF, scores.shape[1])
    gain_diff = gains[:, :k, None] - gains[:, None, :]
    # Only compare a top-k document to lower-ranked documents, once per pair.
    discount_diff = (discounts[:k, None] - discounts[None, :]).clamp_min(0)
    weights = gain_diff.abs() * discount_diff * valid[:, None, :]
    score_diff = scores[:, :k, None] - scores[:, None, :]
    loss = F.softplus(-score_diff * gain_diff.sign()) * weights
    return (loss.sum(dim=(1, 2)) / ideal.clamp_min(1)).mean()


def blend_scores(
    predictions: tuple[np.ndarray, ...],
    groups: np.ndarray,
    weights: tuple[float, ...],
) -> np.ndarray:
    """Combine model scores standardized within each query."""
    scores = pd.DataFrame(np.column_stack(predictions))
    grouped = scores.groupby(groups, sort=False)
    centered = scores.to_numpy() - grouped.transform("mean").to_numpy()
    scale = grouped.transform("std", ddof=0).to_numpy()
    normalized = np.divide(
        centered, scale, out=np.zeros_like(centered), where=scale > 0,
    )
    return normalized @ np.asarray(weights)


TRIPLE_WEIGHTS = (0.25, 0.5, 0.25)


def add_query_features(
    data: pd.DataFrame, features: list[str]
) -> pd.DataFrame:
    """Add label-independent ranks and deviations within each query."""
    raw = [
        column for column in features
        if not column.startswith("q_")
        and not column.endswith(("_rank", "_to_max", "_minus_mean"))
    ]
    percentile_cols = [c for c in raw if f"{c}_rank" not in data]
    centered_cols = [c for c in raw if f"{c}_minus_mean" not in data]
    grouped = data.groupby("QueryId", sort=False)
    percentile = grouped[percentile_cols].rank(method="average", pct=True)
    deviation = data[centered_cols] - grouped[centered_cols].transform("mean")
    return pd.concat(
        [data, percentile.add_suffix("_pct_query"),
         deviation.add_suffix("_center_query")],
        axis=1,
    )


def fit_lightgbm(train: pd.DataFrame, features: list[str]) -> Booster:
    group_sizes = train.groupby("QueryId", sort=False).size().to_numpy()
    pool = Dataset(train[features], label=train["Label"], group=group_sizes)
    params = {
        "objective": "lambdarank",
        "label_gain": [0, 1, 3, 7],
        "lambdarank_truncation_level": 13,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_data_in_leaf": 50,
        "lambda_l2": 3.0,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "feature_fraction": 0.85,
        "seed": 0,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": 8,
        "verbosity": -1,
    }
    return train_booster(params, pool, num_boost_round=1000)


MAX_EPOCHS = 120
PATIENCE = 10


def _deep_model(feature_count: int) -> nn.Sequential:
    widths = (feature_count, 256, 256, 128, 64)
    layers = []
    for input_width, output_width in pairwise(widths):
        layers.extend((
            nn.Linear(input_width, output_width),
            nn.LayerNorm(output_width),
            nn.ReLU(),
            nn.Dropout(0.15),
        ))
    return nn.Sequential(*layers, nn.Linear(widths[-1], 1))


def _inner_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    queries = np.unique(train["QueryId"])
    order = np.random.default_rng(43).permutation(queries)
    monitor_size = max(1, len(order) // 10)
    is_monitor = train["QueryId"].isin(order[-monitor_size:])
    return train.loc[~is_monitor], train.loc[is_monitor]


def _scores(model: nn.Sequential, x: Tensor) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        return model(x).squeeze(-1).cpu().numpy()


def _scaled_features(
    frame: pd.DataFrame, center: np.ndarray, scale: np.ndarray
) -> Tensor:
    values = _log_features(frame)
    values -= center
    values /= scale
    return torch.from_numpy(values)


@dataclass
class DeepRanker:
    model: nn.Sequential
    center: np.ndarray
    scale: np.ndarray

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        device = next(self.model.parameters()).device
        x = _scaled_features(features, self.center, self.scale).to(device)
        return _scores(self.model, x)


def fit_deep_mlp(
    train: pd.DataFrame,
    features: list[str],
    *,
    device: str,
    monitor: pd.DataFrame | None = None,
    epochs: int = MAX_EPOCHS,
    verbose: bool = False,
) -> tuple[DeepRanker, int, float | None]:
    torch.set_num_threads(8)
    torch.manual_seed(0)
    shuffled = torch.Generator(device=device).manual_seed(0)
    x_train = _log_features(train[features])
    center = x_train.mean(axis=0)
    scale = x_train.std(axis=0).clip(min=1e-6)
    x_train -= center
    x_train /= scale
    x_train = torch.from_numpy(x_train).to(device)
    rows, valid, gains, discounts = (
        tensor.to(device) for tensor in _pack_queries(
            train["Label"].to_numpy(), train["QueryId"].to_numpy()
        )
    )
    ideal = gains.sort(dim=1, descending=True).values @ discounts
    # Dense groups avoid GPU synchronization for dynamic document counts.
    packed = x_train[rows] if device == "cuda" else None
    if monitor is not None:
        x_monitor = _scaled_features(monitor[features], center, scale).to(device)
        labels = monitor["Label"].to_numpy()
        groups = monitor["QueryId"].to_numpy()

    model = _deep_model(len(features)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-4
    )
    best_metric = None
    best_epoch = epochs
    best_state = {}
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(rows), device=device, generator=shuffled)
        for batch in order.split(BATCH_QUERIES):
            is_doc = valid[batch]
            if packed is None:
                docs = model(x_train[rows[batch][is_doc]]).squeeze(-1)
                scores = docs.new_zeros(is_doc.shape).masked_scatter(is_doc, docs)
            else:
                scores = model(packed[batch]).squeeze(-1)
            loss = _delta_ndcg_loss(
                scores, gains[batch], is_doc, discounts, ideal[batch]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if monitor is None:
            continue
        scores = _scores(model, x_monitor)
        metric = float(ndcg_by_query(labels, scores, groups).mean())
        if best_metric is None or metric > best_metric:
            best_metric, best_epoch = metric, epoch
            best_state = {
                k: v.detach().to("cpu", copy=True)
                for k, v in model.state_dict().items()
            }
        if verbose and (epoch == 1 or epoch % 5 == 0):
            print(
                f"epoch={epoch}: inner_ndcg={metric:.8f}, "
                f"best_epoch={best_epoch}", flush=True,
            )
        if epoch - best_epoch >= PATIENCE:
            break
    if monitor is not None:
        model.load_state_dict(best_state)
    if verbose and best_metric is not None:
        print(
            f"stop_epoch={epoch}, best_epoch={best_epoch}, "
            f"inner_ndcg={best_metric:.8f}, fit={perf_counter() - start:.2f}s",
            flush=True,
        )
    return DeepRanker(model, center, scale), best_epoch, best_metric


def fit_cpu_deep(
    train: pd.DataFrame, features: list[str]
) -> tuple[DeepRanker, int, float]:
    fit, monitor = _inner_split(train)
    _, epochs, inner_ndcg = fit_deep_mlp(
        fit, features, device="cpu", monitor=monitor,
    )
    assert inner_ndcg is not None
    ranker, _, _ = fit_deep_mlp(train, features, device="cpu", epochs=epochs)
    return ranker, epochs, inner_ndcg



def fit_tree_models(
    train: pd.DataFrame, raw: list[str]
) -> tuple[CatBoostRanker, Booster]:
    catboost = fit_catboost(
        train[raw], train["Label"], train["QueryId"],
        loss=NDCG_LOSS, iterations=800, learning_rate=0.05,
    )
    expanded = add_query_features(train, raw)
    features = [c for c in expanded if c not in {"QueryId", "Label"}]
    return catboost, fit_lightgbm(expanded, features)


def score_blend(
    data: pd.DataFrame,
    catboost: CatBoostRanker,
    lightgbm: Booster,
    neural: np.ndarray,
) -> np.ndarray:
    raw = catboost.feature_names_
    tree_scores = catboost.predict(data[raw])
    expanded = add_query_features(data, raw)
    lightgbm_scores = lightgbm.predict(expanded[lightgbm.feature_name()])
    return blend_scores(
        (tree_scores, neural, lightgbm_scores),
        data["QueryId"].to_numpy(),
        TRIPLE_WEIGHTS,
    )


def _save_model(
    model_file: Path,
    catboost: CatBoostRanker,
    lightgbm: Booster,
    neural: DeepRanker,
) -> None:
    weights = BytesIO()
    torch.save({
        "center": torch.from_numpy(neural.center),
        "scale": torch.from_numpy(neural.scale),
        "weights": neural.model.state_dict(),
    }, weights)
    with TemporaryDirectory() as directory, ZipFile(model_file, "w") as bundle:
        catboost_file = Path(directory) / "catboost.cbm"
        catboost.save_model(catboost_file)
        bundle.write(catboost_file, "catboost.cbm")
        bundle.writestr("lightgbm.txt", lightgbm.model_to_string())
        bundle.writestr("deep_mlp.pt", weights.getbuffer())


def _load_model(model_file: Path) -> tuple[CatBoostRanker, Booster, DeepRanker]:
    with ZipFile(model_file) as bundle, TemporaryDirectory() as directory:
        catboost_file = Path(directory) / "catboost.cbm"
        catboost_file.write_bytes(bundle.read("catboost.cbm"))
        catboost = CatBoostRanker().load_model(catboost_file)
        lightgbm = Booster(model_str=bundle.read("lightgbm.txt").decode())
        checkpoint = torch.load(
            BytesIO(bundle.read("deep_mlp.pt")),
            map_location="cpu",
            weights_only=True,
        )
    model = _deep_model(len(catboost.feature_names_))
    model.load_state_dict(checkpoint["weights"])
    neural = DeepRanker(
        model, checkpoint["center"].numpy(), checkpoint["scale"].numpy(),
    )
    return catboost, lightgbm, neural


def train(data_dir: Path, model_file: Path) -> None:
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    data = load_training(data_dir)
    raw = [c for c in data if c not in {"QueryId", "Label"}]

    neural, epoch, inner = fit_cpu_deep(data, raw)
    print(f"deep_mlp: best_epoch={epoch}, inner_ndcg={inner:.8f}", flush=True)
    catboost, lightgbm = fit_tree_models(data, raw)
    _save_model(model_file, catboost, lightgbm, neural)


def predict(data_dir: Path, model_file: Path, submission_file: Path) -> None:
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    catboost, lightgbm, neural = _load_model(model_file)
    test = pd.read_csv(data_dir / "test.csv")
    scores = score_blend(
        test, catboost, lightgbm, neural.predict(test[catboost.feature_names_]),
    )
    pd.DataFrame({"ObjectId": test["ObjectId"], "Score": scores}).to_csv(
        submission_file, index=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Learning to rank homework")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--model_file", type=Path, required=True)
    parser.add_argument("--submission_file", type=Path)
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()

    start = perf_counter()
    if args.train:
        train(args.data_dir, args.model_file)
    else:
        if args.submission_file is None:
            parser.error("без --train нужен --submission_file")
        predict(args.data_dir, args.model_file, args.submission_file)
    print(f"finished, elapsed = {perf_counter() - start:.3f}")


if __name__ == '__main__':
    main()
