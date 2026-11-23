"""Compare a deeper ranker with early stopping on separate queries."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from evaluate import FOLD_COUNT, query_split
from evaluate_mlp import bootstrap_gain_range
from solution import (
    _inner_split,
    fit_catboost,
    fit_cpu_deep,
    fit_deep_mlp,
    fit_tree_models,
    load_training,
    ndcg_by_query,
    score_blend,
)


def _blend(
    train: pd.DataFrame,
    external: pd.DataFrame,
    raw: list[str],
    neural: np.ndarray,
) -> np.ndarray:
    catboost, lightgbm = fit_tree_models(train, raw)
    return score_blend(external, catboost, lightgbm, neural)


def _cpu_cv(data: pd.DataFrame, raw: list[str]) -> None:
    deltas = []
    for index in range(FOLD_COUNT):
        train, external = query_split(data, fold=index)
        labels = external["Label"].to_numpy()
        groups = external["QueryId"].to_numpy()
        start = perf_counter()
        ranker, epoch, inner = fit_cpu_deep(train, raw)
        neural = ranker.predict(external[raw])
        print(
            f"cpu_deep: fold={index + 1}, best_epoch={epoch}, "
            f"inner_ndcg={inner:.8f}, elapsed={perf_counter() - start:.2f}s",
            flush=True,
        )
        baseline = fit_catboost(
            train[raw], train["Label"], train["QueryId"],
        ).predict(external[raw])
        scores = _blend(train, external, raw, neural)
        control = ndcg_by_query(labels, baseline, groups)
        candidate = ndcg_by_query(labels, scores, groups)
        deltas.append(candidate - control)
        print(
            f"fold={index + 1}: baseline={control.mean():.8f}, "
            f"deep_mlp={ndcg_by_query(labels, neural, groups).mean():.8f}, "
            f"deep_blend={candidate.mean():.8f}, delta={deltas[-1].mean():+.8f}, "
            f"elapsed={perf_counter() - start:.2f}s",
            flush=True,
        )
    kept = np.concatenate(deltas[:-1])
    lo, hi = bootstrap_gain_range(kept)
    print(
        f"cpu_cv: mean_delta_all={np.concatenate(deltas).mean():+.8f}, "
        f"mean_delta_without_tuning_fold={kept.mean():+.8f}, "
        f"bootstrap_n1500_p05={lo:+.8f}, bootstrap_n1500_p95={hi:+.8f}",
        flush=True,
    )


def _gpu_probe(
    data: pd.DataFrame, raw: list[str], checkpoint: Path | None
) -> None:
    train, external = query_split(data, fold=0)
    fit, monitor = _inner_split(train)
    print(
        f"fold=1: fit={fit['QueryId'].nunique()}, "
        f"early_stop={monitor['QueryId'].nunique()}, "
        f"external={external['QueryId'].nunique()}, "
        f"gpu={torch.cuda.get_device_name(0)}",
        flush=True,
    )
    ranker, epoch, inner_ndcg = fit_deep_mlp(
        fit, raw, device="cuda", monitor=monitor, verbose=True
    )
    labels = external["Label"].to_numpy()
    groups = external["QueryId"].to_numpy()
    neural = ranker.predict(external[raw])
    estimate = ndcg_by_query(labels, neural, groups).mean()
    print(f"deep_mlp: external_ndcg={estimate:.8f}", flush=True)
    scores = _blend(train, external, raw, neural)
    estimate = ndcg_by_query(labels, scores, groups).mean()
    print(f"deep_blend: external_ndcg={estimate:.8f}", flush=True)

    if checkpoint is not None:
        state = ranker.model.state_dict()
        torch.save({
            "features": raw,
            "center": torch.from_numpy(ranker.center),
            "scale": torch.from_numpy(ranker.scale),
            "weights": {k: v.detach().cpu() for k, v in state.items()},
            "epoch": epoch,
            "inner_ndcg": inner_ndcg,
        }, checkpoint)
        print(f"checkpoint={checkpoint}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--cpu-cv", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    data = load_training(args.data_dir)
    raw = [c for c in data if c not in {"QueryId", "Label"}]
    if args.cpu_cv:
        _cpu_cv(data, raw)
    else:
        _gpu_probe(data, raw, args.checkpoint)


if __name__ == "__main__":
    main()
