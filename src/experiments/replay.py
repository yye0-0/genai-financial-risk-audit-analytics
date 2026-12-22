"""Policy comparison on identical, natural-prevalence chronological test rows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from threadpoolctl import threadpool_limits

from ..calibration import PlattCalibrator
from ..data import load_time_range, load_training_sample, profile_dataset
from ..features import build_features
from ..modeling import _supervised_estimators, load_config
from . import Settings

GROUPS = ("TRANSFER", "CASH_OUT", "OTHER")
A, B = "A_model", "B_combined"


def top_k(scores, k, groups=None, shares=None):
    """Stable ties by source row. Refill undersubscribed segments globally."""
    if not 0 < k <= len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid capacity or score")
    order = np.argsort(-np.asarray(scores), kind="stable")
    selected = np.zeros(len(order), dtype=bool)
    if shares is not None:
        exact = k * np.asarray(shares)
        counts = np.floor(exact).astype(int)
        counts[np.argsort(counts - exact, kind="stable")[:k - counts.sum()]] += 1
        for name, n in zip(GROUPS, counts):
            selected[order[groups[order] == name][:n]] = True
    selected[order[~selected[order]][:k - selected.sum()]] = True
    return selected


def segments(df):
    return df["type"].where(df["type"].isin(GROUPS[:2]), "OTHER").to_numpy()


def score_metrics(counts, cfg):
    n, positives, amount, selected, tp, captured = map(float, counts)
    fp = selected - tp
    return dict(rows=n, fraud=positives, alerts=selected, tp=tp, fp=fp,
                recall=tp / positives if positives else None,
                precision=tp / selected if selected else None,
                fpr=fp / (n - positives) if n > positives else None,
                amount_recall=captured / amount if amount else None,
                review_rate=selected / n, captured_amount=captured,
                scenario_net=captured * cfg.prevention - selected * cfg.review_cost
                - fp * cfg.false_alarm_cost)


def compare(test, policies, cfg):
    """Paired resampling of whole six-step windows, conditional on frozen queues."""
    y = test.isFraud.to_numpy(dtype=float)
    value = y * test.amount.to_numpy(dtype=float)
    blocks = np.unique((test.step.to_numpy() - 1) // 6, return_inverse=True)[1].ravel()
    draws = np.random.default_rng(cfg.seed).integers(blocks.max() + 1,
                                                     size=(cfg.replicates, blocks.max() + 1))
    metrics, sample, segments_out = {}, {}, []
    groups = segments(test)
    for name, flag in policies.items():
        values = np.column_stack((np.ones(len(y)), y, value, flag, flag * y, flag * value))
        totals = np.zeros((blocks.max() + 1, 6))
        np.add.at(totals, blocks, values)
        metrics[name] = score_metrics(totals.sum(axis=0), cfg)
        sample[name] = pd.DataFrame(score_metrics(row, cfg) for row in totals[draws].sum(axis=1))
        for g in np.unique(groups):
            segments_out.append(dict(policy=name, segment=g,
                                     **score_metrics(values[groups == g].sum(axis=0), cfg)))
    intervals = {}
    for key in ("recall", "precision", "amount_recall", "fpr", "scenario_net"):
        diff = (sample[B][key] - sample[A][key]).dropna()
        if len(diff) and blocks.max() > 0:
            intervals[key] = dict(delta=metrics[B][key] - metrics[A][key],
                                  low=diff.quantile(cfg.alpha / 2),
                                  high=diff.quantile(1 - cfg.alpha / 2))
    return dict(metrics=metrics, paired=intervals, blocks=int(blocks.max() + 1),
                segments=segments_out)


def replay(path: Path, cfg: Settings):
    model = load_config()
    profile = profile_dataset(path, model.chunksize, model.train_end_fraction,
                              model.validation_end_fraction)
    splits = profile["splits"]
    if (profile["invalid_label_rows"] or profile["negative_amount_rows"]
            or any(profile["missing_values"].values())
            or any(not 0 < s["fraud"] < s["rows"] for s in splits.values())):
        raise ValueError("Require complete rows and both classes in each chronological split")
    tr = splits["train"]
    train = load_training_sample(path, tr["step_end"], model.training_negative_sample,
                                 model.chunksize, cfg.seed, tr["rows"] - tr["fraud"])
    x = build_features(train)
    estimator = _supervised_estimators(cfg.seed)["hgb_balance_signature_ablation"]
    # Both learners use the same features without the origin balance signature.
    with threadpool_limits(limits=2):
        estimator.fit(x, train.isFraud)
        normal = x.loc[train.isFraud.eq(0)]
        normal = normal.sample(min(len(normal), model.anomaly_normal_sample), random_state=cfg.seed)
        forest = IsolationForest(n_estimators=80, random_state=cfg.seed)
        forest.fit(estimator[0].transform(normal))
        del x, train, normal

        def score(split):
            info = splits[split]
            df = load_time_range(path, info["step_start"], info["step_end"], model.chunksize)
            x = build_features(df)
            return (df[["step", "type", "isFraud", "amount"]].copy(),
                    estimator.predict_proba(x)[:, 1], -forest.score_samples(estimator[0].transform(x)))

        val, raw, novelty = score("validation")
        calibration = PlattCalibrator().fit(raw, val.isFraud.to_numpy())
        # Freeze the transformations, signal weights and allocation before test scoring.
        reference = np.sort(novelty)
        amounts = val.amount.quantile(.95)
        val_groups = segments(val)
        counts = np.array([((val_groups == g) & val.isFraud.eq(1)).sum() for g in GROUPS])
        shares = (counts + 1) / (counts.sum() + len(counts))
        del val, raw, novelty
        test, raw, novelty = score("test")
    risk = calibration.predict(raw)
    anomaly = reference.searchsorted(novelty, side="right") / len(reference)
    groups = segments(test)
    rule = (test.amount.to_numpy() >= amounts) & (groups != "OTHER")
    combined = .90 * risk + .07 * anomaly + .03 * rule
    k = max(1, int(len(test) * cfg.capacity))
    policies = {A: top_k(risk, k), "signals_only": top_k(combined, k),
                "quota_only": top_k(risk, k, groups, shares),
                B: top_k(combined, k, groups, shares)}
    return dict(file=path.name, sha256=profile["sha256"], splits=splits,
                shares=dict(zip(GROUPS, shares.tolist())), amount_threshold=float(amounts),
                **compare(test, policies, cfg))
