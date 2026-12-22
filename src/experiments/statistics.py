"""Randomization inference conditional on the crossed pilot and its fixed sample."""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import beta


def effects(frame, cfg):
    diffs = {}
    for key in ("seconds", "correct"):
        contrast = frame.groupby(["block_id", "arm"])[key].mean().unstack()
        diffs[key] = (contrast.B - contrast.A).to_numpy(dtype=float)
    rng = np.random.default_rng(cfg.seed)
    n = len(diffs["seconds"])
    samples = rng.integers(n, size=(cfg.replicates, n))
    signs = rng.choice([-1, 1], size=samples.shape)
    results = {}
    for key, values in diffs.items():
        estimate = float(values.mean())
        boot = values[samples].mean(axis=1)
        low, high = np.quantile(boot, [cfg.alpha / 2, 1 - cfg.alpha / 2])
        results[key] = dict(delta=estimate, low=float(low), high=float(high))
        if key == "seconds":
            null = np.abs((signs * values).mean(axis=1))
            results[key]["p_value"] = float((1 + (null >= abs(estimate) - 1e-10).sum())
                                            / (cfg.replicates + 1))
        else:
            results[key]["lower_one_sided"] = float(np.quantile(boot, cfg.alpha))
    results["relative_time"] = results["seconds"]["delta"] / max(
        float(frame.loc[frame.arm == "A", "seconds"].mean()), 1e-9)
    return results


def mixed_sensitivity(frame):
    """Optional crossed random intercepts. Do not silently substitute independent-task SEs."""
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return {"status": "install .[analysis] for mixed effects"}
    try:
        with warnings.catch_warnings(record=True) as caught:
            data = frame.assign(treatment=(frame.arm == "B").astype(int), cohort=1)
            model = smf.mixedlm("seconds ~ treatment + position", data, groups="cohort",
                                re_formula="0", vc_formula={"reviewer": "0 + C(reviewer)",
                                                           "case": "0 + C(case_id)"})
            fit = model.fit(method="lbfgs", disp=False)
            if not fit.converged or not np.isfinite(fit.bse["treatment"]):
                return {"status": "unstable"}
            return {"status": "check diagnostics" if caught else "converged",
                    "delta": float(fit.params["treatment"]), "se": float(fit.bse["treatment"])}
    except (ValueError, np.linalg.LinAlgError, ZeroDivisionError):
        return {"status": "unstable"}


def upper_bound(misses, n, alpha):
    """One-sided exact diagnostic on unique cases with any miss (no duplicate inflation)."""
    if n == 0:
        return None
    if misses == n:
        return 1.0
    return float(beta.ppf(1 - alpha, misses + 1, n - misses))
