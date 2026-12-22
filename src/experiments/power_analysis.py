"""Planning assumptions refer to a contrast between two pairs of reviews, not raw tasks."""
from math import ceil, sqrt

from scipy.stats import norm


def plan(cfg, blocks=40):
    z = norm.ppf(1 - cfg.alpha / 2) + norm.ppf(cfg.power)
    delta = cfg.baseline_seconds * cfg.target_reduction
    need = ceil((z * cfg.block_sd_seconds / delta) ** 2)
    mde = z * cfg.block_sd_seconds / sqrt(blocks)
    # Approximate only, assumes independent observations for accuracy, no clustering.
    n_quality = ceil(2 * .9 * .1 * ((norm.ppf(1 - cfg.alpha) + norm.ppf(cfg.power))
                                   / cfg.accuracy_margin) ** 2)
    return dict(blocks_required=need, target_seconds=delta, mde_seconds=mde,
                mde_fraction=mde / cfg.baseline_seconds,
                accuracy_n_per_arm_independent=n_quality)
