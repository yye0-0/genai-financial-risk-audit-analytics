"""Data gates apply before looking at outcome differences."""
from __future__ import annotations

from .statistics import upper_bound


def checks(frame, cfg):
    def balanced(key, per_arm):
        counts = frame.groupby([key, "arm"]).size().unstack(fill_value=0)
        return set(counts) == {"A", "B"} and bool((counts == per_arm).all().all())

    sizes = frame.groupby("arm").opened.count().to_dict()
    completed = frame.groupby("arm").submitted.count().to_dict()
    high = frame[(frame.arm == "B") & (frame.high_risk == 1) & frame.submitted.notna()]
    by_case = high.groupby("case_id").unsafe.max()
    n, misses = len(by_case), int(by_case.sum())
    return dict(balanced=len(frame) == 160 and balanced("reviewer", 10)
                and balanced("case_id", 2) and balanced("block_id", 2)
                and not bool(frame.duplicated(["reviewer", "case_id"]).any()),
                opened=sizes, completed=completed, exposure_gap=abs(sizes.get("A", 0) - sizes.get("B", 0)),
                complete=int(frame.submitted.count()) == 160, late=int(frame.timed_out.sum()),
                high_unique=n, high_misses=misses, unsafe_upper=upper_bound(misses, n, cfg.alpha))


def verdict(gates, effect, source, aa, cfg):
    if not gates["balanced"]:
        return "分配不符合交叉设计，请检查实验记录。"
    if not gates["complete"]:
        return "尚未完成固定样本。只报告漏斗，不提前比较效果。"
    if gates["exposure_gap"]:
        return "检查曝光差异，暂不判定效果。"
    if aa:
        if (effect["seconds"]["p_value"] < cfg.alpha or effect["correct"]["low"] > 0
                or effect["correct"]["high"] < 0):
            return "A/A 存在计时或准确率异常信号。复核分组、顺序和日志，不按结果挑选随机种子。"
        return "A/A 未发现明显计时或准确率差异，继续核查分流和日志。"
    reasons = []
    if source != "human":
        reasons.append("仅有模拟行为")
    if gates["late"]:
        reasons.append("有超时任务，需核查搁置时间")
    if effect["relative_time"] > -cfg.target_reduction or effect["seconds"]["p_value"] >= cfg.alpha:
        reasons.append("耗时改善未达到预设标准")
    if effect["correct"]["lower_one_sided"] <= -cfg.accuracy_margin:
        reasons.append("准确率非劣效证据不足")
    if gates["high_misses"] or gates["unsafe_upper"] is None or gates["unsafe_upper"] > cfg.unsafe_limit:
        reasons.append("高风险误放安全性尚未证实")
    if reasons:
        return "暂不推广。" + "，".join(reasons) + "。"
    return "仅建议在独立样本中扩大验证，保留人工终审。"
