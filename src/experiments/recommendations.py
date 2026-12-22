"""Explicit, inspectable next-step rules. Never trigger automated financial actions."""
from .replay import A, B


def review_next(segments, cfg):
    suggestions = []
    for r in segments.itertuples():
        if r.dimension != "complexity":
            continue
        label = "复杂案件" if r.segment == "complex" else "简单案件"
        if min(r.n_a, r.n_b) < 15:
            message = "先扩充该层的独立案例，暂不选择策略。"
        elif r.delta_accuracy < -cfg.accuracy_margin:
            message = "复盘错误和改判原因，增加证据核对提示后重新试验。"
        elif r.override_b > .2:
            message = "优先检查建议与人工意见分歧，复核提示词和出处。"
        elif r.delta_seconds >= 0:
            message = "测试按需展开建议，减少阅读负担。"
        else:
            message = "把耗时改善登记为下一轮假设，在新案例中复验质量。"
        suggestions.append(label + "：" + message)
    return suggestions


def replay_next(result):
    lower = result["paired"].get("recall", {}).get("low")
    messages = []
    if lower is None or lower <= 0:
        messages.append("召回改善证据不足，保留 A 作为基线。")
    if result["metrics"]["quota_only"]["tp"] >= result["metrics"][B]["tp"]:
        messages.append("单独分配配额的命中数不低于完整 B，下一轮优先检验配额的增量价值。")
    if result["metrics"][B]["fp"] > result["metrics"][A]["fp"]:
        messages.append("误报增加，回到验证集检查异常分数权重。")
    return messages or ["换用下一时间窗口独立复验，检查误报和金额覆盖。"]
