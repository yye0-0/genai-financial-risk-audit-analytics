"""Additional outcome diagnostics. Keep early and late reviews in the primary estimate."""


def diagnostics(frame):
    rows = []
    for arm, part in frame.groupby("arm"):
        viewed = part[part.viewed.eq(1)]
        rows.append(dict(arm=arm, p50_seconds=float(part.seconds.median()),
                         p95_seconds=float(part.seconds.quantile(.95)),
                         first_half_seconds=float(part[part.position <= 10].seconds.mean()),
                         second_half_seconds=float(part[part.position > 10].seconds.mean()),
                         unassisted_submissions=int(part.viewed.eq(0).sum()),
                         assisted_submissions=len(viewed),
                         escalation_rate=float(part.action.eq("escalate").mean()),
                         override_count=int(viewed.overridden.sum())))
    return rows
