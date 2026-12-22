"""Illustrative capacity economics, separate from PaySim transaction values."""


def estimate(a, b, *, volume, hourly, unit_cost, qa, fixed, risk_delta=0):
    if min(volume, hourly, unit_cost, qa, fixed, a, b) < 0:
        raise ValueError("Negative time, volume or costs")
    hours = (a - b) * volume / 3600
    value = hours * hourly
    expense = volume * (unit_cost + qa) + fixed
    net = value - expense + risk_delta
    return dict(hours=hours, capacity_value=value, expense=expense, scenario_net=net,
                roi=net / expense if expense else None,
                break_even_seconds=(expense - risk_delta) * 3600 / (volume * hourly)
                if volume * hourly else None)


def assumptions(cfg):
    return dict(volume=cfg.monthly_cases, hourly=cfg.hourly_rate, unit_cost=cfg.assistance_cost,
                qa=cfg.qa_cost, fixed=cfg.monthly_fixed, risk_delta=0)
