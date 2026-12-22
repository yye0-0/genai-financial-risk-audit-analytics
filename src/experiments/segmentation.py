"""Exploratory, pre-specified slices. No multiple-testing claims."""
import pandas as pd


def contrasts(segments):
    metrics = ("n", "seconds", "accuracy", "unsafe_rate", "override_rate")
    wide = segments.set_index(["dimension", "segment", "arm"])[list(metrics)].unstack()
    rows = []
    for (dimension, segment), r in wide.iterrows():
        rows.append(dict(dimension=dimension, segment=segment,
                         n_a=int(r["n", "A"]), n_b=int(r["n", "B"]),
                         delta_seconds=r["seconds", "B"] - r["seconds", "A"],
                         delta_accuracy=r["accuracy", "B"] - r["accuracy", "A"],
                         override_b=r["override_rate", "B"]))
    return pd.DataFrame(rows)
