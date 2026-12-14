"""Rolling validation, held-out ranking evaluation and local demo training."""

import json

import numpy as np
import pandas as pd

from ranking import Catalog, ROOT, load_data

VALIDATION = [("1997-12-01", "1998-01-01"), ("1998-01-01", "1998-02-01")]
TEST = ("1998-02-01", "1998-04-23")
PENALTIES = (5, 25, 100, 400)
OUTPUT = ROOT / "results"


def split(data, start, end):
    start = pd.Timestamp(start, tz="UTC")
    end = pd.Timestamp(end, tz="UTC")
    history = data[data.time < start]
    future = data[(data.time >= start) & (data.time < end) & (data.rating >= 4)]
    return history, future


def metrics(top, relevant, counts):
    hits = np.take_along_axis(relevant, top, axis=1)
    discount = 1 / np.log2(np.arange(top.shape[1]) + 2)
    ideal = np.cumsum(discount)[np.minimum(counts, len(discount)) - 1]
    return pd.DataFrame({
        "ndcg": (hits @ discount) / ideal,
        "recall": hits.sum(axis=1) / counts,
        "hit_rate": hits.any(axis=1).astype(float),
    })


def experiment(data, window, penalties):
    history, future = split(data, *window)
    model = Catalog(history)
    users = pd.Index(sorted(future.user.unique()))
    profiles = model.ratings.reindex(users, fill_value=0).to_numpy()
    targets = future[future.item.isin(model.items)]
    relevant = np.zeros(profiles.shape, dtype=bool)
    relevant[users.get_indexer(targets.user), model.items.get_indexer(targets.item)] = True
    # Keep likes for newly introduced movies in the denominator to measure catalog limits.
    counts = future.groupby("user").size().reindex(users).to_numpy()
    likes = (profiles >= 4).sum(axis=1)
    segments = {"warm": likes >= 5, "sparse": (likes > 0) & (likes < 5),
                "cold": likes == 0, "all": np.ones(len(users), dtype=bool)}
    details = {}
    summary = []
    methods = [("popular", None), ("cosine", model.weights("cosine"))]
    for penalty in penalties:
        methods.append((f"ease_{penalty}", model.weights("ease", penalty)))
    for name, weights in methods:
        top = model.rank(profiles, weights)
        values = metrics(top, relevant, counts)
        details[name] = values.loc[segments["warm"], "ndcg"].to_numpy()
        for segment, mask in segments.items():
            if mask.any():
                summary.append({"start": window[0], "model": name, "segment": segment,
                                "users": int(mask.sum()), "catalog_size": len(model.items),
                                "coverage": np.unique(top[mask]).size / len(model.items),
                                "target_availability": relevant[mask].sum() / counts[mask].sum(),
                                **values.loc[mask].mean().to_dict()})
    return pd.DataFrame(summary), details


def paired_interval(diff):
    rng = np.random.default_rng(42)
    means = rng.choice(diff, size=(10000, len(diff)), replace=True).mean(axis=1)
    return {"gain": float(diff.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist()}


def chart(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    warm = results.query("segment == 'warm'")
    for ax, column, label in zip(axes, ["ndcg", "recall", "coverage"],
                                 ["NDCG@10", "Recall@10", "Catalog coverage"]):
        bars = ax.bar(["Popular", "Cosine", "EASE"], warm[column], color=["#a1afc2", "#525ba8", "#0a8174"])
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_ylim(0, warm[column].max() * 1.25)
        ax.set_title(label)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("MovieLens 100K   /   held-out users with ≥5 prior likes", fontsize=14)
    fig.savefig(OUTPUT / "evaluation.png", dpi=150)
    plt.close(fig)


def main():
    data, _ = load_data()
    folds = pd.concat([experiment(data, window, PENALTIES)[0] for window in VALIDATION])
    candidates = folds[(folds.segment == "warm") & folds.model.str.startswith("ease_")]
    winner = candidates.groupby("model").ndcg.mean().idxmax()
    penalty = int(winner.split("_")[1])
    test, scores = experiment(data, TEST, [penalty])
    comparison = {name: paired_interval(scores[winner] - scores[name]) for name in ("popular", "cosine")}
    OUTPUT.mkdir(exist_ok=True)
    folds.to_csv(OUTPUT / "validation.csv", index=False)
    test.to_csv(OUTPUT / "holdout.csv", index=False)
    (OUTPUT / "comparison.json").write_text(json.dumps({"penalty": penalty, "paired_ndcg": comparison},
                                                      indent=2) + "\n", encoding="utf-8")
    chart(test)
    print(test.to_string(index=False))
    print(comparison)


if __name__ == "__main__":
    main()
