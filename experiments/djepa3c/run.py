"""Seed-held-out private-information probes of the 3B.1 individual oracle."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "djepa3b1/results"
BLOCKS = {
    "commands": ("actions",),
    "senses": ("actions", "senses"),
    "memory": ("actions", "lifecycle", "pursuit"),
    "senses+lifecycle": ("actions", "senses", "lifecycle"),
    "senses+pursuit": ("actions", "senses", "pursuit"),
    "combined": ("actions", "senses", "lifecycle", "pursuit"),
}
PRIMARY = "linear combined"


def kernel(x, train, rbf):
    fit = x[train]
    scale = fit.std(axis=0)
    valid = scale > 1e-10
    z = (x[:, valid] - fit.mean(axis=0)[valid]) / scale[valid]
    gram = z @ z.T / max(1, z.shape[1])
    if not rbf:
        return gram
    d = np.diag(gram)
    return np.exp(-0.5 * np.maximum(0, d[:, None] + d[None, :] - 2 * gram))


def operators(blocks, groups, rbf):
    n = len(groups)
    out = {name: np.zeros((n, n)) for name in BLOCKS}
    for seed in np.unique(groups):
        train = np.flatnonzero(groups != seed)
        test = np.flatnonzero(groups == seed)
        kernels = {k: kernel(x, train, rbf) for k, x in blocks.items()}
        for name, keys in BLOCKS.items():
            k = sum(kernels[key] for key in keys) / len(keys)
            kt = k[np.ix_(train, train)]
            cross = k[np.ix_(test, train)]
            # Fit an unpenalized intercept by centering both kernel and labels.
            centered = kt - kt.mean(0) - kt.mean(1)[:, None] + kt.mean()
            cross = cross - kt.mean(0) - cross.mean(1)[:, None] + kt.mean()
            hat = np.linalg.solve(centered + np.eye(len(train)), cross.T).T
            out[name][np.ix_(test, train)] = hat - hat.mean(1)[:, None] + 1 / len(train)
    return out


def recalls(y, pred):
    return tuple(((pred == v) & (y == v)).sum(-1) / (y == v).sum(-1) for v in (0, 1))


def balanced(y, pred):
    a, b = recalls(y, pred)
    return (a + b) / 2


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read():
    rows = json.loads((HERE / "features.json").read_text())
    keys = [(r["seed"], r["layout"]) for r in rows]
    assert len(set(keys)) == len(keys) == 60 and keys == [
        (s, g) for s in sorted(set(s for s, _ in keys)) for g in "ABC"
    ]
    blocks = {k: np.array([r[k] for r in rows], float) for k in BLOCKS["combined"]}
    assert all(np.isfinite(v).all() for v in blocks.values())
    with (SOURCE / "heldout.csv").open() as f:
        refs = {
            (int(r["seed"]), r["layout"], r["rule"]): r
            for r in csv.DictReader(f)
            if r["objective"] == "individual"
        }
    rules = ("original", "alternative", "longer", "bite", "placebo", "oracle")
    labels = {
        a: np.array([int(refs[s, g, a]["action"]) for s, g in keys]) for a in rules
    }
    with (SOURCE / "draws.csv").open() as f:
        draws = {
            (int(r["seed"]), r["layout"], int(r["draw"]), int(r["action"])): float(
                r["individual"]
            )
            for r in csv.DictReader(f)
        }
    vals = np.array(
        [[[draws[s, g, d, a] for a in range(2)] for d in range(25)] for s, g in keys]
    )
    plan = vals[:, :20, 1] - vals[:, :20, 0]
    assert np.array_equal(plan.mean(1) > 1e-9, labels["oracle"])
    test = vals[:, 20:].mean(1)
    for rule, p in labels.items():
        np.testing.assert_allclose(
            test[np.arange(len(keys)), p],
            [float(refs[s, g, rule]["score"]) for s, g in keys],
        )
    return keys, blocks, labels, plan, test


def run():
    assert (
        hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
        == (HERE / "PROTOCOL.sha256").read_text().split()[0]
    )
    keys, blocks, preds, plan, test = read()
    y = preds["oracle"]
    seeds = np.array([s for s, _ in keys])
    scores = {}
    for rbf in (False, True):
        for name, m in operators(blocks, seeds, rbf).items():
            k = ("Gaussian " if rbf else "linear ") + name
            scores[k] = m @ y
            preds[k] = (scores[k] > 0.5).astype(int)
            if k == PRIMARY:
                primary = m
    rng = np.random.default_rng(63001)
    perm = np.array(
        [rng.permutation(y.reshape(20, 3), axis=0).ravel() for _ in range(5000)]
    )
    null = balanced(perm, (perm @ primary.T) > 0.5)
    p = (1 + int(np.sum(null >= balanced(y, preds[PRIMARY])))) / 5001
    idx = (
        np.random.default_rng(63002).integers(20, size=(10000, 20, 1)) * 3
        + np.arange(3)
    ).reshape(10000, -1)
    idx = idx[(y[idx].min(1) != y[idx].max(1))]
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    summary = []
    u = {k: test[np.arange(len(y)), v] for k, v in preds.items()}
    for k, v in preds.items():
        a, b = recalls(y, v)
        summary.append(
            dict(
                model=k,
                alternatives=int(v.sum()),
                correct=int((y == v).sum()),
                accuracy=np.mean(y == v),
                balanced=balanced(y, v),
                original_recall=a,
                alternative_recall=b,
                utility=u[k].mean(),
            )
        )
    write(out / "models.csv", summary)
    write(
        out / "predictions.csv",
        [
            dict(
                seed=s,
                layout=g,
                plan_delta=plan[i].mean(),
                original_utility=test[i, 0],
                alternative_utility=test[i, 1],
                **{k: int(v[i]) for k, v in preds.items()},
                **{k + "_score": v[i] for k, v in scores.items()},
            )
            for i, (s, g) in enumerate(keys)
        ],
    )
    comparisons = []
    for k in (
        "linear senses",
        "linear commands",
        "linear memory",
        "original",
        "alternative",
        "longer",
        "placebo",
        "oracle",
    ):
        for metric in ("utility", "balanced"):
            if metric == "utility":
                diff = u[PRIMARY] - u[k]
                delta = diff.mean()
                resamples = diff[idx].mean(1)
            else:
                delta = balanced(y, preds[PRIMARY]) - balanced(y, preds[k])
                resamples = balanced(y[idx], preds[PRIMARY][idx]) - balanced(
                    y[idx], preds[k][idx]
                )
            lo, hi = np.quantile(resamples, [0.025, 0.975])
            comparisons.append(
                dict(reference=k, metric=metric, delta=delta, low=lo, high=hi)
            )
    write(out / "comparisons.csv", comparisons)
    halves = (plan[:, :10].mean(1) > 1e-9) == (plan[:, 10:].mean(1) > 1e-9)
    lines = [
        "# dJEPA-3C · Predicting the individual hunting oracle",
        "",
        f"The oracle chose the alternative in {y.sum()}/60 hunts. Its two ten-draw halves agreed in {halves.sum()}/60. The full planning estimate tied in {sum(abs(plan.mean(1)) <= 1e-9)} hunts, which retain the original action.",
        "",
        f"The combined linear probe is primary. Its one-sided seed permutation p-value for above-chance balanced accuracy is {p:.4f} (5,000 refits). Each test fold holds out all three layouts for one seed. Balanced accuracy gives equal weight to recall for each choice. Utility uses the five independent 3B.1 evaluation pairs.",
        "",
        "| Rule or probe | Correct | Balanced accuracy | Original recall | Alternative recall | Utility |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            "| {model} | {correct}/60 | {balanced:.1%} | {original_recall:.1%} | {alternative_recall:.1%} | {utility:.6f} |".format(
                **r
            )
        )
    lines += [
        "",
        "## Combined linear probe minus reference",
        "",
        "95% paired seed bootstrap intervals condition on the fitted predictions. The contrasts are exploratory. Balanced accuracy differences are percentage points.",
        "",
        "| Reference | Balanced accuracy difference [95% interval] | Utility difference [95% interval] |",
        "|---|---:|---:|",
    ]
    for a, b in zip(comparisons[::2], comparisons[1::2]):
        lines.append(
            f"| {a['reference']} | {100 * b['delta']:+.2f} [{100 * b['low']:+.2f}, {100 * b['high']:+.2f}] | {a['delta']:+.6f} [{a['low']:+.6f}, {a['high']:+.6f}] |"
        )
    lines += [
        "",
        "All probes include the proposed action pair. Memory includes both post-proposal GRUs. The oracle row defines the agreement target. Its utility is measured independently. A null result cannot distinguish insufficient information from label noise, limited data or estimator error.",
        "",
        "[Protocol](../PROTOCOL.md) · [Predictions by hunt](predictions.csv) · [Models](models.csv) · [Paired comparisons](comparisons.csv)",
    ]
    tied = abs(plan.mean(1)) <= 1e-9
    lines += [
        "",
        "## Exploratory tie check",
        "",
        "Scores below use the original out-of-fold predictions. No probe was refit. A tie means a planning margin within 1e-9 of zero. Of the tied cases, "
        + str(sum((abs(plan) <= 1e-9).all(1)))
        + " had no action difference in any of the 20 draws.",
        "",
        "| Rule | Correct on ties | Correct on non-ties | Non-tie balanced accuracy |",
        "|---|---:|---:|---:|",
    ]
    for k in (PRIMARY, "linear senses", "placebo", "longer", "original"):
        ok = preds[k] == y
        lines.append(
            f"| {k} | {ok[tied].sum()}/{tied.sum()} | {ok[~tied].sum()}/{(~tied).sum()} | {balanced(y[~tied], preds[k][~tied]):.1%} |"
        )
    (out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
