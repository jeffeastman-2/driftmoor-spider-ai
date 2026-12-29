"""Reproduce the frozen model comparisons from compact per-action records."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean

from experiments.djepa3b1.report import cluster, write
from experiments.djepa3b1.run import FIXED, choose

from .corpus import HERE, TEST, protocol, save
from .model import digest

MODELS = ("conditioned", "agnostic")
CONTROLS = (*FIXED, "placebo", "agnostic")
RULES = (*CONTROLS, "conditioned", "oracle")
NAMES = ("feed", "food", "hunger", "end")


def export_pairs(root):
    assert (root / "protocol.sha256").read_text() == protocol()
    before = digest(HERE / "predictions.json")
    trials = []
    for row in json.loads((HERE / "test.json").read_text()):
        s, g = row["seed"], row["layout"]
        folder = root / f"{g}-{s}"
        assert (folder / "done").exists()
        pairs = []
        for d in range(25):
            pair = json.loads((folder / f"decision-{d}.json").read_text())
            pairs.append(
                [
                    {
                        k: v[k]
                        for k in (
                            "individual",
                            "colony",
                            "food",
                            "hunger",
                            "end",
                            "alive",
                        )
                    }
                    for v in pair
                ]
            )
        trials.append(dict(seed=s, layout=g, pairs=pairs))
    save(HERE / "outcomes.json", dict(predictions=before, trials=trials))


def gate(rows):
    byrule = {k: cluster([r for r in rows if r["rule"] == k], "utility") for k in RULES}
    seeds = sorted(byrule["conditioned"])
    best = max(FIXED, key=lambda k: mean(byrule[k].values()))

    def gap(ss):
        scores = {k: sum(p[s] for s in ss) / len(ss) for k, p in byrule.items()}
        return scores["conditioned"] - max(scores[k] for k in CONTROLS)

    rng = random.Random(310031)
    boot = sorted(gap([rng.choice(seeds) for _ in seeds]) for _ in range(10000))
    return dict(
        best=best,
        margin=gap(seeds),
        low=boot[250],
        high=boot[9750],
        passed=boot[250] > 0
        and len(seeds) == 20
        and {r["layout"] for r in rows} == set("ABC"),
    )


def measure(rows, key):
    return mean(cluster(rows, key).values())


def report(out):
    out.mkdir(exist_ok=True, parents=True)
    train = json.loads((HERE / "train.json").read_text())
    tests = json.loads((HERE / "test.json").read_text())
    preds = json.loads((HERE / "predictions.json").read_text())
    source = json.loads((HERE / "outcomes.json").read_text())
    assert preds["test"] == digest(HERE / "test.json")
    assert preds["model"] == digest(HERE / "model.pt")
    assert source["predictions"] == digest(HERE / "predictions.json")
    assert not {r["seed"] for r in train}.intersection(TEST)
    assert len(set((r["seed"], r["layout"]) for r in tests)) == len(tests)
    forecasts = []
    scores = []
    cases = []
    for i, (row, trial) in enumerate(zip(tests, source["trials"], strict=True)):
        s, g = row["seed"], row["layout"]
        assert (s, g) == (trial["seed"], trial["layout"]) and s in TEST
        pairs = trial["pairs"]
        assert len(pairs) == 25
        plan, held = pairs[:20], pairs[20:]
        control = choose(dict(seed=s, group=g, **row["commands"]), plan)["individual"]
        choices = {**control, **{k: preds[k][i]["choice"] for k in MODELS}}
        meta = dict(seed=s, layout=g, turn=row["turn"], juvenile=row["juvenile"])
        scale = 4 if row["juvenile"] else 1
        for pair in pairs:
            for v in pair:
                assert math.isclose(
                    0.5 * (scale * v["food"] + 1 - v["hunger"]),
                    v["individual"],
                    abs_tol=1e-9,
                )
        for a in (0, 1):
            actual = [
                [
                    float(p[a]["food"] > 0),
                    p[a]["food"] * scale,
                    p[a]["hunger"],
                    p[a]["end"],
                ]
                for p in held
            ]
            for model in MODELS:
                prediction = preds[model][i]["predictions"][a]
                f = dict(**meta, model=model, action=a)
                for j, key in enumerate(NAMES):
                    f[key + "_predicted"] = prediction[j]
                    f[key + "_observed"] = mean(t[j] for t in actual)
                    f[key + "_mse"] = mean((t[j] - prediction[j]) ** 2 for t in actual)
                    if j >= 2:
                        f[key + "_persist"] = mean(
                            (t[j] - row["state"][0]) ** 2 for t in actual
                        )
                forecasts.append(f)
        assert choices["agnostic"] == 0
        for rule, a in choices.items():
            scores.append(
                dict(
                    **meta,
                    rule=rule,
                    action=a,
                    utility=mean(p[a]["individual"] for p in held),
                    food=mean(p[a]["food"] for p in held),
                    hunger=mean(p[a]["hunger"] for p in held),
                    feed=mean(p[a]["food"] > 0 for p in held),
                )
            )
        cases.append(
            dict(
                **meta,
                **choices,
                predicted_delta=preds["conditioned"][i]["delta"],
                ensemble_sd=preds["conditioned"][i]["delta_sd"],
                planning_delta=mean(b["individual"] - a["individual"] for a, b in plan),
                heldout_delta=mean(b["individual"] - a["individual"] for a, b in held),
            )
        )
    write(out / "errors.csv", forecasts)
    write(out / "policies.csv", scores)
    write(out / "choices.csv", cases)
    result = gate(scores)
    save(out / "gate.json", dict(protocol=protocol(), **result))
    lines = [
        "# dJEPA-3D · Fresh-seed evaluation",
        "",
        f"{len(train)} training hunts, {sum(len(r['targets']) * 2 for r in train):,} training trajectories. {len(tests)} fresh hunts from {len(set(r['seed'] for r in tests))} seeds, {sum(r['juvenile'] for r in tests)} juveniles. Five independent paired draws per test hunt score all policies. Twenty different paired draws provide the simulator oracle and shuffled-label placebo.",
        "",
        "## Forecast accuracy",
        "",
        "Lower is better. Errors average both candidate actions over individual evaluation outcomes, with equal seed weight. Food uses adult-equivalent portions. Persistence holds initial hunger constant.",
        "",
        "| Predictor | Any feeding Brier | Food RMSE | Mean hunger RMSE | Final hunger RMSE |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in MODELS:
        sub = [x for x in forecasts if x["model"] == k]
        vals = [
            measure(sub, key + "_mse") ** (1 if key == "feed" else 0.5) for key in NAMES
        ]
        lines.append(f"| {k} | " + " | ".join(f"{v:.5f}" for v in vals) + " |")
    lines.append(
        "| Persistence | — | — | "
        + " | ".join(
            f"{measure(forecasts, k + '_persist') ** 0.5:.5f}"
            for k in ("hunger", "end")
        )
        + " |"
    )
    lines += [
        "",
        "## Decisions",
        "",
        "Higher utility is better. Raw food is the hunter's consumption in meal units. Ties select the original proposal. The agnostic model assigns the same value to both actions. Oracle and placebo require simulator draws and are offline references.",
        "",
        "| Policy | Alternatives | Utility | Fed | Raw food | Mean hunger | A utility | B utility | C utility |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in RULES:
        sub = [x for x in scores if x["rule"] == k]
        vals = [measure(sub, v) for v in ("utility", "feed", "food", "hunger")] + [
            measure([x for x in sub if x["layout"] == g], "utility") for g in "ABC"
        ]
        lines.append(
            f"| {k} | {sum(x['action'] for x in sub)} | "
            + " | ".join(f"{v:.6f}" for v in vals)
            + " |"
        )
    lines += [
        "",
        "## Decision gate",
        "",
        f"Best fixed rule — {result['best']}. Model minus the strongest fixed, placebo or agnostic comparator — {result['margin']:+.6f}, 95% seed bootstrap interval [{result['low']:+.6f}, {result['high']:+.6f}]. The strongest comparator is reselected in every resample. Gate — {'pass' if result['passed'] else 'no pass'}.",
        "",
        f"Model and simulator oracle agreed on {sum(c['conditioned'] == c['oracle'] for c in cases)}/{len(cases)} hunts. Among {sum(abs(c['planning_delta']) > 1e-9 for c in cases)} non-tied simulator estimates they agreed on {sum(c['conditioned'] == c['oracle'] and abs(c['planning_delta']) > 1e-9 for c in cases)}.",
        "",
        "[Protocol](../PROTOCOL.md) · [Per-action errors](errors.csv) · [Policy returns](policies.csv) · [Action rankings](choices.csv)",
    ]
    lines += [
        "",
        "## Exploratory check of the predicted action difference",
        "",
        "Root mean squared error for the difference in utility between the alternative and original commands. Predicting zero means expecting equal returns.",
        "",
        "| Reference | Conditioned | Zero difference |",
        "|---|---:|---:|",
    ]
    for k in ("planning_delta", "heldout_delta"):
        errors = [
            dict(
                seed=c["seed"], model=(c[k] - c["predicted_delta"]) ** 2, zero=c[k] ** 2
            )
            for c in cases
        ]
        lines.append(
            f"| {k} | {measure(errors, 'model') ** 0.5:.5f} | {measure(errors, 'zero') ** 0.5:.5f} |"
        )
    (out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "runs")
    p.add_argument("--export", action="store_true")
    a = p.parse_args()
    if a.export:
        export_pairs(a.root)
    report(HERE / "results")
