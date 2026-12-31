"""Reconcile public V3.8 metrics without model weights or emulator screenshots."""
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean
from v37.protocol import APPS, CASES, GOALS, MODES, SEEDS, STATES

ROOT = Path(__file__).resolve().parent / "results"


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_device(plan, trials):
    specs = {x["id"]: x for x in plan["cases"] + plan["failures"]}
    main = set(product(APPS, (c["id"] for c in CASES), SEEDS, MODES))
    regression = set(product(["files"], (c["id"] for c in plan["failures"]),
                             [38], ["before", *MODES]))
    expected = main | regression
    require(len(expected) == plan["trial_count"], "schedule mismatch")
    seen = set()
    for r in trials:
        key = r["app"], r["case"], int(r["seed"]), r["branch"]
        require(key in expected and key not in seen, f"unexpected or repeated trial {key}")
        seen.add(key)
        for name, group in (("main", main), ("regression", regression)):
            require(r[name] == str(int(key in group)), f"wrong membership: {key}")
        c = specs[r["case"]]
        require(1 <= int(r["steps"]) <= c["budget"], f"invalid step count: {key}")
        require(r["passed"] == str(int(r["reason"] == "pass")), f"inconsistent outcome: {key}")
        require(r["dropped"] == str(int(0 <= c["drop"] < int(r["steps"]))), f"wrong drop: {key}")
    require(seen == expected, "incomplete device table")
    return len(main), len(regression), len(main & regression)


def summary():
    plan = json.loads((ROOT / "protocol.json").read_text(encoding="utf8"))
    require((plan["cases"], plan["goals"], plan["train_states"]) == (CASES, GOALS, STATES),
            "public plan differs from the experiment protocol")
    trials = rows("device.csv")
    a, b, overlap = validate_device(plan, trials)
    print(f"Android trials: {a} main + {b} regression - {overlap} shared = {len(trials)}")
    for column in ("main", "regression"):
        for method in ("before", *MODES):
            part = [r for r in trials if r[column] == "1" and r["branch"] == method]
            if not part:
                continue
            passed = [int(r["steps"]) for r in part if r["passed"] == "1"]
            avg = f"{mean(passed):.2f}" if passed else "n/a"
            print(f"{column:11} {method:6} {len(passed):2}/{len(part)}  mean steps on success: {avg}")
    fits = json.loads((ROOT / "training.json").read_text(encoding="utf8"))
    keys = {(x["seed"], x["method"], x["arm"]) for x in fits}
    require(len(fits) == len(keys) and keys == set(product(SEEDS, MODES, plan["arms"])),
            "incomplete training design")
    branch = [f for f in fits if f["method"] == "ppo"]
    print(f'PPO: {sum(f["episodes"] for f in branch)} trajectories, '
          f'{sum(f["decisions"] for f in branch)} decisions')
    table = rows("ablation.csv")
    for method in MODES:
        part = {r["variant"]: r for r in table
                if r["phase"] == "prevention" and r["branch"] == method}
        require(set(part) == set(plan["arms"]), "incomplete ablation")
        lost = [int(part[k]["prior_files_lost"]) for k in ("new", "replay")]
        print(f"Six-shot adaptation ({method} start), old paths lost: {lost[0]} -> {lost[1]} with replay")


if __name__ == "__main__":
    summary()
