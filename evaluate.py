"""Evaluate VoP-Former on the selected test split."""

import argparse
import csv
from pathlib import Path

import numpy as np

from model import VoPFormer
from pipeline import BUDGETS, DATASETS, ROOT, load_checkpoint, prepare
from scheduler import LearnedPolicy, PeriodicPolicy, simulate_batched


def policies(scene, weights, seeds, device):
    for seed in seeds:
        model = VoPFormer(d=48, t_layers=1)
        model.load_state_dict(weights[f"vopt_seed{seed}"])
        yield f"VoP-Former/{seed}", LearnedPolicy(
            model, scene.rf, scene.ep, rule_fallback=True, lam=0.1, dev=device
        )


def evaluate(scene, weights, budgets, seeds, device):
    table = scene.table
    fast_ade = float(table.err_fast[:, 0].mean(dtype=np.float64))
    oracles = {r: simulate_batched(table, PeriodicPolicy(), r, oracle=True)["ADE"] for r in budgets}
    results = []
    for name, policy in policies(scene, weights, seeds, device):
        for rho in budgets:
            m = simulate_batched(table, policy, rho)
            denom = fast_ade - oracles[rho]
            vcr = (fast_ade - m["ADE"]) / denom if denom > 1e-9 else float("nan")
            results.append(
                dict(
                    method=name,
                    rho=rho,
                    ADE=m["ADE"],
                    w_ADE=m["w_ADE"],
                    VCR=vcr,
                    call_ratio=m["call_ratio"],
                    cache_ratio=m["cache_ratio"],
                    fast_ADE=fast_ade,
                    oracle_ADE=oracles[rho],
                )
            )
    for rho in budgets:
        rows = [r for r in results if r["method"].startswith("VoP-Former/") and r["rho"] == rho]
        results.append(
            dict(
                method="VoP-Former",
                rho=rho,
                **{
                    key: float(np.mean([r[key] for r in rows]))
                    for key in rows[0]
                    if key not in ("method", "rho")
                },
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--stdan", type=Path, default=ROOT / "external/stdan")
    parser.add_argument("--weights", type=Path, help="Checkpoint file for this dataset")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--budgets", nargs="+", type=float, default=BUDGETS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument("--output", type=Path, help="Optional CSV path")
    args = parser.parse_args()
    if args.episodes < 1 or any(not 0 < r <= 1 for r in args.budgets):
        parser.error("Use positive episode counts and budgets in (0, 1].")
    if len(set(args.budgets)) != len(args.budgets) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Each seed and budget must be unique.")
    weights = load_checkpoint(args.dataset, args.weights)
    if not all(f"vopt_seed{s}" in weights for s in args.seeds):
        parser.error("Choose --seeds matching the trained scheduler weights.")
    scene = prepare(args.dataset, args.data, args.stdan, weights, args.device, args.episodes)
    rows = evaluate(scene, weights, args.budgets, args.seeds, args.device)
    print(
        f"{'Method':<18} {'rho':>6} {'ADE (m)':>10} {'w-ADE (m)':>10} {'VCR':>8} {'calls':>8} {'cache':>8}"
    )
    for row in rows:
        print(
            "{method:<18} {rho:6.2f} {ADE:10.4f} {w_ADE:10.4f} {VCR:8.4f} "
            "{call_ratio:8.2%} {cache_ratio:8.2%}".format(**row)
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
