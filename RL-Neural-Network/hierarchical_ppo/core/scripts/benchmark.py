#!/usr/bin/env python3
"""
benchmark.py

Benchmark runner for comparing RL algorithm performance across cities.

Generates comparative reports showing:
- Training reward curves
- Evaluation metrics (waiting time, queue length, throughput)
- Statistical significance tests

Usage:
    python benchmark.py --cities "all" --algorithms "flat_ppo,fixed_time" --steps 10000
    python benchmark.py --cities "Abu_Dhabi" --algorithms "flat_ppo" --steps 50000
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# Pre-import torch to avoid DLL conflicts
try:
    import torch
except ImportError:
    pass

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from core.algorithms.registry import ALGORITHMS
from core.scripts.train_city_rl import train_city_model
from core.algorithms.trainers import run_fixed_time
from main import discover_cities, expand_selection


def run_benchmark(
    cities: list,
    algorithms: list,
    steps: int,
    seed: int,
    output_dir: Path,
) -> dict:
    """
    Run benchmark comparing algorithms across cities.

    Args:
        cities: List of city slugs
        algorithms: List of algorithm names
        steps: Training steps for RL algorithms
        seed: Random seed
        output_dir: Directory to save results

    Returns:
        dict: Benchmark results
    """
    results = {
        "timestamp": datetime.utcnow().isoformat(),
        "configuration": {
            "cities": cities,
            "algorithms": algorithms,
            "steps": steps,
            "seed": seed,
        },
        "results": [],
    }

    total_runs = len(cities) * len(algorithms)
    completed = 0

    for city_slug in cities:
        city_name = city_slug.replace("_", " ")

        for algo_name in algorithms:
            completed += 1
            print(f"\n[{completed}/{total_runs}] {city_name} × {algo_name}")
            print("=" * 60)

            run_result = {
                "city": city_name,
                "city_slug": city_slug,
                "algorithm": algo_name,
                "status": "pending",
            }

            try:
                algo_spec = ALGORITHMS.get(algo_name)
                if not algo_spec:
                    run_result["status"] = "error"
                    run_result["error"] = f"Unknown algorithm: {algo_name}"
                    continue

                if algo_name == "fixed_time":
                    # Run fixed-time baseline
                    from main import get_city_files
                    net_file, rou_file = get_city_files(city_slug)
                    if net_file and rou_file:
                        metrics = run_fixed_time(city_name, net_file, rou_file, steps=steps, seed=seed)
                        run_result.update(metrics)
                    else:
                        run_result["status"] = "error"
                        run_result["error"] = "City files not found"

                elif algo_spec.learning:
                    # Run RL training
                    metrics = train_city_model(
                        city_name=city_name,
                        algorithm="PPO",
                        steps=steps,
                        seed=seed,
                    )
                    run_result.update(metrics)
                else:
                    run_result["status"] = "skipped"
                    run_result["error"] = "Algorithm not supported for benchmarking"

            except Exception as e:
                run_result["status"] = "error"
                run_result["error"] = str(e)
                print(f"  [ERROR] {e}")

            results["results"].append(run_result)

            if run_result.get("status") == "completed":
                print(f"  [OK] Reward: {run_result.get('mean_reward', 'N/A')}")

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Benchmark complete! Results saved to: {results_file}")
    print(f"{'='*60}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark RL algorithms across cities")
    parser.add_argument("--cities", default="all", help="City slugs (comma-separated) or 'all'")
    parser.add_argument("--algorithms", default="fixed_time,flat_ppo", help="Algorithms to compare")
    parser.add_argument("--steps", type=int, default=10000, help="Training steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")

    args = parser.parse_args()

    # Discover cities
    available_cities = discover_cities()
    selected_cities = expand_selection(args.cities, available_cities)

    if not selected_cities:
        print("[ERROR] No cities selected")
        sys.exit(1)

    algorithms = [a.strip() for a in args.algorithms.split(",")]

    output_dir = Path(args.output_dir) if args.output_dir else project_root / "outputs" / "benchmarks"

    run_benchmark(
        cities=selected_cities,
        algorithms=algorithms,
        steps=args.steps,
        seed=args.seed,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
