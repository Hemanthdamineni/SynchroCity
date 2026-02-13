"""
Unified experiment runner for hierarchical PPO traffic control system.

This script serves as the main entry point for batch experiments across multiple
cities and algorithms. It dispatches training runs and collects results.

SCRIPT SEPARATION:
- main.py (this file): Batch experiment runner for multi-city/multi-algorithm training
- scripts/train_city_rl.py: Single-city focused trainer with detailed control

USAGE:
- Use main.py for: Comparative studies, batch processing, algorithm evaluation
- Use scripts/train_city_rl.py for: Focused single-city training, custom parameters
"""

import argparse
import json
import sys
# Pre-import torch to avoid DLL conflicts with Ray/PyArrow on Windows
try:
    import torch
except ImportError:
    pass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add project root to path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from core.algorithms.registry import ALGORITHMS, AlgorithmSpec
from core.algorithms.trainers import validate_city, run_fixed_time
from core.scripts.train_city_rl import train_city_model


def discover_cities(maps_dir: str = "data/maps", nets_dir: str = "sumo_rl/nets") -> List[str]:
    """
    Discover all available cities from sumo_rl/nets (processed networks).
    
    Returns:
        list: Sorted list of city slugs (underscores, not spaces)
    """
    base_root = project_root
    nets_root = base_root / nets_dir
    
    if not nets_root.exists():
        print(f"[WARN] Nets directory not found: {nets_root}")
        return []
    
    cities = []
    for d in sorted(nets_root.iterdir()):
        if not d.is_dir():
            continue
        slug = d.name
        net_file = d / f"{slug}.net.xml"
        rou_file = d / f"{slug}.rou.xml"
        
        if net_file.exists() and rou_file.exists():
            cities.append(slug)
    
    return cities


def get_city_files(
    city_slug: str,
    nets_dir: str = "core/sumo_rl/nets",
) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Get net and route file paths for a city slug.
    
    Returns:
        tuple: (net_file, route_file) or (None, None) if not found
    """
    base_root = project_root
    nets_root = base_root / nets_dir
    
    city_dir = nets_root / city_slug
    if not city_dir.exists():
        return None, None
    
    net_file = city_dir / f"{city_slug}.net.xml"
    rou_file = city_dir / f"{city_slug}.rou.xml"
    
    if not net_file.exists() or not rou_file.exists():
        return None, None
    
    return net_file, rou_file


def run_validate(
    city: str,
    city_slug: str,
    seed: int,
) -> Dict[str, Any]:
    """
    Run validation for a city.
    
    Returns:
        dict: Result with metrics or error
    """
    net_file, rou_file = get_city_files(city_slug)
    
    if not net_file or not rou_file:
        return {
            "city": city,
            "algorithm": "validate",
            "seed": seed,
            "steps": 0,
            "status": "error",
            "error": f"Files not found for {city_slug}",
        }
    
    metrics = validate_city(city, net_file, rou_file, seed=seed)
    
    return {
        "city": city,
        "algorithm": "validate",
        "seed": seed,
        "steps": 0,
        "status": metrics.pop("status"),
        "metrics": metrics,
    }


def run_fixed_time_baseline(
    city: str,
    city_slug: str,
    steps: int,
    seed: int,
) -> Dict[str, Any]:
    """
    Run fixed-time baseline for a city.
    
    Returns:
        dict: Result with metrics or error
    """
    net_file, rou_file = get_city_files(city_slug)
    
    if not net_file or not rou_file:
        return {
            "city": city,
            "algorithm": "fixed_time",
            "seed": seed,
            "steps": steps,
            "status": "error",
            "error": f"Files not found for {city_slug}",
        }
    
    metrics = run_fixed_time(city, net_file, rou_file, steps=steps, seed=seed)
    status = metrics.pop("status")
    error = metrics.pop("error", None)
    
    result = {
        "city": city,
        "algorithm": "fixed_time",
        "seed": seed,
        "steps": steps,
        "status": status,
        "metrics": metrics,
    }
    
    if error:
        result["error"] = error
    
    return result


def run_rl_training(
    city: str,
    city_slug: str,
    algorithm: str,
    steps: int,
    seed: int,
) -> Dict[str, Any]:
    """
    Run RL training using AlgorithmSpec to determine execution path.
    
    Args:
        city: Human-readable city name (spaces)
        city_slug: Machine slug (underscores)
        algorithm: Algorithm name (must be in ALGORITHMS)
        steps: Training steps
        seed: Random seed
    
    Returns:
        dict: Result with metrics or error
    """
    # Get algorithm spec
    algo_spec = ALGORITHMS.get(algorithm)
    if not algo_spec:
        return {
            "city": city,
            "algorithm": algorithm,
            "seed": seed,
            "steps": steps,
            "status": "error",
            "error": f"Unknown algorithm: {algorithm}",
        }
    
    # Check if this algorithm supports training
    if algo_spec.trainer is None:
        return {
            "city": city,
            "algorithm": algorithm,
            "seed": seed,
            "steps": steps,
            "status": "error",
            "error": f"{algorithm} does not support training",
        }
    
    # Handle hierarchical_ppo explicitly
    if algo_spec.trainer == "hierarchical_ppo":
        return {
            "city": city,
            "algorithm": algorithm,
            "seed": seed,
            "steps": steps,
            "status": "error",
            "error": "hierarchical_ppo not yet implemented",
        }
    
    # Handle sb3_ppo (flat_ppo, ppo_gnn)
    if algo_spec.trainer == "sb3_ppo":
        print(f"[RUN] Training {algorithm} on {city}")
        try:
            metrics = train_city_model(
                city_name=city,
                algorithm="PPO",
                steps=steps,
                seed=seed,
            )
            
            return {
                "city": city,
                "algorithm": algorithm,
                "seed": seed,
                "steps": steps,
                "status": "completed",
                "metrics": metrics,
            }
        
        except Exception as e:
            return {
                "city": city,
                "algorithm": algorithm,
                "seed": seed,
                "steps": steps,
                "status": "error",
                "error": str(e),
            }
    
    # Catch unknown trainer types
    return {
        "city": city,
        "algorithm": algorithm,
        "seed": seed,
        "steps": steps,
        "status": "error",
        "error": f"Unknown trainer type: {algo_spec.trainer}",
    }


def expand_selection(
    selection: str,
    available: List[str],
) -> List[str]:
    """
    Expand 'all' or comma-separated list.
    
    Args:
        selection: 'all' or 'item1,item2,item3'
        available: List of valid items
    
    Returns:
        list: Selected items
    """
    if selection.lower() == "all":
        return available
    
    selected = [s.strip() for s in selection.split(",")]
    invalid = [s for s in selected if s not in available]
    
    if invalid:
        print(f"[WARN] Unknown items: {invalid}")
    
    return [s for s in selected if s in available]


def main():
    parser = argparse.ArgumentParser(
        description="Run experiments across maps × algorithms"
    )
    parser.add_argument(
        "--maps",
        default="all",
        help="City maps: 'all' or comma-separated slugs (e.g., Abu_Dhabi,Amsterdam)",
    )
    parser.add_argument(
        "--algorithms",
        default="all",
        help="Algorithms: 'all' or comma-separated (e.g., validate,flat_ppo)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50000,
        help="Training steps per city (for RL algorithms)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without running",
    )
    
    args = parser.parse_args()
    
    # Discover available cities
    cities_slugs = discover_cities()
    if not cities_slugs:
        print("[ERROR] No cities discovered. Check sumo_rl/nets/ directory.")
        sys.exit(1)
    
    print(f"[DISCOVER] Found {len(cities_slugs)} cities")
    
    # Expand selections
    selected_cities = expand_selection(args.maps, cities_slugs)
    all_algos = list(ALGORITHMS.keys())
    selected_algos = expand_selection(args.algorithms, all_algos)
    
    if not selected_cities:
        print("[ERROR] No cities selected.")
        sys.exit(1)
    
    if not selected_algos:
        print("[ERROR] No algorithms selected.")
        sys.exit(1)
    
    print(f"[SELECT] Cities: {len(selected_cities)} / {len(cities_slugs)}")
    print(f"[SELECT] Algorithms: {len(selected_algos)} / {len(all_algos)}")
    print(f"[SELECT] Total runs: {len(selected_cities) * len(selected_algos)}")
    print()
    
    # Collect all results
    all_results: List[Dict[str, Any]] = []
    
    # Run experiments
    total = len(selected_cities) * len(selected_algos)
    completed = 0
    failed = 0
    
    for city_slug in selected_cities:
        city_name = city_slug.replace("_", " ")
        
        for algo_name in selected_algos:
            completed += 1
            algo_spec = ALGORITHMS[algo_name]
            
            print(f"[{completed}/{total}] {city_name} × {algo_name}")
            
            result: Dict[str, Any] = {
                "city": city_name,
                "city_slug": city_slug,
                "algorithm": algo_name,
                "seed": args.seed,
                "steps": args.steps if algo_spec.learning else 0,
                "timestamp": datetime.utcnow().isoformat(),
            }
            
            if args.dry_run:
                result["status"] = "planned"
                print(f"  [DRY-RUN] Would run {algo_name} on {city_name}")
            else:
                try:
                    if algo_name == "validate":
                        run_result = run_validate(city_name, city_slug, args.seed)
                    elif algo_name == "fixed_time":
                        run_result = run_fixed_time_baseline(
                            city_name, city_slug, args.steps, args.seed
                        )
                    else:
                        # RL algorithms
                        run_result = run_rl_training(
                            city_name, city_slug, algo_name, args.steps, args.seed
                        )
                    
                    result.update(run_result)
                    
                    if result.get("status") == "error":
                        failed += 1
                        print(f"  [ERROR] {result.get('error', 'Unknown error')}")
                    else:
                        print(f"  [OK] {result.get('status')}")
                
                except Exception as e:
                    result["status"] = "error"
                    result["error"] = str(e)
                    failed += 1
                    print(f"  [ERROR] {str(e)}")
            
            all_results.append(result)
    
    # Write summary
    summary_dir = project_root / "logs"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_file = summary_dir / "experiment_summary.json"
    
    summary = {
        "generated_at": datetime.utcnow().isoformat(),
        "command": " ".join(sys.argv),
        "configuration": {
            "cities": len(selected_cities),
            "algorithms": len(selected_algos),
            "steps": args.steps,
            "seed": args.seed,
            "dry_run": args.dry_run,
        },
        "results": all_results,
        "statistics": {
            "total": len(all_results),
            "completed": sum(1 for r in all_results if r.get("status") in ["completed", "validated"]),
            "planned": sum(1 for r in all_results if r.get("status") == "planned"),
            "errors": sum(1 for r in all_results if r.get("status") == "error"),
        },
    }
    
    with summary_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    
    print()
    print(f"{'='*70}")
    print(f"[SUMMARY] Results written to: {summary_file}")
    print(f"[SUMMARY] Completed: {summary['statistics']['completed']}")
    print(f"[SUMMARY] Errors: {summary['statistics']['errors']}")
    print(f"{'='*70}")
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
