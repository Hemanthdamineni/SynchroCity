"""
Trainer implementations for non-RL algorithms.
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any

# Add SUMO tools to path
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)

# Add project root
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

try:
    from sumo_rl import SumoEnvironment
except ImportError:
    SumoEnvironment = None


def validate_city(
    city_name: str,
    net_file: Path,
    route_file: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Validate that a city's network and route files are usable.
    
    Returns:
        dict: Metrics dict with validation status
    """
    result = {
        "mean_reward": None,
        "mean_queue_length": None,
        "mean_waiting_time": None,
        "throughput": None,
        "timesteps": 0,
        "seed": seed,
        "status": "validated",
    }
    
    # Check net file
    if not net_file or not net_file.exists():
        result["status"] = "error"
        result["error"] = f"Net file not found: {net_file}"
        return result
    
    # Check route file
    if not route_file or not route_file.exists():
        result["status"] = "error"
        result["error"] = f"Route file not found: {route_file}"
        return result
    
    # Try to instantiate environment briefly to validate structure
    if SumoEnvironment is None:
        result["status"] = "error"
        result["error"] = "SumoEnvironment not available"
        return result
    
    try:
        print(f"[VALIDATE] Checking {city_name}...")
        env = SumoEnvironment(
            net_file=str(net_file),
            route_file=str(route_file),
            use_gui=False,
            num_seconds=1,  # Just 1 second to test
            single_agent=True,
        )
        
        # Check if there are traffic lights
        num_tls = len(env.ts_ids) if hasattr(env, 'ts_ids') else 0
        if num_tls == 0:
            result["status"] = "warning"
            result["warning"] = "No traffic lights found in network"
        
        env.close()
        result["status"] = "validated"
        print(f"[VALIDATE] {city_name} is valid ({num_tls} traffic lights)")
        
    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)
        print(f"[VALIDATE] {city_name} validation failed: {e}")
    
    return result


def run_fixed_time(
    city_name: str,
    net_file: Path,
    route_file: Path,
    steps: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run SUMO with fixed signal timing (no learning).
    
    This is a baseline controller that cycles through traffic light phases without
    adapting to traffic conditions. It serves as a performance baseline for comparison
    with learning-based approaches.
    
    Metrics collected:
    - mean_waiting_time: Average time vehicles spend waiting at traffic lights.
                         Derived from SumoEnvironment.metrics['total_waiting_time'].
                         Lower is better (less congestion).
    
    - mean_queue_length: Average number of vehicles queued at intersections.
                         Derived from SumoEnvironment.metrics['total_queue_length'].
                         Lower is better (less congestion).
    
    - throughput: Number of simulation steps completed. A proxy for how many vehicle
                  movements were simulated, not actual vehicle count.
    
    Returns:
        dict: Metrics dict with collected measurements
    """
    result = {
        "mean_reward": None,
        "mean_queue_length": 0.0,
        "mean_waiting_time": 0.0,
        "throughput": 0.0,
        "timesteps": 0,
        "seed": seed,
        "status": "completed",
    }
    
    step_count = 0
    
    # Validate files exist
    if not net_file or not net_file.exists():
        result["status"] = "error"
        result["error"] = f"Net file not found: {net_file}"
        return result
    
    if not route_file or not route_file.exists():
        result["status"] = "error"
        result["error"] = f"Route file not found: {route_file}"
        return result
    
    if SumoEnvironment is None:
        result["status"] = "error"
        result["error"] = "SumoEnvironment not available"
        return result
    
    try:
        print(f"[FIXED_TIME] Running {city_name} for {steps} steps...")
        
        env = SumoEnvironment(
            net_file=str(net_file),
            route_file=str(route_file),
            use_gui=False,
            num_seconds=200,
            single_agent=True,
            yellow_time=4,
            min_green=5,
            max_green=60,
        )
        
        total_waiting_time = 0.0
        total_queue_length = 0.0
        total_vehicles = 0
        step_count = 0
        
        # Run simulation without learning
        observation, info = env.reset()
        
        for step in range(steps):
            # Keep all traffic lights at phase 0 (fixed timing).
            # No adaptation to current traffic state.
            action = 0
            
            step_result = env.step(action)
            if len(step_result) == 4:
                observation, reward, terminated, info = step_result # type: ignore
                truncated = False
            else:
                observation, reward, terminated, truncated, info = step_result
            
            # Extract metrics if available from the environment
            if hasattr(env, 'metrics') and isinstance(env.metrics, list) and len(env.metrics) > 0:
                last_metric = env.metrics[-1]
                if isinstance(last_metric, dict):
                    if 'total_waiting_time' in last_metric:
                        total_waiting_time += float(last_metric['total_waiting_time'])
                    if 'total_queue_length' in last_metric:
                        total_queue_length += float(last_metric['total_queue_length'])
            
            step_count += 1
            
            if (step + 1) % 100 == 0:
                print(f"  Step {step + 1}/{steps}")
        
        env.close()
        
        # Calculate averages
        if step_count > 0:
            result["mean_waiting_time"] = total_waiting_time / step_count
            result["mean_queue_length"] = total_queue_length / step_count
            # Throughput represents steps completed; multiply by vehicles per step if needed
            result["throughput"] = step_count
        
        result["timesteps"] = step_count
        result["status"] = "completed"
        print(f"[FIXED_TIME] Completed {city_name}")
        
    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)
        result["timesteps"] = step_count
        print(f"[FIXED_TIME] {city_name} failed: {e}")
    
    return result
