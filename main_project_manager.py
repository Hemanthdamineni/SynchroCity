#!/usr/bin/env python3
"""
Main Project Manager for Unity Traffic Simulation with YOLO and RL
Manages the complete pipeline and provides a unified interface
"""

import os
import sys
import subprocess
import argparse
import time
import threading
import json
from pathlib import Path
from datetime import datetime

class TrafficSimulationManager:
    def __init__(self):
        """Initialize the project manager"""
        self.project_root = Path(__file__).parent
        self.unity_project = self.project_root / "Unity-City-Project"
        self.yolo_dir = self.project_root / "Yolo-Object-Detection"
        self.rl_dir = self.project_root / "RL-Neural-Network"
        
        # Active processes
        self.processes = {}
        self.running = False
        
        print("[MANAGER] Traffic Simulation Project Manager")
        print(f"[INFO] Project root: {self.project_root}")
        
    def check_environment(self):
        """Check if environment is properly set up"""
        print("[INFO] Checking environment...")
        
        # Check directories
        required_dirs = [self.unity_project, self.yolo_dir, self.rl_dir]
        for directory in required_dirs:
            if not directory.exists():
                print(f"[ERROR] Missing directory: {directory}")
                return False
            print(f"[SUCCESS] Found: {directory.name}")
        
        # Check key files (only those that actually exist in the project)
        key_files = [
            self.yolo_dir / "inference.py",
            self.yolo_dir / "Unity2PythonReceiver.py",
            self.rl_dir / "hierarchical_ppo" / "main.py",
        ]
        
        for file_path in key_files:
            if not file_path.exists():
                print(f"[ERROR] Missing file: {file_path}")
                return False
            print(f"[SUCCESS] Found: {file_path.name}")
        
        return True
    
    def setup_project(self):
        """Setup the project environment using pixi"""
        print("[INFO] Setting up project...")
        
        try:
            env = os.environ.copy()
            env['PYTHONIOENCODING'] = 'utf-8'
            
            result = subprocess.run(["pixi", "install"], 
                                  capture_output=True, text=True, 
                                  cwd=self.project_root, env=env)
            if result.returncode == 0:
                print("[SUCCESS] Project setup completed via pixi")
                return True
            else:
                print(f"[ERROR] Setup failed: {result.stderr}")
                return False
        except FileNotFoundError:
            print("[ERROR] pixi not found. Install from: https://pixi.sh/")
            return False
        except Exception as e:
            print(f"[ERROR] Setup error: {e}")
            return False
    
    def start_component(self, component_name, script_path, args=None):
        """Start a project component"""
        if args is None:
            args = []

        cmd = [sys.executable, str(script_path)] + args
        print(f"[START] Starting {component_name}...")

        try:
            # SECURITY: Avoid shell=True to prevent command injection
            process = subprocess.Popen(cmd, cwd=script_path.parent, shell=False)
            self.processes[component_name] = process
            time.sleep(2)  # Wait for startup

            if process.poll() is None:
                print(f"[SUCCESS] {component_name} started successfully")
                return True
            else:
                print(f"[ERROR] {component_name} failed to start")
                return False
        except Exception as e:
            print(f"[ERROR] Error starting {component_name}: {e}")
            return False
    
    def run_data_collection(self, duration=30):
        """Run data collection from Unity"""
        print(f"[DATA] Starting data collection for {duration} minutes...")

        # Use the actual Unity2PythonReceiver script
        receiver_script = self.yolo_dir / "Unity2PythonReceiver.py"
        if not receiver_script.exists():
            print(f"[ERROR] Unity receiver script not found: {receiver_script}")
            print("[INFO] Please ensure Unity2PythonReceiver.py exists in Yolo-Object-Detection/")
            return False

        success = self.start_component(
            "Unity Data Receiver",
            receiver_script
        )

        if success:
            print("[UNITY] Please start Unity simulation now...")
            time.sleep(duration * 60)  # Wait for specified duration
            self.stop_component("Unity Data Receiver")

        return success

    def train_yolo(self):
        """Train YOLO model"""
        print("[TRAIN] Training YOLO model...")
        print("[INFO] YOLO training requires:")
        print("  1. Training dataset (images + labels)")
        print("  2. dataset.yaml configuration file")
        print("  3. ultralytics package: pip install ultralytics")
        print("")
        print("[INFO] To train on custom data:")
        print("  1. Collect images using run-data-collection")
        print("  2. Label images with bounding boxes")
        print("  3. Create dataset.yaml with class definitions")
        print("  4. Run: yolo detect train data=dataset.yaml model=yolov8n.pt epochs=50")
        print("")
        print("[WARN] Automated training pipeline not yet implemented")
        return False
    
    def run_complete_pipeline(self):
        """Run the complete pipeline"""
        print("[PIPELINE] Starting complete pipeline...")
        
        # Clean up any existing processes that might hold ports
        print("[CLEANUP] Checking for existing Python processes...")
        self._cleanup_processes()
        
        # Start Unity data receiver (binds to port 25002)
        receiver_success = self.start_component(
            "Unity Data Receiver",
            self.yolo_dir / "Unity2PythonReceiver.py"
        )
        
        if not receiver_success:
            return False
        
        # Wait for receiver to initialize
        print("[INFO] Waiting for Unity Data Receiver to initialize...")
        time.sleep(3)
        
        print("[SUCCESS] Pipeline ready for Unity connection!")
        print("[INFO] Unity should connect to localhost:25002")
        print("[STOP] Press Ctrl+C to stop")
        
        self.running = True
        try:
            while self.running:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[STOP] Stopping pipeline...")
            self.stop_all_components()
        
        return True
    
    def _cleanup_processes(self):
        """Cross-platform process cleanup"""
        import platform
        try:
            if platform.system() == "Windows":
                subprocess.run(["taskkill", "/F", "/IM", "python.exe"], 
                             capture_output=True, text=True)
            else:
                # Unix-like: find and kill python processes on our ports
                subprocess.run(["pkill", "-f", "Unity2PythonReceiver"], 
                             capture_output=True, text=True)
                subprocess.run(["pkill", "-f", "inference.py"], 
                             capture_output=True, text=True)
            print("[CLEANUP] Process cleanup completed")
        except Exception as e:
            print(f"[CLEANUP] Cleanup note: {e}")
    
    def run_original_rl(self):
        """Run the RL training system"""
        print("[RL] Starting RL training system...")
        
        rl_main = self.rl_dir / "hierarchical_ppo" / "main.py"
        if not rl_main.exists():
            print(f"[ERROR] RL main script not found: {rl_main}")
            return False
        
        try:
            subprocess.run([sys.executable, str(rl_main), "--dry-run"], 
                         cwd=rl_main.parent)
            return True
        except Exception as e:
            print(f"[ERROR] Error running RL: {e}")
            return False
    
    def test_pipeline(self):
        """Test the complete pipeline"""
        print("[TEST] Testing complete pipeline...")
        
        os.chdir(self.yolo_dir)
        
        # Test YOLO inference
        result = subprocess.run([
            sys.executable, "-c",
            "from inference import load_model; print('YOLO module OK')"
        ], capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"[ERROR] YOLO test failed: {result.stderr}")
            return False
        
        print("[SUCCESS] YOLO module loads correctly")
        return True
    
    def stop_component(self, component_name):
        """Stop a specific component"""
        if component_name in self.processes:
            process = self.processes[component_name]
            if process.poll() is None:
                process.terminate()
                process.wait()
            del self.processes[component_name]
            print(f"[STOP] Stopped {component_name}")
    
    def stop_all_components(self):
        """Stop all running components"""
        self.running = False
        for name in list(self.processes.keys()):
            self.stop_component(name)
    
    def cleanup_old_files(self):
        """Clean up generated/temporary files"""
        print("[CLEANUP] Cleaning up temporary files...")
        
        patterns_to_clean = [
            self.project_root / "trips.trips.xml",  # Generated SUMO file
            self.yolo_dir / "inference_results" / "*.jpg",
            self.yolo_dir / "inference_results" / "*.png",
        ]
        
        removed_count = 0
        for pattern in patterns_to_clean:
            if "*" in str(pattern):
                # Glob pattern
                for f in pattern.parent.glob(pattern.name):
                    try:
                        f.unlink()
                        removed_count += 1
                    except Exception:
                        pass
            elif pattern.exists():
                try:
                    pattern.unlink()
                    print(f"[REMOVED] Removed: {pattern.name}")
                    removed_count += 1
                except Exception as e:
                    print(f"[WARNING] Could not remove {pattern.name}: {e}")
        
        print(f"[SUCCESS] Cleaned up {removed_count} files")
    
    def show_status(self):
        """Show project status"""
        print("\n[STATUS] Project Status:")
        print(f"   Project root: {self.project_root}")
        print(f"   Unity project: {'[OK]' if self.unity_project.exists() else '[MISSING]'}")
        print(f"   YOLO directory: {'[OK]' if self.yolo_dir.exists() else '[MISSING]'}")
        print(f"   RL directory: {'[OK]' if self.rl_dir.exists() else '[MISSING]'}")
        
        print(f"\n[PROCESSES] Running processes:")
        for name, process in self.processes.items():
            status = "Running" if process.poll() is None else "Stopped"
            print(f"   {name}: {status}")
        
        # Check for trained YOLO models
        yolo_models = list(self.yolo_dir.rglob("best.pt"))
        print(f"\n[YOLO MODELS] Found: {len(yolo_models)}")
        for model in yolo_models[-3:]:
            print(f"   {model.relative_to(self.project_root)}")
        
        # Check for traffic prediction models
        traffic_models_dir = self.project_root / "Traffic-Congestion-Predictor" / "models"
        if traffic_models_dir.exists():
            models = list(traffic_models_dir.glob("*.pkl"))
            print(f"\n[TRAFFIC MODELS] Found: {len(models)}")
        else:
            print(f"\n[TRAFFIC MODELS] No models directory yet")

def main():
    parser = argparse.ArgumentParser(description='Traffic Simulation Project Manager')
    parser.add_argument('action', choices=[
        'setup', 'collect-data', 'train-yolo', 'run-pipeline', 
        'run-original-rl', 'test', 'cleanup', 'status'
    ], help='Action to perform')
    parser.add_argument('--duration', type=int, default=30, 
                       help='Duration for data collection (minutes)')
    
    args = parser.parse_args()
    
    manager = TrafficSimulationManager()
    
    if not manager.check_environment():
        print("[ERROR] Environment check failed. Please ensure all directories and files are present.")
        sys.exit(1)
    
    if args.action == 'setup':
        success = manager.setup_project()
    elif args.action == 'collect-data':
        success = manager.run_data_collection(args.duration)
    elif args.action == 'train-yolo':
        success = manager.train_yolo()
    elif args.action == 'run-pipeline':
        manager.running = True
        success = manager.run_complete_pipeline()
    elif args.action == 'run-original-rl':
        success = manager.run_original_rl()
    elif args.action == 'test':
        success = manager.test_pipeline()
    elif args.action == 'cleanup':
        manager.cleanup_old_files()
        success = True
    elif args.action == 'status':
        manager.show_status()
        success = True
    else:
        print(f"[ERROR] Unknown action: {args.action}")
        success = False
    
    if success:
        print(f"\n[SUCCESS] Action '{args.action}' completed successfully!")
    else:
        print(f"\n[ERROR] Action '{args.action}' failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()