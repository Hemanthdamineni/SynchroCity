# SynchroCity Roadmap

> Intelligent Traffic Management System — Master Plan
> Last updated: 2026-09-02

---

## Epic 1: Infrastructure & Project Setup

### Story 1.1: Fix Project Orchestration
- **Task 1.1.1:** Fix `main_project_manager.py` path mismatches
  - Update directory paths to use hyphens instead of spaces
  - Test all actions (`setup`, `status`, `cleanup`)
- **Task 1.1.2:** Add cross-platform compatibility
  - Replace `taskkill` with cross-platform process termination
  - Handle Windows/Linux path differences
- **Task 1.1.3:** Add missing license and contribution files
  - Add `LICENSE` (MIT)
  - Add `CONTRIBUTING.md`

### Story 1.2: Environment & Dependencies
- **Task 1.2.1:** Verify pixi environment on current platform
  - Run `pixi install` and resolve any issues
  - Document SUMO installation requirements
- **Task 1.2.2:** Add testing infrastructure
  - Set up pytest configuration
  - Add initial unit tests for core utilities

---

## Epic 2: RL Neural Network — Traffic Signal Control

### Story 2.1: Implement Hierarchical PPO (Flagship Algorithm)
- **Task 2.1.1:** Design hierarchical controller architecture
  - Define high-level (regional) and low-level (intersection) policies
  - Design GNN message-passing between regions
- **Task 2.1.2:** Implement hierarchical trainer
  - Extend `core/algorithms/trainers.py`
  - Add multi-level policy update logic
- **Task 2.1.3:** Integrate with existing registry
  - Replace stub in `main.py` with actual implementation
  - Add to `core/algorithms/registry.py`

### Story 2.2: Improve Training Pipeline
- **Task 2.2.1:** Add experiment tracking (Weights & Biases or TensorBoard)
  - Log rewards, travel time, queue length per episode
  - Save best model checkpoints
- **Task 2.2.2:** Add hyperparameter tuning
  - Set up Ray Tune or Optuna integration
  - Define search spaces for PPO/DQN/GNN params
- **Task 2.2.3:** Benchmark against baselines
  - Run fixed-time and round-robin comparisons
  - Generate performance reports

### Story 2.3: Multi-City Generalization
- **Task 2.3.1:** Test on additional SUMO networks
  - Add more `.net.xml` files
  - Verify GNN handles varying graph sizes
- **Task 2.3.2:** Add transfer learning support
  - Pre-train on one city, fine-tune on another
  - Measure adaptation speed

---

## Epic 3: Object Detection (YOLO)

### Story 3.1: Train Custom YOLO Model
- **Task 3.1.1:** Prepare training dataset
  - Run Unity simulation to capture traffic images
  - Use `Unity2PythonReceiver.py` to collect and label data
- **Task 3.1.2:** Train YOLOv8 on traffic data
  - Configure training YAML (vehicle classes: car, bus, truck, motorcycle, bicycle)
  - Run training with appropriate augmentation
- **Task 3.1.3:** Evaluate and optimize model
  - Benchmark mAP, inference speed
  - Export to ONNX/TensorRT for deployment

### Story 3.2: Real-Time Inference Pipeline
- **Task 3.2.1:** Fix hardcoded paths in `inference.py`
  - Make model path configurable via CLI/env
  - Add model auto-download/fallback
- **Task 3.2.2:** Optimize for edge deployment
  - Add batch inference mode
  - Benchmark on CPU vs GPU

---

## Epic 4: Traffic Congestion Prediction

### Story 4.1: Train Prediction Models
- **Task 4.1.1:** Run `TrafficPrediction.ipynb` to completion
  - Perform EDA on `traffic.csv`
  - Train per-junction models
- **Task 4.1.2:** Save trained models
  - Create `models/` directory
  - Serialize models as `.pkl` files with proper naming

### Story 4.2: Enhance Prediction System
- **Task 4.2.1:** Add time-series forecasting (LSTM/Transformer)
  - Compare with baseline ML models
  - Add multi-step ahead prediction
- **Task 4.2.2:** Expand dataset
  - Collect more data from SUMO simulations
  - Add features: weather, events, day-of-week

---

## Epic 5: 3D Simulation (Unity + SUMO)

### Story 5.1: Establish Co-Simulation Pipeline
- **Task 5.1.1:** Verify SUMO2Unity integration
  - Run a basic simulation scenario
  - Capture and verify results files
- **Task 5.1.2:** Create reusable simulation scenarios
  - Define 3-5 standard traffic scenarios
  - Document scenario parameters

### Story 5.2: Data Export for ML Pipeline
- **Task 5.2.1:** Automate data collection from Unity
  - Vehicle trajectories, speeds, densities
  - Export to CSV/Parquet for training
- **Task 5.2.2:** Connect Unity → YOLO pipeline
  - Stream images to `Unity2PythonReceiver.py`
  - Generate labeled dataset automatically

---

## Epic 6: Web Dashboard

### Story 6.1: Connect to Real Data Feeds
- **Task 6.1.1:** Replace simulated data with real Unity stream
  - Implement SSE endpoint for Unity data
  - Update `main.js` to consume real feeds
- **Task 6.1.2:** Add RL training visualization
  - Live reward charts
  - Traffic signal state display

### Story 6.2: Enhance Dashboard Features
- **Task 6.2.1:** Add detection overlay on camera feeds
  - Render YOLO bounding boxes
  - Show vehicle counts and classifications
- **Task 6.2.2:** Add congestion heatmap
  - Color-coded junction status
  - Historical trend graphs

---

## Epic 7: System Integration & Deployment

### Story 7.1: End-to-End Pipeline
- **Task 7.1.1:** Wire Unity → YOLO → RL → Dashboard
  - Define data flow between components
  - Create integration tests
- **Task 7.1.2:** Add monitoring and logging
  - Structured logging across components
  - Health check endpoints

### Story 7.2: Deployment Preparation
- **Task 7.2.1:** Containerize components
  - Dockerfiles for each service
  - Docker Compose for local deployment
- **Task 7.2.2:** Documentation
  - System architecture diagram
  - Setup guide for new developers
  - API documentation

---

## Recommendations

### Priority Order (Suggested)

| Priority | Epic | Rationale |
|----------|------|-----------|
| **P0** | Epic 1 (Infrastructure) | Unblocks everything else; quick wins |
| **P0** | Epic 3.1 (YOLO Training) | Needed for real detection; currently no model |
| **P1** | Epic 4.1 (Traffic Prediction) | Just need to run existing notebook |
| **P1** | Epic 2.1 (Hierarchical PPO) | Flagship feature; currently stubbed |
| **P2** | Epic 6.1 (Dashboard Real Data) | Depends on Unity + YOLO working |
| **P2** | Epic 5.1 (Unity Co-Simulation) | Needed for data generation |
| **P3** | Epic 2.2/2.3 (RL Improvements) | Enhancements after core works |
| **P3** | Epic 7 (Integration) | Final step after components work |

### Quick Wins (Do First)
1. **Fix `main_project_manager.py` paths** — 30 min, unblocks orchestration
2. **Run Traffic Prediction notebook** — 1 hour, enables prediction feature
3. **Train YOLO model** — 2-3 hours, enables real detection
4. **Fix hardcoded paths in inference.py** — 15 min

### Technical Debt to Address
- Windows-centric code needs cross-platform support
- No tests anywhere — add as you go
- `trips.trips.xml` at root should be relocated
- Unity project not in version control (by design, but document why)

### Potential Shortcuts
- Use pre-trained YOLO weights (COCO) initially, fine-tune later
- Start with single-city RL before multi-city
- Use Streamlit for quick dashboard prototyping before custom frontend
