# SynchroCity: Intelligent Traffic Management System

A comprehensive integrated system combining Unity traffic simulation, YOLO object detection, reinforcement learning, and traffic prediction for intelligent traffic light control and congestion management.

## 🎯 Project Overview

SynchroCity is a multi-component ecosystem for smart city traffic management consisting of:

1. **Traffic-Congestion-Predictor** - ML-based traffic prediction (✅ Functional)
2. **Webpage** - Interactive dashboard for monitoring (✅ Demo mode functional)
3. **Yolo-Object-Detection** - Real-time vehicle detection (⚠️ Inference only, no trained model)
4. **RL-Neural-Network** - RL-based traffic control (⚠️ Code complete, needs SUMO data)
5. **Unity-City-Project** - 3D traffic simulation (⚠️ Requires Unity setup)

## 📊 Current Status

| Component | Status | What Works | What's Missing |
|-----------|--------|------------|----------------|
| Traffic Predictor | ✅ Ready | Random Forest models, Streamlit UI | LSTM/Transformer models |
| Web Dashboard | ✅ Demo | Real-time streaming, camera grid | Unity integration |
| YOLO Detection | ⚠️ Partial | Image/video inference | Trained model, training data |
| RL Training | ⚠️ Partial | PPO/DQN code, experiment tracking | SUMO network files |
| Unity Simulation | ⚠️ Setup | Project structure | Unity installation, integration |

## 🚀 Quick Start

### Traffic Prediction (Works Now!)

```bash
cd Traffic-Congestion-Predictor
python train_models.py  # Train models (if not already done)
streamlit run streamlit_app.py
```

### Web Dashboard (Demo Mode)

```bash
cd Webpage
python streaming_server.py --demo --port 5000
# In another terminal:
python -m http.server 8080
# Open http://localhost:8080
```

### Full Docker Deployment

```bash
docker-compose up -d
# Dashboard: http://localhost:8080
# Predictor: http://localhost:8501
```

## 📁 Project Structure

```
SynchroCity/
├── Traffic-Congestion-Predictor/    # ✅ ML Prediction (Functional)
│   ├── streamlit_app.py             # Interactive web interface
│   ├── train_models.py              # Model training script
│   ├── traffic.csv                  # Training dataset
│   └── models/                      # Trained prediction models
│
├── Webpage/                         # ✅ Dashboard (Demo Mode)
│   ├── index.html                   # Main UI
│   ├── main.js                      # Frontend logic
│   ├── styles.css                   # Styling
│   └── streaming_server.py          # SSE streaming server
│
├── Yolo-Object-Detection/           # ⚠️ Detection (Partial)
│   ├── inference.py                 # YOLOv8 inference pipeline
│   └── Unity2PythonReceiver.py      # TCP image reception
│
├── RL-Neural-Network/               # ⚠️ RL Control (Partial)
│   ├── hierarchical_ppo/            # RL training framework
│   │   ├── main.py                  # Batch experiment runner
│   │   ├── core/                    # RL implementation
│   │   └── outputs/                 # Training results
│   └── experiments_lab/             # Additional experiments
│
├── Unity-City-Project/              # ⚠️ 3D Simulation (Setup)
│   └── Assets/                      # Unity assets and scripts
│
├── main_project_manager.py          # Project orchestration
├── docker-compose.yml               # Docker deployment
├── pixi.toml                        # Python environment
└── ROADMAP.md                       # Development roadmap
```

## 🔧 Component Details

### 1. Traffic-Congestion-Predictor ✅

Machine learning models for traffic prediction:
- **Models**: Optimized Random Forest (per-junction)
- **Features**: Temporal patterns, junction-specific modeling
- **Interface**: Streamlit web application
- **Accuracy**: R² = 0.51-0.97 depending on junction

**Quick Start**:
```bash
cd Traffic-Congestion-Predictor
streamlit run streamlit_app.py
```

### 2. Webpage Dashboard ✅

Real-time monitoring interface:
- **Features**: Camera grid, detection overlay, GPS data, system status
- **Streaming**: Server-Sent Events (SSE) for live updates
- **Demo Mode**: Simulated data without Unity

**Quick Start**:
```bash
cd Webpage
python streaming_server.py --demo --port 5000
# Open http://localhost:8080
```

### 3. Yolo-Object-Detection ⚠️

Object detection pipeline for traffic monitoring:
- **Status**: Inference code complete, no trained model yet
- **Supports**: Images, videos, directories
- **Classes**: Uses COCO pretrained classes (80 classes)

**Requirements**:
- Install YOLOv8: `pip install ultralytics`
- Download model: `yolov8n.pt` (auto-downloaded on first use)

**Quick Start**:
```bash
cd Yolo-Object-Detection
python inference.py --model yolov8n.pt --input image.jpg
```

### 4. RL-Neural-Network ⚠️

Reinforcement learning for traffic signal control:
- **Algorithms**: PPO, DQN (Hierarchical PPO planned)
- **Integration**: SUMO traffic simulation
- **Features**: Experiment tracking, TensorBoard logging

**Requirements**:
- Install SUMO: https://sumo.dlr.de/docs/Downloads.php
- Set `SUMO_HOME` environment variable
- SUMO network files (see RL-Neural-Network/README.md)

**Quick Start**:
```bash
cd RL-Neural-Network/hierarchical_ppo
python main.py --maps "Abu_Dhabi" --algorithms "flat_ppo" --steps 10000 --dry-run
```

### 5. Unity-City-Project ⚠️

3D traffic simulation environment:
- **Status**: Project structure exists, requires Unity installation
- **Integration**: SUMO2Unity co-simulation
- **Purpose**: Ground truth data generation, visualization

**Requirements**:
- Unity 2022+ with Android/iOS support
- SUMO2Unity package

## 📊 Data Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                    SynchroCity Architecture                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Unity Simulation ──(TCP 25002)──→ Streaming Server             │
│       (planned)                      (SSE 5000)                 │
│                                         │                       │
│                                         ↓                       │
│                                   Web Dashboard                 │
│                                                                 │
│  SUMO Networks ──→ RL Training ──→ Trained Models               │
│  (planned)         (PPO/DQN)       (outputs/)                   │
│                                                                 │
│  traffic.csv ──→ Random Forest ──→ Prediction Models            │
│  (48K rows)      (train_models.py)  (models/)                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## ⚙️ Configuration

### Environment Variables

```bash
# Required for SUMO integration
export SUMO_HOME="/usr/share/sumo"  # Linux
# export SUMO_HOME="/usr/local/opt/sumo/share/sumo"  # macOS

# Optional: CUDA device for GPU acceleration
export CUDA_VISIBLE_DEVICES="0"
```

### Port Reference

| Service | Port | Description |
|---------|------|-------------|
| Streaming Server | 5000 | SSE streams + REST API |
| Unity Receiver | 25002 | Frame reception from Unity |
| Dashboard | 8080 | Static file server |
| Streamlit | 8501 | Traffic prediction app |
| TensorBoard | 6006 | RL training visualization |

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_traffic_predictor.py -v
```

## 🐛 Troubleshooting

### Common Issues

**Traffic Predictor**: "Model files not found"
```bash
cd Traffic-Congestion-Predictor
python train_models.py
```

**Streaming Server**: "Address already in use"
```bash
# Find and kill process on port 5000
lsof -i :5000
kill <PID>
```

**RL Training**: "SUMO_HOME not set"
```bash
export SUMO_HOME="/usr/share/sumo"  # Adjust for your system
```

**YOLO**: "No module named 'ultralytics'"
```bash
pip install ultralytics
```

## 📚 Documentation

- [QUICKSTART.md](QUICKSTART.md) - Quick start guide
- [INTEGRATION.md](INTEGRATION.md) - Component integration details
- [ROADMAP.md](ROADMAP.md) - Development roadmap
- [CONTRIBUTING.md](CONTRIBUTING.md) - Contribution guidelines

## 🗺️ Roadmap

### Phase 1 (Current) ✅
- Traffic prediction models
- Web dashboard with streaming
- YOLO inference pipeline
- RL training framework

### Phase 2 (In Progress)
- Unity integration
- YOLO model training
- SUMO network setup
- Hierarchical PPO implementation

### Phase 3 (Planned)
- Multi-agent RL coordination
- Real-world data integration
- Cloud deployment
- Mobile monitoring app

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **SUMO** - Open source traffic simulation (DLR)
- **Ultralytics** - YOLOv8 implementation
- **Stable Baselines3** - RL algorithm implementations
- **PyTorch** - Deep learning framework
- **Streamlit** - Data app framework

---

**Last Updated**: September 2026
