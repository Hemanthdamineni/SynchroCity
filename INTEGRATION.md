# SynchroCity Integration Guide

This document describes how to wire all components together into a working pipeline.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         SynchroCity Pipeline                             │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────────┐    TCP 25002    ┌──────────────────────────────┐  │
│  │  Unity Simulation│ ──────────────→ │  Streaming Server (Python)   │  │
│  │  (3D Traffic)    │                 │  - Receives frames           │  │
│  └─────────────────┘                 │  - Runs YOLO detection       │  │
│                                      │  - Streams via SSE (5000)    │  │
│                                      └──────────────┬───────────────┘  │
│                                                     │                   │
│                                                     ↓ SSE               │
│                                      ┌──────────────────────────────┐  │
│                                      │  Web Dashboard (Browser)     │  │
│                                      │  - Real-time monitoring      │  │
│                                      │  - Detection visualization   │  │
│                                      └──────────────────────────────┘  │
│                                                                         │
│  ┌─────────────────┐    Data Export    ┌──────────────────────────────┐ │
│  │  SUMO Networks   │ ───────────────→ │  RL Training Pipeline        │ │
│  │  (Traffic Flow)  │                  │  - PPO/DQN training          │ │
│  └─────────────────┘                  │  - Traffic signal control    │ │
│                                       └──────────────────────────────┘ │
│                                                                         │
│  ┌─────────────────┐                  ┌──────────────────────────────┐ │
│  │  Traffic CSV     │ ───────────────→ │  Congestion Predictor        │ │
│  │  (Historical)    │                  │  - Random Forest models      │ │
│  └─────────────────┘                  │  - Per-junction prediction   │ │
│                                       └──────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
```

## Quick Start (Full Pipeline)

### 1. Start the Streaming Server

```bash
# Terminal 1: Start streaming server (handles Unity → Dashboard)
cd Webpage
python streaming_server.py --demo --port 5000
```

### 2. Launch the Dashboard

```bash
# Terminal 2: Serve the dashboard
cd Webpage
python -m http.server 8080
# Open http://localhost:8080 in browser
```

### 3. Train RL Models

```bash
# Terminal 3: Train RL agent
cd RL-Neural-Network/hierarchical_ppo
python main.py --maps "Abu_Dhabi" --algorithms "flat_ppo" --steps 10000
```

### 4. Launch Traffic Predictor

```bash
# Terminal 4: Traffic prediction dashboard
cd Traffic-Congestion-Predictor
streamlit run streamlit_app.py
```

## Component Integration Details

### Unity → Streaming Server

- **Protocol**: TCP socket
- **Port**: 25002
- **Data Format**: 4-byte length prefix + JSON payload
- **Message Structure**:
  ```json
  {
    "camera": "Camera1",
    "frame": "<base64-encoded-jpeg>",
    "detections": [{"Type": 1, "BoundingBox": {...}}]
  }
  ```
- **Status**: Server code ready, Unity integration code pending

### Streaming Server → Dashboard

- **Protocol**: Server-Sent Events (SSE)
- **Port**: 5000
- **Endpoints**:
  - `GET /api/cameras` - List available cameras
  - `GET /api/stats` - Server statistics
  - `GET /stream/<camera_name>` - SSE stream for camera

### SUMO → RL Training

- **Integration**: Via `sumo_rl` Python package
- **Data Flow**: SUMO network files → SumoEnvironment → RL agent
- **Output**: Trained models saved to `outputs/` directory

### Traffic Data → Predictor

- **Input**: `traffic.csv` (48,120 observations)
- **Models**: Per-junction Random Forest regressors
- **Output**: Saved as `.pkl` files in `models/`

## Port Reference

| Service | Protocol | Port | Description |
|---------|----------|------|-------------|
| Streaming Server | HTTP | 5000 | SSE streams + REST API |
| Unity Receiver | TCP | 25002 | Frame reception from Unity |
| Dashboard | HTTP | 8080 | Static file server |
| Streamlit | HTTP | 8501 | Traffic prediction app |
| TensorBoard | HTTP | 6006 | RL training visualization |

## Environment Variables

```bash
# Required for SUMO integration
export SUMO_HOME="/usr/share/sumo"  # Linux default

# Optional: CUDA device
export CUDA_VISIBLE_DEVICES="0"
```

## Troubleshooting

### Streaming Server Won't Start
- Check if port 5000 is in use: `lsof -i :5000`
- Kill existing process or use different port: `--port 5001`

### Unity Can't Connect
- Verify streaming server is running
- Check firewall allows port 25002
- Ensure Unity `Unity2PythonReceiver.py` settings match

### Dashboard Shows "Disconnected"
- Open browser console for errors
- Verify SSE endpoint: `curl http://localhost:5000/api/stats`
- Check if streaming server is in `--demo` mode

### RL Training Fails
- Verify SUMO installation: `sumo --version`
- Check `SUMO_HOME` is set correctly
- Ensure network files exist in `sumo_rl/nets/`
