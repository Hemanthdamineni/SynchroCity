# SynchroCity Quick Start

Get SynchroCity running in 5 minutes.

## Option 1: Docker

```bash
# Build and start all services
docker-compose up -d --build

# Access:
# - Dashboard: http://localhost:8080
# - Streaming API: http://localhost:5000/api/stats
# - Traffic Predictor: http://localhost:8501

# Start with RL TensorBoard
docker-compose --profile rl up -d

# View logs
docker-compose logs -f streaming

# Stop everything
docker-compose down
```

**Note**: Docker deployment provides demo mode by default. For production use with real Unity data, additional Unity setup is required.

## Option 2: Local Python

```bash
# 1. Install dependencies
pip install pandas scikit-learn streamlit

# 2. Start streaming server (Terminal 1)
cd Webpage
python streaming_server.py --demo --port 5000

# 3. Start dashboard (Terminal 2)
cd Webpage
python -m http.server 8080
# Open http://localhost:8080

# 4. Start traffic predictor (Terminal 3)
cd Traffic-Congestion-Predictor
streamlit run streamlit_app.py

# 5. Train RL model (Terminal 4)
cd RL-Neural-Network/hierarchical_ppo
python main.py --maps "Abu_Dhabi" --algorithms "flat_ppo" --steps 10000
```

## Option 3: Launcher Script

```bash
# Start all components
./launch_pipeline.sh --demo

# Check status
./launch_pipeline.sh --status

# Stop all
./launch_pipeline.sh --stop
```

## Verify Installation

```bash
# Check streaming API
curl http://localhost:5000/api/stats

# Check traffic models exist
ls Traffic-Congestion-Predictor/models/

# Check project manager
python main_project_manager.py status
```

## Next Steps

- Read [INTEGRATION.md](./INTEGRATION.md) for full pipeline details
- Read [ROADMAP.md](./ROADMAP.md) for planned features
- Train custom YOLO model with Unity data
- Run RL benchmarks across multiple cities

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Port already in use | Change port or kill existing process |
| No camera feeds | Ensure streaming server is running in `--demo` mode |
| Models not found | Run `python Traffic-Congestion-Predictor/train_models.py` |
| SUMO errors | Set `SUMO_HOME` environment variable |
