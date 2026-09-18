# Contributing to SynchroCity

Thank you for your interest in contributing! This document outlines how to get started.

## Project Structure

```
SynchroCity/
├── RL-Neural-Network/        # RL training for traffic signal control
├── Yolo-Object-Detection/    # Vehicle detection with YOLOv8
├── Traffic-Congestion-Predictor/  # ML-based congestion prediction
├── Unity-City-Project/       # 3D simulation environment
├── Webpage/                  # Monitoring dashboard
└── main_project_manager.py   # Orchestration script
```

## Getting Started

1. Install [pixi](https://pixi.sh/) for environment management
2. Run `pixi install` to set up dependencies
3. See individual component READMEs for specific setup instructions

## Development Workflow

1. Create a feature branch from `master`
2. Make your changes
3. Test your changes with `pixi run test`
4. Submit a pull request

## Code Style

- Follow existing patterns in each component
- Use type hints for new Python code
- Keep functions focused and modular

## Areas for Contribution

See [ROADMAP.md](./ROADMAP.md) for planned features and priorities.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
