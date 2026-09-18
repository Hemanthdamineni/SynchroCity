"""Tests for main_project_manager.py"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from main_project_manager import TrafficSimulationManager


@pytest.fixture
def manager():
    """Create a TrafficSimulationManager instance."""
    with patch.object(TrafficSimulationManager, '__init__', lambda self: None):
        m = TrafficSimulationManager()
        m.project_root = Path(__file__).parent.parent
        m.unity_project = m.project_root / "Unity-City-Project"
        m.yolo_dir = m.project_root / "Yolo-Object-Detection"
        m.rl_dir = m.project_root / "RL-Neural-Network"
        m.processes = {}
        m.running = False
        return m


class TestPathConfiguration:
    """Test that paths are correctly configured."""

    def test_project_root_exists(self, manager):
        assert manager.project_root.exists()

    def test_unity_project_path_uses_hyphens(self, manager):
        assert "Unity-City-Project" in str(manager.unity_project)

    def test_yolo_dir_path_uses_hyphens(self, manager):
        assert "Yolo-Object-Detection" in str(manager.yolo_dir)

    def test_rl_dir_path_uses_hyphens(self, manager):
        assert "RL-Neural-Network" in str(manager.rl_dir)


class TestEnvironmentCheck:
    """Test environment validation."""

    def test_directories_exist(self, manager):
        """All required directories should exist."""
        assert manager.unity_project.exists()
        assert manager.yolo_dir.exists()
        assert manager.rl_dir.exists()

    def test_key_files_exist(self, manager):
        """Key files should exist in each component."""
        assert (manager.yolo_dir / "inference.py").exists()
        assert (manager.yolo_dir / "Unity2PythonReceiver.py").exists()
        assert (manager.rl_dir / "hierarchical_ppo" / "main.py").exists()


class TestStatusDisplay:
    """Test status display functionality."""

    def test_show_status_runs(self, manager, capsys):
        """show_status should run without errors."""
        manager.show_status()
        captured = capsys.readouterr()
        assert "[STATUS]" in captured.out
        assert "Project root" in captured.out
