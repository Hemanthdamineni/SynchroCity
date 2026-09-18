"""Tests for streaming_server.py"""

import json
import threading
import time
from pathlib import Path
from unittest.mock import patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "Webpage"))

from streaming_server import CameraData, StreamingServer, streaming_server


class TestCameraData:
    """Test CameraData class."""

    def test_initial_state(self):
        cam = CameraData("Camera1")
        assert cam.name == "Camera1"
        assert cam.frame is None
        assert cam.detections == []
        assert cam.object_count == 0
        assert cam.status == "offline"

    def test_update_frame(self):
        cam = CameraData("Camera1")
        cam.update_frame(b"fake_frame_data", [{"Type": 1}])
        assert cam.frame == b"fake_frame_data"
        assert cam.object_count == 1
        assert cam.status == "online"
        assert cam.last_update > 0

    def test_get_data(self):
        cam = CameraData("Camera1")
        cam.update_frame(b"fake_data", [{"Type": 1}, {"Type": 2}])
        data = cam.get_data()
        assert data["name"] == "Camera1"
        assert data["status"] == "online"
        assert data["object_count"] == 2
        assert "image" in data

    def test_subscribe_unsubscribe(self):
        cam = CameraData("Camera1")
        callback = MagicMock()
        cam.subscribe(callback)
        assert callback in cam.subscribers
        cam.unsubscribe(callback)
        assert callback not in cam.subscribers

    def test_subscriber_notification(self):
        cam = CameraData("Camera1")
        received = []

        def on_update(name, data):
            received.append((name, data))

        cam.subscribe(on_update)
        cam.update_frame(b"data", [{"Type": 1}])

        assert len(received) == 1
        assert received[0][0] == "Camera1"
        assert received[0][1]["object_count"] == 1

    def test_thread_safety(self):
        """Test that concurrent updates don't cause errors."""
        cam = CameraData("Camera1")
        errors = []

        def subscriber(name, data):
            time.sleep(0.001)  # Simulate slow consumer

        cam.subscribe(subscriber)

        def updater():
            try:
                for _ in range(10):
                    cam.update_frame(b"data", [{"Type": 1}])
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=updater) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0


class TestStreamingServer:
    """Test StreamingServer class."""

    def test_get_or_create_camera(self):
        server = StreamingServer()
        cam = server.get_or_create_camera("Camera1")
        assert cam.name == "Camera1"
        assert "Camera1" in server.cameras

    def test_get_existing_camera(self):
        server = StreamingServer()
        cam1 = server.get_or_create_camera("Camera1")
        cam2 = server.get_or_create_camera("Camera1")
        assert cam1 is cam2

    def test_update_camera(self):
        server = StreamingServer()
        server.update_camera("Camera1", b"frame_data", [{"Type": 1}])
        assert "Camera1" in server.cameras
        assert server.cameras["Camera1"].frame == b"frame_data"
        assert server.total_frames == 1
        assert server.connection_active

    def test_get_camera_list(self):
        server = StreamingServer()
        server.get_or_create_camera("Camera1")
        server.get_or_create_camera("Camera2")
        cam_list = server.get_camera_list()
        assert len(cam_list) == 2
        names = [c["name"] for c in cam_list]
        assert "Camera1" in names
        assert "Camera2" in names

    def test_get_stats(self):
        server = StreamingServer()
        server.update_camera("Camera1", b"data")
        server.update_camera("Camera2", b"data")
        stats = server.get_stats()
        assert stats["total_cameras"] == 2
        assert stats["cameras_online"] == 2
        assert stats["total_frames"] == 2
        assert stats["connection_active"]
