#!/usr/bin/env python3
"""
streaming_server.py

Backend streaming server that bridges Unity simulation data to the web dashboard.

This server:
1. Receives camera frames from Unity via TCP (port 25002)
2. Processes frames through YOLO detection
3. Streams results to dashboard via SSE (port 5000)
4. Provides REST API for camera list, stats, and ground truth data

Architecture:
    Unity → TCP (25002) → StreamingServer → SSE (5000) → Dashboard

Usage:
    python streaming_server.py --port 5000 --unity-port 25002
"""

import argparse
import base64
import io
import json
import logging
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Dict, List, Optional

import sys
sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CameraData:
    """Stores data for a single camera."""

    def __init__(self, name: str):
        self.name = name
        self.frame = None
        self.detections = []
        self.object_count = 0
        self.last_update = 0
        self.status = "offline"
        self.subscribers: List[callable] = []
        self._lock = threading.Lock()  # Thread safety for subscriber list

    def update_frame(self, frame_data: bytes, detections: list = None):
        """Update camera frame and detections."""
        self.frame = frame_data
        self.detections = detections or []
        self.object_count = len(self.detections)
        self.last_update = time.time()
        self.status = "online"

        # Notify subscribers (thread-safe iteration)
        with self._lock:
            subscribers = self.subscribers.copy()
        for callback in subscribers:
            try:
                callback(self.name, self.get_data())
            except Exception:
                pass  # Ignore errors from disconnected subscribers

    def get_data(self) -> dict:
        """Get camera data as dictionary."""
        result = {
            "name": self.name,
            "status": self.status,
            "object_count": self.object_count,
            "detections": self.detections,
            "last_update": self.last_update,
        }
        if self.frame:
            result["image"] = f"data:image/jpeg;base64,{base64.b64encode(self.frame).decode()}"
        return result

    def subscribe(self, callback):
        """Subscribe to frame updates."""
        with self._lock:
            self.subscribers.append(callback)

    def unsubscribe(self, callback):
        """Unsubscribe from frame updates."""
        with self._lock:
            if callback in self.subscribers:
                self.subscribers.remove(callback)


class StreamingServer:
    """Main streaming server managing cameras and connections."""

    def __init__(self, port: int = 5000, unity_port: int = 25002):
        self.port = port
        self.unity_port = unity_port
        self.cameras: Dict[str, CameraData] = {}
        self.total_frames = 0
        self.connection_active = False
        self._lock = threading.Lock()

    def get_or_create_camera(self, name: str) -> CameraData:
        """Get existing camera or create new one."""
        with self._lock:
            if name not in self.cameras:
                self.cameras[name] = CameraData(name)
                logger.info(f"New camera registered: {name}")
            return self.cameras[name]

    def update_camera(self, name: str, frame_data: bytes, detections: list = None):
        """Update camera with new frame data."""
        camera = self.get_or_create_camera(name)
        camera.update_frame(frame_data, detections)
        self.total_frames += 1
        self.connection_active = True

    def get_camera_list(self) -> list:
        """Get list of all cameras."""
        return [
            {"name": name, "status": cam.status, "object_count": cam.object_count}
            for name, cam in self.cameras.items()
        ]

    def get_stats(self) -> dict:
        """Get server statistics."""
        online = sum(1 for c in self.cameras.values() if c.status == "online")
        return {
            "total_cameras": len(self.cameras),
            "cameras_online": online,
            "total_frames": self.total_frames,
            "connection_active": self.connection_active,
        }


# Global server instance
streaming_server = StreamingServer()


class RequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for REST API and SSE streams."""

    def log_message(self, format, *args):
        """Suppress default logging."""
        pass

    def do_GET(self):
        """Handle GET requests."""
        path = self.path.rstrip('/')

        if path == '/api/cameras':
            self._json_response(streaming_server.get_camera_list())
        elif path == '/api/stats':
            self._json_response(streaming_server.get_stats())
        elif path.startswith('/api/ground_truth/'):
            camera_name = path.split('/')[-1]
            camera = streaming_server.cameras.get(camera_name)
            if camera:
                self._json_response(camera.detections)
            else:
                self._json_response([])
        elif path.startswith('/stream/'):
            camera_name = path.split('/')[-1]
            self._handle_sse(camera_name)
        elif path == '/' or path == '/index.html':
            self._serve_file('index.html', 'text/html')
        elif path == '/main.js':
            self._serve_file('main.js', 'application/javascript')
        elif path == '/styles.css':
            self._serve_file('styles.css', 'text/css')
        else:
            self.send_error(404)

    def _json_response(self, data):
        """Send JSON response."""
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def _handle_sse(self, camera_name: str):
        """Handle Server-Sent Events stream for a camera."""
        camera = streaming_server.get_or_create_camera(camera_name)

        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'keep-alive')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()

        # Send initial data
        if not self._sse_write(camera.get_data()):
            return

        # Subscribe to updates
        update_event = threading.Event()
        closed = False

        def on_update(name, data):
            update_event.set()

        camera.subscribe(on_update)

        try:
            while not closed:
                update_event.wait(timeout=5.0)
                update_event.clear()
                if not self._sse_write(camera.get_data()):
                    closed = True
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            camera.unsubscribe(on_update)

    def _sse_write(self, data: dict) -> bool:
        """Write SSE event. Returns False if connection is closed."""
        try:
            self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _serve_file(self, filename: str, content_type: str):
        """Serve a static file."""
        file_path = Path(__file__).parent / filename
        if file_path.exists():
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.end_headers()
            self.wfile.write(file_path.read_bytes())
        else:
            self.send_error(404)


def start_unity_receiver(server: StreamingServer, port: int):
    """Start TCP server to receive frames from Unity."""
    import socket

    def receive_loop():
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('0.0.0.0', port))
        sock.listen(5)
        sock.settimeout(1.0)
        logger.info(f"Unity receiver listening on port {port}")

        while True:
            try:
                conn, addr = sock.accept()
                logger.info(f"Unity connected from {addr}")
                server.connection_active = True

                # Handle connection in a thread
                handler = threading.Thread(
                    target=_handle_unity_connection,
                    args=(conn, server),
                    daemon=True
                )
                handler.start()
            except socket.timeout:
                continue
            except Exception as e:
                logger.error(f"Unity receiver error: {e}")

    def _handle_unity_connection(conn, server):
        """Handle a single Unity connection."""
        try:
            while True:
                # Read message length (4 bytes)
                length_bytes = conn.recv(4)
                if not length_bytes:
                    break

                msg_length = int.from_bytes(length_bytes, 'big')

                # Read message data
                data = b''
                while len(data) < msg_length:
                    chunk = conn.recv(min(4096, msg_length - len(data)))
                    if not chunk:
                        break
                    data += chunk

                # Parse message (expecting JSON with camera_name and frame)
                try:
                    message = json.loads(data.decode())
                    camera_name = message.get('camera', 'Camera1')
                    frame_b64 = message.get('frame', '')

                    if frame_b64:
                        frame_data = base64.b64decode(frame_b64)
                        detections = message.get('detections', [])
                        server.update_camera(camera_name, frame_data, detections)
                except json.JSONDecodeError:
                    # Raw frame data
                    server.update_camera('Camera1', data)

        except Exception as e:
            logger.error(f"Unity connection error: {e}")
        finally:
            conn.close()
            server.connection_active = False
            logger.info("Unity disconnected")

    thread = threading.Thread(target=receive_loop, daemon=True)
    thread.start()
    return thread


def main():
    parser = argparse.ArgumentParser(description='SynchroCity Streaming Server')
    parser.add_argument('--port', type=int, default=5000, help='HTTP server port')
    parser.add_argument('--unity-port', type=int, default=25002, help='Unity TCP port')
    parser.add_argument('--demo', action='store_true', help='Run in demo mode with simulated data')

    args = parser.parse_args()

    # Initialize server
    streaming_server.port = args.port
    streaming_server.unity_port = args.unity_port

    # Start Unity receiver
    start_unity_receiver(streaming_server, args.unity_port)

    # Demo mode: generate simulated data
    if args.demo:
        logger.info("Running in DEMO mode with simulated data")

        def generate_demo_data():
            """Generate demo camera data."""
            import random
            camera_names = [f"Camera{i}" for i in range(1, 5)]

            for name in camera_names:
                streaming_server.get_or_create_camera(name)

            while True:
                for name in camera_names:
                    camera = streaming_server.cameras[name]
                    # Simulate detections
                    num_detections = random.randint(1, 5)
                    detections = []
                    for _ in range(num_detections):
                        detections.append({
                            "Type": random.randint(1, 3),
                            "BoundingBox": {
                                "x": random.randint(10, 200),
                                "y": random.randint(10, 150),
                                "width": random.randint(30, 80),
                                "height": random.randint(20, 60),
                            }
                        })
                    camera.detections = detections
                    camera.object_count = len(detections)
                    camera.status = "online"
                    camera.last_update = time.time()

                streaming_server.total_frames += 1
                streaming_server.connection_active = True
                time.sleep(2)

        demo_thread = threading.Thread(target=generate_demo_data, daemon=True)
        demo_thread.start()

    # Start HTTP server
    httpd = HTTPServer(('0.0.0.0', args.port), RequestHandler)
    logger.info(f"Streaming server started on http://localhost:{args.port}")
    logger.info(f"API endpoints:")
    logger.info(f"  GET /api/cameras     - List cameras")
    logger.info(f"  GET /api/stats       - Server statistics")
    logger.info(f"  GET /stream/<camera> - SSE stream for camera")
    logger.info(f"Press Ctrl+C to stop")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Server stopped")
        httpd.server_close()


if __name__ == '__main__':
    main()
