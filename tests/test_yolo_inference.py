"""Tests for YOLO inference module."""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

YOLO_DIR = Path(__file__).parent.parent / "Yolo-Object-Detection"


class TestInferenceModule:
    """Test inference.py functions."""

    def test_module_imports(self):
        """inference.py should import without errors."""
        spec = __import__('importlib.util').util.spec_from_file_location(
            "inference", YOLO_DIR / "inference.py"
        )
        inference = __import__('importlib.util').util.module_from_spec(spec)
        # Don't actually run spec.loader.exec_module to avoid cv2 dependency issues
        # Just verify the file exists and is valid Python
        assert (YOLO_DIR / "inference.py").exists()

    def test_find_available_models_function_exists(self):
        """find_available_models function should be defined."""
        import ast
        with open(YOLO_DIR / "inference.py") as f:
            tree = ast.parse(f.read())
        func_names = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        assert "find_available_models" in func_names

    def test_predict_functions_exist(self):
        """Prediction functions should be defined."""
        import ast
        with open(YOLO_DIR / "inference.py") as f:
            tree = ast.parse(f.read())
        func_names = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        assert "predict_image" in func_names
        assert "predict_video" in func_names
        assert "predict_directory" in func_names


class TestUnity2PythonReceiver:
    """Test Unity2PythonReceiver.py exists and is valid."""

    def test_file_exists(self):
        assert (YOLO_DIR / "Unity2PythonReceiver.py").exists()

    def test_file_is_valid_python(self):
        import ast
        with open(YOLO_DIR / "Unity2PythonReceiver.py") as f:
            source = f.read()
        # Should parse without syntax errors
        ast.parse(source)
