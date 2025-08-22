"""
Shared pytest fixtures and configuration for the test suite.
"""
import os
import sys
import tempfile
import shutil
from pathlib import Path
from typing import Generator, Dict, Any
import pytest
from unittest.mock import Mock, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """
    Create a temporary directory for test files.
    
    Yields:
        Path: Path to the temporary directory
    """
    temp_path = Path(tempfile.mkdtemp(prefix="test_"))
    try:
        yield temp_path
    finally:
        if temp_path.exists():
            shutil.rmtree(temp_path)


@pytest.fixture
def sample_text_file(temp_dir: Path) -> Path:
    """
    Create a sample text file for testing.
    
    Args:
        temp_dir: Temporary directory fixture
        
    Returns:
        Path: Path to the created text file
    """
    file_path = temp_dir / "sample.txt"
    file_path.write_text("This is a sample text file.\nIt has multiple lines.\nFor testing purposes.")
    return file_path


@pytest.fixture
def sample_data_dict() -> Dict[str, Any]:
    """
    Provide sample data dictionary for testing.
    
    Returns:
        Dict: Sample data dictionary
    """
    return {
        "id": 1,
        "name": "Test Sample",
        "data": [1, 2, 3, 4, 5],
        "metadata": {
            "created": "2024-01-01",
            "version": "1.0.0"
        }
    }


@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """
    Provide mock configuration for testing.
    
    Returns:
        Dict: Mock configuration dictionary
    """
    return {
        "model": {
            "name": "test_model",
            "version": "1.0",
            "batch_size": 32,
            "learning_rate": 0.001
        },
        "data": {
            "input_path": "/tmp/input",
            "output_path": "/tmp/output",
            "format": "json"
        },
        "training": {
            "epochs": 10,
            "validation_split": 0.2,
            "early_stopping": True
        }
    }


@pytest.fixture
def mock_model():
    """
    Create a mock model object for testing.
    
    Returns:
        Mock: Mock model object with common methods
    """
    model = MagicMock()
    model.predict = Mock(return_value=[0.1, 0.9])
    model.train = Mock(return_value={"loss": 0.05, "accuracy": 0.95})
    model.evaluate = Mock(return_value={"accuracy": 0.92, "f1_score": 0.91})
    model.save = Mock()
    model.load = Mock()
    return model


@pytest.fixture
def sample_csv_file(temp_dir: Path) -> Path:
    """
    Create a sample CSV file for testing.
    
    Args:
        temp_dir: Temporary directory fixture
        
    Returns:
        Path: Path to the created CSV file
    """
    file_path = temp_dir / "sample.csv"
    content = """id,name,value
1,Test1,100
2,Test2,200
3,Test3,300"""
    file_path.write_text(content)
    return file_path


@pytest.fixture
def sample_json_file(temp_dir: Path) -> Path:
    """
    Create a sample JSON file for testing.
    
    Args:
        temp_dir: Temporary directory fixture
        
    Returns:
        Path: Path to the created JSON file
    """
    import json
    file_path = temp_dir / "sample.json"
    data = {
        "items": [
            {"id": 1, "name": "Item1"},
            {"id": 2, "name": "Item2"}
        ],
        "count": 2
    }
    file_path.write_text(json.dumps(data, indent=2))
    return file_path


@pytest.fixture(autouse=True)
def reset_environment():
    """
    Reset environment variables before and after each test.
    """
    original_env = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture
def capture_logs():
    """
    Capture log messages during tests.
    
    Returns:
        list: List to store captured log records
    """
    import logging
    
    logs = []
    handler = logging.Handler()
    handler.emit = lambda record: logs.append(record)
    
    logger = logging.getLogger()
    original_level = logger.level
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    
    yield logs
    
    logger.removeHandler(handler)
    logger.setLevel(original_level)


@pytest.fixture
def mock_requests():
    """
    Mock requests library for HTTP testing.
    
    Returns:
        Mock: Mock requests module
    """
    with pytest.mock.patch('requests') as mock_req:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"status": "success"}
        mock_response.text = '{"status": "success"}'
        mock_req.get.return_value = mock_response
        mock_req.post.return_value = mock_response
        yield mock_req


@pytest.fixture
def benchmark_timer():
    """
    Simple benchmark timer for performance testing.
    
    Returns:
        dict: Dictionary to store timing results
    """
    import time
    
    timings = {}
    
    class Timer:
        def __init__(self, name):
            self.name = name
            self.start_time = None
            
        def __enter__(self):
            self.start_time = time.time()
            return self
            
        def __exit__(self, *args):
            elapsed = time.time() - self.start_time
            timings[self.name] = elapsed
    
    timings['timer'] = Timer
    return timings


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """
    Get the path to test data directory.
    
    Returns:
        Path: Path to test data directory
    """
    return Path(__file__).parent / "test_data"


def pytest_configure(config):
    """
    Configure pytest with custom settings.
    """
    config.addinivalue_line(
        "markers", "network: mark test as requiring network access"
    )
    config.addinivalue_line(
        "markers", "gpu: mark test as requiring GPU"
    )


def pytest_collection_modifyitems(config, items):
    """
    Modify test collection to add markers based on test location.
    """
    for item in items:
        if "unit" in str(item.fspath):
            item.add_marker(pytest.mark.unit)
        elif "integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)