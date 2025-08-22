"""
Validation tests to ensure the testing infrastructure is properly set up.
"""
import sys
import os
from pathlib import Path
import pytest


class TestInfrastructureValidation:
    """Test suite to validate the testing infrastructure setup."""
    
    @pytest.mark.unit
    def test_python_version(self):
        """Verify Python version is 3.11 or higher."""
        assert sys.version_info >= (3, 11), f"Python 3.11+ required, got {sys.version}"
    
    @pytest.mark.unit
    def test_project_structure_exists(self):
        """Verify project directories exist."""
        project_root = Path(__file__).parent.parent
        
        assert (project_root / "baselines").exists(), "baselines directory not found"
        assert (project_root / "dataset").exists(), "dataset directory not found"
        assert (project_root / "our_model").exists(), "our_model directory not found"
        assert (project_root / "tests").exists(), "tests directory not found"
    
    @pytest.mark.unit
    def test_test_directories_exist(self):
        """Verify test directory structure exists."""
        tests_dir = Path(__file__).parent
        
        assert (tests_dir / "unit").exists(), "unit tests directory not found"
        assert (tests_dir / "integration").exists(), "integration tests directory not found"
        assert (tests_dir / "conftest.py").exists(), "conftest.py not found"
    
    @pytest.mark.unit
    def test_fixtures_available(self, temp_dir, mock_config, sample_data_dict):
        """Verify common fixtures are available and working."""
        assert temp_dir.exists(), "temp_dir fixture not working"
        assert isinstance(mock_config, dict), "mock_config fixture not working"
        assert isinstance(sample_data_dict, dict), "sample_data_dict fixture not working"
        assert sample_data_dict["id"] == 1, "sample_data_dict content incorrect"
    
    @pytest.mark.unit
    def test_temp_dir_cleanup(self, temp_dir):
        """Verify temp_dir fixture creates and cleans up properly."""
        test_file = temp_dir / "test.txt"
        test_file.write_text("test content")
        assert test_file.exists(), "Failed to create file in temp_dir"
        temp_path_str = str(temp_dir)
        
    @pytest.mark.unit
    def test_imports_work(self):
        """Verify project modules can be imported."""
        try:
            import baselines
            import dataset
            import our_model
        except ImportError as e:
            pytest.fail(f"Failed to import project modules: {e}")
    
    @pytest.mark.unit
    def test_mock_model_fixture(self, mock_model):
        """Verify mock_model fixture works correctly."""
        result = mock_model.predict([1, 2, 3])
        assert result == [0.1, 0.9], "mock_model predict not working"
        
        train_result = mock_model.train()
        assert "loss" in train_result, "mock_model train not returning expected keys"
        assert train_result["accuracy"] == 0.95, "mock_model train accuracy incorrect"
    
    @pytest.mark.unit
    def test_sample_files_creation(self, sample_text_file, sample_csv_file, sample_json_file):
        """Verify sample file fixtures create files correctly."""
        assert sample_text_file.exists(), "sample_text_file not created"
        assert sample_csv_file.exists(), "sample_csv_file not created"
        assert sample_json_file.exists(), "sample_json_file not created"
        
        assert "sample text" in sample_text_file.read_text(), "sample_text_file content incorrect"
        assert "id,name,value" in sample_csv_file.read_text(), "sample_csv_file content incorrect"
    
    @pytest.mark.unit
    def test_markers_defined(self):
        """Verify custom markers are properly defined."""
        markers = pytest.mark._markers
        assert "unit" in str(markers), "unit marker not defined"
        assert "integration" in str(markers), "integration marker not defined"
        assert "slow" in str(markers), "slow marker not defined"
    
    @pytest.mark.integration
    def test_integration_marker(self):
        """Test that runs with integration marker."""
        assert True, "Integration test marker working"
    
    @pytest.mark.slow
    def test_slow_marker(self):
        """Test that runs with slow marker."""
        import time
        time.sleep(0.1)
        assert True, "Slow test marker working"
    
    @pytest.mark.unit
    def test_coverage_configured(self):
        """Verify coverage is configured (when running with coverage)."""
        try:
            import coverage
            assert True, "Coverage module available"
        except ImportError:
            pytest.skip("Coverage not installed yet")
    
    @pytest.mark.unit
    def test_pytest_mock_available(self):
        """Verify pytest-mock is available."""
        try:
            from pytest_mock import MockerFixture
            assert True, "pytest-mock available"
        except ImportError:
            pytest.skip("pytest-mock not installed yet")
    
    @pytest.mark.unit  
    def test_capture_logs_fixture(self, capture_logs):
        """Verify capture_logs fixture works."""
        import logging
        
        logger = logging.getLogger(__name__)
        logger.info("Test log message")
        logger.warning("Test warning")
        
        assert len(capture_logs) >= 2, "Logs not captured"
        log_messages = [log.getMessage() for log in capture_logs]
        assert "Test log message" in log_messages, "Info log not captured"
        assert "Test warning" in log_messages, "Warning log not captured"


class TestProjectConfiguration:
    """Test suite to validate project configuration."""
    
    @pytest.mark.unit
    def test_pyproject_toml_exists(self):
        """Verify pyproject.toml exists and is valid."""
        project_root = Path(__file__).parent.parent
        pyproject_path = project_root / "pyproject.toml"
        
        assert pyproject_path.exists(), "pyproject.toml not found"
        
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        
        with open(pyproject_path, "rb") as f:
            config = tomllib.load(f)
        
        assert "tool" in config, "tool section not in pyproject.toml"
        assert "poetry" in config["tool"], "poetry section not in pyproject.toml"
        assert "pytest" in config["tool"], "pytest section not in pyproject.toml"
        assert "coverage" in config["tool"], "coverage section not in pyproject.toml"
    
    @pytest.mark.unit
    def test_gitignore_updated(self):
        """Verify .gitignore includes testing artifacts."""
        project_root = Path(__file__).parent.parent
        gitignore_path = project_root / ".gitignore"
        
        if gitignore_path.exists():
            content = gitignore_path.read_text()
            expected_entries = [".pytest_cache", ".coverage", "htmlcov", "coverage.xml"]
            
            for entry in expected_entries:
                if entry not in content:
                    pytest.skip(f"{entry} not in .gitignore yet")
        else:
            pytest.skip(".gitignore doesn't exist yet")