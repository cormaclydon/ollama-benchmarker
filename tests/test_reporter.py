"""Tests for the report generator module."""

import pytest
import tempfile
import json
from pathlib import Path

from benchmarker.reporter import ReportGenerator


@pytest.fixture
def sample_results():
    """Sample benchmark results for testing."""
    return [
        {
            'model': 'model-a',
            'task_id': 'task1',
            'category': 'coding',
            'prompt': 'Test prompt 1',
            'response': 'Test response 1',
            'tokens_generated': 100,
            'latency_ms': 1000,
            'tokens_per_second': 100.0,
            'memory_mb': 500,
            'quality_score': 0.85,
            'success': True,
        },
        {
            'model': 'model-a',
            'task_id': 'task2',
            'category': 'reasoning',
            'prompt': 'Test prompt 2',
            'response': 'Test response 2',
            'tokens_generated': 150,
            'latency_ms': 1200,
            'tokens_per_second': 125.0,
            'memory_mb': 550,
            'quality_score': 0.9,
            'success': True,
        },
        {
            'model': 'model-b',
            'task_id': 'task1',
            'category': 'coding',
            'prompt': 'Test prompt 1',
            'response': 'Test response 1b',
            'tokens_generated': 80,
            'latency_ms': 800,
            'tokens_per_second': 100.0,
            'memory_mb': 400,
            'quality_score': 0.75,
            'success': True,
        },
        {
            'model': 'model-b',
            'task_id': 'task3',
            'category': 'coding',
            'success': False,
            'error': 'Test error',
        },
    ]


@pytest.fixture
def sample_metadata():
    """Sample metadata for testing."""
    return {
        'platform': 'TestOS',
        'platform_release': '1.0',
        'processor': 'Test CPU',
        'cpu_count': 8,
        'cpu_count_physical': 4,
        'total_memory_gb': 16.0,
        'available_memory_gb': 8.0,
        'gpu': 'Test GPU',
        'python_version': '3.11.0',
    }


class TestReportGenerator:
    """Tests for ReportGenerator class."""

    def test_initialization(self, sample_results, sample_metadata):
        """Test report generator initialization."""
        reporter = ReportGenerator(sample_results, sample_metadata)

        assert reporter.results == sample_results
        assert reporter.metadata == sample_metadata
        assert reporter.aggregated is not None

    def test_aggregation(self, sample_results):
        """Test result aggregation."""
        reporter = ReportGenerator(sample_results)
        agg = reporter.aggregated

        # Check models are present
        assert 'model-a' in agg
        assert 'model-b' in agg

        # Check model-a aggregation
        assert agg['model-a']['successes'] == 2
        assert agg['model-a']['failures'] == 0
        assert agg['model-a']['avg_tokens_per_second'] == pytest.approx(112.5, rel=0.01)
        assert agg['model-a']['avg_quality_score'] == pytest.approx(0.875, rel=0.01)

    def test_aggregation_by_category(self, sample_results):
        """Test aggregation by category."""
        reporter = ReportGenerator(sample_results)
        agg = reporter.aggregated

        # Model-a should have coding and reasoning categories
        assert 'coding' in agg['model-a']['by_category']
        assert 'reasoning' in agg['model-a']['by_category']

        # Check category counts
        assert agg['model-a']['by_category']['coding']['count'] == 1
        assert agg['model-a']['by_category']['reasoning']['count'] == 1

    def test_success_rate_calculation(self, sample_results):
        """Test success rate calculation."""
        reporter = ReportGenerator(sample_results)
        agg = reporter.aggregated

        # model-a: 2 successes, 0 failures = 100%
        assert agg['model-a']['success_rate'] == 1.0

        # model-b: 1 success, 1 failure = 50%
        assert agg['model-b']['success_rate'] == pytest.approx(0.5, rel=0.01)

    def test_chart_data_preparation(self, sample_results):
        """Test chart data preparation."""
        reporter = ReportGenerator(sample_results)
        chart_data = reporter._prepare_chart_data()

        assert 'models' in chart_data
        assert 'speed' in chart_data
        assert 'quality' in chart_data
        assert 'latency' in chart_data
        assert 'memory' in chart_data
        assert 'success_rate' in chart_data

        assert len(chart_data['models']) == 2
        assert len(chart_data['speed']) == 2

    def test_generate_markdown(self, sample_results, sample_metadata):
        """Test Markdown report generation."""
        reporter = ReportGenerator(sample_results, sample_metadata)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.md'
            reporter.generate_markdown(str(output_path))

            assert output_path.exists()

            content = output_path.read_text()
            assert 'model-a' in content
            assert 'model-b' in content
            assert 'Tokens/Sec' in content

    def test_generate_html(self, sample_results, sample_metadata):
        """Test HTML report generation."""
        reporter = ReportGenerator(sample_results, sample_metadata)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.html'
            reporter.generate_html(str(output_path))

            assert output_path.exists()

            content = output_path.read_text()
            assert '<html' in content
            assert 'model-a' in content
            assert 'Chart.js' in content or 'chart.js' in content

    def test_generate_json(self, sample_results, sample_metadata):
        """Test JSON report generation."""
        reporter = ReportGenerator(sample_results, sample_metadata)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.json'
            reporter.generate_json(str(output_path))

            assert output_path.exists()

            with open(output_path) as f:
                data = json.load(f)

            assert 'summary' in data
            assert 'results' in data
            assert 'metadata' in data
            assert 'model-a' in data['summary']

    def test_empty_results(self):
        """Test handling of empty results."""
        reporter = ReportGenerator([])

        assert reporter.aggregated == {}

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.md'
            reporter.generate_markdown(str(output_path))
            assert output_path.exists()

    def test_all_failures(self):
        """Test handling when all tasks fail."""
        results = [
            {
                'model': 'model-a',
                'task_id': 'task1',
                'category': 'coding',
                'success': False,
                'error': 'Error 1',
            },
            {
                'model': 'model-a',
                'task_id': 'task2',
                'category': 'coding',
                'success': False,
                'error': 'Error 2',
            },
        ]

        reporter = ReportGenerator(results)

        # When all tasks fail, no successful data is aggregated
        # The aggregated dict will be empty since we only process successful results
        assert len(reporter.aggregated) == 0 or reporter.aggregated.get('model-a', {}).get('successes', 0) == 0

    def test_output_directory_creation(self, sample_results):
        """Test that output directories are created."""
        reporter = ReportGenerator(sample_results)

        with tempfile.TemporaryDirectory() as tmpdir:
            nested_path = Path(tmpdir) / 'nested' / 'dir' / 'report.md'
            reporter.generate_markdown(str(nested_path))

            assert nested_path.exists()
