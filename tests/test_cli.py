"""Tests for the CLI module."""

import pytest
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from click.testing import CliRunner

from benchmarker.cli import cli, run, report, list_models, list_tasks, quick


@pytest.fixture
def runner():
    """Create CLI test runner."""
    return CliRunner()


@pytest.fixture
def mock_metadata():
    """Standard mock metadata for tests."""
    return {
        'platform': 'TestOS',
        'platform_release': '1.0',
        'processor': 'TestCPU',
        'cpu_count': 8,
        'cpu_count_physical': 4,
        'total_memory_gb': 16.0,
        'available_memory_gb': 8.0,
        'gpu': 'TestGPU',
        'python_version': '3.11.0',
    }


@pytest.fixture
def sample_results_file():
    """Create a temporary results JSON file."""
    results = {
        'results': [
            {
                'model': 'test-model',
                'task_id': 'task1',
                'category': 'coding',
                'prompt': 'Test prompt',
                'response': 'Test response',
                'tokens_generated': 100,
                'latency_ms': 1000,
                'tokens_per_second': 100.0,
                'memory_mb': 500,
                'quality_score': 0.85,
                'success': True,
            },
        ],
        'metadata': {
            'platform': 'TestOS',
            'processor': 'TestCPU',
            'cpu_count': 8,
            'total_memory_gb': 16.0,
            'gpu': 'TestGPU',
            'python_version': '3.11.0',
        }
    }

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(results, f)
        return f.name


class TestCLIHelp:
    """Test CLI help commands."""

    def test_main_help(self, runner):
        """Test main help command."""
        result = runner.invoke(cli, ['--help'])
        assert result.exit_code == 0
        assert 'Ollama Model Performance Benchmarker' in result.output

    def test_version(self, runner):
        """Test version command."""
        result = runner.invoke(cli, ['--version'])
        assert result.exit_code == 0
        assert '1.0.0' in result.output

    def test_run_help(self, runner):
        """Test run command help."""
        result = runner.invoke(cli, ['run', '--help'])
        assert result.exit_code == 0
        assert '--models' in result.output

    def test_report_help(self, runner):
        """Test report command help."""
        result = runner.invoke(cli, ['report', '--help'])
        assert result.exit_code == 0

    def test_list_models_help(self, runner):
        """Test list-models command help."""
        result = runner.invoke(cli, ['list-models', '--help'])
        assert result.exit_code == 0

    def test_list_tasks_help(self, runner):
        """Test list-tasks command help."""
        result = runner.invoke(cli, ['list-tasks', '--help'])
        assert result.exit_code == 0

    def test_quick_help(self, runner):
        """Test quick command help."""
        result = runner.invoke(cli, ['quick', '--help'])
        assert result.exit_code == 0


class TestRunCommand:
    """Test the run command."""

    @pytest.fixture
    def full_metadata(self):
        """Full metadata for templates."""
        return {
            'platform': 'TestOS',
            'platform_release': '1.0',
            'processor': 'TestCPU',
            'cpu_count': 8,
            'cpu_count_physical': 4,
            'total_memory_gb': 16.0,
            'available_memory_gb': 8.0,
            'gpu': 'TestGPU',
            'python_version': '3.11.0',
        }

    @patch('benchmarker.cli.BenchmarkRunner')
    def test_run_with_default_tasks(self, mock_runner_class, runner, full_metadata):
        """Test run command with default tasks."""
        mock_runner = Mock()
        mock_runner.run_benchmark.return_value = [
            {
                'model': 'test-model',
                'task_id': 'task1',
                'category': 'coding',
                'prompt': 'Test prompt',
                'response': 'Test response',
                'success': True,
                'tokens_per_second': 50.0,
                'tokens_generated': 100,
                'latency_ms': 2000,
                'memory_mb': 500,
                'quality_score': 0.8,
            }
        ]
        mock_runner._get_system_info.return_value = full_metadata
        mock_runner.get_summary.return_value = {
            'test-model': {
                'avg_tokens_per_second': 50.0,
                'avg_quality': 0.8,
                'successful_tasks': 1,
                'total_tasks': 1,
            }
        }
        mock_runner_class.return_value = mock_runner

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, [
                'run',
                '-m', 'test-model',
                '-o', tmpdir
            ])

        assert result.exit_code == 0
        mock_runner.run_benchmark.assert_called_once()

    @patch('benchmarker.cli.BenchmarkRunner')
    def test_run_with_category_filter(self, mock_runner_class, runner, full_metadata):
        """Test run command with category filter."""
        mock_runner = Mock()
        mock_runner.run_benchmark.return_value = []
        mock_runner._get_system_info.return_value = full_metadata
        mock_runner.get_summary.return_value = {}
        mock_runner_class.return_value = mock_runner

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, [
                'run',
                '-m', 'test-model',
                '-c', 'coding',
                '-o', tmpdir
            ])

        # Should filter to only coding tasks
        assert result.exit_code == 0

    @patch('benchmarker.cli.BenchmarkRunner')
    def test_run_with_custom_tasks(self, mock_runner_class, runner, full_metadata):
        """Test run command with custom task directory."""
        mock_runner = Mock()
        mock_runner.run_benchmark.return_value = []
        mock_runner._get_system_info.return_value = full_metadata
        mock_runner.get_summary.return_value = {}
        mock_runner_class.return_value = mock_runner

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a task file
            task_file = Path(tmpdir) / 'test.yaml'
            task_file.write_text('''
- id: custom_task
  prompt: Custom prompt
  category: coding
''')

            output_dir = Path(tmpdir) / 'output'
            result = runner.invoke(cli, [
                'run',
                '-m', 'test-model',
                '-t', tmpdir,
                '-o', str(output_dir)
            ])

        assert result.exit_code == 0

    @patch('benchmarker.cli.BenchmarkRunner')
    def test_run_quiet_mode(self, mock_runner_class, runner, full_metadata):
        """Test run command in quiet mode."""
        mock_runner = Mock()
        mock_runner.run_benchmark.return_value = []
        mock_runner._get_system_info.return_value = full_metadata
        mock_runner.get_summary.return_value = {}
        mock_runner_class.return_value = mock_runner

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, [
                'run',
                '-m', 'test-model',
                '-o', tmpdir,
                '-q'
            ])

        assert result.exit_code == 0

    @patch('benchmarker.cli.BenchmarkRunner')
    def test_run_with_host(self, mock_runner_class, runner, full_metadata):
        """Test run command with custom host."""
        mock_runner = Mock()
        mock_runner.run_benchmark.return_value = []
        mock_runner._get_system_info.return_value = full_metadata
        mock_runner.get_summary.return_value = {}
        mock_runner_class.return_value = mock_runner

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, [
                'run',
                '-m', 'test-model',
                '-o', tmpdir,
                '--host', 'http://localhost:11434'
            ])

        mock_runner_class.assert_called_with(['test-model'], host='http://localhost:11434')

    @patch('benchmarker.cli.BenchmarkRunner')
    def test_run_multiple_models(self, mock_runner_class, runner, full_metadata):
        """Test run command with multiple models."""
        mock_runner = Mock()
        mock_runner.run_benchmark.return_value = []
        mock_runner._get_system_info.return_value = full_metadata
        mock_runner.get_summary.return_value = {}
        mock_runner_class.return_value = mock_runner

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, [
                'run',
                '-m', 'model1',
                '-m', 'model2',
                '-o', tmpdir
            ])

        mock_runner_class.assert_called_with(['model1', 'model2'], host=None)

    @patch('benchmarker.cli.BenchmarkRunner')
    def test_run_format_options(self, mock_runner_class, runner, full_metadata):
        """Test run command with format options."""
        mock_runner = Mock()
        mock_runner.run_benchmark.return_value = [
            {
                'model': 'test',
                'task_id': 't1',
                'category': 'coding',
                'prompt': 'Test',
                'response': 'Response',
                'success': True,
                'tokens_per_second': 50,
                'tokens_generated': 100,
                'latency_ms': 2000,
                'memory_mb': 500,
                'quality_score': 0.8
            }
        ]
        mock_runner._get_system_info.return_value = full_metadata
        mock_runner.get_summary.return_value = {'test': {'avg_tokens_per_second': 50, 'avg_quality': 0.8, 'successful_tasks': 1, 'total_tasks': 1}}
        mock_runner_class.return_value = mock_runner

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, [
                'run',
                '-m', 'test-model',
                '-o', tmpdir,
                '-f', 'json',
                '-f', 'markdown'
            ])

        assert result.exit_code == 0

    @patch('benchmarker.cli.BenchmarkRunner')
    def test_run_with_empty_tasks(self, mock_runner_class, runner):
        """Test run command when task directory is empty."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create empty task directory
            task_dir = Path(tmpdir) / 'empty_tasks'
            task_dir.mkdir()
            output_dir = Path(tmpdir) / 'output'

            result = runner.invoke(cli, [
                'run',
                '-m', 'test-model',
                '-t', str(task_dir),  # Empty task directory
                '-o', str(output_dir)
            ])

        # Should report no tasks to run
        assert 'No tasks to run' in result.output or 'Error' in result.output

    @patch('benchmarker.cli.BenchmarkRunner')
    def test_run_benchmark_error(self, mock_runner_class, runner):
        """Test run command handles benchmark errors."""
        mock_runner = Mock()
        mock_runner.run_benchmark.side_effect = Exception('Benchmark failed')
        mock_runner_class.return_value = mock_runner

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, [
                'run',
                '-m', 'test-model',
                '-o', tmpdir
            ])

        assert 'Error during benchmark' in result.output


class TestReportCommand:
    """Test the report command."""

    def test_report_markdown(self, runner, sample_results_file):
        """Test generating markdown report."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, [
                'report',
                sample_results_file,
                '-o', tmpdir,
                '-f', 'markdown'
            ])

        assert result.exit_code == 0
        assert 'Generated Markdown report' in result.output

    def test_report_html(self, runner, sample_results_file):
        """Test generating HTML report."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, [
                'report',
                sample_results_file,
                '-o', tmpdir,
                '-f', 'html'
            ])

        assert result.exit_code == 0
        assert 'Generated HTML report' in result.output

    def test_report_json(self, runner, sample_results_file):
        """Test generating JSON report."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, [
                'report',
                sample_results_file,
                '-o', tmpdir,
                '-f', 'json'
            ])

        assert result.exit_code == 0
        assert 'Generated JSON summary' in result.output

    def test_report_all_formats(self, runner, sample_results_file):
        """Test generating all report formats."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, [
                'report',
                sample_results_file,
                '-o', tmpdir,
                '-f', 'markdown',
                '-f', 'html',
                '-f', 'json'
            ])

        assert result.exit_code == 0

    def test_report_default_output(self, runner, sample_results_file):
        """Test report with default output directory."""
        result = runner.invoke(cli, [
            'report',
            sample_results_file
        ])

        assert result.exit_code == 0

    def test_report_empty_results(self, runner):
        """Test report with empty results."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({'results': [], 'metadata': {}}, f)
            empty_file = f.name

        result = runner.invoke(cli, ['report', empty_file])

        assert 'No results found' in result.output


class TestListModelsCommand:
    """Test the list-models command."""

    @patch('ollama.Client')
    def test_list_models_success(self, mock_client_class, runner):
        """Test list-models with available models."""
        mock_client = Mock()
        mock_model = Mock()
        mock_model.model = 'test-model:7b'
        mock_model.size = 4 * 1024**3  # 4 GB
        mock_details = Mock()
        mock_details.family = 'llama'
        mock_details.parameter_size = '7B'
        mock_model.details = mock_details

        mock_response = Mock()
        mock_response.models = [mock_model]
        mock_client.list.return_value = mock_response
        mock_client_class.return_value = mock_client

        result = runner.invoke(cli, ['list-models'])

        assert result.exit_code == 0
        assert 'test-model:7b' in result.output
        assert '4.0 GB' in result.output

    @patch('ollama.Client')
    def test_list_models_empty(self, mock_client_class, runner):
        """Test list-models with no models."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.models = []
        mock_client.list.return_value = mock_response
        mock_client_class.return_value = mock_client

        result = runner.invoke(cli, ['list-models'])

        assert 'No models found' in result.output

    @patch('ollama.Client')
    def test_list_models_with_host(self, mock_client_class, runner):
        """Test list-models with custom host."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.models = []
        mock_client.list.return_value = mock_response
        mock_client_class.return_value = mock_client

        result = runner.invoke(cli, ['list-models', '--host', 'http://custom:11434'])

        mock_client_class.assert_called_with(host='http://custom:11434')

    @patch('ollama.Client')
    def test_list_models_connection_error(self, mock_client_class, runner):
        """Test list-models with connection error."""
        mock_client_class.side_effect = Exception('Connection refused')

        result = runner.invoke(cli, ['list-models'])

        assert 'Error connecting to Ollama' in result.output

    @patch('ollama.Client')
    def test_list_models_dict_response(self, mock_client_class, runner):
        """Test list-models with dict response format."""
        mock_client = Mock()
        mock_client.list.return_value = {
            'models': [
                {
                    'name': 'dict-model',
                    'size': 2 * 1024**3,
                    'details': {'family': 'test', 'parameter_size': '2B'}
                }
            ]
        }
        mock_client_class.return_value = mock_client

        result = runner.invoke(cli, ['list-models'])

        assert result.exit_code == 0
        assert 'dict-model' in result.output

    @patch('ollama.Client')
    def test_list_models_no_details(self, mock_client_class, runner):
        """Test list-models with model without details."""
        mock_client = Mock()
        mock_model = Mock()
        mock_model.model = 'no-details:latest'
        mock_model.size = 1024**3
        mock_model.details = None

        mock_response = Mock()
        mock_response.models = [mock_model]
        mock_client.list.return_value = mock_response
        mock_client_class.return_value = mock_client

        result = runner.invoke(cli, ['list-models'])

        assert result.exit_code == 0
        assert 'no-details:latest' in result.output


class TestListTasksCommand:
    """Test the list-tasks command."""

    def test_list_default_tasks(self, runner):
        """Test listing default tasks."""
        result = runner.invoke(cli, ['list-tasks'])

        assert result.exit_code == 0
        assert 'Available tasks' in result.output
        assert 'CODING' in result.output

    def test_list_tasks_with_category(self, runner):
        """Test listing tasks filtered by category."""
        result = runner.invoke(cli, ['list-tasks', '-c', 'coding'])

        assert result.exit_code == 0
        assert 'CODING' in result.output

    def test_list_tasks_from_directory(self, runner):
        """Test listing tasks from custom directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            task_file = Path(tmpdir) / 'test.yaml'
            task_file.write_text('''
- id: custom_task_1
  prompt: Custom prompt 1
  category: testing
- id: custom_task_2
  prompt: Custom prompt 2
  category: testing
''')

            result = runner.invoke(cli, ['list-tasks', '-t', tmpdir])

        assert result.exit_code == 0
        assert 'custom_task_1' in result.output

    def test_list_tasks_no_tasks(self, runner):
        """Test listing tasks when directory is empty."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Empty directory with no task files
            result = runner.invoke(cli, ['list-tasks', '-t', tmpdir])

        assert 'No tasks found' in result.output or result.exit_code == 0


class TestQuickCommand:
    """Test the quick command."""

    @patch('benchmarker.cli.BenchmarkRunner')
    def test_quick_success(self, mock_runner_class, runner):
        """Test quick benchmark with successful results."""
        mock_runner = Mock()
        mock_runner.run_benchmark.return_value = [
            {
                'model': 'test-model',
                'task_id': 'quick_code',
                'success': True,
                'tokens_per_second': 50.0,
                'quality_score': 0.8,
            },
            {
                'model': 'test-model',
                'task_id': 'quick_reason',
                'success': True,
                'tokens_per_second': 60.0,
                'quality_score': 0.9,
            },
            {
                'model': 'test-model',
                'task_id': 'quick_creative',
                'success': True,
                'tokens_per_second': 40.0,
                'quality_score': 0.7,
            },
        ]
        mock_runner_class.return_value = mock_runner

        result = runner.invoke(cli, ['quick', 'test-model'])

        assert result.exit_code == 0
        assert 'Average Speed' in result.output
        assert 'Average Quality' in result.output

    @patch('benchmarker.cli.BenchmarkRunner')
    def test_quick_with_host(self, mock_runner_class, runner):
        """Test quick benchmark with custom host."""
        mock_runner = Mock()
        mock_runner.run_benchmark.return_value = [
            {'model': 'test', 'success': True, 'tokens_per_second': 50, 'quality_score': 0.8}
        ]
        mock_runner_class.return_value = mock_runner

        result = runner.invoke(cli, ['quick', 'test-model', '--host', 'http://custom:11434'])

        mock_runner_class.assert_called_with(['test-model'], host='http://custom:11434')

    @patch('benchmarker.cli.BenchmarkRunner')
    def test_quick_all_failures(self, mock_runner_class, runner):
        """Test quick benchmark when all tasks fail."""
        mock_runner = Mock()
        mock_runner.run_benchmark.return_value = [
            {'model': 'test', 'success': False, 'error': 'Failed'},
            {'model': 'test', 'success': False, 'error': 'Failed'},
        ]
        mock_runner_class.return_value = mock_runner

        result = runner.invoke(cli, ['quick', 'test-model'])

        assert 'All tasks failed' in result.output


class TestCLIMain:
    """Test CLI main entry point."""

    def test_main_function(self, runner):
        """Test that main function works."""
        from benchmarker.cli import main

        # main() calls cli() which requires context
        # Just verify it's callable
        assert callable(main)
