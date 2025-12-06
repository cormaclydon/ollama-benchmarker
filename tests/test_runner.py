"""Tests for the benchmark runner module."""

import pytest
from unittest.mock import Mock, patch, MagicMock
import tempfile
import json
from pathlib import Path

from benchmarker.runner import BenchmarkRunner


class TestBenchmarkRunner:
    """Tests for BenchmarkRunner class."""

    def test_initialization(self):
        """Test runner initialization."""
        models = ['model1', 'model2']
        runner = BenchmarkRunner(models)

        assert runner.models == models
        assert runner.results == []

    def test_initialization_with_host(self):
        """Test runner initialization with custom host."""
        with patch('benchmarker.runner.ollama.Client') as mock_client:
            runner = BenchmarkRunner(['model1'], host='http://localhost:11434')
            mock_client.assert_called_with(host='http://localhost:11434')

    @patch('benchmarker.runner.ollama.Client')
    def test_warmup_model(self, mock_client_class):
        """Test model warmup."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client

        runner = BenchmarkRunner(['model1'])
        runner._warmup_model('model1', verbose=False)

        mock_client.generate.assert_called_once()

    @patch('benchmarker.runner.ollama.Client')
    def test_warmup_model_failure(self, mock_client_class):
        """Test warmup handles failures gracefully."""
        mock_client = Mock()
        mock_client.generate.side_effect = Exception('Connection error')
        mock_client_class.return_value = mock_client

        runner = BenchmarkRunner(['model1'])
        # Should not raise
        runner._warmup_model('model1', verbose=False)

    @patch('benchmarker.runner.ollama.Client')
    @patch('benchmarker.runner.psutil.Process')
    def test_run_single_task_success(self, mock_process, mock_client_class):
        """Test successful single task execution."""
        # Mock psutil
        mock_proc_instance = Mock()
        mock_proc_instance.memory_info.return_value.rss = 1024 * 1024 * 100  # 100 MB
        mock_process.return_value = mock_proc_instance

        # Mock ollama client
        mock_client = Mock()
        mock_client.generate.return_value = {
            'response': 'Test response',
            'eval_count': 50,
            'prompt_eval_count': 10,
        }
        mock_client_class.return_value = mock_client

        runner = BenchmarkRunner(['model1'])

        task = {
            'id': 'test_task',
            'category': 'coding',
            'prompt': 'Test prompt',
            'max_tokens': 100,
            'temperature': 0.5,
        }

        with patch('benchmarker.evaluator.evaluate_response', return_value=0.85):
            result = runner._run_single_task('model1', task)

        assert result['success'] is True
        assert result['model'] == 'model1'
        assert result['task_id'] == 'test_task'
        assert result['response'] == 'Test response'
        assert result['tokens_generated'] == 50
        assert result['quality_score'] == 0.85
        assert 'tokens_per_second' in result
        assert 'latency_ms' in result

    @patch('benchmarker.runner.ollama.Client')
    @patch('benchmarker.runner.psutil.Process')
    def test_run_single_task_failure(self, mock_process, mock_client_class):
        """Test task failure handling."""
        mock_proc_instance = Mock()
        mock_proc_instance.memory_info.return_value.rss = 1024 * 1024 * 100
        mock_process.return_value = mock_proc_instance

        mock_client = Mock()
        mock_client.generate.side_effect = Exception('Model not found')
        mock_client_class.return_value = mock_client

        runner = BenchmarkRunner(['model1'])

        task = {
            'id': 'test_task',
            'category': 'coding',
            'prompt': 'Test prompt',
        }

        result = runner._run_single_task('model1', task)

        assert result['success'] is False
        assert 'error' in result
        assert 'Model not found' in result['error']

    @patch('benchmarker.runner.ollama.Client')
    @patch('benchmarker.runner.psutil.Process')
    def test_run_benchmark(self, mock_process, mock_client_class):
        """Test full benchmark run."""
        mock_proc_instance = Mock()
        mock_proc_instance.memory_info.return_value.rss = 1024 * 1024 * 100
        mock_process.return_value = mock_proc_instance

        mock_client = Mock()
        mock_client.generate.return_value = {
            'response': 'Response',
            'eval_count': 25,
            'prompt_eval_count': 5,
        }
        mock_client_class.return_value = mock_client

        runner = BenchmarkRunner(['model1', 'model2'])

        tasks = [
            {'id': 'task1', 'category': 'coding', 'prompt': 'Prompt 1'},
            {'id': 'task2', 'category': 'reasoning', 'prompt': 'Prompt 2'},
        ]

        with patch('benchmarker.evaluator.evaluate_response', return_value=0.8):
            results = runner.run_benchmark(tasks, verbose=False)

        # 2 models x 2 tasks = 4 results
        assert len(results) == 4
        assert len(runner.results) == 4

    def test_save_results(self):
        """Test saving results to JSON."""
        runner = BenchmarkRunner(['model1'])
        runner.results = [
            {'model': 'model1', 'task_id': 'task1', 'success': True},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'results.json'

            with patch.object(runner, '_get_system_info', return_value={'platform': 'Test'}):
                runner.save_results(str(output_path))

            assert output_path.exists()

            with open(output_path) as f:
                data = json.load(f)

            assert 'results' in data
            assert 'metadata' in data
            assert len(data['results']) == 1

    def test_get_summary(self):
        """Test summary generation."""
        runner = BenchmarkRunner(['model1'])
        runner.results = [
            {
                'model': 'model1',
                'task_id': 'task1',
                'success': True,
                'tokens_generated': 100,
                'latency_ms': 1000,
                'quality_score': 0.8,
            },
            {
                'model': 'model1',
                'task_id': 'task2',
                'success': True,
                'tokens_generated': 50,
                'latency_ms': 500,
                'quality_score': 0.9,
            },
        ]

        summary = runner.get_summary()

        assert 'model1' in summary
        assert summary['model1']['total_tasks'] == 2
        assert summary['model1']['successful_tasks'] == 2
        assert summary['model1']['total_tokens'] == 150
        assert summary['model1']['avg_quality'] == pytest.approx(0.85, rel=0.01)

    @patch('benchmarker.runner.subprocess.run')
    def test_detect_gpu_nvidia(self, mock_run):
        """Test NVIDIA GPU detection."""
        mock_run.return_value = Mock(
            returncode=0,
            stdout='NVIDIA GeForce RTX 3080'
        )

        runner = BenchmarkRunner(['model1'])
        gpu = runner._detect_gpu()

        assert 'NVIDIA' in gpu or 'RTX' in gpu

    @patch('benchmarker.runner.subprocess.run')
    def test_detect_gpu_not_found(self, mock_run):
        """Test GPU detection when not available."""
        mock_run.side_effect = FileNotFoundError()

        runner = BenchmarkRunner(['model1'])
        gpu = runner._detect_gpu()

        # Should return Unknown or attempt fallback
        assert gpu is not None

    def test_get_system_info(self):
        """Test system info collection."""
        runner = BenchmarkRunner(['model1'])

        with patch.object(runner, '_detect_gpu', return_value='Test GPU'):
            info = runner._get_system_info()

        assert 'platform' in info
        assert 'processor' in info
        assert 'cpu_count' in info
        assert 'total_memory_gb' in info
        assert 'gpu' in info
        assert 'python_version' in info

    @patch('benchmarker.runner.subprocess.run')
    def test_detect_gpu_timeout(self, mock_run):
        """Test GPU detection with timeout."""
        import subprocess
        mock_run.side_effect = subprocess.TimeoutExpired('nvidia-smi', 5)

        runner = BenchmarkRunner(['model1'])
        gpu = runner._detect_gpu()

        # Should handle timeout gracefully
        assert gpu is not None

    @patch('benchmarker.runner.ollama.Client')
    @patch('benchmarker.runner.psutil.Process')
    def test_run_single_task_with_defaults(self, mock_process, mock_client_class):
        """Test task execution with default parameters."""
        mock_proc_instance = Mock()
        mock_proc_instance.memory_info.return_value.rss = 1024 * 1024 * 100
        mock_process.return_value = mock_proc_instance

        mock_client = Mock()
        mock_client.generate.return_value = {
            'response': 'Response text',
            'eval_count': 30,
        }
        mock_client_class.return_value = mock_client

        runner = BenchmarkRunner(['model1'])

        task = {
            'id': 'test_task',
            'category': 'general',
            'prompt': 'Test prompt',
            # No temperature or max_tokens - should use defaults
        }

        with patch('benchmarker.evaluator.evaluate_response', return_value=0.7):
            result = runner._run_single_task('model1', task)

        assert result['success'] is True
        # Verify defaults were used
        call_args = mock_client.generate.call_args
        assert call_args[1]['options']['temperature'] == 0.7
        assert call_args[1]['options']['num_predict'] == 500

    def test_get_summary_with_failures(self):
        """Test summary generation with failed tasks."""
        runner = BenchmarkRunner(['model1'])
        runner.results = [
            {
                'model': 'model1',
                'task_id': 'task1',
                'success': True,
                'tokens_generated': 100,
                'latency_ms': 1000,
                'quality_score': 0.8,
            },
            {
                'model': 'model1',
                'task_id': 'task2',
                'success': False,
                'error': 'Failed',
            },
        ]

        summary = runner.get_summary()

        assert 'model1' in summary
        assert summary['model1']['successful_tasks'] == 1
        assert summary['model1']['total_tasks'] == 1  # Only counts successful

    def test_get_summary_empty_results(self):
        """Test summary with no results."""
        runner = BenchmarkRunner(['model1'])
        runner.results = []

        summary = runner.get_summary()

        assert summary == {}

    def test_get_summary_zero_latency(self):
        """Test summary handles zero latency."""
        runner = BenchmarkRunner(['model1'])
        runner.results = [
            {
                'model': 'model1',
                'task_id': 'task1',
                'success': True,
                'tokens_generated': 100,
                'latency_ms': 0,
                'quality_score': 0.8,
            },
        ]

        summary = runner.get_summary()

        # Should handle zero latency without division error
        assert 'model1' in summary

    @patch('benchmarker.runner.ollama.Client')
    def test_warmup_with_verbose_true(self, mock_client_class):
        """Test warmup with verbose output."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client

        runner = BenchmarkRunner(['model1'])
        runner._warmup_model('model1', verbose=True)

        mock_client.generate.assert_called_once()

    @patch('benchmarker.runner.ollama.Client')
    @patch('benchmarker.runner.psutil.Process')
    def test_run_benchmark_with_verbose(self, mock_process, mock_client_class):
        """Test benchmark run with verbose output."""
        mock_proc_instance = Mock()
        mock_proc_instance.memory_info.return_value.rss = 1024 * 1024 * 100
        mock_process.return_value = mock_proc_instance

        mock_client = Mock()
        mock_client.generate.return_value = {
            'response': 'Response',
            'eval_count': 25,
        }
        mock_client_class.return_value = mock_client

        runner = BenchmarkRunner(['model1'])

        tasks = [
            {'id': 'task1', 'category': 'coding', 'prompt': 'Prompt 1'},
        ]

        with patch('benchmarker.evaluator.evaluate_response', return_value=0.8):
            results = runner.run_benchmark(tasks, verbose=True)

        assert len(results) == 1

    def test_save_results_creates_directory(self):
        """Test that save_results creates parent directories."""
        runner = BenchmarkRunner(['model1'])
        runner.results = [{'model': 'model1', 'success': True}]

        with tempfile.TemporaryDirectory() as tmpdir:
            nested_path = Path(tmpdir) / 'nested' / 'dir' / 'results.json'

            with patch.object(runner, '_get_system_info', return_value={'platform': 'Test'}):
                runner.save_results(str(nested_path))

            assert nested_path.exists()
