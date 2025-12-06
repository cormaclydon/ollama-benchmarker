"""
Benchmark Runner - Core benchmark execution module.

Execute benchmarks across multiple Ollama models, collecting
performance metrics and quality scores.
"""

import ollama
import time
import psutil
import json
import platform
import subprocess
from typing import List, Dict, Optional
from pathlib import Path


class BenchmarkRunner:
    """
    Execute benchmarks across multiple Ollama models.

    Attributes:
        models: List of model names to benchmark
        client: Ollama client instance
        results: Collected benchmark results
    """

    def __init__(self, models: List[str], host: Optional[str] = None):
        """
        Initialize the benchmark runner.

        Args:
            models: List of Ollama model names to test
            host: Optional Ollama server host URL
        """
        self.models = models
        self.client = ollama.Client(host=host) if host else ollama.Client()
        self.results: List[Dict] = []

    def run_benchmark(self, tasks: List[Dict], verbose: bool = True) -> List[Dict]:
        """
        Run all tasks on all models.

        Args:
            tasks: List of benchmark tasks with structure:
                {
                    'id': 'task_id',
                    'category': 'coding|reasoning|creative',
                    'prompt': 'The prompt text',
                    'expected_keywords': ['keyword1', 'keyword2'],
                    'max_tokens': 500,
                    'temperature': 0.7
                }
            verbose: Whether to print progress

        Returns:
            List of results for each model+task combination
        """
        total_runs = len(self.models) * len(tasks)
        current_run = 0

        for model in self.models:
            if verbose:
                print(f'\n=== Testing {model} ===')

            # Pre-load model (warm-up)
            self._warmup_model(model, verbose)

            for task in tasks:
                current_run += 1
                if verbose:
                    print(f'[{current_run}/{total_runs}] {task["id"]}... ', end='', flush=True)

                result = self._run_single_task(model, task)
                self.results.append(result)

                if verbose:
                    if result['success']:
                        print(f'{result["tokens_per_second"]:.1f} tok/s')
                    else:
                        print(f'FAILED: {result.get("error", "Unknown error")}')

        return self.results

    def _warmup_model(self, model: str, verbose: bool = True):
        """
        Load model into memory before benchmarking.

        Args:
            model: Model name to warm up
            verbose: Whether to print status
        """
        if verbose:
            print(f'Warming up {model}...', end=' ', flush=True)

        try:
            self.client.generate(
                model=model,
                prompt='Hello',
                options={'num_predict': 5}
            )
            if verbose:
                print('ready')
        except Exception as e:
            if verbose:
                print(f'warning: {e}')

    def _run_single_task(self, model: str, task: Dict) -> Dict:
        """
        Execute single benchmark task.

        Args:
            model: Model name
            task: Task definition dict

        Returns:
            Result dict with metrics and response
        """
        # Get baseline memory usage
        process = psutil.Process()
        mem_before = process.memory_info().rss / 1024 / 1024  # MB

        # Run inference
        start_time = time.perf_counter()

        try:
            response = self.client.generate(
                model=model,
                prompt=task['prompt'],
                options={
                    'temperature': task.get('temperature', 0.7),
                    'num_predict': task.get('max_tokens', 500)
                }
            )

            end_time = time.perf_counter()

            # Extract metrics
            response_text = response.get('response', '')
            tokens_generated = response.get('eval_count', 0)
            prompt_tokens = response.get('prompt_eval_count', 0)

            elapsed = end_time - start_time
            latency_ms = elapsed * 1000
            tokens_per_second = tokens_generated / elapsed if elapsed > 0 else 0

            # Memory usage (delta)
            mem_after = process.memory_info().rss / 1024 / 1024
            memory_mb = max(0, mem_after - mem_before)

            # Quality evaluation
            from .evaluator import evaluate_response
            quality_score = evaluate_response(response_text, task)

            return {
                'model': model,
                'task_id': task['id'],
                'category': task['category'],
                'prompt': task['prompt'],
                'response': response_text,
                'tokens_generated': tokens_generated,
                'prompt_tokens': prompt_tokens,
                'latency_ms': round(latency_ms, 2),
                'tokens_per_second': round(tokens_per_second, 2),
                'memory_mb': round(memory_mb, 2),
                'quality_score': quality_score,
                'success': True,
                'timestamp': time.time()
            }

        except Exception as e:
            return {
                'model': model,
                'task_id': task['id'],
                'category': task['category'],
                'prompt': task['prompt'],
                'success': False,
                'error': str(e),
                'tokens_per_second': 0,
                'quality_score': 0,
                'timestamp': time.time()
            }

    def save_results(self, output_path: str):
        """
        Save results to JSON file.

        Args:
            output_path: Path to output JSON file
        """
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        with open(output, 'w', encoding='utf-8') as f:
            json.dump({
                'results': self.results,
                'metadata': self._get_system_info(),
                'timestamp': time.time()
            }, f, indent=2, ensure_ascii=False)

    def _get_system_info(self) -> Dict:
        """
        Collect system information for reproducibility.

        Returns:
            Dict with system specs
        """
        # Try to detect GPU
        gpu_info = self._detect_gpu()

        return {
            'platform': platform.system(),
            'platform_release': platform.release(),
            'processor': platform.processor(),
            'cpu_count': psutil.cpu_count(logical=True),
            'cpu_count_physical': psutil.cpu_count(logical=False),
            'total_memory_gb': round(psutil.virtual_memory().total / (1024**3), 2),
            'available_memory_gb': round(psutil.virtual_memory().available / (1024**3), 2),
            'gpu': gpu_info,
            'python_version': platform.python_version()
        }

    def _detect_gpu(self) -> str:
        """
        Attempt to detect GPU information.

        Returns:
            GPU name or 'Unknown'
        """
        # Try NVIDIA
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        # Try AMD (Windows)
        if platform.system() == 'Windows':
            try:
                import wmi
                w = wmi.WMI()
                for gpu in w.Win32_VideoController():
                    if 'AMD' in gpu.Name or 'Radeon' in gpu.Name:
                        return gpu.Name
            except:
                pass

        # Try generic approach on Windows
        if platform.system() == 'Windows':
            try:
                result = subprocess.run(
                    ['wmic', 'path', 'win32_videocontroller', 'get', 'name'],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                if result.returncode == 0:
                    lines = [l.strip() for l in result.stdout.strip().split('\n') if l.strip() and l.strip() != 'Name']
                    if lines:
                        return lines[0]
            except:
                pass

        return 'Unknown'

    def get_summary(self) -> Dict:
        """
        Get a summary of benchmark results.

        Returns:
            Summary dict with aggregated metrics per model
        """
        summary = {}

        for result in self.results:
            if not result.get('success'):
                continue

            model = result['model']
            if model not in summary:
                summary[model] = {
                    'total_tasks': 0,
                    'successful_tasks': 0,
                    'total_tokens': 0,
                    'total_time_ms': 0,
                    'quality_scores': []
                }

            summary[model]['total_tasks'] += 1
            summary[model]['successful_tasks'] += 1
            summary[model]['total_tokens'] += result.get('tokens_generated', 0)
            summary[model]['total_time_ms'] += result.get('latency_ms', 0)
            summary[model]['quality_scores'].append(result.get('quality_score', 0))

        # Calculate averages
        for model, data in summary.items():
            if data['quality_scores']:
                data['avg_quality'] = sum(data['quality_scores']) / len(data['quality_scores'])
            else:
                data['avg_quality'] = 0

            if data['total_time_ms'] > 0:
                data['avg_tokens_per_second'] = (data['total_tokens'] / data['total_time_ms']) * 1000
            else:
                data['avg_tokens_per_second'] = 0

        return summary
