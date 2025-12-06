"""
Ollama Model Performance Benchmarker

Automated benchmarking tool for Ollama models that tests coding,
reasoning, and generation tasks.
"""

__version__ = "1.0.0"

from .runner import BenchmarkRunner
from .evaluator import evaluate_response
from .reporter import ReportGenerator

__all__ = ["BenchmarkRunner", "evaluate_response", "ReportGenerator"]
