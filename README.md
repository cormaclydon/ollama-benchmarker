# Ollama Model Performance Benchmarker

Automated benchmarking tool for Ollama models that tests coding, reasoning, and generation tasks. Tracks inference speed, token usage, and quality metrics. Generates comparison reports to help developers choose the right model for their hardware and use case.

## Features

- **Multi-Model Testing:** Run same prompts across multiple models
- **Task Categories:** Code completion, bug fixing, reasoning, creative writing
- **Performance Metrics:** Tokens/second, latency, memory usage
- **Quality Scoring:** Automated evaluation of responses
- **Hardware Tracking:** Record GPU, RAM, CPU for reproducibility
- **Multiple Report Formats:** Markdown, HTML with charts, JSON

## Installation

```bash
# Clone the repository
git clone https://github.com/example/ollama-benchmarker.git
cd ollama-benchmarker

# Install in development mode
pip install -e .

# Or install with chart support
pip install -e ".[charts]"

# Or install with dev dependencies
pip install -e ".[dev]"
```

## Requirements

- Python 3.11+
- Ollama running locally (or accessible via network)
- Dependencies: ollama, click, psutil, pyyaml, jinja2

## Quick Start

```bash
# List available models
ollama-bench list-models

# Quick benchmark a single model
ollama-bench quick llama3.1:8b

# Full benchmark with multiple models
ollama-bench run -m llama3.1:8b -m qwen2.5-coder:7b

# Run only coding tasks
ollama-bench run -m llama3.1:8b -c coding

# Use custom tasks
ollama-bench run -m llama3.1:8b -t ./my-tasks

# Generate reports from existing results
ollama-bench report results.json
```

## Commands

### `ollama-bench run`

Run benchmarks on specified models.

```bash
ollama-bench run [OPTIONS]

Options:
  -m, --models TEXT      Models to test (required, can specify multiple)
  -t, --tasks PATH       Directory with task YAML files
  -o, --output TEXT      Output directory for reports (default: benchmark-results)
  -c, --category TEXT    Filter tasks by category (coding, reasoning, creative)
  -f, --format TEXT      Output formats (json, markdown, html)
  --host TEXT            Ollama server host URL
  -q, --quiet            Suppress progress output
```

### `ollama-bench report`

Generate reports from existing results.

```bash
ollama-bench report RESULTS_JSON [OPTIONS]

Options:
  -o, --output TEXT      Output directory
  -f, --format TEXT      Output formats (markdown, html, json)
```

### `ollama-bench list-models`

List available Ollama models.

```bash
ollama-bench list-models [--host URL]
```

### `ollama-bench list-tasks`

List available benchmark tasks.

```bash
ollama-bench list-tasks [-t TASKS_DIR] [-c CATEGORY]
```

### `ollama-bench quick`

Run a quick benchmark on a single model.

```bash
ollama-bench quick MODEL [--host URL]
```

## Task Definitions

Tasks are defined in YAML files. Each task has the following structure:

```yaml
- id: task_unique_id
  category: coding  # coding, reasoning, creative, general
  description: Short description
  prompt: |
    The prompt text to send to the model.
    Can be multi-line.
  expected_keywords:
    - keyword1
    - keyword2
  min_length: 50      # Minimum response length
  max_length: 500     # Maximum response length
  max_tokens: 300     # Max tokens to generate
  temperature: 0.2    # Sampling temperature
```

### Built-in Task Categories

- **Coding:** Code completion, bug fixing, refactoring, explanation
- **Reasoning:** Logic puzzles, math problems, analogies, deduction
- **Creative:** Story writing, poetry, dialogue, descriptions

### Custom Tasks

Place custom YAML files in `tasks/custom/` or specify a custom directory with `-t`.

## Output

### JSON Results

Raw results saved to `results.json`:

```json
{
  "results": [
    {
      "model": "llama3.1:8b",
      "task_id": "code_fibonacci",
      "category": "coding",
      "tokens_per_second": 45.2,
      "latency_ms": 2210,
      "quality_score": 0.85,
      "success": true
    }
  ],
  "metadata": {
    "platform": "Windows",
    "gpu": "NVIDIA GeForce RTX 3080",
    "cpu_count": 16,
    "total_memory_gb": 32.0
  }
}
```

### Markdown Report

Human-readable summary with tables and comparison charts (ASCII).

### HTML Report

Interactive report with Chart.js visualizations.

## Quality Scoring

Responses are evaluated on:

1. **Keyword Matching:** Presence of expected terms
2. **Length Appropriateness:** Response within expected length range
3. **Code Validity:** For coding tasks, checks for valid syntax patterns
4. **Reasoning Structure:** For reasoning tasks, checks for logical connectors

Scores range from 0.0 (poor) to 1.0 (excellent).

## Programmatic Usage

```python
from benchmarker import BenchmarkRunner, ReportGenerator
from benchmarker.tasks import get_default_tasks, create_task

# Create runner
runner = BenchmarkRunner(['llama3.1:8b', 'qwen2.5-coder:7b'])

# Use default tasks
tasks = get_default_tasks()

# Or create custom tasks
custom_task = create_task(
    task_id='my_task',
    prompt='Write a hello world in Python',
    category='coding',
    expected_keywords=['print', 'hello'],
    max_tokens=100
)
tasks.append(custom_task)

# Run benchmark
results = runner.run_benchmark(tasks)

# Save results
runner.save_results('results.json')

# Generate reports
reporter = ReportGenerator(results, runner._get_system_info())
reporter.generate_markdown('report.md')
reporter.generate_html('report.html')
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run tests with coverage
pytest --cov=benchmarker
```

## Project Structure

```
ollama-benchmarker/
├── benchmarker/
│   ├── __init__.py
│   ├── cli.py           # Command-line interface
│   ├── runner.py        # Core benchmark execution
│   ├── evaluator.py     # Response quality evaluation
│   ├── reporter.py      # Report generation
│   └── tasks.py         # Task loading and validation
├── tasks/
│   ├── coding.yaml      # Coding benchmark tasks
│   ├── reasoning.yaml   # Reasoning benchmark tasks
│   ├── creative.yaml    # Creative writing tasks
│   └── custom/          # Custom task files
├── reports/
│   ├── templates/
│   │   ├── markdown.jinja2
│   │   └── html.jinja2
│   └── output/
├── tests/
├── pyproject.toml
└── README.md
```

## License

MIT License
