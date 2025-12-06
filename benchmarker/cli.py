"""
CLI - Command-line interface for Ollama Model Benchmarker.

Provides commands for running benchmarks, generating reports,
and listing available models.
"""

import click
import json
from pathlib import Path
from typing import Optional, Tuple

from .runner import BenchmarkRunner
from .reporter import ReportGenerator
from .tasks import load_tasks, get_default_tasks, filter_tasks_by_category


@click.group()
@click.version_option(version='1.0.0', prog_name='ollama-bench')
def cli():
    """
    Ollama Model Performance Benchmarker

    Automated benchmarking tool for comparing Ollama models
    across coding, reasoning, and creative tasks.

    Examples:

        ollama-bench run -m llama3.1:8b -m qwen2.5-coder:7b

        ollama-bench run -m llama3.1:8b --category coding

        ollama-bench report results.json
    """
    pass


@cli.command()
@click.option(
    '--models', '-m',
    multiple=True,
    required=True,
    help='Models to test (can specify multiple times)'
)
@click.option(
    '--tasks', '-t',
    type=click.Path(exists=True),
    default=None,
    help='Directory with task YAML files (uses defaults if not specified)'
)
@click.option(
    '--output', '-o',
    default='benchmark-results',
    help='Output directory for reports'
)
@click.option(
    '--category', '-c',
    multiple=True,
    type=click.Choice(['coding', 'reasoning', 'creative', 'general']),
    help='Filter tasks by category'
)
@click.option(
    '--format', '-f',
    multiple=True,
    type=click.Choice(['json', 'markdown', 'html']),
    default=['json', 'markdown', 'html'],
    help='Output formats to generate'
)
@click.option(
    '--host',
    default=None,
    help='Ollama server host URL'
)
@click.option(
    '--quiet', '-q',
    is_flag=True,
    help='Suppress progress output'
)
def run(
    models: Tuple[str, ...],
    tasks: Optional[str],
    output: str,
    category: Tuple[str, ...],
    format: Tuple[str, ...],
    host: Optional[str],
    quiet: bool
):
    """
    Run benchmark on specified models.

    Examples:

        ollama-bench run -m qwen2.5-coder:7b -m llama3.1:8b

        ollama-bench run -m llama3.1:8b -c coding -c reasoning

        ollama-bench run -m mistral:7b -t ./my-tasks -o ./results
    """
    # Load tasks
    if tasks:
        task_list = load_tasks(tasks)
        if not quiet:
            click.echo(f'Loaded {len(task_list)} tasks from {tasks}')
    else:
        task_list = get_default_tasks()
        if not quiet:
            click.echo(f'Using {len(task_list)} default tasks')

    # Filter by category if specified
    if category:
        task_list = filter_tasks_by_category(task_list, list(category))
        if not quiet:
            click.echo(f'Filtered to {len(task_list)} tasks in categories: {", ".join(category)}')

    if not task_list:
        click.echo('Error: No tasks to run', err=True)
        return

    if not quiet:
        click.echo(f'Testing {len(models)} model(s)\n')

    # Run benchmarks
    runner = BenchmarkRunner(list(models), host=host)

    try:
        results = runner.run_benchmark(task_list, verbose=not quiet)
    except Exception as e:
        click.echo(f'\nError during benchmark: {e}', err=True)
        return

    # Create output directory
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save results
    if 'json' in format:
        json_path = output_dir / 'results.json'
        runner.save_results(str(json_path))
        if not quiet:
            click.echo(f'\n[OK] Saved raw results to {json_path}')

    # Generate reports
    reporter = ReportGenerator(results, runner._get_system_info())

    if 'markdown' in format:
        md_path = output_dir / 'report.md'
        reporter.generate_markdown(str(md_path))
        if not quiet:
            click.echo(f'[OK] Generated Markdown report: {md_path}')

    if 'html' in format:
        html_path = output_dir / 'report.html'
        reporter.generate_html(str(html_path))
        if not quiet:
            click.echo(f'[OK] Generated HTML report: {html_path}')

    # Print summary
    if not quiet:
        click.echo('\n' + '=' * 50)
        click.echo('SUMMARY')
        click.echo('=' * 50)

        summary = runner.get_summary()
        for model, data in summary.items():
            click.echo(f'\n{model}:')
            click.echo(f'  Avg Speed: {data["avg_tokens_per_second"]:.1f} tok/s')
            click.echo(f'  Avg Quality: {data["avg_quality"]:.2f}')
            click.echo(f'  Tasks: {data["successful_tasks"]}/{data["total_tasks"]}')


@cli.command()
@click.argument('results_json', type=click.Path(exists=True))
@click.option(
    '--output', '-o',
    default=None,
    help='Output directory (defaults to same as input)'
)
@click.option(
    '--format', '-f',
    multiple=True,
    type=click.Choice(['markdown', 'html', 'json']),
    default=['markdown', 'html'],
    help='Output formats to generate'
)
def report(results_json: str, output: Optional[str], format: Tuple[str, ...]):
    """
    Generate reports from existing results JSON.

    Examples:

        ollama-bench report results.json

        ollama-bench report results.json -o ./new-reports -f html
    """
    with open(results_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = data.get('results', [])
    metadata = data.get('metadata', {})

    if not results:
        click.echo('Error: No results found in JSON file', err=True)
        return

    reporter = ReportGenerator(results, metadata)

    output_dir = Path(output) if output else Path(results_json).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    if 'markdown' in format:
        md_path = output_dir / 'report.md'
        reporter.generate_markdown(str(md_path))
        click.echo(f'[OK] Generated Markdown report: {md_path}')

    if 'html' in format:
        html_path = output_dir / 'report.html'
        reporter.generate_html(str(html_path))
        click.echo(f'[OK] Generated HTML report: {html_path}')

    if 'json' in format:
        json_path = output_dir / 'report-summary.json'
        reporter.generate_json(str(json_path))
        click.echo(f'[OK] Generated JSON summary: {json_path}')


@cli.command('list-models')
@click.option(
    '--host',
    default=None,
    help='Ollama server host URL'
)
def list_models(host: Optional[str]):
    """
    List available Ollama models.

    Shows all models currently available in your Ollama installation.
    """
    try:
        import ollama
        client = ollama.Client(host=host) if host else ollama.Client()
        models_response = client.list()

        # Handle both dict and Pydantic model responses
        if hasattr(models_response, 'models'):
            models = models_response.models
        else:
            models = models_response.get('models', [])

        if not models:
            click.echo('No models found. Pull models with: ollama pull <model>')
            return

        click.echo('Available models:\n')

        for model in models:
            # Handle both dict and Pydantic model
            if hasattr(model, 'model'):
                name = model.model
                size_bytes = getattr(model, 'size', 0)
                details = getattr(model, 'details', None)
                family = getattr(details, 'family', '') if details else ''
                params = getattr(details, 'parameter_size', '') if details else ''
            else:
                name = model.get('name', 'unknown')
                size_bytes = model.get('size', 0)
                details = model.get('details', {})
                family = details.get('family', '') if details else ''
                params = details.get('parameter_size', '') if details else ''

            size_gb = size_bytes / (1024**3)

            info_parts = []
            if size_gb >= 0.1:
                info_parts.append(f'{size_gb:.1f} GB')
            if params:
                info_parts.append(params)
            if family:
                info_parts.append(family)

            info_str = ' | '.join(info_parts) if info_parts else ''
            click.echo(f'  * {name}' + (f' ({info_str})' if info_str else ''))

    except Exception as e:
        click.echo(f'Error connecting to Ollama: {e}', err=True)
        click.echo('\nMake sure Ollama is running: ollama serve')


@cli.command('list-tasks')
@click.option(
    '--tasks', '-t',
    type=click.Path(exists=True),
    default=None,
    help='Directory with task YAML files'
)
@click.option(
    '--category', '-c',
    type=click.Choice(['coding', 'reasoning', 'creative', 'general']),
    default=None,
    help='Filter by category'
)
def list_tasks(tasks: Optional[str], category: Optional[str]):
    """
    List available benchmark tasks.

    Shows all tasks that will be run during benchmarking.
    """
    if tasks:
        task_list = load_tasks(tasks)
    else:
        task_list = get_default_tasks()

    if category:
        task_list = filter_tasks_by_category(task_list, [category])

    if not task_list:
        click.echo('No tasks found.')
        return

    click.echo(f'Available tasks ({len(task_list)} total):\n')

    # Group by category
    by_category: dict = {}
    for task in task_list:
        cat = task.get('category', 'general')
        if cat not in by_category:
            by_category[cat] = []
        by_category[cat].append(task)

    for cat, cat_tasks in by_category.items():
        click.echo(f'{cat.upper()} ({len(cat_tasks)} tasks):')
        for task in cat_tasks:
            task_id = task.get('id', 'unknown')
            desc = task.get('description', task.get('prompt', '')[:50] + '...')
            click.echo(f'  * {task_id}')
        click.echo()


@cli.command('quick')
@click.argument('model')
@click.option(
    '--host',
    default=None,
    help='Ollama server host URL'
)
def quick(model: str, host: Optional[str]):
    """
    Run a quick benchmark on a single model.

    Runs a small subset of tasks for quick testing.

    Example:

        ollama-bench quick llama3.1:8b
    """
    # Quick test tasks
    quick_tasks = [
        {
            'id': 'quick_code',
            'category': 'coding',
            'prompt': 'Write a Python function to check if a number is prime.',
            'expected_keywords': ['def', 'return'],
            'max_tokens': 200,
            'temperature': 0.2
        },
        {
            'id': 'quick_reason',
            'category': 'reasoning',
            'prompt': 'What is 15% of 200? Show your calculation.',
            'expected_keywords': ['30'],
            'max_tokens': 100,
            'temperature': 0.1
        },
        {
            'id': 'quick_creative',
            'category': 'creative',
            'prompt': 'Write one sentence describing a sunset.',
            'max_tokens': 50,
            'temperature': 0.7
        }
    ]

    click.echo(f'Quick benchmark: {model}\n')

    runner = BenchmarkRunner([model], host=host)
    results = runner.run_benchmark(quick_tasks)

    click.echo('\n' + '-' * 40)

    # Calculate and display summary
    successful = [r for r in results if r.get('success')]
    if successful:
        avg_speed = sum(r['tokens_per_second'] for r in successful) / len(successful)
        avg_quality = sum(r['quality_score'] for r in successful) / len(successful)

        click.echo(f'Average Speed: {avg_speed:.1f} tok/s')
        click.echo(f'Average Quality: {avg_quality:.2f}')
        click.echo(f'Success Rate: {len(successful)}/{len(results)}')
    else:
        click.echo('All tasks failed!')


def main():
    """Entry point for CLI."""
    cli()


if __name__ == '__main__':
    main()
