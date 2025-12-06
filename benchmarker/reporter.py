"""
Report Generator - Generate benchmark reports in multiple formats.

Supports Markdown and HTML output with charts and detailed metrics.
"""

import json
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Any
from jinja2 import Template, Environment, FileSystemLoader


class ReportGenerator:
    """
    Generate benchmark reports in multiple formats.

    Attributes:
        results: Raw benchmark results
        aggregated: Aggregated results by model
        metadata: System metadata from benchmark run
    """

    def __init__(self, results: List[Dict], metadata: Optional[Dict] = None):
        """
        Initialize report generator.

        Args:
            results: List of benchmark results
            metadata: Optional system metadata
        """
        self.results = results
        self.metadata = metadata or {}
        self.aggregated = self._aggregate_results()

    def _aggregate_results(self) -> Dict:
        """
        Aggregate results by model.

        Returns:
            Dict with aggregated metrics per model
        """
        agg: Dict[str, Any] = {}

        # First pass: collect all values
        for result in self.results:
            model = result['model']

            if model not in agg:
                agg[model] = {
                    'tokens_per_second': [],
                    'latency_ms': [],
                    'quality_scores': [],
                    'memory_mb': [],
                    'successes': 0,
                    'failures': 0,
                    'by_category': {},
                    'tasks': []
                }

            if result.get('success', False):
                agg[model]['tokens_per_second'].append(result.get('tokens_per_second', 0))
                agg[model]['latency_ms'].append(result.get('latency_ms', 0))
                agg[model]['quality_scores'].append(result.get('quality_score', 0))
                agg[model]['memory_mb'].append(result.get('memory_mb', 0))
                agg[model]['successes'] += 1
                agg[model]['tasks'].append(result)

                # By category
                category = result.get('category', 'unknown')
                if category not in agg[model]['by_category']:
                    agg[model]['by_category'][category] = {
                        'tokens_per_second': [],
                        'quality_scores': [],
                        'count': 0
                    }

                agg[model]['by_category'][category]['tokens_per_second'].append(
                    result.get('tokens_per_second', 0)
                )
                agg[model]['by_category'][category]['quality_scores'].append(
                    result.get('quality_score', 0)
                )
                agg[model]['by_category'][category]['count'] += 1
            else:
                agg[model]['failures'] += 1

        # Second pass: calculate averages
        for model, data in agg.items():
            # Overall averages
            if data['tokens_per_second']:
                data['avg_tokens_per_second'] = statistics.mean(data['tokens_per_second'])
                data['std_tokens_per_second'] = (
                    statistics.stdev(data['tokens_per_second'])
                    if len(data['tokens_per_second']) > 1 else 0
                )
            else:
                data['avg_tokens_per_second'] = 0
                data['std_tokens_per_second'] = 0

            if data['latency_ms']:
                data['avg_latency_ms'] = statistics.mean(data['latency_ms'])
            else:
                data['avg_latency_ms'] = 0

            if data['quality_scores']:
                data['avg_quality_score'] = statistics.mean(data['quality_scores'])
            else:
                data['avg_quality_score'] = 0

            if data['memory_mb']:
                data['avg_memory_mb'] = statistics.mean(data['memory_mb'])
            else:
                data['avg_memory_mb'] = 0

            total = data['successes'] + data['failures']
            data['success_rate'] = data['successes'] / total if total > 0 else 0

            # Category averages
            for category, cat_data in data['by_category'].items():
                if cat_data['tokens_per_second']:
                    cat_data['avg_tokens_per_second'] = statistics.mean(
                        cat_data['tokens_per_second']
                    )
                else:
                    cat_data['avg_tokens_per_second'] = 0

                if cat_data['quality_scores']:
                    cat_data['avg_quality_score'] = statistics.mean(
                        cat_data['quality_scores']
                    )
                else:
                    cat_data['avg_quality_score'] = 0

        return agg

    def generate_markdown(self, output_path: str):
        """
        Generate Markdown report.

        Args:
            output_path: Path to output Markdown file
        """
        template = self._get_markdown_template()

        # Filter successful results for detailed section
        successful_results = [r for r in self.results if r.get('success', False)]

        markdown = template.render(
            models=self.aggregated,
            results=successful_results,
            metadata=self.metadata
        )

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        with open(output, 'w', encoding='utf-8') as f:
            f.write(markdown)

    def generate_html(self, output_path: str):
        """
        Generate HTML report with charts.

        Args:
            output_path: Path to output HTML file
        """
        template = self._get_html_template()

        successful_results = [r for r in self.results if r.get('success', False)]

        html = template.render(
            models=self.aggregated,
            results=successful_results,
            metadata=self.metadata,
            chart_data=self._prepare_chart_data()
        )

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        with open(output, 'w', encoding='utf-8') as f:
            f.write(html)

    def generate_json(self, output_path: str):
        """
        Generate JSON report with all data.

        Args:
            output_path: Path to output JSON file
        """
        report_data = {
            'summary': {
                model: {
                    'avg_tokens_per_second': data['avg_tokens_per_second'],
                    'avg_latency_ms': data['avg_latency_ms'],
                    'avg_quality_score': data['avg_quality_score'],
                    'avg_memory_mb': data['avg_memory_mb'],
                    'success_rate': data['success_rate'],
                    'total_tasks': data['successes'] + data['failures'],
                    'by_category': {
                        cat: {
                            'avg_tokens_per_second': cat_data['avg_tokens_per_second'],
                            'avg_quality_score': cat_data['avg_quality_score'],
                            'count': cat_data['count']
                        }
                        for cat, cat_data in data['by_category'].items()
                    }
                }
                for model, data in self.aggregated.items()
            },
            'results': self.results,
            'metadata': self.metadata
        }

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        with open(output, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)

    def _prepare_chart_data(self) -> Dict:
        """
        Prepare data for JavaScript charts.

        Returns:
            Dict with chart-ready data
        """
        models = list(self.aggregated.keys())

        return {
            'models': models,
            'speed': [
                round(self.aggregated[m]['avg_tokens_per_second'], 1)
                for m in models
            ],
            'quality': [
                round(self.aggregated[m]['avg_quality_score'] * 100, 1)
                for m in models
            ],
            'latency': [
                round(self.aggregated[m]['avg_latency_ms'], 0)
                for m in models
            ],
            'memory': [
                round(self.aggregated[m]['avg_memory_mb'], 0)
                for m in models
            ],
            'success_rate': [
                round(self.aggregated[m]['success_rate'] * 100, 1)
                for m in models
            ]
        }

    def _get_markdown_template(self) -> Template:
        """Get Markdown report template."""
        # Try to load from file first
        template_path = Path(__file__).parent.parent / 'reports' / 'templates' / 'markdown.jinja2'

        if template_path.exists():
            with open(template_path, encoding='utf-8') as f:
                return Template(f.read())

        # Fallback to embedded template
        return Template(self._default_markdown_template())

    def _get_html_template(self) -> Template:
        """Get HTML report template."""
        template_path = Path(__file__).parent.parent / 'reports' / 'templates' / 'html.jinja2'

        if template_path.exists():
            with open(template_path, encoding='utf-8') as f:
                return Template(f.read())

        return Template(self._default_html_template())

    def _default_markdown_template(self) -> str:
        """Embedded Markdown template."""
        return '''# Ollama Model Benchmark Results

## System Information
{% if metadata %}
- **Platform:** {{ metadata.platform }} {{ metadata.platform_release }}
- **CPU:** {{ metadata.processor }} ({{ metadata.cpu_count }} cores)
- **RAM:** {{ "%.1f"|format(metadata.total_memory_gb) }} GB
- **GPU:** {{ metadata.gpu }}
{% endif %}

## Summary

| Model | Tokens/Sec | Latency (ms) | Quality Score | Success Rate |
|-------|-----------|--------------|---------------|--------------|
{% for model, data in models.items() -%}
| {{ model }} | {{ "%.1f"|format(data.avg_tokens_per_second) }} | {{ "%.0f"|format(data.avg_latency_ms) }} | {{ "%.2f"|format(data.avg_quality_score) }} | {{ "%.1f"|format(data.success_rate * 100) }}% |
{% endfor %}

## Performance by Category

{% for model, data in models.items() %}
### {{ model }}

{% for category, cat_data in data.by_category.items() %}
**{{ category|capitalize }}:** ({{ cat_data.count }} tasks)
- Speed: {{ "%.1f"|format(cat_data.avg_tokens_per_second) }} tok/s
- Quality: {{ "%.2f"|format(cat_data.avg_quality_score) }}
{% endfor %}

{% endfor %}

## Detailed Results

{% for result in results[:20] %}
### {{ result.task_id }} ({{ result.model }})

**Category:** {{ result.category }}

**Prompt:**
```
{{ result.prompt[:200] }}{% if result.prompt|length > 200 %}...{% endif %}
```

**Response:**
```
{{ result.response[:300] }}{% if result.response|length > 300 %}...{% endif %}
```

**Metrics:**
- Tokens/sec: {{ "%.1f"|format(result.tokens_per_second) }}
- Quality: {{ "%.2f"|format(result.quality_score) }}
- Latency: {{ "%.0f"|format(result.latency_ms) }}ms
- Tokens generated: {{ result.tokens_generated }}

---
{% endfor %}
{% if results|length > 20 %}
*... and {{ results|length - 20 }} more results*
{% endif %}
'''

    def _default_html_template(self) -> str:
        """Embedded HTML template with Chart.js."""
        return '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Ollama Benchmark Results</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.6;
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }
        h1, h2, h3 { color: #333; }
        .card {
            background: white;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .charts-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 20px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 10px 0;
        }
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        th { background: #f8f9fa; font-weight: 600; }
        tr:hover { background: #f8f9fa; }
        .metric-good { color: #28a745; }
        .metric-medium { color: #ffc107; }
        .metric-bad { color: #dc3545; }
        pre {
            background: #f4f4f4;
            padding: 10px;
            border-radius: 4px;
            overflow-x: auto;
            font-size: 13px;
        }
        .result-card {
            border-left: 4px solid #007bff;
        }
        .meta-info { color: #666; font-size: 14px; }
    </style>
</head>
<body>
    <h1>Ollama Model Benchmark Results</h1>

    {% if metadata %}
    <div class="card">
        <h2>System Information</h2>
        <p class="meta-info">
            <strong>Platform:</strong> {{ metadata.platform }} {{ metadata.platform_release }} |
            <strong>CPU:</strong> {{ metadata.processor }} ({{ metadata.cpu_count }} cores) |
            <strong>RAM:</strong> {{ "%.1f"|format(metadata.total_memory_gb) }} GB |
            <strong>GPU:</strong> {{ metadata.gpu }}
        </p>
    </div>
    {% endif %}

    <div class="card">
        <h2>Summary</h2>
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Tokens/Sec</th>
                    <th>Latency (ms)</th>
                    <th>Quality Score</th>
                    <th>Success Rate</th>
                </tr>
            </thead>
            <tbody>
                {% for model, data in models.items() %}
                <tr>
                    <td><strong>{{ model }}</strong></td>
                    <td>{{ "%.1f"|format(data.avg_tokens_per_second) }}</td>
                    <td>{{ "%.0f"|format(data.avg_latency_ms) }}</td>
                    <td>{{ "%.2f"|format(data.avg_quality_score) }}</td>
                    <td>{{ "%.1f"|format(data.success_rate * 100) }}%</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>

    <div class="charts-grid">
        <div class="card">
            <h3>Speed Comparison (Tokens/Second)</h3>
            <canvas id="speedChart"></canvas>
        </div>
        <div class="card">
            <h3>Quality Scores (%)</h3>
            <canvas id="qualityChart"></canvas>
        </div>
    </div>

    <div class="card">
        <h2>Performance by Category</h2>
        {% for model, data in models.items() %}
        <h3>{{ model }}</h3>
        <table>
            <thead>
                <tr>
                    <th>Category</th>
                    <th>Tasks</th>
                    <th>Avg Speed (tok/s)</th>
                    <th>Avg Quality</th>
                </tr>
            </thead>
            <tbody>
                {% for category, cat_data in data.by_category.items() %}
                <tr>
                    <td>{{ category|capitalize }}</td>
                    <td>{{ cat_data.count }}</td>
                    <td>{{ "%.1f"|format(cat_data.avg_tokens_per_second) }}</td>
                    <td>{{ "%.2f"|format(cat_data.avg_quality_score) }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        {% endfor %}
    </div>

    <div class="card">
        <h2>Detailed Results</h2>
        {% for result in results[:20] %}
        <div class="card result-card">
            <h3>{{ result.task_id }} ({{ result.model }})</h3>
            <p class="meta-info">
                Category: {{ result.category }} |
                Tokens/sec: {{ "%.1f"|format(result.tokens_per_second) }} |
                Quality: {{ "%.2f"|format(result.quality_score) }} |
                Latency: {{ "%.0f"|format(result.latency_ms) }}ms
            </p>
            <details>
                <summary>Show prompt & response</summary>
                <h4>Prompt:</h4>
                <pre>{{ result.prompt[:500] }}{% if result.prompt|length > 500 %}...{% endif %}</pre>
                <h4>Response:</h4>
                <pre>{{ result.response[:800] }}{% if result.response|length > 800 %}...{% endif %}</pre>
            </details>
        </div>
        {% endfor %}
        {% if results|length > 20 %}
        <p><em>... and {{ results|length - 20 }} more results</em></p>
        {% endif %}
    </div>

    <script>
        const chartData = {{ chart_data | tojson }};

        const colors = [
            'rgba(54, 162, 235, 0.8)',
            'rgba(255, 99, 132, 0.8)',
            'rgba(75, 192, 192, 0.8)',
            'rgba(255, 206, 86, 0.8)',
            'rgba(153, 102, 255, 0.8)',
            'rgba(255, 159, 64, 0.8)'
        ];

        new Chart(document.getElementById('speedChart'), {
            type: 'bar',
            data: {
                labels: chartData.models,
                datasets: [{
                    label: 'Tokens/Second',
                    data: chartData.speed,
                    backgroundColor: colors
                }]
            },
            options: {
                responsive: true,
                plugins: { legend: { display: false } }
            }
        });

        new Chart(document.getElementById('qualityChart'), {
            type: 'bar',
            data: {
                labels: chartData.models,
                datasets: [{
                    label: 'Quality Score (%)',
                    data: chartData.quality,
                    backgroundColor: colors
                }]
            },
            options: {
                responsive: true,
                plugins: { legend: { display: false } },
                scales: { y: { max: 100 } }
            }
        });
    </script>
</body>
</html>'''
