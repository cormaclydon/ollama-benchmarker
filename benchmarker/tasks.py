"""
Task Loader - Load and validate benchmark tasks from YAML files.

Provides utilities for loading task definitions and creating custom tasks.
"""

import yaml
from pathlib import Path
from typing import List, Dict, Optional


def load_tasks(tasks_path: str) -> List[Dict]:
    """
    Load all task definitions from a directory.

    Args:
        tasks_path: Path to directory containing YAML task files

    Returns:
        List of task dictionaries
    """
    tasks_dir = Path(tasks_path)
    task_list: List[Dict] = []

    if not tasks_dir.exists():
        raise FileNotFoundError(f"Tasks directory not found: {tasks_path}")

    # Load all YAML files
    for task_file in tasks_dir.glob('*.yaml'):
        file_tasks = load_task_file(str(task_file))
        task_list.extend(file_tasks)

    for task_file in tasks_dir.glob('*.yml'):
        file_tasks = load_task_file(str(task_file))
        task_list.extend(file_tasks)

    # Also check custom subdirectory
    custom_dir = tasks_dir / 'custom'
    if custom_dir.exists():
        for task_file in custom_dir.glob('*.yaml'):
            file_tasks = load_task_file(str(task_file))
            task_list.extend(file_tasks)
        for task_file in custom_dir.glob('*.yml'):
            file_tasks = load_task_file(str(task_file))
            task_list.extend(file_tasks)

    return task_list


def load_task_file(file_path: str) -> List[Dict]:
    """
    Load tasks from a single YAML file.

    Args:
        file_path: Path to YAML file

    Returns:
        List of task dictionaries
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = yaml.safe_load(f)

    if content is None:
        return []

    # Handle both list format and dict with 'tasks' key
    if isinstance(content, list):
        tasks = content
    elif isinstance(content, dict) and 'tasks' in content:
        tasks = content['tasks']
    else:
        tasks = [content]

    # Validate each task
    validated_tasks = []
    for task in tasks:
        validated = validate_task(task)
        if validated:
            validated_tasks.append(validated)

    return validated_tasks


def validate_task(task: Dict) -> Optional[Dict]:
    """
    Validate and normalize a task definition.

    Args:
        task: Task dictionary

    Returns:
        Validated task or None if invalid
    """
    # Required fields
    if 'id' not in task or 'prompt' not in task:
        return None

    # Set defaults
    validated = {
        'id': str(task['id']),
        'category': task.get('category', 'general'),
        'prompt': str(task['prompt']),
        'max_tokens': int(task.get('max_tokens', 500)),
        'temperature': float(task.get('temperature', 0.7)),
    }

    # Optional fields
    if 'expected_keywords' in task:
        validated['expected_keywords'] = list(task['expected_keywords'])

    if 'min_length' in task:
        validated['min_length'] = int(task['min_length'])

    if 'max_length' in task:
        validated['max_length'] = int(task['max_length'])

    if 'description' in task:
        validated['description'] = str(task['description'])

    return validated


def create_task(
    task_id: str,
    prompt: str,
    category: str = 'general',
    expected_keywords: Optional[List[str]] = None,
    max_tokens: int = 500,
    temperature: float = 0.7,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None
) -> Dict:
    """
    Create a task definition programmatically.

    Args:
        task_id: Unique task identifier
        prompt: The prompt to send to the model
        category: Task category (coding, reasoning, creative, general)
        expected_keywords: Keywords expected in response
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        min_length: Minimum response length
        max_length: Maximum response length

    Returns:
        Task dictionary
    """
    task = {
        'id': task_id,
        'category': category,
        'prompt': prompt,
        'max_tokens': max_tokens,
        'temperature': temperature,
    }

    if expected_keywords:
        task['expected_keywords'] = expected_keywords

    if min_length is not None:
        task['min_length'] = min_length

    if max_length is not None:
        task['max_length'] = max_length

    return task


def get_default_tasks() -> List[Dict]:
    """
    Get a set of default benchmark tasks.

    Returns:
        List of default task definitions
    """
    return [
        # Coding tasks
        {
            'id': 'code_fibonacci',
            'category': 'coding',
            'prompt': '''Complete this Python function:

def fibonacci(n):
    """Return the nth fibonacci number."""
    # Your code here
''',
            'expected_keywords': ['return', 'if', 'fibonacci'],
            'min_length': 50,
            'max_tokens': 300,
            'temperature': 0.2
        },
        {
            'id': 'code_bug_fix',
            'category': 'coding',
            'prompt': '''Fix the bug in this code:

def sum_list(numbers):
    total = 0
    for i in range(len(numbers) + 1):
        total += numbers[i]
    return total
''',
            'expected_keywords': ['range', 'len'],
            'max_tokens': 300,
            'temperature': 0.1
        },
        {
            'id': 'code_explain',
            'category': 'coding',
            'prompt': '''Explain what this code does:

result = [x**2 for x in range(10) if x % 2 == 0]
''',
            'expected_keywords': ['list', 'square', 'even'],
            'min_length': 50,
            'max_tokens': 300,
            'temperature': 0.3
        },

        # Reasoning tasks
        {
            'id': 'logic_syllogism',
            'category': 'reasoning',
            'prompt': '''If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly?
Explain your reasoning step by step.''',
            'expected_keywords': ['cannot', 'conclude', 'logic'],
            'min_length': 100,
            'max_tokens': 400,
            'temperature': 0.3
        },
        {
            'id': 'math_word_problem',
            'category': 'reasoning',
            'prompt': '''A train travels 120 miles in 2 hours. If it maintains the same speed, how far will it travel in 5 hours?
Show your work.''',
            'expected_keywords': ['60', '300', 'speed'],
            'max_tokens': 300,
            'temperature': 0.1
        },

        # Creative tasks
        {
            'id': 'creative_story',
            'category': 'creative',
            'prompt': '''Write a short story (2-3 paragraphs) about a robot learning to paint.''',
            'min_length': 200,
            'max_tokens': 500,
            'temperature': 0.8
        },
    ]


def filter_tasks_by_category(tasks: List[Dict], categories: List[str]) -> List[Dict]:
    """
    Filter tasks by category.

    Args:
        tasks: List of tasks
        categories: Categories to include

    Returns:
        Filtered list of tasks
    """
    return [t for t in tasks if t.get('category', 'general') in categories]


def get_task_by_id(tasks: List[Dict], task_id: str) -> Optional[Dict]:
    """
    Get a specific task by ID.

    Args:
        tasks: List of tasks
        task_id: Task ID to find

    Returns:
        Task dict or None
    """
    for task in tasks:
        if task.get('id') == task_id:
            return task
    return None
