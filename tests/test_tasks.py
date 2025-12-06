"""Tests for the tasks module."""

import pytest
import tempfile
import os
from pathlib import Path

from benchmarker.tasks import (
    load_tasks,
    load_task_file,
    validate_task,
    create_task,
    get_default_tasks,
    filter_tasks_by_category,
    get_task_by_id,
)


class TestValidateTask:
    """Tests for task validation."""

    def test_valid_task(self):
        """Valid task should pass validation."""
        task = {
            'id': 'test_task',
            'prompt': 'Test prompt',
            'category': 'coding',
        }
        result = validate_task(task)
        assert result is not None
        assert result['id'] == 'test_task'
        assert result['prompt'] == 'Test prompt'
        assert result['category'] == 'coding'

    def test_missing_id(self):
        """Task without id should fail validation."""
        task = {'prompt': 'Test prompt'}
        assert validate_task(task) is None

    def test_missing_prompt(self):
        """Task without prompt should fail validation."""
        task = {'id': 'test_task'}
        assert validate_task(task) is None

    def test_default_values(self):
        """Task should get default values."""
        task = {'id': 'test', 'prompt': 'Test'}
        result = validate_task(task)

        assert result['category'] == 'general'
        assert result['max_tokens'] == 500
        assert result['temperature'] == 0.7

    def test_optional_fields(self):
        """Optional fields should be preserved."""
        task = {
            'id': 'test',
            'prompt': 'Test',
            'expected_keywords': ['keyword1', 'keyword2'],
            'min_length': 100,
            'max_length': 500,
            'description': 'A test task',
        }
        result = validate_task(task)

        assert result['expected_keywords'] == ['keyword1', 'keyword2']
        assert result['min_length'] == 100
        assert result['max_length'] == 500
        assert result['description'] == 'A test task'


class TestCreateTask:
    """Tests for programmatic task creation."""

    def test_basic_task(self):
        """Create a basic task."""
        task = create_task('test_id', 'Test prompt')

        assert task['id'] == 'test_id'
        assert task['prompt'] == 'Test prompt'
        assert task['category'] == 'general'
        assert task['max_tokens'] == 500
        assert task['temperature'] == 0.7

    def test_full_task(self):
        """Create a task with all options."""
        task = create_task(
            task_id='full_task',
            prompt='Full prompt',
            category='coding',
            expected_keywords=['key1', 'key2'],
            max_tokens=300,
            temperature=0.2,
            min_length=50,
            max_length=200,
        )

        assert task['id'] == 'full_task'
        assert task['category'] == 'coding'
        assert task['expected_keywords'] == ['key1', 'key2']
        assert task['max_tokens'] == 300
        assert task['temperature'] == 0.2
        assert task['min_length'] == 50
        assert task['max_length'] == 200


class TestGetDefaultTasks:
    """Tests for default tasks."""

    def test_default_tasks_exist(self):
        """Default tasks should exist and be valid."""
        tasks = get_default_tasks()

        assert len(tasks) > 0

        for task in tasks:
            assert 'id' in task
            assert 'prompt' in task
            assert 'category' in task

    def test_default_tasks_categories(self):
        """Default tasks should cover multiple categories."""
        tasks = get_default_tasks()
        categories = set(t['category'] for t in tasks)

        assert 'coding' in categories
        assert 'reasoning' in categories
        assert 'creative' in categories


class TestFilterTasks:
    """Tests for task filtering."""

    def test_filter_by_single_category(self):
        """Filter tasks by single category."""
        tasks = [
            {'id': '1', 'category': 'coding'},
            {'id': '2', 'category': 'reasoning'},
            {'id': '3', 'category': 'coding'},
        ]

        filtered = filter_tasks_by_category(tasks, ['coding'])

        assert len(filtered) == 2
        assert all(t['category'] == 'coding' for t in filtered)

    def test_filter_by_multiple_categories(self):
        """Filter tasks by multiple categories."""
        tasks = [
            {'id': '1', 'category': 'coding'},
            {'id': '2', 'category': 'reasoning'},
            {'id': '3', 'category': 'creative'},
        ]

        filtered = filter_tasks_by_category(tasks, ['coding', 'reasoning'])

        assert len(filtered) == 2

    def test_filter_no_match(self):
        """Filter with no matching category returns empty."""
        tasks = [
            {'id': '1', 'category': 'coding'},
        ]

        filtered = filter_tasks_by_category(tasks, ['unknown'])

        assert len(filtered) == 0


class TestGetTaskById:
    """Tests for getting task by ID."""

    def test_find_existing_task(self):
        """Find an existing task by ID."""
        tasks = [
            {'id': 'task1', 'prompt': 'Prompt 1'},
            {'id': 'task2', 'prompt': 'Prompt 2'},
        ]

        task = get_task_by_id(tasks, 'task1')

        assert task is not None
        assert task['id'] == 'task1'
        assert task['prompt'] == 'Prompt 1'

    def test_task_not_found(self):
        """Return None for non-existent task."""
        tasks = [{'id': 'task1', 'prompt': 'Prompt 1'}]

        task = get_task_by_id(tasks, 'nonexistent')

        assert task is None


class TestLoadTaskFile:
    """Tests for loading task files."""

    def test_load_yaml_list(self):
        """Load YAML file with list format."""
        yaml_content = '''
- id: task1
  prompt: Prompt 1
  category: coding
- id: task2
  prompt: Prompt 2
  category: reasoning
'''
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            tasks = load_task_file(temp_path)
            assert len(tasks) == 2
            assert tasks[0]['id'] == 'task1'
            assert tasks[1]['id'] == 'task2'
        finally:
            os.unlink(temp_path)

    def test_load_yaml_dict(self):
        """Load YAML file with dict format."""
        yaml_content = '''
tasks:
  - id: task1
    prompt: Prompt 1
'''
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            tasks = load_task_file(temp_path)
            assert len(tasks) == 1
            assert tasks[0]['id'] == 'task1'
        finally:
            os.unlink(temp_path)

    def test_load_empty_file(self):
        """Load empty YAML file returns empty list."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write('')
            temp_path = f.name

        try:
            tasks = load_task_file(temp_path)
            assert tasks == []
        finally:
            os.unlink(temp_path)


class TestLoadTasks:
    """Tests for loading tasks from directory."""

    def test_load_from_directory(self):
        """Load tasks from a directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test YAML files
            yaml1 = Path(tmpdir) / 'test1.yaml'
            yaml1.write_text('''
- id: task1
  prompt: Prompt 1
''')
            yaml2 = Path(tmpdir) / 'test2.yaml'
            yaml2.write_text('''
- id: task2
  prompt: Prompt 2
''')

            tasks = load_tasks(tmpdir)

            assert len(tasks) == 2

    def test_load_nonexistent_directory(self):
        """Loading from nonexistent directory raises error."""
        with pytest.raises(FileNotFoundError):
            load_tasks('/nonexistent/path')

    def test_load_with_yml_extension(self):
        """Load tasks from .yml files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_file = Path(tmpdir) / 'test.yml'
            yaml_file.write_text('''
- id: yml_task
  prompt: YML prompt
''')

            tasks = load_tasks(tmpdir)

            assert len(tasks) == 1
            assert tasks[0]['id'] == 'yml_task'

    def test_load_from_custom_subdirectory(self):
        """Load tasks from custom subdirectory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_dir = Path(tmpdir) / 'custom'
            custom_dir.mkdir()

            yaml_file = custom_dir / 'custom_task.yaml'
            yaml_file.write_text('''
- id: custom_task
  prompt: Custom prompt
''')

            tasks = load_tasks(tmpdir)

            assert any(t['id'] == 'custom_task' for t in tasks)

    def test_load_single_task_dict(self):
        """Load single task defined as dict (not list)."""
        yaml_content = '''
id: single_task
prompt: Single prompt
category: general
'''
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            tasks = load_task_file(temp_path)
            assert len(tasks) == 1
            assert tasks[0]['id'] == 'single_task'
        finally:
            os.unlink(temp_path)

    def test_load_invalid_task_skipped(self):
        """Invalid tasks (missing required fields) are skipped."""
        yaml_content = '''
- id: valid_task
  prompt: Valid prompt
- id: invalid_task
  # Missing prompt - should be skipped
- prompt: No id
  # Missing id - should be skipped
'''
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            tasks = load_task_file(temp_path)
            # Only valid_task should be loaded
            assert len(tasks) == 1
            assert tasks[0]['id'] == 'valid_task'
        finally:
            os.unlink(temp_path)


class TestTaskValidationEdgeCases:
    """Additional edge cases for task validation."""

    def test_validate_with_description(self):
        """Task with description should preserve it."""
        task = {
            'id': 'test',
            'prompt': 'Test',
            'description': 'A detailed description',
        }
        result = validate_task(task)

        assert result['description'] == 'A detailed description'

    def test_validate_type_conversion(self):
        """Values should be converted to correct types."""
        task = {
            'id': 123,  # Should become string
            'prompt': 'Test',
            'max_tokens': '200',  # Should become int
            'temperature': '0.5',  # Should become float
            'min_length': '50',
            'max_length': '500',
        }
        result = validate_task(task)

        assert result['id'] == '123'
        assert result['max_tokens'] == 200
        assert result['temperature'] == 0.5
        assert result['min_length'] == 50
        assert result['max_length'] == 500

    def test_create_task_without_optional(self):
        """Create task without optional parameters."""
        task = create_task('test_id', 'Test prompt')

        assert 'expected_keywords' not in task
        assert 'min_length' not in task
        assert 'max_length' not in task

    def test_filter_empty_list(self):
        """Filter empty task list."""
        filtered = filter_tasks_by_category([], ['coding'])
        assert filtered == []

    def test_get_task_by_id_empty_list(self):
        """Get task from empty list."""
        task = get_task_by_id([], 'test')
        assert task is None
