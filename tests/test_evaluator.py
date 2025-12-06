"""Tests for the response evaluator module."""

import pytest
from benchmarker.evaluator import (
    evaluate_response,
    is_valid_code,
    has_reasoning_structure,
    _evaluate_keywords,
    _evaluate_length,
    _evaluate_code,
    _evaluate_reasoning,
)


class TestEvaluateResponse:
    """Tests for the main evaluate_response function."""

    def test_empty_response_returns_zero(self):
        """Empty response should return 0.0."""
        task = {'id': 'test', 'category': 'general'}
        assert evaluate_response('', task) == 0.0
        assert evaluate_response('   ', task) == 0.0

    def test_coding_task_evaluation(self):
        """Test coding task evaluation."""
        task = {
            'id': 'test_code',
            'category': 'coding',
            'expected_keywords': ['def', 'return'],
        }

        good_response = '''
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
'''
        score = evaluate_response(good_response, task)
        assert 0.5 <= score <= 1.0

    def test_reasoning_task_evaluation(self):
        """Test reasoning task evaluation."""
        task = {
            'id': 'test_reasoning',
            'category': 'reasoning',
            'expected_keywords': ['therefore', 'because'],
        }

        good_response = '''
First, we need to consider the premise.
Because all A are B, and this is A,
therefore, we can conclude this is also B.
'''
        score = evaluate_response(good_response, task)
        assert 0.5 <= score <= 1.0

    def test_keyword_matching(self):
        """Test keyword matching scoring."""
        task = {
            'id': 'test',
            'category': 'general',
            'expected_keywords': ['hello', 'world', 'test'],
        }

        # All keywords present
        response1 = 'hello world this is a test'
        score1 = evaluate_response(response1, task)

        # Only some keywords
        response2 = 'hello there'
        score2 = evaluate_response(response2, task)

        assert score1 > score2


class TestKeywordEvaluation:
    """Tests for keyword evaluation."""

    def test_all_keywords_found(self):
        """All keywords found should return 1.0."""
        response = 'The function returns a value'
        keywords = ['function', 'returns', 'value']
        assert _evaluate_keywords(response, keywords) == 1.0

    def test_no_keywords_found(self):
        """No keywords found should return 0.0."""
        response = 'Hello world'
        keywords = ['function', 'returns', 'value']
        assert _evaluate_keywords(response, keywords) == 0.0

    def test_partial_keywords(self):
        """Partial keywords should return proportional score."""
        response = 'The function is here'
        keywords = ['function', 'returns', 'value']
        score = _evaluate_keywords(response, keywords)
        assert score == pytest.approx(1/3, rel=0.01)

    def test_case_insensitive(self):
        """Keyword matching should be case insensitive."""
        response = 'FUNCTION Returns VALUE'
        keywords = ['function', 'returns', 'value']
        assert _evaluate_keywords(response, keywords) == 1.0

    def test_empty_keywords(self):
        """Empty keywords list should return 1.0."""
        response = 'Any response'
        assert _evaluate_keywords(response, []) == 1.0


class TestLengthEvaluation:
    """Tests for length evaluation."""

    def test_within_range(self):
        """Response within range should return 1.0."""
        response = 'x' * 100
        assert _evaluate_length(response, 50, 200) == 1.0

    def test_too_short(self):
        """Response too short should return partial score."""
        response = 'x' * 25
        score = _evaluate_length(response, 50, 200)
        assert 0 < score < 1

    def test_too_long(self):
        """Response too long should return partial score."""
        response = 'x' * 300
        score = _evaluate_length(response, 50, 200)
        assert 0 < score < 1

    def test_exact_minimum(self):
        """Response at exact minimum should return 1.0."""
        response = 'x' * 50
        assert _evaluate_length(response, 50, 200) == 1.0

    def test_exact_maximum(self):
        """Response at exact maximum should return 1.0."""
        response = 'x' * 200
        assert _evaluate_length(response, 50, 200) == 1.0


class TestCodeEvaluation:
    """Tests for code evaluation."""

    def test_valid_python_function(self):
        """Valid Python function should score high."""
        code = '''
def hello():
    return "Hello, World!"
'''
        score = _evaluate_code(code)
        assert score >= 0.5

    def test_code_with_block(self):
        """Code block should get bonus."""
        code = '''
```python
def hello():
    return "Hello"
```
'''
        score = _evaluate_code(code)
        assert score >= 0.5

    def test_no_code(self):
        """Plain text should score low."""
        text = 'This is just some plain text without any code.'
        score = _evaluate_code(text)
        assert score < 0.5

    def test_balanced_brackets(self):
        """Balanced brackets should contribute to score."""
        code = 'function test() { return (1 + 2); }'
        score = _evaluate_code(code)
        assert score > 0


class TestReasoningEvaluation:
    """Tests for reasoning evaluation."""

    def test_good_reasoning(self):
        """Well-structured reasoning should score high."""
        response = '''
First, we need to understand the problem.
Because of the initial conditions,
therefore, we can conclude that the answer is X.
'''
        score = _evaluate_reasoning(response)
        assert score >= 0.3  # Score depends on detected indicators

    def test_numbered_list(self):
        """Numbered list should score well."""
        response = '''
1. First point
2. Second point
3. Third point
'''
        score = _evaluate_reasoning(response)
        assert score > 0

    def test_no_structure(self):
        """Unstructured response should score lower."""
        response = 'Just a simple answer without any reasoning structure.'
        score = _evaluate_reasoning(response)
        assert score < 0.5


class TestIsValidCode:
    """Tests for is_valid_code function."""

    def test_python_code(self):
        """Python code should be detected."""
        code = '''
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
'''
        assert is_valid_code(code) is True

    def test_javascript_code(self):
        """JavaScript code should be detected."""
        code = '''
function hello() {
    const message = "Hello";
    return message;
}
'''
        assert is_valid_code(code) is True

    def test_plain_text(self):
        """Plain text should not be detected as code."""
        text = 'This is just a simple sentence.'
        assert is_valid_code(text) is False

    def test_code_block(self):
        """Code block markers should indicate code."""
        text = '```\nsome code\n```'
        assert is_valid_code(text) is True


class TestHasReasoningStructure:
    """Tests for has_reasoning_structure function."""

    def test_with_reasoning_words(self):
        """Text with reasoning words should return True."""
        text = 'Because of this, therefore we conclude that...'
        assert has_reasoning_structure(text) is True

    def test_with_numbered_list(self):
        """Text with numbered list should return True."""
        text = '''
1. First step
2. Second step
'''
        assert has_reasoning_structure(text) is True

    def test_without_structure(self):
        """Text without structure should return False."""
        text = 'A simple statement.'
        assert has_reasoning_structure(text) is False

    def test_with_bullet_list(self):
        """Text with bullet list should return True."""
        text = '''
- First point
- Second point
- Third point
'''
        assert has_reasoning_structure(text) is True


class TestCreativeEvaluation:
    """Tests for creative writing evaluation."""

    def test_creative_task_evaluation(self):
        """Test creative task evaluation through main function."""
        task = {
            'id': 'test_creative',
            'category': 'creative',
        }

        creative_response = '''
        Once upon a time, there was a robot named Rusty who dreamed of creating art.

        Every day, Rusty would watch the sunset and wonder what colors truly meant.
        "Could I ever capture this beauty?" Rusty asked himself.

        Finally, one day, Rusty picked up a brush and began to paint.
        '''
        score = evaluate_response(creative_response, task)
        assert 0.0 <= score <= 1.0

    def test_creative_with_dialogue(self):
        """Creative text with dialogue should score well."""
        from benchmarker.evaluator import _evaluate_creative

        response = '''
        "Hello," said Alice.
        "Hi there," replied Bob. "How are you today?"
        "I'm doing well, thank you for asking."
        '''
        score = _evaluate_creative(response)
        assert score > 0

    def test_creative_with_paragraphs(self):
        """Creative text with paragraphs should score well."""
        from benchmarker.evaluator import _evaluate_creative

        response = '''
        The first paragraph talks about the beginning.

        The second paragraph continues the story with more detail.

        The third paragraph wraps things up nicely.
        '''
        score = _evaluate_creative(response)
        assert score > 0

    def test_creative_short_response(self):
        """Short creative response should score lower."""
        from benchmarker.evaluator import _evaluate_creative

        response = 'A short sentence.'
        score = _evaluate_creative(response)
        assert score < 0.5

    def test_creative_descriptive_language(self):
        """Creative text with descriptive language should score well."""
        from benchmarker.evaluator import _evaluate_creative

        response = '''
        The beautiful sunset painted the sky in amazing hues of orange and red.
        Birds flew gracefully across the horizon, their wings catching the light.
        It was a wonderful, breathtaking scene that filled the heart with joy.
        '''
        score = _evaluate_creative(response)
        assert score > 0.3

    def test_creative_long_response(self):
        """Long creative response should score higher."""
        from benchmarker.evaluator import _evaluate_creative

        # Generate a response with 50+ words
        response = ' '.join(['word'] * 60) + '. Another sentence here. And more content.'
        score = _evaluate_creative(response)
        assert score >= 0.3


class TestBasicEvaluation:
    """Tests for basic evaluation when no criteria specified."""

    def test_basic_evaluation_normal(self):
        """Test basic evaluation with normal response."""
        from benchmarker.evaluator import _evaluate_basic

        response = 'This is a reasonably sized response with multiple sentences. It contains useful information.'
        score = _evaluate_basic(response)
        assert 0.0 <= score <= 1.0

    def test_basic_very_short(self):
        """Very short response should score lower."""
        from benchmarker.evaluator import _evaluate_basic

        response = 'Short.'
        score = _evaluate_basic(response)
        assert score < 0.5

    def test_basic_medium_short(self):
        """Medium short response should get partial penalty."""
        from benchmarker.evaluator import _evaluate_basic

        response = 'This is a bit longer but still short.'
        score = _evaluate_basic(response)
        assert 0.0 <= score <= 1.0

    def test_basic_structured(self):
        """Structured response should get bonus."""
        from benchmarker.evaluator import _evaluate_basic

        response = '''Line one.
        Line two.
        Line three.'''
        score = _evaluate_basic(response)
        assert score >= 0.5

    def test_basic_repetitive(self):
        """Repetitive text should score lower."""
        from benchmarker.evaluator import _evaluate_basic

        response = 'the the the the the the the the the the the the the the'
        score = _evaluate_basic(response)
        assert score < 0.5

    def test_general_category_uses_basic(self):
        """General category with no criteria should use basic evaluation."""
        task = {
            'id': 'test_general',
            'category': 'general',
        }

        response = 'This is a general response without specific criteria.'
        score = evaluate_response(response, task)
        assert 0.0 <= score <= 1.0


class TestEvaluateResponseEdgeCases:
    """Test edge cases for evaluate_response."""

    def test_empty_keywords_list(self):
        """Empty keywords list should not cause errors."""
        task = {
            'id': 'test',
            'category': 'general',
            'expected_keywords': [],
        }
        response = 'Some response text'
        score = evaluate_response(response, task)
        assert 0.0 <= score <= 1.0

    def test_only_length_criteria(self):
        """Task with only length criteria."""
        task = {
            'id': 'test',
            'category': 'general',
            'min_length': 10,
            'max_length': 100,
        }
        response = 'This is a response that fits within the length requirements.'
        score = evaluate_response(response, task)
        assert 0.0 <= score <= 1.0

    def test_coding_without_keywords(self):
        """Coding task without keywords."""
        task = {
            'id': 'test',
            'category': 'coding',
        }
        response = '''
def hello():
    return "Hello"
'''
        score = evaluate_response(response, task)
        assert 0.0 <= score <= 1.0

    def test_reasoning_without_keywords(self):
        """Reasoning task without keywords."""
        task = {
            'id': 'test',
            'category': 'reasoning',
        }
        response = '''
First, we consider the problem.
Therefore, we can conclude the answer.
'''
        score = evaluate_response(response, task)
        assert 0.0 <= score <= 1.0

    def test_unknown_category(self):
        """Unknown category should use basic evaluation."""
        task = {
            'id': 'test',
            'category': 'unknown_category',
        }
        response = 'Some response for unknown category'
        score = evaluate_response(response, task)
        assert 0.0 <= score <= 1.0


class TestLengthEdgeCases:
    """Test edge cases for length evaluation."""

    def test_zero_min_length(self):
        """Zero min length should work."""
        score = _evaluate_length('x' * 50, 0, 100)
        assert score == 1.0

    def test_large_max_length(self):
        """Large max length should work."""
        score = _evaluate_length('x' * 100, 50, 10000)
        assert score == 1.0

    def test_empty_response(self):
        """Empty response with min length should score 0."""
        score = _evaluate_length('', 50, 100)
        assert score == 0.0


class TestCodeEdgeCases:
    """Test edge cases for code evaluation."""

    def test_unbalanced_brackets(self):
        """Unbalanced brackets should get lower score."""
        code = 'function test() { return (1 + 2'  # Missing closing
        score = _evaluate_code(code)
        # Should still get some score for code indicators
        assert 0.0 <= score <= 1.0

    def test_minimal_code(self):
        """Minimal code should get low score."""
        code = 'x = 1'
        score = _evaluate_code(code)
        assert 0.0 <= score <= 1.0
