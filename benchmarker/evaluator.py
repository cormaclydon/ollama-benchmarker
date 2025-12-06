"""
Response Evaluator - Automated quality evaluation of LLM responses.

Evaluates responses based on keyword matching, length appropriateness,
code validity, and reasoning structure.
"""

import re
from typing import Dict, List, Optional


def evaluate_response(response: str, task: Dict) -> float:
    """
    Evaluate response quality (0.0 to 1.0).

    Evaluation criteria:
    - Keyword matching (does it mention expected terms?)
    - Length appropriateness (not too short/long)
    - Code validity (for coding tasks)
    - Reasoning structure (for logic tasks)

    Args:
        response: The model's response text
        task: Task definition with evaluation criteria

    Returns:
        Quality score between 0.0 and 1.0
    """
    if not response or not response.strip():
        return 0.0

    scores: List[float] = []

    # 1. Keyword matching
    if 'expected_keywords' in task and task['expected_keywords']:
        keyword_score = _evaluate_keywords(response, task['expected_keywords'])
        scores.append(keyword_score)

    # 2. Length check
    if 'min_length' in task or 'max_length' in task:
        length_score = _evaluate_length(
            response,
            task.get('min_length', 0),
            task.get('max_length', 10000)
        )
        scores.append(length_score)

    # 3. Code validity (for coding tasks)
    if task.get('category') == 'coding':
        code_score = _evaluate_code(response)
        scores.append(code_score)

    # 4. Structure check (for reasoning tasks)
    if task.get('category') == 'reasoning':
        reasoning_score = _evaluate_reasoning(response)
        scores.append(reasoning_score)

    # 5. Creative evaluation
    if task.get('category') == 'creative':
        creative_score = _evaluate_creative(response)
        scores.append(creative_score)

    # Calculate final score
    if not scores:
        # Default score based on basic response quality
        return _evaluate_basic(response)

    final_score = sum(scores) / len(scores)
    return round(final_score, 2)


def _evaluate_keywords(response: str, keywords: List[str]) -> float:
    """
    Evaluate keyword presence in response.

    Args:
        response: Response text
        keywords: List of expected keywords

    Returns:
        Score 0.0 to 1.0 based on keyword coverage
    """
    if not keywords:
        return 1.0

    response_lower = response.lower()
    found = sum(1 for kw in keywords if kw.lower() in response_lower)

    return found / len(keywords)


def _evaluate_length(response: str, min_len: int, max_len: int) -> float:
    """
    Evaluate response length appropriateness.

    Args:
        response: Response text
        min_len: Minimum acceptable length
        max_len: Maximum acceptable length

    Returns:
        Score 0.0 to 1.0 based on length appropriateness
    """
    length = len(response)

    if min_len <= length <= max_len:
        return 1.0

    if length < min_len:
        # Partial credit for shorter responses
        return max(0.0, length / min_len) if min_len > 0 else 0.0

    # Longer than max
    overage = length - max_len
    penalty = min(1.0, overage / max_len) if max_len > 0 else 1.0
    return max(0.0, 1.0 - penalty * 0.5)  # Max 50% penalty for being too long


def _evaluate_code(response: str) -> float:
    """
    Evaluate if response contains valid-looking code.

    Args:
        response: Response text

    Returns:
        Score 0.0 to 1.0 based on code quality indicators
    """
    score = 0.0

    # Code block indicators
    code_indicators = [
        ('def ', 0.15),
        ('function ', 0.15),
        ('class ', 0.15),
        ('import ', 0.1),
        ('from ', 0.05),
        ('return ', 0.1),
        ('const ', 0.1),
        ('let ', 0.1),
        ('var ', 0.1),
        ('if ', 0.05),
        ('for ', 0.05),
        ('while ', 0.05),
    ]

    for indicator, weight in code_indicators:
        if indicator in response:
            score += weight

    # Bonus for code blocks
    if '```' in response:
        score += 0.2

    # Check for balanced brackets/parens (simple check)
    if response.count('(') == response.count(')'):
        score += 0.1
    if response.count('{') == response.count('}'):
        score += 0.1
    if response.count('[') == response.count(']'):
        score += 0.1

    return min(1.0, score)


def _evaluate_reasoning(response: str) -> float:
    """
    Evaluate if response has logical reasoning structure.

    Args:
        response: Response text

    Returns:
        Score 0.0 to 1.0 based on reasoning quality
    """
    score = 0.0
    response_lower = response.lower()

    # Reasoning connectors
    reasoning_words = [
        'therefore', 'because', 'since', 'thus', 'hence',
        'consequently', 'as a result', 'this means',
        'we can conclude', 'it follows that'
    ]

    # Structure indicators
    structure_words = [
        'first', 'second', 'third', 'finally', 'lastly',
        'step 1', 'step 2', 'step 3',
        'initially', 'then', 'next', 'afterward'
    ]

    # Count reasoning words
    reasoning_count = sum(1 for word in reasoning_words if word in response_lower)
    score += min(0.4, reasoning_count * 0.1)

    # Count structure words
    structure_count = sum(1 for word in structure_words if word in response_lower)
    score += min(0.3, structure_count * 0.1)

    # Check for numbered/bulleted lists
    if re.search(r'(^\d+\.|\n\d+\.)', response, re.MULTILINE):
        score += 0.15
    if re.search(r'(^-\s|\n-\s|^\*\s|\n\*\s)', response, re.MULTILINE):
        score += 0.15

    return min(1.0, score)


def _evaluate_creative(response: str) -> float:
    """
    Evaluate creative writing quality.

    Args:
        response: Response text

    Returns:
        Score 0.0 to 1.0 based on creative quality
    """
    score = 0.0

    # Length (creative responses should have substance)
    word_count = len(response.split())
    if word_count >= 50:
        score += 0.3
    elif word_count >= 20:
        score += 0.15

    # Sentence variety (check for different sentence endings)
    sentences = re.split(r'[.!?]+', response)
    if len(sentences) >= 3:
        score += 0.2

    # Paragraph structure
    paragraphs = response.split('\n\n')
    if len(paragraphs) >= 2:
        score += 0.2

    # Dialogue (for stories)
    if '"' in response or "'" in response:
        score += 0.15

    # Descriptive language (adjectives, adverbs patterns)
    descriptive_patterns = [
        r'\b(beautiful|amazing|wonderful|terrible|dark|bright|soft|hard)\b',
        r'\bvery\s+\w+\b',
        r'\b\w+ly\b',  # adverbs
    ]
    for pattern in descriptive_patterns:
        if re.search(pattern, response, re.IGNORECASE):
            score += 0.05

    return min(1.0, score)


def _evaluate_basic(response: str) -> float:
    """
    Basic evaluation when no specific criteria are defined.

    Args:
        response: Response text

    Returns:
        Score 0.0 to 1.0 based on basic quality
    """
    score = 0.5  # Base score

    # Penalize very short responses
    if len(response) < 20:
        score -= 0.3
    elif len(response) < 50:
        score -= 0.1

    # Bonus for structured response
    if '\n' in response:
        score += 0.1

    # Check it's not just repeated text
    words = response.lower().split()
    if words:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.3:  # Too repetitive
            score -= 0.2

    return max(0.0, min(1.0, score))


def is_valid_code(text: str) -> bool:
    """
    Check if response looks like valid code.

    Args:
        text: Text to evaluate

    Returns:
        True if text appears to contain valid code
    """
    code_indicators = [
        'def ', 'function ', 'class ', 'import ', 'const ',
        'let ', 'var ', 'return ', '{', '}', '(', ')'
    ]

    indicator_count = sum(1 for ind in code_indicators if ind in text)
    has_code_block = '```' in text

    return indicator_count >= 3 or has_code_block


def has_reasoning_structure(text: str) -> bool:
    """
    Check if response has logical reasoning structure.

    Args:
        text: Text to evaluate

    Returns:
        True if text has reasoning structure
    """
    reasoning_indicators = [
        'therefore', 'because', 'since', 'thus', 'hence',
        'first', 'second', 'finally', 'step 1', 'step 2',
        'if', 'then', 'when', 'consequently'
    ]

    indicator_count = sum(
        1 for ind in reasoning_indicators
        if ind.lower() in text.lower()
    )

    has_structure = bool(re.search(r'(^\d+\.|\n\d+\.|\n-|\n\*)', text, re.MULTILINE))

    return indicator_count >= 2 or has_structure
