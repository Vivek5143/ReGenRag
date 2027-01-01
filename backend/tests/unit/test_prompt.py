"""Tests for the baseline RAG prompt template."""

from app.generation import prompt


def test_prompt_contains_question_and_context():
    text = prompt.build_baseline_prompt("What is this?", "[Source: Page 1]\nHello")

    assert "What is this?" in text
    assert "[Source: Page 1]" in text
    assert "Hello" in text


def test_prompt_grounds_answer_in_context_only():
    text = prompt.build_baseline_prompt("q", "ctx")

    assert "ONLY" in text
    assert "not available" in text.lower()
    assert "Do not invent" in text


def test_prompt_handles_empty_context():
    text = prompt.build_baseline_prompt("What is this?", "")

    assert "[no relevant content was retrieved for this question]" in text
    assert "What is this?" in text


def test_prompt_includes_markdown_formatting_rules():
    text = prompt.build_baseline_prompt("Summarize the topics.", "[Source: Page 1]\nDetails")

    assert "### headings" in text
    assert "bullet lists" in text
    assert "never put long descriptions or bullet lists inside table cells" in text
    assert "Do not emit HTML tags" in text
    assert "<br>" in text
    assert "[Source: Page N]" in text


def test_projects_intent_prefers_headings_and_bullets_over_tables():
    text = prompt.build_baseline_prompt(
        "List the projects.",
        "[Source: Page 1]\nProject Alpha",
        intent=prompt.QueryIntent.PROJECTS,
    )

    assert "own ### heading" in text
    assert "bullet points" in text
    assert "Avoid large multi-column tables" in text
    assert "[Source: Page N]" in text


def test_general_intent_matches_default_baseline_prompt():
    default_prompt = prompt.build_baseline_prompt("What is this?", "[Source: Page 1]\nHello")
    general_prompt = prompt.build_baseline_prompt(
        "What is this?",
        "[Source: Page 1]\nHello",
        intent=prompt.QueryIntent.GENERAL,
    )

    assert default_prompt == general_prompt
