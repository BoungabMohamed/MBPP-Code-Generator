from app.prompting import SYSTEM_PROMPT, build_messages, extract_code, has_code_block

# The training prompt, copied verbatim from the Part A notebook (`build_messages`) for an N-shown = 1 example.
TRAINING_USER_PROMPT = (
    "Write a function to find the largest number in a list.\n\n"
    "Your function must satisfy this example test:\nassert largest([3, 9, 2]) == 9\n\n"
    "Reply with ONE self-contained Python code block (```python ... ```) that contains the function "
    "and any imports it needs. No explanations, no example usage, no test code."
)


def test_prompt_matches_training_format_exactly():
    messages = build_messages("  Write a function to find the largest number in a list. ", "assert largest([3, 9, 2]) == 9")
    assert messages == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": TRAINING_USER_PROMPT},
    ]


def test_prompt_without_example_test_omits_that_section():
    user = build_messages("Do something useful here.", None)[1]["content"]
    assert "example test" not in user and user.startswith("Do something useful here.\n\nReply with ONE")


def test_extract_code_variants():
    assert extract_code("Sure!\n```python\ndef f():\n    return 1\n```\nBye") == "def f():\n    return 1"
    assert extract_code("```python\ndef f():\n    return 1\n") == "def f():\n    return 1"  # truncated answer
    assert extract_code("def f():\n    return 1") == "def f():\n    return 1"                # no fence
    assert extract_code("```py\nx = 1\n```\n```python\ny = 2\n```") == "x = 1"              # first block only
    assert extract_code("") == ""


def test_has_code_block():
    assert has_code_block("```python\nx\n```") and not has_code_block("x = 1")
