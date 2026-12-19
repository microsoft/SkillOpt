"""Multimodal user content must reach the Responses API as input parts."""

from skillopt.model.azure_openai import _messages_to_responses_input


def test_image_parts_become_responses_input_parts():
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "What is the total?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }]

    items, _ = _messages_to_responses_input(messages)

    content = items[0]["content"]
    assert isinstance(content, list)
    assert content == [
        {"type": "input_text", "text": "What is the total?"},
        {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
    ]


def test_no_python_repr_of_the_parts_is_sent():
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Read the table."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}},
        ],
    }]

    items, _ = _messages_to_responses_input(messages)

    assert not isinstance(items[0]["content"], str)
    assert "'type': 'image_url'" not in repr(items)


def test_plain_string_user_content_is_unchanged():
    items, instructions = _messages_to_responses_input([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hello"},
    ])

    assert items == [{"role": "user", "content": "Hello"}]
    assert instructions == "Be brief."
