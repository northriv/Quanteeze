# SPDX-License-Identifier: GPL-2.0-only OR LicenseRef-PolyForm-Shield-1.0.0
"""Tests for `quanteeze.responses` (`/v1/responses` prefix stability and tool-call grouping)."""
import copy
import json

import jinja2

from quanteeze import control, responses, variables

QWEN_TEMPLATE = """\
{%- macro render_content(content) -%}
    {%- if content is string -%}{{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item.type == 'image' or 'image' in item -%}{{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif 'text' in item -%}{{- item.text -}}{%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}
{%- if tools -%}
    {{- '<|im_start|>system\\n# Tools\\n' -}}
    {%- for tool in tools -%}{{- '\\n' ~ (tool | tojson) -}}{%- endfor -%}
    {%- if messages and messages[0].role == 'system' -%}{{- '\\n\\n' ~ render_content(messages[0].content)|trim -}}{%- endif -%}
    {{- '<|im_end|>\\n' -}}
{%- elif messages and messages[0].role == 'system' -%}
    {{- '<|im_start|>system\\n' ~ render_content(messages[0].content)|trim ~ '<|im_end|>\\n' -}}
{%- endif -%}
{%- for message in messages -%}
    {%- set content = render_content(message.content)|trim -%}
    {%- if message.role == 'system' -%}
        {%- if not loop.first -%}{{- raise_exception('System message must be at the beginning.') -}}{%- endif -%}
    {%- elif message.role == 'user' -%}
        {{- '<|im_start|>user\\n' ~ content ~ '<|im_end|>\\n' -}}
    {%- elif message.role == 'assistant' -%}
        {%- set rc = (message.reasoning_content or '')|trim if message.reasoning_content is string else '' -%}
        {{- '<|im_start|>assistant\\n<think>\\n' ~ rc ~ '\\n</think>\\n\\n' ~ content -}}
        {%- if message.tool_calls -%}
            {%- for tc in message.tool_calls -%}
                {%- set fn = tc.function if tc.function is defined else tc -%}
                {{- ('\\n\\n' if loop.first and content else '\\n' if not loop.first else '') -}}
                {{- '<tool_call>\\n<function=' ~ fn.name ~ '>\\n' -}}
                {%- if fn.arguments -%}
                    {%- for k, v in fn.arguments|items -%}
                        {{- '<parameter=' ~ k ~ '>\\n' ~ (v if v is string else (v | tojson)) ~ '\\n</parameter>\\n' -}}
                    {%- endfor -%}
                {%- endif -%}
                {{- '</function>\\n</tool_call>' -}}
            {%- endfor -%}
        {%- endif -%}
        {{- '<|im_end|>\\n' -}}
    {%- elif message.role == 'tool' -%}
        {%- if loop.previtem and loop.previtem.role != 'tool' -%}{{- '<|im_start|>user' -}}{%- endif -%}
        {{- '\\n<tool_response>\\n' ~ content ~ '\\n</tool_response>' -}}
        {%- if loop.last or loop.nextitem.role != 'tool' -%}{{- '<|im_end|>\\n' -}}{%- endif -%}
    {%- else -%}
        {{- raise_exception('Unexpected message role: ' ~ message.role) -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>\\n' -}}{%- endif -%}"""


def _render_qwen(messages, tools=None, add_generation_prompt=True):
    env = jinja2.Environment(autoescape=False)
    env.filters['tojson'] = lambda v: json.dumps(v, ensure_ascii=False, sort_keys=True)
    env.filters['items'] = lambda d: list(d.items()) if isinstance(d, dict) else []

    def raise_exception(msg):
        raise ValueError(msg)

    env.globals['raise_exception'] = raise_exception
    return env.from_string(QWEN_TEMPLATE).render(
        messages=messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
    )


def _call(name, call_id):
    return {
        'role': 'assistant',
        'content': None,
        'tool_calls': [{'id': call_id, 'type': 'function', 'function': {'name': name, 'arguments': {}}}],
    }


def test_in_place_keeps_mid_conversation_developer_without_mutating_inputs():
    messages = [
        {'role': 'developer', 'content': 'Base context.'},
        {'role': 'system', 'content': 'System rule.'},
        {'role': 'user', 'content': 'Inspect the repository.'},
        _call('view_image', 'c1'),
        {'role': 'tool', 'tool_call_id': 'c1', 'content': '[Image output attached in the next message]'},
        {'role': 'user', 'content': [{'type': 'image'}]},
        {'role': 'developer', 'content': '<image_resize_notice>Resized image 1.</image_resize_notice>'},
        {'role': 'developer', 'content': ''},
        {'role': 'system', 'content': 'Mid-turn note.'},
    ]
    snapshot = copy.deepcopy(messages)

    out = responses.in_place(messages)

    assert messages == snapshot
    assert [m['role'] for m in out] == ['developer', 'system', 'user', 'assistant', 'tool', 'user', 'user', 'user']
    assert out[0]['content'] == 'Base context.'
    assert out[1]['content'] == 'System rule.'
    assert out[-2] == {'role': 'user', 'content': '<image_resize_notice>Resized image 1.</image_resize_notice>'}
    assert out[-1] == {'role': 'user', 'content': 'Mid-turn note.'}


def test_in_place_merges_commentary_or_reasoned_assistant_calls_and_respects_boundaries():
    # Preceding commentary + reasoning merge with subsequent call-only turns cleanly.
    assistant_with_commentary = {'role': 'assistant', 'content': 'Reading files.', 'reasoning_content': 'need context'}
    messages = [
        {'role': 'user', 'content': 'Fix it.'},
        assistant_with_commentary,
        _call('read', 'c1'),
        _call('grep', 'c2'),
        {'role': 'tool', 'tool_call_id': 'c1', 'content': 'x'},
        _call('write', 'c3'),
    ]
    snapshot = copy.deepcopy(messages)
    out = responses.in_place(messages)

    assert messages == snapshot
    assert [m['role'] for m in out] == ['user', 'assistant', 'tool', 'assistant']
    assert out[1]['content'] == 'Reading files.'
    assert out[1]['reasoning_content'] == 'need context'
    assert [tc['id'] for tc in out[1]['tool_calls']] == ['c1', 'c2']
    assert [tc['id'] for tc in out[3]['tool_calls']] == ['c3']

    # Consecutive call-only turns without commentary merge and normalize None content to ''.
    no_commentary = [_call('a', 'c1'), _call('b', 'c2')]
    merged = responses.in_place(no_commentary)
    assert len(merged) == 1
    assert merged[0]['content'] == ''
    assert [tc['id'] for tc in merged[0]['tool_calls']] == ['c1', 'c2']

    # Call messages that carry their own text or reasoning are not merged into the previous assistant turn.
    own_text = {**_call('a', 'c1'), 'content': 'and now'}
    own_reasoning = {**_call('b', 'c2'), 'reasoning': 'because'}
    separate = [
        {'role': 'user', 'content': 'q'},
        {'role': 'assistant', 'content': 'x'},
        own_text,
        own_reasoning,
    ]
    assert responses.in_place(separate) == separate


def test_install_patches_all_server_modules_and_leaves_instruction_normalizer_stock(monkeypatch):
    from mlx_vlm.server import compaction, openai, request_normalization, responses_state

    assert 'QUANTEEZE_RESPONSES_IN_PLACE' in variables.SETTINGS
    assert variables.SETTINGS['QUANTEEZE_RESPONSES_IN_PLACE'].default == 'on'
    assert variables.SETTINGS['QUANTEEZE_RESPONSES_IN_PLACE'].when == 'request'
    assert control.CHOICES['QUANTEEZE_RESPONSES_IN_PLACE'] == ('on', 'off')

    assert responses.install() is True
    assert responses.install() is True

    wrapped = responses_state._response_items_to_chat
    assert getattr(wrapped, '_quanteeze_responses', False) is True
    assert openai._response_items_to_chat is wrapped
    assert compaction._response_items_to_chat is wrapped

    # Stock _normalize_instruction_messages is untouched so /v1/chat/completions behavior never changes.
    assert request_normalization._normalize_instruction_messages.__module__ == 'mlx_vlm.server.request_normalization'
    assert openai._normalize_instruction_messages is request_normalization._normalize_instruction_messages
    assert compaction._normalize_instruction_messages is request_normalization._normalize_instruction_messages

    # 1. Commentary + single call -> single assistant turn
    msgs, imgs = wrapped([
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Checking files next.'}]},
        {'type': 'function_call', 'call_id': 'c1', 'name': 'exec_command', 'arguments': '{"cmd":"ls"}'},
    ])
    assert imgs == []
    assert msgs == [{
        'role': 'assistant',
        'content': 'Checking files next.',
        'tool_calls': [{'type': 'function', 'id': 'c1', 'function': {'name': 'exec_command', 'arguments': {'cmd': 'ls'}}}],
    }]

    # 2. Commentary + parallel calls -> single assistant turn preserving call order
    msgs, _ = wrapped([
        {'type': 'reasoning', 'summary': [{'type': 'summary_text', 'text': 'plan'}]},
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Running two tools.'}]},
        {'type': 'function_call', 'call_id': 'c1', 'name': 'exec_command', 'arguments': '{"cmd":"pwd"}'},
        {'type': 'shell_call', 'call_id': 'c2', 'action': {'commands': ['date']}},
    ])
    assert len(msgs) == 1
    assert msgs[0]['role'] == 'assistant'
    assert msgs[0]['content'] == 'Running two tools.'
    assert [tc['id'] for tc in msgs[0]['tool_calls']] == ['c1', 'c2']
    assert msgs[0]['tool_calls'][1]['function']['name'] == 'shell'

    # 3. User message in between prevents merging an unrelated subsequent call
    items = [
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Done.'}]},
        {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'Next step.'}]},
        {'type': 'function_call', 'call_id': 'c3', 'name': 'exec_command', 'arguments': '{"cmd":"id"}'},
    ]
    msgs, _ = wrapped(items)
    assert [m['role'] for m in msgs] == ['assistant', 'user', 'assistant']
    assert 'tool_calls' not in msgs[0]
    assert [tc['id'] for tc in msgs[2]['tool_calls']] == ['c3']

    # 4. Per-request toggle QUANTEEZE_RESPONSES_IN_PLACE=off returns stock mlx-vlm output.
    dev_items = [
        {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'hi'}]},
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Looking.'}]},
        {'type': 'function_call', 'call_id': 'c1', 'name': 'ls', 'arguments': '{}'},
        {'type': 'message', 'role': 'developer', 'content': [{'type': 'input_text', 'text': 'a notice'}]},
    ]
    monkeypatch.setenv('QUANTEEZE_RESPONSES_IN_PLACE', 'off')
    assert wrapped(dev_items) == wrapped._quanteeze_original(dev_items)


def test_qwen_rendered_prompt_prefix_and_image_positions_stay_stable_across_turns():
    from mlx_vlm.server import openai, responses_state

    responses.install()
    tools = [{'type': 'function', 'function': {'name': 'view_image', 'parameters': {'type': 'object'}}}]
    instructions = 'System baseline prompt.'

    turn1_items = [
        {'type': 'message', 'role': 'developer', 'content': [{'type': 'input_text', 'text': 'Workspace context.'}]},
        {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'Render icon and check.'}]},
    ]
    turn2_items = turn1_items + [
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Opening first image.'}]},
        {'type': 'function_call', 'call_id': 'call_1', 'name': 'view_image', 'arguments': '{"path":"img1.png"}'},
        {'type': 'function_call_output', 'call_id': 'call_1', 'output': [{'type': 'input_image', 'image_url': 'data:image/png;base64,AAA'}]},
        {'type': 'message', 'role': 'developer', 'content': [{'type': 'input_text', 'text': '<image_resize_notice>Image 1 resized.</image_resize_notice>'}]},
    ]
    turn3_items = turn2_items + [
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Checking second image.'}]},
        {'type': 'function_call', 'call_id': 'call_2', 'name': 'view_image', 'arguments': '{"path":"img2.png"}'},
        {'type': 'function_call_output', 'call_id': 'call_2', 'output': [{'type': 'input_image', 'image_url': 'data:image/png;base64,BBB'}]},
        {'type': 'message', 'role': 'developer', 'content': [{'type': 'input_text', 'text': '<image_resize_notice>Image 2 resized.</image_resize_notice>'}]},
    ]

    prompts, image_counts = [], []
    for items in (turn1_items, turn2_items, turn3_items):
        msgs, imgs = responses_state._response_items_to_chat(items)
        openai._normalize_instruction_messages(msgs, instructions)
        prompts.append(_render_qwen(msgs, tools=tools))
        image_counts.append(len(imgs))

    assert image_counts == [0, 1, 2]
    p1, p2, p3 = prompts

    # Commentary and tool_call share one assistant turn with no <|im_end|> separator between them.
    assert 'Opening first image.\n\n<tool_call>\n<function=view_image>' in p2
    assert 'Opening first image.<|im_end|>' not in p2

    # Turn 1 text prefix up to generation prompt is preserved verbatim in Turn 2.
    p1_prefix = p1.removesuffix('<|im_start|>assistant\n<think>\n')
    assert p2.startswith(p1_prefix)

    # Turn 2 prefix (including Image 1 and Image 1 resize notice) is preserved verbatim in Turn 3.
    p2_prefix = p2.removesuffix('<|im_start|>assistant\n<think>\n')
    assert p3.startswith(p2_prefix)


_EXEC = {
    'type': 'custom',
    'name': 'exec',
    'description': 'Run JavaScript in the workspace.',
    'format': {'type': 'grammar', 'syntax': 'lark', 'definition': 'start: /.+/s'},
}
_FREE_CUSTOM = {
    'type': 'custom',
    'name': 'note',
    'description': 'Write a free-text note.',
}
_SHELL = {
    'type': 'function',
    'name': 'list_agents',
    'description': 'List agents.',
    'parameters': {'type': 'object'},
}


def test_custom_tools_reach_model_and_registry_is_patched_across_server_modules():
    from mlx_vlm.server import compaction, openai, responses_state

    assert responses.install() is True
    assert openai._response_tool_registry is responses_state._response_tool_registry
    assert compaction._response_tool_registry is responses_state._response_tool_registry

    tools, registry = responses_state._response_tool_registry([_EXEC, _FREE_CUSTOM, _SHELL])
    by_name = {t['function']['name']: t['function'] for t in tools}
    assert set(by_name) == {'exec', 'note', 'list_agents'}
    assert registry == {'exec': 'custom', 'note': 'custom', 'list_agents': 'function'}
    assert by_name['exec']['parameters']['properties'] == {
        'input': {'type': 'string', 'description': "the tool's input, as free text"}
    }
    assert by_name['exec']['parameters']['required'] == ['input']
    assert 'start: /.+/s' in by_name['exec']['description']
    assert 'The input is free text, given as the `input` parameter.' in by_name['note']['description']


def test_custom_tool_call_round_trip_and_commentary_merge():
    from mlx_vlm.server import responses_state

    responses.install()
    _, registry = responses_state._response_tool_registry([_EXEC])
    code = 'const r = await tools.exec_command({cmd: "pwd"});\nconsole.log(r.output);\n'
    call = {'id': 'call_1', 'function': {'name': 'exec', 'arguments': json.dumps({'input': code})}}
    item = responses_state._tool_call_to_response_item(call, registry)
    assert item['type'] == 'custom_tool_call'
    assert item['call_id'] == 'call_1'
    assert item['name'] == 'exec'
    assert item['input'] == code

    messages, images = responses_state._response_items_to_chat([
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Running exec.'}]},
        item,
        {'type': 'custom_tool_call_output', 'call_id': 'call_1', 'output': '/Users/x'},
    ])
    assert images == []
    assert [m['role'] for m in messages] == ['assistant', 'tool']
    assert messages[0]['content'] == 'Running exec.'
    function = messages[0]['tool_calls'][0]['function']
    assert function['name'] == 'exec'
    assert function['arguments'] in ({'input': code}, json.dumps({'input': code}))
    assert messages[1] == {'role': 'tool', 'tool_call_id': 'call_1', 'content': '/Users/x'}


def test_deepseek_v41_dsml_custom_tool_call_parses_as_custom_tool_call():
    from mlx_vlm.server import responses_state
    from quanteeze import dsml

    responses.install()
    tools, registry = responses_state._response_tool_registry([_EXEC])
    text = (
        'Checking.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="exec">\n'
        '<｜DSML｜ parameter name="input" string="true">console.log(1);\n</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n</｜DSML｜ calls>'
    )
    items, clean, *_ = responses_state._response_output_items_from_text(
        text, 'msg_1', dsml.parser_v41, tools, registry, None, None, 'rs_1'
    )
    calls = [i for i in items if i['type'] == 'custom_tool_call']
    assert len(calls) == 1
    assert calls[0]['name'] == 'exec'
    assert calls[0]['input'] == 'console.log(1);\n'
    assert 'DSML' not in clean


def test_additional_tools_populated_and_never_leaks_across_requests():
    from mlx_vlm.server import compaction, responses_state

    responses.install()
    additional = {
        'type': 'additional_tools',
        'role': 'developer',
        'tools': [{'type': 'namespace', 'name': 'functions', 'description': '', 'tools': [_EXEC, _SHELL]}],
    }
    user_item = {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'pwd'}]}

    messages, _ = responses_state._response_items_to_chat([additional, user_item])
    assert [m['role'] for m in messages] == ['user']
    tools, registry = responses_state._response_tool_registry(None)
    assert registry == {'exec': 'custom', 'list_agents': 'function'}
    assert len(tools) == 2

    # 1. A subsequent _response_tool_registry(None) without new items must not reuse consumed tools.
    assert responses_state._response_tool_registry(None) == ([], {})

    # 2. An empty items list after a populated render_prompt must clear ITEM_TOOLS and never leak.
    responses_state._response_items_to_chat([additional, user_item])
    responses_state._response_items_to_chat([])
    assert responses_state._response_tool_registry(None) == ([], {})

    # 3. Compaction validate_items on plain items must overwrite any leftover ITEM_TOOLS.
    responses_state._response_items_to_chat([additional, user_item])
    compaction.validate_items([user_item])
    assert compaction._response_tool_registry(None) == ([], {})


def test_compaction_validate_items_and_safe_boundaries_support_custom_tools():
    from mlx_vlm.server import compaction

    responses.install()
    items = [
        {
            'type': 'additional_tools',
            'role': 'developer',
            'tools': [{'type': 'namespace', 'name': 'functions', 'description': '', 'tools': [_EXEC]}],
        },
        {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'run'}]},
        {'type': 'custom_tool_call', 'call_id': 'c1', 'name': 'exec', 'input': 'console.log(1)'},
        {'type': 'custom_tool_call_output', 'call_id': 'c1', 'output': '1'},
        {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'next'}]},
    ]
    compaction.validate_items(items)
    tools, registry = compaction._response_tool_registry(None)
    assert len(tools) == 1 and registry == {'exec': 'custom'}

    boundaries = compaction.safe_boundaries(items)
    # Index 3 is between custom_tool_call (2) and custom_tool_call_output (3): must never split there.
    assert 3 not in boundaries
    # Index 4 is immediately after custom_tool_call_output (3) / start of next user turn.
    assert 4 in boundaries


def test_apc_images_salt_change_logged_to_stderr(capsys, monkeypatch):
    from quanteeze import apc_images

    monkeypatch.setattr(apc_images, 'SALTS', [None])
    apc_images._told(None, 0, {'audio': None}, '4bit')
    apc_images._told(None, 0, {'audio': None}, '4bit')
    assert 'salt changed' not in capsys.readouterr().err
    apc_images._told(None, 0, {'audio': None}, '2bit')
    err = capsys.readouterr().err
    assert "quanteeze: the prompt cache's salt changed: precision '4bit' -> '2bit'" in err
    assert 'tenant' not in err
