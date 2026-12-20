# SPDX-License-Identifier: GPL-2.0-only OR LicenseRef-PolyForm-Shield-1.0.0
"""Fixes for `/v1/responses` prompt construction and custom tools in `mlx_vlm.server`:

1. (`QUANTEEZE_RESPONSES_IN_PLACE`, default `on`) Keep mid-conversation `developer` / `system`
   messages in place (as `role='user'`) instead of letting `_normalize_instruction_messages` hoist
   them into `messages[0]`: clients such as Codex CLI inject `<image_resize_notice>`
   (`role='developer'`) right after `view_image` tool results. Moving them into the leading system
   block shifts every earlier token (and image) by ~50 tokens and invalidates the entire APC prompt
   cache on every image turn. Only leading `system` / `developer` messages stay untouched for stock
   `_normalize_instruction_messages`.
2. (`QUANTEEZE_RESPONSES_IN_PLACE`) Attach tool-call-only `assistant` turns (`function_call` /
   `shell_call` / `apply_patch_call` / `custom_tool_call`) onto the immediately preceding
   `assistant` message (`tool_calls`) instead of starting a new `assistant` turn: splitting them
   emits `<|im_end|>\\n<|im_start|>assistant` between commentary text and `<tool_call>`, teaching
   the model in-context to stop after status updates without emitting tool calls.
3. Custom tools (`type='custom'`, e.g. Codex's `exec`) and `additional_tools` input items (Codex
   Desktop code mode `functions` namespace): expose custom tools to the model as a single-string
   `input` function tool (including any Lark/grammar definition in the description), return model
   calls as `custom_tool_call` items, rewrite `custom_tool_call` / `custom_tool_call_output`
   history items back to function calls/outputs, and keep `compaction` validation and safe
   boundaries compatible with these items.

Leaves `/v1/chat/completions` and Anthropic Messages untouched.
"""
import importlib
import json
import sys
import uuid

from . import per_thread, variables

_INSTRUCTION_ROLES = ('system', 'developer')
_SERVER_MODULES = (
    'mlx_vlm.server',
    'mlx_vlm.server.responses_state',
    'mlx_vlm.server.openai',
    'mlx_vlm.server.compaction',
    'mlx_vlm.server.app',
)
INSTALLED = [False]
PARAMETER = 'input'
ITEM_TOOLS = per_thread.Field('item_tools')
DROPPED = set()
KINDS = set()


def _plain(tool):
    """Return `tool` as a plain dict (via `model_dump()` when available), or None."""
    if isinstance(tool, dict):
        return tool
    dump = getattr(tool, 'model_dump', None)
    return dump() if callable(dump) else None


def chat_tool(tool):
    """Convert a Responses `custom` tool into a single-string-parameter chat function tool, or None."""
    tool = _plain(tool)
    if not isinstance(tool, dict) or tool.get('type') != 'custom' or not tool.get('name'):
        return None
    description = tool.get('description') or ''
    fmt = tool.get('format') or {}
    if isinstance(fmt, dict) and fmt.get('type') == 'grammar' and fmt.get('definition'):
        description += (
            f'\n\nThe input is free text in this {fmt.get("syntax") or ""} grammar, given as the '
            f'`{PARAMETER}` parameter:\n{fmt["definition"]}'
        )
    else:
        description += f'\n\nThe input is free text, given as the `{PARAMETER}` parameter.'
    return {
        'type': 'function',
        'function': {
            'name': tool['name'],
            'description': description.strip(),
            'parameters': {
                'type': 'object',
                'properties': {PARAMETER: {'type': 'string', 'description': "the tool's input, as free text"}},
                'required': [PARAMETER],
            },
        },
    }


def response_item(call):
    """Convert a chat tool call for a custom tool into a Responses `custom_tool_call` item."""
    function = call.get('function', {})
    arguments = function.get('arguments') or ''
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
    except ValueError:
        parsed = arguments
    text = parsed.get(PARAMETER, '') if isinstance(parsed, dict) else parsed
    return {
        'id': f'ctc_{uuid.uuid4().hex}',
        'type': 'custom_tool_call',
        'call_id': call.get('id') or f'call_{uuid.uuid4().hex}',
        'name': function.get('name') or 'tool',
        'input': text if isinstance(text, str) else json.dumps(text, ensure_ascii=False),
        'status': 'completed',
    }


def item_tools(item):
    """Return tools carried by an `additional_tools` input item (flattening namespaces), or None."""
    item = _plain(item)
    if not isinstance(item, dict) or item.get('type') != 'additional_tools':
        return None
    out = []
    for tool in item.get('tools') or []:
        tool = _plain(tool)
        if isinstance(tool, dict) and tool.get('type') == 'namespace':
            out.extend(t for t in (_plain(t) for t in tool.get('tools') or []) if isinstance(t, dict))
        elif isinstance(tool, dict):
            out.append(tool)
    return out


def history_item(item):
    """Rewrite `custom_tool_call` / `custom_tool_call_output` history items as function call items."""
    if not isinstance(item, dict):
        return item
    kind = item.get('type')
    if kind == 'custom_tool_call':
        return {
            'type': 'function_call',
            'call_id': item.get('call_id') or item.get('id'),
            'name': item.get('name'),
            'arguments': json.dumps({PARAMETER: item.get('input', '')}, ensure_ascii=False),
        }
    if kind == 'custom_tool_call_output':
        return {**item, 'type': 'function_call_output'}
    return item


def _dropped(tool):
    """Log once per unsupported Responses tool type that is dropped before reaching the model."""
    plain = _plain(tool)
    kind = (plain or {}).get('type') if isinstance(plain, dict) else type(tool).__name__
    if kind in DROPPED:
        return
    DROPPED.add(kind)
    keys = sorted(plain) if isinstance(plain, dict) else []
    print(f'quanteeze: a Responses tool of type {kind!r} (keys {keys}) is given to the model as none',
          file=sys.stderr, flush=True)


def _kinds(tools):
    """Log once per distinct tool-kind distribution seen on `/v1/responses`."""
    kinds = {}
    for tool in tools or []:
        plain = _plain(tool)
        kind = plain.get('type') if isinstance(plain, dict) else type(tool).__name__
        kinds[kind] = kinds.get(kind, 0) + 1
    key = tuple(sorted(kinds.items(), key=lambda kv: str(kv[0])))
    if key not in KINDS:
        KINDS.add(key)
        print(f"quanteeze: a Responses request's tools: {dict(key) or 'none'}", file=sys.stderr, flush=True)


def _call_alone(message):
    """Whether `message` is an `assistant` dict containing tool calls without text or reasoning."""
    if not isinstance(message, dict) or message.get('role') != 'assistant' or not message.get('tool_calls'):
        return False
    content = message.get('content')
    if isinstance(content, list):
        content = ''.join(str(p.get('text', '')) for p in content if isinstance(p, dict))
    return not content and not message.get('reasoning_content') and not message.get('reasoning')


def in_place(messages):
    """Return `/v1/responses` chat messages in client order without mutating `messages` or its dicts.

    Mid-conversation `system` / `developer` messages become `role='user'` in place (empty ones are
    dropped); leading instructions stay untouched so stock `_normalize_instruction_messages` joins
    them at the front. Consecutive or post-commentary tool-call-only `assistant` turns merge onto the
    immediately preceding `assistant` message's `tool_calls`.
    """
    out = []
    began = False
    for message in messages:
        role = message.get('role') if isinstance(message, dict) else None
        if role in _INSTRUCTION_ROLES:
            if began:
                if not message.get('content'):
                    continue
                message = {**message, 'role': 'user'}
        else:
            began = True
        if _call_alone(message) and out and isinstance(out[-1], dict) and out[-1].get('role') == 'assistant':
            before = out[-1]
            merged = {**before, 'tool_calls': list(before.get('tool_calls') or ()) + list(message['tool_calls'])}
            if merged.get('content') is None:
                merged['content'] = ''
            out[-1] = merged
            continue
        out.append(message)
    return out


def _wrap_items_to_chat(resp_state):
    """Return a `_response_items_to_chat` wrapper bound to `resp_state` (idempotent)."""
    original = resp_state._response_items_to_chat
    if getattr(original, '_quanteeze_responses', False):
        return original

    def _response_items_to_chat(items):
        ITEM_TOOLS[0] = None
        messages, images = original(items)
        if variables.off('QUANTEEZE_RESPONSES_IN_PLACE'):
            return messages, images
        return in_place(messages), images

    _response_items_to_chat._quanteeze_responses = True
    _response_items_to_chat._quanteeze_original = original
    return _response_items_to_chat


def _wrap_tool_hooks(resp_state, targets):
    """Wrap Responses custom-tool, `additional_tools`, and compaction hooks idempotently."""
    to_chat = getattr(resp_state, '_response_tool_to_chat_tool', None)
    if to_chat is not None and not getattr(to_chat, '_quanteeze_custom_tools', False):
        def _response_tool_to_chat_tool(tool, _orig=to_chat):
            got = chat_tool(tool) or _orig(tool)
            if got is None:
                _dropped(tool)
            return got

        _response_tool_to_chat_tool._quanteeze_custom_tools = True
        resp_state._response_tool_to_chat_tool = _response_tool_to_chat_tool

    to_item = getattr(resp_state, '_tool_call_to_response_item', None)
    if to_item is not None and not getattr(to_item, '_quanteeze_custom_tools', False):
        def _tool_call_to_response_item(call, registry, _orig=to_item):
            if registry.get(call.get('function', {}).get('name')) == 'custom':
                return response_item(call)
            return _orig(call, registry)

        _tool_call_to_response_item._quanteeze_custom_tools = True
        resp_state._tool_call_to_response_item = _tool_call_to_response_item

    append = getattr(resp_state, '_append_response_item_to_prompt', None)
    if append is not None and not getattr(append, '_quanteeze_custom_tools', False):
        def _append_response_item_to_prompt(item, chat_messages, images, _orig=append):
            held = ITEM_TOOLS[0]
            if held is None or held[0] is not chat_messages:
                held = ITEM_TOOLS[0] = (chat_messages, [])
            carried = item_tools(item)
            if carried is not None:
                held[1].extend(carried)
                return None
            return _orig(history_item(item), chat_messages, images)

        _append_response_item_to_prompt._quanteeze_custom_tools = True
        resp_state._append_response_item_to_prompt = _append_response_item_to_prompt

    registry = getattr(resp_state, '_response_tool_registry', None)
    if registry is not None:
        if getattr(registry, '_quanteeze_custom_tools', False):
            wrapped_registry = registry
            orig_registry = getattr(registry, '_quanteeze_original', None)
        else:
            orig_registry = registry

            def _response_tool_registry(tools, _orig=orig_registry):
                held, ITEM_TOOLS[0] = ITEM_TOOLS[0], None
                merged = list(tools or []) + list(held[1] if held is not None else [])
                _kinds(merged)
                return _orig(merged)

            _response_tool_registry._quanteeze_custom_tools = True
            _response_tool_registry._quanteeze_original = orig_registry
            wrapped_registry = _response_tool_registry
            resp_state._response_tool_registry = wrapped_registry

        for mod in targets:
            cur = getattr(mod, '_response_tool_registry', None)
            if cur is not None and (cur is orig_registry or getattr(cur, '_quanteeze_custom_tools', False)):
                mod._response_tool_registry = wrapped_registry

    for mod in targets:
        validate = getattr(mod, 'validate_items', None)
        boundaries = getattr(mod, 'safe_boundaries', None)
        if validate is None or boundaries is None:
            continue
        if not getattr(validate, '_quanteeze_custom_tools', False):
            def _validate_items(items, _orig=validate):
                carried = []
                filtered = []
                for item in items:
                    tools = item_tools(item)
                    if tools is not None:
                        carried.extend(tools)
                    else:
                        filtered.append(history_item(item))
                ITEM_TOOLS[0] = (items, carried)
                return _orig(filtered)

            _validate_items._quanteeze_custom_tools = True
            mod.validate_items = _validate_items
        if not getattr(boundaries, '_quanteeze_custom_tools', False):
            def _safe_boundaries(items, *args, _orig=boundaries, **kwargs):
                return _orig([history_item(item) for item in items], *args, **kwargs)

            _safe_boundaries._quanteeze_custom_tools = True
            mod.safe_boundaries = _safe_boundaries


def _patch_targets(resp_state, modules):
    targets = [resp_state]
    if modules is not None:
        targets.extend(modules)
    else:
        for name in _SERVER_MODULES:
            try:
                targets.append(importlib.import_module(name))
            except ImportError:
                continue
        for name, mod in list(sys.modules.items()):
            if (name == 'mlx_vlm.server' or name.startswith('mlx_vlm.server.')) and mod is not None:
                targets.append(mod)
    seen, unique = set(), []
    for mod in targets:
        if mod is not None and id(mod) not in seen:
            seen.add(id(mod))
            unique.append(mod)
    return unique


def install(resp_state=None, modules=None):
    """Wrap `/v1/responses` item, tool, and compaction helpers in server modules (idempotent)."""
    default_mode = resp_state is None and modules is None
    if default_mode and INSTALLED[0]:
        return True
    if resp_state is None:
        resp_state = importlib.import_module('mlx_vlm.server.responses_state')

    targets = _patch_targets(resp_state, modules)
    wrapped = _wrap_items_to_chat(resp_state)
    original = getattr(wrapped, '_quanteeze_original', None)
    for mod in targets:
        cur = getattr(mod, '_response_items_to_chat', None)
        if cur is not None and (cur is original or getattr(cur, '_quanteeze_responses', False)):
            mod._response_items_to_chat = wrapped

    _wrap_tool_hooks(resp_state, targets)

    if default_mode:
        INSTALLED[0] = True
    return True
