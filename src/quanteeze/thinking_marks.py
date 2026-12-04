# SPDX-License-Identifier: GPL-2.0-only OR LicenseRef-PolyForm-Shield-1.0.0
"""A checkpoint's own marks around a thinking block, where its `tokenizer_config.json` declares them.

mlx-vlm splits a reply's thinking from its answer at `MLX_VLM_THINKING_START_TOKEN` and `_END_TOKEN` (read at each
request), or at the marks it knows (`<think>`, ...).  A checkpoint may declare its own in `tokenizer_config.json`'s
`response_template`: `fields.reasoning_content.open` and `.close` (Amazon Ergo's `<ctrl1>` and `<ctrl2>`, special
tokens a decoded reply drops, so its thinking and its answer ran together).

use(path), as the server loads a checkpoint: those marks set in the environment where neither variable is set; the
model let go (per_load), the ones set here taken out again, so that the next model's are its own.  A mark set by hand
(the environment, mlx-vlm's `--thinking-start-token`) is left as it is."""
import json
import os
import sys
from pathlib import Path

from . import per_load

VARIABLES = ('MLX_VLM_THINKING_START_TOKEN', 'MLX_VLM_THINKING_END_TOKEN')
_SET = []                       # the variables use() set, taken out as the model is let go


def declared(path):
    """(open, close) of a thinking block as the checkpoint at `path` declares them, or None."""
    try:
        config = json.loads((Path(path) / 'tokenizer_config.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    template = config.get('response_template') if isinstance(config, dict) else None
    fields = template.get('fields') if isinstance(template, dict) else None
    reasoning = fields.get('reasoning_content') if isinstance(fields, dict) else None
    if not isinstance(reasoning, dict):
        return None
    marks = reasoning.get('open'), reasoning.get('close')
    return marks if all(isinstance(m, str) and m for m in marks) else None


def use(path, environ=None):
    """The marks the checkpoint at `path` declares set in `environ` (os.environ) where neither of VARIABLES is set:
    the marks set, or None."""
    environ = os.environ if environ is None else environ
    marks = declared(path) if path else None
    if marks is None or any(environ.get(v) for v in VARIABLES):
        return None
    for name, mark in zip(VARIABLES, marks):
        environ[name] = mark
        _SET.append((environ, name))
    print(f'quanteeze: a thinking block is {marks[0]} ... {marks[1]}, as the checkpoint\'s tokenizer_config.json '
          f'declares ({VARIABLES[0]}, {VARIABLES[1]})', file=sys.stderr, flush=True)
    return marks


@per_load.on_let_go
def let_go():
    """The model let go: the marks use() set taken out."""
    while _SET:
        environ, name = _SET.pop()
        environ.pop(name, None)
