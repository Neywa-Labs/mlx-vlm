"""Tool calling for agentic GRPO/PPO rollouts.

Tools are described to the model with OpenAI-style JSON schemas, the same
``tools=[{"type": "function", "function": {...}}]`` list a chat template
renders for inference. The functions that run them are plain Python callables,
supplied like reward functions. During a rollout the model writes a tool call,
the call runs, and its result is appended in the chat template's own tool
format before the model continues. Only the tokens the model sampled are
trained; tool results and template markup are masked out.
"""

import json
import logging
import uuid
from collections.abc import Callable, Mapping

logger = logging.getLogger(__name__)


def tool_schema(func: Callable) -> dict:
    """Build an OpenAI tool schema from a function's signature and docstring.

    The docstring follows the Google style that ``transformers`` reads: a
    description, then an ``Args:`` section with one line per parameter.
    """
    from transformers.utils import get_json_schema

    schema = get_json_schema(func)
    # OpenAI schemas have no return entry, and some templates render every key.
    schema["function"].pop("return", None)
    return schema


def _schema_name(schema) -> str:
    function = schema.get("function", schema) if isinstance(schema, Mapping) else None
    name = function.get("name") if isinstance(function, Mapping) else None
    if not isinstance(name, str) or not name:
        raise ValueError(
            'Each tool must be an OpenAI schema like {"type": "function", '
            '"function": {"name": ..., "parameters": {...}}}.'
        )
    return name


def normalize_tool_funcs(tool_funcs) -> dict[str, Callable]:
    """Map tool names to callables from a list of functions or a name mapping."""
    if isinstance(tool_funcs, Mapping):
        items = list(tool_funcs.items())
    elif callable(tool_funcs):
        items = [(getattr(tool_funcs, "__name__", None), tool_funcs)]
    else:
        items = [(getattr(func, "__name__", None), func) for func in tool_funcs]
    registry = {}
    for name, func in items:
        if not callable(func):
            raise ValueError("tool_funcs must contain callables.")
        if not isinstance(name, str) or not name or name == "<lambda>":
            raise ValueError(
                "Name each tool function: use a def, or pass {name: callable}."
            )
        if name in registry:
            raise ValueError(f"Duplicate tool function {name!r}.")
        registry[name] = func
    if not registry:
        raise ValueError("tool_funcs must contain at least one callable.")
    return registry


def resolve_tools(tools=None, tool_funcs=None):
    """Return ``(schemas, functions)`` with every schema backed by a function.

    Without ``tools`` the schemas are generated from the functions. Without
    ``tool_funcs`` the schemas are only shown to the model and nothing runs.
    """
    functions = None if tool_funcs is None else normalize_tool_funcs(tool_funcs)
    if tools is None:
        if functions is None:
            return None, None
        tools = []
        for name, func in functions.items():
            try:
                tools.append(tool_schema(func))
            except Exception as error:
                raise ValueError(
                    f"Could not build a tool schema for {name!r} from its "
                    "docstring. Give it a Google-style docstring with an Args: "
                    "section, or pass tools=[...] OpenAI schemas."
                ) from error
        # get_json_schema uses __name__; keep names from a {name: func} mapping.
        for schema, name in zip(tools, functions):
            schema["function"]["name"] = name
    if isinstance(tools, (str, bytes)) or not isinstance(tools, (list, tuple)):
        raise ValueError("tools must be a list of OpenAI tool schemas.")
    tools = [dict(schema) for schema in tools]
    names = [_schema_name(schema) for schema in tools]
    if len(set(names)) != len(names):
        raise ValueError("Tool schema names must be unique.")
    if functions is not None:
        missing = sorted(set(names) - set(functions))
        unused = sorted(set(functions) - set(names))
        if missing:
            raise ValueError(f"No tool function for tool schema(s): {missing}.")
        if unused:
            raise ValueError(
                f"Tool function(s) {unused} have no schema in tools, so the "
                "model would never see them."
            )
    return tools, functions


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple, int, float, bool)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def _common_prefix(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    index = 0
    while index < limit and a[index] == b[index]:
        index += 1
    return index


class ToolEnvironment:
    """Parse, run and format tool calls for one model's chat template.

    ``render(messages, add_generation_prompt, **kwargs)`` must apply the same
    chat template used to build training prompts.
    """

    def __init__(
        self,
        functions: Mapping[str, Callable],
        tools: list,
        parser,
        render: Callable,
        encode: Callable,
        *,
        chat_template_kwargs=None,
    ):
        self.functions = dict(functions)
        self.tools = tools
        self.parser = parser
        self.render = render
        self.encode = encode
        self.chat_template_kwargs = dict(chat_template_kwargs or {})

    @classmethod
    def from_processor(
        cls,
        processor,
        model_config,
        tool_funcs,
        tools=None,
        *,
        parser_name=None,
        chat_template_kwargs=None,
    ):
        """Build the environment the trainer uses, e.g. to inspect episodes.

        Pass the same ``tool_funcs``/``tools`` as the Trainer and the same
        ``chat_template_kwargs`` as ``dataset_config``.
        """
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.tools import _infer_tool_parser_from_processor, load_tool_module
        from mlx_vlm.trainer.vlm.cross_entropy.dataset import _config_mapping

        tools, functions = resolve_tools(tools, tool_funcs)
        if functions is None:
            raise ValueError("A tool environment needs tool_funcs to run.")
        model_config = _config_mapping(model_config)

        name = _infer_tool_parser_from_processor(processor, override=parser_name)
        if name is None:
            raise ValueError(
                "Could not tell this model's tool-call format from its chat "
                "template. Set tool_parser to one of mlx_vlm.tools.SPECS, "
                "for example tool_parser='json_tools'."
            )
        tokenizer = getattr(processor, "tokenizer", processor)

        def render(messages, add_generation_prompt, **kwargs):
            return apply_chat_template(
                processor,
                model_config,
                messages,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            )

        return cls(
            functions,
            tools,
            load_tool_module(name),
            render,
            lambda text: tokenizer.encode(text, add_special_tokens=False),
            chat_template_kwargs=chat_template_kwargs,
        )

    def parse(self, text: str, tools=None):
        from mlx_vlm.tools import process_tool_calls

        return process_tool_calls(text, self.parser, tools or self.tools)

    def call(self, tool_call: Mapping) -> dict:
        """Run one OpenAI-shaped call; failures become an error message."""
        function = tool_call.get("function", {})
        name = function.get("name")
        raw = function.get("arguments", {})
        record = {"name": name, "arguments": raw, "error": False}
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else raw
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, Mapping):
                raise TypeError("tool arguments must be a JSON object")
            record["arguments"] = dict(arguments)
            func = self.functions.get(name)
            if func is None:
                raise LookupError(
                    f"unknown tool {name!r}; available: {sorted(self.functions)}"
                )
            record["content"] = _as_text(func(**arguments))
        except Exception as error:
            logger.warning("Tool call %r failed: %s", name, error)
            record.update(error=True, content=f"Error: {type(error).__name__}: {error}")
        return record

    def continuation(self, assistant: dict, results: list, stop_text: str, tools=None):
        """Tokens between the model's end of turn and its next turn.

        Render a minimal conversation with and without the tool results and
        keep what the template adds after the stop token the model sampled.
        The sampled turn itself is never re-tokenized.
        """
        kwargs = dict(self.chat_template_kwargs)
        if tools or self.tools:
            kwargs["tools"] = tools or self.tools
        history = [{"role": "user", "content": "Use the tools."}]
        messages = [
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": result["name"],
                "content": result["content"],
            }
            for call, result in zip(assistant["tool_calls"], results)
        ]
        start = self.render(history, False, **kwargs)
        before = self.render(history + [assistant], False, **kwargs)
        after = self.render(history + [assistant] + messages, True, **kwargs)
        if not all(isinstance(text, str) for text in (start, before, after)):
            raise ValueError("The chat template must render to a string.")
        shared = _common_prefix(before, after)
        low = len(start) if before.startswith(start) else 0
        # Formats differ in whether results follow the end-of-turn token or
        # stay inside the turn. Anchor on the token the model stopped with.
        position = (
            after.rfind(stop_text, low, shared + len(stop_text)) if stop_text else -1
        )
        text = after[position + len(stop_text) :] if position >= 0 else after[shared:]
        if not text:
            raise ValueError("The chat template rendered no tool results.")
        return list(self.encode(text))

    @staticmethod
    def assistant_message(parsed) -> dict:
        """The sampled turn as a chat message, with calls in template form."""
        calls = []
        for call in parsed.calls:
            arguments = call["function"]["arguments"]
            try:
                arguments = json.loads(arguments)
            except (TypeError, json.JSONDecodeError):
                pass
            calls.append(
                {
                    # Nine alphanumerics satisfy strict templates (Mistral).
                    "id": uuid.uuid4().hex[:9],
                    "type": "function",
                    "function": {
                        "name": call["function"]["name"],
                        "arguments": arguments if isinstance(arguments, dict) else {},
                    },
                }
            )
        return {
            "role": "assistant",
            "content": parsed.remaining_text,
            "tool_calls": calls,
        }
