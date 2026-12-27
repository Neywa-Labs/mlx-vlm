"""Agentic GRPO/PPO: tool schemas, tool execution, multi-turn rollouts, masks."""

import json
from dataclasses import replace
from importlib import import_module
from unittest.mock import patch

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest

from mlx_vlm.tests.test_training_grpo import TinyVLM, row, settings
from mlx_vlm.tools import load_tool_module
from mlx_vlm.train import parse_args, run
from mlx_vlm.trainer import PPOTrainingArgs, Trainer, tool_schema
from mlx_vlm.trainer.vlm.grpo.dataset import GRPOVisionDataset
from mlx_vlm.trainer.vlm.grpo.tools import ToolEnvironment, resolve_tools
from mlx_vlm.trainer.vlm.grpo.trainer import generate_rollouts

CALL = 3  # decodes to a complete <tool_call> block
ANSWER = 4  # decodes to the final answer
EOS = 2
RESULT_IDS = [5, 6]  # what the tool-result text encodes to


def lookup(query: str) -> str:
    """Look a fact up.

    Args:
        query: What to look up.
    """
    return f"facts about {query}"


def render(messages, add_generation_prompt, **kwargs):
    """A ChatML-like template: tool results follow the assistant's end token."""
    text = ""
    if kwargs.get("tools"):
        text += "<|im_start|>system\n" + json.dumps(kwargs["tools"]) + "<|im_end|>\n"
    for message in messages:
        role, content = message["role"], message.get("content") or ""
        for call in message.get("tool_calls", []):
            content += "<tool_call>" + json.dumps(call["function"]) + "</tool_call>"
        text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")


class ToolTokenizer:
    pad_token_id = 0
    eos_token_id = EOS
    chat_template = "fake"

    def __init__(self):
        self.encoded = []

    def encode(self, text, **kwargs):
        self.encoded.append(text)
        return list(RESULT_IDS)

    def decode(self, tokens):
        words = {
            CALL: '<tool_call>{"name": "lookup", "arguments": {"query": "x"}}</tool_call>',
            ANSWER: "<answer>yes</answer>",
            EOS: "<|im_end|>",
        }
        return "".join(words.get(token, "?") for token in tokens)

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        add = kwargs.pop("add_generation_prompt")
        return render(messages, add, **kwargs)


def environment(tokenizer, functions=None):
    tools, functions = resolve_tools(None, functions or [lookup])
    return ToolEnvironment(
        functions,
        tools,
        load_tool_module("json_tools"),
        render,
        lambda text: tokenizer.encode(text),
    )


def scripted(*turns):
    """generate_step stand-in that plays one scripted turn per call."""
    calls = []

    def generate(ids, model, pixels, mask, **kwargs):
        calls.append({"ids": ids[0].tolist(), "mask": mask.shape, **kwargs})
        for token in turns[(len(calls) - 1) % len(turns)]:
            yield token, mx.zeros((8,))

    return generate, calls


def patched(generate):
    return patch.object(
        import_module("mlx_vlm.generate"), "generate_step", side_effect=generate
    )


def test_schemas_come_from_docstrings_and_must_match_functions():
    schema = tool_schema(lookup)
    assert schema == {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look a fact up.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look up."}
                },
                "required": ["query"],
            },
        },
    }
    tools, functions = resolve_tools(None, {"search": lookup})
    assert tools[0]["function"]["name"] == "search" and list(functions) == ["search"]
    assert resolve_tools([schema], None) == ([schema], None)
    with pytest.raises(ValueError, match="No tool function"):
        resolve_tools([schema], {"other": lookup})
    with pytest.raises(ValueError, match="never see"):
        resolve_tools([schema], {"lookup": lookup, "extra": lookup})
    with pytest.raises(ValueError, match="Name each"):
        resolve_tools(None, [lambda query: query])
    with pytest.raises(ValueError, match="docstring"):
        resolve_tools(None, [print])


def test_tool_failures_are_returned_to_the_model():
    def broken(query: str) -> str:
        """Fail like a network outage.

        Args:
            query: Ignored.
        """
        raise RuntimeError("offline")

    env = environment(ToolTokenizer(), {"lookup": lookup, "broken": broken})
    call = lambda name, args: env.call(  # noqa: E731
        {"function": {"name": name, "arguments": args}}
    )
    assert call("lookup", '{"query": "x"}') == {
        "name": "lookup",
        "arguments": {"query": "x"},
        "content": "facts about x",
        "error": False,
    }
    for name, arguments, message in [
        ("missing", "{}", "unknown tool"),
        ("lookup", "[1]", "JSON object"),
        ("lookup", "{bad", "Expecting"),
        ("lookup", '{"wrong": 1}', "unexpected keyword"),
        ("broken", '{"query": "x"}', "RuntimeError: offline"),
    ]:
        result = call(name, arguments)
        assert result["error"] and message in result["content"]
        assert result["content"].startswith("Error: ")


def test_continuation_is_the_template_text_after_the_sampled_stop_token():
    tokenizer = ToolTokenizer()
    env = environment(tokenizer)
    parsed = env.parse(tokenizer.decode([CALL]))
    assistant = env.assistant_message(parsed)
    results = [env.call(call) for call in parsed.calls]
    assert env.continuation(assistant, results, "<|im_end|>") == RESULT_IDS
    assert tokenizer.encoded == [
        "\n<|im_start|>tool\nfacts about x<|im_end|>\n<|im_start|>assistant\n"
    ]


def test_multi_turn_rollout_keeps_sampled_ids_and_masks_tool_results(tmp_path):
    tokenizer = ToolTokenizer()
    args = replace(settings(tmp_path), max_completion_length=8)
    generate, calls = scripted([CALL, EOS], [ANSWER, EOS])
    model = TinyVLM()
    model.train()
    with patched(generate):
        rollouts = generate_rollouts(
            model, tokenizer, [row()], args, tools=environment(tokenizer)
        )
    assert model.training
    first, second = rollouts
    assert first["tokens"] == [CALL, EOS, *RESULT_IDS, ANSWER, EOS]
    assert first["mask"] == [True, True, False, False, True, True]
    assert first["text"] == "<answer>yes</answer>"
    assert not first["truncated"]
    assert [m["role"] for m in first["messages"]] == ["assistant", "tool", "assistant"]
    assert first["messages"][1]["content"] == "facts about x"
    assert first["tool_calls"][0]["arguments"] == {"query": "x"}
    # The second turn re-reads the exact prompt, sampled IDs and results.
    assert calls[1]["ids"] == [1, CALL, EOS, *RESULT_IDS]
    assert calls[1]["max_tokens"] == 8 - 4
    assert calls[1]["mask"] == (1, 5)
    assert second["tokens"] == first["tokens"]


def test_tool_rounds_and_token_budget_end_episodes(tmp_path):
    tokenizer = ToolTokenizer()
    args = replace(settings(tmp_path), max_completion_length=8)
    generate, calls = scripted([CALL, EOS])
    with patched(generate):
        rollout, _ = generate_rollouts(
            TinyVLM(),
            tokenizer,
            [row()],
            replace(args, max_tool_turns=0),
            tools=environment(tokenizer),
        )
    assert rollout["tokens"] == [CALL, EOS] and rollout["tool_calls"] == []
    assert not rollout["truncated"] and len(calls) == 2
    # Results that leave no room for a reply are never shown to the model.
    with patched(scripted([CALL, EOS])[0]):
        rollout, _ = generate_rollouts(
            TinyVLM(),
            tokenizer,
            [row()],
            replace(args, max_completion_length=4),
            tools=environment(tokenizer),
        )
    assert rollout["tokens"] == [CALL, EOS] and rollout["truncated"]
    assert [m["role"] for m in rollout["messages"]] == ["assistant"]
    assert rollout["tool_calls"] == []
    # max_tool_turns bounds tool rounds; the last turn's calls are not run.
    with patched(scripted([CALL, EOS])[0]):
        rollout, _ = generate_rollouts(
            TinyVLM(),
            tokenizer,
            [row()],
            replace(args, max_completion_length=12, max_tool_turns=2),
            tools=environment(tokenizer),
        )
    assert len(rollout["tool_calls"]) == 2
    assert rollout["mask"] == [True, True, False, False] * 2 + [True, True]


def test_trainer_runs_tools_masks_loss_and_reports_tool_metrics(tmp_path):
    seen = []

    def used_tool(*, completions, completion_messages, tool_calls, **kwargs):
        seen.append((completions, completion_messages, tool_calls))
        return [float(bool(calls)) for calls in tool_calls]

    def correct(*, completions, answer, **kwargs):
        return [float("yes" in text) for text in completions]

    args = replace(
        settings(tmp_path, tool_parser="json_tools"),
        max_completion_length=8,
        iters=2,
        gradient_accumulation_steps=1,
        steps_per_report=1,
    )
    generate, _ = scripted([CALL, EOS], [ANSWER, EOS], [ANSWER, EOS])
    with patched(generate):
        trainer = Trainer(
            TinyVLM(),
            args,
            processing_class=ToolTokenizer(),
            prepared=True,
            optimizer=optim.SGD(learning_rate=1e-3),
            train_dataset=[row(), row()],
            reward_funcs=[correct, used_tool],
            tool_funcs=[lookup],
        )
        rollout = next(trainer.task.batches(trainer.train_dataset, train=True))
        metrics = trainer.train()
    completions, messages, calls = seen[0]
    assert completions == ["<answer>yes</answer>"] * 2
    assert [len(c) for c in calls] == [1, 0]
    assert messages[1] == [{"role": "assistant", "content": "<answer>yes</answer>"}]
    first, second = rollout["samples"]
    assert first["completion_mask"].tolist() == [[1, 1, 0, 0, 1, 1]]
    assert "completion_mask" in second and first["truncated"] is False
    assert rollout["reward_metrics"]["tool_calls_mean"].item() == 0.5
    assert rollout["reward_metrics"]["tool_error_ratio"].item() == 0
    loss, info = trainer.task.objective(trainer.model, rollout)
    # Only the 6 sampled tokens train; the 2 tool-result tokens never do.
    assert info["num_tokens"].item() == 6
    assert info["average_generated_tokens"].item() == 3
    assert mx.isfinite(loss).item() and np.isfinite(metrics["train_loss"])
    assert "train_tool_calls_mean" in trainer.log_history[-1]


def test_loss_receives_the_tool_mask(tmp_path):
    from mlx_vlm.trainer.losses.grpo import grpo_objective

    trainer = Trainer(
        TinyVLM(),
        settings(tmp_path, tool_parser="json_tools"),
        processing_class=ToolTokenizer(),
        prepared=True,
        tool_funcs=[lookup],
    )
    ids = mx.array([[1, CALL, EOS, 5, 6, ANSWER, EOS]])
    mask = mx.array([[True, True, False, False, True, True]])
    sample = {
        "batch": {"input_ids": ids, "attention_mask": mx.ones_like(ids)},
        "start": 0,
        "advantage": mx.array([1.0]),
        "completion_mask": mask,
        "truncated": True,
    }
    with patch(
        "mlx_vlm.trainer.vlm.grpo.trainer.grpo_objective", wraps=grpo_objective
    ) as objective:
        _, info = trainer.task.objective(
            trainer.model, {"samples": [sample], "reward_metrics": {}}
        )
    assert objective.call_args.args[2].tolist() == mask.tolist()
    assert info["num_tokens"].item() == 4
    assert info["hit_max_tokens_ratio"].item() == 1


def test_ppo_scores_only_sampled_tokens(tmp_path):
    args = PPOTrainingArgs(
        **{
            **settings(tmp_path).__dict__,
            "batch_size": 2,
            "group_size": 1,
            "max_completion_length": 8,
            "top_k": 0,
            "tool_parser": "json_tools",
        }
    )
    generate, _ = scripted([CALL, EOS], [ANSWER, EOS])
    with patched(generate):
        trainer = Trainer(
            TinyVLM(),
            args,
            processing_class=ToolTokenizer(),
            prepared=True,
            optimizer=optim.SGD(learning_rate=1e-3),
            train_dataset=[row(), row()],
            reward_funcs=[lambda **kw: [1.0, 0.0]],
            tool_funcs=[lookup],
        )
        rollout = next(trainer.task.batches(trainer.train_dataset, train=True))
    old = rollout["samples"][0]["old_logps"][0].tolist()
    assert len(old) == 6
    assert old[2] == old[3] == 0
    assert all(value < 0 for i, value in enumerate(old) if i not in (2, 3))
    (loss, info), _ = trainer.task.value_and_grad_factory(trainer.model, False)(
        trainer.model, rollout
    )
    assert mx.isfinite(loss).item() and info["num_tokens"].item() == 8


def test_dataset_renders_tools_and_row_tools_override(tmp_path):
    seen = []

    def template(processor, config, messages, **kwargs):
        seen.append(kwargs)
        return "prompt"

    def prepare(**kwargs):
        return {"input_ids": np.array([[1, 3]], dtype=np.int32)}

    schema = tool_schema(lookup)
    other = dict(schema, function=dict(schema["function"], name="other"))
    with patch(
        "mlx_vlm.trainer.vlm.cross_entropy.dataset._load_vlm_helpers",
        return_value=({}, template, prepare, None),
    ):
        dataset = GRPOVisionDataset(
            [
                {"prompt": "q", "answer": "a"},
                {"prompt": "q", "answer": "a", "tools": json.dumps([other])},
            ],
            TinyVLM().config,
            ToolTokenizer(),
            config={"chat_template_kwargs": {"enable_thinking": False}},
            tools=[schema],
        )
        assert dataset[0]["tools"] == [schema] and dataset[1]["tools"] == [other]
    assert seen[0]["tools"] == [schema] and seen[1]["tools"] == [other]
    assert seen[0]["enable_thinking"] is False


def test_tools_are_rejected_outside_online_rl(tmp_path):
    from mlx_vlm.trainer import SFTTrainConfig

    with pytest.raises(ValueError, match="only used by GRPO or PPO"):
        Trainer(TinyVLM(), SFTTrainConfig(), prepared=True, tool_funcs=[lookup])
    with pytest.raises(ValueError, match="tool_parser"):
        settings(tmp_path, tool_parser="unknown").validate()
    with pytest.raises(ValueError, match="max_tool_turns"):
        settings(tmp_path, max_tool_turns=-1).validate()


def test_cli_loads_tool_functions_and_schemas(tmp_path):
    tool_file = tmp_path / "tools.py"
    tool_file.write_text(
        "def lookup(query: str) -> str:\n"
        '    """Look a fact up.\n\n    Args:\n        query: What to look up.\n    """\n'
        "    return 'facts about ' + query\n"
    )
    reward_file = tmp_path / "rewards.py"
    reward_file.write_text(
        "def used(*, tool_calls, **kwargs):\n"
        "    return [float(bool(calls)) for calls in tool_calls]\n"
    )
    args, config = parse_args(
        [
            "--algorithm",
            "grpo",
            "--model",
            "tiny",
            "--iters",
            "1",
            "--max-seq-length",
            "16",
            "--max-completion-length",
            "8",
            "--group-size",
            "2",
            "--tool-parser",
            "json_tools",
            "--max-tool-turns",
            "1",
            "--tool-functions-file",
            str(tool_file),
            "--tool-functions",
            "lookup",
            "--reward-functions-file",
            str(reward_file),
            "--reward-functions",
            "used",
            "--output-path",
            str(tmp_path),
        ]
    )
    assert config.max_tool_turns == 1 and config.tool_parser == "json_tools"

    def template(processor, config, messages, **kwargs):
        assert kwargs["tools"][0]["function"]["name"] == "lookup"
        return "prompt"

    def prepare(**kwargs):
        return {"input_ids": np.array([[1, 3]], dtype=np.int32)}

    generate, _ = scripted([CALL, EOS], [ANSWER, EOS], [ANSWER, EOS])
    with (
        patch("mlx_vlm.train._load_model", return_value=(TinyVLM(), ToolTokenizer())),
        patch("mlx_vlm.train._configure_model", side_effect=lambda model, args: model),
        patch(
            "mlx_vlm.train._load_dataset",
            return_value=[{"prompt": "q", "answer": "yes"}],
        ),
        patch(
            "mlx_vlm.trainer.vlm.cross_entropy.dataset._load_vlm_helpers",
            return_value=({}, template, prepare, None),
        ),
        patched(generate),
    ):
        metrics = run(args, config)
    assert metrics["train_reward_mean"] == 0.5
    schema_file = tmp_path / "tools.json"
    schema_file.write_text(json.dumps([tool_schema(lookup)]))
    args, _ = parse_args(
        [
            "--algorithm",
            "grpo",
            "--model",
            "tiny",
            "--tools",
            str(schema_file),
            "--tool-functions-file",
            str(tool_file),
        ]
    )
    from mlx_vlm.train import _tool_options

    options = _tool_options(args)
    assert list(options["tool_funcs"]) == ["lookup"]
    assert options["tools"] == [tool_schema(lookup)]


def test_real_qwen35_vision_tool_episode_trains(tmp_path):
    """Re-prefill image prompts across turns with the real sampler and model."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from mlx_vlm.tests.test_models import _qwen_patch_model
    from mlx_vlm.tools.types import ParseResult
    from mlx_vlm.trainer import prepare_model_for_training

    model, _ = _qwen_patch_model()
    model.config.text_config.linear_key_head_dim = 32
    model.config.text_config.linear_value_head_dim = 32
    model = type(model)(model.config)
    model.config.image_token_index = model.config.image_token_id = 7
    model.config.video_token_index = model.config.video_token_id = 8
    model.config.vision_start_token_id = 5
    model.config.vision_end_token_id = 6
    nn.quantize(model.language_model, group_size=32, bits=4)
    model = prepare_model_for_training(model, lora_rank=2, lora_alpha=4, verbose=False)

    class EveryTokenEndsTheTurn(ToolTokenizer):
        # Any sampled token stops a turn, so each turn is one token long.
        eos_token_ids = list(range(64))

        def encode(self, text, **kwargs):
            return [3, 4]

    def always_call(self, text, tools=None):
        call = {"function": {"name": "lookup", "arguments": '{"query": "x"}'}}
        return ParseResult(calls=[call], remaining_text="")

    inputs = {
        "input_ids": mx.array([1, 5, 7, 7, 7, 7, 6]),
        "attention_mask": mx.ones((7,), dtype=mx.int32),
        "pixel_values": mx.ones((4, 96)),
        "image_grid_thw": mx.array([[1, 2, 2]]),
    }
    prepared = {"inputs": inputs, "prompt": "describe", "answer": "yes", "metadata": {}}
    args = replace(
        settings(tmp_path, grad_checkpoint=True, tool_parser="json_tools"),
        top_k=0,
        iters=1,
        gradient_accumulation_steps=1,
        max_completion_length=8,
        max_tool_turns=2,
    )
    before = [mx.array(v) for _, v in tree_flatten(model.trainable_parameters())]
    with patch.object(ToolEnvironment, "parse", always_call):
        trainer = Trainer(
            model,
            args,
            optimizer=optim.AdamW(learning_rate=1e-5, weight_decay=0.0),
            processing_class=EveryTokenEndsTheTurn(),
            prepared=True,
            train_dataset=[prepared],
            reward_funcs=[lambda **kw: [float(i) for i in range(2)]],
            tool_funcs=[lookup],
        )
        rollout = next(trainer.task.batches([prepared], train=True))
        result = trainer.train()
    sample = rollout["samples"][0]
    # Three one-token turns separated by two masked tool results.
    assert sample["completion_mask"].tolist() == [[1, 0, 0, 1, 0, 0, 1]]
    assert sample["batch"]["input_ids"][0, 7:].tolist()[1:3] == [3, 4]
    assert rollout["reward_metrics"]["tool_calls_mean"].item() == 2
    assert mx.isfinite(mx.array(result["train_loss"])).item()
    assert any(
        not mx.array_equal(a, b).item()
        for a, (_, b) in zip(before, tree_flatten(model.trainable_parameters()))
    )
