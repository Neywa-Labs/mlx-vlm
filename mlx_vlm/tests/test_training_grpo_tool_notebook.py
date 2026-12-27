"""Execute the tool-use GRPO notebooks with a tiny model and mocks."""

import ast
import json
import re
import string
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import pytest
from datasets import Dataset, DatasetDict
from mlx.utils import tree_flatten

from mlx_vlm.tests.test_training_notebooks import NotebookVLM

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/training"
NOTEBOOK = EXAMPLES / "grpo_tool_use_web_search.ipynb"
CALCULATOR_NOTEBOOK = EXAMPLES / "grpo_tool_use_calculator.ipynb"
EOS, CALL, RIGHT, WRONG, RESULT = 2, 3, 4, 5, 6


def qwen_call(name, parameter, value):
    return (
        f"<tool_call>\n<function={name}>\n<parameter={parameter}>\n"
        f"{value}\n</parameter>\n</function>\n</tool_call>"
    )


CALL_TEXT = qwen_call("web_search", "query", "first nobel prize physics")


def code_cells(notebook=NOTEBOOK):
    cells = json.loads(notebook.read_text())["cells"]
    return ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]


def cell_with(marker, notebook=NOTEBOOK):
    return next(source for source in code_cells(notebook) if marker in source)


class SearchTokenizer:
    """Qwen3.5-style tool calls; tool results follow the end-of-turn token."""

    pad_token_id = 0
    eos_token_id = EOS
    chat_template = "{{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}"
    words = {
        CALL: CALL_TEXT,
        RIGHT: "<answer>Wilhelm Röntgen</answer>",
        WRONG: "Albert Einstein, I think.",
    }

    def __init__(self):
        self.results = []

    def encode(self, text, **kwargs):
        self.results.append(text)
        return [RESULT]

    def decode(self, tokens):
        words = {EOS: "<|im_end|>", **self.words}
        return "".join(words.get(token, "") for token in tokens)

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        text = ""
        for message in messages:
            content = message.get("content") or ""
            if message.get("tool_calls"):
                content += self.words[CALL]
            text += f"<|im_start|>{message['role']}\n{content}<|im_end|>\n"
        if kwargs.get("add_generation_prompt"):
            text += "<|im_start|>assistant\n"
        return text


class CalculatorTokenizer(SearchTokenizer):
    words = {
        CALL: qwen_call("calculator", "expression", "4827 × 391 + 17"),
        RIGHT: "<answer>1887374</answer>",
        WRONG: "<answer>1887000</answer>",
    }


class Response:
    def __init__(self, query):
        self.query = query

    def raise_for_status(self):
        pass

    def json(self):
        return {
            "query": {
                "pages": [
                    {
                        "index": 2,
                        "title": "List of Nobel laureates in Physics",
                        "extract": "The first prize, in 1901, went to Wilhelm Röntgen.",
                    },
                    {
                        "index": 1,
                        "title": "Nobel Prize in Physics",
                        "extract": "An annual award.  " + "x" * 600,
                    },
                ]
            }
        }


@pytest.mark.parametrize(
    "completion, accepted, exact, form",
    [
        ("<answer>Wilhelm Röntgen</answer>", ["Wilhelm Röntgen"], 1, 1),
        ("  <answer>the wilhelm röntgen.</answer>\n", ["Wilhelm Röntgen"], 1, 1),
        ("<answer>Röntgen</answer>", ["Wilhelm Röntgen", "Röntgen"], 1, 1),
        ("Answer: <answer>Röntgen</answer>", ["Röntgen"], 1, 0),
        ("<answer>Röntgen</answer><answer>Curie</answer>", ["Röntgen"], 0, 0),
        ("<answer>Curie</answer>", ["Röntgen"], 0, 1),
        ("Röntgen", ["Röntgen"], 0, 0),
        ("<answer></answer>", [""], 0, 0),
    ],
)
def test_notebook_rewards(completion, accepted, exact, form):
    namespace = {"re": re, "string": string}
    exec(cell_with("def exact_match_reward("), namespace)
    assert namespace["exact_match_reward"](
        completions=[completion], answer=[accepted]
    ) == [exact]
    assert namespace["format_reward"](completions=[completion]) == [form]
    call = {"name": "web_search", "arguments": {}, "content": "", "error": False}
    assert namespace["search_reward"](
        tool_calls=[[call], [dict(call, error=True)], []]
    ) == [1, 0, 0]


def test_notebook_trains_with_live_tool_calls_evaluates_and_saves(tmp_path):
    train = Dataset.from_dict(
        {
            "question": ["who got the first nobel prize in physics"] * 8,
            "answer": [["Wilhelm Röntgen", "Wilhelm Conrad Röntgen"]] * 8,
        }
    )
    validation = Dataset.from_dict(
        {
            "question": ["who won the first physics nobel"] * 3,
            "answer": [["Röntgen"]] * 3,
        }
    )
    namespace = {"__name__": "__notebook__"}
    queries, prompts, turns = [], [], []
    tokenizer = SearchTokenizer()

    def load(path):
        assert path == "mlx-community/Qwen3.5-0.8B-4bit"
        mx.random.seed(0)
        return NotebookVLM(), tokenizer

    def get(self, url, params=None, **kwargs):
        assert url == "https://en.wikipedia.org/w/api.php"
        assert "mlx-vlm" in self.headers["User-Agent"]
        queries.append(params["gsrsearch"])
        return Response(params["gsrsearch"])

    def template(processor, config, messages, **kwargs):
        assert [m["role"] for m in messages] == ["system", "user"]
        assert kwargs["tools"][0]["function"]["name"] == "web_search"
        assert kwargs["enable_thinking"] is False
        prompts.append(messages)
        return "prompt"

    def prepare(**kwargs):
        assert kwargs["prompts"] == ["prompt"] and kwargs["images"] is None
        return {"input_ids": mx.array([[1, 7]])}

    script = [[CALL, EOS], [RIGHT, EOS], [WRONG, EOS]]

    def generate(ids, model, pixels, mask, **kwargs):
        turns.append(ids[0].tolist())
        yield from ((token, None) for token in script[(len(turns) - 1) % 3])

    with (
        patch("mlx_vlm.load", side_effect=load),
        patch("mlx_vlm.trainer.WandBCallback") as wandb_callback,
        patch(
            "datasets.load_dataset",
            return_value=DatasetDict(train=train, validation=validation),
        ) as data_loading,
        patch("requests.Session.get", get),
        patch(
            "mlx_vlm.trainer.vlm.cross_entropy.dataset._load_vlm_helpers",
            return_value=({}, template, prepare, None),
        ),
        patch.object(
            import_module("mlx_vlm.generate"), "generate_step", side_effect=generate
        ),
    ):
        for index, source in enumerate(code_cells()):
            ast.parse(source)
            exec(compile(source, f"grpo_tool_use:cell:{index}", "exec"), namespace)
            if "MODEL_ID =" in source:
                namespace.update(
                    MAX_TRAIN_SAMPLES=4,
                    MAX_EVAL_SAMPLES=2,
                    MAX_TEST_SAMPLES=2,
                    OUTPUT_DIR=tmp_path / "adapters",
                )
                namespace["args"] = replace(
                    namespace["args"],
                    iters=2,
                    group_size=2,
                    max_seq_length=16,
                    max_completion_length=8,
                    gradient_accumulation_steps=1,
                    grad_checkpoint=False,
                    val_batches=-1,
                    steps_per_report=1,
                    steps_per_eval=2,
                    steps_per_save=2,
                    adapter_file=str(tmp_path / "adapters/weights.safetensors"),
                )
            elif "model = prepare_model_for_training(" in source:
                before = [
                    mx.array(value)
                    for _, value in tree_flatten(
                        namespace["model"].trainable_parameters()
                    )
                ]

    data_loading.assert_called_once_with("google-research-datasets/nq_open")
    wandb_callback.assert_called_once()
    tools = namespace["TOOLS"]
    assert tools == [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web and return the top results.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "What to search for, as a short keyword query.",
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "How many results to return, from 1 to 5.",
                        },
                    },
                    "required": ["query"],
                },
            },
        }
    ]
    # Search results are ranked, clipped and cached per query.
    result = namespace["web_search"]("first nobel prize physics")
    assert result.startswith("1. Nobel Prize in Physics: An annual award. x")
    assert result.splitlines()[1] == (
        "2. List of Nobel laureates in Physics: "
        "The first prize, in 1901, went to Wilhelm Röntgen."
    )
    assert len(result.splitlines()[0]) < 500
    assert set(queries) == {"first nobel prize in physics", "first nobel prize physics"}
    assert namespace["train_rows"][0] == {
        "prompt": "Who got the first nobel prize in physics?",
        "system": namespace["SYSTEM_PROMPT"],
        "answer": ["Wilhelm Röntgen", "Wilhelm Conrad Röntgen"],
    }
    assert prompts and all(
        m[0]["content"] == namespace["SYSTEM_PROMPT"] for m in prompts
    )
    # Tool results were appended as unsampled tokens after the call turn.
    assert [1, 7, CALL, EOS, RESULT] in turns
    assert any("Wilhelm Röntgen" in text for text in tokenizer.results)

    metrics = namespace["metrics"]
    assert mx.isfinite(mx.array(metrics["train_loss"])).item()
    assert 0 < metrics["train_tool_calls_mean"] <= 1
    assert metrics["train_tool_error_ratio"] == 0
    for report in (namespace["baseline"], namespace["validation"]):
        assert 0 < report["val_reward_0_exact_match_reward"] < 1
        assert report["val_tool_calls_mean"] > 0
    assert namespace["test_metrics"]["val_num_completions"] == 4
    assert any(
        not mx.array_equal(old, new).item()
        for old, (_, new) in zip(
            before, tree_flatten(namespace["model"].trainable_parameters())
        )
    )
    output = tmp_path / "adapters"
    assert (output / "weights.safetensors").is_file()
    assert json.loads((output / "tools.json").read_text()) == tools
    config = json.loads((output / "run_config.json").read_text())
    assert config["chat_template_kwargs"] == {"enable_thinking": False}
    assert config["search_backend"] == "wikipedia"
    assert config["reward_weights"] == [1.0, 0.2, 0.1]


def test_calculator_tool_is_safe_and_rewards_score_final_numbers():
    import operator

    namespace = {"ast": ast, "operator": operator, "json": json}
    source = cell_with("OPERATORS = {", CALCULATOR_NOTEBOOK)
    exec(source.split("TOOL_FUNCS =")[0], namespace)
    calculator = namespace["calculator"]
    assert calculator("4827 × 391 + 17") == "1887374"
    assert calculator("2^10") == "1024" and calculator("7 / 2") == "3.5"
    assert calculator("1,000 + 1") == "1001"
    for unsafe in ("__import__('os')", "a + 1", "True + 1", "2 ** 1000", "", "1" * 201):
        with pytest.raises(ValueError):
            calculator(unsafe)
    with pytest.raises(ZeroDivisionError):
        calculator("1 / 0")
    rewards = {"re": re}
    exec(cell_with("def correct_reward(", CALCULATOR_NOTEBOOK), rewards)
    correct = rewards["correct_reward"]
    assert correct(
        completions=[
            "<answer>1,887,374</answer>",
            " <answer> 1887374 </answer>",
            "<answer>1887374</answer><answer>1</answer>",
            "<answer>about 1887374</answer>",
            "1887374",
        ],
        answer=["1887374"] * 5,
    ) == [1, 1, 0, 0, 0]
    assert rewards["format_reward"](
        completions=["<answer>-12</answer>", "So <answer>12</answer>"]
    ) == [1, 0]


def test_calculator_notebook_trains_with_tool_calls_and_saves(tmp_path):
    namespace = {"__name__": "__notebook__"}
    tokenizer, prompts, turns = CalculatorTokenizer(), [], []

    def load(path):
        assert path == "mlx-community/Qwen3.5-0.8B-4bit"
        mx.random.seed(0)
        return NotebookVLM(), tokenizer

    def template(processor, config, messages, **kwargs):
        assert [m["role"] for m in messages] == ["system", "user"]
        assert kwargs["tools"] == namespace["TOOLS"]
        assert kwargs["enable_thinking"] is False
        prompts.append(messages[1]["content"])
        return "prompt"

    def prepare(**kwargs):
        return {"input_ids": mx.array([[1, 7]])}

    script = [[CALL, EOS], [RIGHT, EOS], [WRONG, EOS]]

    def generate(ids, model, pixels, mask, **kwargs):
        turns.append(ids[0].tolist())
        yield from ((token, None) for token in script[(len(turns) - 1) % 3])

    with (
        patch("mlx_vlm.load", side_effect=load),
        patch(
            "mlx_vlm.trainer.vlm.cross_entropy.dataset._load_vlm_helpers",
            return_value=({}, template, prepare, None),
        ),
        patch.object(
            import_module("mlx_vlm.generate"), "generate_step", side_effect=generate
        ),
    ):
        for index, source in enumerate(code_cells(CALCULATOR_NOTEBOOK)):
            ast.parse(source)
            exec(compile(source, f"calculator:cell:{index}", "exec"), namespace)
            if "MODEL_ID =" in source:
                namespace.update(
                    NUM_TRAIN=4, NUM_EVAL=2, NUM_TEST=2, OUTPUT_DIR=tmp_path / "out"
                )
                namespace["args"] = replace(
                    namespace["args"],
                    iters=2,
                    group_size=2,
                    max_seq_length=16,
                    max_completion_length=8,
                    gradient_accumulation_steps=1,
                    grad_checkpoint=False,
                    val_batches=-1,
                    steps_per_report=1,
                    steps_per_eval=2,
                    steps_per_save=2,
                    adapter_file=str(tmp_path / "out/weights.safetensors"),
                )
            elif "def make_split(" in source:
                splits = [
                    namespace[name] for name in ("train_list", "eval_list", "test_list")
                ]
                questions = [row["prompt"] for rows in splits for row in rows]
                assert len(set(questions)) == len(questions) == 8
                fixed = {"prompt": "What is 4827 × 391 + 17?", "answer": "1887374"}
                for name in ("train_rows", "eval_rows", "test_rows"):
                    rows = namespace[name]
                    namespace[name] = rows.map(lambda row: fixed)
            elif "model = prepare_model_for_training(" in source:
                before = [
                    mx.array(value)
                    for _, value in tree_flatten(
                        namespace["model"].trainable_parameters()
                    )
                ]

    assert prompts and set(prompts) == {"What is 4827 × 391 + 17?"}
    # The calculator result was shown to the model between its turns.
    assert [1, 7, CALL, EOS, RESULT] in turns
    assert any("1887374" in text for text in tokenizer.results)
    metrics = namespace["metrics"]
    assert mx.isfinite(mx.array(metrics["train_loss"])).item()
    assert 0 < metrics["train_tool_calls_mean"] <= 1
    assert metrics["train_tool_error_ratio"] == 0
    for report in (namespace["baseline"], namespace["validation"]):
        assert 0 < report["val_reward_0_correct_reward"] < 1
    assert namespace["test_metrics"]["val_num_completions"] == 4
    assert any(
        not mx.array_equal(old, new).item()
        for old, (_, new) in zip(
            before, tree_flatten(namespace["model"].trainable_parameters())
        )
    )
    output = tmp_path / "out"
    assert (output / "weights.safetensors").is_file()
    assert json.loads((output / "tools.json").read_text()) == namespace["TOOLS"]
    assert json.loads((output / "run_config.json").read_text())["reward_weights"] == [
        1.0,
        0.2,
        0.1,
    ]
