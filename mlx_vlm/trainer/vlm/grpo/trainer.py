"""Online text/vision GRPO using the shared training lifecycle.

Adapted from Goekdeniz-Guelmez/mlx-lm-lora's GRPO optimizations: exact rollout
IDs, CPU rewards, completion-only scoring, and synchronized gradient chunks.
With tool functions, each rollout is a multi-turn tool-use episode (see
``tools.py``); tool results stay in the context but are masked from the loss.
"""

from functools import partial

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from mlx_vlm.trainer.common.task import TrainingTask
from mlx_vlm.trainer.common.utils import (
    enable_model_gradient_checkpointing,
    iterate_batch_indices,
)
from mlx_vlm.trainer.datasets.loading import CacheDataset
from mlx_vlm.trainer.losses.grpo import grpo_objective
from mlx_vlm.trainer.vlm.cross_entropy.dataset import _config_mapping, _get_option
from mlx_vlm.trainer.vlm.cross_entropy.runtime import _model_type, vlm_batch_metrics
from mlx_vlm.trainer.vlm.grpo.dataset import GRPOVisionDataset
from mlx_vlm.trainer.vlm.grpo.loss import completion_logps
from mlx_vlm.trainer.vlm.grpo.rewards import (
    accuracy_reward,
    calculate_rewards_and_advantages,
)
from mlx_vlm.trainer.vlm.grpo.tools import ToolEnvironment, resolve_tools


def _cache_frozen_vision(model, rows):
    """Reuse Qwen image features across a group, without caching trainable vision."""
    if _model_type(model) != "qwen3_5" or tree_flatten(
        model.vision_tower.trainable_parameters()
    ):
        return rows
    result = []
    for row in rows:
        inputs = dict(row["inputs"])
        if (
            inputs.get("pixel_values") is not None
            and "cached_image_features" not in inputs
        ):
            pixels = inputs["pixel_values"].astype(
                model.vision_tower.patch_embed.proj.weight.dtype
            )
            features, _ = model.vision_tower(pixels, inputs.get("image_grid_thw"))
            features = mx.stop_gradient(features)
            mx.eval(features)
            inputs["cached_image_features"] = features
        result.append(dict(row, inputs=inputs))
    return result


def _media_logit_bias(model):
    # These tokens represent processor-expanded input features, never generated
    # media. Sampling them would create image slots without matching features.
    config = _config_mapping(model.config)
    vocab_size = _get_option(
        config.get("text_config"), "vocab_size", config.get("vocab_size")
    )
    media_token_ids = {
        config.get(name)
        for name in (
            "image_token_index",
            "image_token_id",
            "video_token_index",
            "video_token_id",
        )
        if isinstance(config.get(name), int)
        and config[name] >= 0
        and (vocab_size is None or config[name] < vocab_size)
    }
    return {token: -float("inf") for token in media_token_ids}


def _stop_tokens(tokenizer, args):
    eos = getattr(tokenizer, "eos_token_ids", None)
    if eos is None:
        eos = getattr(tokenizer, "eos_token_id", None)
    eos = set(
        eos if isinstance(eos, (list, tuple, set)) else ([] if eos is None else [eos])
    )
    end_ids = (
        tokenizer.encode(args.end_answer_token, add_special_tokens=False)
        if args.end_answer_token
        else []
    )
    return eos, end_ids


def _sample_turn(model, ids, attention, media, args, max_tokens, stops, on_token):
    """Sample one assistant turn: its tokens and why it stopped."""
    from mlx_vlm.generate import generate_step

    logit_bias, eos, end_ids = stops
    tokens, reason = [], "length"
    options = dict(media)
    pixels = options.pop("pixel_values", None)
    stream = generate_step(
        ids[None, :],
        model,
        pixels,
        attention[None, :],
        max_tokens=max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        logit_bias=logit_bias or None,
        **options,
    )
    try:
        for token, logps in stream:
            token = int(token)
            if on_token is not None:
                on_token(token, logps)
            tokens.append(token)
            if token in eos:
                reason = "stop"
                break
            if end_ids and tokens[-len(end_ids) :] == end_ids:
                reason = "answer"
                break
    finally:
        stream.close()
    if not tokens:
        raise ValueError("GRPO generation produced an empty completion.")
    return tokens, reason


def _tool_rollout(sample, ids, tokenizer, args, tools, row_tools, eos):
    """Alternate sampled turns with tool results until the model answers.

    The completion keeps the exact sampled IDs; tool results and template
    markup between turns are appended as tokens with a False mask.
    """
    completion, mask, messages, calls = [], [], [], []
    truncated = False
    for turn in range(args.max_tool_turns + 1):
        context = (
            mx.concatenate([ids, mx.array(completion, dtype=ids.dtype)])
            if completion
            else ids
        )
        tokens, reason = sample(context, args.max_completion_length - len(completion))
        completion += tokens
        mask += [True] * len(tokens)
        text = tokenizer.decode(tokens[:-1] if tokens[-1] in eos else tokens)
        truncated = reason == "length"
        # Only a finished turn can call tools; "answer" ends the episode.
        parsed = tools.parse(text, row_tools) if reason == "stop" else None
        if parsed is None or not parsed.calls or turn == args.max_tool_turns:
            messages.append({"role": "assistant", "content": text})
            break
        assistant = tools.assistant_message(parsed)
        results = [tools.call(call) for call in parsed.calls]
        between = tools.continuation(
            assistant, results, tokenizer.decode([tokens[-1]]), row_tools
        )
        if len(completion) + len(between) >= args.max_completion_length:
            # No room to show the results and sample a reply.
            messages.append(dict(assistant, content=text))
            truncated = True
            break
        completion += between
        mask += [False] * len(between)
        calls += results
        messages.append(assistant)
        messages += [
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": result["name"],
                "content": result["content"],
            }
            for call, result in zip(assistant["tool_calls"], results)
        ]
    return {
        "tokens": completion,
        "mask": mask,
        "text": text,
        "messages": messages,
        "tool_calls": calls,
        "truncated": truncated,
    }


def generate_rollouts(model, tokenizer, rows, args, *, on_token=None, tools=None):
    """Sample ``group_size`` completions per row, one at a time.

    Each rollout is a dict with the sampled ``tokens`` (EOS kept), the decoded
    ``text`` given to rewards, and the row ``index``. With a
    :class:`~mlx_vlm.trainer.vlm.grpo.tools.ToolEnvironment`, rollouts run
    multi-turn and also carry ``mask`` (False for tool-result tokens),
    ``messages``, ``tool_calls`` and ``truncated``; ``text`` is the final turn.
    """
    stops = _media_logit_bias(model), *_stop_tokens(tokenizer, args)
    eos = stops[1]
    rollouts = []
    training = model.training
    try:
        model.eval()
        rows = _cache_frozen_vision(model, rows)
        for index, row in enumerate(rows):
            inputs = row["inputs"]
            ids = inputs["input_ids"]
            if ids.ndim != 1 or ids.size < 1:
                raise ValueError(
                    "GRPO prepared prompts require non-empty 1D input_ids."
                )
            if ids.size + args.max_completion_length > args.max_seq_length:
                raise ValueError(
                    "GRPO prompt plus max_completion_length exceeds max_seq_length; resize images or increase the limit. Image prompts are never truncated."
                )
            media = {
                k: v
                for k, v in inputs.items()
                if k not in {"input_ids", "attention_mask"}
            }

            def sample(context, max_tokens):
                attention = (
                    inputs["attention_mask"]
                    if context is ids
                    else mx.ones(context.shape, dtype=inputs["attention_mask"].dtype)
                )
                return _sample_turn(
                    model, context, attention, media, args, max_tokens, stops, on_token
                )

            for _ in range(args.group_size):
                if tools is None:
                    tokens, _ = sample(ids, args.max_completion_length)
                    rollout = {
                        "tokens": tokens,
                        "text": tokenizer.decode(
                            tokens[:-1] if tokens[-1] in eos else tokens
                        ),
                    }
                else:
                    rollout = _tool_rollout(
                        sample, ids, tokenizer, args, tools, row.get("tools"), eos
                    )
                rollouts.append(dict(rollout, index=index))
        return rollouts
    finally:
        model.train(training)


def generate_grpo(model, tokenizer, rows, args, *, on_token=None, tools=None):
    """Bound KV concurrency to one completion, retaining EOS in training IDs.

    Returns ``(completion_ids, texts, row_indices)``; use
    :func:`generate_rollouts` for tool-call transcripts and masks.
    """
    rollouts = generate_rollouts(
        model, tokenizer, rows, args, on_token=on_token, tools=tools
    )
    return (
        [mx.array(r["tokens"], dtype=mx.int32) for r in rollouts],
        [r["text"] for r in rollouts],
        [r["index"] for r in rollouts],
    )


def _sampled_tokens(sample):
    """Trained completion tokens; tool results inside a completion are masked."""
    mask = sample.get("completion_mask")
    if mask is None:
        return sample["batch"]["input_ids"].shape[1] - sample["start"] - 1
    return int(mask.sum().item())


def _tool_metrics(rollouts):
    calls = [len(r["tool_calls"]) for r in rollouts]
    errors = sum(call["error"] for r in rollouts for call in r["tool_calls"])
    return {
        "tool_calls_mean": mx.array(sum(calls) / len(calls), dtype=mx.float32),
        "tool_error_ratio": mx.array(errors / max(sum(calls), 1), dtype=mx.float32),
    }


def prepare_rollout(
    model,
    tokenizer,
    rows,
    args,
    reward_funcs,
    reward_weights,
    *,
    sampling_logits=None,
    tools=None,
):
    scores = []

    def record(token, logps):
        # generate_step yields log-probabilities after media suppression but
        # before truncation and temperature. Keep only the sampled scalar.
        logits = sampling_logits(logps[None, :])[0].astype(mx.float32)
        score = mx.stop_gradient(logits[token] - mx.logsumexp(logits))
        mx.async_eval(score)
        scores.append(score)

    rows = _cache_frozen_vision(model, rows)
    rollouts = generate_rollouts(
        model,
        tokenizer,
        rows,
        args,
        on_token=record if sampling_logits else None,
        tools=tools,
    )
    indices = [r["index"] for r in rollouts]
    extra = None
    if tools is not None:
        extra = {
            "completion_messages": [r["messages"] for r in rollouts],
            "tool_calls": [r["tool_calls"] for r in rollouts],
        }
    advantages, metrics = calculate_rewards_and_advantages(
        reward_funcs,
        [rows[i]["prompt"] for i in indices],
        [r["text"] for r in rollouts],
        [rows[i]["answer"] for i in indices],
        # One completion per prompt (PPO) normalizes across the batch instead.
        indices if args.group_size > 1 else [0] * len(indices),
        metadata=[rows[i].get("metadata", {}) for i in indices],
        reward_weights=reward_weights,
        epsilon=args.advantage_epsilon,
        extra_kwargs=extra,
    )
    if tools is not None:
        metrics.update(_tool_metrics(rollouts))
    samples = []
    offset = 0
    for position, rollout in enumerate(rollouts):
        completion = mx.array(rollout["tokens"], dtype=mx.int32)
        inputs = rows[rollout["index"]]["inputs"]
        prompt = inputs["input_ids"]
        ids = mx.concatenate([prompt, completion])[None, :]
        batch = dict(inputs, input_ids=ids, attention_mask=mx.ones_like(ids))
        samples.append(
            {
                "batch": batch,
                "start": prompt.size - 1,
                "advantage": advantages[position : position + 1],
            }
        )
        mask = rollout.get("mask")
        generated = completion.size if mask is None else sum(mask)
        if mask is not None:
            samples[-1]["completion_mask"] = mx.array(mask)[None, :]
            samples[-1]["truncated"] = rollout["truncated"]
        if sampling_logits is not None:
            old = mx.stack(scores[offset : offset + generated])
            if generated != completion.size:
                # Tool results were not sampled; their scores stay masked.
                positions = mx.array([i for i, m in enumerate(mask) if m])
                old = mx.zeros((completion.size,), old.dtype).at[positions].add(old)
            samples[-1]["old_logps"] = old[None, :]
            offset += generated
    return {"samples": samples, "reward_metrics": metrics}


def make_task(
    model,
    args,
    processing_class=None,
    dataset_config=None,
    *,
    reference_model=None,
    reward_funcs=None,
    reward_weights=None,
    sampling_logits=None,
    tools=None,
    tool_funcs=None,
):
    """Build the GRPO task; ``tool_funcs`` turns rollouts into tool-use episodes.

    ``tools`` is the OpenAI-style schema list rendered into every prompt by the
    chat template. ``tool_funcs`` (callables, or ``{name: callable}``) run the
    calls the model makes; schemas are generated from their docstrings when
    ``tools`` is omitted. ``tools`` alone only shows tools; nothing is run.
    """
    if processing_class is None:
        raise ValueError("GRPO requires processing_class for decoding rollouts.")
    tokenizer = getattr(processing_class, "tokenizer", processing_class)
    if args.beta and reference_model is None:
        raise ValueError(
            "GRPO beta > 0 requires a separate frozen reference_model; use beta=0 to skip KL."
        )
    if reference_model is model:
        raise ValueError("GRPO requires a separate reference_model.")
    if reference_model is not None:
        from mlx_vlm.trainer.vlm.dpo.trainer import _validate_reference_model

        _validate_reference_model(model, reference_model)
        reference_model.freeze()
        reference_model.eval()
    for _, module in model.named_modules():
        if isinstance(module, nn.Dropout) and module._p_1 < 1:
            raise ValueError(
                "On-policy GRPO requires dropout=0 for consistent rollout/scoring probabilities."
            )
    reward_funcs = [accuracy_reward] if reward_funcs is None else list(reward_funcs)
    if not reward_funcs or any(not callable(fn) for fn in reward_funcs):
        raise ValueError("reward_funcs must contain callable reward functions.")
    if reward_weights is not None and len(reward_weights) != len(reward_funcs):
        raise ValueError("reward_weights must match reward_funcs.")
    tools, tool_funcs = resolve_tools(tools, tool_funcs)
    environment = None
    if tool_funcs is not None:
        environment = ToolEnvironment.from_processor(
            processing_class,
            model.config,
            tool_funcs,
            tools,
            parser_name=args.tool_parser,
            chat_template_kwargs=_get_option(
                dataset_config or args, "chat_template_kwargs"
            ),
        )

    blocked = list(_media_logit_bias(model)) if sampling_logits else []

    def replay_logits(logits):
        if blocked:
            logits = logits.at[..., mx.array(blocked)].add(-mx.inf)
        # Match generate_step's normalization before applying the sampler.
        shift = mx.stop_gradient(mx.logsumexp(logits, axis=-1, keepdims=True))
        return sampling_logits(logits - shift)

    def sample_loss(policy, sample):
        batch, start = sample["batch"], sample["start"]
        scores = completion_logps(
            policy,
            batch,
            start,
            args.logit_chunk_size,
            sampling_logits=replay_logits if sampling_logits else None,
        )
        logps, policy_logps = scores if sampling_logits else (scores, None)
        reference_batch = {
            key: value for key, value in batch.items() if key != "cached_image_features"
        }
        ref = (
            mx.stop_gradient(
                completion_logps(
                    reference_model, reference_batch, start, args.logit_chunk_size
                )
            )
            if args.beta
            else mx.stop_gradient(logps)
        )
        # Tool results inside a completion were not sampled; never train them.
        mask = sample.get("completion_mask")
        if mask is None:
            mask = mx.ones_like(logps, dtype=mx.bool_)
        loss, metrics = grpo_objective(
            logps,
            ref,
            mask,
            sample["advantage"],
            old_logps=sample.get("old_logps"),
            policy_logps=policy_logps,
            beta=args.beta,
            epsilon=args.epsilon,
            epsilon_high=args.epsilon_high,
            max_tokens=args.max_completion_length,
            importance_sampling_level=args.importance_sampling_level,
            grpo_loss_type=args.grpo_loss_type,
        )
        metrics.update(vlm_batch_metrics(batch, policy))
        metrics["num_tokens"] = (
            mask.sum().astype(mx.int32)
            if "completion_mask" in sample
            else mx.array(logps.size)
        )
        metrics["num_reference_tokens"] = mx.array(
            batch["input_ids"].size - 1 if args.beta else 0
        )
        if args.mtp_loss_weight:
            from mlx_vlm.trainer.vlm.mtp import add_mtp_loss

            # Only generated tokens supervise MTP; reference scores and reward
            # advantages continue to use the original GRPO objective.
            completion_mask = mx.broadcast_to(
                mx.arange(batch["input_ids"].shape[1])[None, :] > start,
                batch["input_ids"].shape,
            )
            if "completion_mask" in sample:
                completion_mask = mx.concatenate(
                    [completion_mask[:, : start + 1], sample["completion_mask"]],
                    axis=1,
                )
            return add_mtp_loss(
                policy,
                {**batch, "completion_mask": completion_mask},
                loss,
                metrics,
                args.mtp_loss_weight,
            )
        return loss, metrics

    def compute_rollout(policy, rollout, compute, with_grad=False):
        # Group rewards are fixed before chunking. Match the full objective's
        # denominator exactly for unequal completion lengths (especially BNPO).
        samples = rollout["samples"]
        token_counts = [_sampled_tokens(sample) for sample in samples]
        total_tokens = sum(token_counts)
        loss, metrics, gradients = mx.array(0.0), {}, None
        training = policy.training
        try:
            # Qwen's training path provides differentiable recurrence ops.
            policy.train()
            for sample, token_count in zip(samples, token_counts):
                result = compute(policy, sample)
                if with_grad:
                    (value, info), grad = result
                else:
                    value, info = result
                weight = (
                    token_count / total_tokens
                    if args.grpo_loss_type == "bnpo"
                    else 1 / len(samples)
                )
                loss = loss + value * weight
                for key, val in info.items():
                    factor = (
                        1
                        if key.startswith("num_")
                        else (
                            token_count / total_tokens
                            if key in {"clip_ratio", "kl_clip_ratio"}
                            else 1 / len(samples)
                        )
                    )
                    metrics[key] = metrics.get(key, 0) + val * factor
                if with_grad:
                    scaled = tree_map(lambda g: g * weight, grad)
                    gradients = (
                        scaled
                        if gradients is None
                        else tree_map(lambda a, b: a + b, gradients, scaled)
                    )
                    del grad, scaled
                del result, value, info
                # Release this completion's graph before building the next one.
                mx.eval(loss, metrics, gradients)
            metrics.update(rollout["reward_metrics"])
            metrics["num_completions"] = mx.array(len(samples))
            metrics["weight"] = mx.array(
                total_tokens if args.grpo_loss_type == "bnpo" else len(samples)
            )
            metrics["average_generated_tokens"] = mx.array(total_tokens / len(samples))
            metrics["hit_max_tokens_ratio"] = mx.array(
                sum(
                    s.get(
                        "truncated",
                        s["batch"]["input_ids"].shape[1] - s["start"] - 1
                        == args.max_completion_length,
                    )
                    for s in samples
                )
                / len(samples)
            )
            return ((loss, metrics), gradients) if with_grad else (loss, metrics)
        finally:
            policy.train(training)

    def value_and_grad_factory(policy, compiled):
        value_grad = nn.value_and_grad(policy, sample_loss)
        # Capture the Module; mx.compile flattens a Module argument to a dict.
        compute_sample = lambda sample: value_grad(policy, sample)
        if compiled:
            compute_sample = mx.compile(
                compute_sample,
                inputs=[policy.state]
                + ([reference_model.state] if reference_model is not None else []),
                outputs=[policy.state],
            )
        compute = lambda policy, sample: compute_sample(sample)
        return partial(compute_rollout, compute=compute, with_grad=True)

    def batches(dataset, train=False, seed=None):
        world = mx.distributed.init()
        for indices in iterate_batch_indices(
            len(dataset),
            args.batch_size,
            length_key=lambda i: (
                dataset.itemlen(i)
                if hasattr(dataset, "itemlen")
                else dataset[i]["inputs"]["input_ids"].size
            ),
            train=train,
            seed=seed,
            rank=world.rank(),
            world_size=world.size(),
        ):
            yield prepare_rollout(
                model,
                tokenizer,
                [dataset[i] for i in indices],
                args,
                reward_funcs,
                reward_weights,
                sampling_logits=sampling_logits,
                tools=environment,
            )

    return TrainingTask(
        loss=partial(compute_rollout, compute=sample_loss),
        batches=batches,
        prepare_dataset=lambda rows: CacheDataset(
            GRPOVisionDataset(
                rows,
                model.config,
                processing_class,
                config=dataset_config or args,
                tools=tools,
            ),
            max_size=args.cache_size,
            process=False,
        ),
        checkpoint=enable_model_gradient_checkpointing,
        unit="completions",
        state=[reference_model.state] if reference_model is not None else [],
        value_and_grad_factory=value_and_grad_factory,
    )
