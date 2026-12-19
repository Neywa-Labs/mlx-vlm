"""Online PPO: GRPO's task with rollouts replayed for several clipped updates."""

import mlx.core as mx

from mlx_vlm.sample_utils import (
    apply_min_p,
    apply_top_k,
    apply_top_p,
    clamp_temperature,
)
from mlx_vlm.trainer.common.schedule import total_optimizer_updates
from mlx_vlm.trainer.vlm.grpo import trainer as grpo

_STATE_KIND = "ppo_rollout_state"


def _ppo_boundary_state(start, count, window, epochs):
    """State at `start` yields if it lands on a rollout-window boundary."""
    per_epoch = count * epochs
    full_epochs, remaining = divmod(start, per_epoch)
    stream_pos = full_epochs * count
    for begin in range(0, count, window):
        size = min(window, count - begin)
        if remaining == 0:
            return {
                "kind": _STATE_KIND,
                "count": count,
                "window": window,
                "epochs": epochs,
                "stream_pos": stream_pos,
                "total_yielded": start,
                "buffer": [],
                "window_size": 0,
                "position": 0,
            }
        span = size * epochs
        if remaining < span:
            return None
        remaining -= span
        stream_pos += size
    return None


def _validate_ppo_state(state, start, count, window, epochs):
    if not isinstance(state, dict) or state.get("kind") != _STATE_KIND:
        raise ValueError("Saved PPO rollout state is invalid.")
    expected = {"count": count, "window": window, "epochs": epochs}
    if any(state.get(key) != value for key, value in expected.items()):
        raise ValueError("Saved PPO rollout state does not match this run's batching.")
    if state.get("total_yielded") != start:
        raise ValueError("Saved PPO rollout state does not match the saved iteration.")
    buffer = state.get("buffer")
    size = state.get("window_size")
    position = state.get("position")
    stream_pos = state.get("stream_pos")
    if not isinstance(buffer, list) or not isinstance(position, int):
        raise ValueError("Saved PPO rollout state is invalid.")
    if not isinstance(size, int) or not 0 <= size <= window:
        raise ValueError("Saved PPO rollout state has an invalid window size.")
    if not isinstance(stream_pos, int) or stream_pos < 0:
        raise ValueError("Saved PPO rollout state is invalid.")
    if not 0 <= position <= size * epochs:
        raise ValueError("Saved PPO rollout state has an invalid replay position.")
    if size and epochs > 1 and position < size:
        if len(buffer) != position:
            raise ValueError("Saved PPO rollout buffer does not match its position.")
    elif size and epochs > 1:
        if len(buffer) != size:
            raise ValueError("Saved PPO rollout buffer is incomplete.")
    elif buffer:
        raise ValueError("Saved PPO rollout buffer should be empty.")
    return state


def sampling_logits(logps, args):
    """Match make_sampler's filters and temperature on generation and replay."""
    support = mx.stop_gradient(logps)
    if args.temperature == 0:
        best = mx.argmax(support, axis=-1, keepdims=True)
        return mx.where(mx.arange(logps.shape[-1]) == best, 0.0, -mx.inf)
    if args.top_p < 1:
        support = apply_top_p(support, args.top_p)
    if args.min_p:
        support = apply_min_p(support, args.min_p)
    if args.top_k:
        support = apply_top_k(support, args.top_k)
    # Differentiate the retained logits, never the discrete support selection.
    masked = mx.where(mx.isfinite(support), logps, -mx.inf)
    return masked * (1 / clamp_temperature(args.temperature))


def replay_updates(iters, batches, accumulation, replays):
    """Count full windows and each replay of the shorter final window."""
    if not batches:
        return total_optimizer_updates(iters, accumulation)
    epochs, remaining = divmod(iters, batches * replays)
    updates = epochs * replays * total_optimizer_updates(batches, accumulation)
    tail = batches % accumulation
    regular = min(remaining, (batches - tail) * replays)
    updates += total_optimizer_updates(regular, accumulation)
    if tail:
        updates += total_optimizer_updates(remaining - regular, tail)
    return updates


def make_task(model, args, processing_class=None, dataset_config=None, **options):
    if args.group_size == 1 and args.batch_size // mx.distributed.init().size() < 2:
        raise ValueError(
            "PPO with group_size=1 whitens rewards per rank; use at least 2 prompts per rank."
        )
    task = grpo.make_task(
        model,
        args,
        processing_class,
        dataset_config,
        sampling_logits=lambda logps: sampling_logits(logps, args),
        **options,
    )
    rollouts = task.batches
    window = args.gradient_accumulation_steps
    epochs = args.ppo_epochs
    current = {"state": None}
    restored = {"state": None}

    def batches(dataset, train=False, seed=None, start=0):
        if not train:
            yield from rollouts(dataset, train=False, seed=seed)
            return
        count = len(dataset) // args.batch_size
        if not count:
            raise ValueError("PPO requires at least one complete batch.")
        if start == 0:
            state = _ppo_boundary_state(0, count, window, epochs)
            restored["state"] = None
        else:
            saved = restored["state"]
            if saved is not None:
                state = _validate_ppo_state(saved, start, count, window, epochs)
                state = {**state, "buffer": list(state["buffer"])}
                restored["state"] = None
            else:
                state = _ppo_boundary_state(start, count, window, epochs)
                if state is None:
                    raise ValueError(
                        "PPO resume inside a rollout window requires saved task state."
                    )
        current["state"] = state
        stream = rollouts(dataset, train=True, seed=seed, start=state["stream_pos"])
        while True:
            if state["position"] >= state["window_size"] * epochs:
                offset = state["stream_pos"] % count
                state["window_size"] = min(window, count - offset)
                state["buffer"] = []
                state["position"] = 0
            if state["position"] < state["window_size"]:
                # Never borrow prompts from the next epoch to fill a short
                # buffer. Train its first pass as we go, before any update.
                rollout = next(stream)
                index = state["position"]
                rollout["flush"] = (
                    state["window_size"] < window and index == state["window_size"] - 1
                )
                if epochs > 1:
                    state["buffer"].append(rollout)
                state["position"] += 1
                state["stream_pos"] += 1
                state["total_yielded"] += 1
                yield rollout
            else:
                index = (state["position"] - state["window_size"]) % state[
                    "window_size"
                ]
                rollout = state["buffer"][index]
                state["position"] += 1
                state["total_yielded"] += 1
                yield rollout

    task.batches = batches
    task.flush_gradients = lambda batch: batch.get("flush", False)

    def save_state():
        state = current["state"]
        if state is None:
            return None
        return {**state, "buffer": list(state["buffer"])}

    def load_state(state):
        restored["state"] = state

    task.save_state = save_state
    task.load_state = load_state
    return task
