"""TTS training: the Trainer/CLI path and every mlx-audio family.

Families are checked on small randomly initialized models. Where a family's
codec can be built small, the example is its own ``prepare_example`` output
for a synthetic waveform with a stand-in tokenizer; nothing downloads.
"""

import math
import re
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_map

from mlx_vlm.train import parse_args
from mlx_vlm.trainer import CoreTrainingArgs, Trainer
from mlx_vlm.trainer.asr.models import sft_example
from mlx_vlm.trainer.common.model import prepare_model_for_training
from mlx_vlm.trainer.datasets.loading import RawSplit
from mlx_vlm.trainer.tts.models import (
    FAMILIES,
    Bailingmm,
    Dramabox,
    Vibevoice,
    Voxcpm,
    dual_ar_frames,
    end_frames,
    flow_pair,
    frames_example,
    normalize_model,
)

pytest.importorskip("mlx_audio")


def config(tmp_path, iters, batch_size=2):
    return CoreTrainingArgs(
        batch_size=batch_size,
        iters=iters,
        steps_per_report=iters,
        steps_per_eval=iters,
        adapter_file=str(tmp_path / "adapters.safetensors"),
    )


SEEN = []  # (audio, text, language) a model was asked to prepare


def codes(path):
    seed = int(path.rsplit("/", 1)[-1].split(".")[0])
    return np.random.default_rng(seed).integers(1, 6, size=(3 + seed, 2))


class TinyCodecLM(nn.Module):
    """Text tokens, then frames of two codebooks."""

    training_objective = "sft"

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 16)
        self.heads = [nn.Linear(16, 8) for _ in range(2)]

    def prepare_example(self, audio, text, language="en"):
        SEEN.append((audio, text, language))
        prompt = [[int(token), 0] for token in text.split()]
        return frames_example(prompt, codes(audio))

    def __call__(self, frames):
        hidden = self.embedding(frames).sum(axis=2)
        steps = hidden.shape[1]
        # A causal running mean keeps the toy model autoregressive.
        hidden = mx.cumsum(hidden, axis=1) / mx.arange(1, steps + 1)[None, :, None]
        return [head(hidden) for head in self.heads]

    def forward_logits(self, input_ids):
        return self(input_ids)


class TinyFlow(nn.Module):
    training_objective = "flow"

    def __init__(self):
        super().__init__()
        self.text = nn.Embedding(8, 4)
        self.velocity = nn.Linear(9, 4)

    def prepare_example(self, audio, text, language="en"):
        latents = codes(audio).astype(np.float32).repeat(2, axis=1) / 5
        return {"input_ids": [int(token) for token in text.split()], "latents": latents}

    def forward_logits(self, input_ids, latents):
        x_t, t, velocity = flow_pair(latents[None])
        text = mx.broadcast_to(self.text(input_ids).mean(0), x_t.shape)
        time = mx.broadcast_to(t[:, None, None], x_t.shape[:2] + (1,))
        return self.velocity(mx.concatenate([x_t, text, time], axis=-1)), velocity


def rows(base_path=None):
    texts = ["1 2", "3", "2 1 3", "4"]
    return RawSplit(
        [{"audio": f"audio/{i}.wav", "text": text} for i, text in enumerate(texts)],
        base_path,
    )


def test_sft_trains_audio_frames_from_speech_rows(tmp_path):
    SEEN.clear()
    trainer = Trainer(
        TinyCodecLM(),
        config(tmp_path, 40),
        task="tts",
        train_dataset=rows(tmp_path),
        eval_dataset=rows(tmp_path),
        dataset_config={"language": "de"},
        optimizer=optim.Adam(learning_rate=0.05),
    )
    before = trainer.evaluate()
    assert trainer.train()["val_loss"] < before["val_loss"]
    # Every codebook entry of every audio frame is a target, prompts are not.
    assert before["val_num_tokens"] == 2 * sum(3 + i for i in range(4))
    assert SEEN[0] == (str(tmp_path / "audio/0.wav"), "1 2", "de")


def test_flow_is_selected_by_the_model(tmp_path):
    trainer = Trainer(
        TinyFlow(),
        config(tmp_path, 60),
        task="tts",
        train_dataset=rows(),
        eval_dataset=rows(),
        optimizer=optim.Adam(learning_rate=0.05),
    )
    mx.random.seed(0)
    before = trainer.evaluate()
    trainer.train()
    mx.random.seed(0)
    assert trainer.evaluate()["val_loss"] < before["val_loss"]
    assert before["val_num_frames"] == sum(3 + i for i in range(4))


def test_requested_algorithm_must_match_the_model():
    with pytest.raises(ValueError, match="trains with 'flow'"):
        Trainer(TinyFlow(), task="tts", algorithm="sft", train_dataset=rows())


def test_cli_leaves_the_objective_to_the_model():
    args, settings = parse_args(["--model", "unused", "--task", "tts"])
    assert args.algorithm is None and type(settings) is CoreTrainingArgs


def test_flow_pair_follows_either_direction():
    clean = mx.ones((2, 3, 4))
    x_t, t, velocity = flow_pair(clean)
    assert mx.allclose(x_t + (1 - t[:, None, None]) * velocity, clean).item()
    x_t, t, velocity = flow_pair(clean, noise_at_one=True)
    assert mx.allclose(x_t - t[:, None, None] * velocity, clean).item()


def test_unknown_and_untrainable_models_are_rejected():
    with pytest.raises(ValueError, match="no training normalization"):
        normalize_model(nn.Linear(2, 2))
    native = TinyFlow()
    assert normalize_model(native) is native
    reasons = {name for name, family in FAMILIES.items() if isinstance(family, str)}
    assert all(FAMILIES[name] for name in reasons)


# Every mlx-audio family, on a small random model


@dataclass
class Case:
    model: nn.Module  # as mlx-audio loads it
    example: dict  # prepare_example's output
    trained_prefix: str = ""  # core parameters the loss and adapters must reach
    scored: int = 0  # codebook columns the heads score (0: one token stream)
    train_type: str = "lora"  # "full" where projections are not Linear layers


def tokens(length, vocab, start=0, columns=0, seed=0):
    shape = (length, columns) if columns else (length,)
    return np.random.default_rng(seed).integers(start, vocab, size=shape)


TEXT = "Hello there."


class Tokens:
    """Special tokens are atomic; any other character is one small id."""

    def __init__(self, specials):
        self.specials = dict(specials)
        self.split = re.compile("(" + "|".join(map(re.escape, self.specials)) + ")")

    def encode(self, text, add_special_tokens=False):
        return [
            token
            for part in self.split.split(text)
            for token in (
                [self.specials[part]]
                if part in self.specials
                else [1 + ord(char) % 31 for char in part]
            )
        ]

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        ids = self.encode(text)
        return SimpleNamespace(input_ids=np.array([ids]) if return_tensors else ids)

    def convert_ids_to_tokens(self, token_id):
        return {v: k for k, v in self.specials.items()}[token_id]

    def get_added_vocab(self):
        return self.specials


class CharTokenizer:
    """Stands in for a Hugging Face tokenizer: one id per character."""

    def __init__(self, vocab, special=()):
        self.special = {name: vocab - 1 - i for i, name in enumerate(special)}
        self.bos_token_id = self.eos_token_id = self.special.get("<|endoftext|>")

    def tokenize(self, text):
        return list(text)

    def convert_tokens_to_ids(self, pieces):
        if isinstance(pieces, str):
            return self.special.get(pieces, 1 + ord(pieces[0]) % 40)
        return [self.convert_tokens_to_ids(piece) for piece in pieces]

    def encode(self, text, add_special_tokens=True):
        return self.convert_tokens_to_ids(self.tokenize(text))


class Codec:
    """One random frame of codes per ``hop`` samples."""

    def __init__(self, codebooks, size, hop=960):
        self.codebooks, self.size, self.hop = codebooks, size, hop

    def encode(self, wav):  # [1, samples, 1] -> [1, frames, codebooks]
        shape = (1, wav.shape[1] // self.hop, self.codebooks)
        return mx.array(np.random.default_rng(0).integers(0, self.size, shape))

    def encode_audio(self, wav, sample_rate=None, num_quantizers=None):
        return self.encode(mx.array(wav).reshape(1, -1, 1))[0]


def wav(seconds, rate=24000):
    return mx.array(np.random.default_rng(1).uniform(-0.5, 0.5, int(seconds * rate)))


def synthetic_wav(rate, seconds):
    """A short noisy tone as a 16-bit mono file."""
    path = Path(tempfile.mkdtemp()) / "speech.wav"
    steps = np.arange(int(rate * seconds)) / rate
    noise = np.random.default_rng(0).normal(size=steps.size)
    signal = np.clip(0.3 * np.sin(2 * np.pi * 220 * steps) + 0.05 * noise, -1, 1)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes((signal * 32767).astype(np.int16).tobytes())
    return str(path)


def tiny_dac(codebooks, size):
    from mlx_audio.codec.models.descript import DAC

    return DAC(
        encoder_dim=4,
        encoder_rates=[2, 4, 8, 8],
        latent_dim=8,
        decoder_dim=16,
        decoder_rates=[8, 8, 4, 2],
        n_codebooks=codebooks,
        codebook_size=size,
        codebook_dim=4,
    )


def qwen3_config():
    return dict(
        model_type="qwen3",
        hidden_size=16,
        num_hidden_layers=1,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        vocab_size=64,
        max_position_embeddings=512,
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )


def model_example(model, audio):
    return normalize_model(model).prepare_example(audio, TEXT, "en")


# Codec language models


def llama():
    from mlx_audio.lm.models.llama import Model, ModelArgs

    model = Model(
        ModelArgs(
            model_type="llama",
            hidden_size=16,
            num_hidden_layers=1,
            intermediate_size=32,
            num_attention_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=32,
        )
    )
    return Case(model, sft_example(tokens(5, 16), tokens(9, 32, 16)), "model.layers")


def rumik_oss():
    from mlx_audio.tts.models.rumik_oss import Model, ModelConfig

    model = Model(
        ModelConfig(
            model_type="rumik_oss",
            hidden_size=16,
            head_dim=8,
            num_hidden_layers=2,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=48,
            logit_scale=1.0,
            sliding_window_pattern=2,
            codebook_size=4,
            first_unit_id=8,
            audio_end_token_id=40,
        )
    )
    units = 8 + tokens(5, 4, columns=8) * 8 + np.arange(8)
    return Case(
        model, sft_example(tokens(6, 8), [*units.reshape(-1), 40]), "model.layers"
    )


def spark():
    from mlx_audio.tts.models.spark.spark import Model, ModelConfig

    model = Model(
        ModelConfig(
            hidden_size=16,
            num_hidden_layers=1,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=64,
        )
    )
    return Case(model, sft_example(tokens(40, 32), tokens(12, 64, 32)), "model.layers")


def t3_inputs(text_vocab, speech_vocab):
    # [BOS, speech tokens, EOS] with BOS and EOS the last two speech ids.
    speech = [speech_vocab - 2, *tokens(8, speech_vocab - 2), speech_vocab - 1]
    return sft_example(
        speech[:1],
        speech[1:],
        text_ids=tokens(6, text_vocab, seed=1),
        speaker=np.random.default_rng(2).normal(size=8).astype(np.float32),
        prompt_ids=tokens(4, speech_vocab - 2, seed=3),
    )


def chatterbox():
    from mlx_audio.tts.models.chatterbox.chatterbox import Model
    from mlx_audio.tts.models.chatterbox.config import LLAMA_CONFIGS, T3Config
    from mlx_audio.tts.models.chatterbox.t3 import T3

    LLAMA_CONFIGS["tiny"] = dict(
        LLAMA_CONFIGS["Llama_520M"],
        vocab_size=8,
        hidden_size=16,
        num_hidden_layers=1,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    hp = T3Config(
        text_tokens_dict_size=32,
        speech_tokens_dict_size=24,
        start_speech_token=22,
        stop_speech_token=23,
        max_text_tokens=16,
        max_speech_tokens=16,
        llama_config_name="tiny",
        speaker_embed_size=8,
        use_perceiver_resampler=False,  # the Perceiver hard-codes 1024 channels
    )
    # The real constructor builds the full S3Gen vocoder and voice encoder.
    model = Model.__new__(Model)
    nn.Module.__init__(model)
    model.t3 = T3(hp)
    return Case(model, t3_inputs(32, 24), "tfmr.model.layers")


def chatterbox_turbo():
    import mlx_audio.tts.models.chatterbox_turbo.models.t3.t3 as t3
    from mlx_audio.tts.models.chatterbox_turbo import Model, T3Config
    from mlx_audio.tts.models.chatterbox_turbo.models.t3 import GPT2Config, t3_config

    # T3 always builds GPT-2 medium; shrink it while the tiny model is built.
    tiny = GPT2Config(vocab_size=8, n_positions=64, n_embd=16, n_layer=1, n_head=2)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(t3, "create_gpt2_config", lambda: tiny)
        patch.setitem(t3_config.GPT2_MEDIUM_CONFIG, "hidden_size", 16)
        core = t3.T3(
            T3Config(
                text_tokens_dict_size=32,
                speech_tokens_dict_size=24,
                start_speech_token=22,
                stop_speech_token=23,
                speaker_embed_size=8,
            )
        )
    model = Model.__new__(Model)
    nn.Module.__init__(model)
    model.t3 = core
    return Case(model, t3_inputs(32, 24), "tfmr.h")


def outetts():
    from mlx_audio.tts.models.outetts.outetts import Model

    # The real constructor downloads the tokenizer.
    model = Model.__new__(Model)
    nn.Module.__init__(model)
    model.model = llama().model
    return Case(
        model, sft_example(tokens(5, 16), tokens(9, 32, 16)), "model.model.layers"
    )


# Depth decoders


def sesame():
    from mlx.nn import Module
    from mlx_audio.tts.models.sesame.sesame import Model, SesameModel

    llama = dict(
        attention_bias=False,
        attention_dropout=0.0,
        head_dim=8,
        hidden_act="silu",
        initializer_range=0.02,
        intermediate_size=32,
        max_position_embeddings=64,
        mlp_bias=False,
        num_attention_heads=2,
        num_hidden_layers=1,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        rope_scaling={"factor": 1.0, "rope_type": "default"},
        rope_theta=10000,
        use_cache=True,
    )
    core = SesameModel(
        dict(
            llama,
            model_type="csm",
            backbone_flavor=None,
            decoder_flavor=None,
            text_vocab_size=32,
            audio_vocab_size=16,
            audio_num_codebooks=4,
            hidden_size=16,
            vocab_size=16,
            depth_decoder_config=dict(
                llama,
                backbone_hidden_size=16,
                hidden_size=16,
                model_type="csm_depth",
                num_codebooks=4,
                vocab_size=16,
            ),
        )
    )
    core.audio_head = mx.random.normal(core.audio_head.shape) * 0.1
    # The real constructor downloads Mimi and a tokenizer.
    model = Model.__new__(Model)
    Module.__init__(model)
    model.model = core
    text, audio = tokens(4, 32, columns=5), tokens(6, 16, columns=5)
    text[:, :4], audio[:, 4] = 0, 0
    frames = np.concatenate([text, audio])
    frame_mask = np.zeros(frames.shape, dtype=bool)
    frame_mask[:4, 4], frame_mask[4:, :4] = True, True
    completion = np.zeros(frames.shape, dtype=np.int32)
    completion[4:, :4] = 1
    example = dict(input_ids=frames, completion_mask=completion, frame_mask=frame_mask)
    return Case(model, example, "decoder.layers", scored=4)


SMALL = dict(num_attention_heads=2, num_key_value_heads=1, head_dim=8)


def breeze_tts():
    from mlx_audio.tts.models.breeze_tts.breeze_tts import Model
    from mlx_audio.tts.models.breeze_tts.config import ModelConfig

    layers = dict(SMALL, hidden_size=16, intermediate_size=32, num_hidden_layers=1)
    model = Model(
        ModelConfig.from_dict(
            dict(
                layers,
                num_codebooks=4,
                vocab_size=11,
                codec_config={"codebook_size": 8},
                text_vocab_size=32,
                depth_decoder_config=layers,
                text_encoder_config=dict(layers, vocab_size=32, sliding_window=8),
            )
        )
    )
    head = model.depth_decoder.codebooks_head
    head.weight = mx.random.normal(head.weight.shape) * 0.1  # zeros until loaded
    example = end_frames(
        4, tokens(6, 8, columns=4), 11, prompt=np.ones((4, 16), np.float32)
    )
    return Case(model, example, "parts.depth_decoder", scored=4)


def qwen3_tts():
    from mlx_audio.tts.models.qwen3_tts.config import (
        ModelConfig,
        Qwen3TTSSpeakerEncoderConfig,
        Qwen3TTSTalkerCodePredictorConfig,
        Qwen3TTSTalkerConfig,
    )
    from mlx_audio.tts.models.qwen3_tts.qwen3_tts import Model

    small = dict(SMALL, intermediate_size=32, num_hidden_layers=1, num_code_groups=4)
    predictor = Qwen3TTSTalkerCodePredictorConfig(vocab_size=8, hidden_size=16, **small)
    talker = Qwen3TTSTalkerConfig(
        code_predictor_config=predictor,
        vocab_size=24,
        hidden_size=24,  # differs from the code predictor, as in larger models
        text_hidden_size=16,
        text_vocab_size=32,
        rope_scaling={"interleaved": True, "mrope_section": [2, 1, 1]},
        codec_eos_token_id=16,
        **small,
    )
    model = Model(
        ModelConfig(
            talker_config=talker,
            speaker_encoder_config=Qwen3TTSSpeakerEncoderConfig(
                enc_dim=24,
                enc_channels=[8, 8, 8, 8, 24],
                enc_attention_channels=8,
                enc_res2net_scale=2,
                enc_se_channels=8,
            ),
        )
    )
    prompt = mx.random.normal((5, 24)) * 0.1
    pad = mx.random.normal((1, 24)) * 0.1
    example = end_frames(5, tokens(6, 8, columns=4), 16, prompt=prompt, pad=pad)
    return Case(model, example, "parts.talker.code_predictor", scored=4)


def arktts(slow_backbone="arktts"):
    from mlx_audio.tts.models.arktts.arktts import ArkttsModel, Model, ModelConfig

    config = ModelConfig(
        vocab_size=64,
        dim=16,
        n_layer=1,
        n_head=2,
        n_local_heads=1,
        head_dim=8,
        intermediate_size=32,
        max_seq_len=64,
        codebook_size=8,
        num_codebooks=4,
        semantic_begin_id=48,
        semantic_end_id=55,
        n_fast_layer=1,
        fast_dim=16,
        fast_n_head=2,
        fast_n_local_heads=1,
        fast_head_dim=8,
        fast_intermediate_size=32,
        eos_token_id=5,
        slow_backbone=slow_backbone,
        mamba_d_ssm=16,
        mamba_n_heads=2,
        mamba_d_head=8,
        mamba_d_state=8,
        mamba_chunk_size=8,
    )
    # The real constructor builds the full-size 44.1 kHz codec.
    model = Model.__new__(Model)
    nn.Module.__init__(model)
    model.config, model.model = config, ArkttsModel(config)
    prompt, codes = tokens(5, 48, 6), tokens(6, 8, columns=4).T
    rows, _ = model.model._prepare_prompt([prompt], [[5]], codes[None], [6])
    rows = np.asarray(rows[0]).T
    targets = rows[:, 0]
    if model.config.uses_falcon_slow:
        targets = np.where(targets == 5, 8, rows[:, 1])
    return Case(model, dual_ar_frames(rows, 5, targets), "fast_layers", scored=4)


def arktts_falcon():
    return arktts("falcon_h1")


def fish_qwen3_omni():
    from mlx_audio.tts.models.fish_qwen3_omni.config import (
        FishAudioDecoderConfig,
        FishTextConfig,
        ModelConfig,
    )
    from mlx_audio.tts.models.fish_qwen3_omni.fish_speech import Model

    small = dict(n_head=2, n_local_heads=1, head_dim=8, dim=16, intermediate_size=32)
    model = Model(
        ModelConfig(
            eos_token_id=5,
            semantic_start_token_id=48,
            semantic_end_token_id=55,
            text_config=FishTextConfig(vocab_size=64, n_layer=1, **small),
            audio_decoder_config=FishAudioDecoderConfig(
                vocab_size=8, n_layer=1, num_codebooks=4, **small
            ),
        )
    )
    codes = tokens(6, 8, columns=4)
    rows = np.zeros((12, 5), dtype=np.int32)
    rows[:5, 0], rows[5:11, 0], rows[5:11, 1:], rows[11, 0] = (
        tokens(5, 48),
        codes[:, 0] + 48,
        codes,
        5,
    )
    return Case(model, dual_ar_frames(rows, 5, rows[:, 0]), "fast_layers", scored=4)


def fish_drama3(experts=0):
    from mlx_audio.tts.models.fish_drama3.backbone import FIXED_TEXT_SETTINGS
    from mlx_audio.tts.models.fish_drama3.config import ModelConfig, TowerConfig
    from mlx_audio.tts.models.fish_drama3.drama3 import Model

    text = dict(
        FIXED_TEXT_SETTINGS,
        **SMALL,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        rms_norm_eps=1e-6,
        vocab_size=64,
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=32,  # the Metal kernel (eval mode) needs 32+
        linear_value_head_dim=8,
        num_experts=experts,
        num_experts_per_tok=1,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        rope_parameters={"rope_type": "default", "rope_theta": 1e4},
    )
    tower = TowerConfig(
        dim=16,
        n_head=2,
        n_local_heads=1,
        head_dim=8,
        intermediate_size=32,
        vocab_size=8,
        num_codebooks=4,
        shared_enrichment_layers=1,
        vq_backbone_codebooks=1,
        rotary_percent=0.5,
    )
    model = Model(
        ModelConfig(
            text_config=text,
            audio_decoder_config=tower,
            semantic_start_token_id=48,
            semantic_end_token_id=55,
            eos_token_id=5,
        )
    )
    codes = tokens(6, 8, columns=4)
    rows = np.zeros((12, 5), dtype=np.int32)
    rows[:5, 0], rows[5:11, 0], rows[5:11, 1:], rows[11, 0] = (
        tokens(5, 48),
        codes[:, 0] + 48,
        codes,
        5,
    )
    targets = np.concatenate([rows[:5, 0], codes[:, 0], [8]])
    return Case(model, dual_ar_frames(rows, 5, targets), "parts.tower", scored=4)


def moss_tts_nano():
    from mlx_audio.tts.models.moss_tts_nano.moss_tts_nano import Model, ModelConfig

    model = Model(
        ModelConfig.from_dict(
            dict(
                gpt2_config=dict(
                    vocab_size=32, n_embd=16, n_layer=1, n_head=2, n_inner=32
                ),
                n_vq=4,
                audio_vocab_size=8,
            )
        )
    )
    config = model.config
    rows = [
        model._build_text_rows([int(i) for i in tokens(5, 32, 10)]),
        model._build_text_rows([config.audio_start_token_id]),
        model._build_audio_prefix_rows(
            mx.array(tokens(6, 8, columns=4)), config.audio_assistant_slot_token_id
        ),
        model._build_text_rows([config.audio_end_token_id]),
    ]
    frames = np.concatenate([np.asarray(row) for row in rows])
    completion = np.zeros(frames.shape, dtype=np.int32)
    completion[6:], completion[-1, 1:] = 1, 0
    example = dict(input_ids=frames, completion_mask=completion)
    return Case(model, example, "local_transformer", scored=5)


# Parallel codebooks


MOSS_IDS = dict(
    audio_user_slot_token_id=50,
    audio_assistant_gen_slot_token_id=51,
    audio_assistant_delay_slot_token_id=52,
    audio_start_token_id=53,
    audio_end_token_id=54,
    pad_token_id=55,
    im_start_token_id=56,
    im_end_token_id=57,
)


def moss(trained="parts.lm_heads", **variant):
    from mlx_audio.tts.models.moss_tts import Model, ModelConfig

    model = Model(
        ModelConfig.from_dict(
            dict(
                language_config=qwen3_config(),
                n_vq=3,
                audio_vocab_size=16,
                audio_pad_code=16,
                **MOSS_IDS,
                **variant,
            )
        )
    )
    names = ["user_slot", "gen_slot", "delay_slot", "audio_start", "audio_end"]
    specials = {f"<{name}>": 50 + index for index, name in enumerate(names)}
    model.tokenizer = Tokens(
        {**specials, "<pad>": 55, "<|im_start|>": 56, "<|im_end|>": 57}
    )
    model.audio_tokenizer = Codec(3, 16)
    example = model_example(model, wav(0.2))
    return Case(model, example, trained, scored=4)


def moss_tts():
    return moss()


def moss_tts_legacy_local():
    return moss(
        "parts.local_transformer",
        additional_mlp_ffn_hidden_size=32,
        local_ffn_hidden_size=32,
        local_hidden_size=8,
        local_num_layers=1,
    )


def moss_tts_v15_local():
    gpt2 = dict(n_embd=16, n_head=2, n_inner=32, activation_function="silu")
    return moss(
        "parts.local_transformer",
        model_type="moss_tts_local",
        gpt2_config=gpt2,
        audio_pad_token_id=16,
        local_text_head_mode="binary",
    )


def higgs_audio():
    from mlx_audio.tts.models.higgs_audio.config import HiggsTextConfig
    from mlx_audio.tts.models.higgs_audio.model import Model, ModelConfig

    text = HiggsTextConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=32,
        vocab_size=64,
        rope_scaling=None,
    )
    model = Model(
        ModelConfig(
            text_config=text,
            audio_num_codebooks=3,
            audio_codebook_size=16,
            audio_stream_bos_id=16,
            audio_stream_eos_id=17,
            audio_dual_ffn_layers=[0],
        )
    )
    names = [
        "begin_of_text",
        "start_header_id",
        "end_header_id",
        "eot_id",
        "audio_out_bos",
    ]
    model._tokenizer = Tokens({f"<|{name}|>": 40 + i for i, name in enumerate(names)})
    model._codec = Codec(3, 16)
    return Case(model, model_example(model, wav(0.2)), "layers", scored=3)


def higgs_audio_v3():
    from mlx_audio.tts.models.higgs_audio_v3.config import HiggsAudioV3TextConfig
    from mlx_audio.tts.models.higgs_audio_v3.model import Model, ModelConfig
    from mlx_audio.tts.models.higgs_audio_v3.prompt import HiggsAudioV3PromptBuilder

    text = HiggsAudioV3TextConfig(**qwen3_config())
    model = Model(
        ModelConfig(
            text_config=text,
            audio_num_codebooks=3,
            audio_codebook_size=18,
            audio_boc_token_id=16,
            audio_eoc_token_id=17,
        )
    )
    names = ["tts", "ref_audio", "text", "audio"]
    tokenizer = Tokens({f"<|{name}|>": 40 + i for i, name in enumerate(names)})
    model._prompt_builder = HiggsAudioV3PromptBuilder(tokenizer)
    model._codec = Codec(3, 16)
    # The reference encoder pads clips to a second: 25 frames.
    return Case(model, model_example(model, wav(0.2)), "backbone.layers", scored=3)


def dia():
    from mlx_audio.tts.models.dia.config import DiaConfig
    from mlx_audio.tts.models.dia.dia import Model
    from mlx_audio.tts.models.dia.layers import DiaModel

    settings = DiaConfig.load_dict(
        {
            "model": {
                "encoder": dict(
                    n_layer=1, n_embd=16, n_hidden=32, n_head=2, head_dim=8
                ),
                "decoder": dict(
                    n_layer=1,
                    n_embd=16,
                    n_hidden=32,
                    gqa_query_heads=2,
                    kv_heads=1,
                    gqa_head_dim=8,
                    cross_query_heads=2,
                    cross_head_dim=8,
                ),
                "src_vocab_size": 256,
                "tgt_vocab_size": 19,
            },
            "training": {"dtype": "float32"},
            "data": dict(
                text_length=128,
                audio_length=128,
                channels=3,
                audio_eos_value=16,
                audio_pad_value=17,
                audio_bos_value=18,
                delay_pattern=[0, 1, 2],
            ),
        }
    )
    # The real constructor downloads the DAC codec.
    model = Model.__new__(Model)
    nn.Module.__init__(model)
    model.config, model.model = settings, DiaModel(settings)
    # Its projections start at zero.
    model.model.update(
        tree_map(
            lambda p: p if p.any().item() else mx.random.normal(p.shape) * 0.2,
            model.model.parameters(),
        )
    )
    model.dac_model = tiny_dac(3, 16)
    example = model_example(model, wav(0.1, 44100))
    return Case(model, example, "decoder.layers", scored=3, train_type="full")


def zonos2():
    from mlx_audio.tts.models.zonos2.config import Zonos2Config
    from mlx_audio.tts.models.zonos2.model import Model

    model = Model(
        Zonos2Config(
            n_layers=1,
            dim=16,
            head_dim=4,
            n_kv_heads=2,
            ffn_dim_multiplier=1.0,
            multiple_of=8,
            n_codebooks=2,
            text_vocab=519,
            speaker_enabled=False,
            speaker_background_token_enabled=False,
            accurate_mode_token_enabled=False,
            moe_n_experts=1,
        )
    )
    model._dac = tiny_dac(2, 16)
    return Case(model, model_example(model, wav(0.1, 44100)), "layers", scored=2)


def omnivoice():
    from mlx_audio.tts.models.omnivoice.config import OmniVoiceConfig
    from mlx_audio.tts.models.omnivoice.omnivoice import Model

    model = Model(
        OmniVoiceConfig(
            audio_vocab_size=17,
            audio_mask_id=16,
            num_audio_codebook=3,
            llm_config=qwen3_config(),
        )
    )
    names = ["denoise", "lang_start", "lang_end", "instruct_start", "instruct_end"]
    names += ["text_start", "text_end"]
    model.text_tokenizer = Tokens({f"<|{n}|>": 40 + i for i, n in enumerate(names)})
    model.audio_tokenizer = Codec(3, 16)
    return Case(model, model_example(model, wav(0.2)), "layers")


# Flow and diffusion


def longcat_audiodit():
    from mlx_audio.tts.models.longcat_audiodit.config import (
        ModelConfig,
        TextEncoderConfig,
        VaeConfig,
    )
    from mlx_audio.tts.models.longcat_audiodit.longcat_audiodit import Model

    model = Model(
        ModelConfig(
            dit_dim=16,
            dit_depth=2,
            dit_heads=2,
            dit_ff_mult=2.0,
            dit_text_dim=8,
            repa_dit_layer=1,
            latent_dim=4,
            latent_hop=8,
            vae_config=VaeConfig(
                channels=4,
                c_mults=[1, 2],
                strides=[2, 4],
                latent_dim=4,
                encoder_latent_dim=8,
                downsampling_ratio=8,
            ),
            text_encoder_config=TextEncoderConfig(
                vocab_size=32,
                d_model=8,
                d_kv=4,
                d_ff=16,
                num_layers=1,
                num_heads=2,
                relative_attention_num_buckets=8,
                relative_attention_max_distance=16,
            ),
        )
    )
    # The VAE encodes a waveform the way prepare_example does.
    latents = model.encode_prompt_audio(mx.random.normal((1, 160)))[0][0]
    example = dict(input_ids=tokens(5, 32), latents=latents)
    return Case(model, example, "blocks")


def echo_tts():
    from mlx_audio.tts.models.echo_tts.config import EchoDiTConfig, ModelConfig
    from mlx_audio.tts.models.echo_tts.echo_tts import Model

    model = Model(
        ModelConfig(
            dit=EchoDiTConfig(
                latent_size=8,
                model_size=32,
                num_layers=2,
                num_heads=4,
                intermediate_size=64,
                text_model_size=32,
                text_num_layers=1,
                text_num_heads=4,
                text_intermediate_size=64,
                speaker_patch_size=2,
                speaker_model_size=32,
                speaker_num_layers=1,
                speaker_num_heads=4,
                speaker_intermediate_size=64,
                timestep_embed_size=16,
                adaln_rank=8,
            )
        )
    )
    # The byte-level prompt is the model's own; the Fish S1 codec downloads.
    ids, _, _ = model._prepare_text("Hi there.")
    example = dict(input_ids=np.array(ids[0]), latents=np.random.randn(9, 8))
    return Case(model, example, "blocks")


def irodori_tts():
    from mlx_audio.tts.models.irodori_tts.config import IrodoriDiTConfig, ModelConfig
    from mlx_audio.tts.models.irodori_tts.irodori_tts import Model

    model = Model(
        ModelConfig(
            dit=IrodoriDiTConfig(
                latent_dim=4,
                model_dim=16,
                num_layers=2,
                num_heads=2,
                mlp_ratio=2.0,
                text_vocab_size=32,
                text_dim=8,
                text_layers=1,
                text_heads=2,
                speaker_dim=8,
                speaker_layers=1,
                speaker_heads=2,
                timestep_embed_dim=8,
                adaln_rank=4,
            )
        )
    )
    example = dict(input_ids=tokens(6, 32), latents=np.random.randn(10, 4))
    return Case(model, example, "blocks")


def dramabox():
    from mlx_audio.tts.models.dramabox.audio_vae import AudioVAE
    from mlx_audio.tts.models.dramabox.config import ModelConfig
    from mlx_audio.tts.models.dramabox.dramabox import Model
    from mlx_audio.tts.models.dramabox.transformer import AudioOnlyLTXModel

    # The constructor builds the full vocoder, and Gemma 3 12B downloads, so
    # only the DiT and the (fixed-size) mel VAE are attached.
    model = Model.__new__(Model)
    nn.Module.__init__(model)
    model.config = ModelConfig.from_dict(
        dict(
            transformer=dict(
                num_layers=2,
                audio_num_attention_heads=2,
                audio_attention_head_dim=8,
                audio_cross_attention_dim=16,
            )
        )
    )
    model.transformer = AudioOnlyLTXModel(model.config.transformer)
    model.audio_vae = AudioVAE()
    context = mx.random.normal((1, 8, 16))
    model._encode_prompt_contexts = lambda prompts, *_: [(context, None)]
    example = Dramabox.prepare_example(model, synthetic_wav(16000, 0.5), "Hi there.")
    assert example["latents"].shape == (13, 128)
    return Case(model, example, "transformer_blocks")


def voxcpm_args(version):
    lm = dict(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        vocab_size=128,
        rope_short_factor=[1.0] * 4,
        rope_long_factor=[1.0] * 4,
        original_max_position_embeddings=256,
        max_position_embeddings=256,
    )
    small = dict(hidden_dim=16, ffn_dim=32, num_heads=2, num_layers=1)
    vae = dict(
        encoder_dim=4,
        encoder_rates=[2, 2],
        latent_dim=8,
        decoder_dim=8,
        decoder_rates=[2, 2],
        sample_rate=16000,
    )
    if version == 2:
        vae.update(out_sample_rate=16000, cond_dim=4)
    return dict(
        lm_config=lm,
        encoder_config=small,
        dit_config=dict(small),
        audio_vae_config=vae,
        patch_size=2,
        feat_dim=8,
        scalar_quantization_latent_dim=8,
        residual_lm_num_layers=1,
    )


def voxcpm(version=1):
    if version == 2:
        from mlx_audio.tts.models.voxcpm2.config import ModelArgs
        from mlx_audio.tts.models.voxcpm2.voxcpm2 import Model
    else:
        from mlx_audio.tts.models.voxcpm.config import ModelArgs
        from mlx_audio.tts.models.voxcpm.voxcpm import Model

    model = Model(ModelArgs.from_dict(voxcpm_args(version)))
    model.tokenizer = CharTokenizer(128)
    example = Voxcpm.prepare_example(model, synthetic_wav(16000, 0.02), "Hi.")
    assert example["input_ids"][-1] == 101 and example["patches"].shape[1:] == (2, 8)
    return Case(model, example, "feat_decoder")


def voxcpm2():
    return voxcpm(version=2)


def bailing_config(moe):
    llm = dict(
        model_type="bailing_moe" if moe else "qwen2",
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=2,
        rms_norm_eps=1e-6,
        vocab_size=64,
        rope_theta=10000.0,
        max_position_embeddings=256,
    )
    if moe:
        llm.update(
            moe_intermediate_size=8,
            num_experts=4,
            num_shared_experts=1,
            norm_topk_prob=True,
            num_experts_per_tok=2,
            # mlx-audio's Ming expert router takes no stop_gradient on its
            # top-k indices, so no MoE layer can be differentiated yet.
            first_k_dense_replace=2,
            rope_scaling={"type": "3d", "mrope_section": [2, 1, 1]},
        )
    codec = dict(
        model_type="qwen2",
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=1,
        rms_norm_eps=1e-6,
        vocab_size=4,
        rope_theta=10000.0,
    )
    return dict(
        llm_config=llm,
        audio_tokenizer_config=dict(
            sample_rate=200,  # 16-sample hops: 12.5 latent frames per second
            enc_kwargs=dict(backbone=codec, input_dim=16, hop_size=16, latent_dim=4),
            dec_kwargs=dict(backbone=codec, output_dim=16, latent_dim=4),
        ),
        ditar_config=dict(
            patch_size=2, history_patch_size=3, hidden_size=16, depth=1, num_heads=2
        ),
        aggregator_config=dict(hidden_size=16, depth=1, num_heads=2),
    )


def bailingmm(moe=True):
    from mlx_audio.tts.models.bailingmm.bailingmm import Model
    from mlx_audio.tts.models.dense.dense import Model as Dense

    model = (Model if moe else Dense)(bailing_config(moe))
    model.tokenizer = CharTokenizer(64)
    example = Bailingmm.prepare_example(model, synthetic_wav(200, 0.7), "Hi.")
    assert example["patches"].shape == (5, 2, 4)
    return Case(model, example, "parts.flowloss")


def dense():
    return bailingmm(moe=False)


def vibevoice():
    from mlx_audio.tts.models.vibevoice.config import (
        AcousticTokenizerConfig,
        DiffusionHeadConfig,
        ModelConfig,
        Qwen2DecoderConfig,
        SemanticTokenizerConfig,
    )
    from mlx_audio.tts.models.vibevoice.vibevoice import Model

    encoder = dict(encoder_n_filters=2, encoder_ratios=[2, 2], encoder_depths="1-1-1")
    model = Model(
        ModelConfig(
            model_type="vibevoice",
            acoustic_vae_dim=4,
            semantic_vae_dim=8,
            decoder_config=Qwen2DecoderConfig(
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=1,
                vocab_size=64,
            ),
            diffusion_head_config=DiffusionHeadConfig(
                hidden_size=16, head_layers=1, head_ffn_ratio=2, latent_size=4
            ),
            acoustic_tokenizer_config=AcousticTokenizerConfig(
                vae_dim=4, decoder_ratios=[2, 2], decoder_depths="1-1-1", **encoder
            ),
            semantic_tokenizer_config=SemanticTokenizerConfig(vae_dim=8, **encoder),
        )
    )
    special = ("<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|endoftext|>")
    model.tokenizer = CharTokenizer(64, special)
    model._resolve_non_streaming_token_ids()
    model.speech_scaling_factor = mx.array(2.0)
    example = Vibevoice.prepare_example(model, synthetic_wav(24000, 0.0005), "Hi.")
    assert example["latents"].shape == (3, 4) and example["semantic"].shape == (3, 8)
    return Case(model, example, "parts.prediction_head")


CASES = {
    builder.__name__: builder
    for builder in (
        llama,
        rumik_oss,
        spark,
        chatterbox,
        chatterbox_turbo,
        outetts,
        sesame,
        breeze_tts,
        qwen3_tts,
        arktts,
        arktts_falcon,
        fish_qwen3_omni,
        fish_drama3,
        moss_tts_nano,
        moss_tts,
        moss_tts_legacy_local,
        moss_tts_v15_local,
        higgs_audio,
        higgs_audio_v3,
        dia,
        zonos2,
        omnivoice,
        longcat_audiodit,
        echo_tts,
        irodori_tts,
        dramabox,
        voxcpm,
        voxcpm2,
        bailingmm,
        dense,
        vibevoice,
    )
}


def test_every_trainable_family_has_a_random_model():
    trainable = {
        name for name, family in FAMILIES.items() if not isinstance(family, str)
    }
    # qwen3 shares Orpheus's adapter with llama; some families have a case per
    # checkpoint variant.
    assert trainable - {"qwen3"} <= set(CASES)


def _arrays(example):
    return {key: mx.array(value) for key, value in example.items()}


@pytest.mark.parametrize("family", sorted(CASES))
def test_family_is_causal_reaches_the_core_and_trains(family, tmp_path):
    mx.random.seed(0)
    check_family(CASES[family](), tmp_path)


def check_family(case, tmp_path):
    """Logits are causal, gradients and adapters reach the core, and training
    lowers the loss.

    Masked prediction (``forward_logits`` returns logits and labels) attends
    both ways, so it skips the causality check.
    """
    model = normalize_model(case.model)
    example = _arrays(case.example)
    inputs = {k: v for k, v in example.items() if k != "completion_mask"}
    if model.training_objective == "sft":
        inputs["input_ids"] = ids = inputs["input_ids"][None]
        logits = model.forward_logits(**inputs)

    if model.training_objective == "sft" and not isinstance(logits, tuple):
        inputs.pop("input_ids")
        heads = logits if isinstance(logits, list) else [logits]
        assert all(head.shape[:2] == ids.shape[:2] for head in heads)
        # Teacher forcing: the last scored entry of the last token or frame
        # must not change any earlier position's logits.
        index = (0, -1) if ids.ndim == 2 else (0, -1, case.scored - 1)
        changed = ids.at[index].add(1)
        again = model.forward_logits(input_ids=changed, **inputs)
        again = again if isinstance(again, list) else [again]
        for before, after in zip(heads, again):
            assert mx.allclose(before[:, :-1], after[:, :-1], atol=1e-4).item()
        inputs["input_ids"] = ids

    def total(m):
        output = m.forward_logits(**inputs)
        output = output[0] if isinstance(output, tuple) else output
        heads = output if isinstance(output, list) else [output]
        return sum(head.astype(mx.float32).sum() for head in heads)

    _, grads = nn.value_and_grad(model, total)(model)
    assert any(
        mx.abs(gradient).sum().item() > 0
        for name, gradient in tree_flatten(grads)
        if name.startswith(case.trained_prefix)
    )

    data = [case.example, case.example]
    model = prepare_model_for_training(model, train_type=case.train_type)
    trained = tree_flatten(model.trainable_parameters())
    assert any(name.startswith(case.trained_prefix) for name, _ in trained)
    model.train()
    trainer = Trainer(
        model,
        config(tmp_path, 15),
        task="tts",
        train_dataset=data,
        eval_dataset=data,
        prepared=True,
        optimizer=optim.Adam(learning_rate=3e-3),
    )
    mx.random.seed(1)
    before = trainer.evaluate()["val_loss"]
    trainer.train()
    mx.random.seed(1)
    after = trainer.evaluate()["val_loss"]
    assert math.isfinite(after) and after < before


@pytest.mark.parametrize("family", ["moss_tts_legacy_local", "moss_tts_v15_local"])
def test_local_heads_see_only_earlier_entries_of_the_next_frame(family):
    model = normalize_model(CASES[family]().model)
    ids = mx.array(model.prepare_example(wav(0.2), TEXT)["input_ids"])[None]
    before = model.forward_logits(ids)
    for column in range(ids.shape[2]):
        after = model.forward_logits(ids.at[0, -2, column].add(1))
        for head, (a, b) in enumerate(zip(before, after)):
            assert head > column or mx.allclose(a[:, -3], b[:, -3]).item()


def test_examples_follow_the_generation_layout():
    # Higgs v2: frame 0 is all BOS, the last all EOS; only each first EOS scores.
    example = higgs_audio().example
    rows, mask = example["input_ids"], example["completion_mask"]
    frames, scored = rows[rows[:, -1] == -100, :-1], mask[rows[:, -1] == -100, :-1]
    assert (frames[0] == 16).all() and (frames[-1] == 17).all()
    assert mask[rows[:, -1] != -100].sum() == 0 and mask[:, -1].sum() == 0
    assert (scored[0] == 0).all() and (scored[frames == 17] == 1).sum() == 3
    # Dia: a BOS frame, then each channel's codes after its delay; channel 0's
    # EOS is the only end code generation does not write itself.
    example = dia().example
    frames, mask = example["input_ids"], example["completion_mask"]
    assert (frames[0] == 18).all() and mask[0].sum() == 0
    assert frames[1, 1] == 18 and frames[-1, 2] == 16 and frames[-1, 0] == 17
    assert mask[frames == 16].tolist() == [1, 0, 0]
    # MOSS delay: targets run from <audio_start> to <|im_end|>.
    example = moss_tts().example
    rows, mask = example["input_ids"], example["completion_mask"]
    first = np.flatnonzero(mask[:, 0])[0]
    assert rows[first, 0] == 53 and rows[-1, 0] == 57 and mask[-1, 0] == 1
    assert not mask[:, 1:][rows[:, 1:] == 16].any()


@pytest.mark.parametrize(
    "family, key",
    [
        ("voxcpm", "patches"),
        ("voxcpm2", "patches"),
        ("bailingmm", "patches"),
        ("dense", "patches"),
        ("vibevoice", "latents"),
    ],
)
def test_patches_are_predicted_from_earlier_patches_only(family, key):
    """Changing patch k onwards leaves every earlier patch's prediction."""
    case = CASES[family]()
    model = normalize_model(case.model)
    example = {name: mx.array(value) for name, value in case.example.items()}
    k = example[key].shape[0] // 2
    changed = dict(example, **{key: example[key].at[k:].add(1.0)})
    mx.random.seed(3)
    before = model.forward_logits(**example)
    mx.random.seed(3)
    after = model.forward_logits(**changed)
    assert mx.allclose(before[0][:k], after[0][:k], atol=1e-5).item()
    assert not mx.allclose(before[0][k:], after[0][k:], atol=1e-5).item()


def test_streaming_vibevoice_is_untrainable():
    from mlx_audio.tts.models.vibevoice.config import ModelConfig
    from mlx_audio.tts.models.vibevoice.vibevoice import Model

    model = Model.__new__(Model)
    nn.Module.__init__(model)
    model.config = ModelConfig(model_type="vibevoice_streaming")
    with pytest.raises(ValueError, match="no acoustic encoder"):
        normalize_model(model)
