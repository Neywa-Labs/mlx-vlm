"""Attach one training interface to loaded mlx-audio text-to-speech models.

The interface is the one speech recognition uses (``asr.models``):

- ``training_objective``: "sft" (next-token cross-entropy on audio tokens or
  frames of codebooks) or "flow" (velocity regression on continuous latents).
- ``prepare_example(audio, text, language)``: one utterance as arrays. For
  sft these are ``input_ids`` ([T] tokens or [T, K] frames) and a matching
  ``completion_mask`` beside any other ``forward_logits`` inputs.
- ``forward_logits(input_ids, **inputs)``: for sft, logits over the whole
  sequence where position t scores token t + 1 (see ``asr.runtime``); for
  flow, the predicted and target velocity of freshly noised latents, then
  optionally stop or control token logits and their labels.

Each family reuses its model's own prompt builder and audio codec, usually the
voice-cloning path, which encodes reference audio into exactly what the model
generates. A family's ``core`` is the part trained, or a dict of parts trained
together, which keeps adapters off frozen codecs. A model that defines the
interface itself is used unchanged.
"""

import contextlib
import io
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_vlm.trainer.asr.models import language_name, load_audio
from mlx_vlm.trainer.asr.models import normalize_model as _normalize
from mlx_vlm.trainer.asr.models import sft_example


def frames_example(prompt, target, **inputs) -> dict:
    """Join prompt and target frames [N, K]; only target frames are supervised."""
    prompt, target = np.asarray(prompt, np.int32), np.asarray(target, np.int32)
    return {
        "input_ids": np.concatenate([prompt, target]),
        "completion_mask": np.repeat([0, 1], [len(prompt), len(target)]),
        **inputs,
    }


def next_frames(frames: mx.array) -> mx.array:
    """The frame each position predicts; the last position repeats a frame.

    Depth decoders score a frame's codebooks from the previous position, so
    they need the frame after it. The repeated frame's logits are discarded.
    """
    return mx.concatenate([frames[:, 1:], frames[:, -1:]], axis=1)


def flow_pair(clean: mx.array, noise_at_one: bool = False, shape=None):
    """Noise ``clean`` on the straight path between data and Gaussian noise.

    Returns ``(x_t, t, velocity)`` with one t per batch row unless ``shape``
    is given. By default the path runs from noise at t=0 to data at t=1 (the
    velocity is data - noise); with ``noise_at_one`` it runs the other way.
    """
    t = mx.random.uniform(shape=shape or clean.shape[:1])
    weight = t.reshape(t.shape + (1,) * (clean.ndim - t.ndim)).astype(clean.dtype)
    noise = mx.random.normal(clean.shape, dtype=clean.dtype)
    if noise_at_one:
        return (1 - weight) * clean + weight * noise, t, noise - clean
    return (1 - weight) * noise + weight * clean, t, clean - noise


@lru_cache(maxsize=4)
def hub_tokenizer(name: str):
    """A Hugging Face tokenizer a model loads by name during generation."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def parts_except(model, *frozen) -> dict:
    """The public parts of ``model`` but the ``frozen`` ones, to train together."""
    children = model.children().items()
    return {k: v for k, v in children if k not in frozen and not k.startswith("_")}


def quietly(function, *args, **kwargs):
    """Call a model helper without its inference-time console notices."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# Codec language models: text and audio tokens in one stream


class CodecLM:
    """Language models whose vocabulary holds the audio codec's tokens."""

    objective = "sft"

    @staticmethod
    def forward_logits(model, input_ids):
        return model(input_ids)


class Orpheus(CodecLM):
    """Orpheus (llama) and VyvoTTS (qwen3) over SNAC tokens.

    The voice-cloning prompt of an utterance is its training sequence: the
    prompt for its text, then its audio tokens between the audio markers.
    """

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        audio = load_audio(audio, model.sample_rate)
        ids = np.asarray(quietly(model.prepare_zeroprompt, audio, text))[0]
        prompt = model.prepare_input_ids(text).shape[1]
        return sft_example(ids[:prompt], ids[prompt:])


class RumikOss(CodecLM):
    """rumik-oss 1 (cohere2) over flattened Mimi tokens.

    The prompt for the text (default speaker), then the utterance's first 8
    Mimi codebooks frame by frame in codebook order as unit tokens, then
    ``</audio>``. The stop predictor head is not trained.
    """

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        config, wav = model.config, load_audio(audio, model.sample_rate)
        quantizers = config.num_quantizers
        codes = np.asarray(model.mimi.encode(wav[None, None]))[0, :quantizers]
        # Inverse of the model's audio_tokens_to_codes: code-major, quantizer-minor.
        units = config.first_unit_id + codes.T * quantizers + np.arange(quantizers)
        return sft_example(
            np.asarray(model.encode_prompt(model.build_prompt(text))),
            [*units.reshape(-1), model.audio_end_id],
        )


class Spark(CodecLM):
    """Spark-TTS (qwen2) over BiCodec tokens.

    The voice-cloning prompt of the utterance (its text and its own 32 global
    tokens), then its semantic tokens between the semantic markers and
    ``<|im_end|>``; everything after ``<|end_global_token|>`` is supervised.
    """

    @staticmethod
    def core(model):
        return model.model

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        tokenizer = model.tokenizer
        # Paths go to BiCodec's own loader, which also normalizes the volume.
        if not isinstance(audio, str):
            audio = load_audio(audio, model.sample_rate)
        # An empty reference transcript appends the utterance's semantic tokens.
        prompt, _ = model.process_prompt(text, audio, ref_text="")
        prompt += "<|end_semantic_token|>"
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        start = ids.index(tokenizer.convert_tokens_to_ids("<|end_global_token|>")) + 1
        return sft_example(ids[:start], [*ids[start:], model.config.eos_token_id])

    @staticmethod
    def forward_logits(model, input_ids):
        return model.model(input_ids)


S3_RATE = 16000  # Chatterbox's speech tokenizer and voice encoder


def t3_example(model, s3_tokenizer, wav, text_ids, voice) -> dict:
    """T3 speech tokens [BOS, S3 tokens, EOS] after the text tokens.

    The utterance conditions itself as voice cloning from it would: the voice
    encoder's embedding of ``voice`` and its first S3 tokens as speech prompt.
    """
    from mlx_audio.tts.models.chatterbox.s3tokenizer import log_mel_spectrogram

    def s3(wav):
        mel = log_mel_spectrogram(wav)[None]
        return np.asarray(s3_tokenizer(mel, mx.array([mel.shape[2]]))[0][0])

    hp = model.t3.hp
    speaker = model.ve.embeds_from_wavs([voice], sample_rate=S3_RATE)
    return sft_example(
        [hp.start_speech_token],
        [*s3(wav), hp.stop_speech_token],
        text_ids=text_ids,
        speaker=np.asarray(speaker).mean(0),
        prompt_ids=s3(wav[: model.ENC_COND_LEN])[: hp.speech_cond_prompt_len],
    )


class Chatterbox:
    """Chatterbox: T3 (llama) scores 25 Hz S3 tokens after [cond | text].

    The conditioning is the utterance's speaker embedding, its first 6 s of S3
    tokens and exaggeration 0.5; the text is wrapped in its start/stop tokens.
    """

    objective = "sft"

    @staticmethod
    def core(model):
        return model.t3

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        hp, wav = model.t3.hp, load_audio(audio, S3_RATE)
        text = model._tokenize_text(text, language)[0].tolist()
        text = [hp.start_text_token, *text, hp.stop_text_token]
        return t3_example(model, model._s3_tokenizer, wav, text, wav)

    @staticmethod
    def forward_logits(model, input_ids, text_ids, speaker, prompt_ids):
        from mlx_audio.tts.models.chatterbox.t3.cond_enc import T3Cond

        t3, exaggeration = model.t3, mx.full((1, 1, 1), 0.5)
        cond = T3Cond(
            speaker[None],
            cond_prompt_speech_tokens=prompt_ids[None],
            emotion_adv=exaggeration,
        )
        embeds, start = t3.prepare_input_embeds(cond, text_ids[None], input_ids)
        hidden = t3.tfmr.model(None, input_embeddings=embeds)
        return t3.speech_head(hidden[:, start + text_ids.shape[0] :])


class ChatterboxTurbo(Chatterbox):
    """Chatterbox Turbo: a GPT-2 T3 over the same S3 tokens.

    As Chatterbox, but the text has no start/stop tokens, there is no
    exaggeration, and the voice comes from the first 15 s of the utterance.
    """

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.chatterbox_turbo import punc_norm

        wav = load_audio(audio, S3_RATE)
        text = model.tokenizer(punc_norm(text)).input_ids
        voice = wav[: model.ENC_COND_LEN]
        return t3_example(model, model._s3tokenizer, wav, text, voice)

    @staticmethod
    def forward_logits(model, input_ids, text_ids, speaker, prompt_ids):
        from mlx_audio.tts.models.chatterbox_turbo import T3Cond

        t3 = model.t3
        cond = T3Cond(speaker[None], cond_prompt_speech_tokens=prompt_ids[None])
        embeds, start = t3.prepare_input_embeds(cond, text_ids[None], input_ids)
        # Per-layer None caches skip the inference KV cache.
        hidden, _ = t3.tfmr(inputs_embeds=embeds, cache=[None] * len(t3.tfmr.h))
        return t3.speech_head(hidden[:, start + text_ids.shape[0] :])


class Outetts(CodecLM):
    """OuteTTS 1.0 (llama, qwen2, qwen3) over DAC codes grouped by word.

    The model's own training prompt for a Whisper-aligned speaker profile of
    the utterance, holding the row's text: after ``<|audio_start|>`` the global
    features, one block per word (features, c1/c2 code pairs), ``<|audio_end|>``
    and ``<|im_end|>``; everything after ``<|audio_start|>`` is supervised.
    """

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.outetts.audio_processor import AudioProcessor
        from mlx_audio.tts.models.outetts.prompt_processor import PromptProcessor

        if not hasattr(model, "audio_processor"):  # as generate() sets them up
            model.prompt_processor = PromptProcessor(model.tokenizer)
            model.audio_processor = AudioProcessor()
        wav = load_audio(audio, model.sample_rate)
        # Whisper (large-v3-turbo) word timestamps; a path input would fail here.
        speaker = quietly(model.audio_processor.create_speaker_from_whisper, wav)
        prompt = model.prompt_processor.get_training_prompt({**speaker, "text": text})
        ids = model.tokenizer.encode(prompt, add_special_tokens=False)
        start = ids.index(model.tokenizer.convert_tokens_to_ids("<|audio_start|>")) + 1
        return sft_example(ids[:start], ids[start:])


# Depth decoders: a backbone over frames, a small decoder across codebooks


class Sesame:
    """CSM: a backbone scores codebook 0 and a depth decoder the rest.

    Frames hold 32 Mimi codebooks and a text column; the backbone sums the
    embeddings ``frame_mask`` keeps. The utterance's own segment (text frames,
    then audio frames and the all-zero end frame) is the training sequence.
    """

    objective = "sft"

    @staticmethod
    def core(model):
        return model.model

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.sesame.sesame import Segment

        audio = load_audio(audio, model.sample_rate)
        frames, frame_mask = model._tokenize_segment(Segment(0, text, audio))
        prompt = model._tokenize_text_segment(text, 0)[0].shape[0]
        completion = np.zeros(frames.shape, dtype=np.int32)
        completion[prompt:, :-1] = 1  # audio columns of the audio frames
        return {
            "input_ids": frames,
            "completion_mask": completion,
            "frame_mask": frame_mask,
        }

    @staticmethod
    def forward_logits(model, input_ids, frame_mask):
        core, codebooks = model.model, model.model.args.audio_num_codebooks
        embeddings = core._embed_tokens(input_ids) * frame_mask[..., None]
        hidden = core.backbone(embeddings.sum(axis=2))
        # The depth decoder sees the backbone state, then codebooks 0..K-2.
        codes = next_frames(input_ids)[0, :, : codebooks - 1]
        offsets = mx.arange(codebooks - 1) * core.args.audio_vocab_size
        depth = mx.concatenate(
            [hidden[0][:, None], core.audio_embeddings(codes + offsets)], axis=1
        )
        depth = core.decoder(core.projection(depth))[:, 1:]
        rest = mx.einsum("tkd,kdv->tkv", depth, core.audio_head)
        first = core.codebook0_head(hidden)[0][:, None]
        return mx.concatenate([first, rest], axis=1)[None]


def end_frames(placeholders: int, codes, end: int, /, **inputs) -> dict:
    """Placeholder rows for prompt embeddings, the codec frames [N, K], then
    an end frame whose codebook 0 is ``end``; only the frames' codebooks and
    the end frame's codebook 0 are targets."""
    codes = np.asarray(codes, dtype=np.int32)
    last = np.zeros((1, codes.shape[1]), dtype=np.int32)
    last[0, 0] = end
    frames = np.concatenate([np.zeros((placeholders, codes.shape[1])), codes, last])
    completion = np.zeros(frames.shape, dtype=np.int32)
    completion[placeholders:], completion[-1, 1:] = 1, 0
    return {
        "input_ids": frames.astype(np.int32),
        "completion_mask": completion,
        **inputs,
    }


def dual_ar_frames(rows, prompt: int, targets) -> dict:
    """Frames of a model whose rows [T, 1 + K] are (token, c0..c_{K-1}): the
    prompt, the audio frames and the end row.

    Columns become (target, c1..c_{K-1}, c0, token) so each head scores its
    column: the slow head the target (the token, in the head's vocabulary),
    the fast decoder c1..c_{K-1}. c0, implied by the token, is input only.
    """
    rows = np.asarray(rows, dtype=np.int32)
    frames = np.column_stack([targets, rows[:, 2:], rows[:, 1], rows[:, 0]])
    completion = np.zeros(frames.shape, dtype=np.int32)
    completion[prompt:, :-2] = 1
    completion[-1, 1:] = 0  # the end row has no codes
    return {"input_ids": frames.astype(np.int32), "completion_mask": completion}


def dual_ar_rows(frames: mx.array) -> mx.array:
    """The model rows (token, c0..c_{K-1}) of ``dual_ar_frames``."""
    return mx.concatenate([frames[..., -1:], frames[..., -2:-1], frames[..., 1:-2]], -1)


def fast_logits(heads: mx.array) -> list:
    """Per-codebook logits [1, T, V] from fast decoder logits [T, K, V]."""
    return [heads[None, :, index] for index in range(heads.shape[1])]


class BreezeTts:
    """Breeze TTS 2: a Qwen3 backbone scores codebook 0 or EOS, a depth
    decoder codebooks 1..15.

    The text encoder states of the utterance's text (precomputed) take the
    first positions, then its codec frames and the EOS frame. The depth
    decoder sees the backbone state, then codebooks 0..14 of the next frame.
    """

    objective = "sft"

    @staticmethod
    def core(model):
        return {
            "backbone_model": model.backbone_model,
            "depth_decoder": model.depth_decoder,
            "lm_head": model.lm_head,
        }

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        prompt = model._prompt_embeddings(
            text, voice=None, instruct=None, ref_audio=None, ref_text=None
        )[0]
        codes = model._encode_reference(load_audio(audio, model.sample_rate))[0]
        return end_frames(len(prompt), codes, model.vocab_size, prompt=prompt)

    @staticmethod
    def forward_logits(model, input_ids, prompt):
        backbone, depth = model.backbone_model, model.depth_decoder
        audio = backbone.embed_tokens(input_ids[:, len(prompt) :])
        hidden = backbone(
            input_embeddings=mx.concatenate([prompt[None], audio], axis=1)
        )
        # Position 0 of the depth input is a placeholder for the backbone state.
        codes = next_frames(input_ids)[0, :, : model.num_codebooks - 1]
        states = depth.model(mx.pad(codes, [(0, 0), (1, 0)]), hidden[0])[:, 1:]
        rest = mx.einsum("tkd,kdv->tkv", states, depth.codebooks_head.weight)
        return [model.lm_head(hidden), *fast_logits(rest)]


class Qwen3Tts:
    """Qwen3-TTS: a talker scores codebook 0 or EOS, a code predictor 1..15.

    The talker's own prefill for the utterance's text (with the x-vector of
    its audio on base models) takes the first positions, then its codec
    frames over the text pad and the EOS frame. The code predictor sees the
    talker state, then codebooks 0..14 of the next frame.
    """

    objective = "sft"

    @staticmethod
    def core(model):
        # The talker with its code predictor; a lone talker would adapt only
        # its backbone.
        return {"talker": model.talker}

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        wav = load_audio(audio, model.sample_rate)
        prompt, _, pad = model._prepare_generation_inputs(
            text, language=language_name(language).lower(), ref_audio=wav
        )
        codes = model.speech_tokenizer.encode(wav[None, None])[0].T
        end = model.config.talker_config.codec_eos_token_id
        return end_frames(prompt.shape[1], codes, end, prompt=prompt[0], pad=pad[0])

    @staticmethod
    def forward_logits(model, input_ids, prompt, pad):
        talker = model.talker
        predictor = talker.code_predictor
        frames = input_ids[:, len(prompt) :]
        audio = model._codec_embeds_for_tokens(list(frames.transpose(2, 0, 1)))
        logits, hidden = talker(mx.concatenate([prompt[None], audio + pad], axis=1))
        codes = next_frames(input_ids)[0, :, :-1]
        tables = [talker.model.codec_embedding, *predictor.codec_embedding]
        x = [hidden[0][:, None]]
        x += [table(codes[:, k : k + 1]) for k, table in enumerate(tables[:-1])]
        x = mx.concatenate(x, axis=1)
        if predictor.small_to_mtp_projection is not None:
            x = predictor.small_to_mtp_projection(x)
        x = predictor.model(x)
        heads = enumerate(predictor.lm_head)
        return [logits] + [head(x[None, :, k + 1]) for k, head in heads]


class Arktts:
    """Audio8 TTS: a slow stack scores each frame's semantic token or EOS, a
    fast stack codebooks 1..9.

    The plain prompt for the utterance's text, its codec frames and the EOS
    row are the training sequence (``dual_ar_frames``). The fast stack sees
    the slow state, then codebooks 0..8 of the next frame.
    """

    objective = "sft"

    @staticmethod
    def core(model):
        return model.model

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        config = model.config
        prompt, _ = model._prompt_segments(text, None, False)
        codes, lengths = model.encode_reference(load_audio(audio, model.sample_rate))
        rows, _ = model.model._prepare_prompt(
            [prompt], [[config.eos_token_id]], np.asarray(codes), np.asarray(lengths)
        )
        rows = np.asarray(rows[0]).T
        targets = rows[:, 0]
        if config.uses_falcon_slow:  # its head scores codebook 0, then EOS
            eos = targets == config.eos_token_id
            targets = np.where(eos, config.codebook_size, rows[:, 1])
        return dual_ar_frames(rows, len(prompt), targets)

    @staticmethod
    def forward_logits(model, input_ids):
        core, config = model.model, model.config
        rows = dual_ar_rows(input_ids)
        logits, hidden = core(rows.transpose(0, 2, 1))
        if not config.uses_falcon_slow and config.norm_fastlayer_input:
            hidden = core.norm(hidden)
        codes = next_frames(rows)[0, :, 1:-1]
        x = [core.fast_project_in(hidden[0])[:, None], core.fast_embeddings(codes)]
        x = mx.concatenate(x, axis=1)
        rope = core._fast_freqs_cis[: x.shape[1]]
        for layer in core.fast_layers:
            x = layer(x, rope, "causal")
        return [logits, *fast_logits(core.fast_output(core.fast_norm(x[:, 1:])))]


class FishQwen3Omni:
    """Fish Audio S2 Pro: a dual-AR transformer over Fish S1 DAC frames.

    The conversation of the utterance (system, its text as the user turn,
    its codes as the assistant voice turn) through that turn's <|im_end|> is
    the training sequence (``dual_ar_frames``). The fast decoder sees the
    slow state, then codebooks 0..8 of the next frame.
    """

    objective = "sft"

    @staticmethod
    def core(model):
        return model.model

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.fish_qwen3_omni.prompt import (
            Conversation,
            Message,
            TextPart,
            VQPart,
        )

        wav = load_audio(audio, model.sample_rate)
        _, (codes,) = model._prepare_reference_prompt(wav, text)
        turns = model._build_conversation([], []).messages
        turns.append(Message(role="user", parts=[TextPart(text)]))

        def encode(*parts, end):
            turn = Message("assistant", list(parts), modality="voice", add_im_end=end)
            return Conversation([*turns, turn]).encode_for_inference(
                model.tokenizer, model.model.num_codebooks
            )

        prompt = encode(end=False).shape[1]
        rows = np.asarray(encode(VQPart(codes), end=True)).T
        rows = rows[: prompt + codes.shape[1] + 1]  # through <|im_end|>
        return dual_ar_frames(rows, prompt, rows[:, 0])

    @staticmethod
    def forward_logits(model, input_ids):
        core = model.model
        rows = dual_ar_rows(input_ids)
        out = core(rows.transpose(0, 2, 1))
        codes = next_frames(rows)[0, :, 1:-1]
        x = [out.hidden_states[0][:, None], core.fast_embeddings(codes)]
        x = mx.concatenate(x, axis=1)
        for layer in core.fast_layers:
            x = layer(x, mask="causal")
        return [out.logits, *fast_logits(core.fast_output(core.fast_norm(x[:, 1:])))]


class FishDrama3:
    """Fish Audio Drama 3: a Qwen3.5-MoE backbone scores each frame's main
    token, a temporal tower codebooks 1..9.

    The prompt for the utterance's text, its frames and the EOS row are the
    training sequence (``dual_ar_frames``). The tower runs as in its prefill,
    teacher-forced on the next row, with fresh caches.

    MoE checkpoints train once mlx-audio's router stops gradients at the
    top-k expert indices (``mx.stop_gradient``, as mlx-lm does).
    """

    objective = "sft"

    @staticmethod
    def core(model):
        return {
            "backbone": model.backbone,
            "semantic_head": model.semantic_head,
            "tower": model.tower,
        }

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        prompt, _ = model.build_frames([], [], text)
        codes = model._encode_audio(np.asarray(load_audio(audio, model.sample_rate)))
        codes = np.asarray(codes)
        audio_rows = np.concatenate([codes[:1] + model.semantic_begin, codes]).T
        end = np.zeros((1, audio_rows.shape[1]), dtype=np.int32)
        end[0, 0] = model.eos_id
        rows = np.concatenate([np.asarray(prompt), audio_rows, end])
        # The semantic head scores codebook 0, then EOS last.
        band = model.semantic_head.weight.shape[0] - 1
        targets = np.concatenate([np.asarray(prompt)[:, 0], codes[0], [band]])
        return dual_ar_frames(rows, len(prompt), targets)

    @staticmethod
    def forward_logits(model, input_ids):
        tower = model.tower
        rows = dual_ar_rows(input_ids)
        hidden = model.backbone.model(None, input_embeddings=model._embed(rows))
        following = next_frames(rows)
        semantic = tower.is_semantic(following[..., 0])
        caches = tower.make_cache()
        x = tower._enrich(hidden, following[..., 1], semantic, rows, caches)
        logits = [model.semantic_head(hidden)]
        residual = caches[len(tower.shared_layers) :]
        layers = zip(tower.residual_layers, tower.codebook_heads, residual)
        for index, (layer, head, cache) in enumerate(layers):
            x = layer(x, following[..., index + 1], semantic, cache)
            logits.append(head(x))
        return logits


class MossTtsNano:
    """MOSS-TTS-Nano: a global GPT-2 over rows (text, c0..c15), a local GPT-2
    across each row.

    The continuation prompt with the utterance as its own prompt (text, then
    its audio rows) and the audio-end row is the training sequence. The local
    model sees the global state, then the next row's text token and
    codebooks 0..14, and scores its text token (assistant slot or audio end)
    and its codebooks.
    """

    objective = "sft"

    @staticmethod
    @lru_cache(maxsize=1)
    def codec(path, fallback):
        """The audio tokenizer, kept off the model, which is the trained core."""
        from mlx_audio.codec import MossAudioTokenizer

        return MossAudioTokenizer.from_model_dir(path, fallback_source=fallback)

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.moss_tts_nano.text import lightweight_normalize_text

        config = model.config
        codec = MossTtsNano.codec(
            config.model_path, config.audio_tokenizer_pretrained_name_or_path
        )
        codes = codec.encode_audio(
            load_audio(audio, model.sample_rate),
            sample_rate=model.sample_rate,
            num_quantizers=config.n_vq,
        )
        rows, _ = model.build_inference_input_ids(
            text="",
            tokenizer=model.tokenizer,
            mode="continuation",
            prompt_text=lightweight_normalize_text(text),
            prompt_audio_codes=codes,
        )
        end = model._build_text_rows([config.audio_end_token_id])
        frames = np.concatenate([np.asarray(rows[0]), np.asarray(end)])
        completion = np.zeros(frames.shape, dtype=np.int32)
        completion[-len(codes) - 1 :] = 1
        completion[-1, 1:] = 0  # the end row has no codes
        return {"input_ids": frames, "completion_mask": completion}

    @staticmethod
    def forward_logits(model, input_ids):
        config = model.config
        hidden = model.transformer(inputs_embeds=model._build_inputs_embeds(input_ids))
        following = next_frames(input_ids)[0]
        codes = following[:, 1:-1]
        codes = mx.where(codes == config.audio_pad_token_id, 0, codes)
        local = [hidden[0][:, None], model.transformer.wte(following[:, :1])]
        tables = model.audio_embeddings[:-1]
        local += [table(codes[:, k : k + 1]) for k, table in enumerate(tables)]
        local = model.local_transformer(inputs_embeds=mx.concatenate(local, axis=1))
        heads = [model._text_lm_head(local[:, 0])]
        heads += [model._audio_lm_head(local[:, k + 1], k) for k in range(config.n_vq)]
        return [head[None] for head in heads]


# Parallel codebooks: one position scores a whole (often delayed) frame


def text_then_frames(prompt, frames, start: int, end: int | None = None) -> dict:
    """Prompt tokens, then frames [F, K]; text sits in a last column, -100 on frames.

    Frame entries are targets except the ``start`` codes generation forces and,
    given ``end``, the end codes it forces once a codebook has ended.
    """
    prompt, frames = np.asarray(prompt), np.asarray(frames)
    rows = np.zeros((len(prompt) + len(frames), frames.shape[1] + 1), np.int32)
    rows[:, -1] = np.concatenate([prompt, np.full(len(frames), -100)])
    rows[len(prompt) :, :-1] = frames
    targets = frames != start
    if end is not None:
        targets[1:] &= frames[:-1] != end
    completion = np.zeros_like(rows)
    completion[len(prompt) :, :-1] = targets
    return {"input_ids": rows, "completion_mask": completion}


def embed_rows(rows, text_embedding, code_embedding, stride: int) -> mx.array:
    """Embed ``text_then_frames`` rows; a frame sums its codebooks' embeddings."""
    text, codes = rows[..., -1], rows[..., :-1]
    codes = code_embedding(codes + mx.arange(codes.shape[-1]) * stride).sum(axis=-2)
    text = text_embedding(mx.maximum(text, 0))
    return mx.where((rows[..., -1] == -100)[..., None], codes, text)


def dac_codes(dac, audio, codebooks: int) -> np.ndarray:
    """DAC codes [frames, codebooks] of an audio file or waveform."""
    wav = load_audio(audio, dac.sample_rate)[None, None]
    codes = dac.encode(dac.preprocess(wav, dac.sample_rate))[1]
    return np.asarray(codes[0, :codebooks].T)


class MossTts:
    """MOSS-TTS: rows of a text token and n_vq codes, summed into one input.

    The training sequence is the user turn with the text, then the assistant
    turn with the utterance's audio. Delay checkpoints shift codebook k by k
    rows and score text and codes from the backbone; local ones score a frame
    with a small transformer over the backbone state and its earlier entries.
    Targets run from the first generated row to the stop row.
    """

    objective = "sft"

    @staticmethod
    def core(model):
        return parts_except(model, "audio_tokenizer")

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        config, processor = model.config, model._processor()
        wav = load_audio(audio, model.sample_rate)
        codes = model.encode_reference_audio(wav, sample_rate=model.sample_rate)
        user = processor.build_user_message(text=text, language=language_name(language))
        reply = processor.build_assistant_message([codes])
        if config.is_local_transformer:
            # Continuation ends at the last frame; the end row follows it.
            rows = processor([[user, reply]], mode="continuation")["input_ids"][0]
            end = [config.audio_end_token_id] + [config.audio_pad_code] * config.n_vq
            rows = np.concatenate([np.asarray(rows), [end]])
            start = len(rows) - len(codes) - 1
        else:
            rows = np.concatenate(
                [
                    processor._get_unified_codes(
                        message["role"],
                        processor.apply_chat_template(
                            message["role"], message["content"], False
                        ),
                        message["audio_codes_list"],
                        False,
                    )
                    for message in (user, reply)
                ]
            )
            # Generation starts at <|audio_start|> and stops at <|im_end|>.
            start = np.flatnonzero(rows[:, 0] == config.audio_start_token_id)[-1]
            rows = rows[: np.flatnonzero(rows[:, 0] == config.im_end_token_id)[-1] + 1]
        completion = np.zeros(rows.shape, np.int32)
        completion[start:] = 1
        completion[:, 1:] &= rows[:, 1:] != config.audio_pad_code
        return {"input_ids": rows.astype(np.int32), "completion_mask": completion}

    @staticmethod
    def forward_logits(model, input_ids):
        if not model.config.is_local_transformer:
            return model(input_ids)
        logits = model(input_ids, labels=next_frames(input_ids))
        if getattr(model, "local_text_lm_head", None) is not None:
            # The binary head scores [slot, audio_end]; place it in the vocabulary.
            text = logits[0]
            ids = mx.broadcast_to(model._v15_text_candidate_ids(), text.shape)
            vocabulary = mx.full(
                text.shape[:-1] + (model.config.vocab_size,), -1e9, text.dtype
            )
            logits[0] = mx.put_along_axis(vocabulary, ids, text, axis=-1)
        return logits


class HiggsAudio:
    """Higgs Audio v2: a dual-FFN Llama scores the K codebooks of a frame.

    The smart-voice prompt for the text, then the utterance's frames: its codes
    between a BOS and an EOS frame in the delay pattern, as voice cloning lays
    out reference audio. Generation forces the BOS codes and, once a codebook
    has ended, the EOS codes before it.
    """

    objective = "sft"

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.higgs_audio.generation import build_delay_pattern_mask
        from mlx_audio.tts.models.higgs_audio.serve import _build_prompt_smart_voice

        config = model.config
        bos, eos = config.audio_stream_bos_id, config.audio_stream_eos_id
        # The builder embeds the prompt; the identity keeps its token ids.
        prompt = _build_prompt_smart_voice(
            text, tokenizer=model.tokenizer, embed_tokens=lambda ids: ids
        )[0][0]
        wav = load_audio(audio, model.sample_rate).reshape(1, -1, 1)
        codes = model.codec.encode(wav)[0].T.astype(mx.int32)
        edge = mx.full((codes.shape[0], 1), bos, mx.int32)
        codes = mx.concatenate([edge, codes, mx.full(edge.shape, eos, mx.int32)], 1)
        frames = build_delay_pattern_mask(codes, bos, eos).T
        return text_then_frames(prompt, frames, bos, eos)

    @staticmethod
    def forward_logits(model, input_ids):
        embeddings = embed_rows(
            input_ids,
            model.embed_tokens,
            model.audio_codebook_embeddings,
            model.config.audio_codebook_size + 2,
        )
        audio = input_ids[..., -1] == -100
        return model(inputs_embeds=embeddings, audio_out_mask=audio)[1]


class HiggsAudioV3:
    """Higgs Audio v3: a Qwen3 whose tied codebook table scores each frame.

    The prompt for the text ends at <|audio|>, whose state predicts the first
    of the utterance's delayed frames (the reference-audio encoding).
    Generation forces the BOC codes.
    """

    objective = "sft"

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        prompt = model._prompt_builder.build_prompt(text).token_ids
        frames = model.encode_reference_audio(load_audio(audio, model.sample_rate))
        return text_then_frames(prompt, frames, model.config.audio_boc_token_id)

    @staticmethod
    def forward_logits(model, input_ids):
        embeddings = embed_rows(
            input_ids,
            model.backbone.embed_tokens,
            model.multimodal_embedding,
            model.config.audio_codebook_size,
        )
        dummy = mx.zeros(input_ids.shape[:2], mx.int32)
        hidden = model(dummy, input_embeddings=embeddings)
        return model._audio_logits(hidden)


class Dia:
    """Dia: a byte-text encoder and a decoder over delayed DAC frames.

    The decoder reads a BOS frame, then the utterance's codes and an EOS frame
    in the delay pattern (BOS before a channel starts, PAD after it ends).
    Generation forces the BOS codes and, after channel 0 ends, the others' end.
    """

    objective = "sft"

    @staticmethod
    def core(model):
        return model.model

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        data = model.config.data
        if "[S1]" not in text and "[S2]" not in text:
            text = f"[S1] {text}"
        codes = dac_codes(model.dac_model, audio, data.channels)
        codes = np.concatenate(
            [codes, np.full((1, data.channels), data.audio_eos_value)]
        )
        delay = np.asarray(data.delay_pattern)
        steps = np.arange(len(codes) + delay.max())[:, None] - delay
        delayed = codes[np.clip(steps, 0, len(codes) - 1), np.arange(data.channels)]
        delayed[steps < 0] = data.audio_bos_value
        delayed[steps >= len(codes)] = data.audio_pad_value
        frames = np.concatenate(
            [np.full((1, data.channels), data.audio_bos_value), delayed]
        )
        targets = frames < data.audio_eos_value
        targets[:, 0] |= frames[:, 0] == data.audio_eos_value
        return {
            "input_ids": frames.astype(np.int32),
            "completion_mask": targets.astype(np.int32),
            "text_ids": model._prepare_text_input(text)[0][0],
        }

    @staticmethod
    def forward_logits(model, input_ids, text_ids):
        text = text_ids[None]
        text_mask = text != model.config.data.text_pad_value
        frame_mask = mx.ones(input_ids.shape[:2], dtype=mx.bool_)
        return model.model(
            text,
            input_ids,
            src_positions=mx.arange(text.shape[1])[None],
            tgt_positions=mx.arange(input_ids.shape[1])[None],
            enc_self_attn_mask=model._create_attn_mask(text_mask, text_mask),
            dec_self_attn_mask=model._create_attn_mask(
                frame_mask, frame_mask, is_causal=True
            ),
            dec_cross_attn_mask=model._create_attn_mask(frame_mask, text_mask),
        )


class Zonos2:
    """ZONOS2: rows of 9 sheared DAC codes and a byte-text column.

    The default prompt (markers and text bytes, then 0.2 s of sheared silence)
    continues into the utterance: silence, its codes, an end-of-audio frame
    and pads, sheared, with the text column empty. Pad codes are not targets.
    """

    objective = "sft"

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.zonos2.prompt import _SILENCE_TOKENS_0_2S, shear

        config, n = model.config, model.config.n_codebooks
        text = model._normalize_text(text, language=language, text_normalization=True)
        prompt, _ = model._build_prompt_rows(
            text,
            speaking_rate_bucket=None,
            quality_buckets=None,
            speaker_conditioned=False,
            clean_speaker_background=False,
            accurate_mode=True,
        )
        silence = np.asarray(_SILENCE_TOKENS_0_2S[:, :n])
        frames = [
            silence,
            dac_codes(model._load_dac(), audio, n),
            np.full((1, n), config.eoa_id),
            np.full((n - 1, n), config.audio_pad_id),
        ]
        # The prompt already holds the sheared silence rows.
        codes = shear(mx.array(np.concatenate(frames), mx.int32), config.audio_pad_id)
        codes = np.asarray(codes)[len(silence) :]
        audio_rows = np.pad(codes, ((0, 0), (0, 1)), constant_values=config.text_vocab)
        rows = np.concatenate([np.asarray(prompt), audio_rows]).astype(np.int32)
        completion = np.zeros(rows.shape, np.int32)
        completion[len(prompt) :, :n] = codes != config.audio_pad_id
        return {"input_ids": rows, "completion_mask": completion}

    @staticmethod
    def forward_logits(model, input_ids):
        return model(input_ids)


class Omnivoice:
    """OmniVoice: a bidirectional Qwen3 unmasks codebook frames (MaskGIT).

    The inference layout (style and text tokens, then the frames) holds the
    utterance's codes; a random fraction of them is masked and predicted.
    """

    objective = "sft"

    @staticmethod
    def core(model):
        return model.backbone

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        wav = load_audio(audio, model.sample_rate)[None, :, None]
        codes = np.asarray(model.audio_tokenizer.encode(wav)[0])
        style, text_ids = model._tokenize_style_and_text(
            text, language, text_tokenizer=model.text_tokenizer, denoise=False
        )
        inputs = model._prepare_inference_inputs(style, text_ids, len(codes))
        ids = np.array(inputs["input_ids"][0])
        ids[-len(codes) :] = codes
        frames = np.asarray(inputs["audio_mask"][0])
        return {
            "input_ids": ids,
            "completion_mask": frames.astype(np.int32),
            "audio_mask": frames,
        }

    @staticmethod
    def forward_logits(model, input_ids, audio_mask):
        # Mask a uniformly drawn fraction t of the frame entries, at least one.
        noise = mx.random.uniform(shape=input_ids.shape)
        noise = mx.where(audio_mask[None, :, None], noise, 2.0)
        masked = (noise < mx.random.uniform()) | (noise == noise.min())
        inputs = mx.where(masked, model.config.audio_mask_id, input_ids)
        logits = model(inputs, audio_mask[None])
        return logits, mx.where(masked, input_ids, -100)


# Flow and diffusion over continuous latents


class LongcatAudiodit:
    """LongCat-AudioDiT: a DiT denoises VAE latents given UMT5 text states."""

    objective = "flow"

    @staticmethod
    def core(model):
        return model.transformer

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.longcat_audiodit.longcat_audiodit import (
            _normalize_text,
        )

        tokenizer = hub_tokenizer(model.config.text_encoder_model)
        wav = load_audio(audio, model.sample_rate)[None]
        return {
            "input_ids": tokenizer(_normalize_text(text))["input_ids"],
            "latents": model.encode_prompt_audio(wav)[0][0],
        }

    @staticmethod
    def forward_logits(model, input_ids, latents):
        ids = input_ids[None]
        text = model.encode_text(ids, mx.ones(ids.shape))
        x_t, t, velocity = flow_pair(latents[None])
        prediction = model.transformer(
            x=x_t,
            text=text,
            text_len=mx.array([text.shape[1]]),
            time=t,
            mask=mx.ones(x_t.shape[:2], dtype=mx.bool_),
            cond_mask=mx.ones(text.shape[:2], dtype=mx.bool_),
            return_ith_layer=model.config.repa_dit_layer,
            latent_cond=mx.zeros_like(x_t),
        )["last_hidden_state"]
        return prediction, velocity


class EchoTts:
    """Echo-TTS: a DiT denoises PCA-reduced Fish S1 DAC latents given UTF-8 text.

    No speaker reference (an all-masked speaker latent, as generation without
    ``ref_audio`` uses); the path runs from data at t=0 to noise at t=1.
    """

    objective = "flow"

    @staticmethod
    def core(model):
        return model.model

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.echo_tts.audio import ae_encode

        ids, _, _ = model._prepare_text(text)
        wav = load_audio(audio, model.sample_rate)[None, None]
        return {
            "input_ids": ids[0],
            "latents": ae_encode(model.fish_ae, model.pca_state, wav)[0],
        }

    @staticmethod
    def forward_logits(model, input_ids, latents):
        dit, ids = model.model, input_ids[None]
        mask = mx.ones(ids.shape, dtype=mx.bool_)
        speaker = mx.zeros((1, dit.speaker_patch_size, latents.shape[-1]))
        x_t, t, velocity = flow_pair(latents[None], noise_at_one=True)
        prediction = dit(
            x=x_t,
            t=t,
            text_mask=mask,
            speaker_mask=mx.zeros(speaker.shape[:2], dtype=mx.bool_),
            kv_cache_text=dit.get_kv_cache_text(ids, mask),
            kv_cache_speaker=dit.get_kv_cache_speaker(speaker),
        )
        return prediction, velocity


class IrodoriTts:
    """Irodori-TTS: a DiT denoises DACVAE latents given text.

    No speaker reference or caption (masked out, as generation without them
    does); data at t=0, noise at t=1. MeanFlow students learn their
    instantaneous velocity (interval delta_t = 0).
    """

    objective = "flow"

    @staticmethod
    def core(model):
        return model.model

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        ids, mask = model._prepare_text(text)
        wav = load_audio(audio, model.sample_rate)[None]
        return {
            "input_ids": ids[0, : int(mask.sum())],
            "latents": model._encode_ref_audio(wav)[0][0],
        }

    @staticmethod
    def forward_logits(model, input_ids, latents):
        dit, config, ids = model.model, model.config.dit, input_ids[None]
        size = config.latent_patch_size
        latents = latents[: len(latents) // size * size]
        latents = latents.reshape(1, -1, config.patched_latent_dim)
        text, mask, speaker, speaker_mask, *_ = dit.encode_conditions_full(
            ids, mx.ones(ids.shape, dtype=mx.bool_)
        )
        x_t, t, velocity = flow_pair(latents, noise_at_one=True)
        prediction = dit.forward_with_conditions(
            x_t,
            t,
            text,
            mask,
            speaker,
            speaker_mask,
            delta_t=mx.zeros_like(t) if config.use_meanflow else None,
        )
        return prediction, velocity


class Dramabox:
    """DramaBox: an LTX audio DiT denoises mel-VAE latents given Gemma 3 text.

    Gemma 3 and the text conditioner stay frozen, so each prompt's context is
    computed once while preparing. Data at sigma=0, noise at sigma=1.
    """

    objective = "flow"

    @staticmethod
    def core(model):
        return model.transformer

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        from mlx_audio.tts.models.dramabox.dramabox import _log_mel_spectrogram
        from mlx_audio.tts.models.dramabox.latent import AudioPatchifier

        rate, hop = model.config.audio.latent_sample_rate, model.config.audio.hop_length
        mel = _log_mel_spectrogram(np.asarray(load_audio(audio, rate)), rate, hop)
        # Both channels of the stereo VAE input carry the mono utterance.
        latents = model.audio_vae.encode(mx.stack([mel, mel])[None].astype(mx.bfloat16))
        context, _ = model._encode_prompt_contexts([text])[0]
        return {
            "context": context[0],
            "latents": AudioPatchifier().patchify(latents)[0],
        }

    @staticmethod
    def forward_logits(model, context, latents):
        from mlx_audio.tts.models.dramabox.latent import (
            AudioLatentShape,
            AudioPatchifier,
        )
        from mlx_audio.tts.models.dramabox.transformer import Modality

        x_t, sigma, velocity = flow_pair(latents[None], noise_at_one=True)
        shape = AudioLatentShape(1, 1, latents.shape[0], 1)
        prediction = model.transformer(
            Modality(
                latent=x_t,
                sigma=sigma,
                timesteps=mx.broadcast_to(sigma[:, None], x_t.shape[:2]),
                positions=AudioPatchifier().get_patch_grid_bounds(shape),
                context=context[None],
            )
        )
        return prediction, velocity


class Voxcpm:
    """VoxCPM and VoxCPM2: a MiniCPM LM over text, then VAE latent patches.

    Sequence: the zero-shot prompt (text, audio start 101), then the
    utterance's patches. The local DiT generates patch k from the base and
    residual LM states of the position before it and from patch k - 1 (noise
    at t=1); the stop head fires on the state that generates the last patch.
    """

    objective = "flow"

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        wav = load_audio(audio, model.sample_rate)
        if hasattr(model, "fusion_concat_proj"):  # VoxCPM2
            ids, patches = model._tokenize(text), model._encode_wav(wav)
        else:
            ids, patches = model.tokenizer.encode(text), model._encode_prompt_audio(wav)
        return {"input_ids": [*ids, 101], "patches": patches}

    @staticmethod
    def forward_logits(model, input_ids, patches):
        v2, config = hasattr(model, "fusion_concat_proj"), model.args.lm_config
        prompt, count = input_ids.shape[0], patches.shape[0]
        # The last patch is only a target, never an input.
        ids = mx.concatenate([input_ids, mx.zeros(count - 1, dtype=input_ids.dtype)])
        feats = mx.concatenate([mx.zeros((prompt,) + patches.shape[1:]), patches[:-1]])
        audio = (mx.arange(ids.shape[0]) >= prompt)[None, :, None]
        feats = model.enc_to_lm_proj(model.feat_encoder(feats[None]))
        # VoxCPM scales text embeddings unless it uses muP; VoxCPM2 only with it.
        scale = config.scale_emb if config.use_mup == v2 else 1.0
        text = model.base_lm.embed_tokens(ids[None]) * scale
        hidden, _ = model.base_lm(mx.where(audio, feats, text))
        hidden = mx.where(audio, model.fsq_layer(hidden), hidden)
        feats = mx.where(audio, feats, 0)
        if v2:
            residual = model.fusion_concat_proj(mx.concatenate([hidden, feats], -1))
        else:
            residual = hidden + feats
        residual, _ = model.residual_lm(residual)
        hidden, residual = hidden[0, prompt - 1 :], residual[0, prompt - 1 :]
        mu = [model.lm_to_dit_proj(hidden), model.res_to_dit_proj(residual)]
        mu = mx.concatenate(mu, axis=-1) if v2 else mu[0] + mu[1]
        previous = mx.concatenate([mx.zeros_like(patches[:1]), patches[:-1]])
        x_t, t, velocity = flow_pair(patches, noise_at_one=True)
        prediction = model.feat_decoder.estimator(
            x_t.transpose(0, 2, 1),
            mu,
            t,
            previous.transpose(0, 2, 1),
            mx.zeros_like(t),
        ).transpose(0, 2, 1)
        stop = model.stop_head(nn.silu(model.stop_proj(hidden)))
        labels = (mx.arange(count) == count - 1).astype(mx.int32)
        return prediction, velocity, stop[None], labels[None]


class Bailingmm:
    """Ming-Omni TTS (BailingMoE, or Qwen2 for the dense variant).

    Sequence: the zero-shot prompt ending in ``<audio>``, then one aggregated
    embedding per VAE latent patch. The flow DiT generates patch k from the
    LM state before it and the latent frames preceding it (noise at t=0);
    the stop head fires on the state that generates the last patch.

    MoE checkpoints train once mlx-audio's router stops gradients at the
    top-k expert indices (``mx.stop_gradient``, as mlx-lm does).
    """

    objective = "flow"
    prompt = "Please generate speech based on the following description.\n"

    @staticmethod
    def core(model):
        return parts_except(model, "audio")  # the VAE

    @classmethod
    def prepare_example(cls, model, audio, text: str, language: str = "en") -> dict:
        wav = model._pad_prompt_waveform(load_audio(audio, model.sample_rate))
        mean = mx.split(model.audio.encoder(wav), 2, axis=-1)[0][0]  # posterior mean
        size = model.patch_size
        patches = mean[: len(mean) // size * size].reshape(-1, size, mean.shape[-1])
        ids, _ = model._prepare_input_embed(cls.prompt, text)
        return {"input_ids": ids[0], "patches": patches}

    @staticmethod
    def forward_logits(model, input_ids, patches):
        from mlx_audio.lm.models.cache import KVCache

        count, size, width = patches.shape[0], model.patch_size, patches.shape[-1]
        history = model.history_patch_size
        steps = model.linear_proj_audio(patches[:-1]).reshape(1, count - 1, -1)
        embeds = model.model.model.word_embeddings(input_ids[None])
        embeds = mx.concatenate([embeds, steps.astype(embeds.dtype)], axis=1)
        caches = [KVCache() for _ in model.layers]  # the helper needs fresh caches
        hidden = model._forward_llm_hidden(embeds, caches)[0, input_ids.shape[0] - 1 :]
        # Generation slides a window over the last frames, zeros before any.
        frames = mx.concatenate(
            [mx.zeros((history, width)), patches.reshape(-1, width)]
        )
        before = frames[mx.arange(count)[:, None] * size + mx.arange(history)]
        x_t, t, velocity = flow_pair(patches)
        prediction = model.flowloss.cfm.model(
            x=x_t, t=t, c=hidden[:, None], latent_history=before
        )[:, -size:]
        labels = (mx.arange(count) == count - 1).astype(mx.int32)
        return prediction, velocity, model.stop_head(hidden)[None], labels[None]


class Vibevoice:
    """VibeVoice: a Qwen2 LM with a diffusion head over acoustic VAE latents.

    Sequence: the single-speaker prompt ending in the speech start token, one
    slot per latent (its acoustic and semantic connector embeddings), speech
    end, EOS. The LM head learns those control tokens; the head denoises each
    latent from the LM state before its slot (v-prediction DDPM).
    """

    @staticmethod
    def objective(model):
        if not model.is_non_streaming:
            raise ValueError(
                "streaming VibeVoice has no acoustic encoder, so utterances cannot "
                "be encoded into the latents it generates"
            )
        return "flow"

    @staticmethod
    def core(model):
        return parts_except(model, "acoustic_tokenizer", "semantic_tokenizer")

    @staticmethod
    def prepare_example(model, audio, text: str, language: str = "en") -> dict:
        wav = load_audio(audio, model.sample_rate)[None, None]
        latents = model.acoustic_tokenizer.encode(wav).mean[0]
        semantic = model.semantic_tokenizer.encode(wav)[0]
        count = min(len(latents), len(semantic))
        script = model._parse_non_streaming_script(text)
        prompt, _ = model._build_non_streaming_prompt_tokens(script)
        speech = [model.speech_diffusion_id] * count
        scaled = (
            latents[:count] + model.speech_bias_factor
        ) * model.speech_scaling_factor
        return {
            "input_ids": [*prompt, *speech, model.speech_end_id, model.eos_id],
            "latents": scaled,
            "semantic": semantic[:count],
        }

    @staticmethod
    def forward_logits(model, input_ids, latents, semantic):
        count = latents.shape[0]
        start = input_ids.shape[0] - count - 2  # the first speech slot
        speech = model.acoustic_connector(latents) + model.semantic_connector(semantic)
        embeds = model.language_model.embed_tokens(input_ids[None, :-1])
        speech = speech[None].astype(embeds.dtype)
        embeds = mx.concatenate(
            [embeds[:, :start], speech, embeds[:, start + count :]], axis=1
        )
        hidden, _ = model.language_model(inputs_embeds=embeds)
        positions = mx.arange(input_ids.shape[0] - 1)
        labels = mx.where(positions >= start - 1, input_ids[1:], -100)
        schedule = model.noise_scheduler
        t = mx.random.randint(0, schedule.alpha_t.shape[0], (count,))
        alpha, sigma = schedule.alpha_t[t][:, None], schedule.sigma_t[t][:, None]
        noise = mx.random.normal(latents.shape, dtype=latents.dtype)
        prediction = model.prediction_head(
            alpha * latents + sigma * noise,
            t.astype(mx.float32),
            hidden[0, start - 1 : start - 1 + count],
        )
        target = alpha * noise - sigma * latents
        return prediction, target, model.lm_head(hidden), labels[None]


# Keyed by the package that defines the model class (...models.<family>).
# A string names why a family cannot be trained from (audio, text) rows.
FAMILIES = {
    "llama": Orpheus,
    "qwen3": Orpheus,
    "rumik_oss": RumikOss,
    "spark": Spark,
    "chatterbox": Chatterbox,
    "chatterbox_turbo": ChatterboxTurbo,
    "outetts": Outetts,
    "sesame": Sesame,
    "breeze_tts": BreezeTts,
    "qwen3_tts": Qwen3Tts,
    "arktts": Arktts,
    "fish_qwen3_omni": FishQwen3Omni,
    "fish_drama3": FishDrama3,
    "moss_tts_nano": MossTtsNano,
    "moss_tts": MossTts,
    "higgs_audio": HiggsAudio,
    "higgs_audio_v3": HiggsAudioV3,
    "dia": Dia,
    "zonos2": Zonos2,
    "omnivoice": Omnivoice,
    "longcat_audiodit": LongcatAudiodit,
    "echo_tts": EchoTts,
    "irodori_tts": IrodoriTts,
    "dramabox": Dramabox,
    "voxcpm": Voxcpm,
    "voxcpm2": Voxcpm,
    "bailingmm": Bailingmm,
    "vibevoice": Vibevoice,
    "bark": "mlx-audio has no semantic tokenizer to encode audio into its tokens",
    "confucius4": "mlx-audio has no semantic codec encoder for its tokens",
    "indextts": "mlx-audio has no DVAE to encode audio into its mel codes",
    "kitten_tts": "a phoneme-duration waveform model; training needs alignments and GAN losses",
    "kokoro": "a phoneme-duration waveform model; training needs alignments and GAN losses",
    "kugelaudio": "its checkpoints ship without the acoustic encoder",
    "melotts": "a phoneme-duration waveform model; training needs alignments and GAN losses",
    "pocket_tts": "mlx-audio has no encoder for its latents",
    "soprano": "its codec ships as a decoder only",
    "tada": "its targets need a forced aligner and tokenizer mlx-audio does not include",
    "voxtral_tts": "mlx-audio has no encoder for its codec",
}


def normalize_model(model):
    """Return the trainable module with the training interface attached."""
    return _normalize(model, FAMILIES)
