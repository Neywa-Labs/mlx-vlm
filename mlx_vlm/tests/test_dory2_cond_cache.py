import mlx.core as mx

from mlx_vlm.models.dory2.config import ModelConfig
from mlx_vlm.models.dory2.dory2 import Model


def _tiny_dory2_config(n_loops: int = 2) -> ModelConfig:
    return ModelConfig(
        model_type="dory2",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        layer_types=["linear_attention", "full_attention", "mlp"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=2,
        linear_num_householder=2,
        n_input_layers=1,
        n_recurrent_layers=1,
        n_output_layers=1,
        n_recurrent_loops=n_loops,
        loop_conditioning_hidden_size=16,
        loop_conditioning_max_loops=4,
        loop_adapter_rank=8,
    )


def test_dory2_cond_cache_matches_uncached_logits():
    mx.random.seed(0)
    cfg = _tiny_dory2_config(n_loops=2)
    model = Model(cfg)
    tokens = mx.array([[1, 5, 9, 12]])

    # Training mode bypasses _cond_cache
    model.train()
    out_uncached = model(tokens).logits
    mx.eval(out_uncached)
    assert len(model.language_model.model._cond_cache) == 0

    # Eval mode populates _cond_cache and produces identical logits
    model.eval()
    for loops in (1, 2):
        model.config.n_recurrent_loops = loops
        model.train()
        ref = model(tokens).logits
        model.eval()
        cached = model(tokens).logits
        mx.eval(ref, cached)
        assert loops in model.language_model.model._cond_cache
        assert mx.allclose(ref, cached, atol=1e-5, rtol=1e-5).item()
