"""Supplied CPU model operations and benchmark for Lab 3."""

from contextlib import contextmanager
from statistics import median
from time import perf_counter

import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def load_model(model_dir=None):
    """Load the public checkpoint or a local copy into CPU memory."""
    source = model_dir or MODEL_ID
    options = {"local_files_only": True} if model_dir else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32, **options)
    return tokenizer, model.cpu().eval()


def project(layer, hidden, rotary):
    """Compute queries, keys and values and apply rotary positions to Q and K."""
    attn = layer.self_attn
    x = layer.input_layernorm(hidden)
    shape = (*x.shape[:2], -1, attn.head_dim)
    q = attn.q_proj(x).reshape(shape).transpose(1, 2)
    k = attn.k_proj(x).reshape(shape).transpose(1, 2)
    v = attn.v_proj(x).reshape(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *rotary)
    return q, k, v


def finish_layer(layer, hidden, q, k, v, allowed):
    """Apply masked attention, then the layer's output and feed-forward projections."""
    attended = scaled_dot_product_attention(q, k, v, attn_mask=allowed, enable_gqa=True)
    hidden = hidden + layer.self_attn.o_proj(attended.transpose(1, 2).reshape_as(hidden))
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


@contextmanager
def input_lengths(model):
    """Record how many tokens the decoder embeds on each call."""
    lengths = []

    def record(module, args):
        lengths.append(args[0].size(1))

    handle = model.model.embed_tokens.register_forward_pre_hook(record)
    try:
        yield lengths
    finally:
        handle.remove()


@torch.inference_mode()
def benchmark(forward, cache_factory, token_ids, lengths=(32, 128, 256), steps=8, repeats=3):
    """Replay the same suffix in both modes and time prefill and decode separately."""
    if token_ids.size(1) < max(lengths) + steps:
        raise ValueError("The benchmark text is too short for the requested lengths.")

    def measure(length, cached):
        cache = cache_factory() if cached else None
        prompt = token_ids[:, :length]
        start = perf_counter()
        forward(prompt, cache)
        prefill_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        for end in range(length + 1, length + steps + 1):
            tokens = token_ids[:, end - 1 : end] if cached else token_ids[:, :end]
            forward(tokens, cache)
        decode_ms = (perf_counter() - start) * 1000 / steps
        return prefill_ms, decode_ms

    for mode in (False, True):
        measure(lengths[0], mode)
    rows = []
    for length in lengths:
        samples = {False: [], True: []}
        for trial in range(repeats):
            for cached in ((False, True) if trial % 2 == 0 else (True, False)):
                samples[cached].append(measure(length, cached))
        for cached, pairs in samples.items():
            prefills, decodes = zip(*pairs)
            rows.append({
                "prompt tokens": length,
                "cache": "on" if cached else "off",
                "prefill (ms)": median(prefills),
                "decode (ms/token)": median(decodes),
            })
    return rows
