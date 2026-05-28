import torch
import torch.nn.functional as F
from flash_attention import flash_attention

torch.manual_seed(0)


def reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
):
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)


def run_test(
    batch_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    q_len: int,
    kv_len: int,
    head_dim: int,
    causal: bool,
):
    print(
        f"\nTesting:"
        f" B={batch_size}"
        f" Hq={num_q_heads}"
        f" Hkv={num_kv_heads}"
        f" Q={q_len}"
        f" KV={kv_len}"
        f" D={head_dim}"
        f" causal={causal}"
    )

    device = "cuda"

    q = torch.randn(
        batch_size,
        num_q_heads,
        q_len,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )

    k = torch.randn(
        batch_size,
        num_kv_heads,
        kv_len,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )

    v = torch.randn(
        batch_size,
        num_kv_heads,
        kv_len,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )

    ref = reference_attention(
        q,
        k,
        v,
        is_causal=causal,
    )

    out = flash_attention(
        q,
        k,
        v,
        is_causal=causal,
    )

    ref_fp32 = ref.float()
    out_fp32 = out.float()

    max_abs_err = (ref_fp32 - out_fp32).abs().max().item()
    mean_abs_err = (ref_fp32 - out_fp32).abs().mean().item()

    ref_norm = ref_fp32.abs().max().clamp(min=1e-6)
    rel_err = max_abs_err / ref_norm.item()

    print(f"max_abs_err  = {max_abs_err:.6f}")
    print(f"mean_abs_err = {mean_abs_err:.6f}")
    print(f"rel_err      = {rel_err:.6f}")

    torch.testing.assert_close(
        out_fp32,
        ref_fp32,
        rtol=1e-2,
        atol=1e-2,
    )

    print("PASS")


if __name__ == "__main__":

    test_configs = [
        # Standard MHA
        (1, 8, 8, 128, 128, 64, False),
        (1, 8, 8, 128, 128, 64, True),

        # GQA
        (1, 16, 4, 128, 128, 64, False),
        (1, 16, 4, 128, 128, 64, True),

        # MQA
        (1, 16, 1, 128, 128, 64, False),
        (1, 16, 1, 128, 128, 64, True),

        # Longer seq
        (2, 16, 4, 256, 256, 64, False),
        (2, 16, 4, 256, 256, 64, True),
    ]

    for cfg in test_configs:
        run_test(*cfg)

    print("\nAll tests passed.")