import torch
import torch.nn.functional as F
from flash_attention import flash_attention

WARMUP = 25
REPS = 100
HEAD_DIM = 64
DTYPE = torch.bfloat16
DEVICE = "cuda"


def tflops(batch_size, num_q_heads, q_len, kv_len, head_dim, elapsed_ms):
    # QK^T + Attn*V, each is 2*B*H*Sq*Skv*D MACs
    flops = 4 * batch_size * num_q_heads * q_len * kv_len * head_dim
    return flops / (elapsed_ms * 1e-3) / 1e12


def bench(fn, *args, **kwargs):
    for _ in range(WARMUP):
        fn(*args, **kwargs)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(REPS):
        fn(*args, **kwargs)
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / REPS  # ms


def sdpa_reference(q, k, v, is_causal):
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)


def run_bench(batch_size, num_q_heads, num_kv_heads, q_len, kv_len, is_causal):
    q = torch.randn(batch_size, num_q_heads, q_len, HEAD_DIM, device=DEVICE, dtype=DTYPE)
    k = torch.randn(batch_size, num_kv_heads, kv_len, HEAD_DIM, device=DEVICE, dtype=DTYPE)
    v = torch.randn(batch_size, num_kv_heads, kv_len, HEAD_DIM, device=DEVICE, dtype=DTYPE)

    # Pre-compile the kernel
    flash_attention(q, k, v, is_causal=is_causal)

    t_flash = bench(flash_attention, q, k, v, is_causal=is_causal)
    t_sdpa = bench(sdpa_reference, q, k, v, is_causal)

    tf_flash = tflops(batch_size, num_q_heads, q_len, kv_len, HEAD_DIM, t_flash)
    tf_sdpa = tflops(batch_size, num_q_heads, q_len, kv_len, HEAD_DIM, t_sdpa)

    speedup = t_sdpa / t_flash

    return t_flash, tf_flash, t_sdpa, tf_sdpa, speedup


def main():
    configs = [
        # (batch, q_heads, kv_heads, q_len, kv_len, causal, label)
        # Vary batch size
        (1,  16, 16, 1024, 1024, False, "B=1,  MHA, S=1024"),
        (2,  16, 16, 1024, 1024, False, "B=2,  MHA, S=1024"),
        (4,  16, 16, 1024, 1024, False, "B=4,  MHA, S=1024"),
        (8,  16, 16, 1024, 1024, False, "B=8,  MHA, S=1024"),

        # Vary sequence length
        (2,  16, 16,  512,  512, False, "B=2,  MHA, S=512"),
        (2,  16, 16, 1024, 1024, False, "B=2,  MHA, S=1024"),
        (2,  16, 16, 2048, 2048, False, "B=2,  MHA, S=2048"),
        (2,  16, 16, 4096, 4096, False, "B=2,  MHA, S=4096"),

        # Vary head counts (GQA / MQA)
        (2,  16, 16, 1024, 1024, False, "B=2,  MHA  Hq=16 Hkv=16"),
        (2,  16,  4, 1024, 1024, False, "B=2,  GQA  Hq=16 Hkv=4"),
        (2,  16,  1, 1024, 1024, False, "B=2,  MQA  Hq=16 Hkv=1"),

        # Causal vs non-causal
        (2,  16, 16, 1024, 1024, False, "B=2,  MHA, S=1024, non-causal"),
        (2,  16, 16, 1024, 1024,  True, "B=2,  MHA, S=1024, causal"),
        (2,  16,  4, 1024, 1024, False, "B=2,  GQA, S=1024, non-causal"),
        (2,  16,  4, 1024, 1024,  True, "B=2,  GQA, S=1024, causal"),
    ]

    col_w = 34
    num_w = 10

    header = (
        f"{'Config':<{col_w}}"
        f"{'Flash (ms)':>{num_w}}"
        f"{'Flash (TF)':>{num_w}}"
        f"{'SDPA (ms)':>{num_w}}"
        f"{'SDPA (TF)':>{num_w}}"
        f"{'Speedup':>{num_w}}"
    )
    sep = "-" * len(header)

    print(f"\nhead_dim={HEAD_DIM}  dtype={DTYPE}  warmup={WARMUP}  reps={REPS}\n")
    print(header)
    print(sep)

    for batch, q_heads, kv_heads, q_len, kv_len, causal, label in configs:
        t_flash, tf_flash, t_sdpa, tf_sdpa, speedup = run_bench(
            batch, q_heads, kv_heads, q_len, kv_len, causal
        )
        print(
            f"{label:<{col_w}}"
            f"{t_flash:>{num_w}.3f}"
            f"{tf_flash:>{num_w}.2f}"
            f"{t_sdpa:>{num_w}.3f}"
            f"{tf_sdpa:>{num_w}.2f}"
            f"{speedup:>{num_w}.2f}x"
        )

    print(sep)


if __name__ == "__main__":
    main()
