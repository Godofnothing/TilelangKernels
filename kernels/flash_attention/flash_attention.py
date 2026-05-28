import tilelang
import tilelang.language as T
import torch

tilelang.set_log_level("ERROR")

LOG_2_E = 1.4426950408889634074

@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
)
def _flash_attention_kernel(
    batch_size: int,
    num_attn_heads: int,
    num_kv_heads: int,
    q_seqlen: int,
    kv_seqlen: int,
    head_dim: int,
    is_causal: bool,
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
    threads: int = 256,
    num_stages: int = 2,
):
    assert num_attn_heads % num_kv_heads == 0

    softmax_scale = LOG_2_E * head_dim ** -0.5
    num_kv_groups = num_attn_heads // num_kv_heads
    num_q_blocks = T.ceildiv(q_seqlen, BLOCK_M)

    q_shape = (batch_size, num_attn_heads, q_seqlen, head_dim)
    kv_shape = (batch_size, num_kv_heads, kv_seqlen, head_dim)
    o_shape = (batch_size, num_attn_heads, q_seqlen, head_dim)

    dtype = T.bfloat16
    acc_dtype = T.float32

    @T.prim_func
    def main(
        Q: T.Tensor(q_shape, dtype),
        K: T.Tensor(kv_shape, dtype),
        V: T.Tensor(kv_shape, dtype),
        O: T.Tensor(o_shape, dtype),
    ):
        with T.Kernel(num_q_blocks, batch_size, num_attn_heads, threads=threads) as (bx, by, bz):

            # Prepare accumulators
            o_acc = T.alloc_fragment((BLOCK_M, head_dim), acc_dtype)
            m_i = T.alloc_fragment((BLOCK_M,), acc_dtype)
            m_prev = T.alloc_fragment((BLOCK_M,), acc_dtype)
            l_i = T.alloc_fragment((BLOCK_M,), acc_dtype)
            scale_factor = T.alloc_fragment((BLOCK_M,), acc_dtype)
            row_sum = T.alloc_fragment((BLOCK_M,), acc_dtype)

            T.clear(o_acc)
            T.fill(m_i, -T.infinity(acc_dtype))
            T.clear(l_i)

            q_idx = bx * BLOCK_M

            # Shared memory
            Q_shared = T.alloc_shared((BLOCK_M, head_dim), dtype)
            K_shared = T.alloc_shared((BLOCK_N, head_dim), dtype)
            V_shared = T.alloc_shared((BLOCK_N, head_dim), dtype)

            s_acc = T.alloc_fragment((BLOCK_M, BLOCK_N), acc_dtype)
            s_acc_cast = T.alloc_fragment((BLOCK_M, BLOCK_N), dtype)

            T.copy(Q[by, bz, q_idx:q_idx + BLOCK_M, :], Q_shared)

            num_kv_blocks = (
                T.ceildiv(q_idx + BLOCK_M, BLOCK_N)
                if is_causal
                else T.ceildiv(kv_seqlen, BLOCK_N)
            )

            for k in T.Pipelined(num_kv_blocks, num_stages=num_stages):

                kv_idx = k * BLOCK_N

                T.copy(
                    K[by, bz // num_kv_groups, kv_idx:kv_idx + BLOCK_N, :],
                    K_shared,
                )

                T.copy(
                    V[by, bz // num_kv_groups, kv_idx:kv_idx + BLOCK_N, :],
                    V_shared,
                )

                if is_causal:
                    for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                        s_acc[i, j] = T.if_then_else(
                            q_idx + i >= kv_idx + j,
                            0,
                            -T.infinity(acc_dtype),
                        )
                else:
                    T.clear(s_acc)

                T.gemm(
                    Q_shared,
                    K_shared,
                    s_acc,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullRow,
                )

                T.copy(m_i, m_prev)

                T.reduce_max(s_acc, m_i, dim=1, clear=False)

                for i in T.Parallel(BLOCK_M):
                    m_i[i] = T.max(m_i[i], m_prev[i])
                    scale_factor[i] = T.exp2(
                        softmax_scale * (m_prev[i] - m_i[i])
                    )

                for i, j in T.Parallel(BLOCK_M, head_dim):
                    o_acc[i, j] *= scale_factor[i]

                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    s_acc[i, j] = T.exp2(
                        softmax_scale * (s_acc[i, j] - m_i[i])
                    )

                T.reduce_sum(s_acc, row_sum, dim=1, clear=True)

                for i in T.Parallel(BLOCK_M):
                    l_i[i] = l_i[i] * scale_factor[i] + row_sum[i]

                T.copy(s_acc, s_acc_cast)

                T.gemm(
                    s_acc_cast,
                    V_shared,
                    o_acc,
                    policy=T.GemmWarpPolicy.FullRow,
                )

            l_inv = T.alloc_fragment((BLOCK_M,), acc_dtype)

            for i in T.Parallel(BLOCK_M):
                l_inv[i] = 1.0 / T.if_then_else(
                    l_i[i] > 1e-6,
                    l_i[i],
                    1.0,
                )

            for i, j in T.Parallel(BLOCK_M, head_dim):
                O[by, bz, q_idx + i, j] = o_acc[i, j] * l_inv[i]

    return main


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = False): 
    batch_size, num_attn_heads, q_seqlen, head_dim = q.shape 
    batch_size, num_kv_heads, kv_seqlen, head_dim = k.shape 
    o = torch.empty_like(q) 
    
    kernel = _flash_attention_kernel(
        batch_size=batch_size, 
        num_attn_heads=num_attn_heads, 
        num_kv_heads=num_kv_heads, 
        q_seqlen=q_seqlen, 
        kv_seqlen=kv_seqlen, 
        head_dim=head_dim, 
        is_causal=is_causal,
        BLOCK_M=64, 
        BLOCK_N=64,
        threads=128,
        num_stages=1 if is_causal else 2,
    ) 
    
    kernel(q, k, v, o) 
    
    return o
