use burn::{
    backend::{
        Backend, Dispatch, TensorMetadata, backend_extension,
        fusion::custom::TensorSpec,
        ops::{FloatTensorOps, IntTensorOps},
        tensor::{FloatTensor, IntTensor, QuantizedTensor},
        wgpu::CubeBackend,
    },
    tensor::{DType, FloatDType, IntDType, Shape},
};
use cubecl::prelude::*;

// Public wrapper in `src/kernels.rs`:
pub fn sample_topk_topp(
    logits: burn::Tensor<1>,
    temperature: f32,
    top_p: f32,
    rand_u01: f32,
    top_k: usize,
) -> burn::Tensor<1, burn::tensor::Int> {
    let idx = <Dispatch as CustomKernels>::sample_topk_topp(
        logits.into_dispatch(),
        1.0 / temperature,
        top_p,
        rand_u01,
        top_k,
    );
    burn::Tensor::<1, burn::tensor::Int>::from_dispatch(idx)
}


#[cube(launch)]
fn topk_partial_kernel(
    logits: &Tensor<f32>,          // [vocab]
    partial_vals: &mut Tensor<f32>, // [256 * k]
    partial_ids: &mut Tensor<i32>,  // [256 * k]
    #[comptime] vocab: usize,
    #[comptime] k: usize,
) {
    let bid = usize::cast_from(CUBE_POS_X);
    let tid = usize::cast_from(UNIT_POS);
    let zero = 0usize;
    let total_threads = 256usize * 256usize; // 65,536 threads cover 262,144 >= 259,840

    let mut smem_val = Shared::<[f32]>::new_slice(256usize);
    let mut smem_idx = Shared::<[i32]>::new_slice(256usize);

    let base_idx = bid * 256usize + tid;

    let idx0 = base_idx;
    let mut v0 = f32::new(-1.0e38f32);
    let mut i0 = i32::new(-1);
    if idx0 < vocab {
        v0 = logits[idx0];
        i0 = i32::cast_from(idx0);
    }

    let idx1 = base_idx + total_threads;
    let mut v1 = f32::new(-1.0e38f32);
    let mut i1 = i32::new(-1);
    if idx1 < vocab {
        v1 = logits[idx1];
        i1 = i32::cast_from(idx1);
    }

    let idx2 = base_idx + 2usize * total_threads;
    let mut v2 = f32::new(-1.0e38f32);
    let mut i2 = i32::new(-1);
    if idx2 < vocab {
        v2 = logits[idx2];
        i2 = i32::cast_from(idx2);
    }

    let idx3 = base_idx + 3usize * total_threads;
    let mut v3 = f32::new(-1.0e38f32);
    let mut i3 = i32::new(-1);
    if idx3 < vocab {
        v3 = logits[idx3];
        i3 = i32::cast_from(idx3);
    }

    let out_base = bid * k;

    for item in 0..k {
        let mut best_v = v0;
        let mut best_i = i0;
        if v1 > best_v {
            best_v = v1;
            best_i = i1;
        }
        if v2 > best_v {
            best_v = v2;
            best_i = i2;
        }
        if v3 > best_v {
            best_v = v3;
            best_i = i3;
        }

        smem_val[tid] = best_v;
        smem_idx[tid] = best_i;
        sync_cube();

        let mut stride = 128usize;
        while stride > 0 {
            if tid < stride {
                let other_v = smem_val[tid + stride];
                if other_v > smem_val[tid] {
                    smem_val[tid] = other_v;
                    smem_idx[tid] = smem_idx[tid + stride];
                }
            }
            sync_cube();
            stride = stride / 2;
        }

        let win_v = smem_val[zero];
        let win_i = smem_idx[zero];
        if tid == 0 {
            partial_vals[out_base + item] = win_v;
            partial_ids[out_base + item] = win_i;
        }
        if i0 == win_i {
            v0 = -1.0e38f32;
            i0 = -1;
        }
        if i1 == win_i {
            v1 = -1.0e38f32;
            i1 = -1;
        }
        if i2 == win_i {
            v2 = -1.0e38f32;
            i2 = -1;
        }
        if i3 == win_i {
            v3 = -1.0e38f32;
            i3 = -1;
        }
        sync_cube();
    }
}


#[cube(launch)]
fn topk_topp_sample_kernel(
    partial_vals: &Tensor<f32>, // [num_candidates]
    partial_ids: &Tensor<i32>,  // [num_candidates]
    output: &mut Tensor<i32>,   // [1]
    inv_temp: f32,
    top_p: f32,
    rand_u01: f32,
    #[comptime] num_candidates: usize,
    #[comptime] k: usize,
) {
    let tid = usize::cast_from(UNIT_POS);
    let zero = 0usize;

    let mut smem_val = Shared::<[f32]>::new_slice(256usize);
    let mut smem_idx = Shared::<[i32]>::new_slice(256usize);
    let mut top_vals = Shared::<[f32]>::new_slice(64usize);
    let mut top_ids = Shared::<[i32]>::new_slice(64usize);

    // Pure u32 bitmasks (slots 0..31 and 32..63) — avoids u64 emulation bugs on WGSL/RADV
    let mut mask_lo = u32::new(0i64);
    let mut mask_hi = u32::new(0i64);

    for item in 0..k {
        let mut local_v = f32::new(-1.0e38f32);
        let mut local_i = i32::new(-1);
        let mut local_slot = usize::new(0i64);

        let mut slot = usize::new(0i64);
        let mut idx = tid;
        while idx < num_candidates {
            let is_picked = if slot < 32usize {
                (mask_lo & (1u32 << u32::cast_from(slot))) != 0u32
            } else {
                (mask_hi & (1u32 << u32::cast_from(slot - 32usize))) != 0u32
            };
            if !is_picked {
                let v = partial_vals[idx];
                if v > local_v {
                    local_v = v;
                    local_i = partial_ids[idx];
                    local_slot = slot;
                }
            }
            idx += 256usize;
            slot += 1usize;
        }

        smem_val[tid] = local_v;
        smem_idx[tid] = local_i;
        sync_cube();

        let mut stride = 128usize;
        while stride > 0 {
            if tid < stride {
                let other_v = smem_val[tid + stride];
                if other_v > smem_val[tid] {
                    smem_val[tid] = other_v;
                    smem_idx[tid] = smem_idx[tid + stride];
                }
            }
            sync_cube();
            stride = stride / 2;
        }

        let win_v = smem_val[zero];
        let win_i = smem_idx[zero];
        if tid == 0 {
            top_vals[item] = win_v;
            top_ids[item] = win_i;
        }
        if local_i == win_i && win_i >= 0 {
            if local_slot < 32usize {
                mask_lo = mask_lo | (1u32 << u32::cast_from(local_slot));
            } else {
                mask_hi = mask_hi | (1u32 << u32::cast_from(local_slot - 32usize));
            }
        }
        sync_cube();
    }

    // Thread 0 performs softmax, top-p nucleus cutoff, and multinomial draw on `top_vals[0..k]`
    if tid == 0 {
        let max_v = top_vals[zero] * inv_temp;
        let mut sum_exp = 0.0f32;
        for i in 0..k {
            let e = f32::exp(top_vals[i] * inv_temp - max_v);
            top_vals[i] = e;
            sum_exp += e;
        }

        let inv_sum = 1.0f32 / sum_exp;
        let mut cum_p = 0.0f32;
        let mut cutoff = usize::cast_from(k);

        let mut found_cut = 0usize;
        for i in 0..k {
            let p = top_vals[i] * inv_sum;
            top_vals[i] = p;
            if found_cut == 0 {
                cum_p += p;
                if top_p < 1.0f32 && cum_p >= top_p {
                    cutoff = i + 1;
                    found_cut = 1;
                }
            }
        }

        let mut total_p = 0.0f32;
        for i in 0..cutoff {
            total_p += top_vals[i];
        }

        let mut r = rand_u01 * total_p;
        let mut chosen = top_ids[zero];
        let mut picked = 0usize;
        for i in 0..cutoff {
            if picked == 0 {
                r -= top_vals[i];
                if r <= 0.0f32 {
                    chosen = top_ids[i];
                    picked = 1;
                }
            }
        }
        output[zero] = chosen;
    }
}





// Public wrappers in `src/kernels.rs`:
#[allow(clippy::too_many_arguments)]
pub fn mla_dual_rmsnorm(
    q_raw: burn::Tensor<3>,
    kv_full: burn::Tensor<3>,
    q_norm_w: burn::Tensor<1>,
    kv_norm_w: burn::Tensor<1>,
    q_eps: f32,
    kv_eps: f32,
) -> (burn::Tensor<3>, burn::Tensor<3>) {
    let q_rank = q_raw.dims()[2];
    let kv_rank = kv_norm_w.dims()[0];
    let kv_total = kv_full.dims()[2];
    let (q_lat, kv_lat) = <Dispatch as CustomKernels>::mla_dual_rmsnorm(
        q_raw.reshape([q_rank]).into_dispatch(),
        kv_full.reshape([kv_total]).into_dispatch(),
        q_norm_w.into_dispatch(),
        kv_norm_w.into_dispatch(),
        q_eps,
        kv_eps,
        q_rank,
        kv_rank,
    );
    (
        burn::Tensor::<3>::from_dispatch(q_lat),
        burn::Tensor::<3>::from_dispatch(kv_lat),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn mla_kv_append(
    kv_b_out: burn::Tensor<3>,
    kv_full: burn::Tensor<3>,
    prev_k: burn::Tensor<4>,
    prev_v: burn::Tensor<4>,
    kv_lora_rank: usize,
    qk_nope: usize,
    qk_pe: usize,
    v_dim: usize,
) -> (burn::Tensor<4>, burn::Tensor<4>) {
    let kv_b_len = kv_b_out.dims()[2];
    let kv_total = kv_full.dims()[2];
    let (next_k, next_v) = <Dispatch as CustomKernels>::mla_kv_append(
        kv_b_out.reshape([kv_b_len]).into_dispatch(),
        kv_full.reshape([kv_total]).into_dispatch(),
        prev_k.into_dispatch(),
        prev_v.into_dispatch(),
        kv_lora_rank,
        qk_nope,
        qk_pe,
        v_dim,
    );
    (
        burn::Tensor::<4>::from_dispatch(next_k),
        burn::Tensor::<4>::from_dispatch(next_v),
    )
}

pub fn mla_decode_attn_gate(
    q: burn::Tensor<3>,
    k_cache: burn::Tensor<4>,
    v_cache: burn::Tensor<4>,
    gate: Option<burn::Tensor<3>>,
    softmax_scale: f32,
) -> burn::Tensor<3> {
    let q_len = q.dims()[2];
    let (gate_tensor, has_gate) = match gate {
        Some(g) => {
            let g_len = g.dims()[2];
            (g.reshape([g_len]), 1usize)
        }
        None => (burn::Tensor::<1>::zeros([1], &q.device()), 0usize),
    };
    let out = <Dispatch as CustomKernels>::mla_decode_attn_gate(
        q.reshape([q_len]).into_dispatch(),
        k_cache.into_dispatch(),
        v_cache.into_dispatch(),
        gate_tensor.into_dispatch(),
        softmax_scale,
        has_gate,
    );
    burn::Tensor::<3>::from_dispatch(out)
}



#[cube(launch)]
fn mla_dual_rmsnorm_kernel(
    q_raw: &Tensor<f32>,         // [q_rank]
    kv_full: &Tensor<f32>,       // [kv_lora_rank + qk_pe]
    q_norm_w: &Tensor<f32>,      // [q_rank]
    kv_norm_w: &Tensor<f32>,     // [kv_lora_rank]
    q_lat_out: &mut Tensor<f32>, // [1, 1, q_rank]
    kv_lat_out: &mut Tensor<f32>,// [1, 1, kv_lora_rank]
    q_eps: f32,
    kv_eps: f32,
    #[comptime] q_rank: usize,
    #[comptime] kv_rank: usize,
) {
    let tid = usize::cast_from(UNIT_POS);
    let zero = 0usize;
    let mut smem = Shared::<[f32]>::new_slice(512usize);

    let mut q_sq = 0.0f32;
    let mut i = tid;
    while i < q_rank {
        let v = q_raw[i];
        q_sq += v * v;
        i += 256;
    }

    let mut kv_sq = 0.0f32;
    let mut j = tid;
    while j < kv_rank {
        let v = kv_full[j];
        kv_sq += v * v;
        j += 256;
    }

    smem[tid] = q_sq;
    smem[256 + tid] = kv_sq;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
            smem[256 + tid] = smem[256 + tid] + smem[256 + tid + stride];
        }
        sync_cube();
        stride = stride / 2;
    }

    let inv_q = 1.0f32 / f32::sqrt(smem[zero] / f32::cast_from(q_rank) + q_eps);
    let inv_kv = 1.0f32 / f32::sqrt(smem[256 + zero] / f32::cast_from(kv_rank) + kv_eps);
    sync_cube();

    let mut i2 = tid;
    while i2 < q_rank {
        q_lat_out[i2] = q_raw[i2] * inv_q * q_norm_w[i2];
        i2 += 256;
    }
    let mut j2 = tid;
    while j2 < kv_rank {
        kv_lat_out[j2] = kv_full[j2] * inv_kv * kv_norm_w[j2];
        j2 += 256;
    }
}

#[cube(launch)]
fn mla_kv_append_kernel(
    kv_b_out: &Tensor<f32>,    // [num_heads * (qk_nope + v_dim)]
    kv_full: &Tensor<f32>,     // [kv_lora_rank + qk_pe] (k_pe at kv_lora_rank..)
    prev_k: &Tensor<f32>,      // [1, num_heads, prev_len, q_head_dim]
    prev_v: &Tensor<f32>,      // [1, num_heads, prev_len, v_dim]
    next_k: &mut Tensor<f32>,  // [1, num_heads, prev_len + 1, q_head_dim]
    next_v: &mut Tensor<f32>,  // [1, num_heads, prev_len + 1, v_dim]
    prev_len: usize,
    #[comptime] kv_lora_rank: usize,
    #[comptime] qk_nope: usize,
    #[comptime] qk_pe: usize,
    #[comptime] v_dim: usize,
) {
    // 1 workgroup per head (`CubeCount::Static(num_heads, 1, 1)`), 256 threads
    let h = usize::cast_from(CUBE_POS_X);
    let tid = usize::cast_from(UNIT_POS);
    let q_head_dim = qk_nope + qk_pe;
    let new_len = prev_len + 1;

    let pk_s1 = prev_k.stride(1);
    let pk_s2 = prev_k.stride(2);
    let pv_s1 = prev_v.stride(1);
    let pv_s2 = prev_v.stride(2);

    // 1. Copy previous K & V tokens for head `h`
    let total_prev_k = prev_len * q_head_dim;
    let mut idx = tid;
    while idx < total_prev_k {
        let t = idx / q_head_dim;
        let d = idx % q_head_dim;
        next_k[(h * new_len + t) * q_head_dim + d] = prev_k[h * pk_s1 + t * pk_s2 + d];
        idx += 256;
    }

    let total_prev_v = prev_len * v_dim;
    let mut v_idx = tid;
    while v_idx < total_prev_v {
        let t = v_idx / v_dim;
        let d = v_idx % v_dim;
        next_v[(h * new_len + t) * v_dim + d] = prev_v[h * pv_s1 + t * pv_s2 + d];
        v_idx += 256;
    }

    // 2. Append new K = [k_nope | k_pe] and new V at t = prev_len
    let kvb_base = h * (qk_nope + v_dim);
    let dst_k_base = (h * new_len + prev_len) * q_head_dim;
    let dst_v_base = (h * new_len + prev_len) * v_dim;

    let mut d = tid;
    while d < q_head_dim {
        let val = if d < qk_nope {
            kv_b_out[kvb_base + d]
        } else {
            kv_full[kv_lora_rank + (d - qk_nope)]
        };
        next_k[dst_k_base + d] = val;
        d += 256;
    }

    let mut dv = tid;
    while dv < v_dim {
        next_v[dst_v_base + dv] = kv_b_out[kvb_base + qk_nope + dv];
        dv += 256;
    }
}

#[cube(launch)]
fn mla_decode_attn_gate_kernel(
    q: &Tensor<f32>,           // [num_heads * q_head_dim]
    k_cache: &Tensor<f32>,     // [1, num_heads, kv_len, q_head_dim]
    v_cache: &Tensor<f32>,     // [1, num_heads, kv_len, v_dim]
    gate: &Tensor<f32>,        // [num_heads * v_dim] (ignored if has_gate == 0)
    out: &mut Tensor<f32>,     // [1, 1, num_heads * v_dim]
    softmax_scale: f32,
    kv_len: usize,
    has_gate: usize,
    #[comptime] q_head_dim: usize,
    #[comptime] v_dim: usize,
) {
    // 1 workgroup per head (`CubeCount::Static(num_heads, 1, 1)`), 256 threads
    // Each thread `d` (`tid < v_dim`) maintains online softmax over `t = 0..kv_len`
    let h = usize::cast_from(CUBE_POS_X);
    let tid = usize::cast_from(UNIT_POS);
    let zero = 0usize;

    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let q_base = h * q_head_dim;
    let k_head_base = h * kv_len * q_head_dim;
    let v_head_base = h * kv_len * v_dim;

    let mut m_prev = f32::new(-1.0e30f32);

    let mut l_prev = 0.0f32;
    let mut acc_v = 0.0f32;

    for t in 0..kv_len {
        let k_row = k_head_base + t * q_head_dim;
        let mut partial_dot = 0.0f32;
        let mut d = tid;
        while d < q_head_dim {
            partial_dot += q[q_base + d] * k_cache[k_row + d];
            d += 256;
        }
        smem[tid] = partial_dot;
        sync_cube();

        let mut stride = 128usize;
        while stride > 0 {
            if tid < stride {
                smem[tid] = smem[tid] + smem[tid + stride];
            }
            sync_cube();
            stride = stride / 2;
        }

        let score = smem[zero] * softmax_scale;
        let m_new = if score > m_prev { score } else { m_prev };
        let exp_prev = f32::exp(m_prev - m_new);
        let exp_curr = f32::exp(score - m_new);
        let l_new = l_prev * exp_prev + exp_curr;

        if tid < v_dim {
            let v_val = v_cache[v_head_base + t * v_dim + tid];
            acc_v = acc_v * exp_prev + exp_curr * v_val;
        }

        m_prev = m_new;
        l_prev = l_new;
        sync_cube();
    }

    if tid < v_dim {
        let out_idx = h * v_dim + tid;
        let mut res = acc_v / l_prev;
        if has_gate != 0 {
            let g = gate[out_idx];
            let sig_g = 1.0f32 / (1.0f32 + f32::exp(-g));
            res = res * sig_g;
        }
        out[out_idx] = res;
    }
}



// Public wrappers in `src/kernels.rs`:
pub fn q8_gemv_4way(
    hidden_states: burn::Tensor<3>,
    w0: burn::Tensor<2>,
    w1: burn::Tensor<2>,
    w2: burn::Tensor<2>,
    w3: burn::Tensor<2>,
) -> burn::Tensor<1> {
    let out = <Dispatch as CustomKernels>::q8_gemv_4way(
        hidden_states.squeeze_dim::<2>(0).squeeze_dim::<1>(0).into_dispatch(),
        w0.into_dispatch(),
        w1.into_dispatch(),
        w2.into_dispatch(),
        w3.into_dispatch(),
    );
    burn::Tensor::<1>::from_dispatch(out)
}

pub fn q8_gemv_2way_swiglu(
    hidden_states: burn::Tensor<3>,
    w0: burn::Tensor<2>,
    w1: burn::Tensor<2>,
) -> burn::Tensor<3> {
    let out = <Dispatch as CustomKernels>::q8_gemv_2way_swiglu(
        hidden_states.squeeze_dim::<2>(0).squeeze_dim::<1>(0).into_dispatch(),
        w0.into_dispatch(),
        w1.into_dispatch(),
    );
    burn::Tensor::<3>::from_dispatch(out)
}


#[cube(launch)]
fn q8_gemv_4way_partial_sum_kernel(
    hidden_states: &Tensor<f32>, // [in_dim]
    w0: &Tensor<u32>,            // [in_dim, out_dim / 4]
    s0: &Tensor<f32>,            // [in_dim, out_dim / 64]
    w1: &Tensor<u32>,            // [in_dim, out_dim / 4]
    s1: &Tensor<f32>,            // [in_dim, out_dim / 64]
    w2: &Tensor<u32>,            // [in_dim, out_dim / 4]
    s2: &Tensor<f32>,            // [in_dim, out_dim / 64]
    w3: &Tensor<u32>,            // [in_dim, out_dim / 4]
    s3: &Tensor<f32>,            // [in_dim, out_dim / 64]
    output: &mut Tensor<f32>,    // [num_splits, 4 * out_dim]
    #[comptime] in_dim: usize,
    #[comptime] out_dim: usize,
    #[comptime] num_splits: usize,
) {
    let pos = usize::cast_from(CUBE_POS_X * 256 + UNIT_POS);
    let total_out = 4 * out_dim;
    if pos >= total_out {
        terminate!()
    }
    let split = usize::cast_from(CUBE_POS_Y);
    let chunk_size = in_dim / num_splits;
    let row_start = chunk_size * split;

    let mat_idx = pos / out_dim;
    let local_pos = pos % out_dim;

    let words_per_row = out_dim / 4;
    let num_scales = out_dim / 64;
    let shift = (u32::cast_from(local_pos) % 4) * 8u32;
    let col = local_pos / 4;
    let scale_col = local_pos / 64;

    let mut acc = 0.0f32;
    let u = 8usize;
    if mat_idx == 0 {
        for blk in 0..(chunk_size / u) {
            #[unroll]
            for j in 0..u {
                let i = row_start + blk * u + j;
                let word = w0[words_per_row * i + col];
                let raw = (word >> shift) & 255u32;
                let signed = i32::cast_from(raw) - i32::cast_from(raw >= 128u32) * 256;
                acc += f32::cast_from(signed) * hidden_states[i] * s0[i * num_scales + scale_col];
            }
        }
    } else if mat_idx == 1 {
        for blk in 0..(chunk_size / u) {
            #[unroll]
            for j in 0..u {
                let i = row_start + blk * u + j;
                let word = w1[words_per_row * i + col];
                let raw = (word >> shift) & 255u32;
                let signed = i32::cast_from(raw) - i32::cast_from(raw >= 128u32) * 256;
                acc += f32::cast_from(signed) * hidden_states[i] * s1[i * num_scales + scale_col];
            }
        }
    } else if mat_idx == 2 {
        for blk in 0..(chunk_size / u) {
            #[unroll]
            for j in 0..u {
                let i = row_start + blk * u + j;
                let word = w2[words_per_row * i + col];
                let raw = (word >> shift) & 255u32;
                let signed = i32::cast_from(raw) - i32::cast_from(raw >= 128u32) * 256;
                acc += f32::cast_from(signed) * hidden_states[i] * s2[i * num_scales + scale_col];
            }
        }
    } else {
        for blk in 0..(chunk_size / u) {
            #[unroll]
            for j in 0..u {
                let i = row_start + blk * u + j;
                let word = w3[words_per_row * i + col];
                let raw = (word >> shift) & 255u32;
                let signed = i32::cast_from(raw) - i32::cast_from(raw >= 128u32) * 256;
                acc += f32::cast_from(signed) * hidden_states[i] * s3[i * num_scales + scale_col];
            }
        }
    }

    output[total_out * split + pos] = acc;
}

#[cube(launch)]
fn q8_gemv_2way_partial_sum_kernel(
    hidden_states: &Tensor<f32>, // [in_dim]
    w0: &Tensor<u32>,            // [in_dim, out_dim / 4]
    s0: &Tensor<f32>,            // [in_dim, out_dim / 64]
    w1: &Tensor<u32>,            // [in_dim, out_dim / 4]
    s1: &Tensor<f32>,            // [in_dim, out_dim / 64]
    output: &mut Tensor<f32>,    // [num_splits, 2 * out_dim]
    #[comptime] in_dim: usize,
    #[comptime] out_dim: usize,
    #[comptime] num_splits: usize,
) {
    let pos = usize::cast_from(CUBE_POS_X * 256 + UNIT_POS);
    let total_out = 2 * out_dim;
    if pos >= total_out {
        terminate!()
    }
    let split = usize::cast_from(CUBE_POS_Y);
    let chunk_size = in_dim / num_splits;
    let row_start = chunk_size * split;

    let mat_idx = pos / out_dim;
    let local_pos = pos % out_dim;

    let words_per_row = out_dim / 4;
    let num_scales = out_dim / 64;
    let shift = (u32::cast_from(local_pos) % 4) * 8u32;
    let col = local_pos / 4;
    let scale_col = local_pos / 64;

    let mut acc = 0.0f32;
    let u = 8usize;
    if mat_idx == 0 {
        for blk in 0..(chunk_size / u) {
            #[unroll]
            for j in 0..u {
                let i = row_start + blk * u + j;
                let word = w0[words_per_row * i + col];
                let raw = (word >> shift) & 255u32;
                let signed = i32::cast_from(raw) - i32::cast_from(raw >= 128u32) * 256;
                acc += f32::cast_from(signed) * hidden_states[i] * s0[i * num_scales + scale_col];
            }
        }
    } else {
        for blk in 0..(chunk_size / u) {
            #[unroll]
            for j in 0..u {
                let i = row_start + blk * u + j;
                let word = w1[words_per_row * i + col];
                let raw = (word >> shift) & 255u32;
                let signed = i32::cast_from(raw) - i32::cast_from(raw >= 128u32) * 256;
                acc += f32::cast_from(signed) * hidden_states[i] * s1[i * num_scales + scale_col];
            }
        }
    }

    output[total_out * split + pos] = acc;
}

#[cube(launch)]
fn q8_swiglu_reduction_kernel(
    input: &Tensor<f32>,      // [num_splits, 2 * dim]
    output: &mut Tensor<f32>, // [1, 1, dim]
    #[comptime] dim: usize,
    #[comptime] num_splits: usize,
) {
    let pos = ABSOLUTE_POS;
    if pos >= dim {
        terminate!()
    }
    let total_out = 2 * dim;
    let mut gate_acc = 0.0f32;
    let mut up_acc = 0.0f32;
    #[unroll]
    for i in 0..num_splits {
        gate_acc += input[total_out * i + pos];
        up_acc += input[total_out * i + dim + pos];
    }
    let silu_gate = gate_acc / (1.0f32 + f32::exp(-gate_acc));
    output[pos] = silu_gate * up_acc;
}


#[allow(clippy::too_many_arguments)]
pub fn rda_prep_step(
    qkvg: burn::Tensor<1>,        // [4 * proj_size]
    w_q: burn::Tensor<2>,         // [proj_size, K]
    w_k: burn::Tensor<2>,         // [proj_size, K]
    w_v: burn::Tensor<2>,         // [proj_size, K]
    conv_state: burn::Tensor<3>,  // [1, 3 * proj_size, K - 1]
    decay_raw: burn::Tensor<3>,   // [1, 1, proj_size]
    beta_raw: burn::Tensor<3>,    // [1, 1, num_heads]
    rda_delta: burn::Tensor<3>,   // [1, 1, num_heads]
    dt_bias: burn::Tensor<1>,     // [proj_size]
    a_log: burn::Tensor<1>,       // [num_heads]
    q_scale: f32,
    gate_lower_bound: Option<f32>,
    num_heads: usize,
    head_dim: usize,
    kernel_size: usize,
) -> (
    burn::Tensor<4>,
    burn::Tensor<4>,
    burn::Tensor<4>,
    burn::Tensor<3>,
    burn::Tensor<4>,
    burn::Tensor<3>,
) {
    let proj_size = num_heads * head_dim;
    let bound = gate_lower_bound.unwrap_or(1.0);
    let (q, k, v, next_conv, log_alpha, beta) = <Dispatch as CustomKernels>::rda_prep_step(
        qkvg.into_dispatch(),
        w_q.into_dispatch(),
        w_k.into_dispatch(),
        w_v.into_dispatch(),
        conv_state.into_dispatch(),
        decay_raw.reshape([proj_size]).into_dispatch(),
        beta_raw.reshape([num_heads]).into_dispatch(),
        rda_delta.reshape([num_heads]).into_dispatch(),
        dt_bias.into_dispatch(),
        a_log.into_dispatch(),
        q_scale,
        bound,
        num_heads,
        head_dim,
        kernel_size,
    );
    (
        burn::Tensor::<4>::from_dispatch(q),
        burn::Tensor::<4>::from_dispatch(k),
        burn::Tensor::<4>::from_dispatch(v),
        burn::Tensor::<3>::from_dispatch(next_conv),
        burn::Tensor::<4>::from_dispatch(log_alpha),
        burn::Tensor::<3>::from_dispatch(beta),
    )
}

pub fn head_rmsnorm_gate(
    x: burn::Tensor<4>,           // [1, 1, num_heads, head_dim]
    qkvg: burn::Tensor<1>,        // [4 * proj_size]
    norm_weight: burn::Tensor<1>, // [head_dim]
    eps: f32,
    num_heads: usize,
    head_dim: usize,
) -> burn::Tensor<3> {
    let proj_size = num_heads * head_dim;
    let out = <Dispatch as CustomKernels>::head_rmsnorm_gate(
        x.reshape([proj_size]).into_dispatch(),
        qkvg.into_dispatch(),
        norm_weight.into_dispatch(),
        eps,
        num_heads,
        head_dim,
    );
    burn::Tensor::<3>::from_dispatch(out)
}



#[cube(launch)]
fn rda_prep_step_kernel(
    qkvg: &Tensor<f32>,               // [4 * proj_size]
    w_q: &Tensor<f32>,                // [proj_size, K]
    w_k: &Tensor<f32>,                // [proj_size, K]
    w_v: &Tensor<f32>,                // [proj_size, K]
    conv_state: &Tensor<f32>,         // [3 * proj_size, K - 1]
    decay_raw: &Tensor<f32>,          // [proj_size]
    beta_raw: &Tensor<f32>,           // [num_heads]
    rda_delta: &Tensor<f32>,          // [num_heads]
    dt_bias: &Tensor<f32>,            // [proj_size]
    a_log: &Tensor<f32>,              // [num_heads]
    q_out: &mut Tensor<f32>,          // [1, 1, num_heads, head_dim]
    k_out: &mut Tensor<f32>,          // [1, 1, num_heads, head_dim]
    v_out: &mut Tensor<f32>,          // [1, 1, num_heads, head_dim]
    next_conv: &mut Tensor<f32>,      // [1, 3 * proj_size, K - 1]
    log_alpha_out: &mut Tensor<f32>,  // [1, 1, num_heads, head_dim]
    beta_out: &mut Tensor<f32>,       // [1, 1, num_heads]
    q_scale: f32,
    gate_lower_bound: f32,            // <= 0.0 means Some(bound), > 0.0 means None
    #[comptime] num_heads: usize,
    #[comptime] head_dim: usize,
    #[comptime] kernel_size: usize,
) {
    let h = usize::cast_from(CUBE_POS_X);
    let tid = usize::cast_from(UNIT_POS);
    let zero = 0usize;
    let proj_size = num_heads * head_dim;
    let hist_len = kernel_size - 1;
    let cs_s1 = conv_state.stride(1);
    let cs_s2 = conv_state.stride(2);

    let mut smem = Shared::<[f32]>::new_slice(512usize);

    let mut q_sq = 0.0f32;
    let mut k_sq = 0.0f32;

    let mut d = tid;
    while d < head_dim {
        let ch = h * head_dim + d;
        let w_off = ch * kernel_size;

        // Q conv + silu
        let ch_q = ch;
        let st_q = ch_q * hist_len;
        let mut acc_q = 0.0f32;
        for t in 0..hist_len {
            let s_val = conv_state[ch_q * cs_s1 + t * cs_s2];
            acc_q += s_val * w_q[w_off + t];
            if t + 1 < hist_len {
                next_conv[st_q + t] = conv_state[ch_q * cs_s1 + (t + 1) * cs_s2];
            }
        }
        let xq = qkvg[ch];
        if hist_len > 0 {
            next_conv[st_q + hist_len - 1] = xq;
        }
        acc_q += xq * w_q[w_off + hist_len];
        let sq_val = acc_q / (1.0f32 + f32::exp(-acc_q));

        // K conv + silu
        let ch_k = proj_size + ch;
        let st_k = ch_k * hist_len;
        let mut acc_k = 0.0f32;
        for t in 0..hist_len {
            let s_val = conv_state[ch_k * cs_s1 + t * cs_s2];
            acc_k += s_val * w_k[w_off + t];
            if t + 1 < hist_len {
                next_conv[st_k + t] = conv_state[ch_k * cs_s1 + (t + 1) * cs_s2];
            }
        }
        let xk = qkvg[proj_size + ch];
        if hist_len > 0 {
            next_conv[st_k + hist_len - 1] = xk;
        }
        acc_k += xk * w_k[w_off + hist_len];
        let sk_val = acc_k / (1.0f32 + f32::exp(-acc_k));

        // V conv + silu
        let ch_v = 2 * proj_size + ch;
        let st_v = ch_v * hist_len;
        let mut acc_v = 0.0f32;
        for t in 0..hist_len {
            let s_val = conv_state[ch_v * cs_s1 + t * cs_s2];
            acc_v += s_val * w_v[w_off + t];
            if t + 1 < hist_len {
                next_conv[st_v + t] = conv_state[ch_v * cs_s1 + (t + 1) * cs_s2];
            }
        }
        let xv = qkvg[2 * proj_size + ch];
        if hist_len > 0 {
            next_conv[st_v + hist_len - 1] = xv;
        }
        acc_v += xv * w_v[w_off + hist_len];
        let sv_val = acc_v / (1.0f32 + f32::exp(-acc_v));

        q_out[ch] = sq_val;
        k_out[ch] = sk_val;
        v_out[ch] = sv_val;

        q_sq += sq_val * sq_val;
        k_sq += sk_val * sk_val;
        d += 256;
    }

    smem[tid] = q_sq;
    smem[256 + tid] = k_sq;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
            smem[256 + tid] = smem[256 + tid] + smem[256 + tid + stride];
        }
        sync_cube();
        stride = stride / 2;
    }

    let inv_q = (1.0f32 / f32::sqrt(smem[zero] + 1e-6f32)) * q_scale;
    let inv_k = 1.0f32 / f32::sqrt(smem[256 + zero] + 1e-6f32);
    sync_cube();

    let b_raw = beta_raw[h];
    let b_plus_d = b_raw + rda_delta[h];
    let beta_val = 1.0f32 / (1.0f32 + f32::exp(-b_raw));
    let ls_b = -f32::ln(1.0f32 + f32::exp(-b_raw));
    let ls_bd = -f32::ln(1.0f32 + f32::exp(-b_plus_d));
    let v_ratio = f32::exp(ls_b - ls_bd);
    let a_exp = f32::exp(a_log[h]);

    if tid == 0 {
        beta_out[h] = beta_val;
    }

    let mut d2 = tid;
    while d2 < head_dim {
        let ch = h * head_dim + d2;
        q_out[ch] = q_out[ch] * inv_q;
        k_out[ch] = k_out[ch] * inv_k;
        v_out[ch] = v_out[ch] * v_ratio;

        let scaled = a_exp * (decay_raw[ch] + dt_bias[ch]);
        let la = if gate_lower_bound <= 0.0f32 {
            gate_lower_bound * (1.0f32 / (1.0f32 + f32::exp(-scaled)))
        } else {
            f32::ln(1.0f32 + f32::exp(scaled))
        };
        log_alpha_out[ch] = la;
        d2 += 256;
    }
}

#[cube(launch)]
fn head_rmsnorm_gate_kernel(
    x: &Tensor<f32>,           // [num_heads, head_dim]
    qkvg: &Tensor<f32>,        // [4 * proj_size] (gate starts at 3 * proj_size)
    norm_weight: &Tensor<f32>, // [head_dim]
    out: &mut Tensor<f32>,     // [1, 1, num_heads * head_dim]
    eps: f32,
    #[comptime] num_heads: usize,
    #[comptime] head_dim: usize,
) {
    let h = usize::cast_from(CUBE_POS_X);
    let tid = usize::cast_from(UNIT_POS);
    let zero = 0usize;
    let base = h * head_dim;
    let gate_offset = 3 * num_heads * head_dim;

    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut sq = 0.0f32;
    let mut d = tid;
    while d < head_dim {
        let v = x[base + d];
        sq += v * v;
        d += 256;
    }
    smem[tid] = sq;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
        stride = stride / 2;
    }
    let inv_rms = 1.0f32 / f32::sqrt(smem[zero] / f32::cast_from(head_dim) + eps);
    sync_cube();

    let mut d2 = tid;
    while d2 < head_dim {
        let ch = base + d2;
        let g = qkvg[gate_offset + ch];
        let sig_g = 1.0f32 / (1.0f32 + f32::exp(-g));
        out[ch] = x[ch] * inv_rms * norm_weight[d2] * sig_g;
        d2 += 256;
    }
}


// Public wrapper in `src/kernels.rs`:
#[allow(clippy::too_many_arguments)]
pub fn ple_gate_fused(
    stream: burn::Tensor<4>,      // [1, 1, n, C]
    gate_w: burn::Tensor<2>,      // [W, C]
    layer_input: burn::Tensor<3>, // [1, 1, W]
    proj_w: burn::Tensor<2>,      // [C, W]
    norm_weight: burn::Tensor<1>, // [C]
    norm_eps: f32,
) -> burn::Tensor<4> {
    let [_, _, n, dim] = stream.dims();
    let [_, _, width] = layer_input.dims();
    let out = <Dispatch as CustomKernels>::ple_gate_fused(
        stream.into_dispatch(),
        gate_w.into_dispatch(),
        layer_input.reshape([width]).into_dispatch(),
        proj_w.into_dispatch(),
        norm_weight.into_dispatch(),
        norm_eps,
        n,
        dim,
        width,
    );
    burn::Tensor::<4>::from_dispatch(out)
}

#[cube(launch)]
fn ple_gate_up_kernel(
    stream: &Tensor<f32>,        // [n, C]
    gate_w: &Tensor<f32>,        // [W, C]
    layer_input: &Tensor<f32>,   // [W]
    gated_out: &mut Tensor<f32>, // [W]
    #[comptime] n: usize,
    #[comptime] dim: usize,
) {
    // 1 workgroup per output `w` (`CubeCount::Static(width, 1, 1)`), 256 threads reduce `dim`
    let w = usize::cast_from(CUBE_POS_X);
    let tid = usize::cast_from(UNIT_POS);
    let zero = 0usize;
    let inv_n = 1.0f32 / f32::cast_from(n);
    let row_offset = w * dim;

    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut partial = 0.0f32;
    let mut c = tid;
    while c < dim {
        let mut mean_c = 0.0f32;
        for s in 0..n {
            mean_c += stream[s * dim + c];
        }
        partial += gate_w[row_offset + c] * (mean_c * inv_n);
        c += 256;
    }
    smem[tid] = partial;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
        stride = stride / 2;
    }

    if tid == 0 {
        let acc = smem[zero];
        let k0 = 0.7978846f32;
        let k1 = 0.044715f32;
        let inner = k0 * (acc + k1 * acc * acc * acc);
        let gelu = 0.5f32 * acc * (1.0f32 + f32::tanh(inner));
        gated_out[w] = gelu * layer_input[w];
    }
}


#[cube(launch)]
fn ple_gate_down_proj_kernel(
    gated: &Tensor<f32>,         // [W]
    proj_w: &Tensor<f32>,        // [C, W]
    proj_out: &mut Tensor<f32>,  // [C]
    #[comptime] width: usize,
) {
    // 1 workgroup per output channel `c` (`CubeCount::Static(dim, 1, 1)`), 100% coalesced!
    let c = usize::cast_from(CUBE_POS_X);
    let tid = usize::cast_from(UNIT_POS);
    let zero = 0usize;
    let row_offset = c * width;

    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut partial = 0.0f32;
    let mut w = tid;
    while w < width {
        partial += proj_w[row_offset + w] * gated[w];
        w += 256;
    }
    smem[tid] = partial;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
        stride = stride / 2;
    }

    if tid == 0 {
        proj_out[c] = smem[zero];
    }
}

#[cube(launch)]
fn ple_gate_norm_add_kernel(
    stream: &Tensor<f32>,         // [n, C]
    proj: &Tensor<f32>,           // [C]
    norm_weight: &Tensor<f32>,    // [C]
    out_stream: &mut Tensor<f32>, // [1, 1, n, C]
    norm_eps: f32,
    #[comptime] n: usize,
    #[comptime] dim: usize,
) {
    let tid = usize::cast_from(UNIT_POS);
    let zero = 0usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);

    let mut sq_sum = 0.0f32;
    let mut c = tid;
    while c < dim {
        let v = proj[c];
        sq_sum += v * v;
        c += 256;
    }
    smem[tid] = sq_sum;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
        stride = stride / 2;
    }
    let inv_rms = 1.0f32 / f32::sqrt(smem[zero] / f32::cast_from(dim) + norm_eps);
    sync_cube();

    let mut c2 = tid;
    while c2 < dim {
        let delta = proj[c2] * inv_rms * norm_weight[c2];
        for s in 0..n {
            out_stream[s * dim + c2] = stream[s * dim + c2] + delta;
        }
        c2 += 256;
    }
}



#[allow(clippy::too_many_arguments)]
pub fn mhc_route_and_agg_f32(
    stream: burn::Tensor<4>,
    phi_pre: burn::Tensor<2>,
    phi_post: burn::Tensor<2>,
    phi_z: burn::Tensor<2>,
    alpha_pre: burn::Tensor<1>,
    alpha_post: burn::Tensor<1>,
    alpha_z: burn::Tensor<1>,
    b_pre: burn::Tensor<1>,
    b_post: burn::Tensor<1>,
    b_z: burn::Tensor<1>,
    eta: burn::Tensor<1>,
    helmert: burn::Tensor<2>,
    chart_base: burn::Tensor<2>,
    norm_weight: burn::Tensor<1>,
    n: usize,
    dim: usize,
    eps: f32,
    post_factor: f32,
    norm_eps: f32,
) -> (burn::Tensor<3>, burn::Tensor<2>, burn::Tensor<3>) {
    let ensure_f32 = |t: burn::Tensor<2>| -> burn::Tensor<2> {
        if matches!(t.dtype(), burn::tensor::DType::QFloat(_)) {
            t.dequantize()
        } else {
            t
        }
    };
    let phi_pre = ensure_f32(phi_pre);
    let phi_post = ensure_f32(phi_post);
    let phi_z = ensure_f32(phi_z);

    let (branch_in, h_post, h_res) = <Dispatch as CustomKernels>::mhc_route_and_agg_f32(
        stream.reshape([n * dim]).into_dispatch(),
        phi_pre.into_dispatch(),
        phi_post.into_dispatch(),
        phi_z.into_dispatch(),
        alpha_pre.into_dispatch(),
        alpha_post.into_dispatch(),
        alpha_z.into_dispatch(),
        b_pre.into_dispatch(),
        b_post.into_dispatch(),
        b_z.into_dispatch(),
        eta.into_dispatch(),
        helmert.into_dispatch(),
        chart_base.into_dispatch(),
        norm_weight.into_dispatch(),
        n,
        dim,
        eps,
        post_factor,
        norm_eps,
    );
    (
        burn::Tensor::<3>::from_dispatch(branch_in),
        burn::Tensor::<2>::from_dispatch(h_post),
        burn::Tensor::<3>::from_dispatch(h_res),
    )
}


pub fn mhc_mix(
    stream: burn::Tensor<3>,     // [1, n, C]
    branch_out: burn::Tensor<2>, // [1, C]
    h_post: burn::Tensor<2>,     // [1, n]
    h_res: burn::Tensor<3>,      // [1, n, n]
) -> burn::Tensor<3> {
    let [_, n, dim] = stream.dims();
    let out = <Dispatch as CustomKernels>::mhc_mix(
        stream.into_dispatch(),
        branch_out.reshape([dim]).into_dispatch(),
        h_post.reshape([n]).into_dispatch(),
        h_res.reshape([n, n]).into_dispatch(),
        n,
        dim,
    );
    burn::Tensor::<3>::from_dispatch(out)
}



#[cube(launch)]
fn mhc_dots_kernel(
    stream: &Tensor<f32>,    // [n * C]
    phi_pre: &Tensor<f32>,   // [n, n * C]
    phi_post: &Tensor<f32>,  // [n, n * C]
    phi_z: &Tensor<f32>,     // [(n-1)^2, n * C]
    dots_out: &mut Tensor<f32>, // [2 * n + (n-1)^2]
    #[comptime] n: usize,
    #[comptime] dim: usize,
) {
    // 17 workgroups in parallel (`CubeCount::Static(total_rows, 1, 1)`), 256 threads each
    let r = usize::cast_from(CUBE_POS_X);
    let tid = usize::cast_from(UNIT_POS);
    let zero = 0usize;
    let total_in = n * dim;

    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut p_dot = 0.0f32;
    let mut i = tid;
    if r < n {
        let base = r * total_in;
        while i < total_in {
            p_dot += phi_pre[base + i] * stream[i];
            i += 256;
        }
    } else if r < 2 * n {
        let base = (r - n) * total_in;
        while i < total_in {
            p_dot += phi_post[base + i] * stream[i];
            i += 256;
        }
    } else {
        let base = (r - 2 * n) * total_in;
        while i < total_in {
            p_dot += phi_z[base + i] * stream[i];
            i += 256;
        }
    }

    smem[tid] = p_dot;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
        stride = stride / 2;
    }

    if tid == 0 {
        dots_out[r] = smem[zero];
    }
}

#[cube(launch)]
fn mhc_route_agg_norm_kernel(
    stream: &Tensor<f32>,            // [n * C]
    dots: &Tensor<f32>,              // [2 * n + (n-1)^2]
    alpha_pre: &Tensor<f32>,         //
    alpha_post: &Tensor<f32>,        //
    alpha_z: &Tensor<f32>,           //
    b_pre: &Tensor<f32>,             // [n]
    b_post: &Tensor<f32>,            // [n]
    b_z: &Tensor<f32>,               // [(n-1)^2]
    eta: &Tensor<f32>,               //
    helmert: &Tensor<f32>,           // [n, n - 1]
    chart_base: &Tensor<f32>,        // [n, n]
    norm_weight: &Tensor<f32>,       // [C]
    branch_in_out: &mut Tensor<f32>, // [1, 1, C]
    h_post_out: &mut Tensor<f32>,    // [1, n]
    h_res_out: &mut Tensor<f32>,     // [1, n, n]
    eps: f32,
    post_factor: f32,
    norm_eps: f32,
    #[comptime] n: usize,
    #[comptime] dim: usize,
) {
    let tid = usize::cast_from(UNIT_POS);
    let zero = 0usize;
    let total_in = n * dim;
    let n_minus_1 = n - 1;
    let n_mix = n_minus_1 * n_minus_1;

    let mut smem = Shared::<[f32]>::new_slice(272usize);

    // 1. Parallel sum-of-squares over stream[0..total_in]
    let mut partial_sq = 0.0f32;
    let mut idx = tid;
    while idx < total_in {
        let v = stream[idx];
        partial_sq += v * v;
        idx += 256;
    }
    smem[tid] = partial_sq;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
        stride = stride / 2;
    }
    let inv = 1.0f32 / f32::sqrt(smem[zero] / f32::cast_from(total_in) + eps);
    sync_cube();

    // 2. Thread 0 computes h_pre, h_post, and closed-form h_res
    if tid == 0 {
        let a_pre = alpha_pre[zero];
        let a_post = alpha_post[zero];
        let a_z = alpha_z[zero];
        for i in 0..n {
            let z = dots[i] * inv * a_pre + b_pre[i];
            smem[256 + i] = 1.0f32 / (1.0f32 + f32::exp(-z));
        }
        for i in 0..n {
            let z = dots[n + i] * inv * a_post + b_post[i];
            h_post_out[i] = (1.0f32 / (1.0f32 + f32::exp(-z))) * post_factor;
        }
        for r in 0..n_mix {
            smem[r] = dots[2 * n + r] * inv * a_z + b_z[r];
        }

        let mut max_neg_ratio = 0.0f32;
        for i in 0..n {
            for j in 0..n {
                let mut e_ij = 0.0f32;
                for a in 0..n_minus_1 {
                    let q_ia = helmert[i * n_minus_1 + a];
                    for b in 0..n_minus_1 {
                        e_ij += q_ia * smem[a * n_minus_1 + b] * helmert[j * n_minus_1 + b];
                    }
                }
                let b_ij = chart_base[i * n + j];
                let neg_ratio = -e_ij / b_ij;
                if neg_ratio > max_neg_ratio {
                    max_neg_ratio = neg_ratio;
                }
                smem[16 + i * n + j] = e_ij;
            }
        }

        let gamma = 1.0f32 / (1.0f32 + f32::exp(-eta[zero]));
        let one_minus_gamma = 1.0f32 - gamma;
        let inv_one_plus_rho = 1.0f32 / (1.0f32 + max_neg_ratio);

        for i in 0..n {
            for j in 0..n {
                let e_ij = smem[16 + i * n + j];
                let b_ij = chart_base[i * n + j];
                let phi_ij = b_ij + e_ij * inv_one_plus_rho;
                let eye_ij = if i == j { 1.0f32 } else { 0.0f32 };
                h_res_out[i * n + j] = one_minus_gamma * eye_ij + gamma * phi_ij;
            }
        }
    }
    sync_cube();

    // 3. Fused aggregate + RMSNorm across `dim` channels
    let mut agg_sq = 0.0f32;
    let mut c = tid;
    while c < dim {
        let mut acc = 0.0f32;
        for s in 0..n {
            acc += smem[256 + s] * stream[s * dim + c];
        }
        branch_in_out[c] = acc;
        agg_sq += acc * acc;
        c += 256;
    }
    smem[tid] = agg_sq;
    sync_cube();

    let mut stride2 = 128usize;
    while stride2 > 0 {
        if tid < stride2 {
            smem[tid] = smem[tid] + smem[tid + stride2];
        }
        sync_cube();
        stride2 = stride2 / 2;
    }
    let inv_rms = 1.0f32 / f32::sqrt(smem[zero] / f32::cast_from(dim) + norm_eps);
    sync_cube();

    let mut c2 = tid;
    while c2 < dim {
        branch_in_out[c2] = branch_in_out[c2] * inv_rms * norm_weight[c2];
        c2 += 256;
    }
}





#[cube(launch)]
fn mhc_mix_kernel(
    stream: &Tensor<f32>,     // [n, C]
    branch_out: &Tensor<f32>, // [C]
    h_post: &Tensor<f32>,     // [n]
    h_res: &Tensor<f32>,      // [n, n]
    out: &mut Tensor<f32>,    // [n, C]
    #[comptime] n: usize,
    #[comptime] dim: usize,
) {
    let c = usize::cast_from(CUBE_POS_X * 256 + UNIT_POS);
    if c >= dim {
        terminate!()
    }
    let b_val = branch_out[c];
    for i in 0..n {
        let mut acc = h_post[i] * b_val;
        for j in 0..n {
            acc += h_res[i * n + j] * stream[j * dim + c];
        }
        out[i * dim + c] = acc;
    }
}



// src/kernels.rs
pub fn f32_gemv_t_partial_sum(
    hidden_states: burn::Tensor<3>,
    weights: burn::Tensor<2>,
) -> burn::Tensor<3> {
    let out = <Dispatch as CustomKernels>::f32_gemv_t_partial_sum(
        hidden_states.squeeze_dim::<2>(0).squeeze_dim::<1>(0).into_dispatch(),
        weights.into_dispatch(),
    );
    burn::Tensor::<1>::from_dispatch(out)
        .unsqueeze_dim::<2>(0)
        .unsqueeze_dim::<3>(0)
}

#[allow(clippy::too_many_arguments)]
pub fn mhc_route(
    stream: burn::Tensor<4>,
    phi_pre: burn::Tensor<2>,
    phi_post: burn::Tensor<2>,
    phi_z: burn::Tensor<2>,
    alpha_pre: burn::Tensor<1>,
    alpha_post: burn::Tensor<1>,
    alpha_z: burn::Tensor<1>,
    b_pre: burn::Tensor<1>,
    b_post: burn::Tensor<1>,
    b_z: burn::Tensor<1>,
    eta: burn::Tensor<1>,
    helmert: burn::Tensor<2>,
    chart_base: burn::Tensor<2>,
    n: usize,
    dim: usize,
    eps: f32,
    post_factor: f32,
) -> (burn::Tensor<2>, burn::Tensor<2>, burn::Tensor<3>) {
    let ensure_f32 = |t: burn::Tensor<2>| -> burn::Tensor<2> {
        if matches!(t.dtype(), burn::tensor::DType::QFloat(_)) {
            t.dequantize()
        } else {
            t
        }
    };
    let phi_pre = ensure_f32(phi_pre);
    let phi_post = ensure_f32(phi_post);
    let phi_z = ensure_f32(phi_z);

    let (h_pre, h_post, h_res) = <Dispatch as CustomKernels>::mhc_route(
        stream.reshape([n * dim]).into_dispatch(),
        phi_pre.into_dispatch(),
        phi_post.into_dispatch(),
        phi_z.into_dispatch(),
        alpha_pre.into_dispatch(),
        alpha_post.into_dispatch(),
        alpha_z.into_dispatch(),
        b_pre.into_dispatch(),
        b_post.into_dispatch(),
        b_z.into_dispatch(),
        eta.into_dispatch(),
        helmert.into_dispatch(),
        chart_base.into_dispatch(),
        n,
        dim,
        eps,
        post_factor,
    );
    (
        burn::Tensor::<2>::from_dispatch(h_pre),
        burn::Tensor::<2>::from_dispatch(h_post),
        burn::Tensor::<3>::from_dispatch(h_res),
    )
}



#[cube(launch)]
fn f32_gemv_t_partial_sum_kernel(
    hidden_states: &Tensor<f32>, // [in_dim]
    weights: &Tensor<f32>,       // [out_dim, in_dim]
    output: &mut Tensor<f32>,    // [num_splits, out_dim]
    #[comptime] in_dim: usize,
    #[comptime] out_dim: usize,
    #[comptime] num_splits: usize,
) {
    let pos = usize::cast_from(CUBE_POS_X * 256 + UNIT_POS);
    if pos >= out_dim {
        terminate!()
    }
    let split = usize::cast_from(CUBE_POS_Y);
    let chunk_size = in_dim / num_splits;
    let row_start = chunk_size * split;

    let mut acc = 0.0f32;
    let row_offset = pos * in_dim;
    let u = 8usize;
    for blk in 0..(chunk_size / u) {
        #[unroll]
        for j in 0..u {
            let i = row_start + blk * u + j;
            acc += weights[row_offset + i] * hidden_states[i];
        }
    }

    output[out_dim * split + pos] = acc;
}


#[cube(launch)]
fn mhc_route_kernel(
    stream: &Tensor<f32>,         // [n * C]
    phi_pre: &Tensor<f32>,        // [n, n * C]
    phi_post: &Tensor<f32>,       // [n, n * C]
    phi_z: &Tensor<f32>,          // [(n-1)^2, n * C]
    alpha_pre: &Tensor<f32>,      // [1]
    alpha_post: &Tensor<f32>,     // [1]
    alpha_z: &Tensor<f32>,        // [1]
    b_pre: &Tensor<f32>,          // [n]
    b_post: &Tensor<f32>,         // [n]
    b_z: &Tensor<f32>,            // [(n-1)^2]
    eta: &Tensor<f32>,            // [1]
    helmert: &Tensor<f32>,        // [n, n - 1]
    chart_base: &Tensor<f32>,     // [n, n]
    h_pre_out: &mut Tensor<f32>,  // [1, n]
    h_post_out: &mut Tensor<f32>, // [1, n]
    h_res_out: &mut Tensor<f32>,  // [1, n, n]
    eps: f32,
    post_factor: f32,
    #[comptime] n: usize,
    #[comptime] dim: usize,
) {
    let tid = usize::cast_from(UNIT_POS);
    let total_in = n * dim;
    let n_minus_1 = n - 1;
    let n_mix = n_minus_1 * n_minus_1;
    let total_rows = 2 * n + n_mix; // 17 when n = 4

    // 1. Parallel sum-of-squares over stream[0..total_in]
    let mut smem = Shared::<[f32]>::new_slice(256usize);





    let mut partial = 0.0f32;
    let mut idx = tid;
    while idx < total_in {
        let v = stream[idx];
        partial += v * v;
        idx += 256;
    }
    smem[tid] = partial;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
        stride = stride / 2;
    }

    let inv = 1.0f32 / f32::sqrt(smem[0] / f32::cast_from(total_in) + eps);
    sync_cube();

    // 2. First `total_rows` threads each compute one dot product row
    if tid < total_rows {
        let mut dot = 0.0f32;
        if tid < n {
            let base = tid * total_in;
            for i in 0..total_in {
                dot += phi_pre[base + i] * stream[i];
            }
            let z = dot * inv * alpha_pre[0] + b_pre[tid];
            h_pre_out[tid] = 1.0f32 / (1.0f32 + f32::exp(-z));
        } else if tid < 2 * n {
            let r = tid - n;
            let base = r * total_in;
            for i in 0..total_in {
                dot += phi_post[base + i] * stream[i];
            }
            let z = dot * inv * alpha_post[0] + b_post[r];
            h_post_out[r] = (1.0f32 / (1.0f32 + f32::exp(-z))) * post_factor;
        } else {
            let r = tid - 2 * n;
            let base = r * total_in;
            for i in 0..total_in {
                dot += phi_z[base + i] * stream[i];
            }
            smem[r] = dot * inv * alpha_z[0] + b_z[r];
        }
    }
    sync_cube();

    // 3. Thread 0 computes E = Q @ t_z @ Q^T, rho, Phi, and H = (1-gamma)I + gamma*Phi
    if tid == 0 {
        // Compute max(-E / B) while evaluating E[i, j]
        let mut max_neg_ratio = 0.0f32;
        for i in 0..n {
            for j in 0..n {
                let mut e_ij = 0.0f32;
                for a in 0..n_minus_1 {
                    let q_ia = helmert[i * n_minus_1 + a];
                    for b in 0..n_minus_1 {
                        e_ij += q_ia * smem[a * n_minus_1 + b] * helmert[j * n_minus_1 + b];
                    }
                }
                let b_ij = chart_base[i * n + j];
                let neg_ratio = -e_ij / b_ij;
                if neg_ratio > max_neg_ratio {
                    max_neg_ratio = neg_ratio;
                }
                // Temporarily store E[i, j] in smem[16 + i * n + j]
                smem[16 + i * n + j] = e_ij;
            }
        }

        let rho = max_neg_ratio;
        let gamma = 1.0f32 / (1.0f32 + f32::exp(-eta[0]));
        let one_minus_gamma = 1.0f32 - gamma;
        let inv_one_plus_rho = 1.0f32 / (1.0f32 + rho);

        for i in 0..n {
            for j in 0..n {
                let e_ij = smem[16 + i * n + j];
                let b_ij = chart_base[i * n + j];
                let phi_ij = b_ij + e_ij * inv_one_plus_rho;
                let eye_ij = if i == j { 1.0f32 } else { 0.0f32 };
                h_res_out[i * n + j] = one_minus_gamma * eye_ij + gamma * phi_ij;
            }
        }
    }
}



// src/kernels.rs
pub fn rda_recurrent_step(
    q: burn::Tensor<4>,         // [1, 1, H, K]
    k: burn::Tensor<4>,         // [1, 1, H, K]
    v: burn::Tensor<4>,         // [1, 1, H, V]
    log_alpha: burn::Tensor<4>, // [1, 1, H, K]
    beta: burn::Tensor<3>,      // [1, 1, H]
    state: burn::Tensor<4>,     // [1, H, V, K]
) -> (burn::Tensor<4>, burn::Tensor<4>) {
    let [_, _, num_heads, key_dim] = q.dims();
    let [_, _, _, value_dim] = v.dims();
    let (out, next_state) = <Dispatch as CustomKernels>::rda_recurrent_step(
        q.reshape([num_heads, key_dim]).into_dispatch(),
        k.reshape([num_heads, key_dim]).into_dispatch(),
        v.reshape([num_heads, value_dim]).into_dispatch(),
        log_alpha.reshape([num_heads, key_dim]).into_dispatch(),
        beta.reshape([num_heads]).into_dispatch(),
        state.reshape([num_heads, value_dim, key_dim]).into_dispatch(),
    );
    (
        burn::Tensor::<2>::from_dispatch(out).reshape([1, 1, num_heads, value_dim]),
        burn::Tensor::<3>::from_dispatch(next_state).reshape([1, num_heads, value_dim, key_dim]),
    )
}



#[cube(launch)]
fn rda_recurrent_step_kernel(
    q: &Tensor<f32>,         // [H, K]
    k: &Tensor<f32>,         // [H, K]
    v: &Tensor<f32>,         // [H, V]
    log_alpha: &Tensor<f32>, // [H, K]
    beta: &Tensor<f32>,      // [H]
    state: &mut Tensor<f32>, // [H, V, K] (updated in-place!)
    output: &mut Tensor<f32>,// [H, V]
    #[comptime] num_heads: usize,
    #[comptime] key_dim: usize,
    #[comptime] value_dim: usize,
) {
    let tid = usize::cast_from(CUBE_POS_X * 256 + UNIT_POS);
    let total_rows = num_heads * value_dim;
    if tid >= total_rows {
        terminate!()
    }

    let h = tid / value_dim;
    let v_idx = tid % value_dim;

    let hk_base = h * key_dim;
    let hv_idx = h * value_dim + v_idx;
    let state_base = hv_idx * key_dim;

    // Pass 1: decay state columns and compute predicted = (S * exp(log_alpha)) @ k
    let mut pred = 0.0f32;
    for k_idx in 0..key_dim {
        let s_idx = state_base + k_idx;
        let dec = f32::exp(log_alpha[hk_base + k_idx]);
        let s_dec = state[s_idx] * dec;
        state[s_idx] = s_dec;
        pred += s_dec * k[hk_base + k_idx];
    }

    let err_beta = (v[hv_idx] - pred) * beta[h];

    // Pass 2: rank-1 state update S += err_beta * k^T and readout out = S @ q
    let mut out_val = 0.0f32;
    for k_idx in 0..key_dim {
        let s_idx = state_base + k_idx;
        let s_new = state[s_idx] + err_beta * k[hk_base + k_idx];
        state[s_idx] = s_new;
        out_val += s_new * q[hk_base + k_idx];
    }

    output[hv_idx] = out_val;
}

// src/kernels.rs
pub fn f32_gemv_partial_sum(
    hidden_states: burn::Tensor<3>,
    weights: burn::Tensor<2>,
) -> burn::Tensor<3> {
    let out = <Dispatch as CustomKernels>::f32_gemv_partial_sum(
        hidden_states.squeeze_dims::<1>(&[0, 1]).into_dispatch(),
        weights.into_dispatch(),
    );
    burn::Tensor::<1>::from_dispatch(out).unsqueeze_dims::<3>(&[0, 1])
}

/// This only works for Q8F quantized embeddings
/// We will launch n * D units
#[cube(launch)]
fn q8_embedding_lookup_kernel(
    table: &Tensor<u32>,      // [vocab_size, D / 4] packed Q8F words, flat
    ids: &Tensor<i32>,        // [n]
    scales: &Tensor<f32>,     // [vocab_size, D / 64]
    output: &mut Tensor<f32>, // [n, D]
    #[comptime] dim: usize,   // D
) {
    let pos = ABSOLUTE_POS;
    // guard check to stay less than n*D
    if pos < output.len() {
        let row = pos / dim; // Units 0 to D-1 cover first row, D to 2D-1 cover the second and so on
        let col = pos % dim; // For 1st row, unit 0 covers first embedding idx, unit 1 covers second and so on
        let id = ids[row]; // Which id this unit is working on, each id will have D units
        let words_per_row = dim / 4; // Q8F
        // e.g. id = 1, words_per_row = 512 (dim = 2048), col = 3
        // word_idx = 512 + 3 / 4 = 512, which is what we want. as each word contains 4 values, (col 0, 1, 2 and 3 all will go to 512th word)
        let word_idx = usize::cast_from(id) * words_per_row + col / 4;
        let word = table[word_idx];
        // col 0 -> 0 shift
        // col 1 -> 8 shift
        // col 2 -> 16 shift
        // col 3 -> 24 shift
        // Because [a, b, c, d] are stored as [d, c, b, a] in packed format.
        let shift = u32::cast_from(col % 4) * 8u32;
        let raw = (word >> shift) & 255u32; // (Masking with 255 to get actual value)
        let is_negative = raw >= 128u32; // We have to subtract 256 if we originally had a negative number
        let signed = i32::cast_from(raw) - i32::cast_from(is_negative) * 256;
        output[pos] = f32::cast_from(signed) * scales[usize::cast_from(id) * (dim / 64) + col / 64];
    }
}

/// e.g. in_proj_qkv: [2048, 6144]
/// weights: [2048, 1536] Q8F packed words
/// hidden_states: [2048]
/// scales: [2048, 96]
/// output: [6144]
/// We will launch out_dim units, one for each output
#[cube(launch)]
fn q8_gemv_kernel(
    hidden_states: &Tensor<f32>, // [in_dim]
    weights: &Tensor<u32>,       // [in_dim, out_dim / 4]
    scales: &Tensor<f32>,        // [in_dim, out_dim / 64]
    output: &mut Tensor<f32>,    // [out_dim]
    #[comptime] in_dim: usize,
    #[comptime] out_dim: usize,
) {
    let pos = ABSOLUTE_POS;
    if pos >= output.len() {
        terminate!()
    }
    // pos 0: shift 0
    // pos 1: shift 8
    // pos 2: shift 16
    // pos 3: shift 24
    // pos 4: shift 0 ...
    let shift = u32::cast_from(pos % 4) * 8;
    let col = pos / 4; // 0 to 3 work on 1st col of weights, 4-7 work on 2nd col of weights and so on...
    let words_per_row = out_dim / 4;
    let mut acc = 0.0f32;
    let num_scales = out_dim / 64;
    let scale_col = pos / 64;
    let u = 8usize;
    for blk in 0..(in_dim / u) {
        #[unroll]
        for j in 0..u {
            let row = blk * u + j;
            let word_idx = row * words_per_row + col;
            let word = weights[word_idx];
            let raw = (word >> shift) & 255u32; // Get correct bytes
            let is_negative = raw >= 128u32;
            let signed = i32::cast_from(raw) - i32::cast_from(is_negative) * 256;
            let scale_idx = row * num_scales + scale_col;
            acc += f32::cast_from(signed) * hidden_states[row] * scales[scale_idx];
        }
    }
    output[pos] = acc;
}

/// Will launch out_dim * num_splits units
/// CubeCount: (num_tiles, num_splits, 1)
/// e.g. in_proj_qkv: [2048, 6144]
/// weights: [2048, 1536] Q8F packed words
/// hidden_states: [2048]
/// scales: [2048, 96]
/// num_splits = 4
/// output: [4, 6144]
/// Every thread will now read the chunk which is in_dim / 4 => 512
#[cube(launch)]
fn q8_gemv_partial_sum_kernel(
    hidden_states: &Tensor<f32>, // [in_dim]
    weights: &Tensor<u32>,       // [in_dim, out_dim / 4]
    scales: &Tensor<f32>,        // [in_dim, out_dim / 64]
    output: &mut Tensor<f32>,    // [num_splits, out_dim]
    #[comptime] in_dim: usize,
    #[comptime] out_dim: usize,
    #[comptime] num_splits: usize,
) {
    let pos = usize::cast_from(CUBE_POS_X * 256 + UNIT_POS); // 0..6143, the output idx
    if pos >= out_dim {
        terminate!()
    }
    let split = usize::cast_from(CUBE_POS_Y);

    let chunk_size = in_dim / num_splits; // 512
    let row_start = chunk_size * split;

    let words_per_row = out_dim / 4;
    let mut acc = 0.0f32;
    let num_scales = out_dim / 64;

    let shift = (u32::cast_from(pos) % 4) * 8u32;
    let col = pos / 4; // Q8F, 6144 units should cover 1536 words
    let scale_col = pos / 64;
    let u = 8usize;
    for blk in 0..(chunk_size / u) {
        #[unroll]
        for j in 0..u {
            let i = row_start + blk * u + j;
            let word_idx = words_per_row * i + col;
            let word = weights[word_idx];
            let raw = (word >> shift) & 255u32;
            let is_negative = raw >= 128u32;
            let signed = i32::cast_from(raw) - i32::cast_from(is_negative) * 256;
            let scale_idx = i * num_scales + scale_col;
            acc += f32::cast_from(signed) * hidden_states[i] * scales[scale_idx];
        }
    }

    output[out_dim * split + pos] = acc;
}

#[cube(launch)]
fn f32_gemv_partial_sum_kernel(
    hidden_states: &Tensor<f32>, // [in_dim]
    weights: &Tensor<f32>,       // [in_dim, out_dim]
    output: &mut Tensor<f32>,    // [num_splits, out_dim]
    #[comptime] in_dim: usize,
    #[comptime] out_dim: usize,
    #[comptime] num_splits: usize,
) {
    let pos = usize::cast_from(CUBE_POS_X * 256 + UNIT_POS);
    if pos >= out_dim {
        terminate!()
    }
    let split = usize::cast_from(CUBE_POS_Y);
    let chunk_size = in_dim / num_splits;
    let row_start = chunk_size * split;

    let mut acc = 0.0f32;
    let u = 8usize;
    for blk in 0..(chunk_size / u) {
        #[unroll]
        for j in 0..u {
            let i = row_start + blk * u + j;
            acc += weights[out_dim * i + pos] * hidden_states[i];
        }
    }

    output[out_dim * split + pos] = acc;
}



/// Will launch dim units
#[cube(launch)]
fn q8_gemv_sum_reduction_kernel(
    input: &Tensor<f32>,      // [num_splits, dim]
    output: &mut Tensor<f32>, // [dim]
    #[comptime] dim: usize,
    #[comptime] num_splits: usize,
) {
    let pos = ABSOLUTE_POS;
    if pos >= dim {
        terminate!()
    }
    let mut acc = 0.0f32;
    #[unroll]
    for i in 0..num_splits {
        acc += input[dim * i + pos];
    }
    output[pos] = acc;
}

// Will launch 2 * num_splits * n_heads units
// And 1 block
// e.g. hidden_states: [2048]
// w_b: [2048, 16]
// w_a: [2048, 16]
// a_log: [16]
// dt_bias: [16]
#[cube(launch)]
fn gate_proj_kernel(
    hidden_states: &Tensor<f32>, // [in_dim]
    w_b: &Tensor<f32>,           // [in_dim, n_heads]
    w_a: &Tensor<f32>,           // [in_dim, n_heads]
    a_log: &Tensor<f32>,         // [n_heads]
    dt_bias: &Tensor<f32>,       // [n_heads]
    out: &mut Tensor<f32>,       // [2 * n_heads] -> half beta, half gate
    #[comptime] in_dim: usize,
    #[comptime] n_heads: usize,
    #[comptime] num_splits: usize,
) {
    // beta then gate
    let mut partial = Shared::<[f32]>::new_slice(num_splits * 2 * n_heads); // (num_splits, 2 * n_heads)
    let n_out = 2 * n_heads;
    let pos = ABSOLUTE_POS;
    let output_idx = pos % n_heads; // 0 to 15
    let chunk_size = in_dim / num_splits;
    let split_idx = pos / n_out;
    let row_start = split_idx * chunk_size;
    let is_beta = (pos / n_heads) % 2 == 0; // Units 0 to 15 for beta, 16 to 31 for gate, 32 to 47 for beta, 48 to 61 for gate and so on
    let mut acc = 0.0f32;
    let u = 8usize;
    if is_beta {
        for blk in 0..(chunk_size / u) {
            #[unroll]
            for j in 0..u {
                let row = row_start + blk * u + j;
                let weight_idx = n_heads * row + output_idx;
                acc += hidden_states[row] * w_b[weight_idx];
            }
        }
        partial[2 * n_heads * split_idx + output_idx] = acc;
    } else {
        for blk in 0..(chunk_size / u) {
            #[unroll]
            for j in 0..u {
                let row = row_start + blk * u + j;
                let weight_idx = n_heads * row + output_idx;
                acc += hidden_states[row] * w_a[weight_idx];
            }
        }
        partial[2 * n_heads * split_idx + output_idx + n_heads] = acc;
    }
    sync_cube(); // barrier so that every partial sum is there
    if split_idx == 0 {
        if is_beta {
            // sigmoid(b) => 1 / (1 + exp(-b))
            let mut sum = 0.0f32; // b
            #[unroll]
            for i in 0..num_splits {
                let partial_idx = n_out * i + output_idx;
                sum += partial[partial_idx];
            }
            let sigmoid = 1.0 / (1.0 + (-sum).exp());
            out[output_idx] = sigmoid;
        } else {
            let mut sum = 0.0f32; // a
            #[unroll]
            for i in 0..num_splits {
                let partial_idx = n_out * i + output_idx + n_heads;
                sum += partial[partial_idx];
            }
            let x_gate = sum + dt_bias[output_idx];
            let pre_softplus = (x_gate.exp() + 1.0).ln();
            let softplus = if pre_softplus > 20.0 {
                x_gate
            } else {
                pre_softplus
            };
            out[output_idx + n_heads] = -a_log[output_idx].exp() * softplus;
        }
    }
}


#[cube(launch)]
fn q8_lm_head_kernel(
    hidden_states: &Tensor<f32>, // [dim]
    embeddings: &Tensor<u32>,    // [vocab_size, dim]
    scales: &Tensor<f32>,        // [vocab_size, dim / 64]
    output: &mut Tensor<f32>,    // [vocab_size]
    #[comptime] dim: usize,
) {
    let plane_dim = usize::cast_from(PLANE_DIM);
    let lane = usize::cast_from(UNIT_POS_PLANE);
    let row = ABSOLUTE_POS / plane_dim;
    if row >= output.len() {
        terminate!()
    }
    let words_per_row = dim / 4;
    let scales_per_row = dim / 64;

    let mut acc = 0.0f32;
    for k in 0..(dim / plane_dim) {
        let col = k * plane_dim + lane;
        let word_idx = words_per_row * row + col / 4;
        let shift = (u32::cast_from(col) % 4) * 8u32;
        let word = embeddings[word_idx];
        let raw = (word >> shift) & 255u32;
        let is_negative = raw >= 128u32;
        let signed = i32::cast_from(raw) - i32::cast_from(is_negative) * 256;
        let scale_idx = row * scales_per_row + col / 64;
        let scale = scales[scale_idx];
        acc += f32::cast_from(signed) * hidden_states[col] * scale;
    }
    let total = plane_sum(acc);
    if lane == 0 {
        output[row] = total;
    }
}


// Will launch vocab_size / num_scans units
// e.g. vocab_size = 248320
// num_scans = 8
// Each unit only compares 8 addresses => 31040 units
// We will launch 31040 units
#[cube(launch)]
fn argmax_partial_kernel(
    logits: &Tensor<f32>,             // [vocab_size]
    output: &mut Tensor<f32>,         // [vocab_size / num_scans]
    output_indices: &mut Tensor<i32>, // [vocab_size / num_scans]
    #[comptime] vocab_size: usize,
    #[comptime] num_scans: usize, // number of addresses one unit has to look up
) {
    let pos = ABSOLUTE_POS;
    if pos >= vocab_size / num_scans {
        terminate!()
    }
    let chunk_size = vocab_size / num_scans; // 31040
    let mut max = logits[pos];
    let mut max_idx = pos;
    for k in 1..num_scans {
        let idx = k * chunk_size + ABSOLUTE_POS; // unit 0 will look at addresses 0, 31040, 62080, ... 217280
        // unit 31039 will look at addresses 31039, 62079, 93119, ... 248319
        let value = logits[idx];
        if value > max {
            max = value;
            max_idx = idx;
        }
    }

    output[pos] = max;
    output_indices[pos] = i32::cast_from(max_idx);
}

// 256 threads, 1 block
// e.g. this is 31040 according to the kernel above with vocab_size = 248320 and num_scans = 8
// dim = 31040
#[cube(launch)]
fn argmax_final(
    partial: &Tensor<f32>,         // [dim]
    partial_indices: &Tensor<i32>, // [dim]
    output: &mut Tensor<i32>,      // [1]
    #[comptime] dim: usize,
) {
    let pos = ABSOLUTE_POS;
    // Need coalescing again
    let num_scans = dim.div_ceil(256); // How many addresses each unit will look at
    let mut shared_partial = Shared::<[f32]>::new_slice(256usize);
    let mut shared_partial_indices = Shared::<[i32]>::new_slice(256usize);
    let mut max = partial[pos];
    let mut max_idx = partial_indices[pos];
    for k in 1..num_scans {
        let idx = k * 256 + pos; // unit 0 will look at address 0, 256, ... 30976
        // unit 1 will look at 1, 257, ... 30976
        // unit 255 will look at 255, 511, ... 31231
        if idx < dim {
            let value = partial[idx];
            if value > max {
                max = value;
                max_idx = partial_indices[idx];
            }
        }
    }
    shared_partial[pos] = max;
    shared_partial_indices[pos] = max_idx;
    sync_cube();
    if pos == 0 {
        let mut max = shared_partial[0];
        let mut max_idx = shared_partial_indices[0];
        for idx in 1..256 {
            let value = shared_partial[idx];
            if value > max {
                max = value;
                max_idx = shared_partial_indices[idx];
            }
        }
        output[0] = max_idx;
    }
}

/// The trait entry point for the per-layer input table.
///
/// Its body is `q8_embedding_lookup_kernel`'s, and its scales work the same way: a `per_block([64])`
/// table of `[vocab, L*W]` carries `L*W/64` scales per row, one per 64-wide block along the row, so
/// the scale index is `id * (row_width / 64) + col / 64`.
#[backend_extension(Cube, Fusion)]
pub trait CustomKernels: Backend {
    
    // Inside `pub trait CustomKernels: Backend`:
    #[fusion(meta=|
        _logits: &TensorSpec,
        _inv_temp: &f32,
        _top_p: &f32,
        _rand_u01: &f32,
        _k: &usize,
    | {
        TensorSpec::new(Shape::from([1]), DType::I32)
    })]
    fn sample_topk_topp(
        logits: FloatTensor<Self>,
        inv_temp: f32,
        top_p: f32,
        rand_u01: f32,
        k: usize,
    ) -> IntTensor<Self>;


        // Inside `pub trait CustomKernels: Backend`:
    #[fusion(meta=|
        _q_raw: &TensorSpec,
        _kv_full: &TensorSpec,
        _q_norm_w: &TensorSpec,
        _kv_norm_w: &TensorSpec,
        _q_eps: &f32,
        _kv_eps: &f32,
        q_rank: &usize,
        kv_rank: &usize,
    | {
        (
            TensorSpec::new(Shape::from([1, 1, *q_rank]), DType::F32),
            TensorSpec::new(Shape::from([1, 1, *kv_rank]), DType::F32),
        )
    })]
    #[allow(clippy::too_many_arguments)]
    fn mla_dual_rmsnorm(
        q_raw: FloatTensor<Self>,
        kv_full: FloatTensor<Self>,
        q_norm_w: FloatTensor<Self>,
        kv_norm_w: FloatTensor<Self>,
        q_eps: f32,
        kv_eps: f32,
        q_rank: usize,
        kv_rank: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta=|
        _kv_b_out: &TensorSpec,
        _kv_full: &TensorSpec,
        prev_k: &TensorSpec,
        prev_v: &TensorSpec,
        _kv_lora_rank: &usize,
        _qk_nope: &usize,
        _qk_pe: &usize,
        _v_dim: &usize,
    | {
        let [b, h, prev_len, q_head_dim] = prev_k.shape.dims::<4>();
        let [_, _, _, v_dim] = prev_v.shape.dims::<4>();
        (
            TensorSpec::new(Shape::from([b, h, prev_len + 1, q_head_dim]), DType::F32),
            TensorSpec::new(Shape::from([b, h, prev_len + 1, v_dim]), DType::F32),
        )
    })]
    #[allow(clippy::too_many_arguments)]
    fn mla_kv_append(
        kv_b_out: FloatTensor<Self>,
        kv_full: FloatTensor<Self>,
        prev_k: FloatTensor<Self>,
        prev_v: FloatTensor<Self>,
        kv_lora_rank: usize,
        qk_nope: usize,
        qk_pe: usize,
        v_dim: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta=|
        _q: &TensorSpec,
        k_cache: &TensorSpec,
        v_cache: &TensorSpec,
        _gate: &TensorSpec,
        _softmax_scale: &f32,
        _has_gate: &usize,
    | {
        let [_, h, _, _] = k_cache.shape.dims::<4>();
        let [_, _, _, v_dim] = v_cache.shape.dims::<4>();
        TensorSpec::new(Shape::from([1, 1, h * v_dim]), DType::F32)
    })]
    fn mla_decode_attn_gate(
        q: FloatTensor<Self>,
        k_cache: FloatTensor<Self>,
        v_cache: FloatTensor<Self>,
        gate: FloatTensor<Self>,
        softmax_scale: f32,
        has_gate: usize,
    ) -> FloatTensor<Self>;


        #[fusion(meta=|
        _hidden_states: &TensorSpec,
        w0: &TensorSpec,
        _w1: &TensorSpec,
        _w2: &TensorSpec,
        _w3: &TensorSpec,
    | {
        let [_in_dim, out_dim] = w0.shape.dims::<2>();
        TensorSpec::new(Shape::from([4 * out_dim]), DType::F32)
    })]
    fn q8_gemv_4way(
        hidden_states: FloatTensor<Self>,
        w0: QuantizedTensor<Self>,
        w1: QuantizedTensor<Self>,
        w2: QuantizedTensor<Self>,
        w3: QuantizedTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta=|
        _hidden_states: &TensorSpec,
        w0: &TensorSpec,
        _w1: &TensorSpec,
    | {
        let [_in_dim, out_dim] = w0.shape.dims::<2>();
        TensorSpec::new(Shape::from([1, 1, out_dim]), DType::F32)
    })]
    fn q8_gemv_2way_swiglu(
        hidden_states: FloatTensor<Self>,
        w0: QuantizedTensor<Self>,
        w1: QuantizedTensor<Self>,
    ) -> FloatTensor<Self>;


         #[fusion(meta=|
        _qkvg: &TensorSpec,
        _w_q: &TensorSpec,
        _w_k: &TensorSpec,
        _w_v: &TensorSpec,
        conv_state: &TensorSpec,
        _decay_raw: &TensorSpec,
        _beta_raw: &TensorSpec,
        _rda_delta: &TensorSpec,
        _dt_bias: &TensorSpec,
        _a_log: &TensorSpec,
        _q_scale: &f32,
        _gate_lower_bound: &f32,
        num_heads: &usize,
        head_dim: &usize,
        _kernel_size: &usize,
    | {
        let shape4 = Shape::from([1, 1, *num_heads, *head_dim]);
        (
            TensorSpec::new(shape4.clone(), DType::F32),
            TensorSpec::new(shape4.clone(), DType::F32),
            TensorSpec::new(shape4.clone(), DType::F32),
            TensorSpec::new(conv_state.shape.clone(), DType::F32),
            TensorSpec::new(shape4, DType::F32),
            TensorSpec::new(Shape::from([1, 1, *num_heads]), DType::F32),
        )
    })]
    #[allow(clippy::too_many_arguments)]
    fn rda_prep_step(
        qkvg: FloatTensor<Self>,
        w_q: FloatTensor<Self>,
        w_k: FloatTensor<Self>,
        w_v: FloatTensor<Self>,
        conv_state: FloatTensor<Self>,
        decay_raw: FloatTensor<Self>,
        beta_raw: FloatTensor<Self>,
        rda_delta: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
        a_log: FloatTensor<Self>,
        q_scale: f32,
        gate_lower_bound: f32,
        num_heads: usize,
        head_dim: usize,
        kernel_size: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );

    #[fusion(meta=|
        _x: &TensorSpec,
        _qkvg: &TensorSpec,
        _norm_weight: &TensorSpec,
        _eps: &f32,
        num_heads: &usize,
        head_dim: &usize,
    | {
        TensorSpec::new(Shape::from([1, 1, *num_heads * *head_dim]), DType::F32)
    })]
    fn head_rmsnorm_gate(
        x: FloatTensor<Self>,
        qkvg: FloatTensor<Self>,
        norm_weight: FloatTensor<Self>,
        eps: f32,
        num_heads: usize,
        head_dim: usize,
    ) -> FloatTensor<Self>;


    #[fusion(meta=|
        stream: &TensorSpec,
        _gate_w: &TensorSpec,
        _layer_input: &TensorSpec,
        _proj_w: &TensorSpec,
        _norm_weight: &TensorSpec,
        _norm_eps: &f32,
        _n: &usize,
        _dim: &usize,
        _width: &usize,
    | {
        TensorSpec::new(stream.shape.clone(), DType::F32)
    })]
    #[allow(clippy::too_many_arguments)]
    fn ple_gate_fused(
        stream: FloatTensor<Self>,
        gate_w: FloatTensor<Self>,
        layer_input: FloatTensor<Self>,
        proj_w: FloatTensor<Self>,
        norm_weight: FloatTensor<Self>,
        norm_eps: f32,
        n: usize,
        dim: usize,
        width: usize,
    ) -> FloatTensor<Self>;

    #[fusion(meta=|
        _stream: &TensorSpec,
        phi_pre: &TensorSpec,
        _phi_post: &TensorSpec,
        _phi_z: &TensorSpec,
        _ap: &TensorSpec,
        _apo: &TensorSpec,
        _az: &TensorSpec,
        _bp: &TensorSpec,
        _bpo: &TensorSpec,
        _bz: &TensorSpec,
        _eta: &TensorSpec,
        _helmert: &TensorSpec,
        _chart_base: &TensorSpec,
        _norm_weight: &TensorSpec,
        _n: &usize,
        dim: &usize,
        _eps: &f32,
        _post_factor: &f32,
        _norm_eps: &f32,
    | {
        let [n, _] = phi_pre.shape.dims::<2>();
        (
            TensorSpec::new(Shape::from([1, 1, *dim]), DType::F32),
            TensorSpec::new(Shape::from([1, n]), DType::F32),
            TensorSpec::new(Shape::from([1, n, n]), DType::F32),
        )
    })]
    #[allow(clippy::too_many_arguments)]
    fn mhc_route_and_agg_f32(
        stream: FloatTensor<Self>,
        phi_pre: FloatTensor<Self>,
        phi_post: FloatTensor<Self>,
        phi_z: FloatTensor<Self>,
        alpha_pre: FloatTensor<Self>,
        alpha_post: FloatTensor<Self>,
        alpha_z: FloatTensor<Self>,
        b_pre: FloatTensor<Self>,
        b_post: FloatTensor<Self>,
        b_z: FloatTensor<Self>,
        eta: FloatTensor<Self>,
        helmert: FloatTensor<Self>,
        chart_base: FloatTensor<Self>,
        norm_weight: FloatTensor<Self>,
        n: usize,
        dim: usize,
        eps: f32,
        post_factor: f32,
        norm_eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);



    #[fusion(meta=|
        stream: &TensorSpec,
        _branch_out: &TensorSpec,
        _h_post: &TensorSpec,
        _h_res: &TensorSpec,
        _n: &usize,
        _dim: &usize,
    | {
        TensorSpec::new(stream.shape.clone(), DType::F32)
    })]
    fn mhc_mix(
        stream: FloatTensor<Self>,
        branch_out: FloatTensor<Self>,
        h_post: FloatTensor<Self>,
        h_res: FloatTensor<Self>,
        n: usize,
        dim: usize,
    ) -> FloatTensor<Self>;



    #[fusion(meta=|_hidden_states: &TensorSpec, weights: &TensorSpec| {
        let [out_dim, _in_dim] = weights.shape.dims::<2>();
        TensorSpec::new(Shape::from([out_dim]), DType::F32)
    })]
    fn f32_gemv_t_partial_sum(
        hidden_states: FloatTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta=|
        _stream: &TensorSpec,
        phi_pre: &TensorSpec,
        _phi_post: &TensorSpec,
        _phi_z: &TensorSpec,
        _ap: &TensorSpec,
        _apo: &TensorSpec,
        _az: &TensorSpec,
        _bp: &TensorSpec,
        _bpo: &TensorSpec,
        _bz: &TensorSpec,
        _eta: &TensorSpec,
        _helmert: &TensorSpec,
        _chart_base: &TensorSpec,
        _n: &usize,
        _dim: &usize,
        _eps: &f32,
        _post_factor: &f32,
    | {
        let [n, _] = phi_pre.shape.dims::<2>();
        (
            TensorSpec::new(Shape::from([1, n]), DType::F32),
            TensorSpec::new(Shape::from([1, n]), DType::F32),
            TensorSpec::new(Shape::from([1, n, n]), DType::F32),
        )
    })]
    #[allow(clippy::too_many_arguments)]
    fn mhc_route(
        stream: FloatTensor<Self>,
        phi_pre: FloatTensor<Self>,
        phi_post: FloatTensor<Self>,
        phi_z: FloatTensor<Self>,
        alpha_pre: FloatTensor<Self>,
        alpha_post: FloatTensor<Self>,
        alpha_z: FloatTensor<Self>,
        b_pre: FloatTensor<Self>,
        b_post: FloatTensor<Self>,
        b_z: FloatTensor<Self>,
        eta: FloatTensor<Self>,
        helmert: FloatTensor<Self>,
        chart_base: FloatTensor<Self>,
        n: usize,
        dim: usize,
        eps: f32,
        post_factor: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta=|_q: &TensorSpec, _k: &TensorSpec, v: &TensorSpec, _la: &TensorSpec, _beta: &TensorSpec, state: &TensorSpec| {
        let [h, val_dim] = v.shape.dims::<2>();
        let [_h, _v, key_dim] = state.shape.dims::<3>();
        (
            TensorSpec::new(Shape::from([h, val_dim]), DType::F32),
            TensorSpec::new(Shape::from([h, val_dim, key_dim]), DType::F32),
        )
    })]
    fn rda_recurrent_step(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        log_alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        state: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);


    #[fusion(meta=|table: &TensorSpec, ids: &TensorSpec| {
        let n = ids.shape.num_elements();
        let [_v, dim] = table.shape.dims::<2>();
        TensorSpec::new(Shape::from([n, dim]), DType::F32)
    })]
    fn q8_embedding_lookup(table: QuantizedTensor<Self>, ids: IntTensor<Self>)
    -> FloatTensor<Self>;
    #[fusion(meta=|table: &TensorSpec, ids: &TensorSpec| {
        let n = ids.shape.num_elements();
        let [_v, dim] = table.shape.dims::<2>();
        TensorSpec::new(Shape::from([n, dim]), DType::F32)
    })]
    fn q8_ple_lookup(table: QuantizedTensor<Self>, ids: IntTensor<Self>) -> FloatTensor<Self>;
    #[fusion(meta=|_hidden_states: &TensorSpec, weights: &TensorSpec| {
        let [_in_dim, out_dim] = weights.shape.dims::<2>();
        TensorSpec::new(Shape::from([out_dim]), DType::F32)
    })]
    fn q8_gemv(
        hidden_states: FloatTensor<Self>,
        weights: QuantizedTensor<Self>,
    ) -> FloatTensor<Self>;
    #[fusion(meta=|_hidden_states: &TensorSpec, weights: &TensorSpec| {
        let [_in_dim, out_dim] = weights.shape.dims::<2>();
        TensorSpec::new(Shape::from([out_dim]), DType::F32)
    })]
    fn q8_gemv_partial_sum(
        hidden_states: FloatTensor<Self>,
        weights: QuantizedTensor<Self>,
    ) -> FloatTensor<Self>;
    
    #[fusion(meta=|_hidden_states: &TensorSpec, weights: &TensorSpec| {
        let [_in_dim, out_dim] = weights.shape.dims::<2>();
        TensorSpec::new(Shape::from([out_dim]), DType::F32)
    })]
    fn f32_gemv_partial_sum(
        hidden_states: FloatTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta=|_hidden_states: &TensorSpec, w_b: &TensorSpec, _w_a: &TensorSpec, _a_log: &TensorSpec, _dt_bias: &TensorSpec| {
        let [_in_dim, n_heads] = w_b.shape.dims::<2>();
        TensorSpec::new(Shape::from([2 * n_heads]), DType::F32)
    })]
    fn gate_proj(
        hidden_states: FloatTensor<Self>,
        w_b: FloatTensor<Self>,
        w_a: FloatTensor<Self>,
        a_log: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta=|_hidden_states: &TensorSpec, embeddings: &TensorSpec|{
        let [vocab_size, _dim] = embeddings.shape.dims::<2>();
        TensorSpec::new(Shape::from([vocab_size]), DType::F32)
    })]
    fn q8_lm_head(
        hidden_states: FloatTensor<Self>,
        embeddings: QuantizedTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta = |logits: &TensorSpec| {
        let [vocab_size] = logits.shape.dims::<1>();
        (TensorSpec::new(Shape::from([vocab_size / 8]), DType::F32), TensorSpec::new(Shape::from([vocab_size / 8]), DType::I32))
    })]
    fn argmax_partial(logits: FloatTensor<Self>) -> (FloatTensor<Self>, IntTensor<Self>);

    #[fusion(meta = |_partial: &TensorSpec, _partial_indices: &TensorSpec| {
        TensorSpec::new(Shape::from([1]), DType::I32)
    })]
    fn argmax_final(
        partial: FloatTensor<Self>,
        partial_indices: IntTensor<Self>,
    ) -> IntTensor<Self>;
}

impl CustomKernels for CubeBackend {

    // Inside `impl CustomKernels for CubeBackend`:
    fn sample_topk_topp(
        logits: FloatTensor<Self>,
        inv_temp: f32,
        top_p: f32,
        rand_u01: f32,
        k: usize,
    ) -> IntTensor<Self> {
        let client = logits.client.clone();
        let device = logits.device.clone();
        let [vocab] = logits.shape().dims::<1>();
        let k_clamped = k.clamp(1, 64).min(vocab);
        let num_blocks = 256usize;
        let num_candidates = num_blocks * k_clamped;

        let partial_vals =
            Self::float_empty(Shape::from([num_candidates]), &device, FloatDType::F32);
        let partial_ids =
            Self::int_empty(Shape::from([num_candidates]), &device, IntDType::I32);
        let output = Self::int_empty(Shape::from([1]), &device, IntDType::I32);

        topk_partial_kernel::launch(
            &client,
            CubeCount::Static(num_blocks as u32, 1, 1),
            CubeDim::new_3d(256, 1, 1),
            logits.into_tensor_arg(),
            partial_vals.clone().into_tensor_arg(),
            partial_ids.clone().into_tensor_arg(),
            vocab,
            k_clamped,
        );

        topk_topp_sample_kernel::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_3d(256, 1, 1),
            partial_vals.into_tensor_arg(),
            partial_ids.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            inv_temp,
            top_p,
            rand_u01,
            num_candidates,
            k_clamped,
        );

        output
    }


        // Inside `impl CustomKernels for CubeBackend`:
    #[allow(clippy::too_many_arguments)]
    fn mla_dual_rmsnorm(
        q_raw: FloatTensor<Self>,
        kv_full: FloatTensor<Self>,
        q_norm_w: FloatTensor<Self>,
        kv_norm_w: FloatTensor<Self>,
        q_eps: f32,
        kv_eps: f32,
        q_rank: usize,
        kv_rank: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let client = q_raw.client.clone();
        let device = q_raw.device.clone();

        let q_lat_out = Self::float_empty(Shape::from([1, 1, q_rank]), &device, FloatDType::F32);
        let kv_lat_out = Self::float_empty(Shape::from([1, 1, kv_rank]), &device, FloatDType::F32);

        mla_dual_rmsnorm_kernel::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_3d(256, 1, 1),
            q_raw.into_tensor_arg(),
            kv_full.into_tensor_arg(),
            q_norm_w.into_tensor_arg(),
            kv_norm_w.into_tensor_arg(),
            q_lat_out.clone().into_tensor_arg(),
            kv_lat_out.clone().into_tensor_arg(),
            q_eps,
            kv_eps,
            q_rank,
            kv_rank,
        );

        (q_lat_out, kv_lat_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn mla_kv_append(
        kv_b_out: FloatTensor<Self>,
        kv_full: FloatTensor<Self>,
        prev_k: FloatTensor<Self>,
        prev_v: FloatTensor<Self>,
        kv_lora_rank: usize,
        qk_nope: usize,
        qk_pe: usize,
        v_dim: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let client = kv_b_out.client.clone();
        let device = kv_b_out.device.clone();
        let [_, num_heads, prev_len, q_head_dim] = prev_k.shape().dims::<4>();

        let next_k = Self::float_empty(
            Shape::from([1, num_heads, prev_len + 1, q_head_dim]),
            &device,
            FloatDType::F32,
        );
        let next_v = Self::float_empty(
            Shape::from([1, num_heads, prev_len + 1, v_dim]),
            &device,
            FloatDType::F32,
        );

        mla_kv_append_kernel::launch(
            &client,
            CubeCount::Static(num_heads as u32, 1, 1),
            CubeDim::new_3d(256, 1, 1),
            kv_b_out.into_tensor_arg(),
            kv_full.into_tensor_arg(),
            prev_k.into_tensor_arg(),
            prev_v.into_tensor_arg(),
            next_k.clone().into_tensor_arg(),
            next_v.clone().into_tensor_arg(),
            prev_len,
            kv_lora_rank,
            qk_nope,
            qk_pe,
            v_dim,
        );

        (next_k, next_v)
    }

    fn mla_decode_attn_gate(
        q: FloatTensor<Self>,
        k_cache: FloatTensor<Self>,
        v_cache: FloatTensor<Self>,
        gate: FloatTensor<Self>,
        softmax_scale: f32,
        has_gate: usize,
    ) -> FloatTensor<Self> {
        let client = q.client.clone();
        let device = q.device.clone();
        let [_, num_heads, kv_len, q_head_dim] = k_cache.shape().dims::<4>();
        let [_, _, _, v_dim] = v_cache.shape().dims::<4>();

        let out = Self::float_empty(
            Shape::from([1, 1, num_heads * v_dim]),
            &device,
            FloatDType::F32,
        );

        mla_decode_attn_gate_kernel::launch(
            &client,
            CubeCount::Static(num_heads as u32, 1, 1),
            CubeDim::new_3d(256, 1, 1),
            q.into_tensor_arg(),
            k_cache.into_tensor_arg(),
            v_cache.into_tensor_arg(),
            gate.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            softmax_scale,
            kv_len,
            has_gate,
            q_head_dim,
            v_dim,
        );

        out
    }


           fn q8_gemv_4way(
        hidden_states: FloatTensor<Self>,
        w0: QuantizedTensor<Self>,
        w1: QuantizedTensor<Self>,
        w2: QuantizedTensor<Self>,
        w3: QuantizedTensor<Self>,
    ) -> FloatTensor<Self> {
        let [in_dim, out_dim] = w0.shape().dims::<2>();
        let (v0, s0) = w0.quantized_handles().expect("w0 must be QFloat");
        let (v1, s1) = w1.quantized_handles().expect("w1 must be QFloat");
        let (v2, s2) = w2.quantized_handles().expect("w2 must be QFloat");
        let (v3, s3) = w3.quantized_handles().expect("w3 must be QFloat");

        let client = hidden_states.client.clone();
        let device = hidden_states.device.clone();

        let total_out = 4 * out_dim;
        let num_splits = (25_000 / total_out).clamp(1, (in_dim / 80).max(1));
        let partial = Self::float_empty(Shape::from([num_splits, total_out]), &device, FloatDType::F32);
        let out = Self::float_empty(Shape::from([total_out]), &device, FloatDType::F32);

        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static((total_out as u32).div_ceil(256), num_splits as u32, 1);

        q8_gemv_4way_partial_sum_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            hidden_states.into_tensor_arg(),
            v0.into_tensor_arg(),
            s0.into_tensor_arg(),
            v1.into_tensor_arg(),
            s1.into_tensor_arg(),
            v2.into_tensor_arg(),
            s2.into_tensor_arg(),
            v3.into_tensor_arg(),
            s3.into_tensor_arg(),
            partial.clone().into_tensor_arg(),
            in_dim,
            out_dim,
            num_splits,
        );

        q8_gemv_sum_reduction_kernel::launch(
            &client,
            CubeCount::Static((total_out as u32).div_ceil(256), 1, 1),
            cube_dim,
            partial.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            total_out,
            num_splits,
        );

        out
    }

    fn q8_gemv_2way_swiglu(
        hidden_states: FloatTensor<Self>,
        w0: QuantizedTensor<Self>,
        w1: QuantizedTensor<Self>,
    ) -> FloatTensor<Self> {
        let [in_dim, out_dim] = w0.shape().dims::<2>();
        let (v0, s0) = w0.quantized_handles().expect("w0 must be QFloat");
        let (v1, s1) = w1.quantized_handles().expect("w1 must be QFloat");

        let client = hidden_states.client.clone();
        let device = hidden_states.device.clone();

        let total_out = 2 * out_dim;
        let num_splits = (25_000 / total_out).clamp(1, (in_dim / 80).max(1));
        let partial = Self::float_empty(Shape::from([num_splits, total_out]), &device, FloatDType::F32);
        let out = Self::float_empty(Shape::from([1, 1, out_dim]), &device, FloatDType::F32);

        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static((total_out as u32).div_ceil(256), num_splits as u32, 1);

        q8_gemv_2way_partial_sum_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            hidden_states.into_tensor_arg(),
            v0.into_tensor_arg(),
            s0.into_tensor_arg(),
            v1.into_tensor_arg(),
            s1.into_tensor_arg(),
            partial.clone().into_tensor_arg(),
            in_dim,
            out_dim,
            num_splits,
        );

        q8_swiglu_reduction_kernel::launch(
            &client,
            CubeCount::Static((out_dim as u32).div_ceil(256), 1, 1),
            cube_dim,
            partial.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            out_dim,
            num_splits,
        );

        out
    }

           #[allow(clippy::too_many_arguments)]
    fn rda_prep_step(
        qkvg: FloatTensor<Self>,
        w_q: FloatTensor<Self>,
        w_k: FloatTensor<Self>,
        w_v: FloatTensor<Self>,
        conv_state: FloatTensor<Self>,
        decay_raw: FloatTensor<Self>,
        beta_raw: FloatTensor<Self>,
        rda_delta: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
        a_log: FloatTensor<Self>,
        q_scale: f32,
        gate_lower_bound: f32,
        num_heads: usize,
        head_dim: usize,
        kernel_size: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        let client = qkvg.client.clone();
        let device = qkvg.device.clone();

        let shape4 = Shape::from([1, 1, num_heads, head_dim]);
        let q_out = Self::float_empty(shape4.clone(), &device, FloatDType::F32);
        let k_out = Self::float_empty(shape4.clone(), &device, FloatDType::F32);
        let v_out = Self::float_empty(shape4.clone(), &device, FloatDType::F32);
        let next_conv = Self::float_empty(conv_state.shape(), &device, FloatDType::F32);
        let log_alpha_out = Self::float_empty(shape4, &device, FloatDType::F32);
        let beta_out = Self::float_empty(Shape::from([1, 1, num_heads]), &device, FloatDType::F32);

        rda_prep_step_kernel::launch(
            &client,
            CubeCount::Static(num_heads as u32, 1, 1),
            CubeDim::new_3d(256, 1, 1),
            qkvg.into_tensor_arg(),
            w_q.into_tensor_arg(),
            w_k.into_tensor_arg(),
            w_v.into_tensor_arg(),
            conv_state.into_tensor_arg(),
            decay_raw.into_tensor_arg(),
            beta_raw.into_tensor_arg(),
            rda_delta.into_tensor_arg(),
            dt_bias.into_tensor_arg(),
            a_log.into_tensor_arg(),
            q_out.clone().into_tensor_arg(),
            k_out.clone().into_tensor_arg(),
            v_out.clone().into_tensor_arg(),
            next_conv.clone().into_tensor_arg(),
            log_alpha_out.clone().into_tensor_arg(),
            beta_out.clone().into_tensor_arg(),
            q_scale,
            gate_lower_bound,
            num_heads,
            head_dim,
            kernel_size,
        );

        (q_out, k_out, v_out, next_conv, log_alpha_out, beta_out)
    }

    fn head_rmsnorm_gate(
        x: FloatTensor<Self>,
        qkvg: FloatTensor<Self>,
        norm_weight: FloatTensor<Self>,
        eps: f32,
        num_heads: usize,
        head_dim: usize,
    ) -> FloatTensor<Self> {
        let client = x.client.clone();
        let device = x.device.clone();

        let out = Self::float_empty(
            Shape::from([1, 1, num_heads * head_dim]),
            &device,
            FloatDType::F32,
        );

        head_rmsnorm_gate_kernel::launch(
            &client,
            CubeCount::Static(num_heads as u32, 1, 1),
            CubeDim::new_3d(256, 1, 1),
            x.into_tensor_arg(),
            qkvg.into_tensor_arg(),
            norm_weight.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            eps,
            num_heads,
            head_dim,
        );

        out
    }



        #[allow(clippy::too_many_arguments)]
    fn ple_gate_fused(
        stream: FloatTensor<Self>,
        gate_w: FloatTensor<Self>,
        layer_input: FloatTensor<Self>,
        proj_w: FloatTensor<Self>,
        norm_weight: FloatTensor<Self>,
        norm_eps: f32,
        n: usize,
        dim: usize,
        width: usize,
    ) -> FloatTensor<Self> {
        let client = stream.client.clone();
        let device = stream.device.clone();

        let gated_buf = Self::float_empty(Shape::from([width]), &device, FloatDType::F32);
        let proj_buf = Self::float_empty(Shape::from([dim]), &device, FloatDType::F32);
        let out_stream = Self::float_empty(stream.shape(), &device, FloatDType::F32);

        ple_gate_up_kernel::launch(
            &client,
            CubeCount::Static(width as u32, 1, 1),
            CubeDim::new_3d(256, 1, 1),
            stream.clone().into_tensor_arg(),
            gate_w.into_tensor_arg(),
            layer_input.into_tensor_arg(),
            gated_buf.clone().into_tensor_arg(),
            n,
            dim,
        );

        ple_gate_down_proj_kernel::launch(
            &client,
            CubeCount::Static(dim as u32, 1, 1),
            CubeDim::new_3d(256, 1, 1),
            gated_buf.into_tensor_arg(),
            proj_w.into_tensor_arg(),
            proj_buf.clone().into_tensor_arg(),
            width,
        );

        ple_gate_norm_add_kernel::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_3d(256, 1, 1),
            stream.into_tensor_arg(),
            proj_buf.into_tensor_arg(),
            norm_weight.into_tensor_arg(),
            out_stream.clone().into_tensor_arg(),
            norm_eps,
            n,
            dim,
        );

        out_stream
    }


       #[allow(clippy::too_many_arguments)]
    fn mhc_route_and_agg_f32(
        stream: FloatTensor<Self>,
        phi_pre: FloatTensor<Self>,
        phi_post: FloatTensor<Self>,
        phi_z: FloatTensor<Self>,
        alpha_pre: FloatTensor<Self>,
        alpha_post: FloatTensor<Self>,
        alpha_z: FloatTensor<Self>,
        b_pre: FloatTensor<Self>,
        b_post: FloatTensor<Self>,
        b_z: FloatTensor<Self>,
        eta: FloatTensor<Self>,
        helmert: FloatTensor<Self>,
        chart_base: FloatTensor<Self>,
        norm_weight: FloatTensor<Self>,
        n: usize,
        dim: usize,
        eps: f32,
        post_factor: f32,
        norm_eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let client = stream.client.clone();
        let device = stream.device.clone();

        let total_rows = 2 * n + (n - 1) * (n - 1);
        let dots_buf = Self::float_empty(Shape::from([total_rows]), &device, FloatDType::F32);
        let branch_in_out = Self::float_empty(Shape::from([1, 1, dim]), &device, FloatDType::F32);
        let h_post_out = Self::float_empty(Shape::from([1, n]), &device, FloatDType::F32);
        let h_res_out = Self::float_empty(Shape::from([1, n, n]), &device, FloatDType::F32);

        mhc_dots_kernel::launch(
            &client,
            CubeCount::Static(total_rows as u32, 1, 1),
            CubeDim::new_3d(256, 1, 1),
            stream.clone().into_tensor_arg(),
            phi_pre.into_tensor_arg(),
            phi_post.into_tensor_arg(),
            phi_z.into_tensor_arg(),
            dots_buf.clone().into_tensor_arg(),
            n,
            dim,
        );

        mhc_route_agg_norm_kernel::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_3d(256, 1, 1),
            stream.into_tensor_arg(),
            dots_buf.into_tensor_arg(),
            alpha_pre.into_tensor_arg(),
            alpha_post.into_tensor_arg(),
            alpha_z.into_tensor_arg(),
            b_pre.into_tensor_arg(),
            b_post.into_tensor_arg(),
            b_z.into_tensor_arg(),
            eta.into_tensor_arg(),
            helmert.into_tensor_arg(),
            chart_base.into_tensor_arg(),
            norm_weight.into_tensor_arg(),
            branch_in_out.clone().into_tensor_arg(),
            h_post_out.clone().into_tensor_arg(),
            h_res_out.clone().into_tensor_arg(),
            eps,
            post_factor,
            norm_eps,
            n,
            dim,
        );

        (branch_in_out, h_post_out, h_res_out)
    }



    fn mhc_mix(
        stream: FloatTensor<Self>,
        branch_out: FloatTensor<Self>,
        h_post: FloatTensor<Self>,
        h_res: FloatTensor<Self>,
        n: usize,
        dim: usize,
    ) -> FloatTensor<Self> {
        let client = stream.client.clone();
        let device = stream.device.clone();

let out = Self::float_empty(stream.shape(), &device, FloatDType::F32);

        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static((dim as u32).div_ceil(cube_dim.x), 1, 1);

        mhc_mix_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            stream.into_tensor_arg(),
            branch_out.into_tensor_arg(),
            h_post.into_tensor_arg(),
            h_res.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            n,
            dim,
        );

        out
    }


                fn f32_gemv_t_partial_sum(
        hidden_states: FloatTensor<Self>,
        weights: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let client = hidden_states.client.clone();
        let device = hidden_states.device.clone();

        let [out_dim, in_dim] = weights.shape().dims::<2>();
        let max_splits = (25_000 / out_dim).clamp(1, (in_dim / 8).max(1));
        let mut num_splits = max_splits;
        while num_splits > 1 && in_dim % (num_splits * 8) != 0 {
            num_splits -= 1;
        }

        let output =
            Self::float_empty(Shape::from([num_splits, out_dim]), &device, FloatDType::F32);
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count =
            CubeCount::Static((out_dim as u32).div_ceil(cube_dim.x), num_splits as u32, 1);

        f32_gemv_t_partial_sum_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            hidden_states.into_tensor_arg(),
            weights.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            in_dim,
            out_dim,
            num_splits,
        );

        if num_splits == 1 {
            return Self::float_reshape(output, Shape::from([out_dim]));
        }

        let reduced = Self::float_empty(Shape::from([out_dim]), &device, FloatDType::F32);
        let reduce_count = CubeCount::Static((out_dim as u32).div_ceil(cube_dim.x), 1, 1);

        q8_gemv_sum_reduction_kernel::launch(
            &client,
            reduce_count,
            cube_dim,
            output.into_tensor_arg(),
            reduced.clone().into_tensor_arg(),
            out_dim,
            num_splits,
        );
        reduced
    }

    #[allow(clippy::too_many_arguments)]
    fn mhc_route(
        stream: FloatTensor<Self>,
        phi_pre: FloatTensor<Self>,
        phi_post: FloatTensor<Self>,
        phi_z: FloatTensor<Self>,
        alpha_pre: FloatTensor<Self>,
        alpha_post: FloatTensor<Self>,
        alpha_z: FloatTensor<Self>,
        b_pre: FloatTensor<Self>,
        b_post: FloatTensor<Self>,
        b_z: FloatTensor<Self>,
        eta: FloatTensor<Self>,
        helmert: FloatTensor<Self>,
        chart_base: FloatTensor<Self>,
        n: usize,
        dim: usize,
        eps: f32,
        post_factor: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let client = stream.client.clone();
        let device = stream.device.clone();

        let h_pre_out = Self::float_empty(Shape::from([1, n]), &device, FloatDType::F32);
        let h_post_out = Self::float_empty(Shape::from([1, n]), &device, FloatDType::F32);
        let h_res_out = Self::float_empty(Shape::from([1, n, n]), &device, FloatDType::F32);

               mhc_route_kernel::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_3d(256, 1, 1),
            stream.into_tensor_arg(),
            phi_pre.into_tensor_arg(),
            phi_post.into_tensor_arg(),
            phi_z.into_tensor_arg(),
            alpha_pre.into_tensor_arg(),
            alpha_post.into_tensor_arg(),
            alpha_z.into_tensor_arg(),
            b_pre.into_tensor_arg(),
            b_post.into_tensor_arg(),
            b_z.into_tensor_arg(),
            eta.into_tensor_arg(),
            helmert.into_tensor_arg(),
            chart_base.into_tensor_arg(),
            h_pre_out.clone().into_tensor_arg(),
            h_post_out.clone().into_tensor_arg(),
            h_res_out.clone().into_tensor_arg(),
            eps,
            post_factor,
            n,
            dim,
        );


        (h_pre_out, h_post_out, h_res_out)
    }



      fn rda_recurrent_step(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        log_alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        state: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let client = q.client.clone();
        let device = q.device.clone();
        let [num_heads, key_dim] = q.shape().dims::<2>();
        let [_h, value_dim] = v.shape().dims::<2>();

        let output =
            Self::float_empty(Shape::from([num_heads, value_dim]), &device, FloatDType::F32);
        let total_rows = (num_heads * value_dim) as u32;
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static(total_rows.div_ceil(cube_dim.x), 1, 1);

        rda_recurrent_step_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            q.into_tensor_arg(),
            k.into_tensor_arg(),
            v.into_tensor_arg(),
            log_alpha.into_tensor_arg(),
            beta.into_tensor_arg(),
            state.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            num_heads,
            key_dim,
            value_dim,
        );

        (output, state)
    }


    fn q8_embedding_lookup(
        table: QuantizedTensor<Self>,
        ids: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        let (values, scales) = table
            .quantized_handles()
            .expect("Embedding table must be QFloat");
        let client = values.client.clone();
        let device = values.device.clone();

        let [_vocab, dim] = table.shape().dims::<2>();
        let [_b, n] = ids.shape().dims::<2>();

        // Have to import burn::backend::ops:FloatTensorOps
        let output = Self::float_empty(Shape::from([n, dim]), &device, FloatDType::F32);
        let num_elements = (n * dim) as u32;
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static(num_elements.div_ceil(cube_dim.x), 1, 1);

        q8_embedding_lookup_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            values.into_tensor_arg(),
            ids.into_tensor_arg(),
            scales.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            dim,
        );

        output
    }
    fn q8_ple_lookup(
        table: QuantizedTensor<Self>,
        ids: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        let (values, scales) = table
            .quantized_handles()
            .expect("PLE table must be QFloat");
        let client = values.client.clone();
        let device = values.device.clone();

        let [_vocab, row_width] = table.shape().dims::<2>();
        let [_b, n] = ids.shape().dims::<2>();

        let output =
            Self::float_empty(Shape::from([n, row_width]), &device, FloatDType::F32);
        let num_elements = (n * row_width) as u32;
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static(num_elements.div_ceil(cube_dim.x), 1, 1);

        q8_embedding_lookup_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            values.into_tensor_arg(),
            ids.into_tensor_arg(),
            scales.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            row_width,
        );

        output
    }
    fn q8_gemv(
        hidden_states: FloatTensor<Self>,
        weights: QuantizedTensor<Self>,
    ) -> FloatTensor<Self> {
        let (values, scales) = weights.quantized_handles().expect("weights must be QFloat");
        let client = values.client.clone();
        let device = values.device.clone();

        let [in_dim, out_dim] = weights.shape().dims::<2>();
        let output = Self::float_empty(Shape::from([out_dim]), &device, FloatDType::F32);
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static((out_dim as u32).div_ceil(cube_dim.x), 1, 1);

        q8_gemv_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            hidden_states.into_tensor_arg(),
            values.into_tensor_arg(),
            scales.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            in_dim,
            out_dim,
        );
        output
    }

    fn q8_gemv_partial_sum(
        hidden_states: FloatTensor<Self>,
        weights: QuantizedTensor<Self>,
    ) -> FloatTensor<Self> {
        let (values, scales) = weights.quantized_handles().expect("weights must be QFloat");
        let client = values.client.clone();
        let device = values.device.clone();

        let [in_dim, out_dim] = weights.shape().dims::<2>();
        let num_splits = (25_000 / out_dim).clamp(1, (in_dim / 80).max(1));
        // Partial sum output
        let output =
            Self::float_empty(Shape::from([num_splits, out_dim]), &device, FloatDType::F32);
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count =
            CubeCount::Static((out_dim as u32).div_ceil(cube_dim.x), num_splits as u32, 1);

        q8_gemv_partial_sum_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            hidden_states.into_tensor_arg(),
            values.into_tensor_arg(),
            scales.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            in_dim,
            out_dim,
            num_splits,
        );
        let reduced = Self::float_empty(Shape::from([out_dim]), &device, FloatDType::F32);
        let reduce_count = CubeCount::Static((out_dim as u32).div_ceil(cube_dim.x), 1, 1);

        q8_gemv_sum_reduction_kernel::launch(
            &client,
            reduce_count,
            cube_dim,
            output.into_tensor_arg(),
            reduced.clone().into_tensor_arg(),
            out_dim,
            num_splits,
        );
        reduced
    }

    fn gate_proj(
        hidden_states: FloatTensor<Self>,
        w_b: FloatTensor<Self>,
        w_a: FloatTensor<Self>,
        a_log: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let client = hidden_states.client.clone();
        let device = hidden_states.device.clone();
        let [in_dim, n_heads] = w_b.shape().dims::<2>();
        let output = Self::float_empty(Shape::from([2 * n_heads]), &device, FloatDType::F32);
        let num_splits = 8;

        let num_units = 2 * n_heads * num_splits;
        let cube_dim = CubeDim::new_3d(num_units as u32, 1, 1);
        let cube_count = CubeCount::Static(1, 1, 1);

        gate_proj_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            hidden_states.into_tensor_arg(),
            w_b.into_tensor_arg(),
            w_a.into_tensor_arg(),
            a_log.into_tensor_arg(),
            dt_bias.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            in_dim,
            n_heads,
            num_splits,
        );

        output
    }

    fn q8_lm_head(
        hidden_states: FloatTensor<Self>,
        embeddings: QuantizedTensor<Self>,
    ) -> FloatTensor<Self> {
        let (values, scales) = embeddings
            .quantized_handles()
            .expect("Embeddings must be Q8F quantized!");
        let client = values.client.clone();
        let device = values.device.clone();
        let [vocab_size, dim] = embeddings.shape().dims::<2>();
        let output = Self::float_empty(Shape::from([vocab_size]), &device, FloatDType::F32);

        //let num_units = vocab_size * 64;
        let plane_size = (client.properties().hardware.plane_size_max as usize).max(1);
        let num_units = vocab_size * plane_size;
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static((num_units as u32).div_ceil(cube_dim.x), 1, 1);

        q8_lm_head_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            hidden_states.into_tensor_arg(),
            values.into_tensor_arg(),
            scales.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            dim,
        );

        output
    }

    fn argmax_partial(logits: FloatTensor<Self>) -> (FloatTensor<Self>, IntTensor<Self>) {
        let device = logits.device.clone();
        let client = logits.client.clone();
        let [vocab_size] = logits.shape().dims::<1>();
        let num_scans = 8;
        let output = Self::float_empty(
            Shape::from([vocab_size / num_scans]),
            &device,
            FloatDType::F32,
        );
        // Have to include burn::backend::ops::IntTensorOps
        let output_indices = Self::int_empty(
            Shape::from([vocab_size / num_scans]),
            &device,
            IntDType::I32,
        );
        let num_units = vocab_size / num_scans;
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static((num_units as u32).div_ceil(cube_dim.x), 1, 1);

        argmax_partial_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            logits.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            output_indices.clone().into_tensor_arg(),
            vocab_size,
            num_scans,
        );

        (output, output_indices)
    }
    
    fn f32_gemv_partial_sum(
    hidden_states: FloatTensor<Self>,
    weights: FloatTensor<Self>,
) -> FloatTensor<Self> {
    let client = hidden_states.client.clone();
    let device = hidden_states.device.clone();

    let [in_dim, out_dim] = weights.shape().dims::<2>();
    // Pick the largest num_splits <= 8 that cleanly divides (in_dim / 8)
    let max_splits = (25_000 / out_dim).clamp(1, (in_dim / 8).max(1));
    let mut num_splits = max_splits;
    while num_splits > 1 && in_dim % (num_splits * 8) != 0 {
        num_splits -= 1;
    }

    let output = Self::float_empty(Shape::from([num_splits, out_dim]), &device, FloatDType::F32);
    let cube_dim = CubeDim::new_3d(256, 1, 1);
    let cube_count =
        CubeCount::Static((out_dim as u32).div_ceil(cube_dim.x), num_splits as u32, 1);

    f32_gemv_partial_sum_kernel::launch(
        &client,
        cube_count,
        cube_dim,
        hidden_states.into_tensor_arg(),
        weights.into_tensor_arg(),
        output.clone().into_tensor_arg(),
        in_dim,
        out_dim,
        num_splits,
    );

if num_splits == 1 {
    return Self::float_reshape(output, Shape::from([out_dim]));
}


    let reduced = Self::float_empty(Shape::from([out_dim]), &device, FloatDType::F32);
    let reduce_count = CubeCount::Static((out_dim as u32).div_ceil(cube_dim.x), 1, 1);

    q8_gemv_sum_reduction_kernel::launch(
        &client,
        reduce_count,
        cube_dim,
        output.into_tensor_arg(),
        reduced.clone().into_tensor_arg(),
        out_dim,
        num_splits,
    );
    reduced
}


    fn argmax_final(
        partial: FloatTensor<Self>,
        partial_indices: IntTensor<Self>,
    ) -> IntTensor<Self> {
        let device = partial.device.clone();
        let client = partial.client.clone();
        let [dim] = partial.shape().dims::<1>();

        let output = Self::int_empty(Shape::from([1]), &device, IntDType::I32);
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static(1, 1, 1);

        argmax_final::launch(
            &client,
            cube_count,
            cube_dim,
            partial.into_tensor_arg(),
            partial_indices.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            dim,
        );
        output
    }
}


/// embeddings: (vocab_size, emb_dim)
///
/// input_ids: (batch_size, seq_len)
///
/// Currently only works with batch size 1.
/// Make sure embeddings are tensor-scale Q8F quantized
pub fn q8_embedding_lookup(
    embeddings: burn::Tensor<2>,
    input_ids: burn::Tensor<2, burn::tensor::Int>,
) -> burn::Tensor<2> {
    let out = <Dispatch as CustomKernels>::q8_embedding_lookup(
        embeddings.into_dispatch(),
        input_ids.into_dispatch(),
    );
    let out = burn::Tensor::<2>::from_dispatch(out);
    out
}

/// Gathers whole rows of the per-layer input table.
///
/// `table` is `[vocab_size, num_layers * width]` in Q8F `per_block([64])`, so its scales are one
/// per 64-wide block along the row and the kernel's scale index stays `row * (row_width / 64) +
/// col / 64`.
pub fn q8_ple_lookup(
    table: burn::Tensor<2>,
    input_ids: burn::Tensor<2, burn::tensor::Int>,
) -> burn::Tensor<2> {
    let out = <Dispatch as CustomKernels>::q8_ple_lookup(
        table.into_dispatch(),
        input_ids.into_dispatch(),
    );
    burn::Tensor::<2>::from_dispatch(out)
}

pub fn q8_gemv(hidden_states: burn::Tensor<3>, weights: burn::Tensor<2>) -> burn::Tensor<3> {
    let out = <Dispatch as CustomKernels>::q8_gemv(
        hidden_states.squeeze_dims::<1>(&[0, 1]).into_dispatch(),
        weights.into_dispatch(),
    );
    let out = burn::Tensor::<1>::from_dispatch(out).unsqueeze_dims::<3>(&[0, 1]);
    out
}

pub fn q8_gemv_partial_sum(
    hidden_states: burn::Tensor<3>,
    weights: burn::Tensor<2>,
) -> burn::Tensor<3> {
    let out = <Dispatch as CustomKernels>::q8_gemv_partial_sum(
        hidden_states.squeeze_dims::<1>(&[0, 1]).into_dispatch(),
        weights.into_dispatch(),
    );
    let out = burn::Tensor::<1>::from_dispatch(out).unsqueeze_dims::<3>(&[0, 1]);
    out
}


pub fn q8_lm_head(hidden_states: burn::Tensor<3>, embeddings: burn::Tensor<2>) -> burn::Tensor<3> {
    let out = <Dispatch as CustomKernels>::q8_lm_head(
        hidden_states.squeeze_dims::<1>(&[0, 1]).into_dispatch(),
        embeddings.into_dispatch(),
    );
    let out = burn::Tensor::<1>::from_dispatch(out);
    out.unsqueeze_dims::<3>(&[0, 1])
}

pub fn argmax(logits: burn::Tensor<1>) -> burn::Tensor<1, burn::tensor::Int> {
    let (partial, partial_indices) =
        <Dispatch as CustomKernels>::argmax_partial(logits.into_dispatch());
    let index = <Dispatch as CustomKernels>::argmax_final(partial, partial_indices);
    let out = burn::Tensor::<1, burn::tensor::Int>::from_dispatch(index);
    out
}
