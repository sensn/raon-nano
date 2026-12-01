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
    n: usize,
    dim: usize,
    eps: f32,
    post_factor: f32,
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
        n,
        dim,
        eps,
        post_factor,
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
fn mhc_route_and_agg_f32_kernel(
    stream: &Tensor<f32>,            // [n * C]
    phi_pre: &Tensor<f32>,           // [n, n * C]
    phi_post: &Tensor<f32>,          // [n, n * C]
    phi_z: &Tensor<f32>,             // [(n-1)^2, n * C]
    alpha_pre: &Tensor<f32>,         //
    alpha_post: &Tensor<f32>,        //
    alpha_z: &Tensor<f32>,           //
    b_pre: &Tensor<f32>,             // [n]
    b_post: &Tensor<f32>,            // [n]
    b_z: &Tensor<f32>,               // [(n-1)^2]
    eta: &Tensor<f32>,               //
    helmert: &Tensor<f32>,           // [n, n - 1]
    chart_base: &Tensor<f32>,        // [n, n]
    branch_in_out: &mut Tensor<f32>, // [1, 1, C]
    h_post_out: &mut Tensor<f32>,    // [1, n]
    h_res_out: &mut Tensor<f32>,     // [1, n, n]
    eps: f32,
    post_factor: f32,
    #[comptime] n: usize,
    #[comptime] dim: usize,
) {
    let tid = usize::cast_from(UNIT_POS);
    let zero = 0usize;
    let total_in = n * dim;
    let n_minus_1 = n - 1;
    let n_mix = n_minus_1 * n_minus_1;
    let total_rows = 2 * n + n_mix;

    let mut smem = Shared::<[f32]>::new_slice(320usize);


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

    // 2. Parallel F32 dot products across all 256 threads
    for r in 0..total_rows {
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

        let mut s = 128usize;
        while s > 0 {
            if tid < s {
                smem[tid] = smem[tid] + smem[tid + s];
            }
            sync_cube();
            s = s / 2;
        }

        if tid == 0 {
            smem[256 + r] = smem[zero];
        }
        sync_cube();
    }

    // 3. Thread 0 computes h_pre, h_post, and closed-form h_res
    if tid == 0 {
        let a_pre = alpha_pre[zero];
        let a_post = alpha_post[zero];
        let a_z = alpha_z[zero];
        for i in 0..n {
let z = smem[256 + i] * inv * a_pre + b_pre[i];
smem[288 + i] = 1.0f32 / (1.0f32 + f32::exp(-z));
        }
        for i in 0..n {
let z = smem[256 + n + i] * inv * a_post + b_post[i];
            h_post_out[i] = (1.0f32 / (1.0f32 + f32::exp(-z))) * post_factor;
        }
        for r in 0..n_mix {
smem[r] = smem[256 + 2 * n + r] * inv * a_z + b_z[r];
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

    // 4. All 256 threads write branch_in[c] = sum_s(h_pre[s] * stream[s * dim + c])
    let mut c = tid;
    while c < dim {
        let mut acc = 0.0f32;
        for s in 0..n {
acc += smem[288 + s] * stream[s * dim + c];
        }
        branch_in_out[c] = acc;
        c += 256;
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
        dim: &usize,
        _eps: &f32,
        _post_factor: &f32,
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
        n: usize,
        dim: usize,
        eps: f32,
        post_factor: f32,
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
        n: usize,
        dim: usize,
        eps: f32,
        post_factor: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let client = stream.client.clone();
        let device = stream.device.clone();

        let branch_in_out = Self::float_empty(Shape::from([1, 1, dim]), &device, FloatDType::F32);
        let h_post_out = Self::float_empty(Shape::from([1, n]), &device, FloatDType::F32);
        let h_res_out = Self::float_empty(Shape::from([1, n, n]), &device, FloatDType::F32);

        mhc_route_and_agg_f32_kernel::launch(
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
            branch_in_out.clone().into_tensor_arg(),
            h_post_out.clone().into_tensor_arg(),
            h_res_out.clone().into_tensor_arg(),
            eps,
            post_factor,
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
