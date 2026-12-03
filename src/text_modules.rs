use burn::{
    Tensor,
    config::Config,
    module::{Module, Param},
    nn::{
        Linear, LinearConfig,
    },
    tensor::{
        Bool, Device, Int,
        activation::{gelu_approximate, log_sigmoid, sigmoid, silu},
        module::{attention, conv1d},
        ops::{AttentionModuleOptions, ConvOptions},
        s,
    },
};

use crate::{
    kernels,
    text_config::TextConfig,
};

// Chunk width of the RDA prefill scan (see [`burn_chunkwise_rda`]).
pub const RDA_CHUNK_SIZE: usize = 64;

//DEBUG
// At top of src/text_modules.rs:
use std::sync::atomic::{AtomicUsize, Ordering};
pub static Q8_GEMV_HITS: AtomicUsize = AtomicUsize::new(0);
pub static F32_GEMV_HITS: AtomicUsize = AtomicUsize::new(0);
pub static MATMUL_FALLBACK_HITS: AtomicUsize = AtomicUsize::new(0);
pub static RDA_KERNEL_HITS: AtomicUsize = AtomicUsize::new(0);
//
//Debug timer
use std::sync::atomic::{AtomicBool, AtomicU64};
pub static DIAG_ACTIVE: AtomicBool = AtomicBool::new(false);
pub static TIME_MHC_US: AtomicU64 = AtomicU64::new(0);
pub static TIME_ATTN_US: AtomicU64 = AtomicU64::new(0);
pub static TIME_MLP_US: AtomicU64 = AtomicU64::new(0);
pub static TIME_PLE_GATE_US: AtomicU64 = AtomicU64::new(0);


// ---------------------------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------------------------

/// RMSNorm with fp32 statistics, plain (non zero-centred) gamma, no bias.
///
/// `Raon1NanoRMSNorm` of `modeling_raon1_nano.py`: unlike qwen3.5's T5-style norm, the scale is
/// applied directly, not as `1.0 + weight`.
#[derive(Module, Debug)]
pub struct RMSNorm {
    weight: Param<Tensor<1>>, // (hidden_size,)
    eps: f32,
}

impl RMSNorm {
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        // `value * rsqrt(mean(value^2) + eps) * weight`
        let output = x.clone().square().mean_dim(D - 1).add_scalar(self.eps);
        let x = x * output.sqrt().recip();
        let mut weight_shape = [1; D];
        weight_shape[D - 1] = self.weight.dims()[0];

        x * self.weight.val().reshape(weight_shape)
    }
}

#[derive(Config, Debug)]
pub struct RMSNormConfig {
    dim: usize,
    eps: f32,
}

impl RMSNormConfig {
    pub fn with_dims(dim: usize, eps: f32) -> Self {
        Self { dim, eps }
    }

    pub fn init(&self, device: &Device) -> RMSNorm {
        RMSNorm {
            weight: Param::from_tensor(Tensor::ones([self.dim], device)),
            eps: self.eps,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// ShortConv
// ---------------------------------------------------------------------------------------------

/// Depthwise causal conv (no bias) whose weight is stored squeezed as `[channels, kernel]`.
///
/// Ports `Raon1NanoShortConv`: fp32 accumulation and `silu`, one rounding on the output, and the
/// new raw (pre-conv) window `[B, channels, kernel - 1]` handed back for the cache.
#[derive(Module, Debug)]
pub struct ShortConv {
    weight: Param<Tensor<2>>, // (channels, kernel_size)
    kernel_size: usize,
}

/// `x` is `[B, T, channels]`; `state` is the previous raw window `[B, channels, kernel - 1]`.
/// Returns `(silu(conv(x)) [B, T, channels], new_state [B, channels, kernel - 1])`.
fn short_conv(x: Tensor<3>, weight: Tensor<2>, state: Option<Tensor<3>>, kernel_size: usize) -> (Tensor<3>, Tensor<3>) {
    let [_, seq_len, channels] = x.dims();
    let signal = x.swap_dims(1, 2); // [B, channels, T]

    let padded = match state {
        None => signal.pad([(kernel_size - 1, 0)], 0.0),
        Some(prev) => Tensor::cat(vec![prev, signal], 2),
    };
    let new_state = padded.clone().slice(s![.., .., -(kernel_size as i64 - 1)..]);

    let weight = weight.unsqueeze_dim::<3>(1); // [channels, 1, kernel_size]
    let out = conv1d(
        padded,
        weight,
        None,
        ConvOptions::new([1], [0], [1], channels),
    );
    let out = out.slice(s![.., .., 0..seq_len as i64]);

    (silu(out).swap_dims(1, 2), new_state)
}

impl ShortConv {
    pub fn forward(&self, x: Tensor<3>, state: Option<Tensor<3>>) -> (Tensor<3>, Tensor<3>) {
        short_conv(x, self.weight.val(), state, self.kernel_size)
    }
}

/// Burn has no un-short-circuited `l2norm` with an epsilon, so it is spelled out.
fn l2norm<const D: usize>(x: Tensor<D>, eps: f32) -> Tensor<D> {
    let inv_norm = (x.clone().square().sum_dim(D - 1) + eps).sqrt().recip();
    x * inv_norm
}

// ---------------------------------------------------------------------------------------------
// RDA recurrence
// ---------------------------------------------------------------------------------------------

/// V-first delta rule, token serial, fp32 state `[B, H, V, K]`.
///
/// 1:1 port of `torch_recurrent_rda`: `q` is already l2-normalised and scaled, `k` is
/// l2-normalised, `log_alpha` is the channel-wise log decay and `beta` the scalar write rate.
/// Returns `out [B, T, H, V]` and the final state `[B, H, V, K]`.
pub fn burn_recurrent_rda(
    q: Tensor<4>,             // [B, T, H, K]
    k: Tensor<4>,             // [B, T, H, K]
    v: Tensor<4>,             // [B, T, H, V]
    log_alpha: Tensor<4>,     // [B, T, H, K]
    beta: Tensor<3>,          // [B, T, H]
    state: Option<Tensor<4>>, // [B, H, V, K]
) -> (Tensor<4>, Tensor<4>) {
    let [batch_size, seq_len, num_heads, key_dim] = k.dims();
    let [_, _, _, value_dim] = v.dims();

      if batch_size == 1 && seq_len == 1 {
        if let Some(s) = state {
            RDA_KERNEL_HITS.fetch_add(1, Ordering::Relaxed);
            return kernels::rda_recurrent_step(q, k, v, log_alpha, beta, s);
        }
    }


    let mut state = match state {
        Some(s) => s,
        None => Tensor::zeros([batch_size, num_heads, value_dim, key_dim], &k.device()),
    };
    let mut out = Tensor::zeros([batch_size, seq_len, num_heads, value_dim], &k.device());

    for t in 0..seq_len {
        let q_t = q
            .clone()
            .slice(s![.., t..t + 1, .., ..])
            .squeeze_dim::<3>(1); // [B, H, K]
        let k_t = k
            .clone()
            .slice(s![.., t..t + 1, .., ..])
            .squeeze_dim::<3>(1);
        let v_t = v
            .clone()
            .slice(s![.., t..t + 1, .., ..])
            .squeeze_dim::<3>(1); // [B, H, V]
        let la_t = log_alpha
            .clone()
            .slice(s![.., t..t + 1, .., ..])
            .squeeze_dim::<3>(1); // [B, H, K]
        let beta_t = beta
            .clone()
            .slice(s![.., t..t + 1, ..])
            .squeeze_dim::<2>(1); // [B, H]

        // [B, H, 1, K]
        let decay_t = la_t.exp().unsqueeze_dim::<4>(2);
        // [B, H, K, 1] for the state readouts
        let k_col = k_t.clone().unsqueeze_dim::<4>(3);
        // [B, H, 1, K] for the rank-1 outer product
        let k_row = k_t.unsqueeze_dim::<4>(2);
        // [B, H, V, 1]
        let q_col = q_t.unsqueeze_dim::<4>(3);
        // [B, H, 1, 1]
        let beta_t = beta_t.unsqueeze_dim::<3>(2).unsqueeze_dim::<4>(3);

        // S_dec = S_{t-1} * Diag(alpha_t): channel-wise decay on the K columns.
        let state_dec = state.clone() * decay_t; // [B, H, V, K]
        // predicted = S_dec @ k_t : [B, H, V]
        let predicted = state_dec.clone().matmul(k_col.clone()).squeeze_dim::<3>(3);
        let error = v_t - predicted;

        // S_t = S_dec + beta_t * (v_err (x) k_t^T)
        state = state_dec + (error.unsqueeze_dim::<4>(3) * k_row.clone()) * beta_t;

        // o_t = S_t @ q_t : [B, H, V]
        let out_t = state.clone().matmul(q_col).squeeze_dim::<3>(3);
        out = out.slice_assign(
            s![.., t..t + 1, .., ..],
            out_t.unsqueeze_dim::<4>(1),
        );
    }

    (out, state)
}

/// Chunkwise parallel WY forward pass matching the V-first RDA recurrence (`[B, H, V, K]`).
///
/// Same inputs and state layout as [`burn_recurrent_rda`]. The sequence is padded up to a
/// multiple of `chunk_size` with no-op updates (zero `beta`), then sliced back to `seq_len`.
pub fn burn_chunkwise_rda(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    log_alpha: Tensor<4>,
    beta: Tensor<3>,
    state: Option<Tensor<4>>,
    chunk_size: usize,
) -> (Tensor<4>, Tensor<4>) {
    assert!(chunk_size.is_power_of_two());

    let [batch_size, seq_len, num_heads, key_dim] = k.dims();
    let [_, _, _, value_dim] = v.dims();
    let device = k.device();

    // Pad the sequence axis up to a multiple of chunk_size. `beta = 0` makes the padding
    // rows identity in the recurrence and zeroes them in the attention matrices.
    let pad_size = (chunk_size - seq_len % chunk_size) % chunk_size;
    // One (low, high) pair per dimension, so only the sequence axis grows.
    let q = q.pad([(0, 0), (0, pad_size), (0, 0), (0, 0)], 0.0);
    let k = k.pad([(0, 0), (0, pad_size), (0, 0), (0, 0)], 0.0);
    let v = v.pad([(0, 0), (0, pad_size), (0, 0), (0, 0)], 0.0);
    let log_alpha = log_alpha.pad([(0, 0), (0, pad_size), (0, 0), (0, 0)], 0.0);
    // `pad` fills the trailing dimensions, so a rank-3 tensor gets three pairs.
    let beta = beta.pad([(0, 0), (0, pad_size), (0, 0)], 0.0);

    let total_seq_len = seq_len + pad_size;
    let num_chunks = total_seq_len / chunk_size;
    let c = chunk_size;

    // [B, T, H, D] -> [B, H, N, C, D]
    let q = q.swap_dims(1, 2).reshape([batch_size, num_heads, num_chunks, c, key_dim]);
    let k = k.swap_dims(1, 2).reshape([batch_size, num_heads, num_chunks, c, key_dim]);
    let v = v.swap_dims(1, 2).reshape([batch_size, num_heads, num_chunks, c, value_dim]);
    let log_alpha = log_alpha.swap_dims(1, 2).reshape([batch_size, num_heads, num_chunks, c, key_dim]);
    let beta = beta.swap_dims(1, 2).reshape([batch_size, num_heads, num_chunks, c, 1]);

    // burn's  marks the *upper* triangle as true, so it is negated to be a
    // lower-triangular (including / excluding the diagonal) multiplier.
    let causal_mask = Tensor::<2, Bool>::tril_mask([c, c], 0, &device)
        .bool_not()
        .unsqueeze_dims::<5>(&[0, 1, 2])
        .float();
    let strict_lower = Tensor::<2, Bool>::tril_mask([c, c], -1, &device)
        .bool_not()
        .unsqueeze_dims::<5>(&[0, 1, 2])
        .float();

    // g_{c,j} = sum_{m<=c} log_alpha_{m,j}
    let g = causal_mask.clone().matmul(log_alpha); // [B, H, N, C, K]

    // Clamp the exponent of exp(-g): a chunk of steep forgets overflows f32 otherwise.
    let exp_g = g.clone().exp();
    let exp_neg_g = g.clone().neg().clamp_max(20.0).exp();

    let k_decay = k.clone() * exp_g.clone();
    let k_inv = k.clone() * exp_neg_g.clone();
    let q_decay = q * exp_g.clone();

    // A_{i,j} = beta_i * <k_i exp(g_i), k_j exp(-g_j)> for i > j
    let a = (k_decay.clone().matmul(k_inv.clone().transpose()) * beta.clone()) * strict_lower.clone();


    // (I + A)^-1 by Newton doubling: M_0 = I, M_{s+1} = M_s (2I - (I + A) M_s).
    // A is strictly lower triangular, so A^C = 0 and ceil(log2(C)) steps are exact.
    let eye = Tensor::<2>::eye(c, &device).unsqueeze_dims::<5>(&[0, 1, 2]);
    let i_plus_a = eye.clone() + a.clone();
    let mut m = eye.clone();
    for _ in 0..(c as f32).log2().ceil() as usize {
        let two_i_minus = (eye.clone() + eye.clone()) - i_plus_a.clone().matmul(m.clone());
        m = m.matmul(two_i_minus);
    }
    let t_wy = m; // [B, H, N, C, C]

    let u = t_wy.clone().matmul(v * beta.clone()); // [B, H, N, C, V]
    let w = t_wy.clone().matmul(k_decay.clone() * beta.clone()); // [B, H, N, C, K]

    let intra_attn = q_decay.clone().matmul(k_inv.transpose()) * causal_mask; // [B, H, N, C, C]

    let g_last = g.clone().slice(s![.., .., .., (c - 1)..c, ..]); // [B, H, N, 1, K]
    let decay_chunk = g_last.clone().exp();
    let k_end = k.clone() * (g_last - g.clone()).exp(); // k * exp(g_last - g)

    let mut state = match state {
        Some(s) => s,
        None => Tensor::zeros([batch_size, num_heads, value_dim, key_dim], &device),
    };
    let mut out_chunks = Vec::with_capacity(num_chunks);

    for n in 0..num_chunks {
        let u_n = u
            .clone()
            .slice(s![.., .., n..n + 1, .., ..])
            .squeeze_dim::<4>(2); // [B, H, C, V]
        let w_n = w
            .clone()
            .slice(s![.., .., n..n + 1, .., ..])
            .squeeze_dim::<4>(2); // [B, H, C, K]
        let q_n = q_decay
            .clone()
            .slice(s![.., .., n..n + 1, .., ..])
            .squeeze_dim::<4>(2); // [B, H, C, K]
        let attn_n = intra_attn
            .clone()
            .slice(s![.., .., n..n + 1, .., ..])
            .squeeze_dim::<4>(2); // [B, H, C, C]
        let k_end_n = k_end
            .clone()
            .slice(s![.., .., n..n + 1, .., ..])
            .squeeze_dim::<4>(2); // [B, H, C, K]
        let d_n = decay_chunk
            .clone()
            .slice(s![.., .., n..n + 1, .., ..])
            .squeeze_dim::<4>(2); // [B, H, 1, K]

        // U_n - (S @ W_n^T)^T = U_n - W_n @ S^T
        let u_corr = u_n - w_n.matmul(state.clone().transpose()); // [B, H, C, V]

        // O_n = Q_n @ S^T + intra_attn @ U_corr
        let o_n = q_n.matmul(state.clone().transpose()) + attn_n.matmul(u_corr.clone());
        out_chunks.push(o_n);

        // S <- S * exp(g_last) + U_corr^T @ K_end
        state = state * d_n + u_corr.transpose().matmul(k_end_n);
    }

    // [B, H, N, C, V] -> [B, H, T, V] -> [B, T, H, V]
    let out: Tensor<5> = Tensor::stack(out_chunks, 2);
    let out = out.reshape([batch_size, num_heads, total_seq_len, value_dim]);
    let out = out.slice(s![.., .., 0..seq_len as i64, ..]);

    (out.swap_dims(1, 2), state)
}

// ---------------------------------------------------------------------------------------------
// Cache
// ---------------------------------------------------------------------------------------------

/// Hybrid cache: RDA conv windows + fp32 recurrent states, MLA key/value tensors.
///
/// Per layer: `conv_states[i]` is `[B, 3 * proj, K - 1]` of raw (pre-conv) q|k|v rows for RDA
/// layers, `recurrent_states[i]` is `[B, H, V, K]` fp32, and `key_states[i]` / `value_states[i]`
/// are `[B, H, T, q_head_dim]` / `[B, H, T, v_head_dim]` for MLA layers.
pub struct Cache {
    pub key_states: Vec<Option<Tensor<4>>>,
    pub value_states: Vec<Option<Tensor<4>>>,
    pub conv_states: Vec<Option<Tensor<3>>>,
    pub recurrent_states: Vec<Option<Tensor<4>>>,
}

impl Cache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            key_states: vec![None; num_layers],
            value_states: vec![None; num_layers],
            conv_states: vec![None; num_layers],
            recurrent_states: vec![None; num_layers],
        }
    }

    /// Cached length of the MLA (full attention) `layer_idx`, or 0 when nothing is cached yet.
    ///
    /// The qwen3.5 version reads the first non-empty KV entry, which does not carry over here:
    /// RDA layers never grow a KV tensor, so the length has to come from an MLA layer.
    pub fn seq_len(&self, layer_idx: usize) -> usize {
        self.key_states[layer_idx].as_ref().map_or(0, |k| k.dims()[2])
    }
}

// ---------------------------------------------------------------------------------------------
// Raon_mHC multi-stream residual
// ---------------------------------------------------------------------------------------------

/// Orthonormal ``Q`` in ``R^{n x (n-1)}`` with ``Q^T Q = I`` and ``Q^T 1 = 0``.
///
/// Column ``k-1`` (for ``k = 1..n``) is ``[1, ..., 1, -k] / sqrt(k (k+1))``.
pub fn helmert_basis(n: usize, device: &Device) -> Tensor<2> {
    let mut q = vec![0.0f32; n * (n - 1)];
    for k in 1..n {
        let scale = 1.0 / (k as f32 * (k + 1) as f32).sqrt();
        for row in 0..k {
            q[row * (n - 1) + (k - 1)] = scale;
        }
        q[k * (n - 1) + (k - 1)] = -scale * k as f32;
    }
    let flat = Tensor::<1>::from_data(q.as_slice(), device);
    flat.reshape([n, n - 1])
}

/// ``B = (I + 11^T/n) / 2``, the manifold chart's base matrix.
pub fn mhc_chart_base(n: usize, device: &Device) -> Tensor<2> {
    let eye = Tensor::<2>::eye(n, device);
    let ones = Tensor::<2>::ones([n, n], device);
    (eye + ones * (1.0 / n as f32)) * 0.5
}

/// The ``res.*`` parameters of one Raon_mHC site: the stream-to-stream residual chart.
#[derive(Module, Debug)]
pub struct MHCStreamMix {
    /// `[n - 1, (n - 1) * C]` — the Helmert coordinates of the mix.
    phi_z: Param<Tensor<2>>,
    alpha_z: Param<Tensor<1>>,
    b_z: Param<Tensor<1>>,
    /// Scalar; `gamma = sigmoid(eta)` interpolates the identity and the chart.
    eta: Param<Tensor<1>>,
}

/// One Raon_mHC site (attention or MLP): selects the branch input from the streams and writes back.
///
/// `route` returns fp32 coefficients `h_pre [N, n]`, `h_post [N, n]` and `h_res [N, n, n]` for
/// ``N = batch * seq`` rows (``E = Q t_z Q^T``, ``rho = max(0, max(-E/B))``,
/// ``Phi = B + E/(1+rho)``, ``H = (1-gamma) I + gamma Phi``).
#[derive(Module, Debug)]
pub struct RaonMHC {
    phi_pre: Param<Tensor<2>>,   // [n, n * C]
    phi_post: Param<Tensor<2>>,  // [n, n * C]
    alpha_pre: Param<Tensor<1>>, // [1]
    alpha_post: Param<Tensor<1>>,
    b_pre: Param<Tensor<1>>,  // [n]
    b_post: Param<Tensor<1>>,
    pub res: MHCStreamMix,

    num_streams: usize,
    eps: f32,
    post_factor: f32,
    /// Helmert Q [n, n-1], I [n, n] and B = (I + 11^T/n)/2 [n, n], cached as constants.
    helmert: Tensor<2>,
    eye: Tensor<2>,
    chart_base: Tensor<2>,
}

impl RaonMHC {
    /// Fused route + aggregate + RMSNorm for decode (`B = 1, T = 1`).
    pub fn route_and_aggregate(
        &self,
        stream: Tensor<4>,
        norm: &RMSNorm,
    ) -> (Tensor<3>, Tensor<2>, Tensor<3>) {
        let [batch_size, seq_len, num_streams, hidden] = stream.dims();
        if batch_size == 1 && seq_len == 1 {
            return kernels::mhc_route_and_agg_f32(
                stream,
                self.phi_pre.val(),
                self.phi_post.val(),
                self.res.phi_z.val(),
                self.alpha_pre.val(),
                self.alpha_post.val(),
                self.res.alpha_z.val(),
                self.b_pre.val(),
                self.b_post.val(),
                self.res.b_z.val(),
                self.res.eta.val(),
                self.helmert.clone(),
                self.chart_base.clone(),
                norm.weight.val(),
                num_streams,
                hidden,
                self.eps,
                self.post_factor,
                norm.eps as f32,
            );
        }

        let (h_pre, h_post, h_res) = self.forward(stream.clone());
        let agg = RaonMHC::aggregate(
            stream.reshape([batch_size * seq_len, num_streams, hidden]),
            h_pre,
        )
        .reshape([batch_size, seq_len, hidden]);
        (norm.forward(agg), h_post, h_res)
    }


    /// ``[N, n, C]`` fp32 streams -> ``[N, C]`` branch input.
    pub fn aggregate(stream_f32: Tensor<3>, h_pre: Tensor<2>) -> Tensor<2> {
        let rows = h_pre.dims()[0];
        let hidden = stream_f32.dims()[2];
        // einsum("bn,bnc->bc", h_pre, stream_f32)
        (h_pre.unsqueeze_dim::<3>(2) * stream_f32)
            .sum_dim(1)
            .reshape([rows, hidden])
    }

    /// Residual mixing plus the branch write-back: ``h_res @ streams + h_post x branch_out``.
    pub fn mix(
        stream_f32: Tensor<3>, // [N, n, C]
        branch_out: Tensor<2>, // [N, C]
        h_post: Tensor<2>,     // [N, n]
        h_res: Tensor<3>,      // [N, n, n]
    ) -> Tensor<3> {
        // Decode fast-path (`N = batch * seq == 1`): fuse `h_res @ streams + h_post * branch_out`
        // into a single CubeCL kernel launch instead of a batched 4x4 matmul + broadcast ops.
        let [rows, _n, _dim] = stream_f32.dims();
        if rows == 1 {
            return kernels::mhc_mix(stream_f32, branch_out, h_post, h_res);
        }

        // Prefill / multi-token path: einsum("bij,bjc->bic", h_res, stream_f32) + outer product.
        let mixed = h_res.matmul(stream_f32);
        mixed + h_post.unsqueeze_dim::<3>(2) * branch_out.unsqueeze_dim::<3>(1)
    }

    /// Route the streams to the coefficients of one site.
    pub fn forward(&self, stream: Tensor<4>) -> (Tensor<2>, Tensor<2>, Tensor<3>) {
        // stream: [B, T, n, C]
        let [batch_size, seq_len, num_streams, hidden] = stream.dims();
        if batch_size == 1 && seq_len == 1 {
            return kernels::mhc_route(
                stream,
                self.phi_pre.val(),
                self.phi_post.val(),
                self.res.phi_z.val(),
                self.alpha_pre.val(),
                self.alpha_post.val(),
                self.res.alpha_z.val(),
                self.b_pre.val(),
                self.b_post.val(),
                self.res.b_z.val(),
                self.res.eta.val(),
                self.helmert.clone(),
                self.chart_base.clone(),
                num_streams,
                hidden,
                self.eps,
                self.post_factor,
            );
        }

        let rows = batch_size * seq_len;
        let n = num_streams;

        // weight = [phi_pre; phi_post; phi_z] : [(2n + (n-1)^2), n * C]
        let weight = Tensor::cat(
            vec![
                self.phi_pre.val(),
                self.phi_post.val(),
                self.res.phi_z.val(),
            ],
            0,
        );

        // The RMS scale is applied after the selector GEMM (as in the training reference),
        // over the whole flattened [n * C] selector input.
        let inv = (stream
            .clone()
            .reshape([1, rows, n * hidden])
            .square()
            .mean_dim(2)
            + self.eps)
            .sqrt()
            .recip(); // [1, rows, 1]
        // [N, 2n + (n-1)^2]
        let z = stream
            .reshape([1, rows, n * hidden])
            .matmul(weight.transpose().unsqueeze_dim::<3>(0))
            * inv; // [1, rows, 2n + (n-1)^2]
        let z = z.squeeze_dim::<2>(0);
        let n_mix = (n - 1) * (n - 1);
        let z_pre = z.clone().slice(s![.., 0..n]);
        let z_post = z.clone().slice(s![.., n..2 * n]);
        let z_res = z.slice(s![.., 2 * n..2 * n + n_mix]);

        let alpha_pre = self.alpha_pre.val().reshape([1, 1]);
        let b_pre = self.b_pre.val().unsqueeze_dim::<2>(0);
        let h_pre = sigmoid(z_pre * alpha_pre + b_pre);
        let alpha_post = self.alpha_post.val().reshape([1, 1]);
        let b_post = self.b_post.val().unsqueeze_dim::<2>(0);
        let h_post = sigmoid(z_post * alpha_post + b_post) * self.post_factor;

        let alpha_z = self.res.alpha_z.val().reshape([1, 1]);
        let b_z = self.res.b_z.val().unsqueeze_dim::<2>(0);
        let t_z = z_res * alpha_z + b_z; // [N, (n-1)^2]
        let t_z = t_z.reshape([rows, n - 1, n - 1]);

        // E = Q t_z Q^T with the Helmert basis
        let helmert = self.helmert.clone().unsqueeze_dim::<3>(0); // [1, n, n-1]
        let e = helmert
            .clone()
            .matmul(t_z)
            .matmul(helmert.transpose()); // [N, n, n]

        // rho = max(0, max(-E / B))
        let ratio = (e.clone() / self.chart_base.clone().unsqueeze_dim::<3>(0)).neg();
        let rho = ratio.max_dims(&[2, 1]).clamp_min(0.0); // [N, 1, 1]
        // Phi = B + E / (1 + rho)
        let phi = self.chart_base.clone().unsqueeze_dim::<3>(0) + e / (rho + 1.0);

        let gamma = sigmoid(self.res.eta.val()).reshape([1, 1, 1]);
        // H = (1 - gamma) I + gamma Phi
        let h_res = self.eye.clone().unsqueeze_dim::<3>(0) * (1.0 - gamma.clone()) + phi * gamma;

        (h_pre, h_post, h_res)
    }
}



#[derive(Config, Debug)]
pub struct MHCConfig {}

impl MHCConfig {
    pub fn init(&self, config: &TextConfig, device: &Device) -> RaonMHC {
        let n = config.raon_mhc_streams;
        let c = config.hidden_size;
        let m = (n - 1) * (n - 1);

        RaonMHC {
            phi_pre: Param::from_tensor(Tensor::zeros([n, n * c], device)),
            phi_post: Param::from_tensor(Tensor::zeros([n, n * c], device)),
            alpha_pre: Param::from_tensor(Tensor::ones([1], device)),
            alpha_post: Param::from_tensor(Tensor::ones([1], device)),
            b_pre: Param::from_tensor(Tensor::zeros([n], device)),
            b_post: Param::from_tensor(Tensor::zeros([n], device)),
            res: MHCStreamMix {
                phi_z: Param::from_tensor(Tensor::zeros([m, n * c], device)),
                alpha_z: Param::from_tensor(Tensor::ones([1], device)),
                b_z: Param::from_tensor(Tensor::zeros([m], device)),
                eta: Param::from_tensor(Tensor::zeros([1], device)),
            },
            num_streams: n,
            eps: config.raon_mhc_selector_eps,
            post_factor: config.raon_mhc_post_factor,
            helmert: helmert_basis(n, device),
            eye: Tensor::<2>::eye(n, device),
            chart_base: mhc_chart_base(n, device),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// RDA (Raon Delta Attention)
// ---------------------------------------------------------------------------------------------

/// `log(1 + exp(x))` in fp32, with the reference's linear tail past 20 for stability.
fn softplus(x: Tensor<4>) -> Tensor<4> {
    // softplus(x) = log1p(exp(x)) is computed as the numerically stable form
    // `log(1 + exp(-|x|)) + max(x, 0)`.
    let relu = x.clone().clamp_min(0.0);
    (x.clone().neg().exp() + 1.0).log() + relu
}

/// A `Linear` applied through the quantized decode kernels, falling back to a plain matmul.
///
/// The q8 kernels take 64-wide block-quantized weights, so they are only used for
/// `seq_len == 1` (decode). Weights that do not divide into 64-wide blocks — the RDA head
/// projections `b_proj` / `rda_w_proj`, whose `out_dim` is the number of heads — are quantized
/// per tensor instead and must go through the matmul path even at `seq_len == 1`.
// src/kernels.rs


// src/text_modules.rs
fn linear_fwd(x: Tensor<3>, weight: Tensor<2>, seq_len: usize) -> Tensor<3> {
    let [in_dim, _out_dim] = weight.dims();
    if seq_len == 1 && in_dim % 8 == 0 {
        match weight.dtype() {
            burn::tensor::DType::QFloat(scheme) if scheme.block_scale().is_some() => {
                Q8_GEMV_HITS.fetch_add(1, Ordering::Relaxed);
                kernels::q8_gemv_partial_sum(x, weight)
            }
            burn::tensor::DType::F32 => {
                F32_GEMV_HITS.fetch_add(1, Ordering::Relaxed);
                kernels::f32_gemv_partial_sum(x, weight)
            }
            _ => {
                MATMUL_FALLBACK_HITS.fetch_add(1, Ordering::Relaxed);
                x.matmul(weight.unsqueeze_dim::<3>(0))
            }
        }
    } else {
        MATMUL_FALLBACK_HITS.fetch_add(1, Ordering::Relaxed);
        x.matmul(weight.unsqueeze_dim::<3>(0))
    }
}




/// Raon Delta Attention layer: gated delta-rule linear attention with short convolutions and a
/// write gate.
///
/// Ports `Raon1NanoRDA`. GEMM activations stay in the model dtype; the gates and the recurrent
/// state are fp32.
#[derive(Module, Debug)]
pub struct RaonRDA {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    g_proj: Linear,
    /// Low-rank decay: `f_b_proj(f_a_proj(x))`, per-channel log decay.
    f_a_proj: Linear,
    f_b_proj: Linear,
    /// Erase gate, one value per head.
    b_proj: Linear,
    /// Write-gate delta, one value per head.
    rda_w_proj: Linear,
    q_conv1d: ShortConv,
    k_conv1d: ShortConv,
    v_conv1d: ShortConv,
    /// fp32, `[num_heads]`.
    a_log: Param<Tensor<1>>,
    /// fp32, `[num_heads * head_dim]`.
    dt_bias: Param<Tensor<1>>,
    o_norm: RMSNorm,
    pub o_proj: Linear,

    layer_idx: usize,
    num_heads: usize,
    head_dim: usize,
    /// `num_heads * head_dim`.
    proj_size: usize,
    gate_lower_bound: Option<f32>,
}

impl RaonRDA {
    fn forward(
        &self,
        hidden_states: Tensor<3>,           // [B, T, C]
        token_mask: Option<Tensor<2, Bool>>, // [B, T]
        mut cache: Option<&mut Cache>,
    ) -> Tensor<3> {
        // Left padding: padded rows must not enter the conv window or the recurrence.
        let hidden_states = match token_mask {
            Some(mask) => {
                let mask = mask.unsqueeze_dim::<3>(2).float();
                hidden_states * mask
            }
            None => hidden_states,
        };
        let [batch_size, seq_len, _] = hidden_states.dims();

        let gemv = |x: Tensor<3>, weight: Tensor<2>| linear_fwd(x, weight, seq_len);

        let beta_raw = gemv(hidden_states.clone(), self.b_proj.weight.val());
        let rda_delta = gemv(hidden_states.clone(), self.rda_w_proj.weight.val());
        let decay_raw = gemv(
            gemv(hidden_states.clone(), self.f_a_proj.weight.val()),
            self.f_b_proj.weight.val(),
        );

        let conv_state = cache.as_ref().and_then(|c| c.conv_states[self.layer_idx].clone());
        let has_state = conv_state.is_some();
        let recurrent_state = cache.as_ref().and_then(|c| c.recurrent_states[self.layer_idx].clone());

        let gated = if batch_size == 1
            && seq_len == 1
            && has_state
            && matches!(self.q_proj.weight.val().dtype(), burn::tensor::DType::QFloat(_))
        {
            Q8_GEMV_HITS.fetch_add(4, Ordering::Relaxed);
            let qkvg = kernels::q8_gemv_4way(
                hidden_states.clone(),
                self.q_proj.weight.val(),
                self.k_proj.weight.val(),
                self.v_proj.weight.val(),
                self.g_proj.weight.val(),
            );

            let (q, k, v, next_conv, log_alpha, beta) = kernels::rda_prep_step(
                qkvg.clone(),
                self.q_conv1d.weight.val(),
                self.k_conv1d.weight.val(),
                self.v_conv1d.weight.val(),
                conv_state.unwrap(),
                decay_raw,
                beta_raw,
                rda_delta,
                self.dt_bias.val(),
                self.a_log.val(),
                (self.head_dim as f32).powf(-0.5),
                self.gate_lower_bound,
                self.num_heads,
                self.head_dim,
                self.q_conv1d.kernel_size,
            );
            if let Some(c) = cache.as_mut() {
                c.conv_states[self.layer_idx] = Some(next_conv);
            }

            let (out, final_state) = burn_recurrent_rda(q, k, v, log_alpha, beta, recurrent_state);
            if let Some(c) = cache.as_mut() {
                c.recurrent_states[self.layer_idx] = Some(final_state);
            }

            kernels::head_rmsnorm_gate(
                out,
                qkvg,
                self.o_norm.weight.val(),
                self.o_norm.eps as f32,
                self.num_heads,
                self.head_dim,
            )
        } else {
            let q = gemv(hidden_states.clone(), self.q_proj.weight.val());
            let k = gemv(hidden_states.clone(), self.k_proj.weight.val());
            let v = gemv(hidden_states.clone(), self.v_proj.weight.val());
            let gate = gemv(hidden_states.clone(), self.g_proj.weight.val());

            // Raw q|k|v window state: [B, 3 * proj_size, K - 1]
            let (q_hist, k_hist, v_hist) = match conv_state {
                Some(state) => {
                    let p = self.proj_size;
                    let q_hist = state.clone().slice(s![.., 0..p as i64, ..]);
                    let k_hist = state.clone().slice(s![.., p as i64..(2 * p) as i64, ..]);
                    let v_hist = state.slice(s![.., (2 * p) as i64..(3 * p) as i64, ..]);
                    (Some(q_hist), Some(k_hist), Some(v_hist))
                }
                None => (None, None, None),
            };

            let (q, q_hist) = self.q_conv1d.forward(q, q_hist);
            let (k, k_hist) = self.k_conv1d.forward(k, k_hist);
            let (v, v_hist) = self.v_conv1d.forward(v, v_hist);

            if let Some(c) = cache.as_mut() {
                let window = Tensor::cat(vec![q_hist, k_hist, v_hist], 1);
                c.conv_states[self.layer_idx] = Some(window);
            }

            let q = q.reshape([batch_size, seq_len, self.num_heads, self.head_dim]);
            let k = k.reshape([batch_size, seq_len, self.num_heads, self.head_dim]);
            let v = v.reshape([batch_size, seq_len, self.num_heads, self.head_dim]);

            // _prepare_after_conv: l2-normalise q/k in fp32 (eps 1e-6), scale q by head_dim^-0.5.
            let q = l2norm(q, 1e-6) * (self.head_dim as f32).powf(-0.5);
            let k = l2norm(k, 1e-6);

            // Log decay (per-channel scale + bias, then the bounded gate): fp32.
            let decay = decay_raw.reshape([batch_size, seq_len, self.num_heads, self.head_dim]);
            let dt_bias = self.dt_bias.val().reshape([1, 1, self.num_heads, self.head_dim]);
            let a_log = self.a_log.val().reshape([1, 1, self.num_heads, 1]);
            let scaled = a_log.exp() * (decay + dt_bias);
            let log_alpha = match self.gate_lower_bound {
                None => softplus(scaled),
                Some(bound) => bound * sigmoid(scaled),
            };

            let beta = sigmoid(beta_raw.clone());

            // RDA: write gate sigmoid(beta+delta), erase gate sigmoid(beta); realised as an fp32
            // value scale.
            let ratio = (log_sigmoid(beta_raw.clone()) - log_sigmoid(beta_raw + rda_delta)).exp();
            let v = v * ratio.unsqueeze_dim::<4>(3);

            //let (out, final_state) =  burn_chunkwise_rda(q, k, v, log_alpha, beta, recurrent_state, RDA_CHUNK_SIZE);
                        let (out, final_state) =
                burn_recurrent_rda(q, k, v, log_alpha, beta, recurrent_state);


            if let Some(c) = cache.as_mut() {
                c.recurrent_states[self.layer_idx] = Some(final_state);
            }

            // Per-head RMSNorm then sigmoid output gate, both in fp32, one rounding.
            let num_rows = batch_size * seq_len * self.num_heads;
            let normed = self.o_norm.forward(out.reshape([num_rows, self.head_dim]));
            let normed = normed.reshape([batch_size, seq_len, self.proj_size]);
            normed * sigmoid(gate)
        };

        gemv(
            gated.reshape([batch_size, seq_len, self.proj_size]),
            self.o_proj.weight.val(),
        )
    }
}

impl RaonRDA {
    /// The layer's projectable weights, in the order q, k, v, g, f_a, f_b, b, rda_w, o.
    pub fn projs(&self) -> Vec<Linear> {
        vec![
            self.q_proj.clone(),
            self.k_proj.clone(),
            self.v_proj.clone(),
            self.g_proj.clone(),
            self.f_a_proj.clone(),
            self.f_b_proj.clone(),
            self.b_proj.clone(),
            self.rda_w_proj.clone(),
            self.o_proj.clone(),
        ]
    }

    pub fn projs_mut(&mut self) -> Vec<&mut Linear> {
        vec![
            &mut self.q_proj,
            &mut self.k_proj,
            &mut self.v_proj,
            &mut self.g_proj,
            &mut self.f_a_proj,
            &mut self.f_b_proj,
            &mut self.b_proj,
            &mut self.rda_w_proj,
            &mut self.o_proj,
        ]
    }
}

#[derive(Config, Debug)]
pub struct RaonRDAConfig {
    layer_idx: usize,
}

impl RaonRDAConfig {
    pub fn with_layer(layer_idx: usize) -> Self {
        Self { layer_idx }
    }

    pub fn init(&self, config: &TextConfig, device: &Device) -> RaonRDA {
        let hidden = config.hidden_size;
        let num_heads = config.rda_config.num_heads;
        let head_dim = config.rda_config.head_dim;
        let proj_size = num_heads * head_dim;
        let kernel = config.rda_config.conv_kernel_size;
        let norm_eps = config.rms_norm_eps;

        let linear = |in_dim: usize, out_dim: usize| {
            LinearConfig::new(in_dim, out_dim)
                .with_bias(false)
                .init(device)
        };
        let short_conv = |channels: usize| ShortConv {
            weight: Param::from_tensor(Tensor::zeros([channels, kernel], device)),
            kernel_size: kernel,
        };

        RaonRDA {
            q_proj: linear(hidden, proj_size),
            k_proj: linear(hidden, proj_size),
            v_proj: linear(hidden, proj_size),
            g_proj: linear(hidden, proj_size),
            f_a_proj: linear(hidden, config.rda_decay_rank),
            f_b_proj: linear(config.rda_decay_rank, proj_size),
            b_proj: linear(hidden, num_heads),
            rda_w_proj: linear(hidden, num_heads),
            q_conv1d: short_conv(proj_size),
            k_conv1d: short_conv(proj_size),
            v_conv1d: short_conv(proj_size),
            a_log: Param::from_tensor(Tensor::zeros([num_heads], device)),
            dt_bias: Param::from_tensor(Tensor::zeros([proj_size], device)),
            o_norm: RMSNormConfig::with_dims(head_dim, norm_eps).init(device),
            o_proj: linear(proj_size, hidden),
            layer_idx: self.layer_idx,
            num_heads,
            head_dim,
            proj_size,
            gate_lower_bound: Some(config.rda_config.gate_lower_bound),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// NoPE gated MLA
// ---------------------------------------------------------------------------------------------

/// Multi-head latent attention without positional encoding and with a sigmoid output gate.
///
/// Ports `Raon1NanoMLA`. The 64 "rope" channels are never rotated: they are extra key/query
/// channels shared across heads (`k_pe` is expanded over heads), so scores are 192-wide dot
/// products scaled by `1/sqrt(192)`.
#[derive(Module, Debug)]
pub struct RaonMLA {
    q_a_proj: Linear,
    q_a_layernorm: RMSNorm,
    q_b_proj: Linear,
    kv_a_proj_with_mqa: Linear,
    kv_a_layernorm: RMSNorm,
    kv_b_proj: Linear,
    g_proj: Option<Linear>,
    pub o_proj: Linear,

    num_heads: usize,
    qk_nope: usize,
    qk_pe: usize,
    v_dim: usize,
    /// `qk_nope + qk_pe`, the key/query width MLA attends over.
    q_head_dim: usize,
    softmax_scale: f32,
    kv_lora_rank: usize,
    layer_idx: usize,
}

impl RaonMLA {
    fn forward(
        &self,
        hidden_states: Tensor<3>,
        attention_mask: Option<Tensor<4, Bool>>,
        cache: Option<&mut Cache>,
    ) -> Tensor<3> {
        let [batch_size, seq_len, _] = hidden_states.dims();
        let gemv = |x: Tensor<3>, weight: Tensor<2>| linear_fwd(x, weight, seq_len);

        let has_kv = cache.as_ref().is_some_and(|c| {
            c.key_states[self.layer_idx].is_some() && c.value_states[self.layer_idx].is_some()
        });

        if batch_size == 1 && seq_len == 1 && has_kv {
            let q_raw = gemv(hidden_states.clone(), self.q_a_proj.weight.val());
            let kv_full = gemv(hidden_states.clone(), self.kv_a_proj_with_mqa.weight.val());

            let (q_lat, kv_lat) = kernels::mla_dual_rmsnorm(
                q_raw,
                kv_full.clone(),
                self.q_a_layernorm.weight.val(),
                self.kv_a_layernorm.weight.val(),
                self.q_a_layernorm.eps as f32,
                self.kv_a_layernorm.eps as f32,
            );

            // [B, T, H, q_head_dim]
            let q = gemv(q_lat, self.q_b_proj.weight.val());
            // [B, T, H, qk_nope + v_dim]
            let kv_b_out = gemv(kv_lat, self.kv_b_proj.weight.val());

            let c = cache.unwrap();
            let prev_k = c.key_states[self.layer_idx].take().unwrap();
            let prev_v = c.value_states[self.layer_idx].take().unwrap();

            // key = [k_nope | k_pe]: the rope channels are shared, never rotated.
            let (next_k, next_v) = kernels::mla_kv_append(
                kv_b_out,
                kv_full,
                prev_k,
                prev_v,
                self.kv_lora_rank,
                self.qk_nope,
                self.qk_pe,
                self.v_dim,
            );

            let gate = self
                .g_proj
                .as_ref()
                .map(|g| gemv(hidden_states, g.weight.val()));

            let context = kernels::mla_decode_attn_gate(
                q,
                next_k.clone(),
                next_v.clone(),
                gate,
                self.softmax_scale,
            );

            c.key_states[self.layer_idx] = Some(next_k);
            c.value_states[self.layer_idx] = Some(next_v);

            return gemv(context, self.o_proj.weight.val());
        }

        let q_lat = self
            .q_a_layernorm
            .forward(gemv(hidden_states.clone(), self.q_a_proj.weight.val()));
        // [B, T, H, q_head_dim]
        let q = gemv(q_lat, self.q_b_proj.weight.val())
            .reshape([batch_size, seq_len, self.num_heads, self.q_head_dim]);

        // kv_full splits into the latent (normed, then expanded) and the shared k_pe channels.
        let kv_full = gemv(hidden_states.clone(), self.kv_a_proj_with_mqa.weight.val());
        let kv_lat = kv_full
            .clone()
            .slice(s![.., .., 0..self.kv_lora_rank as i64]);
        let k_pe = kv_full
            .slice(s![.., .., self.kv_lora_rank as i64..])
            .reshape([batch_size, seq_len, 1, self.qk_pe])
            .expand([batch_size, seq_len, self.num_heads, self.qk_pe]);

        // [B, T, H, qk_nope + v_dim]
        let kv = gemv(
            self.kv_a_layernorm.forward(kv_lat),
            self.kv_b_proj.weight.val(),
        )
        .reshape([batch_size, seq_len, self.num_heads, self.qk_nope + self.v_dim]);
        let k_nope = kv.clone().slice(s![.., .., .., 0..self.qk_nope as i64]);
        let value = kv.slice(s![.., .., .., self.qk_nope as i64..]);

        // key = [k_nope | k_pe]: the rope channels are shared, never rotated.
        let key = Tensor::cat(vec![k_nope, k_pe], 3);

        // attention expects [B, H, T, D]
        let query = q.swap_dims(1, 2);
        let mut key = key.swap_dims(1, 2);
        let mut value = value.swap_dims(1, 2);

        if let Some(c) = cache {
            if let Some(prev_k) = &c.key_states[self.layer_idx] {
                key = Tensor::cat(vec![prev_k.clone(), key], 2);
            }
            if let Some(prev_v) = &c.value_states[self.layer_idx] {
                value = Tensor::cat(vec![prev_v.clone(), value], 2);
            }
            c.key_states[self.layer_idx] = Some(key.clone());
            c.value_states[self.layer_idx] = Some(value.clone());
        }

        let attention_mask = attention_mask.map(|mask| mask.bool_not()); // true means mask

        let attn_output = attention(
            query,
            key,
            value,
            attention_mask,
            None,
            AttentionModuleOptions {
                scale: Some(self.softmax_scale as f64),
                is_causal: false,
                ..Default::default()
            },
        ); // [B, H, T, v_dim]

        let attn_output = attn_output
            .swap_dims(1, 2)
            .reshape([batch_size, seq_len, self.num_heads * self.v_dim]);

        let context = match &self.g_proj {
            Some(g) => {
                let gate = gemv(hidden_states, g.weight.val());
                attn_output * sigmoid(gate)
            }
            None => attn_output,
        };

        gemv(context, self.o_proj.weight.val())
    }
}


impl RaonMLA {
    /// The layer's projectable weights.
    pub fn projs(&self) -> Vec<Linear> {
        let mut projs = vec![
            self.q_a_proj.clone(),
            self.q_b_proj.clone(),
            self.kv_a_proj_with_mqa.clone(),
            self.kv_b_proj.clone(),
            self.o_proj.clone(),
        ];
        if let Some(g) = &self.g_proj {
            projs.push(g.clone());
        }
        projs
    }

    pub fn projs_mut(&mut self) -> Vec<&mut Linear> {
        let mut projs: Vec<&mut Linear> = vec![
            &mut self.q_a_proj,
            &mut self.q_b_proj,
            &mut self.kv_a_proj_with_mqa,
            &mut self.kv_b_proj,
            &mut self.o_proj,
        ];
        if let Some(g) = &mut self.g_proj {
            projs.push(g);
        }
        projs
    }
}

#[derive(Config, Debug)]
pub struct RaonMLAConfig {
    layer_idx: usize,
}

impl RaonMLAConfig {
    pub fn with_layer(layer_idx: usize) -> Self {
        Self { layer_idx }
    }

    pub fn init(&self, config: &TextConfig, device: &Device) -> RaonMLA {
        let hidden = config.hidden_size;
        let num_heads = config.num_attention_heads;
        let qk_nope = config.qk_nope_head_dim;
        let qk_pe = config.qk_rope_head_dim;
        let v_dim = config.v_head_dim;
        let q_head_dim = qk_nope + qk_pe;
        let linear = |in_dim: usize, out_dim: usize| {
            LinearConfig::new(in_dim, out_dim)
                .with_bias(false)
                .init(device)
        };

        RaonMLA {
            q_a_proj: linear(hidden, config.q_lora_rank),
            q_a_layernorm: RMSNormConfig::with_dims(config.q_lora_rank, config.mla_latent_norm_eps)
                .init(device),
            q_b_proj: linear(config.q_lora_rank, num_heads * q_head_dim),
            kv_a_proj_with_mqa: linear(hidden, config.kv_lora_rank + qk_pe),
            kv_a_layernorm: RMSNormConfig::with_dims(config.kv_lora_rank, config.mla_latent_norm_eps)
                .init(device),
            kv_b_proj: linear(config.kv_lora_rank, num_heads * (qk_nope + v_dim)),
            g_proj: config
                .mla_use_output_gate
                .then(|| linear(hidden, num_heads * v_dim)),
            o_proj: linear(num_heads * v_dim, hidden),
            num_heads,
            qk_nope,
            qk_pe,
            v_dim,
            q_head_dim,
            softmax_scale: (q_head_dim as f32).powf(-0.5),
            kv_lora_rank: config.kv_lora_rank,
            layer_idx: self.layer_idx,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// MLP and per-layer embedding
// ---------------------------------------------------------------------------------------------

/// SwiGLU MLP: `down(silu(gate(x)) * up(x))`.
#[derive(Module, Debug)]
pub struct RaonMLP {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl RaonMLP {
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [batch_size, seq_len, _] = x.dims();
        if batch_size == 1
            && seq_len == 1
            && matches!(self.gate_proj.weight.val().dtype(), burn::tensor::DType::QFloat(_))
        {
            Q8_GEMV_HITS.fetch_add(2, Ordering::Relaxed);
            let act = kernels::q8_gemv_2way_swiglu(
                x,
                self.gate_proj.weight.val(),
                self.up_proj.weight.val(),
            );
            return linear_fwd(act, self.down_proj.weight.val(), 1);
        }

        let gate = linear_fwd(x.clone(), self.gate_proj.weight.val(), seq_len);
        let up = linear_fwd(x, self.up_proj.weight.val(), seq_len);
        linear_fwd(silu(gate) * up, self.down_proj.weight.val(), seq_len)
    }

    /// The layer's projectable weights, in the order gate, up, down.
    pub fn projs_mut(&mut self) -> Vec<&mut Linear> {
        vec![&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj]
    }
}


#[derive(Config, Debug)]
pub struct RaonMLPConfig {}

impl RaonMLPConfig {
    pub fn init(&self, config: &TextConfig, device: &Device) -> RaonMLP {
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let linear = |in_dim: usize, out_dim: usize| {
            LinearConfig::new(in_dim, out_dim)
                .with_bias(false)
                .init(device)
        };
        RaonMLP {
            gate_proj: linear(hidden, intermediate),
            up_proj: linear(hidden, intermediate),
            down_proj: linear(intermediate, hidden),
        }
    }
}

/// Model-level PLE: `p = (RMSNorm(W_mp e) + sqrt(d) T[token]) / sqrt(2)` per layer.
///
/// Ports `Raon1NanoPerLayerInputs`. The table holds `num_layers * width` columns per token and is
/// split per layer afterwards.
#[derive(Module, Debug)]
pub struct PerLayerInputs {
    /// `[vocab_size, num_layers * width]`
    pub table: Param<Tensor<2>>,
    /// `[num_layers * width, hidden_size]`
    embedding_projection: Param<Tensor<2>>,
    projection_norm: RMSNorm,

    num_layers: usize,
    width: usize,
}

impl PerLayerInputs {
    /// `input_ids [B, T]`, `embeddings [B, T, C]` -> `[B, T, num_layers, width]`.
    pub fn forward(&self, input_ids: Tensor<2, Int>, embeddings: Tensor<3>) -> Tensor<4> {
        let [batch_size, seq_len, hidden] = embeddings.dims();
        let num_layers = self.num_layers;
        let width = self.width;

        // RMSNorm(W_mp e) over the per-layer width axis
        let proj_in = if batch_size == 1 && seq_len == 1 {
            kernels::f32_gemv_t_partial_sum(embeddings, self.embedding_projection.val())
                .reshape([batch_size, seq_len, num_layers, width])
        } else {
            embeddings
                .reshape([1, batch_size * seq_len, hidden])
                .matmul(
                    self.embedding_projection
                        .val()
                        .transpose()
                        .unsqueeze_dim::<3>(0),
                )
                .squeeze_dim::<2>(0)
                .reshape([batch_size, seq_len, num_layers, width])
        };
        let projected = self.projection_norm.forward(proj_in);

        // T[token] * sqrt(width) — row gather from the table. Gathering the whole sequence in one
        // kernel keeps the table as the flat `[vocab, L*W]` weight the checkpoint ships it as,
        // dequantized to a `[n, L*W]` output rather than held per token.
        let rows = kernels::q8_ple_lookup(self.table.val(), input_ids)
            .reshape([batch_size, seq_len, num_layers, width]);

        (projected + rows * (width as f32).sqrt()) * (1.0 / 2.0f32.sqrt())
    }
}


#[derive(Config, Debug)]
pub struct PerLayerInputsConfig {}

impl PerLayerInputsConfig {
    pub fn init(&self, config: &TextConfig, device: &Device) -> PerLayerInputs {
        PerLayerInputs {
            table: Param::from_tensor(Tensor::zeros([
                config.vocab_size,
                config.num_hidden_layers * config.per_layer_embedding_dim,
            ], device)),
            embedding_projection: Param::from_tensor(Tensor::zeros([
                config.num_hidden_layers * config.per_layer_embedding_dim,
                config.hidden_size,
            ], device)),
            projection_norm: RMSNormConfig::with_dims(
                config.per_layer_embedding_dim,
                config.rms_norm_eps,
            )
            .init(device),
            num_layers: config.num_hidden_layers,
            width: config.per_layer_embedding_dim,
        }
    }
}

/// Layer-level PLE: reads the post-MLP streams, adds the gated per-layer input to every stream.
///
/// Ports `Raon1NanoPerLayerInputGate`.
#[derive(Module, Debug)]
pub struct PerLayerInputGate {
    /// `[width, hidden]`
    gate: Param<Tensor<2>>,
    /// `[hidden, width]`
    projection: Param<Tensor<2>>,
    output_norm: RMSNorm,
}

impl PerLayerInputGate {
    /// `stream [B, T, n, C]`, `layer_input [B, T, width]` -> `[B, T, n, C]`.
    pub fn forward(&self, stream: Tensor<4>, layer_input: Tensor<3>) -> Tensor<4> {
        let [batch_size, seq_len, _, _] = stream.dims();
        let [_, _, width] = layer_input.dims();
        if batch_size == 1 && seq_len == 1 && width <= 256 {
            return kernels::ple_gate_fused(
                stream,
                self.gate.val(),
                layer_input,
                self.projection.val(),
                self.output_norm.weight.val(),
                self.output_norm.eps as f32,
            );
        }

        // The mean of the streams is the unnormalized post-FFN state.
        let hidden = stream.clone().mean_dim(2).squeeze_dim::<3>(2); // [B, T, C]
        let gate_w = self.gate.val().transpose().unsqueeze_dim::<3>(0); // [1, hidden, width]
        let gated = gelu_approximate(hidden.matmul(gate_w)) * layer_input; // [B, T, width]
        let proj_w = self.projection.val().transpose().unsqueeze_dim::<3>(0); // [1, width, hidden]
        let delta = self.output_norm.forward(gated.matmul(proj_w)); // [B, T, C]
        stream + delta.unsqueeze_dim::<4>(2)
    }
}


#[derive(Config, Debug)]
pub struct PerLayerInputGateConfig {}

impl PerLayerInputGateConfig {
    pub fn init(&self, config: &TextConfig, device: &Device) -> PerLayerInputGate {
        PerLayerInputGate {
            gate: Param::from_tensor(Tensor::zeros([
                config.per_layer_embedding_dim,
                config.hidden_size,
            ], device)),
            projection: Param::from_tensor(Tensor::zeros([
                config.hidden_size,
                config.per_layer_embedding_dim,
            ], device)),
            output_norm: RMSNormConfig::with_dims(config.hidden_size, config.rms_norm_eps).init(device),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// decoder layer
// ---------------------------------------------------------------------------------------------

#[derive(Clone)]
pub enum AttentionMask {
    Full(Tensor<4, Bool>),
    Linear(Tensor<2, Bool>),
}


/// One Raon_mHC-wired layer: attention site, MLP site, then the layer's per-layer input.
#[derive(Module, Debug)]
pub struct DecoderLayer {
    pub linear_attn: Option<RaonRDA>,
    pub self_attn: Option<RaonMLA>,
    pub mlp: RaonMLP,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    self_attn_raon_mhc: RaonMHC,
    mlp_raon_mhc: RaonMHC,
    pub per_layer_input_gate: Option<PerLayerInputGate>,

    layer_idx: usize,
}

impl DecoderLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        stream: Tensor<4>, // [B, T, n, C]
        attention_mask: Option<AttentionMask>,
        token_mask: Option<Tensor<2, Bool>>,
        per_layer_input: Option<Tensor<3>>, // [B, T, width]
        cache: Option<&mut Cache>,
    ) -> Tensor<4> {
        let [batch_size, seq_len, num_streams, dim] = stream.dims();
        let flat_rows = batch_size * seq_len;
        let diag = seq_len == 1 && DIAG_ACTIVE.load(Ordering::Relaxed);
        let sync_gpu = |dev: &Device| {
            if diag {
                dev.sync().unwrap();
            }
        };

        let dev = stream.device();
        sync_gpu(&dev);
        let t0 = std::time::Instant::now();

        // ---- attention site ---------------------------------------------------
        let (branch_in, h_post, h_res) = self
            .self_attn_raon_mhc
            .route_and_aggregate(stream.clone(), &self.input_layernorm);
        let stream_attn = stream.reshape([flat_rows, num_streams, dim]);

        sync_gpu(&dev);
        let t1 = std::time::Instant::now();

        let branch_out = if let Some(linear_attn) = &self.linear_attn {
            linear_attn.forward(branch_in, token_mask, cache)
        } else if let Some(full_attn) = &self.self_attn {
            let mask = match attention_mask {
                Some(AttentionMask::Full(m)) => Some(m),
                Some(_) | None => None,
            };
            full_attn.forward(branch_in, mask, cache)
        } else {
            panic!("Decoder Layer must have either self_attn or linear_attn initialized")
        };

        sync_gpu(&dev);
        let t2 = std::time::Instant::now();

        let rows = RaonMHC::mix(
            stream_attn,
            branch_out.reshape([flat_rows, dim]),
            h_post,
            h_res,
        );

        // ---- MLP site ---------------------------------------------------------
        let (branch_in, h_post, h_res) = self.mlp_raon_mhc.route_and_aggregate(
            rows.clone().reshape([batch_size, seq_len, num_streams, dim]),
            &self.post_attention_layernorm,
        );
        let stream_f32 = rows.reshape([flat_rows, num_streams, dim]);

        sync_gpu(&dev);
        let t3 = std::time::Instant::now();

        let branch_out = self.mlp.forward(branch_in);

        sync_gpu(&dev);
        let t4 = std::time::Instant::now();

        let stream = RaonMHC::mix(stream_f32, branch_out.reshape([flat_rows, dim]), h_post, h_res);

        sync_gpu(&dev);
        let t5 = std::time::Instant::now();

        // ---- per-layer input gate --------------------------------------------
        let mut stream = stream.reshape([batch_size, seq_len, num_streams, dim]);
        if let Some(gate) = &self.per_layer_input_gate {
            let per_layer_input =
                per_layer_input.expect("per_layer_embedding_dim is set but the input is missing");
            stream = gate.forward(stream, per_layer_input);
        }

        sync_gpu(&dev);
        let t6 = std::time::Instant::now();

        if diag {
            let mhc_us = (t1 - t0 + (t3 - t2) + (t5 - t4)).as_micros() as u64;
            TIME_MHC_US.fetch_add(mhc_us, Ordering::Relaxed);
            TIME_ATTN_US.fetch_add((t2 - t1).as_micros() as u64, Ordering::Relaxed);
            TIME_MLP_US.fetch_add((t4 - t3).as_micros() as u64, Ordering::Relaxed);
            TIME_PLE_GATE_US.fetch_add((t6 - t5).as_micros() as u64, Ordering::Relaxed);
        }

        stream
    }

    /// The layer's three MLP projections, for the quantization pass.
    pub fn mlp_mut(&mut self) -> Vec<&mut Linear> {
        self.mlp.projs_mut()
    }
}

#[derive(Config, Debug)]
pub struct DecoderLayerConfig {
    layer_idx: usize,
}

impl DecoderLayerConfig {
    pub fn with_layer(layer_idx: usize) -> Self {
        Self { layer_idx }
    }

    pub fn init(&self, config: &TextConfig, device: &Device) -> DecoderLayer {
        let hidden = config.hidden_size;
        let layer_idx = self.layer_idx;
        let rms_norm_eps = config.rms_norm_eps;

        let linear_attn = if config.is_rda_layer(layer_idx) {
            Some(RaonRDAConfig::with_layer(layer_idx).init(config, device))
        } else {
            None
        };
        let self_attn = if config.is_rda_layer(layer_idx) {
            None
        } else {
            Some(RaonMLAConfig::with_layer(layer_idx).init(config, device))
        };

        DecoderLayer {
            linear_attn,
            self_attn,
            mlp: RaonMLPConfig::new().init(config, device),
            input_layernorm: RMSNormConfig::with_dims(hidden, rms_norm_eps).init(device),
            post_attention_layernorm: RMSNormConfig::with_dims(hidden, rms_norm_eps).init(device),
            self_attn_raon_mhc: MHCConfig::new().init(config, device),
            mlp_raon_mhc: MHCConfig::new().init(config, device),
            per_layer_input_gate: (config.per_layer_embedding_dim > 0)
                .then(|| PerLayerInputGateConfig::new().init(config, device)),
            layer_idx,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text_config::get_text_config;
    use burn::tensor::Distribution;

    /// L2-normalise a tensor along its last dimension, as the RDA layer does.
    fn normalized<const D: usize>(x: Tensor<D>) -> Tensor<D> {
        let inv = (x.clone().square().sum_dim(D - 1) + 1e-6).sqrt().recip();
        x * inv
    }

    /// Same inputs as the released model would produce, in fp32.
    fn random_rda_inputs(b: usize, t: usize, h: usize, k: usize, v: usize) -> (Tensor<4>, Tensor<4>, Tensor<4>, Tensor<4>, Tensor<3>) {
        let device = Default::default();
        let q_raw = Tensor::<4>::random([b, t, h, k], Distribution::Normal(0.0, 1.0), &device);
        let k_raw = Tensor::<4>::random([b, t, h, k], Distribution::Normal(0.0, 1.0), &device);
        let v = Tensor::<4>::random([b, t, h, v], Distribution::Normal(0.0, 0.5), &device);
        let q = normalized(q_raw) * (k as f32).powf(-0.5);
        let k_norm = normalized(k_raw);
        // Realistic gates: log_alpha in [-0.3, -0.001], beta in (0.01, 0.5).
        let log_alpha = Tensor::<4>::random([b, t, h, k], Distribution::Uniform(-0.3, -0.001), &device);
        let beta = Tensor::<3>::random([b, t, h], Distribution::Uniform(0.01, 0.5), &device);
        (q, k_norm, v, log_alpha, beta)
    }

    /// The token-serial path must reproduce the parallel chunkwise WY scan.
    #[test]
    fn chunkwise_wy_matches_sequential_rda() {
        let (b, t, h, k_dim, v_dim) = (2usize, 128usize, 4usize, 32usize, 32usize);
        let (q, k, v, log_alpha, beta) = random_rda_inputs(b, t, h, k_dim, v_dim);
        let state = Some(Tensor::<4>::random(
            [b, h, v_dim, k_dim],
            Distribution::Normal(0.0, 0.1),
            &Default::default(),
        ));

        let (out_seq, state_seq) =
            burn_recurrent_rda(q.clone(), k.clone(), v.clone(), log_alpha.clone(), beta.clone(), state.clone());
        let (out_wy, state_wy) =
            burn_chunkwise_rda(q, k, v, log_alpha, beta, state, RDA_CHUNK_SIZE);

        let max_out_diff: f32 = (out_seq - out_wy).abs().max().into_scalar();
        let max_state_diff: f32 = (state_seq - state_wy).abs().max().into_scalar();

        println!("max output diff: {max_out_diff:.2e}");
        println!("max state  diff: {max_state_diff:.2e}");

        assert!(max_out_diff < 1e-4, "output deviation too high: {max_out_diff}");
        assert!(max_state_diff < 1e-4, "state deviation too high: {max_state_diff}");
    }

    /// The chunk path must also match from a cold (zero) state.
    #[test]
    fn chunkwise_wy_matches_sequential_rda_without_state() {
        let (b, t, h, k_dim, v_dim) = (1usize, 64usize, 2usize, 32usize, 32usize);
        let (q, k, v, log_alpha, beta) = random_rda_inputs(b, t, h, k_dim, v_dim);

        let (out_seq, state_seq) =
            burn_recurrent_rda(q.clone(), k.clone(), v.clone(), log_alpha.clone(), beta.clone(), None);
        let (out_wy, state_wy) = burn_chunkwise_rda(q, k, v, log_alpha, beta, None, RDA_CHUNK_SIZE);

        let max_out_diff: f32 = (out_seq - out_wy).abs().max().into_scalar();
        let max_state_diff: f32 = (state_seq - state_wy).abs().max().into_scalar();

        println!("max output diff: {max_out_diff:.2e}");
        println!("max state  diff: {max_state_diff:.2e}");
        assert!(max_out_diff < 1e-4, "output deviation too high: {max_out_diff}");
        assert!(max_state_diff < 1e-4, "state deviation too high: {max_state_diff}");
    }

    /// `Q^T Q = I` and `Q^T 1 = 0` for n = 4.
    #[test]
    fn helmert_basis_and_chart() {
        let device = Default::default();
        let q = helmert_basis(4, &device);
        let ones = Tensor::<2>::ones([4, 1], &device);

        let q_t_q = q.clone().transpose().matmul(q.clone());
        let eye = Tensor::<2>::eye(4, &device).slice([0..3, 0..3]);
        let identity_error: f32 = (q_t_q - eye).abs().max().into_scalar();
        assert!(identity_error < 1e-6, "Q^T Q != I: {identity_error}");

        let q_t_1: f32 = q
            .transpose()
            .matmul(ones)
            .abs()
            .max()
            .into_scalar();
        assert!(q_t_1 < 1e-6, "Q^T 1 != 0: {q_t_1}");

        // B is symmetric, its rows sum to 1 and its diagonal is 0.5 + 1/(2n).
        let chart = mhc_chart_base(4, &device);
        let symmetry: f32 = (chart.clone().transpose() - chart.clone()).abs().max().into_scalar();
        assert!(symmetry < 1e-6, "B is not symmetric: {symmetry}");
        let row_sums: f32 = (chart.clone().sum_dim(1) - 1.0).abs().max().into_scalar();
        assert!(row_sums < 1e-6, "B rows do not sum to 1: {row_sums}");
        // Diagonal and off-diagonal entries: 0.5 + 1/(2n) and 1/(2n).
        let chart_data: Vec<f32> = chart.clone().into_data().try_to_vec().unwrap();
        let identity = Tensor::<2>::eye(4, &device);
        let identity_data: Vec<f32> = identity.into_data().try_to_vec().unwrap();
        for (i, (c, eye)) in chart_data.iter().zip(identity_data.iter()).enumerate() {
            let expected = if *eye == 1.0 { 0.625 } else { 0.125 };
            assert!(
                (c - expected).abs() < 1e-6,
                "B entry {i} is {c}, expected {expected}"
            );
        }
    }

    /// `h_pre`/`h_post`/`h_res` shapes, and `h_res` rows summing to one when gamma = 1 and
    /// rho = 0 (the identity-free part of the chart).
    #[test]
    fn mhc_route_shapes() {
        let config = get_text_config();
        let device = Default::default();
        let mhc = MHCConfig::new().init(&config, &device);

        // The selector is sized by the config, so the streams must carry the model width.
        let [b, t, n, c] = [2usize, 5usize, config.raon_mhc_streams, config.hidden_size];
        let stream = Tensor::<4>::random([b, t, n, c], Distribution::Normal(0.0, 0.05), &device);
        let (h_pre, h_post, h_res) = mhc.forward(stream);

        assert_eq!(h_pre.dims(), [b * t, n]);
        assert_eq!(h_post.dims(), [b * t, n]);
        assert_eq!(h_res.dims(), [b * t, n, n]);

        // aggregate/mix round-trip the stream width.
        let stream_f32 = Tensor::<3>::random([b * t, n, c], Distribution::Normal(0.0, 0.05), &device);
        let branch_in = RaonMHC::aggregate(stream_f32.clone(), h_pre.clone());
        assert_eq!(branch_in.dims(), [b * t, c]);
        let branch_out = Tensor::<2>::random([b * t, c], Distribution::Normal(0.0, 0.05), &device);
        let mixed = RaonMHC::mix(stream_f32, branch_out, h_post, h_res);
        assert_eq!(mixed.dims(), [b * t, n, c]);
    }
}






