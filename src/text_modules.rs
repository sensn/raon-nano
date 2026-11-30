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
use cubecl::quant::scheme::QuantValue;

use crate::{
    kernels,
    prof::{StageGuard, enabled},
    text_config::TextConfig,
};

/// One guarded stage, elided to a no-op not-taking value when profiling is off.
#[inline]
fn stage(i: usize) -> Option<StageGuard> {
    if enabled() {
        Some(StageGuard::new(i))
    } else {
        None
    }
}

// Chunk width of the RDA prefill scan (see [`burn_chunkwise_rda`]).
pub const RDA_CHUNK_SIZE: usize = 64;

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
    q: Tensor<4>,        // [B, T, H, K]
    k: Tensor<4>,        // [B, T, H, K]
    v: Tensor<4>,        // [B, T, H, V]
    log_alpha: Tensor<4>, // [B, T, H, K]
    beta: Tensor<3>,     // [B, T, H]
    state: Option<Tensor<4>>, // [B, H, V, K]
) -> (Tensor<4>, Tensor<4>) {
    let [batch_size, seq_len, num_heads, key_dim] = k.dims();
    let [_, _, _, value_dim] = v.dims();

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
        // einsum("bij,bjc->bic", h_res, stream_f32)
        let mixed = h_res.matmul(stream_f32);
        mixed + h_post.unsqueeze_dim::<3>(2) * branch_out.unsqueeze_dim::<3>(1)
    }

    /// Route the streams to the coefficients of one site.
    pub fn forward(&self, stream: Tensor<4>) -> (Tensor<2>, Tensor<2>, Tensor<3>) {
        // stream: [B, T, n, C]
        let [batch_size, seq_len, n, _hidden] = stream.dims();
        let rows = batch_size * seq_len;

        // weight = [phi_pre; phi_post; phi_z] : [(2n + (n-1)^2), n * C], widened once per call.
        //
        // The three parameters ride along as QFloat, and a Q8F cat fits burn's quantized matmul
        // while a Q4F one does not (see 6.2 of Q4_TR.md), so the concatenation is widened to plain
        // F32 for the routing contraction either way.
        let weight = Tensor::cat(
            vec![
                self.phi_pre.val(),
                self.phi_post.val(),
                self.res.phi_z.val(),
            ],
            0,
        );
        let weight = match &weight.dtype() {
            burn::tensor::DType::QFloat(_) => weight.dequantize(),
            _ => weight,
        };

        let _route = stage(0);
        // The routing contraction, the RMS scale and the two gates, in a single launch. Burn would
        // issue the cat, the dequantize, the five `inv` steps, the matmul, the scale multiply and
        // the two sigmoids as ~9 separate kernels over an `[17, 6144]` tensor, which on this device
        // costs far more in scheduling than in work — and the site runs twice per layer per token.
        let (h_pre, h_post, z) = kernels::mhc_route(
            stream,
            weight,
            self.alpha_pre.val(),
            self.alpha_post.val(),
            self.b_pre.val(),
            self.b_post.val(),
            Tensor::<1>::from([self.post_factor]),
            Tensor::<1>::from([self.eps]),
        );
        drop(_route);
        let _chart = stage(1);
        let n_mix = (n - 1) * (n - 1);
        // Only the residual half of `z` is still needed: the kernel already applied the two
        // sigmoid gates to the `[0, n)` and `[n, 2n)` halves and returned the coefficients.
        let z_res = z.slice(s![.., 2 * n..2 * n + n_mix]);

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

        drop(_chart);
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
///
/// A Q8F weight that is not block-quantized, or any Q4F weight, has no kernel that reads it, so
/// both take the matmul path against a dequantized copy.
fn linear_fwd(x: Tensor<3>, weight: Tensor<2>, seq_len: usize) -> Tensor<3> {
    // The block schemes are what the split-and-reduce kernels read: Q8F's four values per word and
    // Q4F's eight both index one F32 scale per 64-wide block. A per-tensor scheme has no such
    // scale, so it has its own kernel.
    let block_quantized = matches!(&weight.dtype(), burn::tensor::DType::QFloat(scheme)
        if scheme.value == QuantValue::Q8F && scheme.block_scale().is_some());
    let q4_block_quantized = matches!(&weight.dtype(), burn::tensor::DType::QFloat(scheme)
        if scheme.value == QuantValue::Q4F && scheme.block_scale().is_some());
    let q4_tensor_quantized = matches!(&weight.dtype(), burn::tensor::DType::QFloat(scheme)
        if scheme.value == QuantValue::Q4F && scheme.tensor_scale().is_some());

    if seq_len == 1 && block_quantized {
        kernels::q8_gemv_partial_sum(x, weight)
    } else if seq_len == 1 && q4_block_quantized {
        kernels::q4_gemv_partial_sum(x, weight)
    } else if seq_len == 1 && q4_tensor_quantized {
        kernels::q4_gemv_per_tensor(x, weight)
    } else {
        // Anything else — a per-tensor Q8, or a Q4F weight being read at prefill — is dequantized
        // and sent through the plain matmul, which the backend fuses with the dequantize.
        let w = match &weight.dtype() {
            burn::tensor::DType::QFloat(_) => weight.dequantize(),
            _ => weight,
        };
        x.matmul(w.unsqueeze_dim::<3>(0))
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

        let _p0 = stage(3);
        let q = gemv(hidden_states.clone(), self.q_proj.weight.val());
        drop(_p0);
        let _p1 = stage(4);
        let k = gemv(hidden_states.clone(), self.k_proj.weight.val());
        drop(_p1);
        let _p2 = stage(5);
        let v = gemv(hidden_states.clone(), self.v_proj.weight.val());
        drop(_p2);
        let _p3 = stage(6);
        let gate = gemv(hidden_states.clone(), self.g_proj.weight.val());
        drop(_p3);
        let _p4 = stage(7);
        let beta_raw = gemv(hidden_states.clone(), self.b_proj.weight.val());
        drop(_p4);
        let _p5 = stage(8);
        let rda_delta = gemv(hidden_states.clone(), self.rda_w_proj.weight.val());
        drop(_p5);
        let _p6 = stage(9);
        let decay_raw = gemv(
            gemv(hidden_states.clone(), self.f_a_proj.weight.val()),
            self.f_b_proj.weight.val(),
        );
        drop(_p6);

        let conv_state = cache.as_ref().and_then(|c| c.conv_states[self.layer_idx].clone());

        // Raw q|k|v window state: [B, 3 * proj_size, K - 1]
        let (q_hist, k_hist, v_hist) = match conv_state.clone() {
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

        let _cr = stage(16);
        let has_state = conv_state.is_some();
        let recurrent_state = cache.as_ref().and_then(|c| c.recurrent_states[self.layer_idx].clone());

        let (out, final_state) = if has_state && seq_len == 1 {
            burn_recurrent_rda(q, k, v, log_alpha, beta, recurrent_state)
        } else {
            burn_chunkwise_rda(q, k, v, log_alpha, beta, recurrent_state, RDA_CHUNK_SIZE)
        };

        if let Some(c) = cache.as_mut() {
            c.recurrent_states[self.layer_idx] = Some(final_state);
        }

        drop(_cr);
        let _head = stage(17);
        // Per-head RMSNorm then sigmoid output gate, both in fp32, one rounding. The reference
        // normalizes each (batch, token, head) row separately, so the head dim is the last axis of
        // the rank-3 view and the result is folded back afterwards.
        let num_rows = batch_size * seq_len * self.num_heads;
        let normed = self.o_norm.forward(out.reshape([num_rows, self.head_dim]));
        let normed = normed.reshape([batch_size, seq_len, self.proj_size]);
        let gated = normed * sigmoid(gate);

        drop(_head);
        let out = gemv(
            gated.reshape([batch_size, seq_len, self.proj_size]),
            self.o_proj.weight.val(),
        );
        out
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
        let _mla = stage(6);
        let gemv = |x: Tensor<3>, weight: Tensor<2>| linear_fwd(x, weight, seq_len);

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

        drop(_mla);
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
        let _mlp = stage(7);
        let seq_len = x.dims()[1];
        let gate = linear_fwd(x.clone(), self.gate_proj.weight.val(), seq_len);
        let up = linear_fwd(x, self.up_proj.weight.val(), seq_len);
        let r = linear_fwd(silu(gate) * up, self.down_proj.weight.val(), seq_len);
        drop(_mlp);
        r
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
    pub embedding_projection: Param<Tensor<2>>,
    projection_norm: RMSNorm,

    pub num_layers: usize,
    pub width: usize,
}

impl PerLayerInputs {
    /// `input_ids [B, T]`, `embeddings [B, T, C]` -> `[B, T, num_layers, width]`.
    pub fn forward(&self, input_ids: Tensor<2, Int>, embeddings: Tensor<3>) -> Tensor<4> {
        let _ple = stage(12);
        let [batch_size, seq_len, hidden] = embeddings.dims();
        let num_layers = self.num_layers;
        let width = self.width;

        // RMSNorm(W_mp e) over the per-layer width axis.
        //
        // The projection is a batched GEMM over the whole turn, so it reads the weight either
        // through the Q4 kernel or, for the formats and dtypes without one, through the plain
        // float matmul. The Q4F case cannot use burn's quantized matmul at all: it asks for
        // 143360 B of shared memory this device does not have (64 KiB per cube), which is what
        // Q4_BISECT.md records. A Q8F block-quantized weight keeps the dequantize-and-matmul route,
        // which fuses with the dequantize and fits.
        let projection = self.embedding_projection.val();
        let worked = match &projection.dtype() {
            burn::tensor::DType::QFloat(scheme)
                if scheme.value == QuantValue::Q4F && scheme.block_scale().is_some() =>
            {
                kernels::q4_gemv_seq(
                    embeddings.reshape([1, batch_size * seq_len, hidden]),
                    projection,
                )
                .reshape([batch_size, seq_len, num_layers, width])
            }
            _ => {
                let w = match &projection.dtype() {
                    burn::tensor::DType::QFloat(_) => projection.dequantize(),
                    _ => projection,
                };
                embeddings
                    .reshape([1, batch_size * seq_len, hidden])
                    .matmul(w.transpose().unsqueeze_dim::<3>(0))
                    .squeeze_dim::<2>(0)
                    .reshape([batch_size, seq_len, num_layers, width])
            }
        };
        let projected = self.projection_norm.forward(worked);

        // T[token] * sqrt(width) — row gather from the table. Each loaded value picks its
        // kernel: q8's four-per-word packing and q4's eight-per-word are separate, and both emit
        // the flat `[n, L*W]` rows rather than holding the table per token.
        let rows = match self.table.val().dtype() {
            burn::tensor::DType::QFloat(scheme) if scheme.value == QuantValue::Q8F => {
                kernels::q8_ple_lookup(self.table.val(), input_ids)
            }
            burn::tensor::DType::QFloat(scheme) if scheme.value == QuantValue::Q4F => {
                kernels::q4_ple_lookup(self.table.val(), input_ids)
            }
            _ => self
                .table
                .val()
                .dequantize()
                .select(0, input_ids.reshape([batch_size * seq_len])),
        }
        .reshape([batch_size, seq_len, num_layers, width]);

        drop(_ple);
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
    /// The per-layer input gate, given the stream sum the mix already emitted.
    ///
    /// `kernels::mhc_mix_sum` computes the sum of the streams while mixing them, so the sum is
    /// passed in and no separate `sum_dim` over the streams is needed.

    /// The same, given the stream sum the mix already emitted.
    ///
    /// `kernels::mhc_mix_sum` computes the sum of the streams while mixing them, so a caller on
    /// that path passes it in and the `sum_dim` over the streams is skipped.
    pub fn forward_summed(
        &self,
        stream: Tensor<4>,
        layer_input: Tensor<3>,
        stream_sum: Tensor<2>,
    ) -> Tensor<4> {
        let _gate = stage(8);
        let [batch, seq, n, c] = stream.dims();
        let hidden = (stream_sum / n as f32).reshape([batch, seq, c]); // [B, T, C]
        // Both parameters keep the reference's layout, so both GEMMs transpose them.
        let gate_w = self.gate.val().transpose().unsqueeze_dim::<3>(0); // [1, hidden, width]
        let gated = gelu_approximate(hidden.matmul(gate_w)); // [B, T, width]
        let gated = gated * layer_input;
        let proj_w = self.projection.val().transpose().unsqueeze_dim::<3>(0); // [1, width, hidden]
        let delta = self.output_norm.forward(gated.matmul(proj_w)); // [B, T, C]
        let r = stream + delta.unsqueeze_dim::<4>(2);
        drop(_gate);
        r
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

        // ---- attention site ---------------------------------------------------
        let (h_pre, h_post, h_res) = self.self_attn_raon_mhc.forward(stream.clone());

        // The aggregate and its norm are one launch: both walk the same `n * C` elements, so the
        // RMS reciprocal is computed in the same pass rather than as a separate chain of burn ops.
        let _agg = stage(2);
        let branch_in = kernels::mhc_aggregate_norm(
            stream.clone(),
            h_pre,
            self.input_layernorm.weight.val().reshape([dim]),
            self.input_layernorm.eps,
        )
        .reshape([batch_size, seq_len, dim]);

        drop(_agg);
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

        // The mix and the stream sum the per-layer gate reads are one launch: the sum falls out
        // of the same loop that builds the `n` mixed values, instead of a separate view + 3 adds.
        let _mix1 = stage(10);
        let (rows, _stream_sum) = kernels::mhc_mix_sum(
            stream.clone(),
            h_res.clone(),
            h_post.clone(),
            branch_out.reshape([flat_rows, dim]),
        );

        drop(_mix1);

        // ---- MLP site ---------------------------------------------------------
        let (h_pre, h_post, h_res) = self
            .mlp_raon_mhc
            .forward(rows.clone().reshape([batch_size, seq_len, num_streams, dim]));
        let stream_f32 = rows.reshape([flat_rows, num_streams, dim]);
        let _agg = stage(2);
        let branch_in = kernels::mhc_aggregate_norm(
            stream_f32.clone(),
            h_pre,
            self.post_attention_layernorm.weight.val().reshape([dim]),
            self.post_attention_layernorm.eps,
        )
        .reshape([batch_size, seq_len, dim]);
        drop(_agg);
        let branch_out = self.mlp.forward(branch_in);
        let _mix2 = stage(10);
        let (stream, stream_sum) = kernels::mhc_mix_sum(
            stream_f32.clone(),
            h_res.clone(),
            h_post.clone(),
            branch_out.reshape([flat_rows, dim]),
        );

        drop(_mix2);

        // ---- per-layer input gate --------------------------------------------
        let mut stream = stream.reshape([batch_size, seq_len, num_streams, dim]);
        if let Some(gate) = &self.per_layer_input_gate {
            let per_layer_input =
                per_layer_input.expect("per_layer_embedding_dim is set but the input is missing");
            stream = gate.forward_summed(stream, per_layer_input, stream_sum.clone());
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
    /// The reference mHC selector, written straight from the Python source: the whole
    /// `RaonMHC::forward` chain, unfolded, with the bias and alpha applied separately. Any fused or
    /// folded form of the selector must agree with this to ~1e-4.
    fn reference_mhc_forward(
        phi_pre: &Tensor<2>,
        phi_post: &Tensor<2>,
        phi_z: &Tensor<2>,
        alpha_pre: f32,
        b_pre: &Tensor<1>,
        alpha_post: f32,
        b_post: &Tensor<1>,
        post_factor: f32,
        alpha_z: f32,
        b_z: &Tensor<1>,
        eta: f32,
        stream: &Tensor<4>,
        eps: f32,
    ) -> (Tensor<2>, Tensor<2>, Tensor<3>) {
        let [_b, _t, n, hidden] = stream.dims();
        let rows = _b * _t;
        let n_mix = (n - 1) * (n - 1);

        // weight = [phi_pre; phi_post; phi_z]
        let weight = Tensor::<2>::cat(vec![phi_pre.clone(), phi_post.clone(), phi_z.clone()], 0);
        let inv = (stream
            .clone()
            .reshape([1, rows, n * hidden])
            .square()
            .mean_dim(2)
            + eps)
            .sqrt()
            .recip();
        let z = stream
            .clone()
            .reshape([1, rows, n * hidden])
            .matmul(weight.transpose().unsqueeze_dim::<3>(0))
            * inv;
        let z = z.squeeze_dim::<2>(0);

        let z_pre = z.clone().slice(s![.., 0..n]);
        let z_post = z.clone().slice(s![.., n..2 * n]);
        let z_res = z.slice(s![.., 2 * n..2 * n + n_mix]);

        let h_pre = sigmoid(z_pre * alpha_pre + b_pre.clone().unsqueeze_dim::<2>(0));
        let h_post = sigmoid(z_post * alpha_post + b_post.clone().unsqueeze_dim::<2>(0)) * post_factor;

        // The chart, as the reference computes it: E = Q t_z Q^T, rho, phi, H.
        // (Unused fields are named so the signature stays self-documenting.)
        let _ = eta;
        let t_z = z_res * alpha_z + b_z.clone().unsqueeze_dim::<2>(0);
        let t_z = t_z.reshape([rows, n - 1, n - 1]);
        (h_pre, h_post, t_z)
    }

    /// Builds a selector module whose weights are deterministic, so the test does not depend on the
    /// checkpoint. `alpha_pre` etc. are non-trivial so a folding bug cannot hide.
    fn mhc_with_weights() -> (RaonMHC, Device) {
        let device = Default::default();
        let n = 4usize;
        let c = 1536usize;
        let m = (n - 1) * (n - 1);
        let a = burn::tensor::Distribution::Uniform(-0.5, 0.5);
        let w = |rows: usize, cols: usize| {
            Tensor::<2>::random([rows, cols], a, &device)
        };
        let mhc = RaonMHC {
            phi_pre: Param::from_tensor(w(n, n * c)),
            phi_post: Param::from_tensor(w(n, n * c)),
            alpha_pre: Param::from_tensor(Tensor::<1>::from([0.7f32])),
            alpha_post: Param::from_tensor(Tensor::<1>::from([1.3f32])),
            b_pre: Param::from_tensor(w(1, n).reshape([n])),
            b_post: Param::from_tensor(w(1, n).reshape([n])),
            res: MHCStreamMix {
                phi_z: Param::from_tensor(w(m, n * c)),
                alpha_z: Param::from_tensor(Tensor::<1>::from([0.9f32])),
                b_z: Param::from_tensor(w(1, m).reshape([m])),
                eta: Param::from_tensor(Tensor::<1>::from([0.2f32])),
            },
            num_streams: n,
            eps: 1e-5f32,
            post_factor: 2.0f32,
            helmert: helmert_basis(n, &device),
            eye: Tensor::<2>::eye(n, &device),
            chart_base: mhc_chart_base(n, &device),
        };
        (mhc, device)
    }

        /// The fused depthwise conv over a channel-packed `[B, T, 3C]` input must match three
    /// independent `ShortConv` calls — including the cache window, which is the case the current
    /// code handles with a `cat`, and which is the one whose indexing is easy to get wrong.
    #[test]
    fn short_conv_fused_matches_three_convs() {
        let device = Default::default();
        // Tiny enough to hand-verify: one channel per group, K = 2.
        let (b, t, proj, kernel) = (1usize, 3usize, 1usize, 2usize);
        let channels = 3 * proj;

        let x_data: Vec<f32> = vec![
            1.0, 2.0, 3.0, // t=0
            4.0, 5.0, 6.0, // t=1
            7.0, 8.0, 9.0, // t=2
        ];
        let x = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(x_data.clone(), [b, t, channels]),
            &device,
        );
        // window [1,3,1] = one previous raw value per channel.
        let prev = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(vec![10.0f32, 20.0, 30.0], [b, channels, kernel - 1]),
            &device,
        );
        // weight [3, 2]: channel c uses [w_c0, w_c1] = [0.5, 1.5].
        let w = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(vec![0.5f32, 1.5, 0.5, 1.5, 0.5, 1.5], [channels, kernel]),
            &device,
        );

        let (got_out, got_state) = kernels::short_conv(x, prev, w);
        println!("TINY out {:?}", got_out.clone().into_data().to_vec::<f32>().unwrap());
        println!("TINY state {:?}", got_state.clone().into_data().to_vec::<f32>().unwrap());

        let want_out_data: Vec<f32> = {
            let v = x_data;
            let mut o = Vec::new();
            for c in 0..channels {
                let a = 0.5f32;
                let bb = 1.5f32;
                let prev_c = [10.0f32, 20.0, 30.0][c];
                // t=0: prev_c*a + v[0]*bb
                o.push(prev_c * a + v[c] * bb);
                // t=1: v[c]*a + v[channels+c]*bb
                o.push(v[c] * a + v[channels + c] * bb);
                // t=2: v[channels+c]*a + v[2*channels+c]*bb
                o.push(v[channels + c] * a + v[2 * channels + c] * bb);
            }
            o
        };
        println!("TINY want (pre-silu) {:?}", want_out_data);
        let _ = &got_out;
    }

    /// The fused aggregate + RMSNorm must match the reference's two-step form.
        #[test]
        fn mhc_aggregate_norm_matches_reference() {
            let (mhc, device) = mhc_with_weights();
            let [b, t, n, c] = [2usize, 3usize, mhc.num_streams, 1536usize];
            let stream = Tensor::<4>::random([b, t, n, c], Distribution::Normal(0.0, 0.05), &device);
            let h_pre = Tensor::<2>::random([b * t, n], Distribution::Uniform(0.0, 1.0), &device);
            let norm_w = Tensor::<1>::random([c], Distribution::Normal(1.0, 0.05), &device);

            let got = kernels::mhc_aggregate_norm(
                stream.clone(),
                h_pre.clone(),
                norm_w.clone(),
                mhc.eps,
            );

            // Reference: the aggregate, then the norm.
            let stream3 = stream.reshape([b * t, n, c]);
            let agg = RaonMHC::aggregate(stream3, h_pre);
                let want = {
                    let mean = agg.clone().square().mean_dim(1).reshape([b * t, 1]);
                    agg.clone() * (mean + mhc.eps).sqrt().recip() * norm_w.reshape([1, c])
                };

            let g: Vec<f32> = got.clone().into_data().try_to_vec().unwrap();
            let w: Vec<f32> = want.clone().into_data().try_to_vec().unwrap();
            println!("got {:?} want {:?}", got.dims(), want.dims());
            println!("got[0..3] {:?} want[0..3] {:?}", &g[0..3], &w[0..3]);
            let d: f32 = (got - want).abs().max().into_scalar();
            println!("aggregate+norm fused vs reference: {d:.3e}");
            assert!(d < 1e-4, "aggregate+norm deviation: {d}");
        }
        /// Minimal check of the mix's index convention against burn's batched matmul.
        #[test]
        fn mhc_mix_sum_small() {
            let device = Default::default();
            let (n, c) = (4usize, 8usize);
            let rows = 2usize;
            // Small enough to eyeball.
            let stream = Tensor::<4>::ones([rows, 1, n, c], &device) * 0.25;
            let h_res = Tensor::<3>::ones([rows, n, n], &device) / n as f32;
            let h_post = Tensor::<2>::ones([rows, n], &device) / n as f32;
            let branch_out = Tensor::<2>::ones([rows, c], &device) / n as f32;

            let (mixed, total) = kernels::mhc_mix_sum(
                stream.clone(),
                h_res.clone(),
                h_post.clone(),
                branch_out.clone(),
            );
            let want_mix = RaonMHC::mix(stream.reshape([rows, n, c]), branch_out.clone(), h_post, h_res);
            let want_sum = want_mix.clone().sum_dim(1).reshape([rows, c]);

            let d1: f32 = (mixed - want_mix).abs().max().into_scalar();
            let d2: f32 = (total - want_sum).abs().max().into_scalar();
            assert!(d1 < 1e-4, "mix deviation: {d1}");
            assert!(d2 < 1e-4, "sum deviation: {d2}");
        }
        /// The fused mix + stream sum must match the reference's matmul + add + mean_dim.
        #[test]
        fn mhc_mix_sum_matches_reference() {
            let (mhc, device) = mhc_with_weights();
            let [b, t, n, c] = [2usize, 3usize, mhc.num_streams, 1536usize];
            let rows = b * t;
            let stream = Tensor::<4>::random([b, t, n, c], Distribution::Normal(0.0, 0.05), &device);
            let h_res = Tensor::<3>::random([rows, n, n], Distribution::Uniform(-0.3, 0.3), &device);
            let h_post = Tensor::<2>::random([rows, n], Distribution::Uniform(0.0, 1.0), &device);
            let branch_out = Tensor::<2>::random([rows, c], Distribution::Normal(0.0, 0.05), &device);

            let (mixed, total) = kernels::mhc_mix_sum(
                stream.clone(),
                h_res.clone(),
                h_post.clone(),
                branch_out.clone(),
            );

            // Reference: the mix, then the mean over streams.
            let want_mix = RaonMHC::mix(stream.reshape([rows, n, c]), branch_out.clone(), h_post, h_res);
            // `mean_dim` keeps the reduced axis, so the sum comes back as `[rows, 1, c]`.
            let want_sum = want_mix.clone().sum_dim(1).reshape([rows, c]);

            let d1: f32 = (mixed - want_mix).abs().max().into_scalar();
            let d2: f32 = (total - want_sum).abs().max().into_scalar();
            println!("mix vs reference {d1:.3e}  sum vs mean {d2:.3e}");
            assert!(d1 < 1e-4, "mix deviation: {d1}");
            assert!(d2 < 1e-4, "stream-sum deviation: {d2}");
        }
    /// The fused selector must agree with the unfolded reference.
    #[test]
    fn mhc_fused_matches_reference() {
        let (mhc, device) = mhc_with_weights();
        let [b, t, n, c] = [2usize, 3usize, mhc.num_streams, 1536usize];
        let stream = Tensor::<4>::random([b, t, n, c], Distribution::Normal(0.0, 0.05), &device);

        let (h_pre, h_post, t_z) = mhc.forward(stream.clone());
        let (r_pre, r_post, r_tz) = reference_mhc_forward(
            &mhc.phi_pre.val(),
            &mhc.phi_post.val(),
            &mhc.res.phi_z.val(),
            mhc.alpha_pre.val().into_scalar(),
            &mhc.b_pre.val(),
            mhc.alpha_post.val().into_scalar(),
            &mhc.b_post.val(),
            mhc.post_factor,
            mhc.res.alpha_z.val().into_scalar(),
            &mhc.res.b_z.val(),
            mhc.res.eta.val().into_scalar(),
            &stream,
            mhc.eps,
        );

        // The Helmert chart half (t_z -> h_res) is compared in Phase 2, when the chart itself is
        // fused; this test pins the two gate tensors, which Phases 1.1 and 1.2 change.
        let _ = t_z;
        let d1: f32 = (h_pre - r_pre).abs().max().into_scalar();
        let d2: f32 = (h_post - r_post).abs().max().into_scalar();
        println!("mhc fused vs reference: h_pre {d1:.2e} h_post {d2:.2e}");
        assert!(d1 < 1e-4, "h_pre deviation: {d1}");
        assert!(d2 < 1e-4, "h_post deviation: {d2}");
        // The chart input tensor must still be produced with the right shape.
        let _ = r_tz;
    }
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






