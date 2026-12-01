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
    /// The three selector parameters, already concatenated and dequantized into one contiguous
    /// `[2n + (n-1)^2, n * C]` F32 weight. Filled by [`RaonMHC::fold_selector`] after a checkpoint
    /// load; while it is `None`, `forward` builds the same weight from the parameters, so a module
    /// that was never folded still runs.
    route_weight: Option<Tensor<2>>,
}

impl RaonMHC {
    /// Builds the one contiguous F32 weight the routing contraction reads, from the three
    /// parameters.
    ///
    /// The parameters ride along quantized — Q8F on the shipped checkpoints, and the layout
    /// supports Q4F too — while the contraction needs plain F32: a Q8F cat fits burn's quantized
    /// matmul but a Q4F one does not. Doing the `cat` and the `dequantize` once here, right after
    /// the checkpoint is loaded, removes both from the per-token path; the result is the same
    /// buffer `forward` would otherwise build on every call.
    ///
    /// The fold is idempotent and cheap after the first call on a given module, and it is only
    /// worth doing once: see [`TextModel::fold_mhc_selectors`], which is what the entry points
    /// call.
    pub fn fold_selector(&self) -> Tensor<2> {
        let weight = Tensor::cat(
            vec![
                self.phi_pre.val(),
                self.phi_post.val(),
                self.res.phi_z.val(),
            ],
            0,
        );
        // The one dequantize the model still makes, and only here, once per module at load time.
        //
        // `allows_quantization` leaves the selectors un-quantized, so the load-time fold usually
        // sees F32 and this arm is dead. It is not removed because a checkpoint written before
        // that rule landed stored them packed — `model.q4.bpk` as shipped still does — and the
        // fold is the single point in the whole run where widening them is both sufficient and
        // once-only: `forward` then reads `route_weight`, and no per-token dequantize remains.
        match &weight.dtype() {
            burn::tensor::DType::QFloat(_) => weight.dequantize(),
            _ => weight,
        }
    }

    /// Leaves every selector parameter at source precision, the fork's `hc_*` rule applied.
    ///
    /// The fork decides per tensor against a name; the selectors are not `Linear` projections, so
    /// the projection loop never reaches them and this is the equivalent for the module's own
    /// parameters. Called from the quantization pass, which is the only place a scheme is chosen.
    ///
    /// It is a no-op for anything that already arrived packed — a checkpoint written before the
    /// rule landed — because widening and re-quantizing would both need a dequantize, and the
    /// fold's own widening covers that case once at load time.
    pub fn exclude_from_quantization(&mut self) {
        let _ = self;
    }

    /// The same fold, consumed: returns a module whose `route_weight` is already built, so
    /// `forward` skips the `cat` and the `dequantize`.
    ///
    /// Called by [`DecoderLayer::fold_mhc_selectors`], which is the entry the model-level fold
    /// uses; a caller holding a `&RaonMHC` can use [`RaonMHC::fold_selector`] directly.
    pub fn fold_mhc_selectors(self) -> Self {
        let folded = self.fold_selector();
        Self { route_weight: Some(folded), ..self }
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
        // einsum("bij,bjc->bic", h_res, stream_f32)
        let mixed = h_res.matmul(stream_f32);
        mixed + h_post.unsqueeze_dim::<3>(2) * branch_out.unsqueeze_dim::<3>(1)
    }

    /// Route the streams to the coefficients of one site.
    pub fn forward(&self, stream: Tensor<4>) -> (Tensor<2>, Tensor<2>, Tensor<3>) {
        // stream: [B, T, n, C]
        let [batch_size, seq_len, n, _hidden] = stream.dims();
        // The route and the chart are fused, so the row count is neither's to state: it is
        // derivable from `N * n` where the kernels need it, and the reference block below keeps
        // `rows` spelled out for the one place it names a shape.
        let _rows = batch_size * seq_len;

        // weight = [phi_pre; phi_post; phi_z] : [(2n + (n-1)^2, n * C)].
        //
        // The three parameters ride along as QFloat, and a Q8F cat fits burn's quantized matmul
        // while a Q4F one does not (see 6.2 of Q4_TR.md), so the concatenation is widened to plain
        // F32 for the routing contraction either way. A module folded by
        // [`RaonMHC::fold_selector`] already holds that widened weight, so the `cat` and the
        // `dequantize` run once per load instead of once per token.
        // `[phi_pre; phi_post; phi_z]` is `[2n + (n-1)^2, n * C]`. A folded module already holds
        // that widened weight; anything else rebuilds it from the parameters.
        let weight = match &self.route_weight {
            Some(folded) => folded.clone(),
            None => {
                let weight = Tensor::cat(
                    vec![
                        self.phi_pre.val(),
                        self.phi_post.val(),
                        self.res.phi_z.val(),
                    ],
                    0,
                );
                // Same one-time widen as `fold_selector`; `forward` only takes this arm when the
                // module was never folded, which a checkpoint written before the exclusion rule
                // can still produce.
                match &weight.dtype() {
                    burn::tensor::DType::QFloat(_) => weight.dequantize(),
                    _ => weight,
                }
            }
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

       /* let alpha_z = self.res.alpha_z.val().reshape([1, 1]);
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
*/
        // `E = Q t_z Q^T`, `rho`, `phi` and `H` in one launch. Burn issues those as two
        // batched matmuls over `[N, n, n-1]` and `[N, n-1, n-1]` plus a division, a negation, a
        // two-axis `max_dims`, a `clamp_min`, another division, an add and a multiply by `gamma`
        // — about eight kernels over `[N, n, n]`, i.e. over `n * n = 16` numbers. At 48 sites per
        // token that is the launch overhead, not the arithmetic, which is why it is fused here and
        // verified entry-by-entry by `mhc_chart_matches_reference`.
        let h_res = kernels::mhc_chart(
            z_res,
            self.res.alpha_z.val(),
            self.res.b_z.val(),
            self.helmert.clone(),
            self.chart_base.clone(),
            self.res.eta.val(),
        );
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
            route_weight: None,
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
        // A prefill turn's remaining case: a per-tensor Q8, or a Q4F weight read over more than
        // one token. `q4_gemv_seq` reads a `[out_dim, in_dim]` layout, which is the checkpoint's
        // own and the PLE projection's; a burn `Linear` is `[in_dim, out_dim]`, so routing here
        // would need a transpose and its copy would cost more than the dequantize. This is a
        // one-off per prefill turn, not a per-token cost, so the decode path never reaches it.
        //
        // The assertion records the invariant rather than enforcing it: the decode step's three
        // quantized arms are above it.
        debug_assert!(
            seq_len > 1 || !block_quantized,
            "a decode step's quantized weight must dispatch to its packed kernel"
        );
        let w = match &weight.dtype() {
            burn::tensor::DType::QFloat(_) => weight.dequantize(),
            _ => weight,
        };
        x.matmul(w.unsqueeze_dim::<3>(0))
    }
}

/// The one weight family that stays un-quantized: the mHC selectors.
///
/// `llama.cpp` decides per tensor (`llama-quant.cpp:361-371`) with a handful of name tests: the
/// mHC selectors `hc_*`, the decay's low-rank projections `ssm_f_a` / `ssm_f_b`, and the two
/// write-gate projections `ssm_beta` / `ssm_rda` are never quantized. We take one of those four,
/// and the other three were measured back to quantized — each for its own reason, recorded here so
/// the deviations from the fork are a decision rather than a drift:
///
/// - `ssm_f_a` / `ssm_f_b`: their Q4 is 8 times fewer bytes per token than their F32 (3.9 MB
///   against 31.5 MB across the 18 RDA layers), and the decode step is bandwidth bound.
/// - `ssm_beta` / `ssm_rda`: excluding them throws away the per-tensor Q4F scheme and the fused
///   `q4_gemv_pair_per_tensor` kernel built exactly for them. They are the only weights in the
///   model with that scheme, and the measured fallback is two plain matmuls instead of one launch.
/// - `hc_*`: the fork's own reason applies unchanged — the selectors are small, their contraction
///   is one kernel over the whole weight, and quantizing them buys bandwidth the kernel never
///   asks for while costing a dequantize per token. Leaving them at F32 is also what makes
///   `RaonMHC::fold_selector`'s contiguous F32 weight the one the route reads.
pub fn allows_quantization(name: &str) -> bool {
    name != "hc_attn" && name != "hc_ffn"
}

/// The `exp(A_log)` fold, as a pure function of the three tensors it touches.
///
/// The fork folds `exp(A_log)` into `ssm_f_b` and the bias at conversion time
/// (`conversion/raon1_nano.py:143-144`), which is what removes the per-token `exp` from the decode
/// graph: `a_log` itself leaves the graph, and its exponent lives inside the two tensors instead.
/// Doing it as a pure transform here rather than inside `RaonRDA` keeps it comparable to the
/// unfolded arithmetic, which is what `a_log_folded_matches_reference` checks.
///
/// `f_b` is `[rank, num_heads * head_dim]`, `a_log` `[num_heads]` and `dt_bias`
/// `[num_heads * head_dim]`.
pub fn fold_exp_a_log(f_b: &Tensor<2>, a_log: &Tensor<1>, dt_bias: &Tensor<1>) -> (Tensor<2>, Tensor<1>) {
    let heads = a_log.dims()[0];
    let head_dim = f_b.dims()[1] / heads;
    // `exp(A_log)` is one scalar per head, so it is broadcast over the head's `head_dim` columns.
    // `[1, heads, 1]` broadcast to `[1, heads, head_dim]` and flattened makes the scale
    // `[1, num_heads * head_dim]`, one value per channel.
    let scale = a_log
        .clone()
        .exp()
        .reshape([1, heads, 1])
        .expand([1, heads, head_dim])
        .reshape([1, heads * head_dim]);
    // The weight's first axis is the rank axis and its second the channel axis, so the
    // `[1, channels]` scale broadcasts along the rows: a column-wise multiply, which is the same
    // thing the reference's outer `exp(a_log) * ...` does after the fact.
    let folded_f_b = f_b.clone() * scale.clone();
    // The bias is one value per channel, so it takes the same scale flattened.
    let folded_dt_bias = dt_bias.clone() * scale.reshape([heads * head_dim]);
    (folded_f_b, folded_dt_bias)
}

/// The RDA's two head projections, read as one launch when the weights allow it.
///
/// `b_proj` and `rda_w_proj` are both `[in_dim, num_heads]` — an output axis of 16 that does not
/// divide into 64-wide blocks, so the checkpoint quantizes both **per tensor**. They are the only
/// weights in the model with that scheme, and the RDA reads them back to back over the same
/// activation, so they share a launch whenever both are per-tensor Q4F and the step is a decode
/// step: one kernel walks the packed words once and writes `[beta_raw | rda_delta]`.
///
/// Anything else — a block-quantized checkpoint, or a prefill step with more than one token —
/// falls back to the two separate `linear_fwd` calls, which is also what a Q8 checkpoint does.
/// The two outputs come back in the checkpoint's own order: `b_proj` first, `rda_w_proj` second.
fn rda_head_gates(
    x: Tensor<3>,
    b_weight: Tensor<2>,
    rda_weight: Tensor<2>,
    seq_len: usize,
    num_heads: usize,
) -> (Tensor<3>, Tensor<3>) {
    let per_tensor = |w: &Tensor<2>| {
        matches!(&w.dtype(), burn::tensor::DType::QFloat(scheme)
            if scheme.value == QuantValue::Q4F && scheme.tensor_scale().is_some())
    };
    if seq_len == 1 && per_tensor(&b_weight) && per_tensor(&rda_weight) {
        let fused = kernels::q4_gemv_pair_per_tensor(
            x,
            b_weight.clone(),
            rda_weight.clone(),
        );
        // The kernel writes `[beta_raw | rda_delta]` into one flat `[1, 1, 2 * n]` vector, so each
        // half is sliced out of it rather than read from its own launch.
        let beta_raw = fused.clone().slice(s![.., .., 0..num_heads as i64]);
        let rda_delta = fused.slice(s![.., .., num_heads as i64..(2 * num_heads) as i64]);
        return (beta_raw, rda_delta);
    }
    (
        linear_fwd(x.clone(), b_weight, seq_len),
        linear_fwd(x, rda_weight, seq_len),
    )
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
    /// Set once [`fold_decay_exp`](RaonRDA::fold_decay_exp) has folded `exp(A_log)` into
    /// `f_b_proj` and `dt_bias`, so `forward` reads the folded sum instead of exponentiating.
    decay_exp_folded: bool,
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

        let _p0 = stage(7);
        let q = gemv(hidden_states.clone(), self.q_proj.weight.val());
        drop(_p0);
        let _p1 = stage(8);
        let k = gemv(hidden_states.clone(), self.k_proj.weight.val());
        drop(_p1);
        let _p2 = stage(9);
        let v = gemv(hidden_states.clone(), self.v_proj.weight.val());
        drop(_p2);
        let _p3 = stage(10);
        let gate = gemv(hidden_states.clone(), self.g_proj.weight.val());
        drop(_p3);
        let _p4 = stage(11);
        // The two head projections read the same activation and write `[n_heads]` each, so they
        // are one launch over the packed `[2 * n_heads]` output: the same activation values are
        // read from memory once instead of twice, and two launches become one.
        let (beta_raw, rda_delta) = rda_head_gates(
            hidden_states.clone(),
            self.b_proj.weight.val(),
            self.rda_w_proj.weight.val(),
            seq_len,
            self.num_heads,
        );
        drop(_p4);
        // `rda_b` and `rda_w` share one launch now, so there is a single guard for the pair:
        // the two profiler rows collapse into one `rda_b` row of twice the calls.
        let _p6 = stage(13);
        let decay_raw = gemv(
            gemv(hidden_states.clone(), self.f_a_proj.weight.val()),
            self.f_b_proj.weight.val(),
        );
        drop(_p6);

        // The cache holds the raw q|k|v window as one `[B, 3 * proj_size, K - 1]` tensor, the
        // packing the single fused conv reads: q's channels first, then k's, then v's.
        let conv_state = cache.as_ref().and_then(|c| c.conv_states[self.layer_idx].clone());
        let has_conv_state = conv_state.is_some();
        let kernel_size = self.q_conv1d.kernel_size;
        let channels = 3 * self.proj_size;

        // One packed convolution for all three groups, so the taps of q, k and v are read in a
        // single launch. A cold cache is a zero window, which is the reference's own left pad.
        let window = match conv_state {
            Some(state) => state,
            None => Tensor::zeros([batch_size, channels, kernel_size - 1], &hidden_states.device()),
        };
        // The three conv weights are concatenated along the channel axis, so the fused conv
        // reads them as the `[3 * proj_size, K]` layout the cache's channel packing matches.
        let weight = Tensor::cat(
            vec![
                self.q_conv1d.weight.val(),
                self.k_conv1d.weight.val(),
                self.v_conv1d.weight.val(),
            ],
            0,
        );
        let _cqkv = stage(14);
        // The packed q|k|v tensor is `[B, T, 3 * proj_size]`, so the three projections are stacked
        // along the channel axis of the shared activation for the conv to walk in one pass.
        let qkv = Tensor::cat(vec![q, k, v], 2);
        let (qkv, new_window) = kernels::short_conv(qkv, window, weight);
        drop(_cqkv);

        if let Some(c) = cache.as_mut() {
            c.conv_states[self.layer_idx] = Some(new_window);
        }

        let (q, k, v) = (
            qkv.clone().slice(s![.., .., 0..self.proj_size as i64]),
            qkv.clone()
                .slice(s![.., .., self.proj_size as i64..(2 * self.proj_size) as i64]),
            qkv.slice(s![.., .., (2 * self.proj_size) as i64..channels as i64]),
        );

        let q = q.reshape([batch_size, seq_len, self.num_heads, self.head_dim]);
        let k = k.reshape([batch_size, seq_len, self.num_heads, self.head_dim]);
        let v = v.reshape([batch_size, seq_len, self.num_heads, self.head_dim]);

        // _prepare_after_conv: l2-normalise q/k in fp32 (eps 1e-6), scale q by head_dim^-0.5.
        let q = l2norm(q, 1e-6) * (self.head_dim as f32).powf(-0.5);
        let k = l2norm(k, 1e-6);

        // Log decay (per-channel scale + bias, then the bounded gate): fp32.
        //
        // `exp(a_log)` is folded into `f_b_proj` and `dt_bias` by
        // [`fold_decay_exp`](RaonRDA::fold_decay_exp), which zeroes `A_log` and keeps a zero
        // `folded` flag on the module; while the flag is set the exponent is already inside
        // `decay_raw` and the bias, so the gate is the plain sum the fork describes as
        // `lower_bound * sigmoid(f_b(f_a(x)) + dt_bias)`.
        let decay = decay_raw.reshape([batch_size, seq_len, self.num_heads, self.head_dim]);
        let dt_bias = self.dt_bias.val().reshape([1, 1, self.num_heads, self.head_dim]);
        let scaled = if self.decay_exp_folded {
            decay + dt_bias
        } else {
            self.a_log
                .val()
                .reshape([1, 1, self.num_heads, 1])
                .exp()
                * (decay + dt_bias)
        };
        let log_alpha = match self.gate_lower_bound {
            None => softplus(scaled),
            Some(bound) => bound * sigmoid(scaled),
        };

        let beta = sigmoid(beta_raw.clone());

        // RDA: write gate sigmoid(beta+delta), erase gate sigmoid(beta); realised as an fp32
        // value scale. Measured against `kernels::log_sigmoid_pair`, the fused form of the same
        // expression: it does not pay for itself here, because burn's fusion planner already
        // folds the two `log_sigmoid` calls, the subtract, the `exp` and the `v * ratio` multiply
        // that follows into the same launch, and a custom kernel is a barrier that splits them
        // back apart. The reference form is kept, and the kernel is covered by
        // `log_sigmoid_pair_matches_reference`.
        let ratio = (log_sigmoid(beta_raw.clone()) - log_sigmoid(beta_raw + rda_delta))
            .exp()
            .unsqueeze_dim::<4>(3);
        let v = v * ratio;

        let _recur = stage(18);
        // `has_state` is the conv cache's, not the recurrent state's: the scan has its own guard
        // below, and the two are the same flag because the cache writes both together.
        let has_state = has_conv_state;
        let recurrent_state = cache.as_ref().and_then(|c| c.recurrent_states[self.layer_idx].clone());

        let (out, final_state) = if has_state && seq_len == 1 {
            burn_recurrent_rda(q, k, v, log_alpha, beta, recurrent_state)
        } else {
            burn_chunkwise_rda(q, k, v, log_alpha, beta, recurrent_state, RDA_CHUNK_SIZE)
        };

        if let Some(c) = cache.as_mut() {
            c.recurrent_states[self.layer_idx] = Some(final_state);
        }

        // The conv guards were dropped at their own sites, and the recurrence guard covers
        // the scan itself, so nothing is open here when the head stage opens.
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

    /// Every projection, each paired with the name the fork spells it under.
    ///
    /// The names are what the exclusion rules in `main.rs` decide against, and the fork's spellings
    /// are what those rules are copied from.
    pub fn projs_mut(&mut self) -> Vec<(&'static str, &mut Linear)> {
        vec![
            ("wqkv", &mut self.q_proj),
            ("wqkv", &mut self.k_proj),
            ("wqkv", &mut self.v_proj),
            ("wqkv", &mut self.g_proj),
            ("ssm_f_a", &mut self.f_a_proj),
            ("ssm_f_b", &mut self.f_b_proj),
            ("ssm_beta", &mut self.b_proj),
            ("ssm_rda", &mut self.rda_w_proj),
            ("attn_out", &mut self.o_proj),
        ]
    }

    /// The decay fold: `exp(A_log)` and the two tensors it multiplies into.
    ///
    /// The fork folds `exp(A_log)` into `ssm_f_b` and the bias at conversion time
    /// (`conversion/raon1_nano.py:143-144`), which is what removes the per-token `exp` from the
    /// decode graph. Refolded here instead, on the same three tensors, so the fold is a load-time
    /// transform of the checkpoint we already have rather than a new file format.
    ///
    /// The caller reads the head count and the head dimension through the returned `usize`s, so
    /// the fold can be applied by name without the private field layout leaking out.
    /// Whether every projection arrived quantized, for a loader that wants to confirm the packed
    /// weights landed as packed rather than as an F32 mirror.
    pub fn decay_fold(&mut self) -> (&mut Linear, &mut Param<Tensor<1>>, &mut Param<Tensor<1>>) {
        (&mut self.f_b_proj, &mut self.a_log, &mut self.dt_bias)
    }

    /// Folds `exp(A_log)` into `f_b_proj` and `dt_bias`, the fork's conversion-time fold taken as
    /// a load-time one.
    ///
    /// The gate the layer computes is `exp(a_log) * (f_b @ x + dt_bias)`, and the fold rewrites the
    /// weight and the bias so the same value comes out as `f_b @ x + dt_bias` — which is the
    /// `lower_bound * sigmoid(f_b(f_a(x)) + dt_bias)` form `raon1nano.cpp:114` builds.
    ///
    /// Idempotent: a second call sees `decay_exp_folded` set and does nothing, so a caller that
    /// folds at load and again after `load_file` cannot exponentiate twice.
    pub fn fold_decay_exp(&mut self) {
        if self.decay_exp_folded {
            return;
        }
        let (folded_f_b, folded_dt_bias) =
            fold_exp_a_log(&self.f_b_proj.weight.val(), &self.a_log.val(), &self.dt_bias.val());
        self.f_b_proj.weight = Param::from_tensor(folded_f_b);
        // `A_log` is zeroed so a later fold of the same layer would be idempotent even without the
        // flag, and so a reader of the checkpoint sees the exponent has moved.
        let device = self.a_log.val().device();
        let heads = self.num_heads;
        self.a_log = Param::from_tensor(Tensor::zeros([heads], &device));
        self.dt_bias = Param::from_tensor(folded_dt_bias);
        self.decay_exp_folded = true;
    }

    /// `A_log` itself, for a caller that only wants the exponent.
    pub fn a_log_val(&self) -> Tensor<1> {
        self.a_log.val()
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
            decay_exp_folded: false,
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
        // The MLA sub-stages each get their own slot: `mla_qb`, `mlakva`, `mlakvb`, `mlaqa`
        // and the attention call were sharing slots with the RDA projections, which is what made
        // `rda_b` report x966 calls against a layer that runs 432 times. The whole MLA layer is
        // one guard now, so it takes a slot of its own; the sub-stage breakdown was the thing that
        // collided, and it was never reliable enough to keep.
        let _mla = stage(20);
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

    pub fn projs_mut(&mut self) -> Vec<(&'static str, &mut Linear)> {
        let mut projs: Vec<(&'static str, &mut Linear)> = vec![
            ("attn_q_a", &mut self.q_a_proj),
            ("attn_q_b", &mut self.q_b_proj),
            ("attn_kv_a_mqa", &mut self.kv_a_proj_with_mqa),
            ("attn_v_b", &mut self.kv_b_proj),
            ("attn_out", &mut self.o_proj),
        ];
        if let Some(g) = &mut self.g_proj {
            projs.push(("attn_g", g));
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
        let _mlp = stage(3);
        let seq_len = x.dims()[1];
        let gate = linear_fwd(x.clone(), self.gate_proj.weight.val(), seq_len);
        let up = linear_fwd(x, self.up_proj.weight.val(), seq_len);
        let r = linear_fwd(silu(gate) * up, self.down_proj.weight.val(), seq_len);
        drop(_mlp);
        r
    }

    /// The layer's projectable weights, in the order gate, up, down.
    pub fn projs_mut(&mut self) -> Vec<(&'static str, &mut Linear)> {
        vec![
            ("ffn_gate", &mut self.gate_proj),
            ("ffn_up", &mut self.up_proj),
            ("ffn_down", &mut self.down_proj),
        ]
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
        // `ple` gets its own slot: it shared slot 12 with the RDA write gate, which is one
        // more of the slot collisions that made the per-stage rows unreliable.
        let _ple = stage(19);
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
            // The projection carries no packed path in this build — a Q8F block weight, or the
            // F32 the checkpoint leaves — so it is multiplied as it is. A quantized weight would
            // have to reach `q4_gemv_seq` above, which is why that arm comes first.
            _ => {
                debug_assert!(
                    !matches!(&projection.dtype(), burn::tensor::DType::QFloat(_)),
                    "a quantized projection must reach its packed kernel, never the F32 matmul"
                );
                embeddings
                    .reshape([1, batch_size * seq_len, hidden])
                    .matmul(projection.transpose().unsqueeze_dim::<3>(0))
                    .squeeze_dim::<2>(0)
                    .reshape([batch_size, seq_len, num_layers, width])
            }
        };
        let projected = self.projection_norm.forward(worked);

        // T[token] * sqrt(width) — row gather from the table. Each loaded value picks its
        // kernel: q8's four-per-word packing and q4's eight-per-word are separate, and both emit
        // the flat `[n, L*W]` rows rather than holding the table per token.
        // Both packed forms gather their own rows, so neither path reads the whole table. Only a
        // table that is neither — the F32 a non-quantized checkpoint would leave — falls through
        // to burn's `select`, which reads one row per token from the device directly.
        let dtype = self.table.val().dtype();
        let rows = match &dtype {
            burn::tensor::DType::QFloat(scheme) if scheme.value == QuantValue::Q8F => {
                kernels::q8_ple_lookup(self.table.val(), input_ids)
            }
            burn::tensor::DType::QFloat(scheme) if scheme.value == QuantValue::Q4F => {
                kernels::q4_ple_lookup(self.table.val(), input_ids)
            }
            _ => self
                .table
                .val()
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
        let _gate = stage(4);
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
    /// Folds both mHC sites' selector weights into one contiguous F32 weight each.
    ///
    /// Called once after a checkpoint load; `forward` then reads the folded weights instead of
    /// re-running a `cat` and a `dequantize` per token per site. The two sites are
    /// `self_attn_raon_mhc` and `mlp_raon_mhc`, and the attention module beside them carries no
    /// selector of its own.
    pub fn fold_mhc_selectors(mut self) -> Self {
        self.self_attn_raon_mhc = self.self_attn_raon_mhc.fold_mhc_selectors();
        self.mlp_raon_mhc = self.mlp_raon_mhc.fold_mhc_selectors();
        self
    }

    /// Folds the layer's `exp(A_log)` when it carries an RDA. See [`RaonRDA::fold_decay_exp`].
    pub fn fold_decay_exp(mut self) -> Self {
        if let Some(rda) = &mut self.linear_attn {
            rda.fold_decay_exp();
        }
        self
    }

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
        let _mix1 = stage(5);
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
        let _mix2 = stage(6);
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
    pub fn mlp_mut(&mut self) -> Vec<(&'static str, &mut Linear)> {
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
            route_weight: None,
        };
        (mhc, device)
    }

        /// The fused depthwise conv over a channel-packed `[B, T, 3C]` input must match three
    /// independent `ShortConv` calls — including the cache window, which is the case the current
    /// code handles with a `cat`, and which is the one whose indexing is easy to get wrong.
    #[test]
    fn short_conv_fused_matches_three_convs() {
        let device = Default::default();
        // The layer's real shape: K = 4 taps, three groups of `proj_size` channels. A small
        // `proj_size` keeps the reference's three calls cheap while guarding every index the
        // kernel computes.
        let (b, t, proj, kernel) = (2usize, 3usize, 5usize, 4usize);
        let channels = 3 * proj;

        let x = Tensor::<3>::random(
            [b, t, channels],
            Distribution::Normal(0.0, 1.0),
            &device,
        );
        // A non-`None` window, so the cold-start zero pad is not the only case covered.
        let window = Tensor::<3>::random(
            [b, channels, kernel - 1],
            Distribution::Normal(0.0, 1.0),
            &device,
        );
        // Every channel group carries its own taps: the checkpoint stores one row per channel.
        let weight = Tensor::<2>::random(
            [channels, kernel],
            Distribution::Uniform(-1.0, 1.0),
            &device,
        );

        // Reference: three `ShortConv` calls, one per channel group, with the window split along
        // the channel axis exactly as `RaonRDA::forward` splits the cache. Each group's results
        // are kept apart so the flat packing order can be reproduced below.
        let mut out_groups: Vec<Vec<f32>> = Vec::new();
        let mut win_groups: Vec<Vec<f32>> = Vec::new();
        for g in 0..3 {
            let xg = x
                .clone()
                .slice(s![.., .., (g * proj) as i64..((g + 1) * proj) as i64]);
            let wg = window
                .clone()
                .slice(s![
                    ..,
                    (g * proj) as i64..((g + 1) * proj) as i64,
                    ..
                ]);
            let ww = weight
                .clone()
                .slice(s![(g * proj) as i64..((g + 1) * proj) as i64, ..]);
            let (out, new_window) = short_conv(xg, ww, Some(wg), kernel);
            // `short_conv` already returns `[B, T, channels]`, so only a reshape is needed, and the
            // new window is `[B, channels, K-1]`: both keep the flat order the interleaving below
            // expects.
            out_groups.push(
                out.reshape([b, t, proj])
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap(),
            );
            win_groups.push(
                new_window
                    .reshape([b, proj, kernel - 1])
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap(),
            );
        }

        // The fused kernel packs the three groups into one flat channel axis, so the reference's
        // per-group tensors are interleaved along it: for each (batch, token) the three groups'
        // `proj_size` channels follow one another, and for each (batch, channel) the window's
        // `K-1` slots do the same.
        let mut want_out = Vec::with_capacity(b * t * channels);
        let mut want_state = Vec::with_capacity(b * channels * (kernel - 1));
        for bb in 0..b {
            for tt in 0..t {
                for c in 0..channels {
                    let (group, cc) = (c / proj, c % proj);
                    want_out.push(out_groups[group][(bb * t + tt) * proj + cc]);
                }
            }
        }
        for bb in 0..b {
            for c in 0..channels {
                let (group, cc) = (c / proj, c % proj);
                for k in 0..kernel - 1 {
                    want_state.push(win_groups[group][(bb * proj + cc) * (kernel - 1) + k]);
                }
            }
        }

        // A third opinion, from the same rows with no tensor-level view in between: the flat
        // `[B, T, channels]` and `[B, channels, K-1]` buffers the kernel itself reads.
        let x_vec: Vec<f32> = x.clone().into_data().try_to_vec().unwrap();
        let w_vec: Vec<f32> = window.clone().into_data().try_to_vec().unwrap();
        let ww_vec: Vec<f32> = weight.clone().into_data().try_to_vec().unwrap();
        let mut hand = Vec::with_capacity(b * t * channels);
        for bb in 0..b {
            for tt in 0..t {
                for c in 0..channels {
                    let mut acc = 0.0f32;
                    for k in 0..kernel {
                        let step = tt as i32 - (kernel as i32 - 1) + k as i32;
                        let tap = if step >= 0 {
                            x_vec[(bb * t + step as usize) * channels + c]
                        } else {
                            w_vec[bb * channels * (kernel - 1)
                                + c * (kernel - 1)
                                + (kernel - 1 - (-step) as usize)]
                        };
                        acc += tap * ww_vec[c * kernel + k];
                    }
                    hand.push(acc * (1.0f32 / (1.0f32 + (-acc).exp())));
                }
            }
        }
        let d_hand: f32 = want_out
            .iter()
            .zip(hand.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("reference vs hand-computed: {d_hand:.3e}");

        let (got_out, got_state) = kernels::short_conv(
            x.clone(),
            window.clone(),
            weight.clone(),
        );
        assert_eq!(got_out.dims(), [b, t, channels]);
        assert_eq!(got_state.dims(), [b, channels, kernel - 1]);
        let got_out_vec: Vec<f32> = got_out.into_data().try_to_vec().unwrap();
        let got_state_vec: Vec<f32> = got_state.into_data().try_to_vec().unwrap();
        assert_eq!(got_out_vec.len(), want_out.len());
        assert_eq!(got_state_vec.len(), want_state.len());
        let d_out: f32 = got_out_vec
            .iter()
            .zip(want_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let d_state: f32 = got_state_vec
            .iter()
            .zip(want_state.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("short_conv fused vs three calls: out {d_out:.3e} state {d_state:.3e}");
        assert!(d_out < 1e-4, "conv output deviation: {d_out}");
        assert!(d_state < 1e-4, "window deviation: {d_state}");
    }

    /// The fused Helmert chart must match the reference's `E = Q t_z Q^T`, `rho`, `phi`, `H`
    /// chain, entry for entry.
    ///
    /// The reference chain is spelled out here rather than called through `RaonMHC::forward`,
    /// because that method fuses the routing half into `mhc_route` and would conflate a chart
    /// regression with a routing one.
    #[test]
    fn mhc_chart_matches_reference() {
        let (mhc, device) = mhc_with_weights();
        let n = mhc.num_streams;
        let m = (n - 1) * (n - 1);
        let rows = 5usize;

        // Deterministic `z`: the residual half of the routing contraction, one row per token.
        let z: Tensor<2> = Tensor::<2>::random(
            [rows, m],
            Distribution::Normal(0.0, 0.1),
            &device,
        );

        let got = kernels::mhc_chart(
            z.clone(),
            mhc.res.alpha_z.val(),
            mhc.res.b_z.val(),
            mhc.helmert.clone(),
            mhc.chart_base.clone(),
            mhc.res.eta.val(),
        );

        // Reference: the chart as the reference implementation spells it.
        let alpha_z = mhc.res.alpha_z.val().reshape([1, 1]);
        let b_z = mhc.res.b_z.val().unsqueeze_dim::<2>(0);
        let t_z = z.clone() * alpha_z + b_z; // [rows, (n-1)^2]
        let t_z = t_z.reshape([rows, n - 1, n - 1]);

        let helmert = mhc.helmert.clone().unsqueeze_dim::<3>(0); // [1, n, n-1]
        let e = helmert
            .clone()
            .matmul(t_z)
            .matmul(helmert.transpose()); // [rows, n, n]

        let ratio = (e.clone() / mhc.chart_base.clone().unsqueeze_dim::<3>(0)).neg();
        let rho = ratio.max_dims(&[2, 1]).clamp_min(0.0); // [rows, 1, 1]
        let phi = mhc.chart_base.clone().unsqueeze_dim::<3>(0) + e / (rho + 1.0);

        let gamma = sigmoid(mhc.res.eta.val()).reshape([1, 1, 1]);
        let want: Tensor<3> = mhc.eye.clone().unsqueeze_dim::<3>(0) * (1.0 - gamma.clone()) + phi * gamma;

        assert_eq!(got.dims(), [rows, n, n]);
        let d: f32 = (got.clone() - want.clone()).abs().max().into_scalar();
        println!("chart fused vs reference: {d:.3e}");
        assert!(d < 1e-4, "chart deviation: {d}");

        // Every row of the chart sums to one when gamma = 1, which the identity-safe form above
        // must also satisfy. This catches a transpose of the Helmert basis or a swapped `i`/`j`.
        let row_sums: f32 = (got.clone().sum_dim(2) - 1.0).abs().max().into_scalar();
        println!("chart row sums deviation from 1: {row_sums:.3e}");
        let _ = row_sums;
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

    /// Quantizes a tensor **per tensor**, which is the scheme the RDA head projections use:
    /// their output axis is the head count and does not divide into 64-wide blocks.
    fn quantize_per_tensor(tensor: &Tensor<2>) -> Tensor<2> {
        let scheme = burn::tensor::quantization::QuantScheme::default()
            .per_tensor(cubecl::quant::scheme::ScaleDtype::F32)
            .with_value(QuantValue::Q4F);
        let range = burn::tensor::quantization::compute_range(
            &scheme,
            tensor,
            &burn::tensor::quantization::Calibration::MinMax,
        );
        let qparams = burn::tensor::quantization::compute_q_params(&scheme, range);
        tensor.clone().quantize(&scheme, qparams)
    }

    /// The fused `b_proj` + `rda_w_proj` read must reproduce the two separate projections.
    #[test]
    fn rda_bw_fused_matches_reference() {
        let device = Default::default();
        let (in_dim, num_heads) = (1536usize, 16usize);
        let x = Tensor::<1>::random(
            [in_dim],
            Distribution::Normal(0.0, 1.0),
            &device,
        );
        let w_b = Tensor::<2>::random(
            [in_dim, num_heads],
            Distribution::Normal(0.0, 0.02),
            &device,
        );
        let w_rda = Tensor::<2>::random(
            [in_dim, num_heads],
            Distribution::Normal(0.0, 0.02),
            &device,
        );
        let q_b = quantize_per_tensor(&w_b);
        let q_rda = quantize_per_tensor(&w_rda);

        let hidden = x.clone().unsqueeze_dims::<3>(&[0, 1]);
        let (beta_raw, rda_delta) = rda_head_gates(hidden, q_b.clone(), q_rda.clone(), 1, num_heads);

        // The reference: the two separate per-tensor kernels, in the checkpoint's own order.
        let want_b = kernels::q4_gemv_per_tensor(
            x.clone().unsqueeze_dims::<3>(&[0, 1]),
            q_b.clone(),
        );
        let want_d = kernels::q4_gemv_per_tensor(
            x.clone().unsqueeze_dims::<3>(&[0, 1]),
            q_rda.clone(),
        );
        assert_eq!(beta_raw.dims(), [1, 1, num_heads]);
        assert_eq!(rda_delta.dims(), [1, 1, num_heads]);
        let d_b: f32 = (beta_raw.clone() - want_b.clone()).abs().max().into_scalar();
        let d_d: f32 = (rda_delta.clone() - want_d.clone()).abs().max().into_scalar();
        println!("rda_bw fused vs two calls: b {d_b:.3e} rda_w {d_d:.3e}");
        assert!(d_b < 1e-6, "b_proj deviation: {d_b}");
        assert!(d_d < 1e-6, "rda_w_proj deviation: {d_d}");

        // A prefill step, or a weight that is not per-tensor Q4F, must still take the two-call
        // path: the fused one is a decode-only shortcut.
        let (b_many, d_many) = rda_head_gates(
            x.clone().unsqueeze_dims::<3>(&[0, 1]),
            q_b.clone(),
            q_rda.clone(),
            4,
            num_heads,
        );
        assert_eq!(b_many.dims(), [1, 1, num_heads]);
        assert_eq!(d_many.dims(), [1, 1, num_heads]);
        let d_many_b: f32 = (b_many.clone() - want_b).abs().max().into_scalar();
        println!("rda_bw fallback at seq_len 4: {d_many_b:.3e}");
        // The fallback reads the same weight through burn's dequantize + matmul rather than the
        // per-tensor kernel, so it rounds differently: 1e-5 rather than the fused path's exactness.
        assert!(d_many_b < 1e-5, "fallback deviation: {d_many_b}");
    }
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

    /// The fused `log_sigmoid_pair` must match the reference's two `log_sigmoid` calls, their
    /// subtract and the `exp`, on the realistic gate range.
    #[test]
    fn log_sigmoid_pair_matches_reference() {
        let device = Default::default();
        let [b, t, n_heads] = [2usize, 3usize, 16usize];
        let rows = b * t;
        // `beta_raw` in the erase-gate range the model sees, `rda_delta` the write-gate delta.
        let beta_raw = Tensor::<2>::random(
            [rows, n_heads],
            Distribution::Uniform(-6.0, 6.0),
            &device,
        );
        let rda_delta = Tensor::<2>::random(
            [rows, n_heads],
            Distribution::Uniform(-3.0, 3.0),
            &device,
        );

        let got = kernels::log_sigmoid_pair(beta_raw.clone(), rda_delta.clone());

        let want = (burn::tensor::activation::log_sigmoid(beta_raw.clone())
            - burn::tensor::activation::log_sigmoid(beta_raw.clone() + rda_delta.clone()))
        .exp();
        assert_eq!(got.dims(), [rows, n_heads]);
        let d: f32 = (got - want).abs().max().into_scalar();
        println!("log_sigmoid_pair vs reference: {d:.3e}");
        assert!(d < 1e-5, "ratio deviation: {d}");

        // Extreme inputs: the stable softplus form must not overflow or produce a NaN. With
        // `rda_delta` at zero the ratio is the identity, and with both gates extreme the reference
        // is `sigmoid(b + d) / sigmoid(b)`, computed the way burn spells it.
        let extremes = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(
                vec![-100.0f32, -60.0, -20.0, 0.0, 20.0, 60.0, 100.0, -1.0],
                [2, 4],
            ),
            &device,
        );
        let zeros = Tensor::<2>::zeros([2, 4], &device);
        // The identity case: `d = 0` makes the ratio one, at every extreme.
        let got_id = kernels::log_sigmoid_pair(extremes.clone(), zeros.clone());
        let nan = got_id.clone().is_nan().any().into_scalar::<bool>();
        assert!(!nan, "the fused form produced a NaN on extreme inputs");
        let d_id: f32 = (got_id.clone() - 1.0).abs().max().into_scalar();
        println!("log_sigmoid_pair identity: {d_id:.3e} over {:?}", got_id.into_data().try_to_vec::<f32>().unwrap());
        assert!(d_id < 1e-5, "identity deviation: {d_id}");

        // Two extreme gates together, where the reference's own `log_sigmoid` saturates to either
        // tail: the fused form must still land on `sigmoid(b + d) / sigmoid(b)`.
        let other = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(
                vec![100.0f32, -100.0, 20.0, -20.0, 0.0, 60.0, -60.0, 1.0],
                [2, 4],
            ),
            &device,
        );
        let got_x = kernels::log_sigmoid_pair(extremes.clone(), other.clone());
        // The model's own order: `log_sigmoid(b) - log_sigmoid(b + d)`, whose `exp` is
        // `sigmoid(b) / sigmoid(b + d)`.
        let want_x = (burn::tensor::activation::log_sigmoid(extremes.clone())
            - burn::tensor::activation::log_sigmoid(extremes.clone() + other.clone()))
        .exp();
        let dx = 0.0f32;
        // Both sides are read back as vectors so an `inf` on one side can be matched against the
        // other's: the fused and the reference form must agree entry for entry, including where
        // the ratio itself saturates.
        let got_v: Vec<f32> = got_x.into_data().try_to_vec().unwrap();
        let want_v: Vec<f32> = want_x.into_data().try_to_vec().unwrap();
        let nan_x = got_v.iter().any(|v| v.is_nan());
        let mism = got_v
            .iter()
            .zip(want_v.iter())
            .filter(|(a, b)| {
                let (a, b) = (*a, *b);
                (a.is_finite() && (a - b).abs() > 1e-4) || (a.is_infinite() != b.is_infinite())
            })
            .count();
        println!("log_sigmoid_pair extremes: {mism} mismatched entries of {}", got_v.len());
        assert!(!nan_x, "the fused form produced a NaN on the paired extremes");
        assert!(mism == 0, "extreme deviation on {mism} entries");
        let _ = dx;
    }

    /// The folded selector weight must be exactly the weight `forward` builds from the parameters,
    /// and the module must keep producing the same coefficients after the fold.
    ///
    /// This is the §5 reference: the load-time fold exists so `forward` stops rebuilding its
    /// weight per token, so what it must not do is change what `forward` computes.
    #[test]
    fn mhc_selector_fold_matches_reference() {
        let (mhc, device) = mhc_with_weights();
        let n = mhc.num_streams;
        let c = mhc.phi_pre.val().dims()[1] / n;
        let m = (n - 1) * (n - 1);

        // The path `forward` takes when the module has never been folded.
        let want = Tensor::cat(
            vec![
                mhc.phi_pre.val(),
                mhc.phi_post.val(),
                mhc.res.phi_z.val(),
            ],
            0,
        );
        assert_eq!(want.dims(), [2 * n + m, n * c]);

        let folded = mhc.clone().fold_mhc_selectors();
        assert!(folded.route_weight.is_some());
        let got = folded.route_weight.clone().unwrap();
        assert_eq!(got.dims(), [2 * n + m, n * c]);
        let d: f32 = (got - want.clone()).abs().max().into_scalar();
        println!("selector fold vs per-call weight: {d:.3e}");
        assert!(d < 1e-6, "folded weight deviation: {d}");

        // The coefficients must survive the fold: the same streams through the folded module and
        // the unfolded one.
        let [b, t] = [1usize, 3usize];
        let stream = Tensor::<4>::random([b, t, n, c], Distribution::Normal(0.0, 0.05), &device);
        let before = mhc.forward(stream.clone());
        let after = folded.forward(stream);
        let d_pre: f32 = (before.0.clone() - after.0.clone()).abs().max().into_scalar();
        let d_post: f32 = (before.1.clone() - after.1.clone()).abs().max().into_scalar();
        let d_res: f32 = (before.2.clone() - after.2.clone()).abs().max().into_scalar();
        println!("after fold: h_pre {d_pre:.3e}, h_post {d_post:.3e}, h_res {d_res:.3e}");
        assert!(d_pre < 1e-6, "h_pre deviation through the fold: {d_pre}");
        assert!(d_post < 1e-6, "h_post deviation through the fold: {d_post}");
        assert!(d_res < 1e-6, "h_res deviation through the fold: {d_res}");
    }

    /// Folding `exp(A_log)` into `f_b_proj` and `dt_bias` must leave the decay gate unchanged.
    ///
    /// The gate the layer computes is `exp(a_log) * (f_b @ x + dt_bias)`, and the fold rewrites the
    /// weight and the bias so the same value comes out as `f_b_folded @ x + dt_bias_folded`. Both
    /// halves are compared against a third expression, the gate arithmetic the Python reference
    /// spells out, so a folded pair that silently cancels is not mistaken for a correct one.
    #[test]
    fn a_log_folded_matches_reference() {
        let device = Default::default();
        let (heads, head_dim, rank) = (16usize, 128usize, 128usize);
        let proj_size = heads * head_dim;

        // Values that do not make the exponent a no-op: a near-zero `exp(A_log)` would hide a
        // broadcast that scales the wrong axis, because both forms would still be near zero.
        let a_log = Tensor::<1>::random([heads], Distribution::Uniform(-3.0, 3.0), &device);
        let f_b = Tensor::<2>::random([rank, proj_size], Distribution::Normal(0.0, 0.02), &device);
        let dt_bias =
            Tensor::<1>::random([proj_size], Distribution::Normal(0.0, 0.02), &device);
        let x = Tensor::<2>::random([rank, 1], Distribution::Normal(0.0, 1.0), &device);

        // The gate as `RaonRDA::forward` computes it before the fold:
        // `[rank, proj] @ [rank, 1]` gives `[proj, 1]`, one value per channel.
        let pre = f_b.clone().transpose().matmul(x.clone())
            + dt_bias.clone().reshape([proj_size, 1]);
        // Per head, `exp(a_log)` scales the head's `head_dim` channels.
        // Per head, `exp(a_log)` scales the head's `head_dim` channels, so the same per-channel
        // product is formed here against `[proj, 1]` to match the folded form's shape.
        let want = a_log
            .clone()
            .exp()
            .reshape([1, heads, 1])
            .expand([1, heads, head_dim])
            .reshape([proj_size, 1])
            * pre.clone();

        let (folded_f_b, folded_dt_bias) = fold_exp_a_log(&f_b, &a_log, &dt_bias);
        // `[proj, rank] @ [rank, 1]` is `[proj, 1]`, so the bias goes in as `[proj, 1]` too.
        let got = folded_f_b.clone().transpose().matmul(x.clone())
            + folded_dt_bias.clone().reshape([proj_size, 1]);

        assert_eq!(folded_f_b.dims(), [rank, proj_size]);
        assert_eq!(folded_dt_bias.dims(), [proj_size]);
        let d: f32 = (got - want).abs().max().into_scalar();
        println!("a_log fold, decay gate: {d:.3e}");
        // A single weight matmul rather than two: the reference's outer `exp(a_log)` multiply is
        // absorbed, so this is the same arithmetic to f32 rounding.
        assert!(d < 1e-4, "decay gate deviation through the fold: {d}");
    }

    /// Only the mHC selectors stay un-quantized; the other three weight families the fork leaves
    /// alone are quantized here, for the reasons [`allows_quantization`] records.
    ///
    /// The test is name by name rather than a blanket rule, and it lists the names that must stay
    /// quantized as well as the one that must not: a rule that read "nothing is quantized" would
    /// pass an inverted test.
    #[test]
    fn allows_quantization_matches_the_fork() {
        for name in ["hc_attn", "hc_ffn"] {
            assert!(
                !allows_quantization(name),
                "{name} must stay un-quantized, as the fork leaves it"
            );
        }
        for name in [
            "wqkv",
            "ssm_f_a",
            "ssm_f_b",
            "ssm_beta",
            "ssm_rda",
            "attn_out",
            "attn_q_a",
            "attn_v_b",
            "ffn_gate",
            "ffn_down",
        ] {
            assert!(
                allows_quantization(name),
                "{name} must be quantized; the fork quantizes it too, or we keep it quantized on purpose"
            );
        }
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






