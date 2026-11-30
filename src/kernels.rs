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


/// The Q4 counterpart of [`q8_embedding_lookup_kernel`].
///
/// Its weights are [`QuantValue::Q4F`] packed, so the layout differs in three places:
/// * **eight** values live in a `u32` word rather than four, each a 4-bit field
/// * the values of *every* row precede the scales, rather than each row carrying its own
/// * a row covers `dim / 8` words rather than `dim / 4`
///
/// [`QuantValue::Q4F`]: cubecl::quant::scheme::QuantValue::Q4F
#[cube(launch)]
fn q4_embedding_lookup_kernel(
    table: &Tensor<u32>,      // [vocab_size * dim / 8] packed Q4F words, flat
    ids: &Tensor<i32>,        // [n]
    scales: &Tensor<f32>,     // [vocab_size * dim / 64], behind every row's values
    output: &mut Tensor<f32>, // [n, dim]
    #[comptime] dim: usize,   // dim
) {
    let pos = ABSOLUTE_POS;
    if pos < output.len() {
        let row = pos / dim;
        let col = pos % dim;
        let id = ids[row];
        // Q4F: eight 4-bit values per word, so a row is dim / 8 words wide.
        let words_per_row = dim / 8;
        let word_idx = usize::cast_from(id) * words_per_row + col / 8;
        let word = table[word_idx];
        // col 0 -> 0 shift, col 1 -> 4, ... col 7 -> 28.
        let shift = u32::cast_from(col % 8) * 4u32;
        // Four bits, so the mask is 0xF. The field is sign-extended by lifting it into the top
        // nibble and arithmetically shifting back, which `as i8` does for us.
        let raw = ((word >> shift) & 15u32) as u8;
        let signed = ((raw << 4) as i8) >> 4;
        // The scales sit behind the whole value block, one per 64-wide block of a row, so the
        // row stride is `dim / 64` — the same index arithmetic the q8 kernel uses.
        let scale_idx = usize::cast_from(id) * (dim / 64) + col / 64;
        output[pos] = f32::cast_from(signed) * scales[scale_idx];
    }
}

/// The Q4 counterpart of [`q8_gemv_kernel`]. See [`q4_embedding_lookup_kernel`] for the layout
/// notes; the scale index is the only other difference, since a weight is `[in_dim, out_dim]`
/// and each of its `out_dim / 64` blocks of a row carries one scale.
#[cube(launch)]
fn q4_gemv_kernel(
    hidden_states: &Tensor<f32>, // [in_dim]
    weights: &Tensor<u32>,       // [in_dim, out_dim / 8] packed Q4F words
    scales: &Tensor<f32>,        // [in_dim, out_dim / 64]
    output: &mut Tensor<f32>,    // [out_dim]
    #[comptime] in_dim: usize,
    #[comptime] out_dim: usize,
) {
    let pos = ABSOLUTE_POS;
    if pos >= output.len() {
        terminate!()
    }
    let shift = u32::cast_from(pos % 8) * 4u32;
    let col = pos / 8; // Q4F: 8 units per word
    let words_per_row = out_dim / 8;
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
            let raw = ((word >> shift) & 15u32) as u8;
            let signed = ((raw << 4) as i8) >> 4;
            let scale_idx = row * num_scales + scale_col;
            acc += f32::cast_from(signed) * hidden_states[row] * scales[scale_idx];
        }
    }
    output[pos] = acc;
}

/// A Q4F GEMV over a **per-tensor** quantized weight.
///
/// [`q4_gemv_kernel`] indexes one F32 scale per 64-wide block, which is what a `per_block([64])`
/// scheme stores. The RDA head projections `b_proj` / `rda_w_proj` are quantized per tensor instead
/// — their output axis is the head count, 16, too narrow to divide into 64-wide blocks — so a
/// whole weight carries a single scale and there is no scale index to compute. The packing of the
/// values is identical; only the scale lookup disappears.
///
/// The weight is `[in_dim, out_dim]` and the activation `[in_dim]`, output `[out_dim]`, the same
/// orientation as [`q4_gemv_kernel`].
#[cube(launch)]
fn q4_gemv_per_tensor_kernel(
    hidden_states: &Tensor<f32>, // [in_dim]
    weights: &Tensor<u32>,        // [in_dim, out_dim / 8] packed Q4F words
    scale: &Tensor<f32>,        // [1], the one scale
    output: &mut Tensor<f32>,     // [out_dim]
    #[comptime] in_dim: usize,
    #[comptime] out_dim: usize,
) {
    let pos = ABSOLUTE_POS;
    if pos >= out_dim {
        terminate!()
    }
    let shift = u32::cast_from(pos % 8) * 4u32;
    let col = pos / 8; // Q4F: 8 units per word
    let words_per_row = out_dim / 8;
    let mut acc = 0.0f32;
    let u = 8usize;
    for blk in 0..(in_dim / u) {
        #[unroll]
        for j in 0..u {
            let row = blk * u + j;
            let word_idx = row * words_per_row + col;
            let word = weights[word_idx];
            let raw = ((word >> shift) & 15u32) as u8;
            let signed = ((raw << 4) as i8) >> 4;
            acc += f32::cast_from(signed) * hidden_states[row];
        }
    }
    // One scale for the whole weight, applied once at the end.
    output[pos] = acc * scale[0];
}

/// The Q4 counterpart of [`q8_gemv_partial_sum_kernel`].
#[cube(launch)]
fn q4_gemv_partial_sum_kernel(
    hidden_states: &Tensor<f32>, // [in_dim]
    weights: &Tensor<u32>,       // [in_dim, out_dim / 8] packed Q4F words
    scales: &Tensor<f32>,        // [in_dim, out_dim / 64]
    output: &mut Tensor<f32>,    // [num_splits, out_dim]
    #[comptime] in_dim: usize,
    #[comptime] out_dim: usize,
    #[comptime] num_splits: usize,
) {
    let pos = usize::cast_from(CUBE_POS_X * 256 + UNIT_POS); // 0..out_dim-1, the output idx
    if pos >= out_dim {
        terminate!()
    }
    let split = usize::cast_from(CUBE_POS_Y);

    let chunk_size = in_dim / num_splits;
    let row_start = chunk_size * split;

    let words_per_row = out_dim / 8;
    let mut acc = 0.0f32;
    let num_scales = out_dim / 64;

    let shift = u32::cast_from(pos % 8) * 4u32;
    let col = pos / 8; // Q4F
    let scale_col = pos / 64;
    let u = 8usize;
    for blk in 0..(chunk_size / u) {
        #[unroll]
        for j in 0..u {
            let i = row_start + blk * u + j;
            let word_idx = words_per_row * i + col;
            let word = weights[word_idx];
            let raw = ((word >> shift) & 15u32) as u8;
            let signed = ((raw << 4) as i8) >> 4;
            let scale_idx = i * num_scales + scale_col;
            acc += f32::cast_from(signed) * hidden_states[i] * scales[scale_idx];
        }
    }

    output[out_dim * split + pos] = acc;
}

/// The Q4 counterpart of [`q8_gemv_sum_reduction_kernel`]: the reduction over split
/// partials, which is dtype-agnostic because every split holds dequantized f32.
#[cube(launch)]
fn q4_gemv_sum_reduction_kernel(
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

/// A Q4 GEMV over a **whole sequence** rather than a single row: the prefill analogue of
/// [`q4_gemv_partial_sum_kernel`].
///
/// Its weights are `[out_dim, in_dim]` — the checkpoint layout — so the contraction runs down the
/// weight's columns while the output axis runs down its rows. Each row is `in_dim / 8` packed Q4F
/// words and `in_dim / 64` scales, and the activation is `[1, rows, in_dim]` with an output of
/// `[1, rows, out_dim]`. burn's own quantized matmul cannot be reached here: it asks for more
/// shared memory than this device has, so this kernel reads the packed weight directly and never
/// dequantizes it into a full buffer.
#[cube(launch)]
fn q4_gemv_seq_kernel(
    hidden_states: &Tensor<f32>, // [rows, in_dim]
    weights: &Tensor<u32>,       // [out_dim, in_dim / 8] packed Q4F words
    scales: &Tensor<f32>,        // [out_dim, in_dim / 64]
    output: &mut Tensor<f32>,    // [rows, out_dim]
    #[comptime] in_dim: usize,
    #[comptime] out_dim: usize,
) {
    let pos = usize::cast_from(CUBE_POS_X * 256 + UNIT_POS); // 0..out_dim-1
    if pos >= out_dim {
        terminate!()
    }
    let row = usize::cast_from(CUBE_POS_Y); // 0..rows-1

    // The contraction is over the weight's columns, so a 64-wide block has one scale.
    let words_per_row = in_dim / 8;
    let num_scales = in_dim / 64;

    let mut acc = 0.0f32;
    for i in 0..in_dim {
        // `pos` indexes the weight's rows (the output axis) and `i` its columns.
        let word_idx = words_per_row * pos + i / 8;
        let shift = u32::cast_from(i % 8) * 4u32;
        let word = weights[word_idx];
        let raw = ((word >> shift) & 15u32) as u8;
        let signed = ((raw << 4) as i8) >> 4;
        let scale_idx = pos * num_scales + i / 64;
        acc += f32::cast_from(signed) * hidden_states[row * in_dim + i] * scales[scale_idx];
    }

    output[row * out_dim + pos] = acc;
}

/// The Q4 counterpart of [`q8_lm_head_kernel`].
#[cube(launch)]
fn q4_lm_head_kernel(
    hidden_states: &Tensor<f32>, // [dim]
    embeddings: &Tensor<u32>,    // [vocab_size * dim / 8] packed Q4F words, flat
    scales: &Tensor<f32>,        // [vocab_size * dim / 64]
    output: &mut Tensor<f32>,    // [vocab_size]
    #[comptime] dim: usize,
) {
    let plane_dim = usize::cast_from(PLANE_DIM);
    let lane = usize::cast_from(UNIT_POS_PLANE);
    let row = ABSOLUTE_POS / plane_dim;
    if row >= output.len() {
        terminate!()
    }
    let words_per_row = dim / 8; // Q4F
    let scales_per_row = dim / 64;

    let mut acc = 0.0f32;
    for k in 0..(dim / plane_dim) {
        let col = k * plane_dim + lane;
        let word_idx = words_per_row * row + col / 8;
        let shift = u32::cast_from(col % 8) * 4u32;
        let word = embeddings[word_idx];
        let raw = ((word >> shift) & 15u32) as u8;
        let signed = ((raw << 4) as i8) >> 4;
        let scale_idx = row * scales_per_row + col / 64;
        let scale = scales[scale_idx];
        acc += f32::cast_from(signed) * hidden_states[col] * scale;
    }
    let total = plane_sum(acc);
    if lane == 0 {
        output[row] = total;
    }
}

/// The mHC selector's routing coefficients, in one launch.
///
/// Replaces the whole `RaonMHC::forward` pre-chart chain: the `cat` of three QFloat parameters,
/// the dequantize, the RMS scale's `square/mean/sqrt/recip`, the `[N, n*C] x [n*C, 2n+(n-1)^2]`
/// contraction, the scale multiply and the two `sigmoid` gates.
///
/// Burn issues those as ~9 separate kernels, and the tensor involved is
/// `[(2n + (n-1)^2), n * C] = [17, 6144]` — small enough that every launch is pure overhead. This
/// kernel walks the *weights* as plain F32 (the caller widens them once), contracts straight from
/// the flattened stream, and applies the scale and the gates in registers.
///
/// The Helmert chart half of `RaonMHC::forward` (E, rho, phi, H) is left in burn: it works on
/// `[N, n, n]` tensors, where the matmuls are useful work rather than launch overhead.
#[cube(launch)]
fn mhc_route_kernel(
    stream: &Tensor<f32>,      // [N, n * C] flattened selector input
    weight: &Tensor<f32>,      // [(2n + (n-1)^2), n * C], widened
    alpha_pre: &Tensor<f32>,   // [1]
    alpha_post: &Tensor<f32>,  // [1]
    b_pre: &Tensor<f32>,       // [n]
    b_post: &Tensor<f32>,      // [n]
    post_factor: &Tensor<f32>, // [1]
    eps: &Tensor<f32>,             // [1]
    out_h_pre: &mut Tensor<f32>,   // [N, n]
    out_h_post: &mut Tensor<f32>,  // [N, n]
    out_z: &mut Tensor<f32>,       // [N, 2n + (n-1)^2]
    #[comptime] n: usize,
    #[comptime] hidden: usize,
    #[comptime] n_out: usize, // 2n + (n-1)^2
) {
    let pos = ABSOLUTE_POS;
    let rows = out_h_pre.len() / n;
    if pos >= rows * n_out {
        terminate!()
    }
    let row = pos / n_out;
    let col = pos % n_out;

    // The RMS scale of the flattened selector input: one reciprocal per row.
    let base = row * n * hidden;
    let mut sum_sq = 0.0f32;
    for i in 0..(n * hidden) {
        let v = stream[base + i];
        sum_sq += v * v;
    }
    let inv = 1.0f32 / (sum_sq / (n * hidden) as f32 + eps[0]).sqrt();

    // The contraction: the weight's `col` row dotted with the stream.
    let w_base = col * n * hidden;
    let mut acc = 0.0f32;
    for i in 0..(n * hidden) {
        acc += weight[w_base + i] * stream[base + i];
    }
    let z = acc * inv;

    // The gates, and z passed through for the caller's chart stage.
    if col < n {
        let zz = z * alpha_pre[0] + b_pre[col];
        out_h_pre[row * n + col] = 1.0f32 / (1.0f32 + (-zz).exp());
    } else if col < 2 * n {
        let zz = z * alpha_post[0] + b_post[col - n];
        out_h_post[row * n + (col - n)] =
            (1.0f32 / (1.0f32 + (-zz).exp())) * post_factor[0];
    }
    out_z[pos] = z;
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
    #[fusion(meta=|table: &TensorSpec, ids: &TensorSpec| {
        let n = ids.shape.num_elements();
        let [_v, dim] = table.shape.dims::<2>();
        TensorSpec::new(Shape::from([n, dim]), DType::F32)
    })]
    fn q4_embedding_lookup(table: QuantizedTensor<Self>, ids: IntTensor<Self>) -> FloatTensor<Self>;
    #[fusion(meta=|table: &TensorSpec, ids: &TensorSpec| {
        let n = ids.shape.num_elements();
        let [_v, dim] = table.shape.dims::<2>();
        TensorSpec::new(Shape::from([n, dim]), DType::F32)
    })]
    fn q4_ple_lookup(table: QuantizedTensor<Self>, ids: IntTensor<Self>) -> FloatTensor<Self>;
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
    fn q4_gemv(
        hidden_states: FloatTensor<Self>,
        weights: QuantizedTensor<Self>,
    ) -> FloatTensor<Self>;
    #[fusion(meta=|_hidden_states: &TensorSpec, weights: &TensorSpec| {
        let [_in_dim, out_dim] = weights.shape.dims::<2>();
        TensorSpec::new(Shape::from([out_dim]), DType::F32)
    })]
    fn q4_gemv_partial_sum(
        hidden_states: FloatTensor<Self>,
        weights: QuantizedTensor<Self>,
    ) -> FloatTensor<Self>;

    /// A Q4F GEMV over a **per-tensor** quantized weight. See [`q4_gemv_per_tensor_kernel`].
    ///
    /// The RDA head projections `b_proj` / `rda_w_proj` are the only weights with this scheme:
    /// their output axis is the head count, 16, so they cannot be quantized per 64-wide block.
    #[fusion(meta=|_hidden_states: &TensorSpec, weights: &TensorSpec| {
        let [_in_dim, out_dim] = weights.shape.dims::<2>();
        TensorSpec::new(Shape::from([out_dim]), DType::F32)
    })]
    fn q4_gemv_per_tensor(
        hidden_states: FloatTensor<Self>,
        weights: QuantizedTensor<Self>,
    ) -> FloatTensor<Self>;
    #[fusion(meta=|hidden_states: &TensorSpec, weights: &TensorSpec| {
        // The weight is `[out_dim, in_dim]` and the activation `[1, rows, in_dim]`.
        let [out_dim, in_dim] = weights.shape.dims::<2>();
        let rows = hidden_states.shape.num_elements() / in_dim;
        TensorSpec::new(Shape::from([rows * out_dim]), DType::F32)
    })]
    fn q4_gemv_seq(
        hidden_states: FloatTensor<Self>,
        weights: QuantizedTensor<Self>,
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

    #[fusion(meta=|stream: &TensorSpec, weight: &TensorSpec, _alpha_pre: &TensorSpec, _alpha_post: &TensorSpec, _b_pre: &TensorSpec, _b_post: &TensorSpec, _post_factor: &TensorSpec, _eps: &TensorSpec| {
        // One spec per output, in declaration order: `h_pre [rows, n]`, `h_post [rows, n]` and
        // `z [rows, n_out]`. The weight is `[n_out, n * C]`, so its column axis is the flattened
        // selector width and divides the activation's element count into rows.
        let [n_out, n_c] = weight.shape.dims::<2>();
        let rows = stream.shape.num_elements() / n_c;
        // `_b_pre` is `[n]`, so its element count is the stream count and the gate shapes are
        // recoverable without a plain argument.
        let _n_b_pre = _b_pre.shape.num_elements();
        (
            TensorSpec::new(Shape::from([rows, _n_b_pre]), DType::F32),
            TensorSpec::new(Shape::from([rows, _n_b_pre]), DType::F32),
            TensorSpec::new(Shape::from([rows, n_out]), DType::F32),
        )
    })]
    fn mhc_route(
        stream: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        alpha_pre: FloatTensor<Self>,
        alpha_post: FloatTensor<Self>,
        b_pre: FloatTensor<Self>,
        b_post: FloatTensor<Self>,
        post_factor: FloatTensor<Self>,
        eps: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);


    #[fusion(meta=|_hidden_states: &TensorSpec, embeddings: &TensorSpec|{
        let [vocab_size, _dim] = embeddings.shape.dims::<2>();
        TensorSpec::new(Shape::from([vocab_size]), DType::F32)
    })]
    fn q8_lm_head(
        hidden_states: FloatTensor<Self>,
        embeddings: QuantizedTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta=|_hidden_states: &TensorSpec, embeddings: &TensorSpec|{
        let [vocab_size, _dim] = embeddings.shape.dims::<2>();
        TensorSpec::new(Shape::from([vocab_size]), DType::F32)
    })]
    fn q4_lm_head(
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

    fn q4_embedding_lookup(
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

        q4_embedding_lookup_kernel::launch(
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

    fn q4_ple_lookup(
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

        let output = Self::float_empty(Shape::from([n, row_width]), &device, FloatDType::F32);
        let num_elements = (n * row_width) as u32;
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static(num_elements.div_ceil(cube_dim.x), 1, 1);

        q4_embedding_lookup_kernel::launch(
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

    fn q4_gemv(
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

        q4_gemv_kernel::launch(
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

    fn q4_gemv_partial_sum(
        hidden_states: FloatTensor<Self>,
        weights: QuantizedTensor<Self>,
    ) -> FloatTensor<Self> {
        let (values, scales) = weights.quantized_handles().expect("weights must be QFloat");
        let client = values.client.clone();
        let device = values.device.clone();

        // Same split formula as the q8 kernel: the 2-D dispatch lands one row of partials per
        // split, and the reduction over splits is what folds them back into one row.
        let [in_dim, out_dim] = weights.shape().dims::<2>();
        let num_splits = (25_000 / out_dim).clamp(1, (in_dim / 80).max(1));
        let output =
            Self::float_empty(Shape::from([num_splits, out_dim]), &device, FloatDType::F32);
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count =
            CubeCount::Static((out_dim as u32).div_ceil(cube_dim.x), num_splits as u32, 1);

        q4_gemv_partial_sum_kernel::launch(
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

        q4_gemv_sum_reduction_kernel::launch(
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

    /// A Q4F GEMV over a **per-tensor** quantized weight.
    ///
    /// `quantized_handles` splits the buffer into a values handle and a scale handle whatever
    /// the scheme, so a `per_tensor` weight arrives as a `[1]` scale and the kernel reads it as
    /// one float rather than indexing per block.
    fn q4_gemv_per_tensor(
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

        q4_gemv_per_tensor_kernel::launch(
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
    fn q4_gemv_seq(
        hidden_states: FloatTensor<Self>,
        weights: QuantizedTensor<Self>,
    ) -> FloatTensor<Self> {
        let (values, scales) = weights.quantized_handles().expect("weights must be QFloat");
        let client = values.client.clone();
        let device = values.device.clone();

        // The weight is `[out_dim, in_dim]` and the activation `[1, rows, in_dim]`, so the
        // contraction axis and the row count both come from the activation's own inner dim.
        let [out_dim, _weight_in_dim] = weights.shape().dims::<2>();
        let [batch, rows, in_dim] = hidden_states.shape().dims::<3>();
        let _ = batch;
        let output = Self::float_empty(Shape::from([rows * out_dim]), &device, FloatDType::F32);
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static(
            (out_dim as u32).div_ceil(cube_dim.x),
            rows as u32,
            1,
        );

        q4_gemv_seq_kernel::launch(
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

    /// The mHC selector, fused into one launch. See [`mhc_route_kernel`].
    ///
    /// `stream` is the flattened `[N * n * C]` selector input and `weight` the already-widened
    /// `[(2n + (n-1)^2), n * C]` routing weight. Returns `h_pre [N, n]`, `h_post [N, n]` and the raw
    /// `z [N, 2n + (n-1)^2]` that the caller's Helmert chart stage consumes; the chart itself is
    /// left to burn.
    fn mhc_route(
        stream: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        alpha_pre: FloatTensor<Self>,
        alpha_post: FloatTensor<Self>,
        b_pre: FloatTensor<Self>,
        b_post: FloatTensor<Self>,
        post_factor: FloatTensor<Self>,
        eps: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let client = stream.client.clone();
        let device = stream.device.clone();

        // `stream` is flat `[N * n * C]` and the routing weight is `[n_out, n * C]`.
        let [n_out, n_c] = weight.shape().dims::<2>();
        // The stream count is the one piece of geometry no tensor names directly, but `b_pre`
        // is `[n]` — one bias per stream — and the per-stream width follows.
        let [num_streams] = b_pre.shape().dims::<1>();
        let hidden = n_c / num_streams;
        let rows = stream.shape().num_elements() / n_c;

        let h_pre = Self::float_empty(Shape::from([rows, num_streams]), &device, FloatDType::F32);
        let h_post = Self::float_empty(Shape::from([rows, num_streams]), &device, FloatDType::F32);
        let z = Self::float_empty(Shape::from([rows, n_out]), &device, FloatDType::F32);

        // One thread per routing row: each walks the whole `n * C` contraction itself.
        let units = (rows * n_out) as u32;
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static(units.div_ceil(cube_dim.x), 1, 1);

        mhc_route_kernel::launch(
            &client,
            cube_count,
            cube_dim,
            stream.into_tensor_arg(),
            weight.into_tensor_arg(),
            alpha_pre.into_tensor_arg(),
            alpha_post.into_tensor_arg(),
            b_pre.into_tensor_arg(),
            b_post.into_tensor_arg(),
            post_factor.into_tensor_arg(),
            eps.into_tensor_arg(),
            h_pre.clone().into_tensor_arg(),
            h_post.clone().into_tensor_arg(),
            z.clone().into_tensor_arg(),
            num_streams,
            hidden,
            n_out,
        );

        (h_pre, h_post, z)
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

    fn q4_lm_head(
        hidden_states: FloatTensor<Self>,
        embeddings: QuantizedTensor<Self>,
    ) -> FloatTensor<Self> {
        let (values, scales) = embeddings
            .quantized_handles()
            .expect("Embeddings must be Q4F quantized!");
        let client = values.client.clone();
        let device = values.device.clone();
        let [vocab_size, dim] = embeddings.shape().dims::<2>();
        let output = Self::float_empty(Shape::from([vocab_size]), &device, FloatDType::F32);

        //let num_units = vocab_size * 64;
        let plane_size = (client.properties().hardware.plane_size_max as usize).max(1);
        let num_units = vocab_size * plane_size;
        let cube_dim = CubeDim::new_3d(256, 1, 1);
        let cube_count = CubeCount::Static((num_units as u32).div_ceil(cube_dim.x), 1, 1);

        q4_lm_head_kernel::launch(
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

/// The Q4 counterpart of [`q8_embedding_lookup`], for `QuantValue::Q4F` tables.
///
/// Its weights are packed eight values per `u32` word, and the scales sit behind the whole value
/// block rather than per row, which is what the q8 kernel's address arithmetic assumes differently.
pub fn q4_embedding_lookup(
    embeddings: burn::Tensor<2>,
    input_ids: burn::Tensor<2, burn::tensor::Int>,
) -> burn::Tensor<2> {
    let out = <Dispatch as CustomKernels>::q4_embedding_lookup(
        embeddings.into_dispatch(),
        input_ids.into_dispatch(),
    );
    burn::Tensor::<2>::from_dispatch(out)
}

/// The Q4 counterpart of [`q8_ple_lookup`], for `QuantValue::Q4F` tables.
pub fn q4_ple_lookup(
    table: burn::Tensor<2>,
    input_ids: burn::Tensor<2, burn::tensor::Int>,
) -> burn::Tensor<2> {
    let out = <Dispatch as CustomKernels>::q4_ple_lookup(
        table.into_dispatch(),
        input_ids.into_dispatch(),
    );
    burn::Tensor::<2>::from_dispatch(out)
}

/// The Q4 counterpart of [`q8_gemv`].
pub fn q4_gemv(
    hidden_states: burn::Tensor<3>,
    weights: burn::Tensor<2>,
) -> burn::Tensor<3> {
    let out = <Dispatch as CustomKernels>::q4_gemv(
        hidden_states.squeeze_dims::<1>(&[0, 1]).into_dispatch(),
        weights.into_dispatch(),
    );
    burn::Tensor::<1>::from_dispatch(out).unsqueeze_dims::<3>(&[0, 1])
}

/// The Q4 counterpart of [`q8_gemv_partial_sum`]: same split-and-reduce shape as the q8 path —
/// a 2-D dispatch over (out_dim, num_splits), then a reduction that adds the partials.
pub fn q4_gemv_partial_sum(
    hidden_states: burn::Tensor<3>,
    weights: burn::Tensor<2>,
) -> burn::Tensor<3> {
    let out = <Dispatch as CustomKernels>::q4_gemv_partial_sum(
        hidden_states.squeeze_dims::<1>(&[0, 1]).into_dispatch(),
        weights.into_dispatch(),
    );
    burn::Tensor::<1>::from_dispatch(out).unsqueeze_dims::<3>(&[0, 1])
}

/// A Q4F GEMV over a **per-tensor** quantized weight, for the single decode token.
///
/// The weights that reach this path are quantized per tensor rather than per 64-wide block, so
/// they carry a single scale instead of one per block. `q4_gemv_partial_sum` and friends assume
/// the block layout, which is why this is a separate path rather than a branch inside them.
pub fn q4_gemv_per_tensor(
    hidden_states: burn::Tensor<3>,
    weights: burn::Tensor<2>,
) -> burn::Tensor<3> {
    let out = <Dispatch as CustomKernels>::q4_gemv_per_tensor(
        hidden_states.squeeze_dims::<1>(&[0, 1]).into_dispatch(),
        weights.into_dispatch(),
    );
    burn::Tensor::<1>::from_dispatch(out).unsqueeze_dims::<3>(&[0, 1])
}

/// The Q4 counterpart of [`q8_lm_head`].
/// The Q4 counterpart of `linear_fwd`'s prefill matmul, for a whole sequence of activations.
///
/// The weight is `[out_dim, in_dim]` — the checkpoint layout — so the contraction runs down the
/// weight's columns while the output axis runs down its rows.
pub fn q4_gemv_seq(
    hidden_states: burn::Tensor<3>,
    weights: burn::Tensor<2>,
) -> burn::Tensor<3> {
    // The weight is `[out_dim, in_dim]`, and the activation `[1, rows, in_dim]`.
    let out_dim = weights.dims()[0];
    let rows = hidden_states.dims()[1];
    let out = <Dispatch as CustomKernels>::q4_gemv_seq(
        hidden_states.into_dispatch(),
        weights.into_dispatch(),
    );
    // The kernel emits one flat [rows * out_dim] matrix; the caller wants [1, rows, out_dim].
    burn::Tensor::<1>::from_dispatch(out).reshape([1, rows, out_dim])
}

pub fn q4_lm_head(
    hidden_states: burn::Tensor<3>,
    embeddings: burn::Tensor<2>,
) -> burn::Tensor<3> {
    let out = <Dispatch as CustomKernels>::q4_lm_head(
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

/// The mHC selector, as a burn-side wrapper around [`mhc_route_kernel`].
///
/// Takes the streams as `[B, T, n, C]` and the already-widened routing weight
/// `[(2n + (n-1)^2), n * C]`, and returns the same three tensors the reference's pre-chart stage
/// produces: `h_pre` and `h_post` as `[N, n]` and the raw routing coefficients `z` as
/// `[N, 2n + (n-1)^2]` for the Helmert chart that follows.
pub fn mhc_route(
    stream: burn::Tensor<4>,
    weight: burn::Tensor<2>,
    alpha_pre: burn::Tensor<1>,
    alpha_post: burn::Tensor<1>,
    b_pre: burn::Tensor<1>,
    b_post: burn::Tensor<1>,
    post_factor: burn::Tensor<1>,
    eps: burn::Tensor<1>,
) -> (burn::Tensor<2>, burn::Tensor<2>, burn::Tensor<2>) {
    let [batch_size, seq_len, num_streams, hidden] = stream.dims();
    let rows = batch_size * seq_len;
    let n_out = weight.dims()[0];

    // The kernel reads the streams through one flat `[rows * n * C]` axis and writes flat outputs,
    // which the caller reshapes to `[rows, n]` and `[rows, n_out]`.
    let (h_pre, h_post, z) = <Dispatch as CustomKernels>::mhc_route(
        stream.reshape([rows * num_streams * hidden]).into_dispatch(),
        weight.into_dispatch(),
        alpha_pre.into_dispatch(),
        alpha_post.into_dispatch(),
        b_pre.into_dispatch(),
        b_post.into_dispatch(),
        post_factor.into_dispatch(),
        eps.into_dispatch(),
    );
    (
        burn::Tensor::<2>::from_dispatch(h_pre).reshape([rows, num_streams]),
        burn::Tensor::<2>::from_dispatch(h_post).reshape([rows, num_streams]),
        burn::Tensor::<2>::from_dispatch(z).reshape([rows, n_out]),
    )
}
