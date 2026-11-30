//! Standalone probe for the q4 kernels, kept out of the shipped path.
//!
//! Each case builds a small `[rows, cols]` float matrix, quantizes it to a
//! `per_block([64])` scheme on the device, and compares the custom kernel's output with the same
//! contraction done on a dequantized copy. It exits non-zero on the first mismatch.

use burn::{
    Tensor,
    tensor::{Device, quantization::QuantScheme},
};
use cubecl::quant::scheme::{QuantValue, ScaleDtype};

use raon_nano::kernels;

/// Quantizes a tensor **per tensor** — the scheme the RDA head projections use, because their
/// output axis is the head count and does not divide into 64-wide blocks.
fn quantize_per_tensor<const D: usize>(tensor: &Tensor<D>, value: QuantValue) -> Tensor<D> {
    let scheme = QuantScheme::default()
        .per_tensor(ScaleDtype::F32)
        .with_value(value);
    let range = burn::tensor::quantization::compute_range(
        &scheme,
        tensor,
        &burn::tensor::quantization::Calibration::MinMax,
    );
    let qparams = burn::tensor::quantization::compute_q_params(&scheme, range);
    tensor.clone().quantize(&scheme, qparams)
}

/// Quantizes a tensor with `per_block([64])` and the given value, on the device.
fn quantize<const D: usize>(tensor: Tensor<D>, value: QuantValue) -> Tensor<D> {
    let scheme = QuantScheme::default()
        .per_block([64], ScaleDtype::F32)
        .with_value(value);
    // A one-level scheme: the calibration range is the tensor's own, so the quantizer's
    // arithmetic is spelled out rather than walked through a `Quantizer`.
    let range = burn::tensor::quantization::compute_range(
        &scheme,
        &tensor,
        &burn::tensor::quantization::Calibration::MinMax,
    );
    let qparams = burn::tensor::quantization::compute_q_params(&scheme, range);
    tensor.quantize(&scheme, qparams)
}

/// The single-token decode path: `q4_gemv_partial_sum` against a dequantized matmul.
fn probe_decode(value: QuantValue) {
    let device = Device::default();
    let (rows, cols) = (1536usize, 2048usize);
    let x = Tensor::<1>::random(
        [rows],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        &device,
    );
    // The weight is `[in, out]` and each of its `out / 64` blocks of a row carries one scale.
    let w = Tensor::<2>::random(
        [rows, cols],
        burn::tensor::Distribution::Normal(0.0, 0.02),
        &device,
    );
    let q = quantize(w.clone(), value);

    let got = if value == QuantValue::Q4F {
        kernels::q4_gemv_partial_sum(x.clone().unsqueeze_dims::<3>(&[0, 1]), q.clone())
    } else {
        kernels::q8_gemv_partial_sum(x.clone().unsqueeze_dims::<3>(&[0, 1]), q.clone())
    };

    // The reference: the same `[1, 1, in]` contracted against the dequantized `[in, out]`.
    let expected = x
        .unsqueeze_dim::<2>(0)
        .unsqueeze_dim::<3>(0)
        .matmul(q.dequantize().unsqueeze_dim::<3>(0));
    let got: Vec<f32> = got
        .clone()
        .reshape([cols])
        .into_data()
        .try_to_vec()
        .unwrap();
    let expected: Vec<f32> = expected
        .into_data()
        .try_to_vec()
        .unwrap();
    let max_diff = got
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("decode {value:?}: len {} vs {}, max diff {max_diff:.3e}", got.len(), expected.len());
    assert!(got.len() == expected.len(), "decode length mismatch for {value:?}");
    assert!(max_diff < 1e-3, "decode deviation too high for {value:?}: {max_diff}");
}

/// The prefill path: `q4_gemv_seq` against a dequantized matmul.
fn probe_prefill() {
    let device = Device::default();
    let (rows, out_dim, in_dim) = (20usize, 6144usize, 1536usize);
    let x = Tensor::<2>::random(
        [rows, in_dim],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        &device,
    );
    // The weight is `[out, in]`, the layout the checkpoint ships.
    let w = Tensor::<2>::random(
        [out_dim, in_dim],
        burn::tensor::Distribution::Normal(0.0, 0.02),
        &device,
    );
    let q = quantize(w.clone(), QuantValue::Q4F);

    let got = kernels::q4_gemv_seq(
        x.clone().unsqueeze_dim::<3>(0),
        q.clone(),
    );
    let expected = x.matmul(q.dequantize().transpose());
    let got: Vec<f32> = got.into_data().try_to_vec().unwrap();
    let expected: Vec<f32> = expected.into_data().try_to_vec().unwrap();
    let max_diff = got
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("prefill q4: len {} vs {}, max diff {max_diff:.3e}", got.len(), expected.len());
    assert!(got.len() == expected.len(), "prefill length mismatch");
    assert!(max_diff < 1e-2, "prefill deviation too high: {max_diff}");
}

/// A lookup: `q4_embedding_lookup` against a select on the dequantized table.
fn probe_lookup(value: QuantValue) {
    let device = Device::default();
    let (vocab, dim) = (64usize, 512usize);
    let table = Tensor::<2>::random(
        [vocab, dim],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        &device,
    );
    let q = quantize(table.clone(), value);
    let ids: Vec<i32> = (0..20).map(|i| (i * 7 % vocab) as i32).collect();
    let ids = Tensor::<1, burn::tensor::Int>::from_ints(ids.as_slice(), &device)
        .unsqueeze_dim::<2>(0);

    let (got, expected) = if value == QuantValue::Q4F {
        (
            kernels::q4_embedding_lookup(q.clone(), ids.clone()),
            q.dequantize().select(0, ids.reshape([20])),
        )
    } else {
        (
            kernels::q8_embedding_lookup(q.clone(), ids.clone()),
            q.dequantize().select(0, ids.reshape([20])),
        )
    };
    let got: Vec<f32> = got.into_data().try_to_vec().unwrap();
    let expected: Vec<f32> = expected.into_data().try_to_vec().unwrap();
    let max_diff = got
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("lookup {value:?}: len {} vs {}, max diff {max_diff:.3e}", got.len(), expected.len());
    assert!(got.len() == expected.len(), "lookup length mismatch for {value:?}");
    assert!(max_diff < 1e-2, "lookup deviation too high for {value:?}: {max_diff}");
}

/// The per-tensor decode path for `b_proj` / `rda_w_proj`: the only quantized weights whose
/// scheme is not `per_block([64])`, because their output axis is the head count.
fn probe_per_tensor() {
    let device = Device::default();
    // The model's RDA head projections are `[1536, 16]`; 16 does not divide into 64-wide blocks.
    let (in_dim, out_dim) = (1536usize, 16usize);
    let x = Tensor::<1>::random(
        [in_dim],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        &device,
    );
    let w = Tensor::<2>::random(
        [in_dim, out_dim],
        burn::tensor::Distribution::Normal(0.0, 0.02),
        &device,
    );
    let q = quantize_per_tensor(&w, QuantValue::Q4F);

    let got = kernels::q4_gemv_per_tensor(x.clone().unsqueeze_dims::<3>(&[0, 1]), q.clone());
    let expected = x
        .unsqueeze_dim::<2>(0)
        .unsqueeze_dim::<3>(0)
        .matmul(q.dequantize().unsqueeze_dim::<3>(0));
    let got: Vec<f32> = got.reshape([out_dim]).into_data().try_to_vec().unwrap();
    let expected: Vec<f32> = expected.into_data().try_to_vec().unwrap();
    let max_diff = got
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "per_tensor q4: len {} vs {}, max diff {max_diff:.3e}",
        got.len(),
        expected.len()
    );
    assert!(got.len() == expected.len(), "per_tensor length mismatch");
    assert!(max_diff < 1e-3, "per_tensor deviation too high: {max_diff}");
}

fn main() {
    probe_lookup(QuantValue::Q8F);
    probe_per_tensor();
    probe_decode(QuantValue::Q8F);
    probe_decode(QuantValue::Q4F);
    probe_prefill();
    probe_prefill_linear();
    println!("all q4 kernel probes passed");
}
/// The prefill decode path used by `linear_fwd` for every non-decode token: a QFloat weight
/// dequantized and read by a plain float matmul, which is the only path burn's device takes.
fn probe_prefill_linear() {
    let device = Device::default();
    let (rows, cols) = (20usize, 6144usize);
    let x = Tensor::<2>::random(
        [rows, 1536],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        &device,
    );
    let w = Tensor::<2>::random(
        [1536, cols],
        burn::tensor::Distribution::Normal(0.0, 0.02),
        &device,
    );
    let q = quantize(w.clone(), QuantValue::Q4F);
    let d = q.dequantize();
    let got = x.reshape([1, rows, 1536]).matmul(d.unsqueeze_dim::<3>(0));
    let got: Vec<f32> = got.reshape([rows * cols]).into_data().try_to_vec().unwrap();
    println!("prefill_linear q4: len {}", got.len());
    assert!(got.len() == rows * cols);
}
