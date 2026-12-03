use burn::{
    Tensor,
    module::{Module, ModuleMapper, Param, ParamId},
    tensor::{
        Device, Distribution, Int,
        quantization::{
            Calibration, QuantScheme, QuantValue, ScaleDtype, compute_q_params, compute_range,
        },
        s,
    },
};
use raon_nano::{
    model::TextModelConfig,
    text_config::get_text_config,
    text_modules::Cache,
};

struct RandomizeWeights<'a> {
    device: &'a Device,
}

impl ModuleMapper for RandomizeWeights<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let shape = param.dims();
        let dist = if D == 1 {
            Distribution::Normal(1.0, 0.05)
        } else {
            Distribution::Normal(0.0, 0.05)
        };
        Param::initialized(
            ParamId::new(),
            Tensor::<D>::random(shape, dist, self.device),
        )
    }
}

#[test]
fn fused_decode_kernels_match_burn_reference() {
    let device = Device::wgpu(Default::default());
    let mut cfg = get_text_config();
    cfg.hidden_size = 128;
    cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 2; // layer 0: RDA (1-based 1), layer 1: MLA (1-based 2)
    cfg.rda_config.rda_layers = vec![1];
    cfg.rda_config.mla_layers = vec![2];
    cfg.rda_config.num_heads = 2;
    cfg.rda_config.head_dim = 64;
    cfg.rda_decay_rank = 16;
    cfg.num_attention_heads = 2;
    cfg.q_lora_rank = 64;
    cfg.kv_lora_rank = 64;
    cfg.qk_nope_head_dim = 32;
    cfg.qk_rope_head_dim = 32;
    cfg.v_head_dim = 32;
    cfg.per_layer_embedding_dim = 64;
    cfg.vocab_size = 64;

    let model = TextModelConfig::new(cfg.num_streams()).init(&cfg, &device);
    let mut mapper = RandomizeWeights { device: &device };
    let mut model = model.map(&mut mapper);

    let scheme = QuantScheme::default()
        .per_block([64], ScaleDtype::F32)
        .with_value(QuantValue::Q8F);

    let emb = Tensor::<2>::random(
        [cfg.vocab_size, cfg.hidden_size],
        Distribution::Normal(0.0, 0.1),
        &device,
    );
    let emb_q = emb.clone().quantize(
        &scheme,
        compute_q_params(&scheme, compute_range(&scheme, &emb, &Calibration::MinMax)),
    );
    model.embed_tokens.weight = Param::from_tensor(emb_q);

    let ple_cols = cfg.num_hidden_layers * cfg.per_layer_embedding_dim;
    let ple = Tensor::<2>::random(
        [cfg.vocab_size, ple_cols],
        Distribution::Normal(0.0, 0.1),
        &device,
    );
    let ple_q = ple.clone().quantize(
        &scheme,
        compute_q_params(&scheme, compute_range(&scheme, &ple, &Calibration::MinMax)),
    );
    model.per_layer_inputs.table = Param::from_tensor(ple_q);

    let prompt =
        Tensor::<1, Int>::from_ints([1, 5, 12, 3].as_slice(), &device).unsqueeze_dim::<2>(0);
    let next_tok = Tensor::<1, Int>::from_ints([7].as_slice(), &device).unsqueeze_dim::<2>(0);

    // Path A: `batch_size == 1, seq_len == 1` -> runs all fused CubeCL decode kernels
    let mut cache_fast = Cache::new(cfg.num_hidden_layers);
    let _ = model.forward(prompt.clone(), None, Some(&mut cache_fast));
    let out_fast = model.forward(next_tok, None, Some(&mut cache_fast));

    // Path B: `batch_size == 1, seq_len == 2` (`[7, 0]`) -> bypasses `seq_len == 1` fused decode
    // kernels and executes pure Burn reference math; causal masking keeps position 0 identical!
    let mut cache_ref = Cache::new(cfg.num_hidden_layers);
    let _ = model.forward(prompt, None, Some(&mut cache_ref));
    let next_two = Tensor::<1, Int>::from_ints([7, 0].as_slice(), &device).unsqueeze_dim::<2>(0);
    let out_ref = model
        .forward(next_two, None, Some(&mut cache_ref))
        .slice(s![0..1, 0..1, ..]);

    let max_diff = (out_fast - out_ref).abs().max().into_scalar::<f32>();
    println!("max_diff between fused decode kernels and Burn reference = {max_diff:.6}");
    assert!(max_diff < 1e-3, "decode kernel divergence: {max_diff}");
}




fn run_prefill_parity(use_mla: bool) -> f32 {
    let device = Device::wgpu(Default::default());
    let mut cfg = get_text_config();
    cfg.hidden_size = 128;
    cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 1;
    if use_mla {
        cfg.rda_config.rda_layers = vec![];
        cfg.rda_config.mla_layers = vec![1];
    } else {
        cfg.rda_config.rda_layers = vec![1];
        cfg.rda_config.mla_layers = vec![];
    }
    cfg.rda_config.num_heads = 2;
    cfg.rda_config.head_dim = 64;
    cfg.rda_decay_rank = 16;
    cfg.num_attention_heads = 2;
    cfg.q_lora_rank = 64;
    cfg.kv_lora_rank = 64;
    cfg.qk_nope_head_dim = 32;
    cfg.qk_rope_head_dim = 32;
    cfg.v_head_dim = 32;
    cfg.per_layer_embedding_dim = 64;
    cfg.vocab_size = 64;

    let model = TextModelConfig::new(cfg.num_streams()).init(&cfg, &device);
    let mut mapper = RandomizeWeights { device: &device };
    let mut model = model.map(&mut mapper);

    let scheme = QuantScheme::default()
        .per_block([64], ScaleDtype::F32)
        .with_value(QuantValue::Q8F);

    let emb = Tensor::<2>::random(
        [cfg.vocab_size, cfg.hidden_size],
        Distribution::Normal(0.0, 0.1),
        &device,
    );
    let emb_q = emb.clone().quantize(
        &scheme,
        compute_q_params(&scheme, compute_range(&scheme, &emb, &Calibration::MinMax)),
    );
    model.embed_tokens.weight = Param::from_tensor(emb_q);

    let ple_cols = cfg.num_hidden_layers * cfg.per_layer_embedding_dim;
    let ple = Tensor::<2>::random(
        [cfg.vocab_size, ple_cols],
        Distribution::Normal(0.0, 0.1),
        &device,
    );
    let ple_q = ple.clone().quantize(
        &scheme,
        compute_q_params(&scheme, compute_range(&scheme, &ple, &Calibration::MinMax)),
    );
    model.per_layer_inputs.table = Param::from_tensor(ple_q);

    let tokens = [1i32, 5, 12, 3, 7, 9, 2, 14];
    let seq_tensor = Tensor::<1, Int>::from_ints(tokens.as_slice(), &device).unsqueeze_dim::<2>(0);

    let mut cache_prefill = Cache::new(cfg.num_hidden_layers);
    let out_prefill = model.forward(seq_tensor, None, Some(&mut cache_prefill));

    let mut cache_seq = Cache::new(cfg.num_hidden_layers);
    let mut out_steps = Vec::with_capacity(tokens.len());
    for &tok in &tokens {
        let t = Tensor::<1, Int>::from_ints([tok].as_slice(), &device).unsqueeze_dim::<2>(0);
        out_steps.push(model.forward(t, None, Some(&mut cache_seq)));
    }
    let out_seq = Tensor::cat(out_steps, 1);

    (out_prefill - out_seq).abs().max().into_scalar::<f32>()
}

#[test]
fn prefill_matches_sequential_decode() {
    let rda_diff = run_prefill_parity(false);
    let mla_diff = run_prefill_parity(true);
    println!("RDA-only prefill vs sequential max_diff = {rda_diff:.6}");
    println!("MLA-only prefill vs sequential max_diff = {mla_diff:.6}");
    assert!(rda_diff < 1e-3, "RDA prefill divergence: {rda_diff}");
    assert!(mla_diff < 1e-3, "MLA prefill divergence: {mla_diff}");
}
