use std::{io::Write, time::Instant};

use burn::{
    Tensor,
    module::{Module, Param, Quantizer},
    tensor::{
        DType, Device, Int, IndexingUpdateOp,
        quantization::{Calibration, QuantScheme, ScaleDtype},
    },
};
use burn_pack::Tensor as PackTensor;
use burn_store::{
    FloatCastAdapter, ModuleAdapter, ModuleContext, ModuleSnapshot, PyTorchToBurnAdapter,
    SafetensorsStore,
};
use cubecl::quant::scheme::QuantValue;
use raon_nano::{
    kernels, model::TextForCausalLMConfig, text_config::get_text_config, text_modules::Cache,
};
use tokenizers::Tokenizer;



/// Special tokens of `chat_template.jinja` (ChatML markers, looked up in the tokenizer).
/// Written as escape sequences so the bytes on disk are unambiguous.
const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";

fn main() {
    // _quantize_and_save();
    chat();
}


//---------GPU SAMPLER Start-------
/// sample_next_token Helper Function
/// They pull the 1D logits tensor ([vocab_size]) to the GPU, penalize recently generated tokens, apply 
/// temperature + Top-P filtering, and return a [1, 1] Int tensor on device:
struct SamplingConfig {
    temperature: f32,
    top_k: usize,
    top_p: f32,
   // rep_penalty: f32,
    presence_penalty: f32,
    penalty_window: usize,
}

fn next_rand_f32(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 40) as f32 / (1u64 << 24) as f32
}

fn sample_next_token_gpu(
    mut logits: Tensor<1>,
    generated: &[u32],
    device: &Device,
    rng_state: &mut u64,
    cfg: &SamplingConfig,
) -> Tensor<2, Int> {
    // 1. GPU Additive Presence Penalty (`logits[id] -= presence_penalty` for seen tokens)
    if !generated.is_empty() && cfg.presence_penalty != 0.0 && cfg.penalty_window > 0 {
        let mut seen = std::collections::HashSet::with_capacity(cfg.penalty_window);
        let recent_ids: Vec<i32> = generated
            .iter()
            .rev()
            .take(cfg.penalty_window)
            .filter(|&&id| seen.insert(id))
            .map(|&id| id as i32)
            .collect();

        if !recent_ids.is_empty() {
            let count = recent_ids.len();
            let indices = Tensor::<1, Int>::from_ints(recent_ids.as_slice(), device);
            let deltas = Tensor::<1>::full([count], -cfg.presence_penalty, device);
            logits = logits.scatter(0, indices, deltas, IndexingUpdateOp::Add);
        }
    }

  /*  // 1. GPU Repetition Penalty over recent window
    if !generated.is_empty() && cfg.rep_penalty != 1.0 && cfg.rep_window > 0 {
        let mut seen = std::collections::HashSet::with_capacity(cfg.rep_window);
        let recent_ids: Vec<i32> = generated
            .iter()
            .rev()
            .take(cfg.rep_window)
            .filter(|&&id| seen.insert(id))
            .map(|&id| id as i32)
            .collect();

        if !recent_ids.is_empty() {
            let indices = Tensor::<1, Int>::from_ints(recent_ids.as_slice(), device);
            let vals = logits.clone().gather(0, indices.clone());
            let pos_mask = vals.clone().greater_elem(0.0);
            let penalized = vals
                .clone()
                .div_scalar(cfg.rep_penalty)
                .mask_where(pos_mask.bool_not(), vals.clone().mul_scalar(cfg.rep_penalty));
            logits = logits.scatter(0, indices, penalized - vals, IndexingUpdateOp::Add);
        }
    }
*/
       // 2. Fast Greedy Path (uses your custom CubeCL argmax kernel directly on GPU)
    if cfg.temperature <= 0.0 || cfg.top_k == 1 {
        return kernels::argmax(logits).reshape([1, 1]);
    }

    // 3. GPU Temperature Scaling + Top-K Reduction (shrinks 259k vocab -> 64 items on GPU)
    let vocab_len = logits.dims()[0];
    let k = cfg.top_k.max(1).min(vocab_len);
    let scaled = logits.div_scalar(cfg.temperature);
    let (topk_vals, topk_ids) = scaled.topk_with_indices(k, 0);

    // Pull only K floats + K ints (512 bytes) to CPU for exact Top-P nucleus sampling
    let vals: Vec<f32> = topk_vals.into_data().try_to_vec::<f32>().unwrap();
    let ids: Vec<i32> = topk_ids.into_data().try_to_vec::<i32>().unwrap();

    // 4. Softmax over top-K candidates
    let max_val = vals.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut candidates: Vec<(i32, f32)> = ids
        .into_iter()
        .zip(vals.into_iter())
        .map(|(id, v)| (id, (v - max_val).exp()))
        .collect();

    let sum_exp: f32 = candidates.iter().map(|(_, p)| *p).sum();
    for (_, p) in &mut candidates {
        *p /= sum_exp;
    }

    // 5. Top-P (Nucleus) Filtering
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if cfg.top_p < 1.0 {
        let mut cumulative = 0.0;
        let mut cutoff = candidates.len();
        for (i, (_, p)) in candidates.iter().enumerate() {
            cumulative += *p;
            if cumulative >= cfg.top_p {
                cutoff = i + 1;
                break;
            }
        }
        candidates.truncate(cutoff);
    }

    // 6. Multinomial Draw
    let total_p: f32 = candidates.iter().map(|(_, p)| *p).sum();
    let mut r = next_rand_f32(rng_state) * total_p;
    let mut chosen = candidates[0].0;
    for (id, p) in candidates {
        r -= p;
        if r <= 0.0 {
            chosen = id;
            break;
        }
    }

    Tensor::<1, Int>::from_ints([chosen].as_slice(), device).unsqueeze_dim::<2>(0)
}



//---------GPU SAMPLER END--------
/// sample_next_token Helper Function
/// They pull the 1D logits tensor ([vocab_size]) to the CPU, penalize recently generated tokens, apply 
/// temperature + Top-P filtering, and return a [1, 1] Int tensor on device:
/*fn next_rand_f32(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 40) as f32 / (1u64 << 24) as f32
}

fn sample_next_token(
    logits_1d: Tensor<1>,
    generated: &[u32],
    device: &Device,
    rng_state: &mut u64,
    temperature: f32,
    top_p: f32,
    rep_penalty: f32,
) -> Tensor<2, Int> {
    let mut logits: Vec<f32> = logits_1d.into_data().to_vec().unwrap();

    // 1. Apply repetition penalty over the last 128 generated tokens
    let mut seen = std::collections::HashSet::new();
    for &id in generated.iter().rev().take(128) {
        if seen.insert(id) {
            let idx = id as usize;
            if idx < logits.len() {
                if logits[idx] > 0.0 {
                    logits[idx] /= rep_penalty;
                } else {
                    logits[idx] *= rep_penalty;
                }
            }
        }
    }

    // 2. Greedy fallback if temperature <= 0.0
    if temperature <= 0.0 {
        let best_idx = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as i32)
            .unwrap_or(0);
        return Tensor::<1, Int>::from_ints([best_idx].as_slice(), device).unsqueeze_dim::<2>(0);
    }

    // 3. Temperature scaling + Softmax
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, ((l - max_logit) / temperature).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| p).sum();
    for (_, p) in &mut probs {
        *p /= sum;
    }

    // 4. Top-P (nucleus) filtering
    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut cumulative = 0.0;
    let mut cutoff = probs.len();
    for (i, (_, p)) in probs.iter().enumerate() {
        cumulative += p;
        if cumulative >= top_p {
            cutoff = i + 1;
            break;
        }
    }
    probs.truncate(cutoff);

    // 5. Sample from the truncated distribution
    let total_p: f32 = probs.iter().map(|(_, p)| p).sum();
    let mut r = next_rand_f32(rng_state) * total_p;
    let mut chosen = probs[0].0 as i32;
    for (idx, p) in probs {
        r -= p;
        if r <= 0.0 {
            chosen = idx as i32;
            break;
        }
    }

    Tensor::<1, Int>::from_ints([chosen].as_slice(), device).unsqueeze_dim::<2>(0)
}


*/

/// Commands:
/// /reset => fresh conversation
/// /exit  => quit
fn chat() {
    let device = Device::wgpu(Default::default());
    println!("Initializing raon-1-nano Text Model (chat)");
    let max_output_tokens = 1024;

    let config = get_text_config();
    let model = TextForCausalLMConfig::new().init(&config, &device);
    let model = model.load_file("./model.bpk");
    println!("Loading tokenizer...");
    let tokenizer = Tokenizer::from_file("tokenizer.json").expect("Failed to load tokenizer.json");

    let im_end_id: u32 = tokenizer
        .token_to_id(IM_END)
        .expect("tokenizer must contain the end marker");
    let eos_ids: Vec<u32> = config
        .eos_token_ids
        .iter()
        .map(|&id| id as u32)
        .collect();
    let stop = |id: u32| id == im_end_id || eos_ids.contains(&id);

    println!("raon-1-nano chat - up to {max_output_tokens} new tokens per reply.");
    println!("Commands: /reset (new conversation), /exit (quit)");
    println!("Sampler:  /params, /temp <f32>, /pres <f32>, /top_p <f32>, /top_k <usize>");
    println!("Thinking:  /think");

    let system = "You are a helpful assistant.";
    let mut cache = Cache::new(config.num_hidden_layers);
    let mut turns = 0usize;
    let mut total_tokens = 0usize;
    let mut rng_state: u64 = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
        | 1;

      let mut sampler = SamplingConfig {
        temperature: 0.1,
        top_k: 64,
        top_p: 0.95,
        presence_penalty: 1.5,
       // rep_penalty: 1.12,
        penalty_window: 256,
    };
        let mut enable_thinking = true;

    loop {
        let mut line = String::new();
        print!("\nYou > ");
        std::io::stdout().flush().unwrap();
        if std::io::stdin().read_line(&mut line).unwrap_or(0) == 0 {
            break; // EOF
        }
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
               match text {
            "/exit" | "/quit" | "exit" | "quit" => break,
            "/reset" => {
                cache = Cache::new(config.num_hidden_layers);
                turns = 0;
                total_tokens = 0;
                println!("(conversation reset)");
                continue;
            }
                       "/params" => {
                println!(
                    "(temp={}, top_k={}, top_p={}, presence_penalty={}, penalty_window={}, thinking={})",
                    sampler.temperature,
                    sampler.top_k,
                    sampler.top_p,
                    sampler.presence_penalty,
                    sampler.penalty_window,
                    enable_thinking
                );
                continue;
            }
            "/think" => {
                enable_thinking = !enable_thinking;
                println!("(enable_thinking = {enable_thinking})");
                continue;
            }
            s if s.starts_with("/think ") => {
                match s["/think ".len()..].trim().to_lowercase().as_str() {
                    "on" | "true" | "1" => {
                        enable_thinking = true;
                        println!("(enable_thinking = true)");
                    }
                    "off" | "false" | "0" => {
                        enable_thinking = false;
                        println!("(enable_thinking = false)");
                    }
                    _ => println!("(usage: /think [on|off|true|false])"),
                }
                continue;
            }

            
            s if s.starts_with("/temp ") => {
                if let Ok(t) = s["/temp ".len()..].trim().parse::<f32>() {
                    sampler.temperature = t.max(0.0);
                    println!("(temperature = {})", sampler.temperature);
                } else {
                    println!("(invalid float, e.g. /temp 0.7)");
                }
                continue;
            }
            s if s.starts_with("/pres ") => {
                if let Ok(r) = s["/pres ".len()..].trim().parse::<f32>() {
                    sampler.presence_penalty = r.max(1.0);
                    println!("(presence_penalty = {})", sampler.presence_penalty);
                } else {
                    println!("(invalid float, e.g. /pres 1.12)");
                }
                continue;
            }
            s if s.starts_with("/top_p ") => {
                if let Ok(p) = s["/top_p ".len()..].trim().parse::<f32>() {
                    sampler.top_p = p.clamp(0.01, 1.0);
                    println!("(top_p = {})", sampler.top_p);
                } else {
                    println!("(invalid float, e.g. /top_p 0.9)");
                }
                continue;
            }
            s if s.starts_with("/top_k ") => {
                if let Ok(k) = s["/top_k ".len()..].trim().parse::<usize>() {
                    sampler.top_k = k.max(1);
                    println!("(top_k = {})", sampler.top_k);
                } else {
                    println!("(invalid integer, e.g. /top_k 64)");
                }
                continue;
            }
            _ => {}
        }

     

        // ChatML SFT protocol of `chat_template.jinja`, text-only assistant turns.
             // enable_thinking = false;
      let assistant_prefix = if enable_thinking {
          "<think>\n"
      } else {
          "<think>\n\n</think>\n\n"
      };

      let turn = if turns == 0 {
          format!(
              "{IM_START}system\n{system}{IM_END}\n{IM_START}user\n{text}{IM_END}\n{IM_START}assistant\n{assistant_prefix}"
          )
      } else {
          format!("{IM_START}user\n{text}{IM_END}\n{IM_START}assistant\n{assistant_prefix}")
      };


        let encoding = tokenizer.encode(turn.as_str(), false).unwrap();
        let ids_i32: Vec<i32> = encoding.get_ids().iter().map(|&x| x as i32).collect();
        let seq_len = ids_i32.len();
        total_tokens += seq_len;

        let input_ids =
            Tensor::<1, Int>::from_ints(ids_i32.as_slice(), &device).unsqueeze_dim::<2>(0);
        // Prefill scores every position; the next token is the last row's argmax.
       
     /*   let logits = model.forward(input_ids, None, Some(&mut cache));
        let vocab_size = logits.dims()[2];
        let last_logits = logits
            .slice([0..1, (seq_len - 1)..seq_len, 0..vocab_size])
            .reshape([vocab_size]);
        let mut next_token = sample_next_token(
            last_logits,
            &[],
            &device,
            &mut rng_state,
            temperature,
            top_p,
            rep_penalty,
        );*/
        //GPU SAMPLING FIRST DRAFT//
    /*            let logits = model.forward(input_ids, None, Some(&mut cache));
        let vocab_size = logits.dims()[2];
        let last_logits = logits
            .slice([0..1, (seq_len - 1)..seq_len, 0..vocab_size])
            .reshape([vocab_size]);
        let mut next_token = kernels::argmax(last_logits).reshape([1, 1]);
       */ 
        //
              let logits = model.forward(input_ids, None, Some(&mut cache));
      let vocab_size = logits.dims()[2];
      let last_logits = logits
          .slice([0..1, (seq_len - 1)..seq_len, 0..vocab_size])
          .reshape([vocab_size]);
      let mut next_token =
          sample_next_token_gpu(last_logits, &[], &device, &mut rng_state, &sampler);



        // Fold the prefill graph before decoding: the fused kernel keeps its intermediate buffers
        // alive, and the decode step needs room for its own.
        device.sync().unwrap();

        print!("raon: ");
        std::io::stdout().flush().unwrap();

        let gen_start = Instant::now();
        let mut produced = 0usize;
        let mut generated: Vec<u32> = Vec::new();
        let mut printed_chars = 0usize;

        for _ in 0..max_output_tokens {
            let token_id: u32 =
                next_token.clone().into_data().try_to_vec::<i32>().unwrap()[0] as u32;
            if stop(token_id) {
                break;
            }
            generated.push(token_id);

            let decoded = tokenizer.decode(&generated, true).unwrap();
            let mut new_text: String = decoded.chars().skip(printed_chars).collect();
            if new_text.ends_with('\u{FFFD}') {
                new_text.pop();
                printed_chars = decoded.chars().count() - 1;
            } else {
                printed_chars = decoded.chars().count();
            }
            if !new_text.is_empty() {
                print!("{new_text}");
                std::io::stdout().flush().unwrap();
            }
            produced += 1;
            total_tokens += 1;

           // let logits = model.forward(next_token.clone(), None, Some(&mut cache));

            // next_token = logits.argmax(2).reshape([1, 1]);
           // next_token = kernels::argmax(logits.squeeze_dims(&[0, 1])).reshape([1, 1]);
        
    /*                let logits = model.forward(next_token.clone(), None, Some(&mut cache));
            let logits_1d = logits.squeeze_dims(&[0, 1]);
            next_token = sample_next_token(
                logits_1d,
                &generated,
                &device,
                &mut rng_state,
                temperature,
                top_p,
                rep_penalty,
            ); */
            
                                     let logits = model.forward(next_token.clone(), None, Some(&mut cache));
          let logits_1d = logits.squeeze_dims(&[0, 1]);
          next_token = sample_next_token_gpu(
              logits_1d,
              &generated,
              &device,
              &mut rng_state,
              &sampler,
          );



        }

        let tail: String = tokenizer
            .decode(&generated, true)
            .unwrap()
            .chars()
            .skip(printed_chars)
            .collect();
        print!("{tail}");
        std::io::stdout().flush().unwrap();

        // Close the assistant turn so the next user turn stays a single sequence.
        let im_end_t = Tensor::<1, Int>::from_ints([im_end_id as i32].as_slice(), &device)
            .unsqueeze_dim::<2>(0);
        model.forward(im_end_t, None, Some(&mut cache));
        total_tokens += 1;

        println!();
        let secs = gen_start.elapsed().as_secs_f64();
        let speed = if secs > 0.0 {
            produced as f64 / secs
        } else {
            0.0
        };
        println!("[{produced} tok, {speed:.1} tok/s, ctx ~{total_tokens} tok]");
        turns += 1;
    }
}

/// Casts BF16 checkpoint tensors to F32 on the host, before the parameter is created.
///
/// The stdlib [`FloatCastAdapter`] defers the conversion into a closure it hands over, so the
/// half-precision source stays alive next to its full-precision copy. The per-layer embedding
/// table is 3 GiB in BF16 and 6 GiB in F32, and on a GPU that shares system memory holding both is
/// one table-sized allocation too many. Reading and converting the bytes up front lets the source
/// go.
#[derive(Debug, Clone)]
pub struct HostCastAdapter;

impl ModuleAdapter for HostCastAdapter {
    fn adapt(&self, tensor: PackTensor, _ctx: ModuleContext<'_>) -> PackTensor {
        if tensor.dtype != DType::BF16 {
            return tensor;
        }
        // Read the bytes now, on the host, and hand over a fresh F32 `TensorData`.
        let data = burn_store::bridge::into_data(tensor).expect("shard bytes must be readable");
        let raw = data.as_bytes();
        let shape = data.shape().clone();

        // The per-layer input table is the one weight too large to build an F32 copy of on a GPU
        // that shares system memory: [vocab, L * width] is 6 GiB of F32, so it is quantized to Q8F
        // right here, while only the BF16 source is resident.
        if shape.len() == 2 && shape[1] == PLE_ROW_WIDTH {
            return _pack_q8f_table(raw, shape);
        }

        // bf16 -> f32 is a 16-bit left shift of the same bit pattern.
        let floats: Vec<u8> = raw
            .chunks_exact(2)
            .flat_map(|pair| {
                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                f32::from_bits((bits as u32) << 16).to_le_bytes()
            })
            .collect();
        PackTensor::new(
            String::new(),
            DType::F32,
            shape,
            Some(0),
            burn_pack::Bytes::from_bytes_vec(floats),
        )
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// `num_layers * per_layer_embedding_dim`, the row width of the PLE table.
///
/// Matches `config.json`'s 24 layers times the 256-wide per-layer embedding, and identifies the
/// table among the checkpoint's tensors so the adapter can quantize it in place.
const PLE_ROW_WIDTH: usize = 24 * 256;

/// Quantizes the PLE table on the host and hands over the Q8F bytes the lookup kernel reads.
///
/// One `per_block([64])` block per 64 consecutive columns of a row: the block's scale is its
/// largest absolute value divided by 127, and each value becomes `round(v / scale)` clamped to
/// the signed 8-bit range. The values pack four to a `u32`, little-endian first, and the scales
/// follow as f32 — the layout `QuantizedBytes` writes.
fn _pack_q8f_table(raw: &[u8], shape: burn::tensor::Shape) -> PackTensor {
    let rows = shape[0];
    let cols = shape[1];
    let blocks_per_row = cols / 64;

    // Values come back as BF16 here; widen to f32 while reading, one row at a time, so no whole
    // F32 table is ever built.
    let mut packed: Vec<u32> = Vec::with_capacity(rows * cols / 4);
    let mut scales: Vec<f32> = Vec::with_capacity(rows * blocks_per_row);
    let mut word_chunks: Vec<[u8; 4]> = Vec::with_capacity(cols / 4);

    for row in 0..rows {
        let base = row * cols * 2; // 2 bytes per BF16 element
        word_chunks.clear();
        for block in 0..blocks_per_row {
            let mut max_abs = 0f32;
            let start = base + block * 64 * 2;
            let values: Vec<f32> = (0..64)
                .map(|i| {
                    let p = &raw[start + i * 2..start + i * 2 + 2];
                    let bits = u16::from_le_bytes([p[0], p[1]]);
                    f32::from_bits((bits as u32) << 16)
                })
                .collect();
            for v in &values {
                max_abs = max_abs.max(v.abs());
            }
            // `scale` is the largest value the block can hold divided by the top of the i8 range.
            let scale = max_abs / 127.0;
            scales.push(scale);
            for chunk in values.chunks_exact(4) {
                let bytes: [u8; 4] = [
                    _quantize_i8(chunk[0], scale),
                    _quantize_i8(chunk[1], scale),
                    _quantize_i8(chunk[2], scale),
                    _quantize_i8(chunk[3], scale),
                ];
                word_chunks.push(bytes);
            }
        }
        for bytes in &word_chunks {
            packed.push(u32::from_le_bytes(*bytes));
        }
    }

    let mut bytes = Vec::with_capacity(packed.len() * 4 + scales.len() * 4);
    for w in &packed {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    for s in &scales {
        bytes.extend_from_slice(&s.to_le_bytes());
    }

    let scheme = QuantScheme::default()
        .per_block([64], ScaleDtype::F32)
        .with_value(QuantValue::Q8F);
    PackTensor::new(
        String::new(),
        DType::QFloat(scheme),
        shape,
        Some(0),
        burn_pack::Bytes::from_bytes_vec(bytes),
    )
}

/// One quantized byte of a block whose scale is `scale`, clamped into the signed 8-bit range.
fn _quantize_i8(value: f32, scale: f32) -> u8 {
    let q = if scale > 0.0 {
        (value / scale).round()
    } else {
        0.0
    };
    let clamped = q.clamp(-128.0, 127.0) as i8;
    clamped as u8
}

/// Promotes rank-0 tensors to `[1]`, so a checkpoint's 0-d scalars land in parameters that are
/// declared `Param<Tensor<1>>`.
///
/// The reference stores the Raon_mHC selector scalars (`alpha_pre`, `alpha_z`, `eta`, ...) as
/// `torch.ones(())`; burn's `Tensor<0>` is not usable in arithmetic, so the module types those
/// parameters as `[1]`.
#[derive(Debug, Clone)]
pub struct ScalarToVectorAdapter;

impl ModuleAdapter for ScalarToVectorAdapter {
    fn adapt(
        &self,
        tensor: PackTensor,
        _ctx: ModuleContext<'_>,
    ) -> PackTensor {
        if tensor.shape.num_dims() != 0 {
            return tensor;
        }
        let dtype = tensor.dtype;
        burn_store::bridge::map_data(
            tensor,
            String::new(),
            dtype,
            burn::tensor::Shape::new([1]),
            |data| {
                let (bytes, _shape, dtype) = data.into_parts();
                // A scalar's bytes are the single element, so only the shape is rewritten.
                burn::tensor::TensorData::from_bytes(bytes, [1], dtype)
            },
        )
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// The 0-based indices of the RDA layers, i.e. the layers whose checkpoint weights sit under
/// `self_attn.` rather than the module's `linear_attn.`.
fn _rda_layer_alternation(config: &raon_nano::text_config::TextConfig) -> String {
    let indices: Vec<String> = (0..config.num_hidden_layers)
        .filter(|&i| config.is_rda_layer(i))
        .map(|i| i.to_string())
        .collect();
    indices.join("|")
}

/// Loads a checkpoint split across several safetensors shards into `text_model`.
///
/// burn's `SafetensorsStore::from_file` takes a single file, so each shard is opened on its own
/// and applied to the module. Tensors in a shard that the module does not own are ignored, and
/// `allow_partial` covers the tensors that live in a *different* shard. Applying the shards one
/// after another therefore restores the whole checkpoint, with only one shard of tensors
/// resident at a time.
///
/// The store is applied to the inner `TextModel`, not to the `TextForCausalLM` wrapper, so burn's
/// paths line up with the checkpoint's after the `model.` prefix is dropped.
fn _load_shards(
    text_model: &mut raon_nano::model::TextModel,
    config: &raon_nano::text_config::TextConfig,
    device: &Device,
) {
    let rda_rule = format!(
        r"(layers\.({})\.)self_attn\.",
        _rda_layer_alternation(config)
    );
    let make_store = |shard: &str, rda_rule: &str| {
        let adapter = PyTorchToBurnAdapter
            .chain(HostCastAdapter)
            .chain(ScalarToVectorAdapter)
            .chain(FloatCastAdapter::to(DType::F32));
        SafetensorsStore::from_file(shard)
            .with_from_adapter(adapter)
            // PyTorch paths have no enum variants; `linear_attn` / `self_attn` are `Option`s.
            .skip_enum_variants(true)
            // The checkpoint's `model.` is the burn TextModel, so the prefix is dropped.
            .with_key_remapping(r"^model\.", "")
            .with_key_remapping(rda_rule, "${1}linear_attn.")
            // The checkpoint capitalises the decay parameter.
            .with_key_remapping(r"(\.)(a_log)$", "${1}A_log")
            .match_all()
            .allow_partial(true)
    };

    // Shard one holds every layer, the embedding and the final norm; shard two only the PLE
    // table. `lm_head` is tied to the input embedding, so the tied shard carries no new parameters
    // and is not loaded here.
    let shards = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];

    for shard in shards {
        let mut store = make_store(shard, &rda_rule);
        let result = text_model.load_from(&mut store).unwrap();
        let applied = result.applied.len();
        let missing = result.missing.len();
        println!("{shard}: {applied} tensors applied, {missing} expected in another shard");
        if applied == 0 {
            // Nothing matched: the Display impl lists what the module expected and what the
            // shard holds, which is what a name mismatch shows up in.
            println!("{result}");
        }
        device.sync().unwrap();
    }

    device.sync().unwrap();
}

/// One-shot: load the three shards, quantize to Q8F and write `./model.bpk`.
///
/// The weights ship as BF16 safetensors. The chat kernels only take Q8F, and holding the F32
/// copy of a 6 GiB table on a shared-memory GPU is what runs the device heap out of room, so the
/// whole model is quantized here once and `chat()` reuses the result.
///
/// Loading and quantizing walk the checkpoint together, layer by layer: a layer's F32 parameters
/// are replaced by their Q8 versions as soon as they are read, so the peak resident set is one
/// layer's F32 copy rather than the whole model's.
fn _quantize_and_save() {
    let device = Device::wgpu(Default::default());
    let config = get_text_config();
    let mut model = TextForCausalLMConfig::new().init(&config, &device);
    println!("Initializing raon-1-nano...");

    // The block width the kernels read, and the block width the block scheme is built with.
    const BLOCK: usize = 64;
    let block_scheme = QuantScheme::default()
        .per_block([BLOCK as u8], ScaleDtype::F32)
        .with_value(QuantValue::Q8F);
    let tensor_scheme = QuantScheme::default()
        .per_tensor(ScaleDtype::F32)
        .with_value(QuantValue::Q8F);

    let mut quantizers = [
        Quantizer::new(Calibration::MinMax, block_scheme),
        Quantizer::new(Calibration::MinMax, tensor_scheme),
    ];

    let t0 = Instant::now();
    _load_shards(&mut model.language_model, &config, &device);
    println!("loaded in {:.1}s", t0.elapsed().as_secs_f32());

    // The PLE table arrives already quantized, straight from the adapter: its F32 copy is the
    // one buffer that does not fit on the device, so `HostCastAdapter` packs it as Q8F while the
    // BF16 source is the only thing resident.
    //
    // The embedding doubles as `lm_head`, so it is quantized to the same block scheme the lookup
    // and lm_head kernels read.
    let embedding = std::mem::replace(
        &mut model.language_model.embed_tokens.weight,
        Param::from_tensor(Tensor::zeros([1, 1], &device)),
    );
    model.language_model.embed_tokens.weight = _quantize(embedding, &mut quantizers, BLOCK);
    device.sync().unwrap();
    println!("embedding quantized");

    for i in 0..config.num_hidden_layers {
        let layer = &mut model.language_model.layers[i];
        // Every projection of a raon layer is a bias-free `Linear`, so they all take the Q8F path.
        // The scheme is picked per weight by its trailing axis, the same way the kernels read it.
        for linear in layer.mlp_mut() {
            linear.weight = _quantize(linear.weight.clone(), &mut quantizers, BLOCK);
        }
        if let Some(self_attn) = &mut layer.self_attn {
            for linear in self_attn.projs_mut() {
                linear.weight = _quantize(linear.weight.clone(), &mut quantizers, BLOCK);
            }
        }
        if let Some(linear_attn) = &mut layer.linear_attn {
            for linear in linear_attn.projs_mut() {
                linear.weight = _quantize(linear.weight.clone(), &mut quantizers, BLOCK);
            }
        }
        device.sync().unwrap();
        if i % 4 == 0 || i == config.num_hidden_layers - 1 {
            println!("layer {i}/{} quantized", config.num_hidden_layers - 1);
        }
    }

    model.save_file("./model.bpk").unwrap();
    println!("saved ./model.bpk in {:.1}s total", t0.elapsed().as_secs_f32());
}

/// Quantizes a parameter, picking the scheme by its trailing axis.
///
/// The block scheme needs the axis to divide into whole 64-wide blocks; a column count that is
/// not a multiple of 64 — the RDA head projections `b_proj` / `rda_w_proj`, whose output axis is
/// the number of heads — takes the per-tensor scheme and the plain matmul path in `linear_fwd`.
fn _quantize<const D: usize>(
    param: Param<Tensor<D>>,
    quantizers: &mut [Quantizer],
    block: usize,
) -> Param<Tensor<D>> {
    // A parameter that already arrived quantized — the PLE table, packed by the adapter to keep
    // its F32 copy off the device — has nothing left to calibrate.
    if matches!(param.val().dtype(), burn::tensor::DType::QFloat(_)) {
        return param;
    }
    let fits_block = param
        .dims()
        .last()
        .is_some_and(|&w| w % block == 0 && w >= block);
    let quantizer = if fits_block {
        &mut quantizers[0]
    } else {
        &mut quantizers[1]
    };
    // `Quantizer` is a `ModuleMapper`, which a lone `Param` does not walk; the calibration it
    // would apply is spelled out here instead, against the public quantization API.
    let tensor = param.val();
    let range = burn::tensor::quantization::compute_range(
        &quantizer.scheme,
        &tensor,
        &quantizer.calibration,
    );
    let qparams = burn::tensor::quantization::compute_q_params(&quantizer.scheme, range);
    Param::from_tensor(tensor.quantize(&quantizer.scheme, qparams))
}