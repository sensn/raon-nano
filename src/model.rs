use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{Embedding, EmbeddingConfig},
    tensor::{s, Bool, Device, Int, module},
};
use cubecl::quant::scheme::QuantValue;

use crate::{
    kernels,
    prof::{StageGuard, enabled, flush},
    text_config::TextConfig,
    text_modules::{
        AttentionMask, Cache, DecoderLayer, DecoderLayerConfig, PerLayerInputs, PerLayerInputsConfig,
        RMSNorm, RMSNormConfig,
    },
};

/// Embedding -> 4-stream expansion -> decoder layers (+PLE) -> mean reduction -> final norm.
#[derive(Module, Debug)]
pub struct TextModel {
    pub embed_tokens: Embedding,
    pub per_layer_inputs: PerLayerInputs,
    pub layers: Vec<DecoderLayer>,
    norm: RMSNorm,
    num_streams: usize,
}

impl TextModel {
        pub fn forward(
        &self,
        input_ids: Tensor<2, Int>,
        attention_mask: Option<Tensor<2, Bool>>,
        mut past_key_values: Option<&mut Cache>,
    ) -> Tensor<3> {
        let [batch_size, seq_len] = input_ids.dims();
        let num_streams = self.num_streams;

        let _emb = if enabled() { Some(StageGuard::new(13)) } else { None };
        let embeddings = self.embed_tokens.weight.val();
        let hidden_size = embeddings.dims()[1];
        // The lookup kernel emits one flat [batch * seq_len, hidden] matrix; batch is 1 in this
        // chat loop, so the rows are the sequence.
        let inputs_embeds = match embeddings.dtype() {
            burn::tensor::DType::QFloat(scheme) if scheme.value == QuantValue::Q8F => {
                kernels::q8_embedding_lookup(embeddings.clone(), input_ids.clone())
            }
            burn::tensor::DType::QFloat(scheme) if scheme.value == QuantValue::Q4F => {
                kernels::q4_embedding_lookup(embeddings.clone(), input_ids.clone())
            }
            _ => module::embedding(embeddings.clone(), input_ids.clone())
                .reshape([batch_size * seq_len, hidden_size]),
        }
        .reshape([batch_size, seq_len, hidden_size]);
        drop(_emb);

        // The per-layer embedding table is a function of the token, so the cache does not take
        // part in it. `None` padding mask means "no padding", matching the reference.
        let token_mask = match &attention_mask {
            Some(mask)
                if mask.dims() == [batch_size, seq_len] && !mask.clone().all().into_scalar::<bool>() =>
            {
                Some(mask.clone())
            }
            _ => None,
        };
               let per_layer = self.per_layer_inputs.forward(input_ids, inputs_embeds.clone());

        // 4-stream expansion of the residual: [B, T, n, C]
        let mut stream = inputs_embeds
            .unsqueeze_dim::<4>(2)
            .expand([batch_size, seq_len, num_streams, hidden_size]);

        for (index, layer) in self.layers.iter().enumerate() {
            let mask = if layer.self_attn.is_some() {
                // MLA layers keep a growing KV cache; the offset comes from their own cache.
                let kv_len = past_key_values
                    .as_ref()
                    .map_or(0, |c| c.seq_len(index));
                let total_len = kv_len + seq_len;
                let causal_mask = Tensor::<2, Bool>::triu_mask(
                    [seq_len, total_len],
                    (kv_len + 1) as i64,
                    &stream.device(),
                )
                .unsqueeze_dims::<4>(&[0, 1]);
                let full_mask = match &attention_mask {
                    Some(pad_mask) => {
                        Some(pad_mask.clone().unsqueeze_dims::<4>(&[1, 2]) | causal_mask)
                    }
                    None => Some(causal_mask.expand([batch_size, 1, seq_len, total_len])),
                };
                full_mask.map(AttentionMask::Full)
            } else {
                attention_mask.clone().map(AttentionMask::Linear)
            };

            let layer_input = per_layer
                .clone()
                .slice(s![0..batch_size, 0..seq_len, index..index + 1, ..])
                .squeeze_dim::<3>(2);

            stream = layer.forward(
                stream,
                mask,
                token_mask.clone(),
                Some(layer_input),
                past_key_values.as_deref_mut(),
            );
        }

        let _tail = if enabled() { Some(StageGuard::new(15)) } else { None };
        // Mean reduction over the streams, then the final norm.
        drop(_tail);
        let hidden = stream.mean_dim(2).squeeze_dim::<3>(2); // [B, T, C]
        self.norm.forward(hidden)
    }
}

#[derive(Config, Debug)]
pub struct TextModelConfig {
    /// Number of Raon_mHC residual streams.
    num_streams: usize,
}

impl TextModelConfig {
    pub fn init(&self, config: &TextConfig, device: &Device) -> TextModel {
        let embed_tokens = EmbeddingConfig::new(config.vocab_size, config.hidden_size).init(device);
        let mut layers = vec![];
        for layer_idx in 0..config.num_hidden_layers {
            layers.push(DecoderLayerConfig::with_layer(layer_idx).init(config, device));
        }
        let norm = RMSNormConfig::with_dims(config.hidden_size, config.rms_norm_eps).init(device);
        let per_layer_inputs = if config.per_layer_embedding_dim > 0 {
            PerLayerInputsConfig::new().init(config, device)
        } else {
            unreachable!("raon-1-nano always has per-layer inputs")
        };

        TextModel {
            embed_tokens,
            per_layer_inputs,
            layers,
            norm,
            num_streams: self.num_streams,
        }
    }
}

#[derive(Module, Debug)]
pub struct TextForCausalLM {
    pub language_model: TextModel,
}

impl TextForCausalLM {
    pub fn forward(
        &self,
        input_ids: Tensor<2, Int>,
        attention_mask: Option<Tensor<2, Bool>>,
        past_key_values: Option<&mut Cache>,
    ) -> Tensor<3> {
        flush();
        let hidden_states = self
            .language_model
            .forward(input_ids, attention_mask, past_key_values);

        // `lm_head` is tied to the input embedding, so both come from the same weight: the
        // kernel for the single decode token, a matmul over the prefill rows.
        let embeddings = self.language_model.embed_tokens.weight.val();
        let scheme = quant_value(&embeddings);
        let _head = if enabled() { Some(StageGuard::new(14)) } else { None };
        let out = if hidden_states.dims()[1] == 1 && scheme == Some(QuantValue::Q8F) {
            kernels::q8_lm_head(hidden_states, embeddings)
        } else if hidden_states.dims()[1] == 1 && scheme == Some(QuantValue::Q4F) {
            kernels::q4_lm_head(hidden_states, embeddings)
        } else {
            // Prefill: the whole sequence's logits come from a matmul, which for a quantized
            // weight the backend fuses with the dequantize.
            let lm_head = match scheme {
                Some(QuantValue::Q8F) | Some(QuantValue::Q4F) => {
                    embeddings.dequantize().swap_dims(0, 1)
                }
                _ => embeddings.swap_dims(0, 1),
            };
            hidden_states.matmul(lm_head.unsqueeze_dim::<3>(0))
        };
        drop(_head);
        out
    }
}

/// Which quantized value a weight holds, if any.
fn quant_value(weight: &Tensor<2>) -> Option<QuantValue> {
    match &weight.dtype() {
        burn::tensor::DType::QFloat(scheme) => Some(scheme.value),
        _ => None,
    }
}

#[derive(Config, Debug)]
pub struct TextForCausalLMConfig {}

impl TextForCausalLMConfig {
    pub fn init(&self, config: &TextConfig, device: &Device) -> TextForCausalLM {
        let language_model =
            TextModelConfig::new(config.raon_mhc_streams).init(config, device);

        TextForCausalLM { language_model }
    }
}