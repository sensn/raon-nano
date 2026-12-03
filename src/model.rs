use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{Embedding, EmbeddingConfig},
    tensor::{s, Bool, Device, Int},
};

use crate::{
    kernels,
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
        let device = &input_ids.device();

        // 1. Hoist both the token embedding lookup and the 6 GiB PLE lookup to the very front
        //    of the graph so the global table reads overlap before any layer compute starts.
        let embeddings = self.embed_tokens.weight.val();
        let hidden_size = embeddings.dims()[1];
        let inputs_embeds =
            kernels::q8_embedding_lookup(embeddings, input_ids.clone())
                .reshape([batch_size, seq_len, hidden_size]);

        let per_layer = self.per_layer_inputs.forward(input_ids, inputs_embeds.clone());

        // 2. Build masks ONCE outside the layer loop.
        //    - During single-token decode (`seq_len == 1`) with no padding mask, every cached token
        //      is visible, so no causal mask allocation is needed at all.
        let kv_len = past_key_values.as_ref().map_or(0, |c| {
            self.layers
                .iter()
                .enumerate()
                .find_map(|(idx, l)| l.self_attn.as_ref().map(|_| c.seq_len(idx)))
                .unwrap_or(0)
        });
        let total_len = kv_len + seq_len;

        let full_mask = if seq_len == 1 && attention_mask.is_none() {
            None
        } else {
                                  let causal_mask = Tensor::<2, Bool>::triu_mask(
              [seq_len, total_len],
              (kv_len + 1) as i64,
              device,
          )
          .unsqueeze_dims::<4>(&[0, 1]);

          match &attention_mask {
              Some(pad_mask) => {
                  Some(pad_mask.clone().unsqueeze_dims::<4>(&[1, 2]) | causal_mask)
              }
              None => Some(causal_mask.expand([batch_size, 1, seq_len, total_len])),
          }
        };

        let linear_mask = attention_mask.clone().map(AttentionMask::Linear);
        let token_mask = attention_mask;

        // 3. 4-stream expansion of the residual: [B, T, n, C]
        let mut stream = inputs_embeds
            .unsqueeze_dim::<4>(2)
            .expand([batch_size, seq_len, num_streams, hidden_size]);

        for (index, layer) in self.layers.iter().enumerate() {
            let mask = if layer.self_attn.is_some() {
                full_mask.clone().map(AttentionMask::Full)
            } else {
                linear_mask.clone()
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

        // Mean reduction over the streams, then the final norm.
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
        let hidden_states = self
            .language_model
            .forward(input_ids, attention_mask, past_key_values);

        // `lm_head` is tied to the input embedding, so both come from the same Q8 weight: the
        // kernel for the single decode token, a matmul over the prefill rows.
        let out = if hidden_states.dims()[1] == 1 {
            kernels::q8_lm_head(
                hidden_states,
                self.language_model.embed_tokens.weight.val(), // (vocab_size, hidden_size)
            )
        } else {
            let lm_head = self
                .language_model
                .embed_tokens
                .weight
                .val()
                .swap_dims(0, 1); // (hidden_size, vocab_size)
            hidden_states.matmul(lm_head.unsqueeze_dim::<3>(0))
        };
        out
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