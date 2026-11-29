use serde::{Deserialize, Serialize};
use serde_json::json;

/// Raon Delta Attention configuration, mirroring the `rda_config` dict of `../config.json`.
///
/// The layer lists are **1-based**, exactly as in the checkpoint.
#[derive(Serialize, Deserialize)]
pub struct RdaConfig {
    /// Number of RDA attention heads.
    pub num_heads: usize,
    /// Head dimension of RDA.
    pub head_dim: usize,
    /// Width of the depthwise short convolution inside RDA.
    pub conv_kernel_size: usize,
    /// Full-rank activation of the write gate.
    pub full_rank_gate: bool,
    /// Lower bound of the decay gate (`gate_lower_bound * sigmoid(...)`).
    pub gate_lower_bound: f32,
    /// 1-based indices of the MLA (full attention) layers.
    pub mla_layers: Vec<usize>,
    /// 1-based indices of the RDA (linear attention) layers.
    pub rda_layers: Vec<usize>,
}

#[derive(Serialize, Deserialize, PartialEq, Clone)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    LinearAttention,
    FullAttention,
}

#[derive(Serialize, Deserialize)]
pub struct TextConfig {
    pub dtype: String,
    pub eos_token_ids: Vec<usize>,
    pub hidden_act: String,
    pub hidden_size: usize,
    pub initializer_range: f32,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub mla_latent_norm_eps: f32,
    pub mla_use_nope: bool,
    pub mla_use_output_gate: bool,
    pub model_type: String,
    /// Heads of the NoPE gated MLA layers.
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub pad_token_id: usize,
    pub per_layer_embedding_dim: usize,
    pub per_layer_embedding_layout_version: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub raon_mhc_post_factor: f32,
    pub raon_mhc_selector_eps: f32,
    pub raon_mhc_streams: usize,
    pub rda_config: RdaConfig,
    /// Rank of the low-rank decay projection `f_a_proj`.
    pub rda_decay_rank: usize,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub use_cache: bool,
    pub v_head_dim: usize,
    pub vocab_size: usize,
    pub rope_parameters: Option<serde_json::Value>,
}

impl TextConfig {
    /// 0-based layer index -> `true` for an RDA (linear attention) layer.
    ///
    /// `configuration_raon1_nano.py` keeps the layer lists 1-based.
    pub fn is_rda_layer(&self, layer_idx: usize) -> bool {
        self.rda_config.rda_layers.contains(&(layer_idx + 1))
    }

    /// 0-based layer index -> layer type, for `model.rs`.
    pub fn layer_type(&self, layer_idx: usize) -> LayerType {
        if self.is_rda_layer(layer_idx) {
            LayerType::LinearAttention
        } else {
            LayerType::FullAttention
        }
    }

    /// `h_pre`/`h_post` mixed head width fed to the selector.
    pub fn num_streams(&self) -> usize {
        self.raon_mhc_streams
    }
}

/// Returns the text config of the released raon-1-nano checkpoint.
pub fn get_text_config() -> TextConfig {
    serde_json::from_value(json!({
        "architectures": ["Raon1NanoForCausalLM"],
        "dtype": "bfloat16",
        "eos_token_ids": [259202, 259200],
        "hidden_act": "silu",
        "hidden_size": 1536,
        "initializer_range": 0.02,
        "intermediate_size": 6144,
        "max_position_embeddings": 262144,
        "mla_latent_norm_eps": 1e-06,
        "mla_use_nope": true,
        "mla_use_output_gate": true,
        "model_type": "raon1_nano",
        "num_attention_heads": 32,
        "num_hidden_layers": 24,
        "pad_token_id": 259200,
        "per_layer_embedding_dim": 256,
        "per_layer_embedding_layout_version": 2,
        "q_lora_rank": 512,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "raon_mhc_post_factor": 2.0,
        "raon_mhc_selector_eps": 1e-05,
        "raon_mhc_streams": 4,
        "rda_config": {
            "num_heads": 16,
            "head_dim": 128,
            "conv_kernel_size": 4,
            "full_rank_gate": true,
            "gate_lower_bound": -5.0,
            "mla_layers": [4, 8, 12, 16, 20, 24],
            "rda_layers": [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23]
        },
        "rda_decay_rank": 128,
        "rms_norm_eps": 1e-06,
        "rope_parameters": null,
        "tie_word_embeddings": true,
        "use_cache": true,
        "v_head_dim": 128,
        "vocab_size": 259840
    }))
    .unwrap()
}