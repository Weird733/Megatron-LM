# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Megatron Bridges for Qwen3.5 Vision-Language Models.

Qwen3.5 is a family of multimodal models that combine:
- A hybrid Gated DeltaNet + Gated Attention language model (like Qwen3-Next)
- A vision encoder (similar to Qwen3-VL)
- Dense MLP or Mixture of Experts (MoE) with shared experts

This module provides two bridges:

- ``Qwen35VLBridge``: Dense variant (e.g., Qwen3.5-27B)
  Reference: https://huggingface.co/Qwen/Qwen3.5-27B

- ``Qwen35VLMoEBridge``: MoE variant (e.g., Qwen3.5-397B-A17B)
  Reference: https://huggingface.co/Qwen/Qwen3.5-397B-A17B
"""

import logging
from typing import Dict, Union, Mapping

import torch
from torch import nn
from megatron.core import parallel_state

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge, WeightConversionTask
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    ConcatenatedQKVMapping,
    GatedMLPMapping,
    GDNConv1dMapping,
    QKVMapping,
    ReplicatedMapping,
    RMSNorm2ZeroCenteredRMSNormMapping,
)
from megatron.bridge.models.hf_pretrained.vlm import PreTrainedVLM

from megatron.bridge.utils.common_utils import extract_expert_number_from_param
from megatron.bridge.models.conversion.utils import get_module_and_param_from_name

from mindspeed_bridge.models.conversion.param_mapping import GDNLinearMappingSeparate
from mindspeed_bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
from mindspeed_bridge.models.qwen_vl.qwen35_vl_provider import (
    Qwen35VLModelProvider,
    Qwen35VLMoEModelProvider,
)

logger = logging.getLogger(__name__)

_QWEN3_5_DENSE_HF_CLASS_NAME = "Qwen3_5ForConditionalGeneration"
_QWEN3_5_MOE_HF_CLASS_NAME = "Qwen3_5MoeForConditionalGeneration"


@MegatronModelBridge.register_bridge(
    source=_QWEN3_5_MOE_HF_CLASS_NAME,
    target=Qwen3VLModel,
    provider=Qwen35VLMoEModelProvider,
    model_type="qwen3_5_moe",
)
class Qwen35VLMoEBridge(MegatronModelBridge):
    """
    Megatron Bridge for Qwen3.5 Vision-Language Model (MoE variant).

    This bridge handles the conversion between HuggingFace Qwen3.5 VL model
    and Megatron-Core Qwen3VLModel formats, including weight mappings and
    configuration translation for the hybrid GDN+Attention VLM architecture.

    The weight mappings handle:
    - Language model hybrid layers (GDN + standard attention)
    - MoE layers with routed and shared experts
    - Vision model weights (same as Qwen3-VL: deepstack, merger, patch embed)
    - QK layernorm, zero-centered RMSNorm for GDN output norm
    - mRoPE position embeddings

    Architecture: 15 × (3 × (GDN → MoE) + 1 × (Attention → MoE)) = 60 layers

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("Qwen/Qwen3.5-397B-A17B")
        >>> provider = bridge.to_megatron_provider()
    """

    def __init__(self):
        super().__init__()
        self.hf_weights_cache: Dict[str, Dict[int, torch.Tensor]] = {}

    def maybe_modify_converted_hf_weight(
        self,
        task: WeightConversionTask,
        converted_weights_dict: Dict[str, torch.Tensor],
        hf_state_dict: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        num_experts = self.hf_config.text_config.num_experts
        ep_size = parallel_state.get_expert_model_parallel_world_size()
        experts_per_rank = num_experts // ep_size

        try:
            local_expert_number = extract_expert_number_from_param(task.param_name) % experts_per_rank
        except ValueError:
            # Not an expert parameter
            return converted_weights_dict

        # Detect if EP gathering was already done by the mapping (e.g., GatedMLPMapping
        # with is_expert=True calls gather_from_ep_ranks internally). In that case the
        # dict contains per-expert tensors from ALL EP ranks — just return them directly.
        if ep_size > 1:
            expert_ids_in_dict = set()
            for key in converted_weights_dict:
                try:
                    expert_ids_in_dict.add(extract_expert_number_from_param(key))
                except ValueError:
                    pass
            if len(expert_ids_in_dict) > 1:
                # EP gathering was already done upstream
                return converted_weights_dict

        result = {}
        for key, value in converted_weights_dict.items():
            if key not in self.hf_weights_cache:
                self.hf_weights_cache[key] = {}

            if ep_size == 1:
                self.hf_weights_cache[key][local_expert_number] = value
            else:
                assert value.shape[0] == ep_size
                for i, exp_val in enumerate(value):
                    global_expert_number = local_expert_number + (i * experts_per_rank)
                    self.hf_weights_cache[key][global_expert_number] = exp_val
            if len(self.hf_weights_cache[key]) == num_experts:
                logging.debug("All experts are loaded for %s", key)
                merged = torch.cat([self.hf_weights_cache[key][i].unsqueeze(0) for i in range(num_experts)], dim=0)
                del self.hf_weights_cache[key]
                result[key] = merged
            else:
                logging.debug("%d/%d experts are loaded for %s", len(self.hf_weights_cache[key]), num_experts, key)
        return result

    def provider_bridge(self, hf_pretrained: PreTrainedVLM) -> Qwen35VLMoEModelProvider:
        """
        Create a Qwen35VLMoEModelProvider from a HuggingFace pretrained model.

        Extracts both language model and vision model configurations from the
        HuggingFace config and maps them to Megatron provider parameters.

        Args:
            hf_pretrained: HuggingFace pretrained VLM model

        Returns:
            Qwen35VLMoEModelProvider configured with the HF model's parameters
        """
        hf_config = hf_pretrained.config
        text_config = hf_config.text_config

        # Use base class utility to extract common config fields
        provider_kwargs = self.hf_config_to_provider_kwargs(text_config)

        vision_config = hf_config.vision_config
        vision_config.torch_dtype = provider_kwargs.get("params_dtype", torch.float32)

        provider = Qwen35VLMoEModelProvider(**provider_kwargs)

        # For VLMs, tie_word_embeddings lives on the top-level config, not text_config.
        provider.share_embeddings_and_output_weights = getattr(hf_config, "tie_word_embeddings", False)
        provider.mtp_num_layers = getattr(text_config, "mtp_num_hidden_layers", None)

        # --- Common Qwen3 LLM settings ---
        provider.normalization = "RMSNorm"
        provider.gated_linear_unit = True
        provider.add_qkv_bias = getattr(text_config, "attention_bias", False)
        provider.add_bias_linear = False
        provider.qk_layernorm = True
        provider.hidden_dropout = 0.0

        # --- Qwen3-Next hybrid architecture settings ---
        provider.layernorm_zero_centered_gamma = True
        provider.attention_output_gate = True
        provider.experimental_attention_variant = "gated_delta_net"
        # full_attention_interval defines how often standard attention appears:
        # e.g., 4 means every 4th layer is standard attention (3 GDN + 1 Attn)
        provider.linear_attention_freq = getattr(text_config, "full_attention_interval", 4)
        provider.rotary_percent = getattr(text_config, "rope_parameters", {}).get("partial_rotary_factor", 0.25)

        # --- MoE specific parameters ---
        provider.moe_ffn_hidden_size = getattr(text_config, "moe_intermediate_size", 1024)
        provider.num_moe_experts = getattr(text_config, "num_experts", 512)
        provider.moe_router_topk = getattr(text_config, "num_experts_per_tok", 10)
        provider.moe_shared_expert_intermediate_size = getattr(text_config, "shared_expert_intermediate_size", None)
        provider.moe_shared_expert_gate = True
        provider.moe_grouped_gemm = True
        provider.moe_router_load_balancing_type = "global_aux_loss"
        provider.moe_router_pre_softmax = False
        provider.moe_token_dispatcher_type = "alltoall"  # nosec B105
        provider.moe_permute_fusion = False

        # --- GDN (Gated DeltaNet) specific parameters ---
        provider.linear_conv_kernel_dim = getattr(text_config, "linear_conv_kernel_dim", 4)
        provider.linear_key_head_dim = getattr(text_config, "linear_key_head_dim", 128)
        provider.linear_value_head_dim = getattr(text_config, "linear_value_head_dim", 128)
        provider.linear_num_key_heads = getattr(text_config, "linear_num_key_heads", 16)
        provider.linear_num_value_heads = getattr(text_config, "linear_num_value_heads", 64)

        # --- VL-specific overrides ---
        provider.position_embedding_type = "mrope"
        provider.vision_config = vision_config
        provider.hf_text_config = text_config
        provider.head_dim = getattr(text_config, "head_dim", 256)
        provider.bos_token_id = getattr(text_config, "bos_token_id", 248045)
        provider.eos_token_id = getattr(text_config, "eos_token_id", 248046)
        provider.vision_start_token_id = getattr(hf_config, "vision_start_token_id", 248053)
        provider.vision_end_token_id = getattr(hf_config, "vision_end_token_id", 248054)
        provider.image_token_id = getattr(hf_config, "image_token_id", 248056)
        provider.video_token_id = getattr(hf_config, "video_token_id", 248057)
        provider.audio_token_id = getattr(hf_config, "audio_token_id", 248076)

        # Qwen3.5 uses mRoPE with [11, 11, 10] sections (different from Qwen3-VL's [24, 20, 20])
        # The sections correspond to [temporal, height, width] dimensions.
        # With partial_rotary_factor=0.25 and head_dim=256, rotary_dim=64,
        # so each pair needs 32 dims total → sections [11, 11, 10].
        provider.mrope_section = getattr(text_config, "rope_scaling", {}).get("mrope_section", [11, 11, 10])

        if provider.mtp_num_layers:
            provider.mtp_loss_scaling_factor = 0.1

        return provider

    def build_conversion_tasks(self, hf_pretrained, megatron_model):
        """Override to store config before mapping_registry is called."""
        # pylint: disable=attribute-defined-outside-init
        self._hf_config = hf_pretrained.config
        self._hf_state_source = hf_pretrained.state.source
        self._hf_keys = list(self._hf_state_source.get_all_keys())
        # pylint: enable=attribute-defined-outside-init
        # fix mtp bug when pp is enabled
        from megatron.bridge.models.conversion.param_mapping import MegatronParamMapping

        if not hasattr(MegatronParamMapping, '_orig_broadcast_from_pp_rank'):
            MegatronParamMapping._orig_broadcast_from_pp_rank = MegatronParamMapping.broadcast_from_pp_rank

        def _safe_broadcast(mapping_self, tensor, cache_key=None):
            if mapping_self.pp_size > 1:
                presence = [None] * mapping_self.pp_size
                torch.distributed.all_gather_object(presence, tensor is not None, group=mapping_self.pp_group)
                if sum(presence) > 1 and mapping_self.pp_rank != presence.index(True):
                    tensor = None
            return mapping_self._orig_broadcast_from_pp_rank(tensor, cache_key)

        MegatronParamMapping.broadcast_from_pp_rank = _safe_broadcast

        return super().build_conversion_tasks(hf_pretrained, megatron_model)

    def mapping_registry(self) -> MegatronMappingRegistry:
        """
        Return MegatronMappingRegistry containing parameter mappings for Qwen3.5 VL.

        Combines:
        1. Language model mappings (Qwen3-Next hybrid architecture with VL prefixes):
           - Standard attention: QKV, output projection, QK layernorm
           - Linear attention (GDN): in_proj, out_proj, conv1d, A_log, dt_bias, out_norm
           - MoE: router, routed expert MLPs, shared expert MLPs, shared expert gate
           - Embeddings, output layer, final layernorm

        2. Vision model mappings (Qwen3-VL style):
           - Vision transformer blocks: attention, MLP, layer norms
           - Deepstack visual mergers
           - Patch embedding and position embedding
           - Final merger (patch_norm, linear_fc1, linear_fc2)

        Naming Convention:
        - Megatron language model params are prefixed with "language_model."
        - HF language model params are prefixed with "model.language_model."
        - Megatron vision model params are prefixed with "vision_model."
        - HF vision model params are prefixed with "model.visual."

        Returns:
            MegatronMappingRegistry with all parameter mappings
        """

        # =====================================================================
        # Simple 1:1 parameter mappings
        # =====================================================================
        param_mappings = {
            # =================================================================
            # Language Model: Embeddings and output
            # =================================================================
            "language_model.embedding.word_embeddings.weight": "model.language_model.embed_tokens.weight",
            "language_model.output_layer.weight": "lm_head.weight",
            "language_model.decoder.final_layernorm.weight": "model.language_model.norm.weight",
            # =================================================================
            # Language Model: MoE router
            # =================================================================
            "language_model.decoder.layers.*.mlp.router.weight": "model.language_model.layers.*.mlp.gate.weight",
            "language_model.decoder.layers.*.pre_mlp_layernorm.weight": "model.language_model.layers.*.post_attention_layernorm.weight",
            # =================================================================
            # Language Model: Standard attention layers (Gated Attention)
            # These mappings apply to layers where standard attention is used
            # (every 4th layer in the 15 × (3 GDN + 1 Attn) pattern)
            # =================================================================
            "language_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "model.language_model.layers.*.input_layernorm.weight",
            "language_model.decoder.layers.*.self_attention.q_layernorm.weight": "model.language_model.layers.*.self_attn.q_norm.weight",
            "language_model.decoder.layers.*.self_attention.k_layernorm.weight": "model.language_model.layers.*.self_attn.k_norm.weight",
            "language_model.decoder.layers.*.self_attention.linear_proj.weight": "model.language_model.layers.*.self_attn.o_proj.weight",
            # =================================================================
            # Language Model: Linear attention (Gated DeltaNet) layers
            # These mappings apply to layers where GDN is used
            # (3 out of every 4 layers)
            # =================================================================
            "language_model.decoder.layers.*.self_attention.in_proj.layer_norm_weight": "model.language_model.layers.*.input_layernorm.weight",
            "language_model.decoder.layers.*.self_attention.out_proj.weight": "model.language_model.layers.*.linear_attn.out_proj.weight",
            "language_model.decoder.layers.*.self_attention.A_log": "model.language_model.layers.*.linear_attn.A_log",
            "language_model.decoder.layers.*.self_attention.dt_bias": "model.language_model.layers.*.linear_attn.dt_bias",
            # =================================================================
            # Vision Model: Attention
            # =================================================================
            "vision_model.decoder.layers.*.self_attention.linear_proj.weight": "model.visual.blocks.*.attn.proj.weight",
            "vision_model.decoder.layers.*.self_attention.linear_proj.bias": "model.visual.blocks.*.attn.proj.bias",
            # =================================================================
            # Vision Model: MLP
            # =================================================================
            "vision_model.decoder.layers.*.mlp.linear_fc1.weight": "model.visual.blocks.*.mlp.linear_fc1.weight",
            "vision_model.decoder.layers.*.mlp.linear_fc1.bias": "model.visual.blocks.*.mlp.linear_fc1.bias",
            "vision_model.decoder.layers.*.mlp.linear_fc2.weight": "model.visual.blocks.*.mlp.linear_fc2.weight",
            "vision_model.decoder.layers.*.mlp.linear_fc2.bias": "model.visual.blocks.*.mlp.linear_fc2.bias",
            # =================================================================
            # Vision Model: Layer Norms
            # =================================================================
            "vision_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "model.visual.blocks.*.norm1.weight",
            "vision_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_bias": "model.visual.blocks.*.norm1.bias",
            "vision_model.decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "model.visual.blocks.*.norm2.weight",
            "vision_model.decoder.layers.*.mlp.linear_fc1.layer_norm_bias": "model.visual.blocks.*.norm2.bias",
            # =================================================================
            # Vision Model: Final Merger
            # =================================================================
            "vision_model.merger.patch_norm.**": "model.visual.merger.norm.**",
            "vision_model.merger.linear_fc1.weight": "model.visual.merger.linear_fc1.weight",
            "vision_model.merger.linear_fc1.bias": "model.visual.merger.linear_fc1.bias",
            "vision_model.merger.linear_fc2.weight": "model.visual.merger.linear_fc2.weight",
            "vision_model.merger.linear_fc2.bias": "model.visual.merger.linear_fc2.bias",
        }

        mapping_list = []

        # Convert simple 1:1 mappings to AutoMapping objects
        for megatron_param, hf_param in param_mappings.items():
            mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

        # Register module types for GDN and shared expert (needed for AutoMapping detection)
        AutoMapping.register_module_type("SharedExpertMLP", "column")
        AutoMapping.register_module_type("GatedDeltaNet", "column")

        # MindSpeed Patch Module
        AutoMapping.register_module_type("MindSpeedTEColumnParallelGroupedLinear", "column")
        AutoMapping.register_module_type("MindSpeedTELayerNormColumnParallelLinear", "column")
        AutoMapping.register_module_type("MindSpeedTERowParallelGroupedLinear", "row")
        AutoMapping.register_module_type("PTNorm", "replicated")

        # =====================================================================
        # Special mappings requiring parameter transformation
        # =====================================================================
        mapping_list.extend(
            [
                # =============================================================
                # Language Model: Standard Attention QKV
                # Combines separate Q, K, V matrices into single QKV matrix
                # =============================================================
                QKVMapping(
                    megatron_param="language_model.decoder.layers.*.self_attention.linear_qkv.weight",
                    q="model.language_model.layers.*.self_attn.q_proj.weight",
                    k="model.language_model.layers.*.self_attn.k_proj.weight",
                    v="model.language_model.layers.*.self_attn.v_proj.weight",
                ),
                # =============================================================
                # Language Model: GDN (Gated DeltaNet) specific mappings
                # =============================================================
                # GDN Conv1d: depthwise causal convolution
                GDNConv1dMapping(
                    megatron_param="language_model.decoder.layers.*.self_attention.conv1d.weight",
                    hf_param="model.language_model.layers.*.linear_attn.conv1d.weight",
                ),
                # GDN Input Projection: Qwen3.5 stores 4 separate weight tensors
                # (in_proj_qkv, in_proj_z, in_proj_b, in_proj_a) instead of the
                # 2 fused tensors (in_proj_qkvz, in_proj_ba) used by Qwen3-Next.
                GDNLinearMappingSeparate(
                    megatron_param="language_model.decoder.layers.*.self_attention.in_proj.weight",
                    qkv="model.language_model.layers.*.linear_attn.in_proj_qkv.weight",
                    z="model.language_model.layers.*.linear_attn.in_proj_z.weight",
                    b="model.language_model.layers.*.linear_attn.in_proj_b.weight",
                    a="model.language_model.layers.*.linear_attn.in_proj_a.weight",
                ),
                # GDN Output Norm: zero-centered RMSNorm conversion
                # Qwen3-Next uses standard RMSNorm initialized to ones for output norm,
                # while Megatron uses zero-centered RMSNorm, so we subtract 1 during conversion.
                RMSNorm2ZeroCenteredRMSNormMapping(
                    "language_model.decoder.layers.*.self_attention.out_norm.weight",
                    "model.language_model.layers.*.linear_attn.norm.weight",
                ),
                # =============================================================
                # Language Model: MoE Expert MLPs (routed experts)
                # Uses GatedMLPMapping for gate+up projection fusion
                # =============================================================
                ExpertMLPGateUpProjMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.experts.linear_fc1.weight*",
                    hf_param="model.language_model.layers.*.mlp.experts.gate_up_proj",
                ),
                ExpertMLPDownProjMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.experts.linear_fc2.weight*",
                    hf_param="model.language_model.layers.*.mlp.experts.down_proj",
                ),
                # =============================================================
                # Language Model: Shared Expert MLPs
                # =============================================================
                GatedMLPMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.shared_experts.linear_fc1.weight",
                    gate="model.language_model.layers.*.mlp.shared_expert.gate_proj.weight",
                    up="model.language_model.layers.*.mlp.shared_expert.up_proj.weight",
                ),
                AutoMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.shared_experts.linear_fc2.weight",
                    hf_param="model.language_model.layers.*.mlp.shared_expert.down_proj.weight",
                ),
                # Shared expert gate weight (replicated across TP ranks)
                ReplicatedMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.shared_experts.gate_weight",
                    hf_param="model.language_model.layers.*.mlp.shared_expert_gate.weight",
                ),
                # =============================================================
                # Vision Model: QKV (concatenated format)
                # =============================================================
                ConcatenatedQKVMapping(
                    megatron_param="vision_model.decoder.layers.*.self_attention.linear_qkv.weight",
                    hf_param="model.visual.blocks.*.attn.qkv.weight",
                ),
                ConcatenatedQKVMapping(
                    megatron_param="vision_model.decoder.layers.*.self_attention.linear_qkv.bias",
                    hf_param="model.visual.blocks.*.attn.qkv.bias",
                ),
                # =============================================================
                # Vision Model: Patch embedding (replicated across TP ranks)
                # These are conv layers that must be replicated
                # =============================================================
                ReplicatedMapping(
                    megatron_param="vision_model.patch_embed.proj.**",
                    hf_param="model.visual.patch_embed.proj.**",
                ),
                ReplicatedMapping(
                    megatron_param="vision_model.pos_embed.weight",
                    hf_param="model.visual.pos_embed.weight",
                ),
            ]
        )

        # =================================================================
        # MTP (Multi-Token Prediction) mappings
        # MTP uses standard attention (not GDN) and dense MLP.
        # Megatron VL prefix: language_model.mtp.*
        # HF prefix: mtp.* (top-level, not under model.language_model.)
        # =================================================================
        if not hasattr(self, "_hf_config"):
            logger.warning("No HF config found, skipping MTP mappings.")
            return MegatronMappingRegistry(*mapping_list)

        hf_config = self._hf_config
        num_mtp_layers = getattr(hf_config.text_config, "mtp_num_hidden_layers", None)

        if num_mtp_layers is not None:
            for mtp_layer in range(num_mtp_layers):
                mtp_param_mappings = {
                    f"language_model.mtp.layers.{mtp_layer}.eh_proj.weight": "mtp.fc.weight",
                    f"language_model.mtp.layers.{mtp_layer}.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
                    f"language_model.mtp.layers.{mtp_layer}.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
                    f"language_model.mtp.layers.{mtp_layer}.final_layernorm.weight": "mtp.norm.weight",
                    f"language_model.mtp.layers.{mtp_layer}.transformer_layer.mlp.router.weight": f"mtp.layers.{mtp_layer}.mlp.gate.weight",
                    f"language_model.mtp.layers.{mtp_layer}.transformer_layer.pre_mlp_layernorm.weight": f"mtp.layers.{mtp_layer}.post_attention_layernorm.weight",
                    f"language_model.mtp.layers.{mtp_layer}.transformer_layer.self_attention.linear_qkv.layer_norm_weight": f"mtp.layers.{mtp_layer}.input_layernorm.weight",
                    f"language_model.mtp.layers.{mtp_layer}.transformer_layer.self_attention.q_layernorm.weight": f"mtp.layers.{mtp_layer}.self_attn.q_norm.weight",
                    f"language_model.mtp.layers.{mtp_layer}.transformer_layer.self_attention.k_layernorm.weight": f"mtp.layers.{mtp_layer}.self_attn.k_norm.weight",
                    f"language_model.mtp.layers.{mtp_layer}.transformer_layer.self_attention.linear_proj.weight": f"mtp.layers.{mtp_layer}.self_attn.o_proj.weight",
                }
                for megatron_param, hf_param in mtp_param_mappings.items():
                    mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

                mapping_list.extend(
                    [
                        QKVMapping(
                            megatron_param=f"language_model.mtp.layers.{mtp_layer}.transformer_layer.self_attention.linear_qkv.weight",
                            q=f"mtp.layers.{mtp_layer}.self_attn.q_proj.weight",
                            k=f"mtp.layers.{mtp_layer}.self_attn.k_proj.weight",
                            v=f"mtp.layers.{mtp_layer}.self_attn.v_proj.weight",
                        ),
                        GatedMLPMapping(
                            megatron_param=f"language_model.mtp.layers.{mtp_layer}.transformer_layer.mlp.experts.linear_fc1.weight*",
                            gate=f"mtp.layers.{mtp_layer}.mlp.experts.*.gate_proj.weight",
                            up=f"mtp.layers.{mtp_layer}.mlp.experts.*.up_proj.weight",
                        ),
                        AutoMapping(
                            megatron_param=f"language_model.mtp.layers.{mtp_layer}.transformer_layer.mlp.experts.linear_fc2.weight*",
                            hf_param=f"mtp.layers.{mtp_layer}.mlp.experts.*.down_proj.weight",
                        ),
                        GatedMLPMapping(
                            megatron_param=f"language_model.mtp.layers.{mtp_layer}.transformer_layer.mlp.shared_experts.linear_fc1.weight",
                            gate=f"mtp.layers.{mtp_layer}.mlp.shared_expert.gate_proj.weight",
                            up=f"mtp.layers.{mtp_layer}.mlp.shared_expert.up_proj.weight",
                        ),
                        AutoMapping(
                            megatron_param=f"language_model.mtp.layers.{mtp_layer}.transformer_layer.mlp.shared_experts.linear_fc2.weight",
                            hf_param=f"mtp.layers.{mtp_layer}.mlp.shared_expert.down_proj.weight",
                        ),
                        ReplicatedMapping(
                            megatron_param=f"language_model.mtp.layers.{mtp_layer}.transformer_layer.mlp.shared_experts.gate_weight",
                            hf_param=f"mtp.layers.{mtp_layer}.mlp.shared_expert_gate.weight",
                        ),
                    ]
                )

        return MegatronMappingRegistry(*mapping_list)


@MegatronModelBridge.register_bridge(
    source=_QWEN3_5_DENSE_HF_CLASS_NAME,
    target=Qwen3VLModel,
    provider=Qwen35VLModelProvider,
    model_type="qwen3_5",
)
class Qwen35VLBridge(MegatronModelBridge):
    """
    Megatron Bridge for Qwen3.5 Dense Vision-Language Model.

    This bridge handles the conversion between HuggingFace Qwen3.5 dense VL model
    and Megatron-Core Qwen3VLModel formats. Unlike the MoE variant, this model uses
    a standard dense MLP (gate_proj + up_proj → linear_fc1, down_proj → linear_fc2).

    The weight mappings handle:
    - Language model hybrid layers (GDN + standard attention)
    - Dense MLP with gated SiLU activation (fused pre-MLP layernorm)
    - Vision model weights (no deepstack mergers)
    - QK layernorm, zero-centered RMSNorm for GDN output norm
    - mRoPE position embeddings

    Architecture (27B): 16 × (3 × GDN + 1 × Attention) = 64 layers

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("Qwen/Qwen3.5-27B")
        >>> provider = bridge.to_megatron_provider()
    """

    def provider_bridge(self, hf_pretrained: PreTrainedVLM) -> Qwen35VLModelProvider:
        """Create a Qwen35VLModelProvider from a HuggingFace pretrained model."""
        hf_config = hf_pretrained.config
        text_config = hf_config.text_config

        provider_kwargs = self.hf_config_to_provider_kwargs(text_config)

        vision_config = hf_config.vision_config
        vision_config.torch_dtype = provider_kwargs.get("params_dtype", torch.float32)

        provider = Qwen35VLModelProvider(**provider_kwargs)

        # For VLMs, tie_word_embeddings lives on the top-level config, not text_config.
        # text_config inherits PretrainedConfig's default of True which is wrong for 9B/27B.
        provider.share_embeddings_and_output_weights = getattr(hf_config, "tie_word_embeddings", False)
        provider.mtp_num_layers = getattr(hf_config, "mtp_num_hidden_layers", None)

        # --- Common Qwen3 LLM settings ---
        provider.normalization = "RMSNorm"
        provider.gated_linear_unit = True
        provider.add_qkv_bias = getattr(text_config, "attention_bias", False)
        provider.add_bias_linear = False
        provider.qk_layernorm = True
        provider.hidden_dropout = 0.0

        # --- Qwen3-Next hybrid architecture settings ---
        provider.layernorm_zero_centered_gamma = True
        provider.attention_output_gate = True
        provider.experimental_attention_variant = "gated_delta_net"
        provider.linear_attention_freq = getattr(text_config, "full_attention_interval", 4)
        provider.rotary_percent = getattr(text_config, "rope_parameters", {}).get("partial_rotary_factor", 0.25)

        # --- GDN (Gated DeltaNet) specific parameters ---
        provider.linear_conv_kernel_dim = getattr(text_config, "linear_conv_kernel_dim", 4)
        provider.linear_key_head_dim = getattr(text_config, "linear_key_head_dim", 128)
        provider.linear_value_head_dim = getattr(text_config, "linear_value_head_dim", 128)
        provider.linear_num_key_heads = getattr(text_config, "linear_num_key_heads", 16)
        provider.linear_num_value_heads = getattr(text_config, "linear_num_value_heads", 48)

        # --- VL-specific overrides ---
        provider.position_embedding_type = "mrope"
        provider.vision_config = vision_config
        provider.hf_text_config = text_config
        provider.head_dim = getattr(text_config, "head_dim", 256)
        provider.bos_token_id = getattr(text_config, "bos_token_id", 248045)
        provider.eos_token_id = getattr(text_config, "eos_token_id", 248044)
        provider.vision_start_token_id = getattr(hf_config, "vision_start_token_id", 248053)
        provider.vision_end_token_id = getattr(hf_config, "vision_end_token_id", 248054)
        provider.image_token_id = getattr(hf_config, "image_token_id", 248056)
        provider.video_token_id = getattr(hf_config, "video_token_id", 248057)
        provider.mrope_section = getattr(text_config, "rope_scaling", {}).get("mrope_section", [11, 11, 10])

        if provider.mtp_num_layers:
            provider.mtp_loss_scaling_factor = 0.1
        return provider

    def build_conversion_tasks(self, hf_pretrained, megatron_model):
        """Override to store config before mapping_registry is called."""
        # pylint: disable=attribute-defined-outside-init
        self._hf_config = hf_pretrained.config
        self._hf_state_source = hf_pretrained.state.source
        self._hf_keys = list(self._hf_state_source.get_all_keys())
        # pylint: enable=attribute-defined-outside-init

        # fix mtp bug when pp is enabled
        from megatron.bridge.models.conversion.param_mapping import MegatronParamMapping

        if not hasattr(MegatronParamMapping, '_orig_broadcast_from_pp_rank'):
            MegatronParamMapping._orig_broadcast_from_pp_rank = MegatronParamMapping.broadcast_from_pp_rank

        def _safe_broadcast(mapping_self, tensor, cache_key=None):
            if mapping_self.pp_size > 1:
                presence = [None] * mapping_self.pp_size
                torch.distributed.all_gather_object(presence, tensor is not None, group=mapping_self.pp_group)
                if sum(presence) > 1 and mapping_self.pp_rank != presence.index(True):
                    tensor = None
            return mapping_self._orig_broadcast_from_pp_rank(tensor, cache_key)

        MegatronParamMapping.broadcast_from_pp_rank = _safe_broadcast

        return super().build_conversion_tasks(hf_pretrained, megatron_model)

    def mapping_registry(self) -> MegatronMappingRegistry:
        """
        Return MegatronMappingRegistry for Qwen3.5 dense VL model.

        Key differences from the MoE variant:
        - Dense MLP: gate_proj + up_proj fused into linear_fc1, down_proj as linear_fc2
        - Pre-MLP layernorm fused into mlp.linear_fc1 (not a separate pre_mlp_layernorm)
        - No MoE router, routed expert MLPs, or shared expert mappings
        - No deepstack visual mergers (deepstack_visual_indexes is empty)
        """

        param_mappings = {
            # =================================================================
            # Language Model: Embeddings and output
            # =================================================================
            "language_model.embedding.word_embeddings.weight": "model.language_model.embed_tokens.weight",
            "language_model.output_layer.weight": "lm_head.weight",
            "language_model.decoder.final_layernorm.weight": "model.language_model.norm.weight",
            # =================================================================
            # Language Model: Dense MLP (pre-MLP layernorm fused into linear_fc1)
            # =================================================================
            "language_model.decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "model.language_model.layers.*.post_attention_layernorm.weight",
            "language_model.decoder.layers.*.mlp.linear_fc2.weight": "model.language_model.layers.*.mlp.down_proj.weight",
            # =================================================================
            # Language Model: Standard attention layers (Gated Attention)
            # =================================================================
            "language_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "model.language_model.layers.*.input_layernorm.weight",
            "language_model.decoder.layers.*.self_attention.q_layernorm.weight": "model.language_model.layers.*.self_attn.q_norm.weight",
            "language_model.decoder.layers.*.self_attention.k_layernorm.weight": "model.language_model.layers.*.self_attn.k_norm.weight",
            "language_model.decoder.layers.*.self_attention.linear_proj.weight": "model.language_model.layers.*.self_attn.o_proj.weight",
            # =================================================================
            # Language Model: Linear attention (Gated DeltaNet) layers
            # =================================================================
            "language_model.decoder.layers.*.self_attention.in_proj.layer_norm_weight": "model.language_model.layers.*.input_layernorm.weight",
            "language_model.decoder.layers.*.self_attention.out_proj.weight": "model.language_model.layers.*.linear_attn.out_proj.weight",
            "language_model.decoder.layers.*.self_attention.A_log": "model.language_model.layers.*.linear_attn.A_log",
            "language_model.decoder.layers.*.self_attention.dt_bias": "model.language_model.layers.*.linear_attn.dt_bias",
            # =================================================================
            # Vision Model: Attention
            # =================================================================
            "vision_model.decoder.layers.*.self_attention.linear_proj.weight": "model.visual.blocks.*.attn.proj.weight",
            "vision_model.decoder.layers.*.self_attention.linear_proj.bias": "model.visual.blocks.*.attn.proj.bias",
            # =================================================================
            # Vision Model: MLP
            # =================================================================
            "vision_model.decoder.layers.*.mlp.linear_fc1.weight": "model.visual.blocks.*.mlp.linear_fc1.weight",
            "vision_model.decoder.layers.*.mlp.linear_fc1.bias": "model.visual.blocks.*.mlp.linear_fc1.bias",
            "vision_model.decoder.layers.*.mlp.linear_fc2.weight": "model.visual.blocks.*.mlp.linear_fc2.weight",
            "vision_model.decoder.layers.*.mlp.linear_fc2.bias": "model.visual.blocks.*.mlp.linear_fc2.bias",
            # =================================================================
            # Vision Model: Layer Norms
            # =================================================================
            "vision_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "model.visual.blocks.*.norm1.weight",
            "vision_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_bias": "model.visual.blocks.*.norm1.bias",
            "vision_model.decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "model.visual.blocks.*.norm2.weight",
            "vision_model.decoder.layers.*.mlp.linear_fc1.layer_norm_bias": "model.visual.blocks.*.norm2.bias",
            # =================================================================
            # Vision Model: Final Merger (no deepstack in dense variant)
            # =================================================================
            "vision_model.merger.patch_norm.**": "model.visual.merger.norm.**",
            "vision_model.merger.linear_fc1.weight": "model.visual.merger.linear_fc1.weight",
            "vision_model.merger.linear_fc1.bias": "model.visual.merger.linear_fc1.bias",
            "vision_model.merger.linear_fc2.weight": "model.visual.merger.linear_fc2.weight",
            "vision_model.merger.linear_fc2.bias": "model.visual.merger.linear_fc2.bias",
        }

        mapping_list = []
        for megatron_param, hf_param in param_mappings.items():
            mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

        AutoMapping.register_module_type("GatedDeltaNet", "column")

        mapping_list.extend(
            [
                # =============================================================
                # Language Model: Standard Attention QKV
                # =============================================================
                QKVMapping(
                    megatron_param="language_model.decoder.layers.*.self_attention.linear_qkv.weight",
                    q="model.language_model.layers.*.self_attn.q_proj.weight",
                    k="model.language_model.layers.*.self_attn.k_proj.weight",
                    v="model.language_model.layers.*.self_attn.v_proj.weight",
                ),
                # =============================================================
                # Language Model: Dense MLP (gated: gate_proj + up_proj → linear_fc1)
                # =============================================================
                GatedMLPMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.linear_fc1.weight",
                    gate="model.language_model.layers.*.mlp.gate_proj.weight",
                    up="model.language_model.layers.*.mlp.up_proj.weight",
                ),
                # =============================================================
                # Language Model: GDN (Gated DeltaNet) specific mappings
                # =============================================================
                GDNConv1dMapping(
                    megatron_param="language_model.decoder.layers.*.self_attention.conv1d.weight",
                    hf_param="model.language_model.layers.*.linear_attn.conv1d.weight",
                ),
                GDNLinearMappingSeparate(
                    megatron_param="language_model.decoder.layers.*.self_attention.in_proj.weight",
                    qkv="model.language_model.layers.*.linear_attn.in_proj_qkv.weight",
                    z="model.language_model.layers.*.linear_attn.in_proj_z.weight",
                    b="model.language_model.layers.*.linear_attn.in_proj_b.weight",
                    a="model.language_model.layers.*.linear_attn.in_proj_a.weight",
                ),
                RMSNorm2ZeroCenteredRMSNormMapping(
                    "language_model.decoder.layers.*.self_attention.out_norm.weight",
                    "model.language_model.layers.*.linear_attn.norm.weight",
                ),
                # =============================================================
                # Vision Model: QKV (concatenated format)
                # =============================================================
                ConcatenatedQKVMapping(
                    megatron_param="vision_model.decoder.layers.*.self_attention.linear_qkv.weight",
                    hf_param="model.visual.blocks.*.attn.qkv.weight",
                ),
                ConcatenatedQKVMapping(
                    megatron_param="vision_model.decoder.layers.*.self_attention.linear_qkv.bias",
                    hf_param="model.visual.blocks.*.attn.qkv.bias",
                ),
                # =============================================================
                # Vision Model: Patch embedding (replicated across TP ranks)
                # =============================================================
                ReplicatedMapping(
                    megatron_param="vision_model.patch_embed.proj.**",
                    hf_param="model.visual.patch_embed.proj.**",
                ),
                ReplicatedMapping(
                    megatron_param="vision_model.pos_embed.weight",
                    hf_param="model.visual.pos_embed.weight",
                ),
            ]
        )

        # =================================================================
        # MTP (Multi-Token Prediction) mappings
        # MTP uses standard attention (not GDN) and dense MLP.
        # Megatron VL prefix: language_model.mtp.*
        # HF prefix: mtp.* (top-level, not under model.language_model.)
        # =================================================================
        if not hasattr(self, "_hf_config"):
            logger.warning("No HF config found, skipping MTP mappings.")
            return MegatronMappingRegistry(*mapping_list)

        hf_config = self._hf_config
        num_mtp_layers = getattr(hf_config.text_config, "mtp_num_hidden_layers", None)

        if num_mtp_layers is not None:
            for mtp_layer in range(num_mtp_layers):
                mtp_param_mappings = {
                    f"language_model.mtp.layers.{mtp_layer}.eh_proj.weight": "mtp.fc.weight",
                    f"language_model.mtp.layers.{mtp_layer}.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
                    f"language_model.mtp.layers.{mtp_layer}.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
                    f"language_model.mtp.layers.{mtp_layer}.final_layernorm.weight": "mtp.norm.weight",
                    f"language_model.mtp.layers.{mtp_layer}.transformer_layer.mlp.router.weight": f"mtp.layers.{mtp_layer}.mlp.gate.weight",
                    f"language_model.mtp.layers.{mtp_layer}.transformer_layer.pre_mlp_layernorm.weight": f"mtp.layers.{mtp_layer}.post_attention_layernorm.weight",
                    # Dense MLP pre-MLP layernorm (fused inside the MLP column parallel linear)
                    f"language_model.mtp.layers.{mtp_layer}.transformer_layer.mlp.linear_fc1.layer_norm_weight": f"mtp.layers.{mtp_layer}.post_attention_layernorm.weight",
                    f"language_model.mtp.layers.{mtp_layer}.transformer_layer.self_attention.linear_qkv.layer_norm_weight": f"mtp.layers.{mtp_layer}.input_layernorm.weight",
                    f"language_model.mtp.layers.{mtp_layer}.transformer_layer.self_attention.q_layernorm.weight": f"mtp.layers.{mtp_layer}.self_attn.q_norm.weight",
                    f"language_model.mtp.layers.{mtp_layer}.transformer_layer.self_attention.k_layernorm.weight": f"mtp.layers.{mtp_layer}.self_attn.k_norm.weight",
                    f"language_model.mtp.layers.{mtp_layer}.transformer_layer.self_attention.linear_proj.weight": f"mtp.layers.{mtp_layer}.self_attn.o_proj.weight",
                }
                for megatron_param, hf_param in mtp_param_mappings.items():
                    mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

                mapping_list.extend(
                    [
                        QKVMapping(
                            megatron_param=f"language_model.mtp.layers.{mtp_layer}.transformer_layer.self_attention.linear_qkv.weight",
                            q=f"mtp.layers.{mtp_layer}.self_attn.q_proj.weight",
                            k=f"mtp.layers.{mtp_layer}.self_attn.k_proj.weight",
                            v=f"mtp.layers.{mtp_layer}.self_attn.v_proj.weight",
                        ),
                        # Dense MLP mappings for MTP layers (used by non-MoE models like Qwen3.5-9B).
                        # Megatron dense MLP uses mlp.linear_fc1 (gate+up), mlp.linear_fc2 (down),
                        # and mlp.linear_fc1.layer_norm (pre-MLP layernorm).
                        GatedMLPMapping(
                            megatron_param=f"language_model.mtp.layers.{mtp_layer}.transformer_layer.mlp.linear_fc1.weight",
                            gate=f"mtp.layers.{mtp_layer}.mlp.gate_proj.weight",
                            up=f"mtp.layers.{mtp_layer}.mlp.up_proj.weight",
                        ),
                        AutoMapping(
                            megatron_param=f"language_model.mtp.layers.{mtp_layer}.transformer_layer.mlp.linear_fc2.weight",
                            hf_param=f"mtp.layers.{mtp_layer}.mlp.down_proj.weight",
                        ),
                    ]
                )

        return MegatronMappingRegistry(*mapping_list)


class ExpertMLPDownProjMapping(AutoMapping):
    """Mapping for expert MLP down projection weights between HF and Megatron formats.

    Uses _align_weight_to_shape so both pre-5.0 (transposed) and 5.0+
    (standard) HF expert weight layouts are handled transparently.
    """

    def hf_to_megatron(self, hf_weights: torch.Tensor, megatron_module: nn.Module) -> torch.Tensor:
        global_expert_number = extract_expert_number_from_param(self.megatron_param)
        expert_weight = hf_weights[global_expert_number] if hf_weights.ndim >= 3 else hf_weights

        normalized_param = self._normalize_expert_param_name(self.megatron_param)
        _, target_param = get_module_and_param_from_name(megatron_module, normalized_param)
        expert_weight = _align_weight_to_shape(expert_weight, target_param.shape, "down_proj")
        return super().hf_to_megatron(expert_weight, megatron_module)

    def _validate_patterns(self, *args, **kwargs):
        pass


class ExpertMLPGateUpProjMapping(AutoMapping):
    """Mapping for expert MLP gate+up projection using shared GatedMLPMapping logic.

    Uses _align_weight_to_shape so both pre-5.0 (transposed) and 5.0+
    (standard) HF expert weight layouts are handled transparently.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        GatedMLPMapping._validate_patterns = lambda *args, **kwargs: None

        self._gated_mapping = GatedMLPMapping(
            megatron_param=self.megatron_param,
            gate=f"{self.hf_param}.gate",
            up=f"{self.hf_param}.up",
        )

    def hf_to_megatron(self, hf_weights: Union[torch.Tensor, Dict], megatron_module: nn.Module) -> torch.Tensor:
        global_expert_number = extract_expert_number_from_param(self.megatron_param)
        expert_weight = hf_weights[global_expert_number] if hf_weights.ndim >= 3 else hf_weights

        normalized_param = self._normalize_expert_param_name(self.megatron_param)
        _, target_param = get_module_and_param_from_name(megatron_module, normalized_param)
        target_shape = target_param.shape
        gate_target_shape = (target_shape[0] // 2, target_shape[1])

        if target_shape[0] % 2 != 0:
            raise ValueError(f"Expected even fused dim for {self.megatron_param}, got {target_shape}.")

        if expert_weight.ndim == 3 and expert_weight.shape[0] == 2:
            gate = _align_weight_to_shape(expert_weight[0], gate_target_shape, "gate")
            up = _align_weight_to_shape(expert_weight[1], gate_target_shape, "up")
        else:
            expert_weight = _align_weight_to_shape(expert_weight, target_shape, "gate_up")
            gate, up = torch.chunk(expert_weight, 2, dim=0)

        return self._gated_mapping.hf_to_megatron({"gate": gate, "up": up}, megatron_module)

    def megatron_to_hf(self, megatron_weights: torch.Tensor, megatron_module: nn.Module) -> Dict[str, torch.Tensor]:
        converted = self._gated_mapping.megatron_to_hf(megatron_weights, megatron_module)
        if not converted:
            return {}

        fused: Dict[str, torch.Tensor] = {}
        for name, tensor in converted.items():
            if not name.endswith(".gate"):
                continue
            base_name = name[: -len(".gate")]
            up_tensor = converted.get(f"{base_name}.up")
            if up_tensor is None:
                continue
            concat_dim = 0 if tensor.ndim == 2 else 1
            fused[base_name] = torch.cat([tensor, up_tensor], dim=concat_dim)
        return fused

    def _validate_patterns(self, *args, **kwargs):
        pass


def _align_weight_to_shape(weight: torch.Tensor, target_shape: torch.Size, name: str) -> torch.Tensor:
    """Auto-detect whether a transpose is needed to match the Megatron target shape.

    Transformers <5.0 stored fused expert weights transposed as
    [num_experts, hidden_size, 2*intermediate_size], while transformers 5.0+
    uses the standard nn.Linear convention [num_experts, 2*intermediate_size, hidden_size].
    This helper accepts either layout and transposes only when necessary, so the
    bridge works with both real checkpoints (old format) and toy models or new
    checkpoints created with transformers 5.0+.
    """
    if tuple(weight.shape) == tuple(target_shape):
        return weight
    if weight.ndim == 2 and tuple(weight.t().shape) == tuple(target_shape):
        return weight.t().contiguous()
    raise ValueError(f"Unexpected {name} shape {tuple(weight.shape)}; expected {tuple(target_shape)}.")
