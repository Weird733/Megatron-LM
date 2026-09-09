# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2025, Songlin Yang, Jan Kautz, Ali Hatamizadeh.

# Some of this code was adopted from https://github.com/huggingface/transformers
# This source code is licensed under the Apache license found in the
# LICENSE file in the root directory of this source tree.

import logging
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from megatron.core.dist_checkpointing import ShardedTensor
from megatron.core.dist_checkpointing.mapping import ReplicaId, ShardedTensorFactory
from megatron.core.fp8_utils import get_fp8_align_size
from megatron.core.context_parallel_layout import (
    contiguous_to_zigzag_chunks,
    zigzag_to_contiguous_chunks,
)
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.jit import jit_fuser
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.mamba_context_parallel import (
    _all_to_all_cp2hp,
    _all_to_all_hp2cp,
    _redo_attention_load_balancing,
    _undo_attention_load_balancing,
)
from megatron.core.tensor_parallel import all_to_all, get_cuda_rng_tracker
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.utils import (
    cat_with_oom_fallback,
    ensure_metadata_has_dp_cp_group,
    make_sharded_tensors_for_checkpoint,
    sharded_state_dict_default,
)
from megatron.core.utils import deprecate_inference_params, nvtx_range_pop, nvtx_range_push

try:
    from fla.modules.convolution import causal_conv1d
    from fla.modules.l2norm import l2norm
    from fla.ops.cp import build_cp_context
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    HAVE_FLA = True
except ImportError:
    causal_conv1d = None
    l2norm = None
    chunk_gated_delta_rule = None

    HAVE_FLA = False

logger = logging.getLogger(__name__)


@dataclass
class GatedDeltaNetSubmodules:
    """
    Contains the module specs for the input linear, output norm, and output linear layers.
    """

    in_proj: Union[ModuleSpec, type] = IdentityOp
    out_norm: Union[ModuleSpec, type] = IdentityOp
    out_proj: Union[ModuleSpec, type] = IdentityOp


class GatedDeltaNet(MegatronModule):
    """Gated Delta Net (GDN) layer class

    GDN layer takes input with size [s, b, h]
    and returns output of the same size.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: GatedDeltaNetSubmodules,
        layer_number: int = None,
        bias: bool = False,
        conv_bias: bool = False,
        conv_init: Optional[float] = None,
        use_qk_l2norm: bool = True,
        A_init_range: Tuple[float, float] = (1, 16),
        pg_collection: ProcessGroupCollection = None,
        name: str | None = None,
    ):
        """
        Args:
            config: The config of the model.
            submodules: Contains the module specs for the input and output linear layers.
            layer_number: The layer number of this GDN layer.
            bias: Whether to use bias in the linear layers.
            conv_bias: Whether to use bias in the causal convolution.
            conv_init: The initialization range for the causal convolution weights.
            use_qk_l2norm: Whether to use L2 normalization in the kernel of the gated delta rule.
            A_init_range: The initialization range for the attention weights.
            pg_collection: The required process groups to use for tensor model parallel and context
                parallel.
            name (str | None): module instance name passed top-down from its paranet module
        """

        if not HAVE_FLA:
            raise ImportError(
                "FLA is not installed. Please install it with `pip install flash-linear-attention`."
            )

        super().__init__(config)

        # Attributes from arguments
        self.layer_number = layer_number
        self.bias = bias
        self.conv_bias = conv_bias
        self.conv_init = conv_init
        assert A_init_range[0] >= 0 and A_init_range[1] >= A_init_range[0]
        self.A_init_range = A_init_range
        self.use_qk_l2norm = use_qk_l2norm
        assert pg_collection is not None, "pg_collection must be provided for GatedDeltaNet"
        self.pg_collection = pg_collection
        self.cp_size = self.pg_collection.cp.size()
        self.tp_size = self.pg_collection.tp.size()
        self.sp_size = self.tp_size if config.sequence_parallel else 1

        # Attributes from config
        self.config = config
        self.hidden_size = config.hidden_size
        self.act_fn = config.activation_func
        self.activation = self.act_fn.__name__
        self.conv_kernel_dim = config.linear_conv_kernel_dim
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.num_key_heads = config.linear_num_key_heads
        self.num_value_heads = config.linear_num_value_heads
        self.qk_dim = self.key_head_dim * self.num_key_heads
        self.v_dim = self.value_head_dim * self.num_value_heads
        self.qk_dim_local_tp = self.qk_dim // self.tp_size
        self.v_dim_local_tp = self.v_dim // self.tp_size

        # Headwise CP uses head-parallel layout: each CP rank handles a slice of
        # heads. The static cp_size (== max dynamic cp_size) must evenly divide
        # the per-TP head counts so that every possible runtime cp_size also
        # divides. Chunkwise CP keeps heads local and does not need this split.
        if self.config.linear_cp_mode == "headwise":
            num_key_heads_per_tp = self.num_key_heads // self.tp_size
            num_value_heads_per_tp = self.num_value_heads // self.tp_size
            assert num_key_heads_per_tp % self.cp_size == 0, (
                f"GDN head-parallel CP requires the static (max) cp_size ({self.cp_size}) "
                f"to evenly divide num_key_heads per TP rank ({num_key_heads_per_tp}); "
                f"all runtime dynamic cp_size values divide the static one and so will also divide."
            )
            assert num_value_heads_per_tp % self.cp_size == 0, (
                f"GDN head-parallel CP requires the static (max) cp_size ({self.cp_size}) "
                f"to evenly divide num_value_heads per TP rank ({num_value_heads_per_tp}); "
                f"all runtime dynamic cp_size values divide the static one and so will also divide."
            )

        # Input projection (hidden_states -> q, k, v, gate, beta, alpha)
        # TODO: for now, output gate is forced for GDN.
        # We may remove this restriction in the future.
        self.in_proj_dim = self.qk_dim * 2 + self.v_dim * 2 + self.num_value_heads * 2
        if self.config.fp8:
            fp8_align_size = get_fp8_align_size(self.config.fp8_recipe)
            assert self.in_proj_dim % fp8_align_size == 0, (
                "For FP8, the innermost dimension of the GDN layer "
                "input projection output tensor must be a multiple of 16."
            )
        self.in_proj = build_module(
            submodules.in_proj,
            self.hidden_size,
            self.in_proj_dim,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=bias,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="fc1",
            tp_group=self.pg_collection.tp,
            name=(name + ".in_proj") if name is not None else None,
        )

        # Conv1d for QKV
        self.conv_dim = self.qk_dim * 2 + self.v_dim
        self.conv_dim_local_tp = self.conv_dim // self.tp_size

        # weight shape: [conv_dim, 1, d_conv]
        # bias shape: [conv_dim]
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim_local_tp,
            out_channels=self.conv_dim_local_tp,
            bias=conv_bias,
            kernel_size=self.conv_kernel_dim,
            groups=self.conv_dim_local_tp,
            padding=self.conv_kernel_dim - 1,
            device=torch.cuda.current_device(),
            dtype=config.params_dtype,
        )
        setattr(self.conv1d.weight, "tensor_model_parallel", True)
        setattr(self.conv1d.weight, "partition_dim", 0)
        if conv_bias:
            setattr(self.conv1d.bias, "tensor_model_parallel", True)
            setattr(self.conv1d.bias, "partition_dim", 0)

        # Time step projection (discretization)
        self.num_v_heads_local_tp = self.num_value_heads // self.tp_size
        # dt_bias parameter
        self.dt_bias = nn.Parameter(
            torch.empty(
                self.num_v_heads_local_tp,
                dtype=config.params_dtype,
                device=torch.cuda.current_device(),
            )
        )
        setattr(self.dt_bias, "tensor_model_parallel", True)
        setattr(self.dt_bias, "partition_dim", 0)
        # A_log parameter
        self.A_log = nn.Parameter(
            torch.empty(
                self.num_v_heads_local_tp,
                dtype=config.params_dtype,
                device=torch.cuda.current_device(),
            )
        )
        setattr(self.A_log, "tensor_model_parallel", True)
        setattr(self.A_log, "partition_dim", 0)

        if self.config.deterministic_mode:
            self.gated_delta_rule = torch_chunk_gated_delta_rule
        else:
            self.gated_delta_rule = chunk_gated_delta_rule

        # Output layernorm before projection
        self.out_norm = build_module(
            submodules.out_norm,
            config=self.config,
            hidden_size=self.value_head_dim,
            eps=self.config.layernorm_epsilon,
        )

        self.out_proj = build_module(
            submodules.out_proj,
            self.v_dim,
            self.hidden_size,
            config=self.config,
            init_method=self.config.output_layer_init_method,
            bias=bias,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
            tp_comm_buffer_name="fc2",
            tp_group=self.pg_collection.tp,
            name=(name + ".out_proj") if name is not None else None,
        )

        # Cache for CP context objects consumed by FLA kernels. Rebuilding these per-forward
        # is unsafe under CUDA graph capture because build_cp_context allocates
        # fresh tensors whose memory pointers are baked into the captured graph;
        # on the next call those tensors are reallocated, leaving the replayed
        # graph pointing at stale memory. For non-packed (SBHD) input the
        # cu_seqlens is fully determined by the (static) global sequence length
        # and batch size, so we cache the (cu_seqlens, cp_context) pair keyed on
        # both values.
        self._chunkwise_cp_context_cache = {}

        self.reset_parameters()

    def reset_parameters(self):
        """Reset the parameters."""
        if self.config.perform_initialization:
            with get_cuda_rng_tracker().fork():
                # conv1d.weight
                if self.conv_init is not None:
                    nn.init.uniform_(self.conv1d.weight, -self.conv_init, self.conv_init)
                # dt_bias
                torch.ones(
                    self.num_v_heads_local_tp,
                    out=self.dt_bias.data,
                    dtype=self.config.params_dtype,
                    device=torch.cuda.current_device(),
                )
                # A_log
                A = torch.empty(
                    self.num_v_heads_local_tp,
                    dtype=self.config.params_dtype,
                    device=torch.cuda.current_device(),
                ).uniform_(*self.A_init_range)
                self.A_log.data.copy_(torch.log(A))

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        inference_context: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[int] = None,
        *,
        pg_collection: Optional[ProcessGroupCollection] = None,
        inference_params: Optional[BaseInferenceContext] = None,
        **kwargs,
    ):
        """
        Perform a forward pass through the GDN module.

        Args:
            hidden_states (Tensor): Hidden states.
            attention_mask (Tensor): Attention mask.
            inference_context (Optional[BaseInferenceContext]): Inference context that manages
                KV cache.
            packed_seq_params (Optional[PackedSeqparams]): Parameters used for THD format.
            sequence_len_offset (Optional[int]): Sequence length offset used for
                inference CUDA graphs.

        Return:
            (Tuple[Tensor, Tensor]) GDN output and bias.

        """
        # TODO: Deal with attention_mask

        inference_context = deprecate_inference_params(inference_context, inference_params)

        # Route the CP group to either the headwise (Ulysses-style) path or the
        # chunkwise CP path according to config.linear_cp_mode. The two paths
        # are mutually exclusive — whichever one is active owns the full CP
        # group, and the other is given a size-1 group (None). The unused-path
        # helpers already treat a None group as size 1, avoiding a costly and
        # CUDA-graph-unsafe `torch.distributed.new_group` on every forward.
        base_cp_group = pg_collection.cp if pg_collection is not None else self.pg_collection.cp
        cp_group = resolve_cp_group(base_cp_group, packed_seq_params)
        if self.config.linear_cp_mode == "chunkwise":
            cp_group_chunkwise = cp_group
            cp_group_headwise = None
        elif self.config.linear_cp_mode == "headwise":
            cp_group_chunkwise = None
            cp_group_headwise = cp_group
        elif cp_group.size() == 1:
            cp_group_chunkwise = None
            cp_group_headwise = None
        else:
            raise ValueError(
                f"Unsupported linear_cp_mode {self.config.linear_cp_mode!r}; "
                "expected 'headwise' or 'chunkwise'."
            )
        cp_size_chunkwise = cp_group_chunkwise.size() if cp_group_chunkwise is not None else 1
        cp_size_headwise = cp_group_headwise.size() if cp_group_headwise is not None else 1

        seq_len_local, batch, _ = hidden_states.shape
        seq_len_post_headwise = seq_len_local * self.sp_size * cp_size_headwise
        seq_len_global = seq_len_post_headwise * cp_size_chunkwise

        if inference_context is not None:
            assert (
                inference_context.is_static_batching()
            ), "GDN does not currently support dynamic inference batching."
            assert not self.config.sequence_parallel
            # TODO: support inference
            raise NotImplementedError("GDN does not support inference for now.")

        if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
            assert batch == 1, "Packed sequence expects batch dimension to be 1"
            assert (
                not self.config.deterministic_mode
            ), "Packed sequence does not support deterministic mode."

            # Resolve cu_seqlens with alignment padding handling.
            cu_seqlens_q, seq_lengths_list = self._resolve_cu_seqlens(
                packed_seq_params.cu_seqlens_q_padded,
                packed_seq_params.cu_seqlens_q,
                seq_len_global,
                "cu_seqlens_q",
                cp_size=self.cp_size,
            )
            cu_seqlens_kv = (
                packed_seq_params.cu_seqlens_kv_padded
                if packed_seq_params.cu_seqlens_kv_padded is not None
                else packed_seq_params.cu_seqlens_kv
            )
            assert torch.equal(cu_seqlens_q, cu_seqlens_kv), (
                "Currently only support cu_seqlens_q equals to cu_seqlens_kv, "
                f"but got {cu_seqlens_q=} and {cu_seqlens_kv=}"
            )
            num_packed_seqs = len(seq_lengths_list)
            assert num_packed_seqs > 0, (
                "Number of packed sequences must be greater than 0, "
                f"but got {cu_seqlens_q=} and {cu_seqlens_kv=}"
            )
        else:
            cu_seqlens_q = None
            cu_seqlens_kv = None

        if cp_size_chunkwise > 1:
            if cu_seqlens_q is None:
                # Non-packed input: the only sources of cu_seqlens are the static
                # global sequence length and batch size. Cache both the cu_seqlens
                # tensor and the resulting chunkwise CP context so we don't
                # reallocate them on every forward — those reallocations break
                # CUDA graph capture.
                cache_key = (seq_len_global, batch)
                cached = self._chunkwise_cp_context_cache.get(cache_key)
                if cached is None:
                    cached_cu_seqlens = (
                        torch.arange(batch + 1, device=hidden_states.device, dtype=torch.long)
                        * seq_len_global
                    )
                    cached_ctx = build_cp_context(
                        cu_seqlens=cached_cu_seqlens,
                        group=cp_group_chunkwise,
                        conv1d_kernel_size=self.conv_kernel_dim,
                    )
                    cached = (cached_cu_seqlens, cached_ctx)
                    self._chunkwise_cp_context_cache[cache_key] = cached
                cu_seqlens_q, chunkwise_cp_context = cached
            else:
                chunkwise_cp_context = build_cp_context(
                    cu_seqlens=cu_seqlens_q,
                    group=cp_group_chunkwise,
                    conv1d_kernel_size=self.conv_kernel_dim,
                )
        else:
            chunkwise_cp_context = None

        # Input projection
        nvtx_range_push(suffix="in_proj")
        qkvzba, _ = self.in_proj(hidden_states)
        nvtx_range_pop(suffix="in_proj")

        # Chunkwise CP expects the contiguous-time chunk layout (rank r holds chunks
        # [2r, 2r+1]) inside conv1d / chunk_gated_delta_rule. Megatron attention CP
        # feeds us the zigzag attention-load-balanced layout (rank r holds
        # [r, 2*cp-r-1]), so reshuffle chunks over the CP group with a single
        # all-to-all — no full-sequence gather required.
        # TODO: Move CP layout ownership to a model/region-level scheduler so hybrid models can
        # enter contiguous layout before GDN regions instead of paying module-local conversions.
        if cp_size_chunkwise > 1:
            nvtx_range_push(suffix="zigzag_to_contiguous")
            if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
                qkvzba = zigzag_to_contiguous_chunks(
                    qkvzba, cp_group_chunkwise, seq_dim=0, cu_seqlens=cu_seqlens_q
                )
            else:
                qkvzba = zigzag_to_contiguous_chunks(qkvzba, cp_group_chunkwise, seq_dim=0)
            nvtx_range_pop(suffix="zigzag_to_contiguous")

        # CP All to All: CP to HP (headwise path only; chunkwise keeps cp_group_headwise=None)
        if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
            qkvzba = _thd_a2a_cp2hp(
                qkvzba,
                cu_seqlens_q,
                cp_group_headwise,
                lens=seq_lengths_list,
                split_sections=[
                    self.qk_dim_local_tp,
                    self.qk_dim_local_tp,
                    self.v_dim_local_tp,
                    self.v_dim_local_tp,
                    self.num_value_heads // self.tp_size,
                    self.num_value_heads // self.tp_size,
                ],
            )
        else:
            qkvzba = tensor_a2a_cp2hp(
                qkvzba,
                seq_dim=0,
                head_dim=-1,
                cp_group=cp_group_headwise,
                split_sections=[
                    self.qk_dim_local_tp,
                    self.qk_dim_local_tp,
                    self.v_dim_local_tp,
                    self.v_dim_local_tp,
                    self.num_value_heads // self.tp_size,
                    self.num_value_heads // self.tp_size,
                ],
            )

        # Transpose: s b x --> b s x
        # From sbhd to bshd format
        qkvzba = qkvzba.transpose(0, 1)

        # Split, reorder, and reshape the tensor into q, k, v, gate, beta, alpha
        qkv, gate, beta, alpha = torch.split(
            qkvzba,
            [
                (self.qk_dim_local_tp * 2 + self.v_dim_local_tp) // cp_size_headwise,
                self.v_dim_local_tp // cp_size_headwise,
                self.num_value_heads // self.tp_size // cp_size_headwise,
                self.num_value_heads // self.tp_size // cp_size_headwise,
            ],
            dim=-1,
        )
        gate = gate.reshape(batch, seq_len_post_headwise, -1, self.value_head_dim)
        beta = beta.reshape(batch, seq_len_post_headwise, -1)
        alpha = alpha.reshape(batch, seq_len_post_headwise, -1)

        # Chunkwise CP guards (mirror upstream pre_gated_delta_rule checks).
        if cp_size_chunkwise > 1 and packed_seq_params is None and batch > 1:
            # TODO: If additional gated delta rule backends are added, handle this
            # SBHD + chunkwise CP + batch>1 case per backend instead of
            # unconditionally rejecting it.
            raise ValueError(
                "GDN chunkwise CP with SBHD inputs currently requires micro_batch_size == 1 "
                "because the FLA gated delta rule backend requires a single batch dimension "
                "when cp_context is used. Use packed THD input or micro_batch_size=1."
            )
        if cp_size_chunkwise > 1 and self.config.gdn_conv_pad_alignment is not None:
            raise ValueError(
                "gdn_conv_pad_alignment is incompatible with GDN chunkwise CP. Padding "
                "chunk-local causal-conv inputs can change later chunk numerics."
            )

        # Convolution on qkv
        nvtx_range_push(suffix="conv1d")
        seq_len = qkv.shape[1]
        assert (
            seq_len == seq_len_post_headwise
        ), f"Shape mismatch: {seq_len=} != {seq_len_post_headwise=}"
        qkv_channels_split_sections = [
            self.qk_dim_local_tp,
            self.qk_dim_local_tp,
            self.v_dim_local_tp,
        ]
        conv1d_weight = get_parameter_local_cp(
            self.conv1d.weight,
            dim=0,
            cp_group=cp_group_headwise,
            split_sections=qkv_channels_split_sections,
        )
        conv1d_bias = (
            get_parameter_local_cp(
                self.conv1d.bias,
                dim=0,
                cp_group=cp_group_headwise,
                split_sections=qkv_channels_split_sections,
            )
            if self.conv_bias
            else None
        )
        if self.config.deterministic_mode:
            qkv = qkv.transpose(1, 2).contiguous()  # b, s, d -> b, d, s
            conv_out = F.conv1d(
                input=qkv,  # Torch-native only accept [b, d, s] format input
                weight=conv1d_weight,
                bias=conv1d_bias,
                stride=self.conv1d.stride,
                padding=self.conv1d.padding,
                dilation=self.conv1d.dilation,
                groups=self.conv_dim_local_tp // cp_size_headwise,
            )
            qkv = self.act_fn(conv_out[..., :seq_len])
            qkv = qkv.transpose(1, 2)  # b, d, s -> b, s, d
        else:
            assert self.activation in ["silu", "swish"]
            qkv, _ = causal_conv1d(
                x=qkv,  # FLA conv1d accepts [b, s, d] format input
                weight=conv1d_weight.squeeze(1),  # d, 1, w -> d, w
                bias=conv1d_bias,
                activation=self.activation,
                initial_state=None,
                output_final_state=False,
                cu_seqlens=cu_seqlens_q,
                cp_context=chunkwise_cp_context,
            )
        nvtx_range_pop(suffix="conv1d")

        # Prepare QKV tensors (split, reshape, L2 norm, repeat_interleave, contiguous)
        nvtx_range_push(suffix="prepare_qkv_for_gated_delta_rule")
        query, key, value, gate, beta, alpha = self._prepare_qkv_for_gated_delta_rule(
            qkv, gate, beta, alpha, batch, seq_len, cp_size_headwise
        )
        nvtx_range_pop(suffix="prepare_qkv_for_gated_delta_rule")

        # Calculate g and beta
        nvtx_range_push(suffix="g_and_beta")
        A_log_local_cp = get_parameter_local_cp(
            self.A_log, dim=0, cp_group=cp_group_headwise
        )
        dt_bias_local_cp = get_parameter_local_cp(
            self.dt_bias, dim=0, cp_group=cp_group_headwise
        )
        g, beta = self._compute_g_and_beta(A_log_local_cp, dt_bias_local_cp, alpha, beta)
        nvtx_range_pop(suffix="g_and_beta")

        nvtx_range_push(suffix="gated_delta_rule")
        core_attn_out, last_recurrent_state = self.gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
            cu_seqlens=cu_seqlens_q,
            cp_context=chunkwise_cp_context,
        )
        nvtx_range_pop(suffix="gated_delta_rule")

        # RMSNorm
        nvtx_range_push(suffix="gated_norm")
        norm_out = self._apply_gated_norm(core_attn_out, gate)
        nvtx_range_pop(suffix="gated_norm")

        # Transpose: b s x --> s b x
        # From bshd back to sbhd format
        norm_out = norm_out.reshape(batch, seq_len_post_headwise, -1)
        norm_out = norm_out.transpose(0, 1).contiguous()

        # Inverse of the zigzag -> contiguous reshuffle performed before conv1d.
        # Restores the Megatron attention-load-balanced layout that downstream
        # layers and loss computation expect.
        # TODO: The planned CP layout refactor should keep consecutive GDN layers contiguous and
        # restore zigzag only at SDPA/canonical-layout boundaries.
        if cp_size_chunkwise > 1:
            nvtx_range_push(suffix="contiguous_to_zigzag")
            if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
                norm_out = contiguous_to_zigzag_chunks(
                    norm_out, cp_group=cp_group_chunkwise, seq_dim=0, cu_seqlens=cu_seqlens_q
                )
            else:
                norm_out = contiguous_to_zigzag_chunks(
                    norm_out, cp_group=cp_group_chunkwise, seq_dim=0
                )
            nvtx_range_pop(suffix="contiguous_to_zigzag")

        # CP all to all: HP to CP (headwise path only; chunkwise keeps cp_group_headwise=None)
        if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
            norm_out = _thd_a2a_hp2cp(
                norm_out, cu_seqlens_q, cp_group_headwise, lens=seq_lengths_list
            )
        else:
            norm_out = tensor_a2a_hp2cp(
                norm_out, seq_dim=0, head_dim=-1, cp_group=cp_group_headwise
            )

        # Output projection
        nvtx_range_push(suffix="out_proj")
        out, out_bias = self.out_proj(norm_out)
        nvtx_range_pop(suffix="out_proj")

        return out, out_bias

    @jit_fuser
    def _apply_gated_norm(self, x, gate):
        # Output Norm
        x_dtype = x.dtype
        x = x.reshape(-1, x.shape[-1])
        y = self.out_norm(x)
        # Output gate
        gate = gate.reshape(-1, gate.shape[-1])
        y = y * self.act_fn(gate.float())
        y = y.to(x_dtype)
        return y

    @jit_fuser
    def _prepare_qkv_for_gated_delta_rule(
        self, qkv, gate, beta, alpha, batch, seq_len, cp_size_headwise
    ):
        """
        Prepare query, key, value, gate, beta, alpha tensors for gated delta rule.
        Fuses split, reshape, L2 norm, repeat_interleave, and contiguous operations.
        """
        # Split qkv into query_key and value
        query_key, value = torch.split(
            qkv,
            [
                2 * self.qk_dim_local_tp // cp_size_headwise,
                self.v_dim_local_tp // cp_size_headwise,
            ],
            dim=-1,
        )

        # Reshape query_key and value
        query_key = query_key.reshape(batch, seq_len, -1, self.key_head_dim)
        value = value.reshape(batch, seq_len, -1, self.value_head_dim)

        # Apply L2 norm to query and key
        if self.use_qk_l2norm:
            query_key = l2norm(query_key.contiguous())

        # Split query and key
        split_size = self.qk_dim_local_tp // self.key_head_dim // cp_size_headwise
        query, key = torch.split(query_key, [split_size, split_size], dim=2)

        # Expand query and key if needed (grouped query attention)
        if self.num_value_heads // self.num_key_heads > 1:
            repeat_factor = self.num_value_heads // self.num_key_heads
            query = query.repeat_interleave(repeat_factor, dim=2)
            key = key.repeat_interleave(repeat_factor, dim=2)

        # Make all tensors contiguous
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()
        gate = gate.contiguous()
        beta = beta.contiguous()
        alpha = alpha.contiguous()

        return query, key, value, gate, beta, alpha

    @jit_fuser
    def _compute_g_and_beta(self, A_log_local_cp, dt_bias_local_cp, alpha, beta):
        """
        Compute g (decay) and beta (sigmoid) for gated delta rule.
        Fuses exp, softplus, mul, neg, and sigmoid operations.
        """
        g = -A_log_local_cp.exp() * F.softplus(alpha.float() + dt_bias_local_cp)  # In fp32
        beta = beta.sigmoid()
        return g, beta

    def _resolve_cu_seqlens(
        self, cu_seqlens_padded, cu_seqlens_actual, total_seq_len, name, cp_size: int = 1
    ):
        """Resolve cu_seqlens for packed sequence all-to-all, handling alignment padding.

        Returns ``(cu_seqlens, seq_lengths)`` — the per-sequence lengths as a
        plain list, computed from a single device->host copy so the callers'
        per-layer a2a dispatchers do not re-sync for ``lens``.
        """
        if cu_seqlens_padded is not None:
            cu_seqlens = cu_seqlens_padded
        else:
            cu_seqlens = cu_seqlens_actual

        cu_seqlens_cpu = cu_seqlens.cpu()  # one sync; everything below is host-side
        total_cu = cu_seqlens_cpu[-1].item()
        if total_cu != total_seq_len:
            raise ValueError(
                f"GDN: {name}[-1]={total_cu} does not match "
                f"total_sequence_length={total_seq_len}. "
                f"({cu_seqlens_padded=}, {cu_seqlens_actual=})."
            )

        seq_lengths = cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]
        if (seq_lengths % cp_size != 0).any():
            raise ValueError(
                f"All per-sequence lengths in cu_seqlens must be divisible by cp_size={cp_size}, "
                f"but got lengths: {seq_lengths.tolist()}"
            )

        return cu_seqlens, seq_lengths.tolist()

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None, tp_group=None):
        """Provide a sharded state dictionary for distributed checkpointing."""
        # Guard for cases metadata is not provided
        metadata = ensure_metadata_has_dp_cp_group(metadata)

        sharded_state_dict = {}
        # Parameters
        self._save_to_state_dict(sharded_state_dict, "", keep_vars=True)
        sharded_state_dict = make_sharded_tensors_for_checkpoint(
            sharded_state_dict,
            prefix,
            tensor_parallel_layers_axis_map={
                "A_log": 0,
                "dt_bias": 0,
            },  # parameters sharded across TP
            sharded_offsets=sharded_offsets,
            tp_group=(tp_group if tp_group is not None else self.pg_collection.tp),
            dp_cp_group=metadata['dp_cp_group'],
        )
        # Submodules
        tp_group = tp_group if tp_group is not None else self.pg_collection.tp
        for name, module in self.named_children():
            if name == "conv1d":
                # Add TP sharding for Conv1d
                module_sd = module.state_dict(prefix="", keep_vars=True)
                tp_sharding_map = {f"weight": 0}
                if self.conv_bias:
                    tp_sharding_map[f"bias"] = 0
                module_sharded_sd = make_sharded_tensors_for_checkpoint(
                    module_sd,
                    f"{prefix}{name}.",
                    tp_sharding_map,
                    sharded_offsets,
                    tp_group=tp_group,
                    dp_cp_group=metadata['dp_cp_group'],
                )
            else:
                module_sharded_sd = sharded_state_dict_default(
                    module, f"{prefix}{name}.", sharded_offsets, metadata, tp_group=tp_group
                )

            sharded_state_dict.update(module_sharded_sd)

        # At this point the TP sharding is correctly defined for each tensor, but some of the
        # tensors must be additionally split into separate parts
        in_proj_dim_local_tp = self.in_proj_dim // self.tp_size
        assert sharded_state_dict[f"{prefix}in_proj.weight"].data.size(0) == in_proj_dim_local_tp, (
            in_proj_dim_local_tp,
            sharded_state_dict[f"{prefix}in_proj.weight"],
        )

        sharded_state_dict[f"{prefix}in_proj.weight"] = _split_tensor_factory(
            sharded_state_dict[f"{prefix}in_proj.weight"],
            [
                self.qk_dim_local_tp,
                self.qk_dim_local_tp,
                self.v_dim_local_tp,
                self.v_dim_local_tp,
                self.num_value_heads // self.tp_size,
                self.num_value_heads // self.tp_size,
            ],
            ["query", "key", "value", "z", "beta", "alpha"],
            0,
        )

        conv_layer_name_list = ["conv1d.weight"]
        assert (
            sharded_state_dict[f"{prefix}conv1d.weight"].data.size(0) == self.conv_dim_local_tp
        ), (self.conv_dim_local_tp, sharded_state_dict[f"{prefix}conv1d.weight"])
        if self.conv_bias:
            conv_layer_name_list.append("conv1d.bias")
            assert (
                sharded_state_dict[f"{prefix}conv1d.bias"].data.size(0) == self.conv_dim_local_tp
            ), (self.conv_dim_local_tp, sharded_state_dict[f"{prefix}conv1d.bias"])
        for conv_layer_name in conv_layer_name_list:
            sharded_state_dict[f"{prefix}{conv_layer_name}"] = _split_tensor_factory(
                sharded_state_dict[f"{prefix}{conv_layer_name}"],
                [self.qk_dim_local_tp, self.qk_dim_local_tp, self.v_dim_local_tp],
                ["query", "key", "value"],
                0,
            )

        return sharded_state_dict

    def backward_dw(self):
        """Execute weight gradient computation for all linear layers."""
        self._backward_in_proj()
        self._backward_out_proj()

    def _backward_in_proj(self):
        """Computes weight gradients of input projection layer."""
        self.in_proj.backward_dw()

    def _backward_out_proj(self):
        """Computes weight gradients of output projection layer."""
        self.out_proj.backward_dw()


def _unpack_sequence(x, cu_seqlens, dim=1):
    unpacked_x = []
    cu_seqlens_list = cu_seqlens.tolist()
    num_seqs = len(cu_seqlens_list) - 1
    for i in range(num_seqs):
        idx_start = cu_seqlens_list[i]
        idx_end = cu_seqlens_list[i + 1]
        chunked_index = [slice(None)] * dim + [slice(idx_start, idx_end)]
        unpacked_x.append(x[tuple(chunked_index)])
    return unpacked_x


####################
# Sharded state dict utilities
####################
def _split_tensor_factory(
    orig_sh_ten: ShardedTensor, split_sections: List[int], split_names: List[str], split_dim: int
) -> ShardedTensorFactory:
    """Builds a factory that splits a given ShardedTensor into several independent chunks."""
    assert isinstance(orig_sh_ten, ShardedTensor), type(orig_sh_ten)
    orig_sh_ten_no_data = orig_sh_ten.without_data()  # remove `data` reference

    if sum(split_sections) != orig_sh_ten_no_data.local_shape[split_dim]:
        raise ValueError(
            f"Split sections must cover the whole dimension size, "
            f"got {split_sections=} vs dimensions size "
            f"{orig_sh_ten_no_data.local_shape[split_dim]}"
        )

    assert not isinstance(
        split_sections, int
    ), "Splitting into predefined section sizes is supported (`split_sections` must be a list)"
    assert len(split_sections) == len(split_names), (len(split_sections), len(split_names))

    @torch.no_grad()
    def sh_ten_build_fn(
        key: str, t: torch.Tensor, replica_id: ReplicaId, flattened_range: Optional[slice]
    ):
        factory_sh_ten = replace(
            orig_sh_ten_no_data,
            key=key,
            data=t,
            dtype=t.dtype,
            replica_id=replica_id,
            flattened_range=flattened_range,
        )

        chunk_sh_tens = []
        split_start = 0
        for split_size, split_name in zip(split_sections, split_names):
            split_chunks = factory_sh_ten.narrow(split_dim, split_start, split_size)
            for sh_ten in split_chunks:
                sh_ten.key = f"{sh_ten.key}.{split_name}"
            chunk_sh_tens.extend(split_chunks)
            split_start += split_size

        assert split_start == orig_sh_ten_no_data.local_shape[split_dim], (
            split_start,
            orig_sh_ten_no_data.local_shape[split_dim],
        )
        assert sum(sh_ten.data.numel() for sh_ten in chunk_sh_tens) == t.numel(), (
            chunk_sh_tens,
            t.shape,
        )
        return chunk_sh_tens

    return ShardedTensorFactory(
        orig_sh_ten.key,
        orig_sh_ten.data,
        sh_ten_build_fn,
        cat_with_oom_fallback,
        orig_sh_ten.replica_id,
    )


####################
# Context parallel utilities
####################
def get_parameter_local_cp(
    param: torch.Tensor,
    dim: int,
    cp_group: torch.distributed.ProcessGroup,
    split_sections: Optional[List[int]] = None,
) -> torch.Tensor:
    """Get the local parameter for the current context parallel rank.

    Args:
        param (torch.Tensor): The entire parameter to get the local parameter for.
        dim (int): The dimension to split the parameter along. Usually the dimension of head.
        cp_group (torch.distributed.ProcessGroup): The context parallel group.
        split_sections (Optional[List[int]]): If not None,
            first split the parameter along the dimension dim into sections,
            then get the local hidden parallel weights separately,
            finally concatenate the local hidden parallel weights along the dimension dim.

    Returns:
        torch.Tensor: The local parameter for the current context parallel rank.
    """

    cp_size = cp_group.size() if cp_group is not None else 1
    cp_rank = cp_group.rank() if cp_group is not None else 0

    # No need to split if CP size is 1.
    if cp_size == 1:
        return param

    # Split first if needed.
    if split_sections is not None:
        inputs = torch.split(param, split_sections, dim=dim)
        outputs = []
        for p in inputs:
            p = get_parameter_local_cp(p, dim, cp_group)
            outputs.append(p)
        return torch.cat(outputs, dim=dim)

    # Slice the parameter.
    slices = [slice(None)] * param.dim()
    dim_size = param.size(dim=dim)
    slices[dim] = slice(cp_rank * dim_size // cp_size, (cp_rank + 1) * dim_size // cp_size)
    param = param[slices]
    return param


def tensor_a2a_cp2hp(
    tensor: torch.Tensor,
    seq_dim: int,
    head_dim: int,
    cp_group: torch.distributed.ProcessGroup,
    split_sections: Optional[List[int]] = None,
    undo_attention_load_balancing: bool = True,
):
    """All-to-all context parallel to hidden parallel.

    Args:
        tensor (torch.Tensor): The tensor to all-to-all.
            Currently only support (seq_len, batch, head_dim) shaped tensor.
        seq_dim (int): The dimension of sequence length. Currently only supports seq_dim == 0.
        head_dim (int): The dimension of head. Currently only supports head_dim == -1 or 2.
        cp_group (torch.distributed.ProcessGroup): The context parallel group.
        split_sections (Optional[List[int]]): If not None, split the tensor along the dimension
            head_dim into sections first, then do all-to-all for each section separately,
            finally concatenate the separated tensors along the dimension head_dim.
        undo_attention_load_balancing (bool): Whether to undo the attention load balancing of CP.

    Returns:
        torch.Tensor: The all-to-all tensor.
    """

    cp_size = cp_group.size() if cp_group is not None else 1

    # No need to all-to-all if CP size is 1.
    if cp_size == 1:
        return tensor

    # Limitations of mamba_context_parallel._all_to_all_cp2hp.
    assert seq_dim == 0, f"tensor_a2a_cp2hp only supports seq_dim == 0 for now, but got {seq_dim=}"
    assert (
        head_dim == -1 or head_dim == 2
    ), f"tensor_a2a_cp2hp only supports head_dim == -1 or 2 for now, but got {head_dim=}"
    assert (
        tensor.dim() == 3
    ), f"tensor_a2a_cp2hp only supports 3-d input tensor for now, but got {tensor.dim()=}"

    # Split first if needed. The per-section all-to-alls collapse into a
    # single one: each section is sharded into cp_size hidden chunks, the
    # i-th chunk of every section is concatenated into one contiguous block,
    # and one all-to-all exchanges the blocks. All-to-all is linear so shard
    # composition and the per-section calls commute; the output hidden layout
    # stays [sec0/cp, sec1/cp, ...], identical to the per-section path.
    if split_sections is not None:
        s_in, b_in, h_in = tensor.shape
        flat = tensor.reshape(-1, h_in)  # [s*b, h]
        sections = torch.split(flat, split_sections, dim=1)
        per_rank = [
            torch.cat(
                [torch.split(sec, sec.shape[1] // cp_size, dim=1)[i] for sec in sections], dim=1
            )
            for i in range(cp_size)
        ]
        concat_tensor = torch.cat(per_rank, dim=0)
        tensor = all_to_all(cp_group, concat_tensor).reshape(
            s_in * cp_size, b_in, h_in // cp_size
        )
    else:
        tensor = _all_to_all_cp2hp(tensor, cp_group)

    # Undo attention load balancing last if needed.
    if undo_attention_load_balancing:
        tensor = _undo_attention_load_balancing(tensor, cp_size)
    return tensor


def tensor_a2a_hp2cp(
    tensor: torch.Tensor,
    seq_dim: int,
    head_dim: int,
    cp_group: torch.distributed.ProcessGroup,
    split_sections: Optional[List[int]] = None,
    redo_attention_load_balancing: bool = True,
):
    """All-to-all hidden parallel to context parallel.

    Args:
        tensor (torch.Tensor): The tensor to all-to-all.
            Currently only support (seq_len, batch, head_dim) shaped tensor.
        seq_dim (int): The dimension of sequence length. Currently only supports seq_dim == 0.
        head_dim (int): The dimension of head. Currently only supports head_dim == -1 or 2.
        cp_group (torch.distributed.ProcessGroup): The context parallel group.
        split_sections (Optional[List[int]]): If not None, first split the tensor along the
            dimension head_dim into sections, then do all-to-all for each section separately,
            finally concatenate the separated tensors along the dimension head_dim.
        redo_attention_load_balancing (bool): Whether to redo the attention load balancing of HP.

    Returns:
        torch.Tensor: The all-to-all tensor.
    """

    cp_size = cp_group.size() if cp_group is not None else 1

    # No need to all-to-all if CP size is 1.
    if cp_size == 1:
        return tensor

    # Limitations of mamba_context_parallel._all_to_all_hp2cp.
    assert seq_dim == 0, f"tensor_a2a_hp2cp only supports seq_dim == 0 for now, but got {seq_dim=}"
    assert (
        head_dim == -1 or head_dim == 2
    ), f"tensor_a2a_hp2cp only supports head_dim == -1 or 2 for now, but got {head_dim=}"
    assert (
        tensor.dim() == 3
    ), f"tensor_a2a_hp2cp only supports 3-d input tensor for now, but got {tensor.dim()=}"

    # Redo attention load balancing first if needed.
    if redo_attention_load_balancing:
        tensor = _redo_attention_load_balancing(tensor, cp_size)

    # Split first if needed. Mirroring tensor_a2a_cp2hp, the per-section
    # all-to-alls collapse into a single one: the input hidden is already
    # laid out as [sec0/cp, sec1/cp, ...] (one cp shard per section), so one
    # all-to-all exchanges the sequence blocks. Every received block then
    # carries one cp shard of every section; concatenating the shards along
    # the hidden dimension rebuilds each full section. All-to-all is linear
    # so this commutes with the per-section calls; the output hidden layout
    # stays [sec0, sec1, ...], identical to the per-section path.
    if split_sections is not None:
        s_in, b_in, h_in = tensor.shape
        exchanged = all_to_all(cp_group, tensor.reshape(-1, h_in))  # [s*b*cp, h]
        s_b = s_in // cp_size * b_in
        blocks = torch.split(exchanged, s_b, dim=0)
        out_sections = []
        off = 0
        for sec_size in split_sections:
            shards = [blk[:, off : off + sec_size] for blk in blocks]
            out_sections.append(torch.cat(shards, dim=1))
            off += sec_size
        tensor = torch.cat(out_sections, dim=1).reshape(s_in // cp_size, b_in, -1)
    else:
        tensor = _all_to_all_hp2cp(tensor, cp_group)

    return tensor


####################
# Merged per-batch all-to-all for THD (correct per-sequence undo/redo)
####################
def _thd_chunk_sizes(s, cp_size):
    """torch.chunk(s, 2*cp_size) chunk size distribution (PyTorch semantics).

    Mirrors ATen: chunk_size = ceil(s / n); each chunk takes chunk_size rows
    except the last one, and a trailing empty chunk is dropped (which is why
    the per-seq path raises IndexError when s % ceil(s/(2c)) == 0
    and s < (2c-1)*ceil(s/(2c))). Returns None when a chunk would be empty.
    """
    n = 2 * cp_size
    chunk_size = (s + n - 1) // n
    sizes = []
    start = 0
    for _ in range(n):
        sz = min(chunk_size, s - start)
        if sz <= 0:
            return None
        sizes.append(sz)
        start += sz
    return sizes


def _thd_undo_chunks(x, cp_size):
    """Per-sequence undo (THD path, cp2hp). Mirrors the non-packed branch of
    ``_undo_attention_load_balancing`` exactly: chunk into 2*cp_size chunks
    and reorder [c0, c2, ..., c_{2c-2}, c_{2c-1}, c_{2c-3}, ..., c1] (order
    [0, 2, 3, 1] for cp=2). NOT the identity permutation — skipping it changes
    the forward (see the 2026-08-25 loss regression). Same kernels
    (torch.chunk + cat) as the per-seq path, so empty chunks raise the same
    IndexError.
    """
    n = 2 * cp_size
    chunks = torch.chunk(x, n, dim=0)
    order = [2 * i for i in range(cp_size)] + [n - 2 * i - 1 for i in range(cp_size)]
    return torch.cat([chunks[i] for i in order], dim=0)


def _thd_redo_chunks(x, cp_size):
    """Per-sequence redo (THD path, hp2cp). Mirrors the non-packed branch of
    ``_redo_attention_load_balancing`` exactly: chunk into 2*cp_size chunks
    and reorder [c0, c_{2c-1}, c1, c_{2c-2}, ...] (order [0, 3, 1, 2] for
    cp=2). NOT the identity permutation for cp > 1. Same kernels as the
    per-seq path, so empty chunks raise the same IndexError.
    """
    n = 2 * cp_size
    chunks = torch.chunk(x, n, dim=0)
    order = [None] * n
    order[::2] = range(cp_size)
    order[1::2] = reversed(range(cp_size, n))
    return torch.cat([chunks[i] for i in order], dim=0)


class _MergedA2aCp2hp(torch.autograd.Function):
    """Merged CP-to-HP all-to-all with the per-sequence undo semantics.

    One all-to-all replaces the per-sequence loop. The prep (section split +
    per-rank concatenation) and the exchange are row-wise/linear, so the
    merged result equals the per-sequence a2a results concatenated. The
    load-balancing undo is NOT skipped (it is a non-identity row permutation;
    skipping it broke training, see the 2026-08-25 loss regression): it is
    applied per sequence with the exact ``_undo_attention_load_balancing``
    chunk order, and the hand-written backward inverts it with views + cats
    (no zeros_like/copy per slice — the ZL+TM+Add storms in the profile).
    """

    @staticmethod
    def forward(ctx, tensor, lens, cp_group, split_sections):
        cp_size = cp_group.size()
        s_in, b_in, h_in = tensor.shape
        num_sec = len(split_sections)
        sect = h_in // num_sec if num_sec and h_in % num_sec == 0 else -1
        vec = (
            sect > 0
            and sect % cp_size == 0
            and all(sz == sect for sz in split_sections)
        )
        if vec:
            # Vectorized section split: hidden is [num_sec, cp_size, sect//cp].
            flat = tensor.reshape(s_in, b_in, num_sec, cp_size, sect // cp_size)
            per_rank = flat.permute(3, 0, 1, 2, 4).contiguous()
            concat_tensor = per_rank.reshape(s_in * cp_size, b_in, h_in // cp_size)
        else:
            # Unequal sections: per-section split + per-rank concatenation.
            flat = tensor.reshape(-1, h_in)
            sections = torch.split(flat, split_sections, dim=1)
            concat_tensor = torch.cat(
                [
                    torch.cat(
                        [torch.split(sec, sec.shape[1] // cp_size, dim=1)[i] for sec in sections],
                        dim=1,
                    )
                    for i in range(cp_size)
                ],
                dim=0,
            )
        exchanged = all_to_all(cp_group, concat_tensor).reshape(
            s_in * cp_size, b_in, h_in // cp_size
        )

        # Unpack received blocks into per-sequence rows (identical to the
        # per-seq loop): each source block is [seq1 share, seq2 share, ...],
        # so sequence k's post-exchange rows are its s_k rows split across the
        # cp source blocks.
        s_w = [s // cp_size for s in lens]
        blocks = torch.split(exchanged, sum(s_w), dim=0)
        seq_parts = [[] for _ in lens]
        off = 0
        for k, sw in enumerate(s_w):
            for blk in blocks:
                seq_parts[k].append(blk[off : off + sw])
            off += sw
        # Per-sequence undo (mirrors per-seq tensor_a2a_cp2hp(undo=True)).
        out_parts = []
        for k, s in enumerate(lens):
            seq_rows = torch.cat(seq_parts[k], dim=0)
            out_parts.append(_thd_undo_chunks(seq_rows, cp_size))
        out = torch.cat(out_parts, dim=0)

        ctx.vec = vec
        ctx.lens = lens
        ctx.cp_group = cp_group
        ctx.split_sections = split_sections
        ctx.s_in, ctx.b_in, ctx.h_in = s_in, b_in, h_in
        return out

    @staticmethod
    def backward(ctx, d_out):
        cp_group, lens = ctx.cp_group, ctx.lens
        cp_size = cp_group.size()
        b_in, h_in = ctx.b_in, ctx.h_in
        s_w = [s // cp_size for s in lens]
        n = 2 * cp_size

        # --- undo backward (per sequence) ---
        # out = cat over seqs of undo(seq_rows); undo = chunk(2c) + cat in
        # undo order, so d_seq_rows = cat of the d_out chunks in natural
        # order (views + one cat — the inverse permutation).
        d_seq_outs = torch.split(d_out, [s_w[k] * cp_size for k in range(len(lens))], dim=0)
        d_seq_rows = []
        for k, s in enumerate(lens):
            cs = _thd_chunk_sizes(s, cp_size)
            if cs is None:
                raise IndexError(f"empty chunk for seq len {s} cp {cp_size}")
            order = [2 * i for i in range(cp_size)] + [n - 2 * i - 1 for i in range(cp_size)]
            d_blocks = torch.split(d_seq_outs[k], [cs[o] for o in order], dim=0)
            pos = [0] * n
            for i, o in enumerate(order):
                pos[o] = i
            d_seq_rows.append(torch.cat([d_blocks[pos[j]] for j in range(n)], dim=0))

        # --- unpack backward ---
        # out = cat over seqs; per-seq rows partition each received block, so
        # each block's grad is a cat of the (contiguous) per-seq grad rows.
        d_blocks = []
        for j in range(cp_size):
            d_blocks.append(
                torch.cat(
                    [d_seq_rows[k][j * s_w[k] : (j + 1) * s_w[k]] for k in range(len(lens))],
                    dim=0,
                )
            )
        d_exchanged = torch.cat(d_blocks, dim=0)

        # --- all-to-all backward (reverse comm, equal split) ---
        d_concat = all_to_all(cp_group, d_exchanged)

        # --- prep backward ---
        if ctx.vec:
            d_per_rank = d_concat.reshape(
                cp_size,
                ctx.s_in,
                b_in,
                len(ctx.split_sections),
                ctx.h_in // cp_size // len(ctx.split_sections),
            )
            d_flat = d_per_rank.permute(1, 2, 3, 0, 4)
            return d_flat.reshape(ctx.s_in, b_in, h_in), None, None, None
        # Unequal sections: concat rows = [rank0 block, rank1 ...]; each rank
        # block = sections concatenated along hidden. The section grad is the
        # rank pieces in hidden order — one cat of views.
        d_flat_parts = []
        for j, sec_w in enumerate(ctx.split_sections):
            for i in range(cp_size):
                # d_concat is 3D [S, b, H/cp] (the backward a2a is called on
                # the 3D d_exchanged), so rank block i = rows [i*s_in : ...].
                d_rank = d_concat[i * ctx.s_in : (i + 1) * ctx.s_in]
                h_off = sum(sw // cp_size for sw in ctx.split_sections[:j])
                d_flat_parts.append(d_rank[:, :, h_off : h_off + sec_w // cp_size])
        d_flat = torch.cat(d_flat_parts, dim=-1)
        return d_flat.reshape(ctx.s_in, b_in, h_in), None, None, None


class _MergedA2aHp2cp(torch.autograd.Function):
    """Merged HP-to-CP all-to-all with the per-sequence redo semantics.

    One all-to-all replaces the per-sequence loop. Every rank must end up
    holding the CP-layout share of each sequence; a single all-to-all only
    produces those shares for one sequence, so each sequence is reordered
    (redo — a non-identity permutation for cp > 1 that MUST NOT be skipped,
    see the 2026-08-25 loss regression) and its share r is concatenated into
    window r, mirroring the per-seq path. The received blocks are sliced back
    per sequence, hidden-concatenated in source rank order (cat along hidden,
    the same [s_i/cp, b, -1] semantics as the per-seq path).
    """

    @staticmethod
    def forward(ctx, tensor, lens, cp_group):
        cp_size = cp_group.size()
        b_in, h_in = tensor.shape[1], tensor.shape[2]
        s_w = [s // cp_size for s in lens]
        # Per-sequence redo + per-window concatenation: window r = each
        # sequence's redo rows [r*s_w_k : (r+1)*s_w_k], concatenated.
        redo_seqs = []
        off = 0
        for s in lens:
            redo_seqs.append(_thd_redo_chunks(tensor[off : off + s], cp_size))
            off += s
        concat = torch.cat(
            [
                torch.cat([rs[r * sc : (r + 1) * sc] for rs, sc in zip(redo_seqs, s_w)], dim=0)
                for r in range(cp_size)
            ],
            dim=0,
        )
        exchanged = all_to_all(cp_group, concat)

        blocks = torch.split(exchanged, sum(s_w), dim=0)  # one block per source rank
        seq_parts = [[] for _ in lens]
        off = 0
        for k, sw in enumerate(s_w):
            for blk in blocks:
                seq_parts[k].append(blk[off : off + sw])
            off += sw
        out = torch.cat(
            [
                # cat the per-source shares along hidden (row i of every share)
                # then reshape — NOT a row concat (per-seq _all_to_all_hp2cp).
                torch.cat(parts, dim=-1).reshape(s // cp_size, b_in, -1)
                for s, parts in zip(lens, seq_parts)
            ],
            dim=0,
        )

        ctx.lens = lens
        ctx.cp_group = cp_group
        return out

    @staticmethod
    def backward(ctx, d_out):
        cp_group, lens = ctx.cp_group, ctx.lens
        cp_size = cp_group.size()
        s_w = [s // cp_size for s in lens]
        n = 2 * cp_size
        h_in = d_out.shape[2]

        # --- unpack backward ---
        # out = cat([out[k]]) with out[k] = cat([blk_j[off_k:off_k+sw_k] for j],
        # dim=-1).reshape; the per-seq regions partition each block, so block
        # j's grad = cat of the per-seq hidden slices (views).
        d_seq_rows = torch.split(d_out, s_w, dim=0)
        d_blocks = []
        for j in range(cp_size):
            d_blocks.append(
                torch.cat(
                    [
                        d_seq_rows[k][:, :, j * (h_in // cp_size) : (j + 1) * (h_in // cp_size)]
                        for k in range(len(lens))
                    ],
                    dim=0,
                )
            )
        d_exchanged = torch.cat(d_blocks, dim=0)

        # --- all-to-all backward (reverse comm, equal split) ---
        d_concat = all_to_all(cp_group, d_exchanged)

        # --- redo backward (per sequence) ---
        # window r = cat over seqs of share-r rows (s_w_k rows each), so the
        # per-seq grad rows are slices of d_concat's windows; the redo is the
        # chunk permutation [0, n-1, 1, n-2, ...], undone with an order/pos
        # lookup table and cats of views.
        total_sw = sum(s_w)
        d_windows = torch.split(d_concat, [total_sw] * cp_size, dim=0)
        seq_offs = [0]
        for sw in s_w[:-1]:
            seq_offs.append(seq_offs[-1] + sw)
        d_seq_parts = []
        for k, s in enumerate(lens):
            sc = s_w[k]
            d_share = [d_windows[r][seq_offs[k] : seq_offs[k] + sc] for r in range(cp_size)]
            d_redo = torch.cat(d_share, dim=0)
            cs = _thd_chunk_sizes(s, cp_size)
            if cs is None:
                raise IndexError(f"empty chunk for seq len {s} cp {cp_size}")
            order = []
            for i in range(cp_size):
                order.extend([i, n - 1 - i])
            d_pieces = torch.split(d_redo, [cs[o] for o in order], dim=0)
            pos = [0] * n
            for j, o in enumerate(order):
                pos[o] = j
            d_seq_parts.append(torch.cat([d_pieces[pos[i]] for i in range(n)], dim=0))
        return torch.cat(d_seq_parts, dim=0), None, None


def _thd_merged_a2a_cp2hp(tensor, lens, cp_group, split_sections):
    """Merged CP-to-HP all-to-all for THD packed sequences (one all-to-all
    instead of one per sequence), with the per-sequence undo applied exactly
    as in the per-seq path. Used only for cp_size > 1 (cp=1 early-returns in
    tensor_a2a_cp2hp; undo/redo are identity there).

    The prep/unpack run inside ``_MergedA2aCp2hp`` whose hand-written backward
    replaces autograd's per-narrow zeros_like/copy expansion (the ZL+TM+Add
    storms in the profile) with a few cats of contiguous views.
    """
    return _MergedA2aCp2hp.apply(tensor, lens, cp_group, split_sections)


def _thd_merged_a2a_hp2cp(tensor, lens, cp_group):
    """Merged HP-to-CP all-to-all for THD packed sequences (one all-to-all
    instead of one per sequence), with the per-sequence redo applied exactly
    as in the per-seq path. Used only for cp_size > 1.

    The prep/unpack run inside ``_MergedA2aHp2cp`` whose hand-written backward
    replaces autograd's per-narrow zeros_like/copy expansion (the ZL+TM+Add
    storms in the profile) with a few cats of contiguous views.
    """
    return _MergedA2aHp2cp.apply(tensor, lens, cp_group)


def _thd_a2a_cp2hp(tensor, cu_seqlens, cp_group, split_sections, lens=None):
    """THD CP-to-HP all-to-all dispatcher (merged per-batch path).

    ``lens`` is optional to avoid the device->host sync when the caller
    already resolved it. cp=1 mirrors tensor_a2a_cp2hp's early return (undo
    is the identity permutation there), so the merged path is only entered
    for cp > 1.
    """
    if cp_group is None or cp_group.size() == 1:
        return tensor
    if lens is None:
        lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    return _thd_merged_a2a_cp2hp(tensor, lens, cp_group, split_sections)


def _thd_a2a_hp2cp(tensor, cu_seqlens, cp_group, lens=None):
    """THD HP-to-CP all-to-all dispatcher (mirror of _thd_a2a_cp2hp)."""
    if cp_group is None or cp_group.size() == 1:
        return tensor
    if lens is None:
        lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    return _thd_merged_a2a_hp2cp(tensor, lens, cp_group)


####################
# Torch native gated delta rule
####################
def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    cu_seqlens=None,
    cp_context=None,
):
    # pylint: disable=line-too-long
    '''
    Torch-native implementation of chunked gated delta rule for deterministic mode.
    Need this because FLA is not deterministic.

    Reference: https://github.com/huggingface/transformers/blob/144c8ce2809a2e21914017652700e1ecb450501e/src/transformers/models/qwen3_next/modeling_qwen3_next.py#L470-L547
    '''

    assert (
        cu_seqlens is None
    ), "cu_seqlens is not supported for torch_chunk_gated_delta_rule for now."
    assert (
        cp_context is None
    ), "cp_context is not supported for torch_chunk_gated_delta_rule for now."

    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0
    )

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(
            batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device
        )
        if initial_state is None
        else initial_state.to(value)
    )
    # Every chunk position below is fully overwritten by the loop's direct
    # assignment (not accumulation), and the padded tail is sliced off before
    # returning, so no zero-initialization is needed. Avoids a ZerosLike kernel
    # per call (amplified ~10x under thd packing).
    core_attn_out = torch.empty_like(value)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1
    )

    # for each chunk
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state
