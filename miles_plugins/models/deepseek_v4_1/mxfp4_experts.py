"""Frozen V4.1 experts for TE grouped GEMMs, adapted from Miles PR #5336.

Keep each EP-local parameter in release precision. Full layer recompute bounds the
lifetime of the decoded weights. TE still computes input gradients through them.
"""

import contextlib
import re

import torch
from megatron.core.extensions.transformer_engine import TEColumnParallelGroupedLinear, TERowParallelGroupedLinear

from miles.utils.lora.utils import is_lora_enabled
from miles_plugins.models.deepseek_v4_1.packed_rows import decode_rows, row_width

_WEIGHT = re.compile(r"weight\d+")


def _keep_bytes(_tensor: torch.Tensor) -> None:
    """The bridge fills all bytes, so TE should not initialize a random weight."""


class _FrozenExperts:
    def register_parameter(self, name, param, **kwargs):
        if param is not None and _WEIGHT.fullmatch(name) and param.dtype != torch.uint8:
            height, width = param.shape
            storage = torch.empty((height, row_width(width)), device=param.device, dtype=torch.uint8)
            param = torch.nn.Parameter(storage, requires_grad=False)
            kwargs.update(init_fn=_keep_bytes, get_rng_state_tracker=None, fp8_meta_index=None)
        super().register_parameter(name, param, **kwargs)

    @contextlib.contextmanager
    def _hide_storage(self):
        # TE's initializer rewraps weights as trainable parameters and the dtype
        # check assumes all parameters have the same dtype as the activations.
        saved = {k: self._parameters.pop(k) for k in list(self._parameters) if _WEIGHT.fullmatch(k)}
        try:
            yield
        finally:
            self._parameters.update(saved)

    def reset_parameters(self, defer_init=False):
        with self._hide_storage():
            super().reset_parameters(defer_init=defer_init)

    def set_activation_dtype(self, inp):
        with self._hide_storage():
            super().set_activation_dtype(inp)

    def _get_weight_tensors(self):
        # One conversion launch per projection for all the local experts.
        rows = torch.stack([self._parameters[f"weight{i}"] for i in range(self.num_gemms)])
        return list(decode_rows(rows, self.in_features).unbind())


class PackedGateUp(_FrozenExperts, TEColumnParallelGroupedLinear):
    """Frozen FC1."""


class PackedDown(_FrozenExperts, TERowParallelGroupedLinear):
    """Frozen FC2."""


def install_packed_experts(args, config, block_spec):
    if not is_lora_enabled(args) or args.trainer_role != "actor":
        raise ValueError("Packed DeepSeek experts require actor LoRA")
    if config.expert_tensor_parallel_size != 1 or config.recompute_granularity != "full":
        raise ValueError("Packed experts require ETP1 and full activation recomputation")
    if not config.bf16 or config.recompute_num_layers != 1:
        raise ValueError("Use BF16 computation and recompute one layer at a time")
    for layer in block_spec.layer_specs:
        experts = layer.submodules.mlp.keywords["submodules"].experts.keywords["submodules"]
        experts.linear_fc1 = PackedGateUp
        experts.linear_fc2 = PackedDown
