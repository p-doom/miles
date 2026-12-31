"""Direct loading for a DeepSeek release with EP-sharded frozen MXFP4 experts."""

import json
import logging
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from miles_plugins.models.deepseek_v4_1.packed_rows import decode_dense, pack_rows

logger = logging.getLogger(__name__)


class NativeShards:
    """Open each native shard once per rank. Engram tables stay memory mapped separately."""

    def __init__(self, path: Path, stack: ExitStack):
        self.path = path
        self.index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        self.stack = stack
        self.files = {}

    def read(self, name: str) -> torch.Tensor:
        filename = self.index[name]
        if filename not in self.files:
            reader = safe_open(self.path / filename, framework="pt", device="cpu")
            self.files[filename] = self.stack.enter_context(reader)
        return self.files[filename].get_tensor(name)

    def projection(self, name: str, device: torch.device) -> torch.Tensor:
        data = self.read(name)
        if data.dtype in (torch.float32, torch.bfloat16):
            return data
        scale = self.read(name.removesuffix("weight") + "scale")
        if ".ffn.experts." in name:
            return pack_rows(data, scale)
        if data.dtype != torch.float8_e4m3fn:
            raise TypeError(f"Unknown dtype for {name}: {data.dtype}")
        return decode_dense(data.to(device), scale.to(device))


@torch.no_grad()
def load_packed(bridge, models, path: Path) -> None:
    """Use mbridge's exact name/TP mappings. Read only the local EP slice per rank."""
    if bridge.mpu.etp_size != 1:
        raise ValueError("Packed expert loading requires ETP1")
    with ExitStack() as stack:
        shards = NativeShards(path, stack)
        for model in models:
            mapping = bridge._weight_name_mapping_mcore_local_to_global(model)
            state = model.state_dict()
            count = nbytes = 0
            for local, global_name in mapping.items():
                target = state[local]
                names = bridge._weight_name_mapping_mcore_to_hf(global_name)
                parts = [shards.projection(name, target.device) for name in names]
                if ".mlp.experts.linear_fc" in local:
                    if target.dtype != torch.uint8 or any(p.dtype != torch.uint8 for p in parts):
                        raise TypeError(f"Expected packed storage for {global_name}")
                    # The gate and up projections are stacked in mbridge's w1, w3 order.
                    source = torch.cat(parts) if len(parts) > 1 else parts[0]
                    count += len(parts)
                    nbytes += source.numel()
                    if count % (3 * bridge.config.num_moe_experts // bridge.mpu.ep_size) == 0:
                        logger.info("EP rank %d read %d expert matrices", bridge.mpu.ep_rank, count)
                else:
                    full = bridge._weight_to_mcore_format(local, parts)
                    split = bridge._weight_split_across_tp(local, full, target, bridge.mpu.tp_size)
                    source = split[bridge.mpu.tp_rank]
                if target.shape != source.shape:
                    raise ValueError(f"{local} from {names}: expected {target.shape}, received {source.shape}")
                target.copy_(source)
            expected = 3 * len({k.split(".mlp.experts.")[0] for k in mapping if ".mlp.experts." in k})
            expected *= bridge.config.num_moe_experts // bridge.mpu.ep_size
            if count == 0 or count != expected:
                raise ValueError(f"Expected {expected} routed matrices per shard, loaded {count}")
            hf = bridge.hf_config
            elements = count * hf.hidden_size * hf.moe_intermediate_size
            if nbytes != (elements // 32) * 17:
                raise ValueError(f"{nbytes} bytes for {elements} routed expert weights")
            logger.info("DeepSeek packed EP rank %d loaded %d matrices (%d bytes)", bridge.mpu.ep_rank, count, nbytes)
