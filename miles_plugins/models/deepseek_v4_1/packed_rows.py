"""Native DeepSeek MXFP4 rows and E8M0 scales. Only the fast decoder needs CUDA."""

import torch

from miles.utils.mxfp4 import dequantize_mxfp4

BLOCK = 32
FORMAT = "deepseek_v41_mxfp4"


def packed_config(config) -> bool:
    return getattr(config, "miles_packed_experts", None) == FORMAT


def row_width(width: int) -> int:
    if width % BLOCK:
        raise ValueError(f"Unaligned MXFP4 input width {width}")
    return width // 2 + width // BLOCK


def pack_rows(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Preserve raw bytes. The release stores I8 packed nibbles and E8M0 scales."""
    if codes.dtype != torch.int8 or scales.dtype != torch.float8_e8m0fnu:
        raise TypeError(f"Unexpected expert dtypes {codes.dtype}, {scales.dtype}")
    height, width = codes.shape
    if scales.shape != (height, row_width(width * 2) - width):
        raise ValueError(f"Inconsistent expert rows {codes.shape}, {scales.shape}")
    return torch.cat((codes.view(torch.uint8), scales.view(torch.uint8)), dim=-1)


def decode_rows(rows: torch.Tensor, width: int) -> torch.Tensor:
    if rows.dtype != torch.uint8 or rows.shape[-1] != row_width(width):
        raise ValueError(f"Invalid MXFP4 rows {rows.shape} for width {width}")
    if rows.is_cuda:
        from miles_plugins.models.deepseek_v4_1.ops.mxfp4 import expand_rows

        return expand_rows(rows.contiguous(), width)
    return dequantize_mxfp4(rows[..., : width // 2], rows[..., width // 2 :], BLOCK)


def decode_dense(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Decode FP8 dense projections using their release 32 x 32 block scales."""
    h, w = weight.shape
    if scales.dtype != torch.float8_e8m0fnu or scales.shape != ((h + BLOCK - 1) // BLOCK, (w + BLOCK - 1) // BLOCK):
        raise ValueError(f"Invalid FP8 scale layout for {weight.shape}")
    factors = torch.exp2(scales.view(torch.uint8).float() - 127.0)
    factors = factors.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return (weight.float() * factors[:h, :w]).bfloat16()
