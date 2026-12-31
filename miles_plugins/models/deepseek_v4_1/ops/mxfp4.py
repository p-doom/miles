"""CUDA-only MXFP4 expansion for the DeepSeek Megatron grouped linears."""

import torch
import triton
import triton.language as tl


@triton.jit
def _expand(packed, result, nbytes, WIDTH: tl.constexpr, STRIDE: tl.constexpr, TILE: tl.constexpr):
    # A two-way expert split can exceed the signed 32-bit output offset range.
    i = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    row = i // (WIDTH // 2)
    col = i % (WIDTH // 2)
    pair = tl.load(packed + row * STRIDE + col, i < nbytes, other=0).to(tl.int32)
    exponent = tl.load(packed + row * STRIDE + WIDTH // 2 + col // 16, i < nbytes, other=127)
    factor = tl.exp2(exponent.to(tl.float32) - 127.0)
    for shift in tl.static_range(2):
        value = (pair >> (4 * shift)) & 15
        m = value & 7
        # The positive E2M1 magnitude table is 0, .5, 1, 1.5, 2, 3, 4, 6.
        mag = tl.where(m < 4, m * 0.5, tl.where(m < 6, m - 2.0, m * 2.0 - 8.0))
        signed = tl.where(value >= 8, -mag, mag)
        tl.store(result + i * 2 + shift, signed * factor, i < nbytes)


def expand_rows(packed: torch.Tensor, width: int) -> torch.Tensor:
    result = torch.empty((*packed.shape[:-1], width), device=packed.device, dtype=torch.bfloat16)
    nbytes = result.numel() // 2
    tile = 512
    _expand[(triton.cdiv(nbytes, tile),)](packed, result, nbytes, width, packed.shape[-1], tile)
    return result
