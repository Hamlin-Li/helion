from __future__ import annotations

import sys
import unittest

if sys.platform != "darwin":
    raise unittest.SkipTest("Metal tests require macOS")

import torch

import helion
import helion.language as hl

DEVICE = "mps"

_DEFAULT_CONFIG = [helion.Config(block_sizes=[256], num_warps=4)]


# ---------------------------------------------------------------------------
# Kernel definitions
# ---------------------------------------------------------------------------


@helion.kernel(backend="metal", configs=_DEFAULT_CONFIG)
def copy_kernel(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile]
    return out


@helion.kernel(backend="metal", configs=_DEFAULT_CONFIG)
def copy_into(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile]


@helion.kernel(backend="metal", configs=_DEFAULT_CONFIG)
def masked_copy(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.where(mask[tile], x[tile], 0.0)
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestMetalCopy(unittest.TestCase):
    """Copy kernels that test load/store + masking."""

    def test_copy(self) -> None:
        """Aligned size: out[tile] = x[tile] with size 1024."""
        x = torch.randn(1024, device=DEVICE)
        torch.testing.assert_close(copy_kernel(x), x)

    def test_copy_non_aligned(self) -> None:
        """Non-aligned size: mask must be active for correctness."""
        x = torch.randn(1000, device=DEVICE)
        torch.testing.assert_close(copy_kernel(x), x)

    def test_store_no_oob_write(self) -> None:
        """Use a sentinel buffer to detect OOB store writes.

        Allocates a contiguous buffer [N valid | PAD sentinel]. Passes the
        first N elements as the output view. If OOB threads write past
        element N-1, they corrupt the sentinel region.
        """
        n = 999
        pad = 256
        sentinel = 42.0
        buf = torch.full((n + pad,), sentinel, device=DEVICE)
        x = torch.randn(n, device=DEVICE)
        out = buf[:n]
        copy_into(x, out)
        torch.mps.synchronize()
        torch.testing.assert_close(buf[:n], x)
        self.assertTrue(
            (buf[n:] == sentinel).all(),
            "OOB store detected: sentinel region was modified by padding threads",
        )

    def test_store_no_oob_write_size_1(self) -> None:
        """Extreme case: N=1 with block_size=256 → 255 OOB threads."""
        n = 1
        pad = 256
        sentinel = 42.0
        buf = torch.full((n + pad,), sentinel, device=DEVICE)
        x = torch.randn(n, device=DEVICE)
        out = buf[:n]
        copy_into(x, out)
        torch.mps.synchronize()
        torch.testing.assert_close(buf[:n], x)
        self.assertTrue(
            (buf[n:] == sentinel).all(),
            "OOB store detected: sentinel region was modified by padding threads",
        )

    def test_masked_copy(self) -> None:
        """torch.where with a boolean mask exercises _mask_to lowering."""
        x = torch.randn(1024, device=DEVICE)
        mask = torch.randint(0, 2, (1024,), device=DEVICE, dtype=torch.bool)
        result = masked_copy(x, mask)
        expected = torch.where(mask, x, torch.zeros_like(x))
        torch.testing.assert_close(result, expected)

    def test_masked_copy_non_aligned(self) -> None:
        """Masked copy with non-aligned size: both tile mask and user mask active."""
        x = torch.randn(1000, device=DEVICE)
        mask = torch.randint(0, 2, (1000,), device=DEVICE, dtype=torch.bool)
        result = masked_copy(x, mask)
        expected = torch.where(mask, x, torch.zeros_like(x))
        torch.testing.assert_close(result, expected)

    def test_codegen_has_mask(self) -> None:
        """Generated MSL must contain bounds checks for non-aligned sizes."""
        x = torch.randn(999, device=DEVICE)
        code = copy_kernel.bind((x,)).to_triton_code()
        self.assertIn("mask_0", code, "mask variable not found in generated code")
        self.assertIn("if (mask_0)", code, "store guard not found in generated MSL")
        self.assertIn("?", code, "load ternary not found in generated MSL")

    def test_codegen_always_has_mask(self) -> None:
        """Metal always generates masks (force_tile_mask=True) because the
        launcher's threadgroup size can differ from the tile block_size."""
        x = torch.randn(1024, device=DEVICE)
        code = copy_kernel.bind((x,)).to_triton_code()
        self.assertIn("mask_0", code, "mask variable expected even for aligned size")


if __name__ == "__main__":
    unittest.main()
