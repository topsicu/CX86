"""Self-contained Bitstream, PAQ-lite Multi-Context Integer Mixer & Zero-Header Range Coder.

Implements two interchangeable backends sharing the exact same `StreamEncoder` / `StreamDecoder` API:
1. `AdaptiveRangeWriter` / `AdaptiveRangeReader`:
   12-bit probability adaptive binary range coder with count-weighted multi-context
   mixing (Order-0 prior + Order-1 + Order-2 contexts in deterministic integer arithmetic)
   and minimal-byte interval termination.
2. `RawBitWriter` / `RawBitReader`:
   Direct bit-packed stream (`--raw-bits` mode) for transparent bit-level inspection.
"""

from __future__ import annotations
import copy
from typing import Dict, List, Optional, Sequence, Tuple

PROB_BITS = 12
PROB_MAX = 1 << PROB_BITS      # 4096
PROB_HALF = PROB_MAX >> 1      # 2048
TOP_VALUE = 1 << 24

# Byte 0 escape conventions for zero-header range stream:
# - `0xFF`: explicitly marks `--raw-bits` stream (`0xFF` + 1-byte raw flags + raw bits)
# - `0xFE`: byte-stuffing escape if a range-coded stream's first byte happens to be >= 0xFE
RAW_MODE_MARKER = 0xFF
RANGE_ESCAPE_MARKER = 0xFE


class ContextBank:
    """On-demand bank of adaptive binary probability + count models: key -> [p0_12bit, count]."""

    def __init__(self) -> None:
        # Store packed int `(count << 12) | p0` for fast O(1) dict copy during Viterbi DP!
        self.table: Dict[str, int] = {}

    def clone(self) -> "ContextBank":
        c = ContextBank()
        c.table = dict(self.table)
        return c

    def get_p0_cnt(self, key: str, init_p0: int) -> Tuple[int, int]:
        v = self.table.get(key)
        if v is None:
            return init_p0, 0
        return v & 0xFFF, v >> 12

    def update(self, key: str, init_p0: int, bit: int, shift: int = 4) -> None:
        v = self.table.get(key)
        if v is None:
            p0 = init_p0
            cnt = 0
        else:
            p0 = v & 0xFFF
            cnt = v >> 12
        # Adaptive learning rate: faster when count is small (1/8), steadier later (1/16)
        eff_shift = 3 if cnt < 4 else shift
        if bit == 0:
            p0 += (PROB_MAX - p0) >> eff_shift
        else:
            p0 -= p0 >> eff_shift
        p0 = max(1, min(PROB_MAX - 1, p0))
        ncnt = cnt + 1 if cnt < 255 else 255
        self.table[key] = (ncnt << 12) | p0


# ---------------------------------------------------------------------------
# Adaptive Binary Range Coder with Multi-Context Mixing
# ---------------------------------------------------------------------------

class AdaptiveRangeWriter:
    """Bit-exact adaptive binary range encoder with cloneable state for Viterbi DP."""

    def __init__(self) -> None:
        self.ctx = ContextBank()
        self.low: int = 0
        self.range: int = 0xFFFFFFFF
        self.cache: int = -1
        self.ff_count: int = 0
        self.out = bytearray()
        self.exact_bits: float = 0.0  # exact fractional bit accumulator for Viterbi DP cost!

    def clone(self) -> "AdaptiveRangeWriter":
        c = AdaptiveRangeWriter()
        c.ctx = self.ctx.clone()
        c.low = self.low
        c.range = self.range
        c.cache = self.cache
        c.ff_count = self.ff_count
        c.out = bytearray(self.out)
        c.exact_bits = self.exact_bits
        return c

    def _shift_low(self) -> None:
        carry = (self.low >> 32) & 1
        low_top = (self.low >> 24) & 0xFF
        if low_top < 0xFF or carry:
            if self.cache >= 0:
                self.out.append((self.cache + carry) & 0xFF)
            fill = 0x00 if carry else 0xFF
            while self.ff_count > 0:
                self.out.append(fill)
                self.ff_count -= 1
            self.cache = low_top
        else:
            self.ff_count += 1
        self.low = (self.low & 0x00FFFFFF) << 8

    def _encode_with_p0(self, p0: int, bit: int) -> None:
        import math
        prob = (p0 / PROB_MAX) if bit == 0 else ((PROB_MAX - p0) / PROB_MAX)
        self.exact_bits -= math.log2(prob)

        bound = (self.range >> PROB_BITS) * p0
        if bit == 0:
            self.range = bound
        else:
            self.low += bound
            self.range -= bound

        while self.range < TOP_VALUE:
            self.range <<= 8
            self._shift_low()

    def put_bit(self, ctx_key: str, bit: int, init_prob11: int = 1024) -> None:
        init_p0 = max(1, min(PROB_MAX - 1, init_prob11 << 1))
        p0, _ = self.ctx.get_p0_cnt(ctx_key, init_p0)
        self._encode_with_p0(p0, bit)
        self.ctx.update(ctx_key, init_p0, bit)

    def put_bit_mix(self, ctx_keys: Sequence[str], bit: int, init_prob11: int = 1024) -> None:
        """Count-weighted deterministic integer context mixer across Order-0..Order-K contexts."""
        init_p0 = max(1, min(PROB_MAX - 1, init_prob11 << 1))
        num = 0
        den = 0
        for order, ck in enumerate(ctx_keys):
            p_k, cnt_k = self.ctx.get_p0_cnt(ck, init_p0)
            if order == 0:
                w = 4 + min(cnt_k, 12)
            elif order == 1:
                w = cnt_k * 6
            else:
                w = cnt_k * 18
            if w > 0:
                num += w * p_k
                den += w
        p0 = max(1, min(PROB_MAX - 1, num // den)) if den > 0 else init_p0
        self._encode_with_p0(p0, bit)
        for ck in ctx_keys:
            self.ctx.update(ck, init_p0, bit)

    def finish(self) -> bytes:
        orig_low = self.low
        orig_end = self.low + self.range
        for shift in (32, 24, 16, 8):
            mask = (1 << shift) - 1
            cand = (orig_low + mask) & ~mask
            if cand < orig_end:
                self.low = cand
                break
        for _ in range(5):
            self._shift_low()
        raw = bytes(self.out).rstrip(b"\x00")
        if not raw:
            raw = b"\x00"
        if raw[0] >= RANGE_ESCAPE_MARKER:
            raw = bytes([RANGE_ESCAPE_MARKER]) + raw
        return raw


class AdaptiveRangeReader:
    """Matching decoder for `AdaptiveRangeWriter`."""

    def __init__(self, data: bytes) -> None:
        if data and data[0] == RANGE_ESCAPE_MARKER:
            data = data[1:]
        self.ctx = ContextBank()
        self.data = data
        self.pos = 0
        self.range: int = 0xFFFFFFFF
        self.code: int = 0
        for _ in range(4):
            self.code = ((self.code << 8) | self._read_byte()) & 0xFFFFFFFF

    def _read_byte(self) -> int:
        if self.pos < len(self.data):
            b = self.data[self.pos]
            self.pos += 1
            return b
        return 0

    def _decode_with_p0(self, p0: int) -> int:
        bound = (self.range >> PROB_BITS) * p0
        if self.code < bound:
            bit = 0
            self.range = bound
        else:
            bit = 1
            self.code -= bound
            self.range -= bound

        while self.range < TOP_VALUE:
            self.range <<= 8
            self.code = ((self.code << 8) | self._read_byte()) & 0xFFFFFFFF
        return bit

    def get_bit(self, ctx_key: str, init_prob11: int = 1024) -> int:
        init_p0 = max(1, min(PROB_MAX - 1, init_prob11 << 1))
        p0, _ = self.ctx.get_p0_cnt(ctx_key, init_p0)
        bit = self._decode_with_p0(p0)
        self.ctx.update(ctx_key, init_p0, bit)
        return bit

    def get_bit_mix(self, ctx_keys: Sequence[str], init_prob11: int = 1024) -> int:
        init_p0 = max(1, min(PROB_MAX - 1, init_prob11 << 1))
        num = 0
        den = 0
        for order, ck in enumerate(ctx_keys):
            p_k, cnt_k = self.ctx.get_p0_cnt(ck, init_p0)
            if order == 0:
                w = 4 + min(cnt_k, 12)
            elif order == 1:
                w = cnt_k * 6
            else:
                w = cnt_k * 18
            if w > 0:
                num += w * p_k
                den += w
        p0 = max(1, min(PROB_MAX - 1, num // den)) if den > 0 else init_p0
        bit = self._decode_with_p0(p0)
        for ck in ctx_keys:
            self.ctx.update(ck, init_p0, bit)
        return bit


# ---------------------------------------------------------------------------
# Raw Bit-Packed Backend (`--raw-bits` mode)
# ---------------------------------------------------------------------------

class RawBitWriter:
    def __init__(self) -> None:
        self.out = bytearray([RAW_MODE_MARKER])
        self.cur_byte = 0
        self.bit_count = 0
        self.exact_bits: float = 0.0

    def clone(self) -> "RawBitWriter":
        c = RawBitWriter()
        c.out = bytearray(self.out)
        c.cur_byte = self.cur_byte
        c.bit_count = self.bit_count
        c.exact_bits = self.exact_bits
        return c

    def put_bit(self, ctx_key: str, bit: int, init_prob11: int = 1024) -> None:
        self.exact_bits += 1.0
        self.cur_byte = (self.cur_byte << 1) | (bit & 1)
        self.bit_count += 1
        if self.bit_count == 8:
            self.out.append(self.cur_byte)
            self.cur_byte = 0
            self.bit_count = 0

    def put_bit_mix(self, ctx_keys: Sequence[str], bit: int, init_prob11: int = 1024) -> None:
        self.put_bit("", bit)

    def finish(self) -> bytes:
        if self.bit_count > 0:
            self.out.append(self.cur_byte << (8 - self.bit_count))
            self.cur_byte = 0
            self.bit_count = 0
        return bytes(self.out)


class RawBitReader:
    def __init__(self, data: bytes) -> None:
        assert data and data[0] == RAW_MODE_MARKER
        self.data = data[1:]
        self.byte_pos = 0
        self.bit_pos = 8
        self.cur_byte = 0

    def get_bit(self, ctx_key: str, init_prob11: int = 1024) -> int:
        if self.bit_pos == 8:
            if self.byte_pos < len(self.data):
                self.cur_byte = self.data[self.byte_pos]
                self.byte_pos += 1
            else:
                self.cur_byte = 0
            self.bit_pos = 0
        bit = (self.cur_byte >> (7 - self.bit_pos)) & 1
        self.bit_pos += 1
        return bit

    def get_bit_mix(self, ctx_keys: Sequence[str], init_prob11: int = 1024) -> int:
        return self.get_bit("")


# ---------------------------------------------------------------------------
# High-Level Structured Primitives
# ---------------------------------------------------------------------------

class StreamEncoder:
    def __init__(self, raw_mode: bool = False) -> None:
        self.raw_mode = raw_mode
        self.backend = RawBitWriter() if raw_mode else AdaptiveRangeWriter()

    def clone(self) -> "StreamEncoder":
        c = StreamEncoder.__new__(StreamEncoder)
        c.raw_mode = self.raw_mode
        c.backend = self.backend.clone()
        return c

    @property
    def bit_cost(self) -> float:
        return self.backend.exact_bits

    def bit(self, ctx: str, b: int, p0_11: int = 1024) -> None:
        self.backend.put_bit(ctx, b & 1, p0_11)

    def bit_exact(self, b: int, p0_12: int) -> None:
        """Encode a bit with an exact known mathematical probability `p0_12` in `[1..4095]` (no table adaptation)."""
        p0_clamped = max(1, min(PROB_MAX - 1, p0_12))
        if self.raw_mode:
            self.backend.put_bit("", b & 1)
        else:
            self.backend._encode_with_p0(p0_clamped, b & 1)  # type: ignore[union-attr]

    def bit_mix(self, ctxs: Sequence[str], b: int, p0_11: int = 1024) -> None:
        self.backend.put_bit_mix(ctxs, b & 1, p0_11)

    def uint_bits(self, ctx: str, val: int, nbits: int) -> None:
        if nbits <= 0:
            return
        node = 1
        for i in range(nbits - 1, -1, -1):
            b = (val >> i) & 1
            ckey = f"{ctx}:{node}" if node < 64 else f"{ctx}:b{i}"
            self.backend.put_bit(ckey, b)
            node = (node << 1) | b

    def uint_bits_mix(self, base_ctx: str, prev_ctx: str, val: int, nbits: int, root_priors: Optional[Dict[int, int]] = None) -> None:
        """Encode `nbits` binary tree mixing Order-0 (`base_ctx`) + Order-1 (`prev_ctx`)."""
        if nbits <= 0:
            return
        node = 1
        for i in range(nbits - 1, -1, -1):
            b = (val >> i) & 1
            p0 = root_priors.get(node, 1024) if root_priors else 1024
            self.backend.put_bit_mix((f"{base_ctx}:{node}", f"{base_ctx}:{prev_ctx}:{node}"), b, p0)
            node = (node << 1) | b

    def index(self, ctx: str, val: int, count: int) -> None:
        if count <= 1:
            return
        k = count.bit_length() - 1
        u = (1 << (k + 1)) - count
        if val < u:
            self.uint_bits(ctx, val, k)
        else:
            v = val + u
            self.uint_bits(ctx, v >> 1, k)
            self.backend.put_bit(f"{ctx}:tail", v & 1)

    def var_uint(self, ctx: str, val: int) -> None:
        assert val >= 0
        if val == 0:
            self.bit(f"{ctx}:z", 1, 950)
            return
        self.bit(f"{ctx}:z", 0, 950)
        if val <= 4:
            self.bit(f"{ctx}:t1", 1, 800)
            self.uint_bits(f"{ctx}:u2", val - 1, 2)
        elif val <= 20:
            self.bit(f"{ctx}:t1", 0, 800)
            self.bit(f"{ctx}:t2", 1, 850)
            self.uint_bits(f"{ctx}:u4", val - 5, 4)
        elif val <= 276:
            self.bit(f"{ctx}:t1", 0, 800)
            self.bit(f"{ctx}:t2", 0, 850)
            self.bit(f"{ctx}:t3", 1, 800)
            self.uint_bits(f"{ctx}:u8", val - 21, 8)
        elif val <= 0xFFFF:
            self.bit(f"{ctx}:t1", 0, 800)
            self.bit(f"{ctx}:t2", 0, 850)
            self.bit(f"{ctx}:t3", 0, 800)
            self.bit(f"{ctx}:t4", 1, 900)
            self.uint_bits(f"{ctx}:u16", val, 16)
        elif val <= 0xFFFFFFFF:
            self.bit(f"{ctx}:t1", 0, 800)
            self.bit(f"{ctx}:t2", 0, 850)
            self.bit(f"{ctx}:t3", 0, 800)
            self.bit(f"{ctx}:t4", 0, 900)
            self.bit(f"{ctx}:t5", 1, 500)
            self.uint_bits(f"{ctx}:u32", val, 32)
        else:
            self.bit(f"{ctx}:t1", 0, 800)
            self.bit(f"{ctx}:t2", 0, 850)
            self.bit(f"{ctx}:t3", 0, 800)
            self.bit(f"{ctx}:t4", 0, 900)
            self.bit(f"{ctx}:t5", 0, 500)
            self.uint_bits(f"{ctx}:u64_lo", val & 0xFFFFFFFF, 32)
            self.uint_bits(f"{ctx}:u64_hi", (val >> 32) & 0xFFFFFFFF, 32)

    def var_sint(self, ctx: str, val: int) -> None:
        if val == 0:
            self.bit(f"{ctx}:sz", 1, 1050)
            return
        self.bit(f"{ctx}:sz", 0, 1050)
        if val == 1:
            self.bit(f"{ctx}:one", 1, 1100)
            return
        self.bit(f"{ctx}:one", 0, 1100)
        self.bit(f"{ctx}:sgn", 1 if val < 0 else 0, 1550)
        mag = (-val - 1) if val < 0 else (val - 2)
        self.var_uint(f"{ctx}:mag", mag)

    def finish(self) -> bytes:
        return self.backend.finish()


class StreamDecoder:
    def __init__(self, data: bytes) -> None:
        if not data:
            raise ValueError("Empty CX86 stream")
        self.raw_mode = (data[0] == RAW_MODE_MARKER)
        self.backend = RawBitReader(data) if self.raw_mode else AdaptiveRangeReader(data)

    def bit(self, ctx: str, p0_11: int = 1024) -> int:
        return self.backend.get_bit(ctx, p0_11)

    def bit_exact(self, p0_12: int) -> int:
        p0_clamped = max(1, min(PROB_MAX - 1, p0_12))
        if self.raw_mode:
            return self.backend.get_bit("")
        return self.backend._decode_with_p0(p0_clamped)  # type: ignore[union-attr]

    def bit_mix(self, ctxs: Sequence[str], p0_11: int = 1024) -> int:
        return self.backend.get_bit_mix(ctxs, p0_11)

    def uint_bits(self, ctx: str, nbits: int) -> int:
        if nbits <= 0:
            return 0
        val = 0
        node = 1
        for i in range(nbits - 1, -1, -1):
            ckey = f"{ctx}:{node}" if node < 64 else f"{ctx}:b{i}"
            b = self.backend.get_bit(ckey)
            val = (val << 1) | b
            node = (node << 1) | b
        return val

    def uint_bits_mix(self, base_ctx: str, prev_ctx: str, nbits: int, root_priors: Optional[Dict[int, int]] = None) -> int:
        if nbits <= 0:
            return 0
        val = 0
        node = 1
        for i in range(nbits - 1, -1, -1):
            p0 = root_priors.get(node, 1024) if root_priors else 1024
            b = self.backend.get_bit_mix((f"{base_ctx}:{node}", f"{base_ctx}:{prev_ctx}:{node}"), p0)
            val = (val << 1) | b
            node = (node << 1) | b
        return val

    def index(self, ctx: str, count: int) -> int:
        if count <= 1:
            return 0
        k = count.bit_length() - 1
        u = (1 << (k + 1)) - count
        x = self.uint_bits(ctx, k)
        if x < u:
            return x
        tail = self.backend.get_bit(f"{ctx}:tail")
        return ((x << 1) | tail) - u

    def var_uint(self, ctx: str) -> int:
        if self.bit(f"{ctx}:z", 950) == 1:
            return 0
        if self.bit(f"{ctx}:t1", 800) == 1:
            return self.uint_bits(f"{ctx}:u2", 2) + 1
        if self.bit(f"{ctx}:t2", 850) == 1:
            return self.uint_bits(f"{ctx}:u4", 4) + 5
        if self.bit(f"{ctx}:t3", 800) == 1:
            return self.uint_bits(f"{ctx}:u8", 8) + 21
        if self.bit(f"{ctx}:t4", 900) == 1:
            return self.uint_bits(f"{ctx}:u16", 16)
        if self.bit(f"{ctx}:t5", 500) == 1:
            return self.uint_bits(f"{ctx}:u32", 32)
        lo = self.uint_bits(f"{ctx}:u64_lo", 32)
        hi = self.uint_bits(f"{ctx}:u64_hi", 32)
        return (hi << 32) | lo

    def var_sint(self, ctx: str) -> int:
        if self.bit(f"{ctx}:sz", 1050) == 1:
            return 0
        if self.bit(f"{ctx}:one", 1100) == 1:
            return 1
        neg = self.bit(f"{ctx}:sgn", 1550) == 1
        mag = self.var_uint(f"{ctx}:mag")
        return -(mag + 1) if neg else (mag + 2)
