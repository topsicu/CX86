"""Comprehensive IA-32 (x86 32-bit) Instruction Set Specification & Tables."""

from __future__ import annotations
from typing import Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Condition Codes (0..15) for Jcc, SETcc, CMOVcc
# ---------------------------------------------------------------------------

COND_CODES: Dict[str, int] = {
    "o": 0x0,
    "no": 0x1,
    "b": 0x2, "c": 0x2, "nae": 0x2,
    "ae": 0x3, "nb": 0x3, "nc": 0x3,
    "e": 0x4, "z": 0x4,
    "ne": 0x5, "nz": 0x5,
    "be": 0x6, "na": 0x6,
    "a": 0x7, "nbe": 0x7,
    "s": 0x8,
    "ns": 0x9,
    "p": 0xA, "pe": 0xA,
    "np": 0xB, "po": 0xB,
    "l": 0xC, "nge": 0xC,
    "ge": 0xD, "nl": 0xD,
    "le": 0xE, "ng": 0xE,
    "g": 0xF, "nle": 0xF,
}

CANONICAL_CC: Dict[int, str] = {
    0x0: "o", 0x1: "no", 0x2: "b", 0x3: "ae",
    0x4: "e", 0x5: "ne", 0x6: "be", 0x7: "a",
    0x8: "s", 0x9: "ns", 0xA: "p", 0xB: "np",
    0xC: "l", 0xD: "ge", 0xE: "le", 0xF: "g",
}

# Prefix bytes
PREFIX_BYTES: Dict[str, int] = {
    "lock": 0xF0,
    "repne": 0xF2,
    "repnz": 0xF2,
    "rep": 0xF3,
    "repe": 0xF3,
    "repz": 0xF3,
}

SEG_PREFIX_BYTES: Dict[str, int] = {
    "es": 0x26,
    "cs": 0x2E,
    "ss": 0x36,
    "ds": 0x3E,
    "fs": 0x64,
    "gs": 0x65,
}

# Standard 8 ALU operations: index 0..7 (base opcode = index * 8, /digit = index)
ALU_OPS: Dict[str, int] = {
    "add": 0,
    "or": 1,
    "adc": 2,
    "sbb": 3,
    "and": 4,
    "sub": 5,
    "xor": 6,
    "cmp": 7,
}

# Shift / Rotate operations: /digit 0..7
SHIFT_OPS: Dict[str, int] = {
    "rol": 0,
    "ror": 1,
    "rcl": 2,
    "rcr": 3,
    "shl": 4,
    "sal": 4,
    "shr": 5,
    "sar": 7,
}

# Zero-operand simple instructions -> fixed byte tuple
ZERO_OP_INSNS: Dict[str, bytes] = {
    "nop": b"\x90",
    "ret": b"\xC3",
    "retl": b"\xC3",
    "retw": b"\x66\xC3",
    "lret": b"\xCB",
    "lretl": b"\xCB",
    "lretw": b"\x66\xCB",
    "leave": b"\xC9",
    "leavel": b"\xC9",
    "leavew": b"\x66\xC9",
    "hlt": b"\xF4",
    "clc": b"\xF8",
    "stc": b"\xF9",
    "cli": b"\xFA",
    "sti": b"\xFB",
    "cld": b"\xFC",
    "std": b"\xFD",
    "cmc": b"\xF5",
    "lahf": b"\x9F",
    "sahf": b"\x9E",
    "pusha": b"\x60",
    "pushal": b"\x60",
    "pushaw": b"\x66\x60",
    "popa": b"\x61",
    "popal": b"\x61",
    "popaw": b"\x66\x61",
    "pushf": b"\x9C",
    "pushfl": b"\x9C",
    "pushfw": b"\x66\x9C",
    "popf": b"\x9D",
    "popfl": b"\x9D",
    "popfw": b"\x66\x9D",
    "cbtw": b"\x66\x98",
    "cbw": b"\x66\x98",
    "cwtl": b"\x98",
    "cwde": b"\x98",
    "cwtd": b"\x66\x99",
    "cwd": b"\x66\x99",
    "cltd": b"\x99",
    "cdq": b"\x99",
    "int3": b"\xCC",
    "into": b"\xCE",
    "iret": b"\xCF",
    "iretl": b"\xCF",
    "iretw": b"\x66\xCF",
    "xlat": b"\xD7",
    "xlatb": b"\xD7",
    "cpuid": b"\x0F\xA2",
    "rdtsc": b"\x0F\x31",
    "ud2": b"\x0F\x0B",
    "pause": b"\xF3\x90",
    # String instructions (zero-operand forms)
    "movsb": b"\xA4",
    "movsw": b"\x66\xA5",
    "movsl": b"\xA5",
    "movsd_str": b"\xA5",
    "cmpsb": b"\xA6",
    "cmpsw": b"\x66\xA7",
    "cmpsl": b"\xA7",
    "cmpsd_str": b"\xA7",
    "stosb": b"\xAA",
    "stosw": b"\x66\xAB",
    "stosl": b"\xAB",
    "stosd": b"\xAB",
    "lodsb": b"\xAC",
    "lodsw": b"\x66\xAD",
    "lodsl": b"\xAD",
    "lodsd": b"\xAD",
    "scasb": b"\xAE",
    "scasw": b"\x66\xAF",
    "scasl": b"\xAF",
    "scasd": b"\xAF",
    # Zero-operand x87 FPU instructions
    "fwait": b"\x9B",
    "wait": b"\x9B",
    "fnop": b"\xD9\xD0",
    "fchs": b"\xD9\xE0",
    "fabs": b"\xD9\xE1",
    "ftst": b"\xD9\xE4",
    "fxam": b"\xD9\xE5",
    "fld1": b"\xD9\xE8",
    "fldl2t": b"\xD9\xE9",
    "fldl2e": b"\xD9\xEA",
    "fldpi": b"\xD9\xEB",
    "fldlg2": b"\xD9\xEC",
    "fldln2": b"\xD9\xED",
    "fldz": b"\xD9\xEE",
    "f2xm1": b"\xD9\xF0",
    "fyl2x": b"\xD9\xF1",
    "fptan": b"\xD9\xF2",
    "fpatan": b"\xD9\xF3",
    "fprem1": b"\xD9\xF5",
    "fdecstp": b"\xD9\xF6",
    "fincstp": b"\xD9\xF7",
    "fprem": b"\xD9\xF8",
    "fyl2xp1": b"\xD9\xF9",
    "fsqrt": b"\xD9\xFA",
    "fsincos": b"\xD9\xFB",
    "frndint": b"\xD9\xFC",
    "fscale": b"\xD9\xFD",
    "fsin": b"\xD9\xFE",
    "fcos": b"\xD9\xFF",
    "fcompp": b"\xDE\xD9",
    "fucompp": b"\xDA\xE9",
    "fninit": b"\xDB\xE3",
    "finit": b"\x9B\xDB\xE3",
    "fnclex": b"\xDB\xE2",
    "fclex": b"\x9B\xDB\xE2",
    "fxch": b"\xD9\xC9",  # default %st(1)
}

# Fixed-short rel8 loop / jcxz instructions -> opcode byte
REL8_ONLY_BRANCHES: Dict[str, int] = {
    "loopne": 0xE0,
    "loopnz": 0xE0,
    "loope": 0xE1,
    "loopz": 0xE1,
    "loop": 0xE2,
    "jecxz": 0xE3,
}

# Unary Group 3 (`F6` / `F7`) and Group 4/5 (`FE` / `FF`) /digits
UNARY_F6_F7: Dict[str, int] = {
    "not": 2,
    "neg": 3,
    "mul": 4,
    "div": 6,
    "idiv": 7,
}

# Bit test operations (`0F A3/AB/B3/BB` for reg, `0F BA /digit ib` for imm8)
BIT_TEST_OPS: Dict[str, Tuple[int, int]] = {
    "bt": (0xA3, 4),
    "bts": (0xAB, 5),
    "btr": (0xB3, 6),
    "btc": (0xBB, 7),
}

# Move with zero/sign extend: mnemonic -> (opcode2, dst_size_bytes, src_size_bytes)
MOV_EXT_OPS: Dict[str, Tuple[int, int, int]] = {
    "movzbw": (0xB6, 2, 1),
    "movzbl": (0xB6, 4, 1),
    "movzwl": (0xB7, 4, 2),
    "movsbw": (0xBE, 2, 1),
    "movsbl": (0xBE, 4, 1),
    "movswl": (0xBF, 4, 2),
    # Common Intel-ish GAS aliases
    "movzx": (0xB6, 4, 1),
    "movsx": (0xBE, 4, 1),
}

# x87 FPU Memory single-operand instructions: mnemonic -> (esc_byte, modrm_digit)
FPU_MEM_OPS: Dict[str, Tuple[int, int]] = {
    # Load / Store float32 ('s') & float64 ('l') & float80 ('t')
    "flds": (0xD9, 0),
    "fldl": (0xDD, 0),
    "fldt": (0xDB, 5),
    "fsts": (0xD9, 2),
    "fstl": (0xDD, 2),
    "fstps": (0xD9, 3),
    "fstpl": (0xDD, 3),
    "fstpt": (0xDB, 7),
    # Integer Load / Store ('s' = 16-bit, 'l' = 32-bit, 'll'/'q' = 64-bit)
    "filds": (0xDF, 0),
    "fild": (0xDF, 0),
    "fildl": (0xDB, 0),
    "fildll": (0xDF, 5),
    "fildq": (0xDF, 5),
    "fists": (0xDF, 2),
    "fistl": (0xDB, 2),
    "fistps": (0xDF, 3),
    "fistpl": (0xDB, 3),
    "fistpll": (0xDF, 7),
    "fistpq": (0xDF, 7),
    # Float Arithmetic with Memory
    "fadds": (0xD8, 0), "faddl": (0xDC, 0),
    "fmuls": (0xD8, 1), "fmull": (0xDC, 1),
    "fcoms": (0xD8, 2), "fcoml": (0xDC, 2),
    "fcomps": (0xD8, 3), "fcompl": (0xDC, 3),
    "fsubs": (0xD8, 4), "fsubl": (0xDC, 4),
    "fsubrs": (0xD8, 5), "fsubrl": (0xDC, 5),
    "fdivs": (0xD8, 6), "fdivl": (0xDC, 6),
    "fdivrs": (0xD8, 7), "fdivrl": (0xDC, 7),
    # Integer Arithmetic with Memory
    "fiadds": (0xDE, 0), "fiaddl": (0xDA, 0),
    "fimuls": (0xDE, 1), "fimull": (0xDA, 1),
    "ficoms": (0xDE, 2), "ficoml": (0xDA, 2),
    "ficomps": (0xDE, 3), "ficompl": (0xDA, 3),
    "fisubs": (0xDE, 4), "fisubl": (0xDA, 4),
    "fisubrs": (0xDE, 5), "fisubrl": (0xDA, 5),
    "fidivs": (0xDE, 6), "fidivl": (0xDA, 6),
    "fidivrs": (0xDE, 7), "fidivrl": (0xDA, 7),
    # Control / Status Word
    "fldcw": (0xD9, 5),
    "fnstcw": (0xD9, 7),
    "fnstsw": (0xDD, 7),
    "fstcw": (0xD9, 7),
    "fstsw": (0xDD, 7),
}

# SSE / SSE2 Load-Store Pairs: mnemonic -> (mandatory_prefix_bytes, load_op2, store_op2)
SSE_MOV_PAIRS: Dict[str, Tuple[bytes, int, int]] = {
    "movups": (b"", 0x10, 0x11),
    "movupd": (b"\x66", 0x10, 0x11),
    "movss": (b"\xF3", 0x10, 0x11),
    "movsd": (b"\xF2", 0x10, 0x11),
    "movaps": (b"", 0x28, 0x29),
    "movapd": (b"\x66", 0x28, 0x29),
    "movlps": (b"", 0x12, 0x13),
    "movlpd": (b"\x66", 0x12, 0x13),
    "movhps": (b"", 0x16, 0x17),
    "movhpd": (b"\x66", 0x16, 0x17),
    "movdqa": (b"\x66", 0x6F, 0x7F),
    "movdqu": (b"\xF3", 0x6F, 0x7F),
}

# SSE / SSE2 Reg-RM Operations (op xmm_or_mem_src, reg_dst): mnemonic -> (prefix_bytes, op2)
SSE_BINARY_OPS: Dict[str, Tuple[bytes, int]] = {}

for _base, _op2 in (
    ("sqrt", 0x51),
    ("rsqrt", 0x52),
    ("rcp", 0x53),
    ("add", 0x58),
    ("mul", 0x59),
    ("sub", 0x5C),
    ("min", 0x5D),
    ("div", 0x5E),
    ("max", 0x5F),
):
    for _sfx, _pfx in (("ps", b""), ("pd", b"\x66"), ("ss", b"\xF3"), ("sd", b"\xF2")):
        if _base in ("rsqrt", "rcp") and _sfx in ("pd", "sd"):
            continue
        SSE_BINARY_OPS[_base + _sfx] = (_pfx, _op2)

for _base, _op2 in (("and", 0x54), ("andn", 0x55), ("or", 0x56), ("xor", 0x57)):
    SSE_BINARY_OPS[_base + "ps"] = (b"", _op2)
    SSE_BINARY_OPS[_base + "pd"] = (b"\x66", _op2)

SSE_BINARY_OPS.update({
    "ucomiss": (b"", 0x2E),
    "ucomisd": (b"\x66", 0x2E),
    "comiss": (b"", 0x2F),
    "comisd": (b"\x66", 0x2F),
    "cvtss2sd": (b"\xF3", 0x5A),
    "cvtsd2ss": (b"\xF2", 0x5A),
    "cvtps2pd": (b"", 0x5A),
    "cvtpd2ps": (b"\x66", 0x5A),
    "cvtsi2ss": (b"\xF3", 0x2A),
    "cvtsi2ssl": (b"\xF3", 0x2A),
    "cvtsi2sd": (b"\xF2", 0x2A),
    "cvtsi2sdl": (b"\xF2", 0x2A),
    "cvtss2si": (b"\xF3", 0x2D),
    "cvtss2sil": (b"\xF3", 0x2D),
    "cvttss2si": (b"\xF3", 0x2C),
    "cvttss2sil": (b"\xF3", 0x2C),
    "cvtsd2si": (b"\xF2", 0x2D),
    "cvtsd2sil": (b"\xF2", 0x2D),
    "cvttsd2si": (b"\xF2", 0x2C),
    "cvttsd2sil": (b"\xF2", 0x2C),
    "cvtdq2ps": (b"", 0x5B),
    "cvtps2dq": (b"\x66", 0x5B),
    "cvttps2dq": (b"\xF3", 0x5B),
    # MMX / SSE2 packed integer ops
    "pand": (b"\x66", 0xDB),
    "pandn": (b"\x66", 0xDF),
    "por": (b"\x66", 0xEB),
    "pxor": (b"\x66", 0xEF),
    "paddb": (b"\x66", 0xFC),
    "paddw": (b"\x66", 0xFD),
    "paddd": (b"\x66", 0xFE),
    "paddq": (b"\x66", 0xD4),
    "psubb": (b"\x66", 0xF8),
    "psubw": (b"\x66", 0xF9),
    "psubd": (b"\x66", 0xFA),
    "psubq": (b"\x66", 0xFB),
    "pcmpeqb": (b"\x66", 0x74),
    "pcmpeqw": (b"\x66", 0x75),
    "pcmpeqd": (b"\x66", 0x76),
})

# Packed integer operations that have both MMX (no 66 prefix) and SSE2 XMM (66 prefix)
# encodings.  The legacy MMX form has priority when an MMX destination is present.
MMX_PACKED_OPS: Set[str] = {
    "pand", "pandn", "por", "pxor",
    "paddb", "paddw", "paddd", "paddq",
    "psubb", "psubw", "psubd", "psubq",
    "pcmpeqb", "pcmpeqw", "pcmpeqd",
}

# SSE/SSE2 packed/scalar compare predicates with imm8: mnemonic -> mandatory prefix
SSE_CMP_IMM_OPS: Dict[str, bytes] = {
    "cmpps": b"",
    "cmppd": b"\x66",
    "cmpss": b"\xF3",
    "cmpsd": b"\xF2",
}


def split_base_and_size(mnemonic: str, operand_sizes: List[int]) -> Tuple[str, int]:
    """Split a general AT&T mnemonic (e.g., 'movl', 'addw', 'addb', 'mov')
    into `(base_name, size_in_bytes)` using explicit suffix or inferred register operand size.
    """
    m = mnemonic.lower()
    if m.endswith("b") and len(m) > 1:
        cand = m[:-1]
        if cand in ALU_OPS or cand in SHIFT_OPS or cand in UNARY_F6_F7 or cand in (
            "mov", "inc", "dec", "test", "imul", "xchg", "xadd", "cmpxchg"
        ):
            return cand, 1
    if m.endswith("w") and len(m) > 1:
        cand = m[:-1]
        if cand in ALU_OPS or cand in SHIFT_OPS or cand in UNARY_F6_F7 or cand in (
            "mov", "lea", "push", "pop", "inc", "dec", "test", "xchg", "imul",
            "bsf", "bsr", "popcnt", "lzcnt", "tzcnt", "bt", "bts", "btr", "btc",
            "shld", "shrd", "xadd", "cmpxchg"
        ):
            return cand, 2
    if m.endswith("l") and len(m) > 1:
        cand = m[:-1]
        if cand in ALU_OPS or cand in SHIFT_OPS or cand in UNARY_F6_F7 or cand in (
            "mov", "lea", "push", "pop", "inc", "dec", "test", "xchg", "imul",
            "bsf", "bsr", "popcnt", "lzcnt", "tzcnt", "bt", "bts", "btr", "btc",
            "shld", "shrd", "bswap", "xadd", "cmpxchg"
        ):
            return cand, 4

    # Un-suffixed mnemonic: infer from register operands, default 4 bytes (32-bit)
    inferred = 4
    for sz in operand_sizes:
        if sz in (1, 2, 4):
            inferred = sz
            break
    return m, inferred
