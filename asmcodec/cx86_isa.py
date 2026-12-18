"""CX86-Ultra Compact Machine Code Architecture Specification."""

from __future__ import annotations
from typing import Dict, List

from .x86_isa import (
    ALU_OPS,
    BIT_TEST_OPS,
    COND_CODES,
    FPU_MEM_OPS,
    MMX_PACKED_OPS,
    MOV_EXT_OPS,
    REL8_ONLY_BRANCHES,
    SHIFT_OPS,
    SSE_BINARY_OPS,
    SSE_CMP_IMM_OPS,
    SSE_MOV_PAIRS,
    UNARY_F6_F7,
    ZERO_OP_INSNS,
)

# ---------------------------------------------------------------------------
# Standard x86-32 C / POSIX ABI Static Symbol Dictionary (64 entries -> 6 bits)
# Ordered by universal C frequency so sorted delta indices are tiny (0, 1, 2...)!
# ---------------------------------------------------------------------------

STD_ABI_SYMBOLS: List[str] = [
    "printf", "puts", "scanf", "fgets", "stdin", "stdout", "stderr", "putchar",
    "getchar", "fflush", "malloc", "calloc", "realloc", "free", "memcpy", "memset",
    "strlen", "strcmp", "strcpy", "atoi", "exit", "logf", "log2f", "expf",
    "sqrtf", "sqrt", "log", "log2", "exp", "fopen", "fclose", "fprintf",
    "fscanf", "sprintf", "sscanf", "fread", "fwrite", "fseek", "ftell", "feof",
    "perror", "remove", "rename", "memmove", "memcmp", "strncpy", "strncmp", "strcat",
    "strchr", "strstr", "atol", "atof", "strtol", "strtoul", "strtod", "_exit",
    "abort", "qsort", "bsearch", "rand", "srand", "time", "clock", "errno",
]
assert len(STD_ABI_SYMBOLS) == 64
STD_ABI_SYM_TO_IDX: Dict[str, int] = {s: i for i, s in enumerate(STD_ABI_SYMBOLS)}

# 32-char compact identifier alphabet (`a-z`, `_`, `0-4`)
IDENT_ALPHABET = "etaoinshrdlcumwfgypbvkjxqz_01234"
assert len(IDENT_ALPHABET) == 32
IDENT_CHAR_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(IDENT_ALPHABET)}

# ---------------------------------------------------------------------------
# CX86-Ultra 32 Opcodes (5-bit Opcode Tree: 12 Macro-Ops + 19 Tier-1 + 1 Tier-2)
# Ordered so opcodes 0..15 (msb=0) are the hottest universal operations!
# ---------------------------------------------------------------------------

OP_M_PROLOGUE       = 0   # pushl %ebp; movl %esp, %ebp [+ callee saves] [+ subl $k*4, %esp]
OP_M_EPILOGUE       = 1   # [eax=0|1] [+ addl $k*4, %esp] [+ pop callee] [+ leave|pop ebp] + ret (1+ insns!)
OP_M_CALL_SEQ       = 2   # [subl $pad, %esp] + [push arg]* + call sym [+ addl $clean, %esp]
OP_M_ESP_CALL       = 3   # [subl $N, %esp] + (movl/fstpl/fstps/movsd/movss ..., k(%esp))+ + call sym [+ addl $M, %esp]
OP_M_CMP_JCC        = 4   # cmpl/cmpb op1, op2; j<cc> target
OP_M_TEST_JCC       = 5   # testl %reg, %reg; j<cc> target
OP_M_LOAD_ALU       = 6   # movl src1, %reg; <alu>l src2, %reg [+ movl %reg, dst_mem]
OP_M_ZERO_REG       = 7   # xorl %reg, %reg (or xorps/xorpd %xmm, %xmm)

OP_MOV_RR           = 8   # movl %r_src, %r_dst
OP_MOV_IR           = 9   # movl $imm, %r_dst
OP_MOV_MR           = 10  # movl mem, %r_dst
OP_MOV_RM           = 11  # movl %r_src, mem
OP_ALU_RR           = 12  # <alu8> %r_src, %r_dst
OP_ALU_IR           = 13  # <alu8> $imm, %r_dst
OP_INC_DEC          = 14  # incl/decl reg | mem
OP_JMP_LOOP         = 15  # jmp | loop | loope | loopne | jecxz local_label

OP_M_REPEAT         = 16  # LZ77 intra-module repeat of >= 2 earlier IA-32 instructions!
OP_M_LOOP_LATCH     = 17  # (decl %reg; jnz/jz lbl) OR ((incl|decl) %reg; cmpl bound, %reg; j<cc> lbl)
OP_M_DIV32          = 18  # (cltd; idivl rm32) | (xorl %edx, %edx; divl rm32)
OP_M_SYS_EXIT       = 19  # movl $1, %eax; (movl $code, %ebx | xorl %ebx, %ebx); int $0x80

OP_MOV_IM           = 20  # movl $imm, mem
OP_ALU_MEM          = 21  # <alu8> (mem->reg | reg->mem | imm->mem)
OP_PUSH             = 22  # pushl reg | imm | mem
OP_POP              = 23  # popl reg | mem
OP_LEA              = 24  # leal mem, %r_dst
OP_JCC              = 25  # j<cc> local_label
OP_UNARY_32         = 26  # negl / notl / mull / divl / idivl / imull(1-op) r/m32, or cltd / leave
OP_IMUL             = 27  # imull 2-op or 3-op
OP_SHIFT_32         = 28  # shll / shrl / sarl / sall / rcll / rcrl / roll / rorl
OP_BYTE_EXT         = 29  # movb / addb / cmpb / movzbl / movzwl / set<cc>
OP_SSE_FPU          = 30  # SSE scalar & x87 FPU common ops
OP_T2_GENERIC       = 31  # Universal Orthogonal IA-32 Escape: ANY x86-32 instruction!

OPCODE_NAMES: Dict[int, str] = {
    OP_M_PROLOGUE: "M_PROLOGUE",
    OP_M_EPILOGUE: "M_EPILOGUE",
    OP_M_CALL_SEQ: "M_CALL_SEQ",
    OP_M_ESP_CALL: "M_ESP_CALL",
    OP_M_CMP_JCC: "M_CMP_JCC",
    OP_M_TEST_JCC: "M_TEST_JCC",
    OP_M_LOAD_ALU: "M_LOAD_ALU",
    OP_M_ZERO_REG: "M_ZERO_REG",
    OP_MOV_RR: "MOV_RR",
    OP_MOV_IR: "MOV_IR",
    OP_MOV_MR: "MOV_MR",
    OP_MOV_RM: "MOV_RM",
    OP_ALU_RR: "ALU_RR",
    OP_ALU_IR: "ALU_IR",
    OP_INC_DEC: "INC_DEC",
    OP_JMP_LOOP: "JMP_LOOP",
    OP_M_REPEAT: "M_REPEAT",
    OP_M_LOOP_LATCH: "M_LOOP_LATCH",
    OP_M_DIV32: "M_DIV32",
    OP_M_SYS_EXIT: "M_SYS_EXIT",
    OP_MOV_IM: "MOV_IM",
    OP_ALU_MEM: "ALU_MEM",
    OP_PUSH: "PUSH",
    OP_POP: "POP",
    OP_LEA: "LEA",
    OP_JCC: "JCC",
    OP_UNARY_32: "UNARY_32",
    OP_IMUL: "IMUL",
    OP_SHIFT_32: "SHIFT_32",
    OP_BYTE_EXT: "BYTE_EXT",
    OP_SSE_FPU: "SSE_FPU",
    OP_T2_GENERIC: "T2_GENERIC",
}


def _build_universal_mnemonic_catalog() -> List[str]:
    s = set()
    s.update(ZERO_OP_INSNS.keys())
    s.discard("movsd_str")
    s.discard("cmpsd_str")
    s.update(["movsd", "cmpsd", "retw", "enter", "int", "jcxz", "call", "calll", "jmp", "jmpl"])
    s.update(REL8_ONLY_BRANCHES.keys())
    for cc in COND_CODES:
        s.add("j" + cc)
        s.add("set" + cc)
        s.add("cmov" + cc)
        s.add("cmov" + cc + "l")
        s.add("cmov" + cc + "w")
    s.update(SSE_MOV_PAIRS.keys())
    s.update(["movd", "movq"])
    s.update(SSE_BINARY_OPS.keys())
    s.update(["fnstsw", "fstsw", "fld", "fst", "fstp", "ffree", "fcom", "fcomp", "fucom", "fucomp",
              "faddp", "fmulp", "fsubp", "fsubrp", "fdivp", "fdivrp", "fadd", "fmul", "fsub", "fsubr",
              "fdiv", "fdivr", "fcomi", "fcomip", "fucomi", "fucomip"])
    s.update(FPU_MEM_OPS.keys())
    s.update(MOV_EXT_OPS.keys())
    for base in list(ALU_OPS.keys()) + list(SHIFT_OPS.keys()) + list(UNARY_F6_F7.keys()) + [
        "mov", "inc", "dec", "test", "xchg", "xadd", "cmpxchg"
    ]:
        s.update([base, base + "b", base + "w", base + "l"])
    for base in ["lea", "push", "pop", "imul", "bsf", "bsr", "popcnt", "lzcnt", "tzcnt",
                 "bt", "bts", "btr", "btc", "shld", "shrd", "bswap"]:
        s.update([base, base + "w", base + "l"])

    # Keep the original sorted catalogue prefix stable so existing CX86 streams
    # retain their mnemonic indices. Newly supported fallback forms are appended.
    base_catalog = sorted(s)
    extras = [
        "lret", "lretl", "lretw", "ljmp", "ljmpw", "lcall", "lcallw",
        *sorted(MMX_PACKED_OPS),
        *sorted(SSE_CMP_IMM_OPS),
    ]
    return base_catalog + [m for m in extras if m not in s]


UNIVERSAL_MNEMONICS: List[str] = _build_universal_mnemonic_catalog()
MNEMONIC_TO_IDX: Dict[str, int] = {m: i for i, m in enumerate(UNIVERSAL_MNEMONICS)}

# Data item type tags (3 bits: 0..7)
DATA_ASCIZ  = 0
DATA_LONG   = 1
DATA_SPACE  = 2
DATA_FLOAT  = 3
DATA_DOUBLE = 4
DATA_ASCII  = 5
DATA_SMALL  = 6
DATA_ALIGN  = 7

# Memory addressing mode tags (3 bits: 0..7)
MEM_EBP_SLOT   = 0
MEM_ESP_SLOT   = 1
MEM_REG_IND    = 2
MEM_SYM_DIRECT = 3
MEM_SYM_INDEX4 = 4
MEM_BASE_DISP  = 5
MEM_SYM_OFFSET = 6
MEM_FULL_GEN   = 7
