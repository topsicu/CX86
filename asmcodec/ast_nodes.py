"""Universal Intermediate Representation (AST/IR) for 32-bit x86 AT&T Assembly."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union


# ---------------------------------------------------------------------------
# Expressions & Relocatable Values
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RelocValue:
    """Result of evaluating an assembly expression: const + pos_sym - neg_sym."""
    const: int = 0
    pos_sym: Optional[str] = None
    neg_sym: Optional[str] = None

    @property
    def is_const(self) -> bool:
        return self.pos_sym is None and self.neg_sym is None


class Expr:
    """Base class for assembly expressions."""


@dataclass(frozen=True)
class IntLit(Expr):
    value: int


@dataclass(frozen=True)
class SymRef(Expr):
    name: str
    order: int = -1  # source-order position of this reference (for `.set`/`.equ`)


@dataclass(frozen=True)
class DotRef(Expr):
    """Current location counter `.` captured at `(section_name, item_index)`."""
    section: str
    item_index: int


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str  # '+', '-', '~', '!'
    operand: Expr


@dataclass(frozen=True)
class BinOp(Expr):
    op: str  # '+', '-', '*', '/', '%', '<<', '>>', '&', '|', '^'
    left: Expr
    right: Expr


# ---------------------------------------------------------------------------
# Operands
# ---------------------------------------------------------------------------

class Operand:
    """Base class for AT&T instruction operands."""


@dataclass(frozen=True)
class RegOp(Operand):
    name: str       # without '%', e.g. 'eax', 'al', 'ax', 'xmm0', 'st', 'gs'
    cls: str        # 'R8', 'R16', 'R32', 'SEG', 'ST', 'MMX', 'XMM'
    num: int        # 0..7
    size: int       # bytes: 1, 2, 4, 8, 10, 16


@dataclass(frozen=True)
class ImmOp(Operand):
    expr: Expr


@dataclass(frozen=True)
class MemOp(Operand):
    """General IA-32 memory / address / branch-target operand:
    [seg:]disp(base, index, scale)
    When `base is None and index is None and seg is None`, represents a bare
    expression `disp` (either a direct memory reference `movl x, %eax` or a
    direct branch/call target `jmp label` / `call printf`).
    """
    disp: Optional[Expr] = None
    base: Optional[RegOp] = None
    index: Optional[RegOp] = None
    scale: int = 1
    seg: Optional[RegOp] = None

    @property
    def is_bare_expr(self) -> bool:
        return (
            self.disp is not None
            and self.base is None
            and self.index is None
            and self.seg is None
            and self.scale == 1
        )


# ---------------------------------------------------------------------------
# Section Items: Labels, Instructions, Data/Alignment Directives, Assignments
# ---------------------------------------------------------------------------

class SectionItem:
    """Base item inside a section."""


@dataclass
class LabelDef(SectionItem):
    name: str
    line_no: int = 0


@dataclass
class Instruction(SectionItem):
    mnemonic: str                   # normalized lowercase mnemonic (e.g. 'movl', 'fxch', 'cvtss2sd')
    prefixes: List[str] = field(default_factory=list)  # e.g. ['rep'], ['repe'], ['repne'], ['lock']
    operands: List[Operand] = field(default_factory=list)
    indirect: bool = False          # True for `call *op` / `jmp *op`
    line_no: int = 0


@dataclass
class DataDirective(SectionItem):
    """Data emission directive inside a section.
    kind in:
      'byte', 'word', 'long', 'quad',
      'float', 'double',
      'ascii', 'asciz',
      'space', 'balign', 'p2align'
    """
    kind: str
    # For byte/word/long/quad: List[Expr]
    # For float/double: List[str] (exact float string literals to preserve precision)
    # For ascii/asciz: List[bytes]
    # For space: [size_expr, fill_int]
    # For balign/p2align: [align_expr, Optional[fill_int]]
    values: List[Union[Expr, bytes, str, int, None]] = field(default_factory=list)
    line_no: int = 0


@dataclass
class EquDef:
    name: str
    expr: Expr
    section: str
    item_index: int
    line_no: int = 0
    order: int = 0
    is_equiv: bool = False


@dataclass
class CommonDef:
    """`.comm` / `.lcomm` symbol allocation."""
    name: str
    size_expr: Expr
    align_expr: Optional[Expr]
    section: str
    item_index: int
    line_no: int = 0
    is_local: bool = False
    is_lcomm: bool = False


@dataclass
class SymbolMeta:
    name: str
    binding: str = "local"          # 'local', 'global', 'weak'
    visibility: str = "default"     # 'default', 'hidden'
    sym_type: str = "notype"        # 'notype', 'function', 'object'
    size_expr: Optional[Expr] = None
    binding_explicit: bool = False


@dataclass
class SectionIR:
    name: str
    flags: str = ""                 # 'ax', 'aw', 'a', 'aw_nobits', etc.
    nobits: bool = False            # True for .bss
    items: List[SectionItem] = field(default_factory=list)
    entsize: int = 0


@dataclass
class ModuleIR:
    sections: List[SectionIR] = field(default_factory=list)
    equs: List[EquDef] = field(default_factory=list)
    commons: List[CommonDef] = field(default_factory=list)
    sym_meta: Dict[str, SymbolMeta] = field(default_factory=dict)

    def get_or_create_section(
        self,
        name: str,
        flags: Optional[str] = None,
        nobits: Optional[bool] = None,
        entsize: int = 0,
    ) -> SectionIR:
        for sec in self.sections:
            if sec.name == name:
                if flags is not None:
                    sec.flags = flags
                if nobits is not None:
                    sec.nobits = nobits
                if entsize:
                    sec.entsize = entsize
                return sec
        if flags is None:
            if name == ".text":
                flags = "ax"
            elif name in (".data", ".bss"):
                flags = "aw"
            elif name.startswith(".rodata"):
                flags = "a"
            else:
                flags = ""
        if nobits is None:
            nobits = (name == ".bss")
        sec = SectionIR(name=name, flags=flags, nobits=nobits, entsize=entsize)
        self.sections.append(sec)
        return sec

    def ensure_sym_meta(self, name: str) -> SymbolMeta:
        if name not in self.sym_meta:
            self.sym_meta[name] = SymbolMeta(name=name)
        return self.sym_meta[name]
