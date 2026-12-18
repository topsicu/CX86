"""General GNU `as` (AT&T syntax) 32-bit x86 Parser & Expression Evaluator."""

from __future__ import annotations
import re
from typing import Callable, Dict, List, Optional, Tuple

from .ast_nodes import (
    BinOp,
    CommonDef,
    DataDirective,
    DotRef,
    EquDef,
    Expr,
    ImmOp,
    Instruction,
    IntLit,
    LabelDef,
    MemOp,
    ModuleIR,
    Operand,
    RegOp,
    RelocValue,
    SectionIR,
    SymRef,
    UnaryOp,
)

# ---------------------------------------------------------------------------
# Register Table (IA-32)
# ---------------------------------------------------------------------------

REGISTERS: Dict[str, RegOp] = {}

for _i, _r in enumerate(("al", "cl", "dl", "bl", "ah", "ch", "dh", "bh")):
    REGISTERS[_r] = RegOp(_r, "R8", _i, 1)

for _i, _r in enumerate(("ax", "cx", "dx", "bx", "sp", "bp", "si", "di")):
    REGISTERS[_r] = RegOp(_r, "R16", _i, 2)

for _i, _r in enumerate(("eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi")):
    REGISTERS[_r] = RegOp(_r, "R32", _i, 4)

for _i, _r in enumerate(("es", "cs", "ss", "ds", "fs", "gs")):
    REGISTERS[_r] = RegOp(_r, "SEG", _i, 2)

REGISTERS["st"] = RegOp("st", "ST", 0, 10)
for _i in range(8):
    REGISTERS[f"st({_i})"] = RegOp(f"st({_i})", "ST", _i, 10)
    REGISTERS[f"mm{_i}"] = RegOp(f"mm{_i}", "MMX", _i, 8)
    REGISTERS[f"xmm{_i}"] = RegOp(f"xmm{_i}", "XMM", _i, 16)

PREFIX_KEYWORDS = {"rep", "repe", "repz", "repne", "repnz", "lock"}


class ParseError(ValueError):
    """Raised on invalid AT&T assembly syntax."""


# ---------------------------------------------------------------------------
# Preprocessing: Strip comments & split statements safely
# ---------------------------------------------------------------------------

def strip_comments_and_split(source: str) -> List[Tuple[int, str]]:
    """Remove comments and split statements on newlines or `;` outside strings.

    Single-quoted GAS character constants (`'a`, `'a'`, `'\n`) are scanned
    atomically so an unclosed quote never swallows the rest of the file.
    """
    n = len(source)
    i = 0
    line_no = 1
    stmt_start_line = 1
    buf: List[str] = []
    statements: List[Tuple[int, str]] = []
    in_str = False

    def flush() -> None:
        s = "".join(buf).strip()
        buf.clear()
        if s:
            statements.append((stmt_start_line, s))

    while i < n:
        c = source[i]
        if in_str:
            buf.append(c)
            if c == "\\" and i + 1 < n:
                i += 1
                if source[i] == "\n":
                    line_no += 1
                buf.append(source[i])
            elif c == '"':
                in_str = False
            elif c == "\n":
                line_no += 1
            i += 1
            continue

        # Block comment /* ... */
        if c == "/" and i + 1 < n and source[i + 1] == "*":
            i += 2
            while i < n and not (source[i] == "*" and i + 1 < n and source[i + 1] == "/"):
                if source[i] == "\n":
                    line_no += 1
                i += 1
            i += 2
            buf.append(" ")
            continue

        # Line comment // or #
        if c == "#" or (c == "/" and i + 1 < n and source[i + 1] == "/"):
            while i < n and source[i] != "\n":
                i += 1
            continue

        if c == '"':
            if not "".join(buf).strip():
                stmt_start_line = line_no
            in_str = True
            buf.append(c)
            i += 1
            continue

        if c == "'":
            if not "".join(buf).strip():
                stmt_start_line = line_no
            buf.append(c)
            i += 1
            if i < n:
                if source[i] == "\\" and i + 1 < n:
                    buf.append(source[i])
                    i += 1
                    buf.append(source[i])
                    if source[i] == "\n":
                        line_no += 1
                    i += 1
                else:
                    buf.append(source[i])
                    if source[i] == "\n":
                        line_no += 1
                    i += 1
            if i < n and source[i] == "'":
                buf.append("'")
                i += 1
            continue

        if c == "\n":
            flush()
            line_no += 1
            stmt_start_line = line_no
            i += 1
            continue

        if c == ";":
            flush()
            stmt_start_line = line_no
            i += 1
            continue

        if not "".join(buf).strip() and not c.isspace():
            stmt_start_line = line_no
        buf.append(c)
        i += 1

    flush()
    return statements


# ---------------------------------------------------------------------------
# String & Character Escape Decoding
# ---------------------------------------------------------------------------

_SIMPLE_ESCAPES = {
    "n": 0x0A,
    "r": 0x0D,
    "t": 0x09,
    "b": 0x08,
    "f": 0x0C,
    "v": 0x0B,
    "\\": 0x5C,
    '"': 0x22,
    "'": 0x27,
    "0": 0x00,
}


def decode_escaped_bytes(raw_inside_quotes: str) -> bytes:
    """Decode GAS string-literal contents into raw bytes."""
    out = bytearray()
    i = 0
    n = len(raw_inside_quotes)
    while i < n:
        ch = raw_inside_quotes[i]
        if ch != "\\":
            out.extend(ch.encode("utf-8"))
            i += 1
            continue
        i += 1
        if i >= n:
            out.append(0x5C)
            break
        esc = raw_inside_quotes[i]
        # GAS accepts octal digits 0-9 in base-8 accumulation (compat quirk).
        if esc in "0123456789":
            digits = esc
            i += 1
            for _ in range(2):
                if i < n and raw_inside_quotes[i] in "0123456789":
                    digits += raw_inside_quotes[i]
                    i += 1
                else:
                    break
            val = 0
            for d in digits:
                val = val * 8 + int(d)
            out.append(val & 0xFF)
            continue
        # Hex escape: all following hex digits are consumed, then truncated.
        if esc in ("x", "X"):
            i += 1
            digits = ""
            while i < n and raw_inside_quotes[i] in "0123456789abcdefABCDEF":
                digits += raw_inside_quotes[i]
                i += 1
            if digits:
                out.append(int(digits, 16) & 0xFF)
            else:
                out.append(0)
            continue
        if esc in _SIMPLE_ESCAPES:
            out.append(_SIMPLE_ESCAPES[esc])
            i += 1
            continue
        out.extend(esc.encode("utf-8"))
        i += 1
    return bytes(out)


def parse_string_literal_argument(raw: str, line_no: int = 0) -> bytes:
    """Parse one comma-separated `.ascii`/`.asciz` argument.

    GNU as concatenates adjacent string literals in one argument:
    `.asciz "a" "b"` is the single NUL-terminated string `ab`.
    """
    out = bytearray()
    i = 0
    n = len(raw)
    found = False
    while i < n:
        while i < n and raw[i].isspace():
            i += 1
        if i >= n:
            break
        if raw[i] != '"':
            raise ParseError(f"Line {line_no}: Expected string literal in `{raw}`")
        found = True
        i += 1
        content: List[str] = []
        while i < n:
            c = raw[i]
            if c == "\\":
                if i + 1 >= n:
                    content.append(c)
                    i += 1
                    break
                content.append(c)
                content.append(raw[i + 1])
                i += 2
                continue
            if c == '"':
                break
            content.append(c)
            i += 1
        if i >= n or raw[i] != '"':
            raise ParseError(f"Line {line_no}: Unterminated string literal in `{raw}`")
        out.extend(decode_escaped_bytes("".join(content)))
        i += 1
    if not found:
        raise ParseError(f"Line {line_no}: Expected string literal in `{raw}`")
    return bytes(out)


def encode_escaped_string(data: bytes) -> str:
    """Format raw bytes back into a clean GAS double-quoted string literal."""
    try:
        text = data.decode("utf-8")
        parts: List[str] = []
        for ch in text:
            code = ord(ch)
            if ch == "\\":
                parts.append("\\\\")
            elif ch == '"':
                parts.append('\\"')
            elif ch == "\n":
                parts.append("\\n")
            elif ch == "\r":
                parts.append("\\r")
            elif ch == "\t":
                parts.append("\\t")
            elif code == 0:
                parts.append("\\000")
            elif 32 <= code < 127 or code >= 128:
                parts.append(ch)
            else:
                parts.append(f"\\{code:03o}")
        return '"' + "".join(parts) + '"'
    except UnicodeDecodeError:
        parts = []
        for b in data:
            if b == 0x5C:
                parts.append("\\\\")
            elif b == 0x22:
                parts.append('\\"')
            elif b == 0x0A:
                parts.append("\\n")
            elif b == 0x0D:
                parts.append("\\r")
            elif b == 0x09:
                parts.append("\\t")
            elif 32 <= b < 127:
                parts.append(chr(b))
            else:
                parts.append(f"\\{b:03o}")
        return '"' + "".join(parts) + '"'


# ---------------------------------------------------------------------------
# Expression Parser (Recursive Descent)
# ---------------------------------------------------------------------------

class _ExprTokenizer:
    def __init__(
        self,
        text: str,
        section: str,
        item_index: int,
        resolve_num_label: Optional[Callable[[int, str], str]] = None,
        order: int = -1,
    ) -> None:
        self.text = text
        self.section = section
        self.item_index = item_index
        self.resolve_num_label = resolve_num_label
        self.order = order
        self.tokens = self._tokenize(text)
        self.pos = 0

    def _tokenize(self, s: str) -> List[Tuple[str, object]]:
        toks: List[Tuple[str, object]] = []
        i = 0
        n = len(s)
        while i < n:
            if s[i].isspace():
                i += 1
                continue
            # Two-char operators
            if i + 1 < n and s[i : i + 2] in ("<<", ">>", "<=", ">=", "==", "!=", "&&", "||"):
                toks.append(("OP", s[i : i + 2]))
                i += 2
                continue
            # Single-char operators / parens
            if s[i] in "+-*/%&|^~!()<>":
                toks.append(("OP", s[i]))
                i += 1
                continue
            # GAS character literal: `'c` or `'c'`; only documented escapes apply.
            if s[i] == "'":
                i += 1
                if i >= n:
                    raise ParseError(f"Unterminated character literal in `{s}`")
                if s[i] == "\\":
                    i += 1
                    if i >= n:
                        raise ParseError(f"Unterminated char escape in `{s}`")
                    esc = s[i]
                    i += 1
                    cmap = {
                        "b": 0x08, "f": 0x0C, "n": 0x0A, "r": 0x0D,
                        "t": 0x09, '"': 0x22, "'": 0x27, "\\": 0x5C,
                    }
                    val = cmap.get(esc, ord(esc))
                else:
                    val = ord(s[i])
                    i += 1
                if i < n and s[i] == "'":
                    i += 1
                toks.append(("INT", val))
                continue
            # Number or local label ref (1f, 1b)
            if s[i].isdigit():
                start = i
                if s[i] == "0" and i + 1 < n and s[i + 1] in ("x", "X"):
                    i += 2
                    while i < n and s[i] in "0123456789abcdefABCDEF_":
                        i += 1
                    toks.append(("INT", int(s[start:i].replace("_", ""), 16)))
                    continue
                if s[i] == "0" and i + 1 < n and s[i + 1] in ("b", "B"):
                    # Distinguish 0b1010 binary literal vs numeric local label `0b`.
                    j = i + 2
                    while j < n and s[j] in "01_":
                        j += 1
                    if j > i + 2 and (j == n or not s[j].isalnum()):
                        toks.append(("INT", int(s[i + 2 : j].replace("_", ""), 2)))
                        i = j
                        continue
                while i < n and s[i].isdigit():
                    i += 1
                num_str = s[start:i]
                if i < n and s[i] in ("b", "f", "B", "F") and (i + 1 == n or not (s[i + 1].isalnum() or s[i + 1] == "_")):
                    direction = s[i].lower()
                    i += 1
                    num_id = int(num_str, 10)
                    if self.resolve_num_label is None:
                        raise ParseError(f"Numeric label `{num_str}{direction}` not supported here")
                    toks.append(("SYM", self.resolve_num_label(num_id, direction)))
                    continue
                if num_str.startswith("0") and len(num_str) > 1:
                    toks.append(("INT", int(num_str, 8)))
                else:
                    toks.append(("INT", int(num_str, 10)))
                continue
            # Dot `.` (standalone) or identifier starting with `.`, `_`, `$`, alpha
            if s[i] == "." and (i + 1 == n or not (s[i + 1].isalnum() or s[i + 1] in "_.$")):
                toks.append(("DOT", "."))
                i += 1
                continue
            if s[i].isalpha() or s[i] in "_.$":
                start = i
                i += 1
                while i < n and (s[i].isalnum() or s[i] in "_.$"):
                    i += 1
                toks.append(("SYM", s[start:i]))
                continue
            raise ParseError(f"Unexpected character `{s[i]}` in expression `{s}`")
        return toks

    def peek(self) -> Optional[Tuple[str, object]]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self) -> Tuple[str, object]:
        t = self.tokens[self.pos]
        self.pos += 1
        return t


def parse_expr(
    text: str,
    section: str = ".text",
    item_index: int = 0,
    resolve_num_label: Optional[Callable[[int, str], str]] = None,
    order: int = -1,
) -> Expr:
    """Parse a GAS expression using GNU as operator precedence.

    Precedence (low to high): `||`, `&&`, comparisons, `+ -`, bitwise
    `| ^ & !` (infix `!` is `lhs | ~rhs`), `* / % << >>`, unary `+ - ~ !`.
    """
    text = text.strip()
    if not text:
        raise ParseError("Empty expression")
    tz = _ExprTokenizer(text, section, item_index, resolve_num_label, order)

    def parse_logical_or() -> Expr:
        node = parse_logical_and()
        while tz.peek() == ("OP", "||"):
            tz.consume()
            node = BinOp("||", node, parse_logical_and())
        return node

    def parse_logical_and() -> Expr:
        node = parse_cmp()
        while tz.peek() == ("OP", "&&"):
            tz.consume()
            node = BinOp("&&", node, parse_cmp())
        return node

    def parse_cmp() -> Expr:
        node = parse_add()
        while tz.peek() in (
            ("OP", "=="), ("OP", "!="), ("OP", "<"),
            ("OP", "<="), ("OP", ">"), ("OP", ">="),
        ):
            op = str(tz.consume()[1])
            node = BinOp(op, node, parse_add())
        return node

    def parse_add() -> Expr:
        node = parse_bitwise()
        while tz.peek() in (("OP", "+"), ("OP", "-")):
            op = str(tz.consume()[1])
            node = BinOp(op, node, parse_bitwise())
        return node

    def parse_bitwise() -> Expr:
        node = parse_mul_shift()
        while tz.peek() in (("OP", "|"), ("OP", "^"), ("OP", "&"), ("OP", "!")):
            op = str(tz.consume()[1])
            node = BinOp(op, node, parse_mul_shift())
        return node

    def parse_mul_shift() -> Expr:
        node = parse_unary()
        while tz.peek() in (
            ("OP", "*"), ("OP", "/"), ("OP", "%"),
            ("OP", "<<"), ("OP", ">>"),
        ):
            op = str(tz.consume()[1])
            node = BinOp(op, node, parse_unary())
        return node

    def parse_unary() -> Expr:
        if tz.peek() in (("OP", "+"), ("OP", "-"), ("OP", "~"), ("OP", "!")):
            op = str(tz.consume()[1])
            return UnaryOp(op, parse_unary())
        return parse_primary()

    def parse_primary() -> Expr:
        tok = tz.peek()
        if tok is None:
            raise ParseError(f"Unexpected end of expression in `{text}`")
        if tok == ("OP", "("):
            tz.consume()
            inner = parse_logical_or()
            if tz.peek() != ("OP", ")"):
                raise ParseError(f"Missing `)` in expression `{text}`")
            tz.consume()
            return inner
        kind, val = tz.consume()
        if kind == "INT":
            return IntLit(int(val))  # type: ignore[arg-type]
        if kind == "DOT":
            return DotRef(section, item_index)
        if kind == "SYM":
            return SymRef(str(val), order)
        raise ParseError(f"Unexpected token `{val}` in expression `{text}`")

    res = parse_logical_or()
    if tz.peek() is not None:
        raise ParseError(f"Trailing token `{tz.peek()}` in expression `{text}`")
    return res


# ---------------------------------------------------------------------------
# Expression Evaluator
# ---------------------------------------------------------------------------

EquMap = Dict[str, object]


def _equ_list(equ_map: EquMap, name: str) -> List[EquDef]:
    v = equ_map.get(name)
    if v is None:
        return []
    if isinstance(v, list):
        return v
    return [v]  # type: ignore[list-item]


def eval_expr(
    expr: Expr,
    sym_positions: Dict[str, Tuple[str, int]],
    item_offsets: Dict[Tuple[str, int], int],
    equ_map: EquMap,
    _visiting: Optional[set] = None,
) -> RelocValue:
    """Evaluate an `Expr` given symbol positions, `.` offsets and `.equ` history."""
    if _visiting is None:
        _visiting = set()

    if isinstance(expr, IntLit):
        return RelocValue(const=expr.value)

    if isinstance(expr, DotRef):
        key = (expr.section, expr.item_index)
        if key in item_offsets:
            dot_sym = f"@dot:{expr.section}:{expr.item_index}"
            return RelocValue(const=0, pos_sym=dot_sym)
        raise ParseError(f"Unresolved `.` location at {key}")

    if isinstance(expr, SymRef):
        name = expr.name
        defs = _equ_list(equ_map, name)
        if defs:
            selected: EquDef
            if len(defs) == 1:
                selected = defs[0]
            elif expr.order < 0:
                selected = defs[-1]
            else:
                priors = [d for d in defs if d.order < expr.order]
                selected = priors[-1] if priors else defs[0]
            token = id(selected)
            if token in _visiting:
                raise ParseError(f"Circular `.equ` definition involving `{name}`")
            _visiting.add(token)
            val = eval_expr(selected.expr, sym_positions, item_offsets, equ_map, _visiting)
            _visiting.remove(token)
            return val
        return RelocValue(const=0, pos_sym=name)

    def _sym_sec_off(sym: str) -> Optional[Tuple[str, int]]:
        if sym.startswith("@dot:"):
            _, sec, idx_s = sym.split(":", 2)
            off = item_offsets.get((sec, int(idx_s)))
            return (sec, off) if off is not None else None
        if sym in sym_positions:
            return sym_positions[sym]
        return None

    def _collapse(rv: RelocValue) -> RelocValue:
        if rv.pos_sym and rv.neg_sym:
            if rv.pos_sym == rv.neg_sym:
                return RelocValue(const=rv.const)
            p1 = _sym_sec_off(rv.pos_sym)
            p2 = _sym_sec_off(rv.neg_sym)
            if p1 is not None and p2 is not None and p1[0] == p2[0]:
                return RelocValue(const=rv.const + (p1[1] - p2[1]))
        return rv

    if isinstance(expr, UnaryOp):
        v = _collapse(eval_expr(expr.operand, sym_positions, item_offsets, equ_map, _visiting))
        if expr.op == "+":
            return v
        if expr.op == "-":
            return _collapse(RelocValue(const=-v.const, pos_sym=v.neg_sym, neg_sym=v.pos_sym))
        if not v.is_const:
            raise ParseError(f"Unary `{expr.op}` requires constant operand")
        if expr.op == "~":
            return RelocValue(const=~v.const)
        if expr.op == "!":
            return RelocValue(const=0 if v.const else 1)
        raise ParseError(f"Unknown unary op `{expr.op}`")

    if isinstance(expr, BinOp):
        l = _collapse(eval_expr(expr.left, sym_positions, item_offsets, equ_map, _visiting))
        r = _collapse(eval_expr(expr.right, sym_positions, item_offsets, equ_map, _visiting))
        op = expr.op
        if op in ("+", "-"):
            if op == "-":
                r = RelocValue(-r.const, r.neg_sym, r.pos_sym)
            pos_list = [s for s in (l.pos_sym, r.pos_sym) if s]
            neg_list = [s for s in (l.neg_sym, r.neg_sym) if s]
            c = l.const + r.const
            rem_pos = list(pos_list)
            rem_neg = list(neg_list)
            i = 0
            while i < len(rem_pos):
                matched = False
                for j in range(len(rem_neg)):
                    cand = _collapse(RelocValue(0, rem_pos[i], rem_neg[j]))
                    if cand.is_const:
                        c += cand.const
                        rem_pos.pop(i)
                        rem_neg.pop(j)
                        matched = True
                        break
                if not matched:
                    i += 1
            if len(rem_pos) > 1 or len(rem_neg) > 1:
                raise ParseError("Cannot combine unrelated symbols in expression")
            return _collapse(RelocValue(c, rem_pos[0] if rem_pos else None, rem_neg[0] if rem_neg else None))

        if not (l.is_const and r.is_const):
            raise ParseError(f"Operator `{op}` requires resolved integer constants")
        lv, rv = l.const, r.const
        if op == "*":
            return RelocValue(lv * rv)
        if op in ("/", "%"):
            if rv == 0:
                raise ParseError("Division by zero in assembly expression")
            q = abs(lv) // abs(rv)
            if (lv < 0) != (rv < 0):
                q = -q
            if op == "/":
                return RelocValue(q)
            return RelocValue(lv - q * rv)
        if op == "<<":
            return RelocValue(lv << rv)
        if op == ">>":
            return RelocValue(lv >> rv)
        if op == "&":
            return RelocValue(lv & rv)
        if op == "|":
            return RelocValue(lv | rv)
        if op == "^":
            return RelocValue(lv ^ rv)
        if op == "!":
            return RelocValue(lv | ~rv)
        if op in ("==", "!=", "<", "<=", ">", ">="):
            res = {
                "==": lv == rv, "!=": lv != rv,
                "<": lv < rv, "<=": lv <= rv,
                ">": lv > rv, ">=": lv >= rv,
            }[op]
            return RelocValue(-1 if res else 0)
        if op == "&&":
            return RelocValue(1 if (lv != 0 and rv != 0) else 0)
        if op == "||":
            return RelocValue(1 if (lv != 0 or rv != 0) else 0)
        raise ParseError(f"Unknown binary operator `{op}`")

    raise ParseError(f"Unsupported Expr type: {type(expr)}")


# ---------------------------------------------------------------------------
# Operand & Directive Splitting Utilities
# ---------------------------------------------------------------------------

def split_top_level_commas(s: str) -> List[str]:
    """Split comma-separated arguments ignoring commas inside `(...)`, `"..."`, `'...'`."""
    res: List[str] = []
    cur: List[str] = []
    depth = 0
    in_str = False
    in_chr = False
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if in_str:
            cur.append(c)
            if c == "\\" and i + 1 < n:
                i += 1
                cur.append(s[i])
            elif c == '"':
                in_str = False
        elif in_chr:
            cur.append(c)
            if c == "\\" and i + 1 < n:
                i += 1
                cur.append(s[i])
            elif c == "'":
                in_chr = False
        else:
            if c == '"':
                in_str = True
                cur.append(c)
            elif c == "'":
                in_chr = True
                cur.append(c)
            elif c == "(":
                depth += 1
                cur.append(c)
            elif c == ")":
                depth -= 1
                cur.append(c)
            elif c == "," and depth == 0:
                res.append("".join(cur).strip())
                cur.clear()
            else:
                cur.append(c)
        i += 1
    tail = "".join(cur).strip()
    if tail or res:
        res.append(tail)
    return res


def parse_register(token: str) -> RegOp:
    t = token.strip()
    if not t.startswith("%"):
        raise ParseError(f"Expected register starting with `%`, got `{token}`")
    rname = re.sub(r"\s+", "", t[1:].lower())
    if rname not in REGISTERS:
        raise ParseError(f"Unknown x86-32 register `{token}`")
    return REGISTERS[rname]


def _looks_like_register_parens(inside: str) -> bool:
    """True only when `(...)` is an AT&T address list, not `(expr % expr)`."""
    for m in re.finditer(r"%\s*([a-zA-Z][a-zA-Z0-9]*)", inside):
        if m.group(1).lower() in REGISTERS:
            return True
    return False


def parse_operand(
    raw: str,
    section: str,
    item_index: int,
    resolve_num_label: Optional[Callable[[int, str], str]] = None,
    order: int = -1,
) -> Tuple[Operand, bool]:
    """Parse a single AT&T operand. Returns `(operand, is_indirect)`."""
    s = raw.strip()
    indirect = False
    if s.startswith("*"):
        indirect = True
        s = s[1:].strip()

    # Immediate `$expr`
    if s.startswith("$"):
        return ImmOp(parse_expr(s[1:].strip(), section, item_index, resolve_num_label, order)), indirect

    # Pure register `%eax`, `%st(1)`, `%xmm0` (but NOT `%gs:0x14` segment override!)
    if s.startswith("%") and ":" not in s:
        return parse_register(s), indirect

    # Optional segment override `%gs:...`
    seg_reg: Optional[RegOp] = None
    if s.startswith("%") and ":" in s:
        seg_part, rest = s.split(":", 1)
        seg_reg = parse_register(seg_part)
        if seg_reg.cls != "SEG":
            raise ParseError(f"Invalid segment register `{seg_part}` in `{raw}`")
        s = rest.strip()

    # Check if memory operand has `(base, index, scale)` parentheses at the end!
    # Careful: an expression like `(a + 4)` vs `disp(%ebp)` or `(,%ecx,4)`!
    # In AT&T syntax, memory indexing parens contain `%` (a register) OR commas!
    disp_expr: Optional[Expr] = None
    base_reg: Optional[RegOp] = None
    index_reg: Optional[RegOp] = None
    scale = 1

    if s.endswith(")"):
        # Find matching `(` for the trailing `)`
        depth = 0
        open_idx = -1
        for idx in range(len(s) - 1, -1, -1):
            if s[idx] == ")":
                depth += 1
            elif s[idx] == "(":
                depth -= 1
                if depth == 0:
                    open_idx = idx
                    break
        if open_idx >= 0:
            inside = s[open_idx + 1 : -1].strip()
            if _looks_like_register_parens(inside):
                disp_str = s[:open_idx].strip()
                if disp_str:
                    disp_expr = parse_expr(disp_str, section, item_index, resolve_num_label, order)
                parts = [p.strip() for p in inside.split(",")]
                if len(parts) > 3:
                    raise ParseError(f"Too many components in memory operand `{raw}`")
                if parts[0]:
                    base_reg = parse_register(parts[0])
                if len(parts) >= 2 and parts[1]:
                    index_reg = parse_register(parts[1])
                if len(parts) == 3 and parts[2]:
                    sc_val = int(parts[2], 0)
                    if sc_val not in (1, 2, 4, 8):
                        raise ParseError(f"Invalid SIB scale `{sc_val}` in `{raw}`")
                    scale = sc_val
                return MemOp(disp=disp_expr, base=base_reg, index=index_reg, scale=scale, seg=seg_reg), indirect

    # Otherwise, bare displacement / symbol expression
    disp_expr = parse_expr(s, section, item_index, resolve_num_label, order) if s else IntLit(0)
    return MemOp(disp=disp_expr, base=None, index=None, scale=1, seg=seg_reg), indirect


# ---------------------------------------------------------------------------
# Main AT&T Module Parser
# ---------------------------------------------------------------------------

_LABEL_RE = re.compile(r"^([0-9]+|[a-zA-Z_.$][a-zA-Z0-9_.$]*)\s*:(.*)$")
_ASSIGN_RE = re.compile(r"^([a-zA-Z_.$][a-zA-Z0-9_.$]*)\s*=\s*(.+)$")


def parse_att_assembly(source: str) -> ModuleIR:
    """Parse an AT&T x86-32 assembly file into a universal `ModuleIR`."""
    raw_stmts = strip_comments_and_split(source)
    module = ModuleIR()
    # GNU as always emits the standard .text/.data/.bss sections, even when empty.
    cur_sec: SectionIR = module.get_or_create_section(".text")
    module.get_or_create_section(".data")
    module.get_or_create_section(".bss")

    # Pre-scan numeric local labels (`1:`, `2:`) in order so `1b` and `1f` resolve accurately
    # Each statement index gets mapped to the count of definitions seen so far for each digit label.
    num_label_defs: Dict[int, List[int]] = {}  # num -> list of occurrence ids [0, 1, ...]
    # First pass over raw statements just to count numeric labels in order
    expanded_lines: List[Tuple[int, str]] = []
    for line_no, stmt in raw_stmts:
        s = stmt.strip()
        while True:
            m = _LABEL_RE.match(s)
            if not m:
                break
            lbl, rest = m.group(1), m.group(2).strip()
            expanded_lines.append((line_no, lbl + ":"))
            s = rest
        if s:
            expanded_lines.append((line_no, s))

    num_total_counts: Dict[int, int] = {}
    for _, s in expanded_lines:
        if s.endswith(":") and s[:-1].isdigit():
            d = int(s[:-1], 10)
            num_total_counts[d] = num_total_counts.get(d, 0) + 1

    num_seen_counts: Dict[int, int] = {}

    def resolve_num_label(num_id: int, direction: str) -> str:
        seen = num_seen_counts.get(num_id, 0)
        total = num_total_counts.get(num_id, 0)
        if direction == "b":
            if seen == 0:
                raise ParseError(f"Backward numeric label `{num_id}b` has no preceding `{num_id}:`")
            return f".Lnum_{num_id}_{seen - 1}"
        else:
            if seen >= total:
                raise ParseError(f"Forward numeric label `{num_id}f` has no following `{num_id}:`")
            return f".Lnum_{num_id}_{seen}"

    defined_labels: set[str] = set()
    equ_kinds: Dict[str, str] = {}
    order_counter = 0

    def add_equ(sym_name: str, expr: Expr, kind: str, line_no: int, cur_order: int) -> None:
        if sym_name in defined_labels:
            raise ParseError(f"Line {line_no}: symbol `{sym_name}` is already defined")
        prev = equ_kinds.get(sym_name)
        if (kind == "equiv" or prev == "equiv") and prev is not None:
            raise ParseError(f"Line {line_no}: symbol `{sym_name}` is already defined")
        equ_kinds[sym_name] = kind
        module.equs.append(
            EquDef(
                name=sym_name,
                expr=expr,
                section=cur_sec.name,
                item_index=len(cur_sec.items),
                line_no=line_no,
                order=cur_order,
                is_equiv=(kind == "equiv"),
            )
        )

    for line_no, s in expanded_lines:
        order_counter += 1
        cur_order = order_counter

        # Label definition
        if s.endswith(":") and " " not in s and "\t" not in s and '"' not in s:
            lbl = s[:-1]
            if lbl.isdigit():
                d = int(lbl, 10)
                idx = num_seen_counts.get(d, 0)
                num_seen_counts[d] = idx + 1
                lbl = f".Lnum_{d}_{idx}"
            cur_sec.items.append(LabelDef(name=lbl, line_no=line_no))
            module.ensure_sym_meta(lbl)
            defined_labels.add(lbl)
            continue

        # Direct assignment `sym = expr` (also `.Lfoo = expr`)
        m_assign = _ASSIGN_RE.match(s)
        if m_assign and '"' not in s.split("=", 1)[0]:
            sym_name = m_assign.group(1).strip()
            expr_str = m_assign.group(2).strip()
            expr = parse_expr(expr_str, cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order)
            add_equ(sym_name, expr, "set", line_no, cur_order)
            continue

        # Directives
        if s.startswith("."):
            parts = s.split(None, 1)
            direc = parts[0].lower()
            arg_str = parts[1].strip() if len(parts) > 1 else ""

            if direc in (".text", ".data", ".bss", ".rodata"):
                cur_sec = module.get_or_create_section(direc)
                continue

            if direc == ".section":
                sec_args = split_top_level_commas(arg_str)
                sec_name = sec_args[0].strip().strip('"')
                flags: Optional[str] = None
                nobits: Optional[bool] = None
                entsize = 0
                for arg in sec_args[1:]:
                    st = arg.strip()
                    if not st:
                        continue
                    if len(st) >= 2 and st.startswith('"') and st.endswith('"'):
                        flags = st[1:-1]
                    elif st in ("@nobits", "%nobits"):
                        nobits = True
                    elif st.startswith("@") or st.startswith("%"):
                        continue
                    else:
                        try:
                            entsize = int(st, 0)
                        except ValueError:
                            pass
                cur_sec = module.get_or_create_section(
                    sec_name, flags=flags, nobits=nobits, entsize=entsize
                )
                continue

            if direc in (".globl", ".global"):
                for sym in split_top_level_commas(arg_str):
                    if sym:
                        meta = module.ensure_sym_meta(sym)
                        meta.binding = "global"
                        meta.binding_explicit = True
                continue

            if direc == ".local":
                for sym in split_top_level_commas(arg_str):
                    if sym:
                        meta = module.ensure_sym_meta(sym)
                        meta.binding = "local"
                        meta.binding_explicit = True
                continue

            if direc == ".weak":
                for sym in split_top_level_commas(arg_str):
                    if sym:
                        meta = module.ensure_sym_meta(sym)
                        meta.binding = "weak"
                        meta.binding_explicit = True
                continue

            if direc == ".hidden":
                for sym in split_top_level_commas(arg_str):
                    if sym:
                        module.ensure_sym_meta(sym).visibility = "hidden"
                continue

            if direc == ".type":
                targs = split_top_level_commas(arg_str)
                if len(targs) >= 2:
                    meta = module.ensure_sym_meta(targs[0])
                    if "function" in targs[1]:
                        meta.sym_type = "function"
                    elif "object" in targs[1]:
                        meta.sym_type = "object"
                continue

            if direc == ".size":
                targs = split_top_level_commas(arg_str)
                if len(targs) >= 2:
                    meta = module.ensure_sym_meta(targs[0])
                    meta.size_expr = parse_expr(
                        targs[1], cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order
                    )
                continue

            if direc == ".extern" or direc.startswith(".cfi_"):
                # Compiler metadata / compatibility directives safely ignored
                continue

            if direc in (".file", ".ident", ".code32", ".att_syntax"):
                continue

            if direc in (".equ", ".set", ".equiv"):
                eq_args = split_top_level_commas(arg_str)
                if len(eq_args) != 2:
                    raise ParseError(f"Line {line_no}: `{direc}` expects `symbol, expr`, got `{arg_str}`")
                sym_name = eq_args[0].strip()
                expr = parse_expr(eq_args[1], cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order)
                add_equ(sym_name, expr, direc[1:], line_no, cur_order)
                continue

            if direc in (".byte", ".word", ".short", ".hword", ".value", ".long", ".int", ".quad"):
                kind_map = {
                    ".byte": "byte",
                    ".word": "word",
                    ".short": "word",
                    ".hword": "word",
                    ".value": "word",
                    ".long": "long",
                    ".int": "long",
                    ".quad": "quad",
                }
                exprs = [
                    parse_expr(a, cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order)
                    for a in split_top_level_commas(arg_str)
                    if a
                ]
                cur_sec.items.append(DataDirective(kind=kind_map[direc], values=exprs, line_no=line_no))
                continue

            if direc in (".float", ".single", ".double"):
                kind = "float" if direc in (".float", ".single") else "double"
                floats = [a.strip() for a in split_top_level_commas(arg_str) if a.strip()]
                cur_sec.items.append(DataDirective(kind=kind, values=floats, line_no=line_no))
                continue

            if direc in (".ascii", ".asciz", ".string"):
                kind = "ascii" if direc == ".ascii" else "asciz"
                strs = [
                    parse_string_literal_argument(lit, line_no)
                    for lit in split_top_level_commas(arg_str)
                    if lit.strip()
                ]
                cur_sec.items.append(DataDirective(kind=kind, values=strs, line_no=line_no))
                continue

            if direc in (".space", ".skip", ".zero"):
                sp_args = split_top_level_commas(arg_str)
                if not sp_args or not sp_args[0]:
                    raise ParseError(f"Line {line_no}: `{direc}` requires a size")
                sz_expr = parse_expr(sp_args[0], cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order)
                fill_expr: Optional[Expr] = None
                if direc != ".zero" and len(sp_args) >= 2 and sp_args[1]:
                    fill_expr = parse_expr(
                        sp_args[1], cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order
                    )
                cur_sec.items.append(
                    DataDirective(kind="space", values=[sz_expr, fill_expr], line_no=line_no)
                )
                continue

            if direc in (".balign", ".align", ".p2align"):
                al_args = split_top_level_commas(arg_str)
                if not al_args or not al_args[0]:
                    raise ParseError(f"Line {line_no}: `{direc}` requires an alignment")
                if len(al_args) > 3:
                    raise ParseError(f"Line {line_no}: Too many arguments to `{direc}`")
                al_expr = parse_expr(al_args[0], cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order)
                fill_expr = None
                if len(al_args) >= 2 and al_args[1]:
                    fill_expr = parse_expr(
                        al_args[1], cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order
                    )
                maxskip_expr = None
                if len(al_args) >= 3 and al_args[2]:
                    maxskip_expr = parse_expr(
                        al_args[2], cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order
                    )
                kind = "p2align" if direc == ".p2align" else "balign"
                cur_sec.items.append(
                    DataDirective(
                        kind=kind,
                        values=[al_expr, fill_expr, maxskip_expr],
                        line_no=line_no,
                    )
                )
                continue

            if direc == ".fill":
                fargs = split_top_level_commas(arg_str)
                if not fargs or not fargs[0]:
                    raise ParseError(f"Line {line_no}: `.fill` requires a repeat count")
                repeat_expr = parse_expr(
                    fargs[0], cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order
                )
                size_expr = IntLit(1)
                value_expr = IntLit(0)
                if len(fargs) >= 2 and fargs[1]:
                    size_expr = parse_expr(
                        fargs[1], cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order
                    )
                if len(fargs) >= 3 and fargs[2]:
                    value_expr = parse_expr(
                        fargs[2], cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order
                    )
                cur_sec.items.append(
                    DataDirective(
                        kind="fill",
                        values=[repeat_expr, size_expr, value_expr],
                        line_no=line_no,
                    )
                )
                continue

            if direc in (".comm", ".lcomm"):
                cargs = split_top_level_commas(arg_str)
                if len(cargs) < 2 or not cargs[0]:
                    raise ParseError(f"Line {line_no}: `{direc}` expects `symbol, size[, align]`")
                sym_name = cargs[0].strip()
                size_expr = parse_expr(
                    cargs[1], cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order
                )
                align_expr = None
                if len(cargs) >= 3 and cargs[2]:
                    align_expr = parse_expr(
                        cargs[2], cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order
                    )
                is_lcomm = direc == ".lcomm"
                prior_meta = module.sym_meta.get(sym_name)
                is_local = is_lcomm or (
                    prior_meta is not None and prior_meta.binding == "local"
                )
                if is_local:
                    module.get_or_create_section(".bss")
                module.commons.append(
                    CommonDef(
                        name=sym_name,
                        size_expr=size_expr,
                        align_expr=align_expr,
                        section=cur_sec.name,
                        item_index=len(cur_sec.items),
                        line_no=line_no,
                        is_local=is_local,
                        is_lcomm=is_lcomm,
                    )
                )
                meta = module.ensure_sym_meta(sym_name)
                meta.sym_type = "object"
                meta.size_expr = size_expr
                if is_local:
                    if not meta.binding_explicit:
                        meta.binding = "local"
                else:
                    if not meta.binding_explicit:
                        meta.binding = "global"
                continue

            raise ParseError(f"Line {line_no}: Unsupported assembler directive `{direc}` in `{s}`")

        # Instruction (possibly preceded by prefixes like `rep`, `repe`, `repne`, `lock`)
        tokens = s.split(None, 1)
        prefixes: List[str] = []
        while tokens and tokens[0].lower() in PREFIX_KEYWORDS:
            prefixes.append(tokens[0].lower())
            if len(tokens) == 1:
                tokens = []
                break
            tokens = tokens[1].strip().split(None, 1)

        if not tokens:
            raise ParseError(f"Line {line_no}: Standalone prefix `{s}` without instruction")

        mnemonic = tokens[0].lower()
        op_str = tokens[1].strip() if len(tokens) > 1 else ""
        operands: List[Operand] = []
        indirect = False
        if op_str:
            for raw_op in split_top_level_commas(op_str):
                op, is_ind = parse_operand(
                    raw_op, cur_sec.name, len(cur_sec.items), resolve_num_label, cur_order
                )
                operands.append(op)
                if is_ind:
                    indirect = True

        cur_sec.items.append(
            Instruction(
                mnemonic=mnemonic,
                prefixes=prefixes,
                operands=operands,
                indirect=indirect,
                line_no=line_no,
            )
        )

    return module
