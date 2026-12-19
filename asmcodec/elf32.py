"""Pure-Python ELF32 Relocatable Object (.o) Writer & Objdump-Style Hex Listing Formatter."""

from __future__ import annotations
import struct
from typing import Dict, List, Tuple

from .x86_encoder import EncodedModule, Relocation

# ELF32 Constants (System V ABI / Intel386)
EI_MAG = b"\x7fELF"
ELFCLASS32 = 1
ELFDATA2LSB = 1
EV_CURRENT = 1
ET_REL = 1
EM_386 = 3

SHT_NULL = 0
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_NOBITS = 8
SHT_REL = 9

SHF_WRITE = 0x1
SHF_ALLOC = 0x2
SHF_EXECINSTR = 0x4
SHF_MERGE = 0x10
SHF_STRINGS = 0x20
SHF_INFO_LINK = 0x40

STB_LOCAL = 0
STB_GLOBAL = 1
STB_WEAK = 2

STT_NOTYPE = 0
STT_OBJECT = 1
STT_FUNC = 2
STT_SECTION = 3

STV_DEFAULT = 0
STV_HIDDEN = 2

SHN_UNDEF = 0
SHN_ABS = 0xFFF1
SHN_COMMON = 0xFFF2

R_386_32 = 1
R_386_PC32 = 2
R_386_16 = 20
R_386_PC16 = 21
R_386_8 = 22
R_386_PC8 = 23

RELOC_TYPE_NUM: Dict[str, int] = {
    "R_386_32": R_386_32,
    "R_386_PC32": R_386_PC32,
    "R_386_16": R_386_16,
    "R_386_PC16": R_386_PC16,
    "R_386_8": R_386_8,
    "R_386_PC8": R_386_PC8,
}


class _StringTable:
    def __init__(self) -> None:
        self.buf = bytearray(b"\x00")
        self.offsets: Dict[str, int] = {"": 0}

    def add(self, s: str) -> int:
        if s in self.offsets:
            return self.offsets[s]
        off = len(self.buf)
        self.buf.extend(s.encode("utf-8") + b"\x00")
        self.offsets[s] = off
        return off

    def to_bytes(self) -> bytes:
        return bytes(self.buf)


def build_elf32_relocatable(enc: EncodedModule) -> bytes:
    """Serialize an `EncodedModule` into a standards-compliant 32-bit x86 ELF `.o` file."""
    shstrtab = _StringTable()
    strtab = _StringTable()

    prog_sec_names: List[str] = list(enc.section_order)

    # Group relocations by target section (e.g. `.rel.text`, `.rel.data`).
    relocs_by_sec: Dict[str, List[Relocation]] = {}
    for rel in enc.relocations:
        relocs_by_sec.setdefault(rel.section, []).append(rel)

    # Section header order follows GNU as: each `.rel<section>` immediately follows
    # its target section, then `.symtab`, `.strtab` and `.shstrtab`.
    layout_order: List[Tuple[str, str]] = []
    for sname in prog_sec_names:
        layout_order.append(("prog", sname))
        if relocs_by_sec.get(sname):
            layout_order.append(("rel", sname))

    sec_shndx: Dict[str, int] = {}
    for idx, (kind, sname) in enumerate(layout_order, start=1):
        if kind == "prog":
            sec_shndx[sname] = idx

    symtab_shndx = len(layout_order) + 1
    strtab_shndx = symtab_shndx + 1
    shstr_shndx = strtab_shndx + 1

    # Build Symbol Table (.symtab):
    # ELF rule: ALL STB_LOCAL symbols MUST precede STB_GLOBAL/STB_WEAK symbols,
    # and `sh_info` of `.symtab` = index of first non-local symbol.
    sym_entries: List[bytes] = [b"\x00" * 16]
    sym_index_map: Dict[str, int] = {}

    # Add section symbols (STB_LOCAL, STT_SECTION)
    for sname in prog_sec_names:
        st_info = (STB_LOCAL << 4) | STT_SECTION
        sym_index_map[sname] = len(sym_entries)
        sym_entries.append(struct.pack("<IIIBBH", 0, 0, 0, st_info, STV_DEFAULT, sec_shndx[sname]))

    local_syms: List[str] = []
    nonlocal_syms: List[str] = []
    all_sym_names = list(enc.symbols.keys()) + [
        name for name in enc.equ_symbols if name not in enc.symbols
    ]
    reloc_symbols = {rel.symbol for rel in enc.relocations if rel.symbol}
    for sname in all_sym_names:
        b = enc.sym_bindings.get(sname, "local")
        if b == "local":
            # GNU as discards unexported `.L*` locals from the symbol table.
            if sname.startswith(".L") and sname not in reloc_symbols:
                continue
            local_syms.append(sname)
        else:
            nonlocal_syms.append(sname)

    def _append_sym(sname: str) -> None:
        size = enc.sym_sizes.get(sname, 0)
        if sname in enc.equ_symbols:
            off = enc.equ_symbols[sname]
            shndx = SHN_ABS
        else:
            sec_opt, off = enc.symbols[sname]
            if sname in enc.sym_common:
                size, align = enc.sym_common[sname]
                shndx = SHN_COMMON
                off = align
            elif sname in enc.sym_absolute:
                shndx = SHN_ABS
            else:
                shndx = sec_shndx[sec_opt] if sec_opt is not None else SHN_UNDEF
        b_str = enc.sym_bindings.get(sname, "local")
        bind = {"local": STB_LOCAL, "global": STB_GLOBAL, "weak": STB_WEAK}[b_str]
        t_str = enc.sym_types.get(sname, "notype")
        stype = {"notype": STT_NOTYPE, "function": STT_FUNC, "object": STT_OBJECT}[t_str]
        vis = STV_HIDDEN if enc.sym_visibilities.get(sname) == "hidden" else STV_DEFAULT
        name_off = strtab.add(sname)
        st_info = (bind << 4) | stype
        sym_index_map[sname] = len(sym_entries)
        sym_entries.append(struct.pack("<IIIBBH", name_off, off, size, st_info, vis, shndx))

    for s in local_syms:
        _append_sym(s)
    first_global_sym_idx = len(sym_entries)
    for s in nonlocal_syms:
        _append_sym(s)

    # Relocation section payloads (after symbol indices are assigned).
    rel_payloads: Dict[str, bytes] = {}
    for sname in prog_sec_names:
        rlist = relocs_by_sec.get(sname)
        if not rlist:
            continue
        rbuf = bytearray()
        for r in rlist:
            sidx = sym_index_map[r.symbol]
            rtype = RELOC_TYPE_NUM.get(r.rel_type)
            if rtype is None:
                raise ValueError(f"Unsupported ELF32 relocation type: {r.rel_type}")
            r_info = (sidx << 8) | rtype
            rbuf.extend(struct.pack("<II", r.offset, r_info))
        rel_payloads[sname] = bytes(rbuf)

    for sname in prog_sec_names:
        shstrtab.add(sname)
    shstrtab.add(".symtab")
    shstrtab.add(".strtab")
    shstrtab.add(".shstrtab")
    for sname in rel_payloads:
        shstrtab.add(f".rel{sname}")

    symtab_bytes = b"".join(sym_entries)
    strtab_bytes = strtab.to_bytes()
    shstrtab_bytes = shstrtab.to_bytes()

    # Assemble file body + section headers.
    body = bytearray(b"\x00" * 52)

    def _align_body(align: int) -> int:
        if align > 1:
            rem = len(body) % align
            if rem:
                body.extend(b"\x00" * (align - rem))
        return len(body)

    prog_shdr: Dict[str, bytes] = {}
    for sname in prog_sec_names:
        esec = enc.sections[sname]
        sh_name = shstrtab.add(sname)
        sh_type = SHT_NOBITS if esec.nobits else SHT_PROGBITS
        sh_flags = 0
        if "a" in esec.flags:
            sh_flags |= SHF_ALLOC
        if "w" in esec.flags:
            sh_flags |= SHF_WRITE
        if "x" in esec.flags:
            sh_flags |= SHF_EXECINSTR
        if "M" in esec.flags:
            sh_flags |= SHF_MERGE
        if "S" in esec.flags:
            sh_flags |= SHF_STRINGS
        off = _align_body(esec.align)
        if esec.nobits:
            sz = esec.bss_size
        else:
            sz = len(esec.data)
            body.extend(esec.data)
        prog_shdr[sname] = struct.pack(
            "<IIIIIIIIII",
            sh_name, sh_type, sh_flags, 0, off, sz, 0, 0,
            max(1, esec.align), esec.entsize,
        )

    # .symtab
    sym_off = _align_body(4)
    body.extend(symtab_bytes)
    symtab_shdr = struct.pack(
        "<IIIIIIIIII",
        shstrtab.add(".symtab"), SHT_SYMTAB, 0, 0, sym_off, len(symtab_bytes),
        strtab_shndx, first_global_sym_idx, 4, 16,
    )

    # .strtab
    str_off = _align_body(1)
    body.extend(strtab_bytes)
    strtab_shdr = struct.pack(
        "<IIIIIIIIII",
        shstrtab.add(".strtab"), SHT_STRTAB, 0, 0, str_off, len(strtab_bytes),
        0, 0, 1, 0,
    )

    # .rel.<sec>
    rel_shdr: Dict[str, bytes] = {}
    for sname in prog_sec_names:
        rbytes = rel_payloads.get(sname)
        if rbytes is None:
            continue
        rel_name = f".rel{sname}"
        r_off = _align_body(4)
        body.extend(rbytes)
        rel_shdr[sname] = struct.pack(
            "<IIIIIIIIII",
            shstrtab.add(rel_name), SHT_REL, SHF_INFO_LINK, 0, r_off, len(rbytes),
            symtab_shndx, sec_shndx[sname], 4, 8,
        )

    # .shstrtab
    shstr_off = _align_body(1)
    body.extend(shstrtab_bytes)
    shstrtab_shdr = struct.pack(
        "<IIIIIIIIII",
        shstrtab.add(".shstrtab"), SHT_STRTAB, 0, 0, shstr_off, len(shstrtab_bytes),
        0, 0, 1, 0,
    )

    shdrs: List[bytes] = [b"\x00" * 40]
    for kind, sname in layout_order:
        shdrs.append(prog_shdr[sname] if kind == "prog" else rel_shdr[sname])
    shdrs.extend((symtab_shdr, strtab_shdr, shstrtab_shdr))

    shoff = _align_body(4)
    for sh in shdrs:
        body.extend(sh)

    # Write 52-byte ELF32 Header at offset 0
    e_ident = struct.pack("4sBBBBBBBB", EI_MAG, ELFCLASS32, ELFDATA2LSB, EV_CURRENT, 0, 0, 0, 0, 0) + b"\x00" * 4
    assert len(e_ident) == 16
    elf_hdr = struct.pack(
        "<16sHHIIIIIHHHHHH",
        e_ident,
        ET_REL,
        EM_386,
        EV_CURRENT,
        0,                  # e_entry
        0,                  # e_phoff
        shoff,              # e_shoff
        0,                  # e_flags
        52,                 # e_ehsize
        0,                  # e_phentsize
        0,                  # e_phnum
        40,                 # e_shentsize
        len(shdrs),         # e_shnum
        shstr_shndx,        # e_shstrndx
    )
    body[:52] = elf_hdr
    return bytes(body)

def format_hex_listing(enc: EncodedModule) -> str:
    """Format an `objdump -d -r -s` style annotated machine code listing for verification."""
    lines: List[str] = []

    # Map `(section, offset) -> [label_names]`
    labels_at: Dict[Tuple[str, int], List[str]] = {}
    for sym, (sec_opt, off) in enc.symbols.items():
        if sec_opt is not None:
            labels_at.setdefault((sec_opt, off), []).append(sym)

    for sname in enc.section_order:
        esec = enc.sections[sname]
        if esec.nobits:
            lines.append(f"Section {sname} (NOBITS, size={esec.bss_size} bytes)")
            for (lsec, loff), lnames in sorted(labels_at.items()):
                if lsec == sname:
                    for ln in lnames:
                        lines.append(f"  {loff:08x} <{ln}>")
            lines.append("")
            continue

        if "x" in esec.flags:
            lines.append(f"Disassembly of section {sname} ({len(esec.data)} bytes):")
            sec_logs = [lg for lg in enc.insn_logs if lg.section == sname]
            for lg in sec_logs:
                for ln in labels_at.get((sname, lg.offset), []):
                    bind = enc.sym_bindings.get(ln, "local")
                    tag = " [GLOBAL]" if bind == "global" else ""
                    lines.append(f"\n{lg.offset:08x} <{ln}>{tag}:")
                hex_b = lg.raw_bytes.hex(" ")
                lines.append(f"  {lg.offset:4x}:  {hex_b:<26s}  {lg.text}")
                for rel in lg.relocs:
                    lines.append(f"           {rel.offset:04x}: {rel.rel_type}  {rel.symbol} (addend={rel.addend:+d})")
            # Labels at very end of section
            for ln in labels_at.get((sname, len(esec.data)), []):
                lines.append(f"\n{len(esec.data):08x} <{ln}>:")
            lines.append("")
        else:
            lines.append(f"Contents of section {sname} ({len(esec.data)} bytes):")
            data = bytes(esec.data)
            for i in range(0, len(data), 16):
                chunk = data[i : i + 16]
                hex_cols = " ".join(chunk[j : j + 4].hex() for j in range(0, len(chunk), 4))
                ascii_col = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
                lines.append(f"  {i:04x}  {hex_cols:<36s}  |{ascii_col}|")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"
