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

R_386_32 = 1
R_386_PC32 = 2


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

    # 1. Assign section indices:
    #    0: NULL
    #    1..K: program sections (.text, .data, .rodata, .bss, ...)
    sec_shndx: Dict[str, int] = {}
    prog_sec_names: List[str] = []
    for sname in enc.section_order:
        esec = enc.sections[sname]
        # Always keep .text, .data, .bss if declared or non-empty
        prog_sec_names.append(sname)
        sec_shndx[sname] = len(prog_sec_names)
        shstrtab.add(sname)

    # 2. Build Symbol Table (.symtab):
    #    ELF rule: ALL STB_LOCAL symbols MUST precede STB_GLOBAL/STB_WEAK symbols,
    #    and `sh_info` of `.symtab` = index of first non-local symbol!
    #    Entry 0: STN_UNDEF
    sym_entries: List[bytes] = [b"\x00" * 16]
    sym_index_map: Dict[str, int] = {}

    # Add section symbols (STB_LOCAL, STT_SECTION)
    for sname in prog_sec_names:
        st_info = (STB_LOCAL << 4) | STT_SECTION
        sym_entries.append(struct.pack("<IIIBBH", 0, 0, 0, st_info, STV_DEFAULT, sec_shndx[sname]))

    local_syms: List[str] = []
    nonlocal_syms: List[str] = []
    for sname in enc.symbols:
        b = enc.sym_bindings.get(sname, "local")
        if b == "local":
            local_syms.append(sname)
        else:
            nonlocal_syms.append(sname)

    def _append_sym(sname: str) -> None:
        sec_opt, off = enc.symbols[sname]
        shndx = sec_shndx[sec_opt] if sec_opt is not None else SHN_UNDEF
        b_str = enc.sym_bindings.get(sname, "local")
        bind = {"local": STB_LOCAL, "global": STB_GLOBAL, "weak": STB_WEAK}[b_str]
        t_str = enc.sym_types.get(sname, "notype")
        stype = {"notype": STT_NOTYPE, "function": STT_FUNC, "object": STT_OBJECT}[t_str]
        vis = STV_HIDDEN if enc.sym_visibilities.get(sname) == "hidden" else STV_DEFAULT
        name_off = strtab.add(sname)
        st_info = (bind << 4) | stype
        sym_index_map[sname] = len(sym_entries)
        sym_entries.append(struct.pack("<IIIBBH", name_off, off, 0, st_info, vis, shndx))

    for s in local_syms:
        _append_sym(s)
    first_global_sym_idx = len(sym_entries)
    for s in nonlocal_syms:
        _append_sym(s)

    # 3. Group relocations by target section (e.g., `.rel.text`, `.rel.data`)
    relocs_by_sec: Dict[str, List[Relocation]] = {}
    for rel in enc.relocations:
        relocs_by_sec.setdefault(rel.section, []).append(rel)

    rel_sections: List[Tuple[str, int, bytes]] = []
    for sname in prog_sec_names:
        rlist = relocs_by_sec.get(sname)
        if not rlist:
            continue
        rel_sec_name = f".rel{sname}"
        shstrtab.add(rel_sec_name)
        rbuf = bytearray()
        for r in rlist:
            sidx = sym_index_map[r.symbol]
            rtype = R_386_32 if r.rel_type == "R_386_32" else R_386_PC32
            r_info = (sidx << 8) | rtype
            rbuf.extend(struct.pack("<II", r.offset, r_info))
        rel_sections.append((rel_sec_name, sec_shndx[sname], bytes(rbuf)))

    shstrtab.add(".symtab")
    shstrtab.add(".strtab")
    shstrtab.add(".shstrtab")

    symtab_bytes = b"".join(sym_entries)
    strtab_bytes = strtab.to_bytes()
    shstrtab_bytes = shstrtab.to_bytes()

    # 4. Assemble file body + section headers
    #    ELF32 Header is 52 bytes (0x34)
    body = bytearray(b"\x00" * 52)
    shdrs: List[bytes] = [b"\x00" * 40]  # Section 0: SHT_NULL

    def _align_body(align: int) -> int:
        if align > 1:
            rem = len(body) % align
            if rem:
                body.extend(b"\x00" * (align - rem))
        return len(body)

    # Program sections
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
        off = _align_body(esec.align)
        if esec.nobits:
            sz = esec.bss_size
        else:
            sz = len(esec.data)
            body.extend(esec.data)
        shdrs.append(
            struct.pack(
                "<IIIIIIIIII",
                sh_name, sh_type, sh_flags, 0, off, sz, 0, 0, max(1, esec.align), 0
            )
        )

    symtab_shndx = len(shdrs)
    strtab_shndx = symtab_shndx + 1

    # .symtab
    sym_off = _align_body(4)
    body.extend(symtab_bytes)
    shdrs.append(
        struct.pack(
            "<IIIIIIIIII",
            shstrtab.add(".symtab"), SHT_SYMTAB, 0, 0, sym_off, len(symtab_bytes),
            strtab_shndx, first_global_sym_idx, 4, 16
        )
    )

    # .strtab
    str_off = _align_body(1)
    body.extend(strtab_bytes)
    shdrs.append(
        struct.pack(
            "<IIIIIIIIII",
            shstrtab.add(".strtab"), SHT_STRTAB, 0, 0, str_off, len(strtab_bytes),
            0, 0, 1, 0
        )
    )

    # .rel.<sec>
    for rel_name, target_shndx, rbytes in rel_sections:
        r_off = _align_body(4)
        body.extend(rbytes)
        shdrs.append(
            struct.pack(
                "<IIIIIIIIII",
                shstrtab.add(rel_name), SHT_REL, SHF_INFO_LINK, 0, r_off, len(rbytes),
                symtab_shndx, target_shndx, 4, 8
            )
        )

    # .shstrtab
    shstr_shndx = len(shdrs)
    shstr_off = _align_body(1)
    body.extend(shstrtab_bytes)
    shdrs.append(
        struct.pack(
            "<IIIIIIIIII",
            shstrtab.add(".shstrtab"), SHT_STRTAB, 0, 0, shstr_off, len(shstrtab_bytes),
            0, 0, 1, 0
        )
    )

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
