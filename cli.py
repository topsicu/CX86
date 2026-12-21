"""Command-Line Interface for Standard x86-32 Coder & CX86 Compact Machine Code Suite."""

from __future__ import annotations
import argparse
import glob
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

from asmcodec.cx86_coder import encode_att_to_cx86
from asmcodec.cx86_decoder import CX86Decoder, decode_cx86_to_att, format_module_att
from asmcodec.elf32 import build_elf32_relocatable, format_hex_listing
from asmcodec.x86_encoder import EncodedModule, X86Encoder, assemble_att_to_x86


def _canonical_reloc_key(enc: EncodedModule) -> List[Tuple[str, int, str, str]]:
    """Normalize relocations to `(patch_section, patch_offset, rel_type, semantic_target)`
    so that local label renames (`format` -> `.D0` at `.rodata+8`) verify exact physical target equality.
    """
    res: List[Tuple[str, int, str, str]] = []
    for r in enc.relocations:
        sym_pos = enc.symbols.get(r.symbol)
        bind = enc.sym_bindings.get(r.symbol, "local")
        if sym_pos is not None and sym_pos[0] is not None and bind == "local":
            target_desc = f"LOCAL:{sym_pos[0]}@{sym_pos[1] + r.addend}"
        else:
            target_desc = f"SYM:{r.symbol}{r.addend:+d}"
        res.append((r.section, r.offset, r.rel_type, target_desc))
    return sorted(res)


def verify_equivalent_x86(orig: EncodedModule, recon: EncodedModule) -> Tuple[bool, str]:
    """Verify section metadata/bytes, global symbol interface, and relocation equivalence."""
    for sname in set(orig.sections.keys()) | set(recon.sections.keys()):
        s1 = orig.sections.get(sname)
        s2 = recon.sections.get(sname)
        if s1 is None:
            if s2 and (len(s2.data) > 0 or s2.bss_size > 0):
                return False, f"Extra non-empty section {sname}"
            continue
        if s2 is None:
            if len(s1.data) > 0 or s1.bss_size > 0:
                return False, f"Missing non-empty section {sname}"
            continue
        if s1.nobits != s2.nobits:
            return False, f"Section {sname} nobits mismatch"
        if s1.flags != s2.flags:
            return False, f"Section {sname} flags mismatch: {s1.flags} vs {s2.flags}"
        if s1.entsize != s2.entsize:
            return False, f"Section {sname} entsize mismatch: {s1.entsize} vs {s2.entsize}"
        if s1.align != s2.align:
            return False, f"Section {sname} alignment mismatch: {s1.align} vs {s2.align}"
        if s1.nobits:
            if s1.bss_size != s2.bss_size:
                return False, f"Section {sname} bss_size mismatch: {s1.bss_size} vs {s2.bss_size}"
        else:
            if bytes(s1.data) != bytes(s2.data):
                return False, f"Section {sname} bytes mismatch ({len(s1.data)} vs {len(s2.data)} bytes)"

    # Check exported global/weak defined symbols & offsets
    g1 = {
        k: (v, orig.sym_visibilities.get(k, "default"))
        for k, v in orig.symbols.items()
        if v[0] is not None and orig.sym_bindings.get(k) in ("global", "weak")
    }
    g2 = {
        k: (v, recon.sym_visibilities.get(k, "default"))
        for k, v in recon.symbols.items()
        if v[0] is not None and recon.sym_bindings.get(k) in ("global", "weak")
    }
    if g1 != g2:
        return False, f"Exported global symbols mismatch: {g1} vs {g2}"

    r1 = _canonical_reloc_key(orig)
    r2 = _canonical_reloc_key(recon)
    if r1 != r2:
        return False, f"Relocations mismatch:\n  orig={r1}\n  recon={r2}"

    return True, "OK"


def cmd_x86_encode(args: argparse.Namespace) -> int:
    src = Path(args.input).read_text(encoding="utf-8")
    enc = assemble_att_to_x86(src)

    if args.output:
        elf_bytes = build_elf32_relocatable(enc)
        Path(args.output).write_bytes(elf_bytes)
        print(f"Wrote ELF32 relocatable object: {args.output} ({len(elf_bytes)} bytes)")

    if args.raw_text:
        text_sec = enc.sections.get(".text")
        raw_b = bytes(text_sec.data) if text_sec else b""
        Path(args.raw_text).write_bytes(raw_b)
        print(f"Wrote raw .text machine code: {args.raw_text} ({len(raw_b)} bytes)")

    if args.hex or (not args.output and not args.raw_text):
        listing = format_hex_listing(enc)
        if args.hex in (None, "-"):
            sys.stdout.write(listing)
        else:
            Path(args.hex).write_text(listing, encoding="utf-8")
            print(f"Wrote hex listing: {args.hex}")
    return 0


def cmd_cx86_encode(args: argparse.Namespace) -> int:
    src = Path(args.input).read_text(encoding="utf-8")
    enc_x86 = assemble_att_to_x86(src)
    elf_sz = len(build_elf32_relocatable(enc_x86))
    x86_prog_sz = sum(len(s.data) for s in enc_x86.sections.values() if not s.nobits)
    x86_text_sz = len(enc_x86.sections[".text"].data) if ".text" in enc_x86.sections else 0

    blob = encode_att_to_cx86(
        src,
        preserve_local_names=args.preserve_local_names,
        raw_bits=args.raw_bits,
    )
    out_path = args.output or (str(Path(args.input).with_suffix(".cx86")))
    Path(out_path).write_bytes(blob)

    print(
        f"Encoded {args.input} -> {out_path}\n"
        f"  .asm source size       : {len(src.encode('utf-8'))} bytes\n"
        f"  ELF32 .o size          : {elf_sz} bytes\n"
        f"  x86 .text+.data+.rodata: {x86_prog_sz} bytes (.text only: {x86_text_sz} bytes)\n"
        f"  CX86 compact binary    : {len(blob)} bytes "
        f"({100.0 * len(blob) / max(1, x86_prog_sz):.1f}% of x86 sections, "
        f"{100.0 * len(blob) / max(1, elf_sz):.1f}% of ELF32 .o)"
    )
    return 0


def cmd_cx86_decode(args: argparse.Namespace) -> int:
    blob = Path(args.input).read_bytes()
    dec_res = CX86Decoder(blob).decode()
    att_text = format_module_att(dec_res.module)

    if args.to_elf:
        enc_x86 = X86Encoder(dec_res.module).encode()
        elf_bytes = build_elf32_relocatable(enc_x86)
        Path(args.to_elf).write_bytes(elf_bytes)
        print(f"Wrote decoded ELF32 object: {args.to_elf} ({len(elf_bytes)} bytes)")

    if args.output in (None, "-"):
        if not args.to_elf or args.output == "-":
            sys.stdout.write(att_text)
    else:
        Path(args.output).write_text(att_text, encoding="utf-8")
        print(f"Wrote decoded AT&T assembly: {args.output} ({len(att_text.encode('utf-8'))} bytes)")
    return 0


def cmd_cx86_inspect(args: argparse.Namespace) -> int:
    blob = Path(args.input).read_bytes()
    dec_res = CX86Decoder(blob).decode()
    enc_x86 = X86Encoder(dec_res.module).encode()
    x86_insns = len(enc_x86.insn_logs)
    cx_insns = len(dec_res.trace)

    mode_str = "Raw Bit-Packed" if dec_res.raw_bits else "Adaptive Multi-Context Range Coded"
    sym_str = "Preserved Local Names" if dec_res.preserve_local_names else "Canonical Local Labels"
    print(f"CX86 Binary Inspection: {args.input} ({len(blob)} bytes)")
    print(f"  Encoding Mode : {mode_str} | {sym_str}")
    print(f"  CX86 Opcodes  : {cx_insns} (expands to {x86_insns} IA-32 instructions, {len(blob)*8 / max(1, x86_insns):.2f} bits/IA-32 insn total)")
    print("\nCX86 Instruction Stream:")
    for idx, tr in enumerate(dec_res.trace):
        print(f"  [{idx:03d}] {tr.opcode_name:<14s} -> {tr.summary}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    files = sorted(folder.glob("*.asm"), key=lambda p: (len(p.stem), p.stem))
    if not files:
        print(f"No .asm files found in {folder}", file=sys.stderr)
        return 1

    tot_asm = 0
    tot_elf = 0
    tot_x86_sec = 0
    tot_x86_text = 0
    tot_cx86 = 0
    tot_cx86_raw = 0
    tot_insns = 0
    tot_cx_ops = 0

    print(f"{'File':<10s} {'ASM':>6s} {'ELF.o':>7s} {'x86Sec':>7s} {'x86Txt':>7s} {'CX86':>6s} {'CX/Sec':>8s} {'Status'}")
    print("-" * 66)

    for fpath in files:
        src = fpath.read_text(encoding="utf-8")
        orig_x86 = assemble_att_to_x86(src)
        elf_b = build_elf32_relocatable(orig_x86)

        asm_sz = len(src.encode("utf-8"))
        elf_sz = len(elf_b)
        sec_sz = sum(len(s.data) for s in orig_x86.sections.values() if not s.nobits)
        txt_sz = len(orig_x86.sections[".text"].data) if ".text" in orig_x86.sections else 0

        cx_blob = encode_att_to_cx86(src, preserve_local_names=args.preserve_local_names, raw_bits=False)
        cx_raw_blob = encode_att_to_cx86(src, preserve_local_names=args.preserve_local_names, raw_bits=True)

        # Full round-trip verification: .cx86 -> decoded .asm -> standard x86 encoder!
        dec_res = CX86Decoder(cx_blob).decode()
        decoded_asm = format_module_att(dec_res.module)
        recon_x86 = assemble_att_to_x86(decoded_asm)
        ok, msg = verify_equivalent_x86(orig_x86, recon_x86)
        if not ok:
            print(f"{fpath.name:<10s} FAILED verification: {msg}", file=sys.stderr)
            return 2

        tot_asm += asm_sz
        tot_elf += elf_sz
        tot_x86_sec += sec_sz
        tot_x86_text += txt_sz
        tot_cx86 += len(cx_blob)
        tot_cx86_raw += len(cx_raw_blob)
        tot_insns += len(orig_x86.insn_logs)
        tot_cx_ops += len(dec_res.trace)

        ratio = 100.0 * len(cx_blob) / max(1, sec_sz)
        print(f"{fpath.name:<10s} {asm_sz:6d} {elf_sz:7d} {sec_sz:7d} {txt_sz:7d} {len(cx_blob):6d} {ratio:7.1f}%  OK")

    print("-" * 66)
    print(f"TOTAL ({len(files)} files, {tot_insns} IA-32 insns -> {tot_cx_ops} CX86 ops):")
    print(f"  AT&T Source (.asm)            : {tot_asm:7d} bytes")
    print(f"  Standard ELF32 (.o)           : {tot_elf:7d} bytes")
    print(f"  Standard x86 (.text+.ro/.data): {tot_x86_sec:7d} bytes (.text only: {tot_x86_text} bytes)")
    print(f"  CX86 Raw Bit-Packed (--raw)   : {tot_cx86_raw:7d} bytes ({100.0 * tot_cx86_raw / max(1, tot_x86_sec):.1f}% of x86 sections)")
    print(
        f"  CX86 Final Compact Binary     : {tot_cx86:7d} bytes "
        f"({100.0 * tot_cx86 / max(1, tot_x86_sec):.1f}% of x86 sections | "
        f"{100.0 * tot_cx86 / max(1, tot_x86_text):.1f}% of x86 .text | "
        f"{100.0 * tot_cx86 / max(1, tot_elf):.1f}% of ELF32 .o | "
        f"{100.0 * tot_cx86 / max(1, tot_asm):.1f}% of .asm)"
    )
    print(f"  Average bits per IA-32 insn   : {tot_cx86 * 8 / max(1, tot_insns):.2f} bits (including all .rodata/.data/.bss & symbols!)")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cli.py",
        description="Dynamic x86-32 AT&T Standard Machine Code Assembler & CX86 Compact Machine Code Coder/Decoder",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_x86 = sub.add_parser("x86-encode", aliases=["asm"], help="Part 1: Encode AT&T x86-32 .asm to standard x86 machine code (ELF32 .o / hex / raw)")
    p_x86.add_argument("input", help="Input .asm file")
    p_x86.add_argument("-o", "--output", help="Output ELF32 relocatable object file (.o)")
    p_x86.add_argument("--hex", help="Write objdump-style annotated hex listing (use '-' for stdout)")
    p_x86.add_argument("--raw-text", help="Write raw .text machine code bytes to file")
    p_x86.set_defaults(func=cmd_x86_encode)

    p_cxe = sub.add_parser("cx86-encode", aliases=["pack"], help="Part 2: Encode AT&T x86-32 .asm to CX86 compact machine code (.cx86)")
    p_cxe.add_argument("input", help="Input .asm file")
    p_cxe.add_argument("-o", "--output", help="Output .cx86 compact binary file")
    p_cxe.add_argument("--preserve-local-names", action="store_true", help="Preserve original local non-exported label names")
    p_cxe.add_argument("--raw-bits", action="store_true", help="Disable adaptive range coding (output raw bit-packed CX86 stream)")
    p_cxe.set_defaults(func=cmd_cx86_encode)

    p_cxd = sub.add_parser("cx86-decode", aliases=["unpack"], help="Part 2: Decode CX86 compact binary (.cx86) back to AT&T .asm and/or ELF32 .o")
    p_cxd.add_argument("input", help="Input .cx86 compact binary file")
    p_cxd.add_argument("-o", "--output", help="Output reconstructed AT&T .asm file (default: stdout)")
    p_cxd.add_argument("-e", "--to-elf", "--elf", dest="to_elf", help="Directly emit standard x86-32 ELF32 relocatable object (.o)")
    p_cxd.set_defaults(func=cmd_cx86_decode)

    p_cxi = sub.add_parser("cx86-inspect", aliases=["show"], help="Inspect & disassemble a CX86 compact binary file")
    p_cxi.add_argument("input", help="Input .cx86 compact binary file")
    p_cxi.set_defaults(func=cmd_cx86_inspect)

    p_bm = sub.add_parser("benchmark", aliases=["bench"], help="Run full round-trip verification & compression benchmark on a directory of .asm files")
    p_bm.add_argument("folder", nargs="?", default="assembly_to_machine_code", help="Folder containing .asm files")
    p_bm.add_argument("--preserve-local-names", action="store_true", help="Benchmark with local label names preserved")
    p_bm.set_defaults(func=cmd_benchmark)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
