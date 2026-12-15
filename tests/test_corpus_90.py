"""Full Automated Verification Suite over All 90 Programs in `assembly_to_machine_code/`."""

from __future__ import annotations
from pathlib import Path
import unittest

from asmcodec.cx86_coder import encode_att_to_cx86
from asmcodec.cx86_decoder import CX86Decoder, decode_cx86_to_att, decode_cx86_to_x86
from asmcodec.elf32 import EI_MAG, build_elf32_relocatable
from asmcodec.x86_encoder import assemble_att_to_x86
from cli import verify_equivalent_x86

CORPUS_DIR = Path(__file__).resolve().parent.parent / "assembly_to_machine_code"


class TestCorpus90(unittest.TestCase):
    def test_all_90_files_exist(self) -> None:
        files = list(CORPUS_DIR.glob("*.asm"))
        self.assertEqual(len(files), 90)

    def test_all_90_standard_x86_and_cx86_roundtrip_modes(self) -> None:
        files = sorted(CORPUS_DIR.glob("*.asm"), key=lambda p: (len(p.stem), p.stem))
        total_x86_sections = 0
        total_cx86_compact = 0

        for fpath in files:
            with self.subTest(file=fpath.name):
                src = fpath.read_text(encoding="utf-8")
                orig_x86 = assemble_att_to_x86(src)
                elf_bytes = build_elf32_relocatable(orig_x86)
                self.assertEqual(elf_bytes[:4], EI_MAG)

                sec_bytes = sum(len(s.data) for s in orig_x86.sections.values() if not s.nobits)
                total_x86_sections += sec_bytes

                # 1. Default Compact Range-Coded Mode
                blob_compact = encode_att_to_cx86(src, preserve_local_names=False, raw_bits=False)
                total_cx86_compact += len(blob_compact)
                decoded_att = decode_cx86_to_att(blob_compact)
                recon_x86 = assemble_att_to_x86(decoded_att)
                ok, msg = verify_equivalent_x86(orig_x86, recon_x86)
                self.assertTrue(ok, f"{fpath.name} compact round-trip failed: {msg}")

                # Direct CX86 -> x86 decode path matches too
                direct_x86 = decode_cx86_to_x86(blob_compact)
                ok_d, msg_d = verify_equivalent_x86(orig_x86, direct_x86)
                self.assertTrue(ok_d, f"{fpath.name} direct x86 decode failed: {msg_d}")

                # 2. Raw Bit-Packed Mode (--raw-bits)
                blob_raw = encode_att_to_cx86(src, preserve_local_names=False, raw_bits=True)
                recon_raw_x86 = assemble_att_to_x86(decode_cx86_to_att(blob_raw))
                ok_r, msg_r = verify_equivalent_x86(orig_x86, recon_raw_x86)
                self.assertTrue(ok_r, f"{fpath.name} raw-bits round-trip failed: {msg_r}")

                # 3. Preserve Local Symbol Names Mode (--preserve-local-names)
                blob_named = encode_att_to_cx86(src, preserve_local_names=True, raw_bits=False)
                dec_named = CX86Decoder(blob_named).decode()
                recon_named_x86 = assemble_att_to_x86(decode_cx86_to_att(blob_named))
                ok_n, msg_n = verify_equivalent_x86(orig_x86, recon_named_x86)
                self.assertTrue(ok_n, f"{fpath.name} preserve-local-names failed: {msg_n}")
                # Every original defined label name & offset must match identically!
                self.assertEqual(orig_x86.symbols, recon_named_x86.symbols)

        # Compact CX86 binary across all 90 complete modules must be well under 60% of raw x86 sections
        self.assertLess(total_cx86_compact, int(total_x86_sections * 0.60))


if __name__ == "__main__":
    unittest.main()
