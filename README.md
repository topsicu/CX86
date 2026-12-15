# CX86 — Dynamic x86-32 AT&T Assembler & Compact Machine Code Suite

Implementare 100% dinamică în **Python 3.12 pur** (zero dependențe externe, fără biblioteci de Assembly sau compresie) pentru:
1. **Partea 1 (`x86-encode`)**: Asamblor IA-32 32-bit (sintaxă GNU `as` / AT&T) → cod mașină x86-32 standard (**ELF32 relocabil `.o`**, binar raw `.text` și listing hex stil `objdump -d -r`).
2. **Partea 2 (`cx86-encode` / `cx86-decode` / `cx86-inspect`)**: Coder și Decoder pentru arhitectura compactă **`CX86`** (*Compact-x86 Bitstream ISA*), proiectată pentru densitate maximă de stocare și acoperire dinamică completă a întregului set IA-32.

---

## Metode Tehnice Utilizate

### Partea 1 — Asamblor Standard IA-32 (`asmcodec/parser.py`, `x86_isa.py`, `x86_encoder.py`, `elf32.py`)
- **Parser & Evaluator Expresii AT&T**: recursive-descent pentru expresii aritmetice/simbolice cu contor de locație `.`, constante `.equ`/`.set`/`=`, etichete numerice locale (`1f`/`1b`), comentarii C/ASM, directive `.text`/`.data`/`.rodata`/`.bss`/`.section`, `.byte`/`.word`/`.long`/`.quad`/`.float`/`.double`/`.ascii`/`.asciz`/`.space`/`.balign`/`.p2align`, `.globl`/`.weak`/`.hidden`.
- **Encoder IA-32 Multi-Pass**: tabel declarativ IA-32 (`8/16/32-bit` ALU/GPR, prefix `0x66`, `CMOVcc`/`SETcc`/`Jcc`, `SHLD`/`SHRD`, `BT*`/`BSF`/`BSR`/`POPCNT`/`BSWAP`/`CMPXCHG`/`XADD`, string ops cu `rep`/`repe`/`repne`/`lock`, x87 FPU, SSE/SSE2, override-uri de segment `%fs:`/`%gs:`, apeluri/salturi indirecte `*`).
- **ModR/M + SIB & Branch Relaxation**: codificare conform Intel SDM (`(%esp)` → SIB `0x24`, `(%ebp)` → `disp8=0`, `0x83` sign-extended `imm8`, forme scurte acumulator `%al`/`%ax`/`%eax` și `moffs`), relaxare iterativă `rel8` ↔ `rel32` până la punct fix, relocări `R_386_32` / `R_386_PC32` (inclusiv relocări duble per instrucțiune) și serializator binar **ELF32 (`ET_REL`, `EM_386`)**.

### Partea 2 — Arhitectura Compactă `CX86-Ultra v2` (`cx86_isa.py`, `cx86_bitstream.py`, `cx86_coder.py`, `cx86_decoder.py`)
- **ISA pe Biți în Două Niveluri (32 opcodes, 5 biți)**:
  - **12 Macro-Instrucțiuni Universale ABI**: `M_PROLOGUE`, `M_EPILOGUE` (include `ret`), `M_CALL_SEQ` (cu aliniere stivă System V `subl $pad, %esp` + `pushl`* + `call` + `addl`), `M_ESP_CALL` (apeluri GCC cu argumente `movl`/`fstp*`/`movs*` pe sloturi `k(%esp)` cu offset implicit secvențial), `M_LOAD_ALU` (fuziune 2/3 adrese `mov; alu; [mov]`), `M_CMP_JCC`, `M_TEST_JCC`, `M_LOOP_LATCH` (`decl; jnz` și `inc/dec; cmp; jcc`), `M_DIV32` (`cltd; idivl` / `xor %edx,%edx; divl`), `M_ZERO_REG`, `M_SYS_EXIT`, `M_REPEAT`.
  - **Tier-1 Fast-Path + Tier-2 Orthogonal Fallback (`T2_GENERIC`)**: codifică ortogonal orice instrucțiune IA-32 validă (catalog complet + fallback string), garantând funcționare 100% dinamică pe programe nevăzute.
- **Programare Dinamică Viterbi pe Basic-Block DAG**: encoder-ul explorează toate partiționările posibile (single-op, macro-op, `M_REPEAT`) clonând starea exactă a codorului aritmetic și a regiștrilor și selectează calea de cost minim în biți; decodarea rămâne liniară $\mathcal{O}(N)$.
- **LZ77 pe Fluxul de Instrucțiuni (`OP_M_REPEAT`)**: referințe înapoi `(dist, len)` către secvențe canonice de $\ge 2$ instrucțiuni IA-32 deja emise în `.text`.
- **Adresare Compactă & Simboluri**:
  - 7 moduri de adresare (sloturi `%ebp`/`%esp` scalate cu 4, `(reg)`, `sym`, `sym(,%idx,4)`, `disp(base)`, `sym+off`, general IA-32).
  - Tabel de simboluri partiționat în 3 spații (`code_syms`, `data_syms`, `ext_syms`), dicționar static ABI C/POSIX (64 intrări codate delta-sortat + fallback dinamic), **Move-To-Front (`data_mru`)** pe simbolurile de date și **ținte de salt relative** (`next_block`, `loop_head`, `exit_label`).
  - **Codare Hipergeometrică Fără Memorie** a pozițiilor etichetelor din `.text` ($P_0 = 1 - r/s$) fără framing pe basic-block-uri.
- **Modelare Regiștri**: **Move-To-Front (MRU)** pe regiștrii 32-bit + **exclusion coding** (7 stări la `movl %r1, %r2` și `xorl`) + promovare automată ABI a `%eax`/`%edx` după `call`/`div`.
- **Compresor Universal de String-uri & Date**: bit dedicat `\n` final pe `.asciz`, scurtătură ISO-C99 pentru format-strings unitare (`%d`, `%ld`, `%08x`...), back-references **LZ77 intra-modul**, regulă tipografică de spațiu după `,`/`=`/`:`, predictor de continuare UTF-8 (`0xC2..0xDF` → `0x80..0xBF`), arbore neechilibrat pe frecvențele latine cu mixing de ordin 1 pe octetul anterior, și reprezentare scurtă pe 12/16 biți pentru float/double IEEE-754 dyadice.
- **Codor Aritmetic Binar PAQ8-Style (0 octeți header extern)**: Range Coder pe 32 biți cu **Log-Odds Context Mixing** în aritmetică întreagă fixă (`STRETCH`/`SQUASH` 12-bit), codare binară trunchiată (`index`) și terminare minimală de interval (`0,35 B`/fișier overhead total de flush + rotunjire).

---

## Rezultate (`CX86-Ultra v2`) pe Corpusul `assembly_to_machine_code` (90 Programe)

Toate cele 90 de programe (`2.310` instrucțiuni IA-32 → `1.393` opcodes `CX86`, incluzând toate secțiunile `.rodata`/`.data`/`.bss`, șirurile, float-urile și simbolurile) trec verificarea **round-trip octet-cu-octet** (`orig.asm → .cx86 → decoded.asm → x86 standard`) și suita de teste dinamice pe programe nevăzute (`13/13 OK`).

| Reprezentare | Total (90 fișiere) | Medie per fișier (raport) | Raport agregat | Record ([6.asm](assembly_to_machine_code/6.asm)) |
|---|---:|---:|---:|---:|
| **Standard ELF32 (`.o`)** | `70.240 B` | **21,77× mai compact** | **16,22×** (`6,16%`) | `548 B → 8 B` (**68,5×**) |
| **Sursă Assembly AT&T (`.asm`)** | `54.018 B` | **13,22× mai compact** | **12,48×** (`8,02%`) | `156 B → 8 B` (**19,5×**) |
| **`LZMA2-Extreme` (`FORMAT_RAW`) pe `.asm`** | `24.357 B` | — | **5,63×** mai mic | — |
| **Octeți raw x86 + `LZMA2-Extreme`** *(fără simboluri/relocări)* | `8.172 B` | — | **1,89×** mai mic | — |
| **Octeți raw x86 + `Deflate-9`** *(fără simboluri/relocări)* | `7.547 B` | — | **1,74×** mai mic | — |
| **Secțiuni x86 raw (`.text + .data + .rodata`)** | `9.429 B` | **2,24× mai compact** | **2,18×** (`45,92%`) | `32 B → 8 B` (**4,0×**) |
| **Doar `.text` x86 gol** *(fără date/string-uri/simboluri)* | `7.270 B` | **1,76× mai compact** | **1,68×** (`59,56%`) | `28 B → 8 B` (**3,5×**) |
| **`CX86-Ultra v2` (`--raw-bits`, fără codor entropic)** | `5.149 B` | — | `54,61%` din x86 raw | — |
| **`CX86-Ultra v2` (Final Compact)** | **`4.330 B`** | **`48,1 B`/fișier** | **`15,00 biți`/IA-32 insn** | **`8 B` (`10,67 biți`/insn)** |

*(În testul comparativ direct per fișier, `CX86-Ultra v2` bate atât `LZMA2-Extreme (FORMAT_RAW)` cât și `Deflate-9 (wbits=-15)` pe **90 din 90 de fișiere**.)*

---

## Utilizare (CLI)

```powershell
# Partea 1: Assembly AT&T -> cod mașină x86-32 standard (ELF32 .o / listing hex / raw .text)
python cli.py x86-encode assembly_to_machine_code/86.asm -o 86.o --hex - --raw-text 86.bin

# Partea 2: Compactare .asm -> .cx86 (opțional: --preserve-local-names sau --raw-bits)
python cli.py cx86-encode assembly_to_machine_code/86.asm -o 86.cx86

# Disassembly / inspecție a instrucțiunilor CX86
python cli.py cx86-inspect 86.cx86

# Decodare .cx86 -> Assembly AT&T (.asm) și/sau direct ELF32 (.o)
python cli.py cx86-decode 86.cx86 -o 86_decoded.asm --to-elf 86_decoded.o

# Benchmark complet & suită de teste automate (90 fișiere + teste IA-32 + programe nevăzute)
python cli.py benchmark assembly_to_machine_code
python -m unittest discover -s tests -v
```
