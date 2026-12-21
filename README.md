# CX86 — Dynamic x86-32 AT&T Assembler & Compact Machine Code Suite

Implementare 100% dinamică în **Python 3.12 pur** (zero dependențe externe, fără biblioteci de Assembly sau compresie) pentru:
1. **Partea 1 (`x86-encode`)**: Asamblor IA-32 32-bit (sintaxă GNU `as` / AT&T) → cod mașină x86-32 standard (**ELF32 relocabil `.o`**, binar raw `.text` și listing hex stil `objdump -d -r`).
2. **Partea 2 (`cx86-encode` / `cx86-decode` / `cx86-inspect`)**: Coder și Decoder pentru arhitectura compactă **`CX86`** (*Compact-x86 Bitstream ISA*), proiectată pentru densitate maximă de stocare și acoperire dinamică completă a întregului set IA-32.

---

## Metode Tehnice Utilizate

### Partea 1 — Asamblor Standard IA-32 (`asmcodec/parser.py`, `x86_isa.py`, `x86_encoder.py`, `elf32.py`)
- **Parser & Evaluator Expresii AT&T**: recursive-descent pentru expresii aritmetice/simbolice cu contor de locație `.`, constante `.equ`/`.set`/`.equiv`, etichete numerice locale (`1f`/`1b`), comentarii C/ASM, directive `.text`/`.data`/`.rodata`/`.bss`/`.section`, `.byte`/`.word`/`.long`/`.quad`/`.float`/`.double`/`.ascii`/`.asciz`/`.space`/`.skip`/`.fill`/`.balign`/`.p2align`, `.globl`/`.weak`/`.hidden`/`.extern`/`.size`/`.comm`/`.lcomm`, concatenare de șiruri adiacente și verificarea alinierii.
- **Encoder IA-32 Multi-Pass**: tabel declarativ IA-32 (`8/16/32-bit` ALU/GPR, prefix `0x66`, `CMOVcc`/`SETcc`/`Jcc`, `SHLD`/`SHRD`, `BT*`/`BSF`/`BSR`/`POPCNT`/`BSWAP`/`CMPXCHG`/`XADD`, string ops cu `rep`/`repe`/`repne`/`lock`, x87 FPU inclusiv forme `wait`/status/control/pop, MMX, SSE/SSE2 inclusiv comparații cu imediat, transferuri far `ljmp`/`lcall`/`lret*`, override-uri de segment `%fs:`/`%gs:`, apeluri/salturi indirecte `*`), ordonare canonică a prefixelor și validare a lățimii/clasei operandelor.
- **ModR/M + SIB & Branch Relaxation**: codificare conform Intel SDM (`(%esp)` → SIB `0x24`, `(%ebp)` → `disp8=0`, `0x83` sign-extended `imm8`, forme scurte acumulator `%al`/`%ax`/`%eax` și `moffs`), relaxare iterativă `rel8` ↔ `rel32` până la punct fix, relocări `R_386_32`/`R_386_PC32`/`R_386_16`/`R_386_PC16`/`R_386_8`/`R_386_PC8` (inclusiv relocări duble per instrucțiune) și serializator binar **ELF32 (`ET_REL`, `EM_386`)** cu secțiuni/steaguri/entsize, simboluri `SHN_ABS`/`SHN_COMMON`, `SHF_MERGE`/`SHF_STRINGS` și `shstrtab` corecte; `.comm`/`.lcomm` locale sunt alocate în `.bss`, iar NaN-urile primesc biții compatibili GAS (payload all-ones cu semn păstrat).

### Partea 2 — Arhitectura Compactă `CX86-Ultra v2` (`cx86_isa.py`, `cx86_bitstream.py`, `cx86_coder.py`, `cx86_decoder.py`)
- **ISA pe Biți în Două Niveluri (32 opcodes, 5 biți)**:
  - **12 Macro-Instrucțiuni Universale ABI**: `M_PROLOGUE`, `M_EPILOGUE` (include `ret`), `M_CALL_SEQ` (cu aliniere stivă System V `subl $pad, %esp` + `pushl`* + `call` + `addl`), `M_ESP_CALL` (apeluri GCC cu argumente `movl`/`fstp*`/`movs*` pe sloturi `k(%esp)` cu offset implicit secvențial), `M_LOAD_ALU` (fuziune 2/3 adrese `mov; alu; [mov]`), `M_CMP_JCC`, `M_TEST_JCC`, `M_LOOP_LATCH` (`decl; jnz` și `inc/dec; cmp; jcc`), `M_DIV32` (`cltd; idivl` / `xor %edx,%edx; divl`), `M_ZERO_REG`, `M_SYS_EXIT`, `M_REPEAT`.
  - **Tier-1 Fast-Path + Tier-2 Orthogonal Fallback (`T2_GENERIC`)**: codifică ortogonal orice instrucțiune IA-32 validă (catalog complet extins cu forme far și comparații SSE + fallback string), garantând funcționare 100% dinamică pe programe nevăzute.
- **Robustețe CX86 & Metadate**: păstrează exact metadatele secțiunilor standard (nume, flags, nobits, entsize, aliniere) și round-trip-ul secțiunilor nonstandard, materializează `.comm`/`.lcomm` locale în `.bss`, ocolește coliziunile de simboluri sintetice `.L*`/`.D*`, suportă relocări `R_386_8`/`16`/`32` cu addend și semn pentru NaN, iar bitstream-ul validează markerii, fluxurile escapate goale și intervalul `var_uint` pe 64 de biți. Ambele moduri CX86 (adaptiv și `--raw-bits`) sunt verificate prin round-trip complet.
- **Programare Dinamică Viterbi pe Basic-Block DAG**: encoder-ul explorează toate partiționările posibile (single-op, macro-op, `M_REPEAT`) clonând starea exactă a codorului aritmetic și a regiștrilor și selectează calea de cost minim în biți; decodarea rămâne liniară $\mathcal{O}(N)$.
- **LZ77 pe Fluxul de Instrucțiuni (`OP_M_REPEAT`)**: referințe înapoi `(dist, len)` către secvențe canonice de $\ge 2$ instrucțiuni IA-32 deja emise în `.text`.
- **Adresare Compactă & Simboluri**:
  - 7 moduri de adresare (sloturi `%ebp`/`%esp` scalate cu 4, `(reg)`, `sym`, `sym(,%idx,4)`, `disp(base)`, `sym+off`, general IA-32).
  - Tabel de simboluri partiționat în 3 spații (`code_syms`, `data_syms`, `ext_syms`), dicționar static ABI C/POSIX (64 intrări codate delta-sortat + fallback dinamic), **Move-To-Front (`data_mru`)** pe simbolurile de date și **ținte de salt relative** (`next_block`, `loop_head`, `exit_label`).
  - **Codare Hipergeometrică Fără Memorie** a pozițiilor etichetelor din `.text` ($P_0 = 1 - r/s$) fără framing pe basic-block-uri.
- **Modelare Regiștri**: **Move-To-Front (MRU)** pe regiștrii 32-bit + **exclusion coding** (7 stări la `movl %r1, %r2` și `xorl`) + promovare automată ABI a `%eax`/`%edx` după `call`/`div`.
- **Compresor Universal de String-uri & Date**: bit dedicat `\n` final pe `.asciz`, scurtătură ISO-C99 pentru format-strings unitare (`%d`, `%ld`, `%08x`...), back-references **LZ77 intra-modul**, regulă tipografică de spațiu după `,`/`=`/`:`, predictor de continuare UTF-8 (`0xC2..0xDF` → `0x80..0xBF`), arbore neechilibrat pe frecvențele latine cu mixing de ordin 1 pe octetul anterior, și reprezentare scurtă pe 12/16 biți pentru float/double IEEE-754 dyadice.
- **Codor Aritmetic Binar PAQ8-Style (0 octeți header extern)**: Range Coder pe 32 biți cu **Log-Odds Context Mixing** în aritmetică întreagă fixă (`STRETCH`/`SQUASH` 12-bit), codare binară trunchiată (`index`) și terminare minimală de interval (`0,35 B`/fișier overhead total de flush + rotunjire).

### Nou în `CX86-Ultra v3` (`CX86Config` — Metode Adăugate & Ablation)
- **Codare Progresii Aritmetice & Delta pe Vectori Numerici (`use_array_delta`, activ default — `-22 B`)**: detectează vectori `.long` și `.float` (`len >= 3`) care formează progresii aritmetice exacte (`(start, step, len)`) sau secvențe cu diferențe mici (delta zigzag între elemente consecutive, respectiv delta pe mantise/exponenți IEEE-754).
- **Model Lingvistic Static Universal Order-1 (`use_lang_model`, activ default — `-15 B`)**: tabel static universal de bigrame (22 caractere de bază × 8 succesori probabili pentru text latin/RO/EN și `printf`/`scanf` C-stdio) integrat cu un bit de hit-rate adaptiv în compresorul de string-uri `.asciz`/`.ascii`.
- **Alte metode implementate în `CX86Config` și evaluate în ablation (dezactivate default)**:
  - **Expresii fără registru / acumulator implicit `%eax` (`use_expr_regfree`)**: fuziune `M_LOAD_CMP_JCC` (`movl src1, %eax; cmpl src2, %eax; j<cc>`) și bit implicit `%eax` pe `OP_M_LOAD_ALU` (`-4 B` izolat, `0 B` combinat cu v3).
  - **Online-SGD PAQ8 Logistic Mixer (`use_sgd_mixer`)**: mixer logistic pe 4 contexte (`Order-0`, `prev_op`, `(prev2_op, prev_op)`, `top_mru_reg`) cu ponderi în virgulă fixă actualizate online prin gradient descent (`-3 B` izolat, `+2 B` combinat pe fișiere scurte din cauza vitezei de convergență).
  - **Canonizare Peephole Semantică (`use_semantic`)**: transformări funcțional-echivalente (`movl $0, %r → xorl %r, %r`, `cmpl $0, %r → testl %r, %r`, `addl/subl $1 → incl/decl` cu analiză de liveness pe EFLAGS); produce `+5 B` deoarece diluează probabilitățile macro-opurilor dominante.

---

## Rezultate pe Corpusul `assembly_to_machine_code` (90 Programe)

Toate cele 90 de programe (`2.310` instrucțiuni IA-32 → `1.393` opcodes `CX86`, incluzând toate secțiunile `.rodata`/`.data`/`.bss`, șirurile, float-urile și simbolurile) trec verificarea **round-trip octet-cu-octet** (`orig.asm → .cx86 → decoded.asm → x86 standard`) în ambele moduri CX86, iar suita completă de **28 de teste** trece (`28/28 OK`, inclusiv 5 scenarii dinamice pe programe nevăzute și verificarea metadatelor de secțiuni/relocări).

### Benchmark `CX86-Ultra v3` vs `CX86-Ultra v2`

| Reprezentare | Total (90 fișiere) | Medie per fișier (`v2` / `v3`) | Raport agregat (`v2` / `v3`) | Record ([6.asm](assembly_to_machine_code/6.asm)) |
|---|---:|---:|---:|---:|
| **Standard ELF32 (`.o`)** | `70.240 B` | **21,77×** / **22,07×** | **16,22×** (`6,16%`) / **16,36×** (`6,11%`) | `548 B → 8 B` (**68,5×**) |
| **Sursă Assembly AT&T (`.asm`)** | `54.018 B` | **13,22×** / **13,35×** | **12,48×** (`8,02%`) / **12,58×** (`7,95%`) | `156 B → 8 B` (**19,5×**) |
| **`LZMA2-Extreme` (`FORMAT_RAW`) pe `.asm`** | `24.357 B` | — | **5,63×** / **5,67×** mai mic | — |
| **Octeți raw x86 + `LZMA2-Extreme`** *(fără simboluri/relocări)* | `8.172 B` | — | **1,89×** / **1,90×** mai mic | — |
| **Octeți raw x86 + `Deflate-9`** *(fără simboluri/relocări)* | `7.547 B` | — | **1,74×** / **1,76×** mai mic | — |
| **Secțiuni x86 raw (`.text + .data + .rodata`)** | `9.429 B` | **2,24×** / **2,27×** | **2,18×** (`45,92%`) / **2,20×** (`45,53%`) | `32 B → 8 B` (**4,0×**) |
| **Doar `.text` x86 gol** *(fără date/string-uri/simboluri)* | `7.270 B` | **1,76×** / **1,78×** | **1,68×** (`59,56%`) / **1,69×** (`59,05%`) | `28 B → 8 B` (**3,5×**) |
| **`CX86-Ultra v2` (`--raw-bits`, fără codor entropic)** | `5.149 B` | — | `54,61%` din x86 raw | — |
| **`CX86-Ultra v3` (`--raw-bits`, fără codor entropic)** | `5.111 B` | — | `54,20%` din x86 raw | — |
| **`CX86-Ultra v2` (Final Compact)** | **`4.330 B`** | `48,1 B`/fișier | `15,00 biți`/IA-32 insn | `8 B` (`10,67 biți`/insn) |
| **`CX86-Ultra v3` (Final Compact — Default)** | **`4.293 B`** (`-37 B`) | **`47,7 B`/fișier** | **`14,87 biți`/IA-32 insn** | **`8 B` (`10,67 biți`/insn)** |

*(În testul comparativ direct per fișier, atât `v2` cât și `v3` bat `LZMA2-Extreme (FORMAT_RAW)` și `Deflate-9 (wbits=-15)` pe **90 din 90 de fișiere**.)*

### Studiu de Ablation `v2 → v3` (90 fișiere, round-trip 90/90)

| Configurație | Total | Delta vs `v2` | Verificare | Timp (90 fiș.) |
|---|---:|---:|:---:|---:|
| `v2` Baseline (`all False`) | `4.330 B` | `0 B` | 90/90 exact x86 | `0,71s` |
| `+ use_expr_regfree` | `4.326 B` | `-4 B` | 90/90 exact x86 | `0,71s` |
| `+ use_sgd_mixer` | `4.327 B` | `-3 B` | 90/90 exact x86 | `0,96s` |
| `+ use_lang_model` | `4.315 B` | `-15 B` | 90/90 exact x86 | `0,70s` |
| `+ use_array_delta` | `4.308 B` | `-22 B` | 90/90 exact x86 | `0,74s` |
| **`v3` Default (`use_lang_model + use_array_delta`)** | **`4.293 B`** | **`-37 B`** | **90/90 exact x86** | **`0,70s`** |
| `use_lang_model + use_array_delta + use_expr_regfree` | `4.293 B` | `-37 B` | 90/90 exact x86 | `0,73s` |
| `use_lang_model + use_array_delta + use_sgd_mixer` | `4.295 B` | `-35 B` | 90/90 exact x86 | `0,98s` |
| `use_semantic` (echivalență funcțională) | `4.335 B` | `+5 B` | 90/90 funcțional | `0,70s` |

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
