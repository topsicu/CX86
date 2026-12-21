<div align="center">

# CX86

**Asamblor x86-32 (AT&T) & format binar compact de cod mașină**

**Echipa (Grupa 141):** Bejan-Topsi Răzvan-Robert · Tudor Bichiș

`Python 3.12` · `Zero dependențe` · `4,29 KB / 90 programe` · `14,87 biți / instrucțiune` · `29/29 teste`

</div>

---

## Cum funcționează

### 1. Asamblor x86-32 (`x86-encode`)

Transformă codul Assembly AT&T în cod mașină IA-32 standard și fișiere obiect ELF32 (`.o`), fără biblioteci externe.

- **Parser & evaluator de expresii** — parsează sintaxa GNU `as`, rezolvă etichete, constante și expresii simbolice pe secțiuni.
- **Encoder IA-32 multi-pass** — generează codul mașină binar cu optimizări de lungime (forme scurte pentru acumulator și imediate pe 8 biți) și relaxare iterativă a salturilor (`rel8` ↔ `rel32`).
- **Generator ELF32** — împachetează secțiunile, simbolurile și relocările într-un `.o` relocabil, link-abil direct cu `gcc -m32` / `ld`.

### 2. Arhitectura compactă CX86 (`cx86-encode` / `cx86-decode`)

În loc să comprime octeți brute x86, `CX86` rescrie programul într-un flux binar pe biți optimizat statistic, apoi îl reconstruiește 100% identic la nivel de cod mașină.

- **ISA pe biți + Macro-instrucțiuni** — folosește 32 de opcodes pe 5 biți care fuzionează tipare frecvente (prolog/epilog, apeluri de funcții, bucle, împărțiri, comparație + salt), plus un mod fallback universal pentru orice instrucțiune IA-32 rară.
- **Programare dinamică (Viterbi)** — encoder-ul testează toate combinațiile de instrucțiuni și macro-uri pe fiecare bloc și o alege pe cea cu cost minim în biți; decoder-ul rulează liniar.
- **Repetări LZ77 pe instrucțiuni** — înlocuiește secvențele identice de instrucțiuni cu referințe scurte `(distanță, lungime)`.
- **Regiștri, simboluri și salturi relative** — regiștrii și variabilele folosesc liste *Move-To-Front* (cele recente costă 1–2 biți), funcțiile standard C folosesc un dicționar static, iar etichetele sunt plasate fără separatori de bloc (codare hipergeometrică).
- **Compresie pentru date și string-uri (`v3`)** — string-urile combină referințe LZ77, tokeni pentru format-strings C și un model static universal de bigrame; vectorii numerici detectează progresii aritmetice și codare delta.
- **Codor aritmetic binar (PAQ8-style)** — împachetează fiecare bit într-un singur flux adaptiv cu mixing pe contexte, fără header extern.

---

## Benchmark

### Corpus principal — [`assembly_to_machine_code/`](assembly_to_machine_code) (90 programe, 2.310 instrucțiuni)

Fiecare fișier trece verificarea **round-trip exact** (`orig.asm → .cx86 → decoded.asm → x86`), incluzând toate string-urile, vectorii, simbolurile și relocările.

| Metrică | `.asm` *(original)* | `LZMA2` *(pe x86)* | `Deflate-9` *(pe x86)* | `CX86 v2` | **`CX86 v3`** |
|---|---:|---:|---:|---:|---:|
| **Total (90 fișiere)** | `54.018 B` | `8.172 B` | `7.547 B` | `4.330 B` | **`4.294 B`** |
| **Medie / fișier** | `600,2 B` | `90,8 B` | `83,9 B` | `48,1 B` | **`47,7 B`** |
| **Compactare vs `.asm`** | `1,0×` | `6,6×` | `7,2×` | `12,5×` | **`12,6×`** |
| **Biți / instrucțiune x86** | `187,1` | `28,3` | `26,1` | `15,00` | **`14,87`** |
| **`CX86 v3` față de format** | `12,6× mai mic` | `1,9× mai mic` | `1,8× mai mic` | `-36 B` | **`—`** |

> **Referințe x86 standard:** `ELF32 (.o)` = `77.676 B` (**18,1×** mai mare decât `CX86 v3`) · secțiuni x86 raw = `9.429 B` (**2,2×** mai mare).  
> **Record individual:** [`6.asm`](assembly_to_machine_code/6.asm) — `608 B` ELF32 / `156 B` `.asm` → **`8 B`** CX86. Pe fișiere individuale, `CX86` bate `LZMA2` și `Deflate-9` pe **90 / 90** programe.

### Corpus extins — [`extra_tests/`](extra_tests) (100 programe noi, 1.543 instrucțiuni)

100 de programe x86-32 complet diferite de corpusul inițial (algoritmi matematici, hash-uri, manipulare de biți, sortări, string-uri, SSE/x87, jump tables, `rep movsb`/`stosl`, syscall-uri Linux). **100 / 100** trec verificarea round-trip exactă.

| Metrică | `.asm` *(original)* | `LZMA2` *(pe x86)* | `Deflate-9` *(pe x86)* | `CX86 v2` | **`CX86 v3`** |
|---|---:|---:|---:|---:|---:|
| **Total (100 fișiere)** | `38.157 B` | `6.626 B` | `6.028 B` | `3.685 B` | **`3.651 B`** |
| **Medie / fișier** | `381,6 B` | `66,3 B` | `60,3 B` | `36,9 B` | **`36,5 B`** |
| **Compactare vs `.asm`** | `1,0×` | `5,8×` | `6,3×` | `10,4×` | **`10,5×`** |
| **Biți / instrucțiune x86** | `197,8` | `34,4` | `31,3` | `19,11` | **`18,93`** |
| **`CX86 v3` față de format** | `10,5× mai mic` | `1,8× mai mic` | `1,7× mai mic` | `-34 B` | **`—`** |

> **Referințe x86 standard:** `ELF32 (.o)` = `70.652 B` (**19,4×** mai mare decât `CX86 v3`) · secțiuni x86 raw = `7.092 B` (**1,9×** mai mare).  
> **Record individual:** [`009_add64.asm`](extra_tests/009_add64.asm) — `756 B` ELF32 / `330 B` `.asm` → **`16 B`** CX86. Pe fișiere individuale, `CX86 v3` bate `LZMA2` pe **100 / 100** și `Deflate-9` pe **97 / 100** programe.

---

## Utilizare

În CMD folosești direct `cx86 ...` (în PowerShell: `.\cx86 ...`, iar pe Linux/macOS: `python cli.py ...`):

```bash
# Compactare .asm -> .cx86 (scrie automat lângă sursă; alias: cx86-encode)
cx86 pack assembly_to_machine_code/86.asm

# Decodare .cx86 -> .asm și/sau ELF32 .o (alias: cx86-decode, -e/--elf)
cx86 unpack assembly_to_machine_code/86.cx86 -o 86_decoded.asm -e 86.o

# Inspecție instrucțiuni CX86 (alias: cx86-inspect)
cx86 show assembly_to_machine_code/86.cx86

# Asamblor standard x86-32 -> ELF32 .o / hex (alias: x86-encode)
cx86 asm assembly_to_machine_code/86.asm -o 86.o --hex -

# Benchmark & teste (alias: benchmark)
cx86 bench
cx86 bench extra_tests
python -m unittest discover -s tests -v
```

> **Fișiere in/out generate (90 programe):** [`outputs.zip`](outputs.zip) (`in/*.asm`, `out_x86/*.o` + `*.hex.txt`, `out_cx86/*.cx86`, `out_decoded/*.decoded.asm`).
