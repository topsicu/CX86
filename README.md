<div align="center">

# CX86

**Asamblor x86-32 (AT&T) & format binar compact de cod mașină**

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

Măsurat pe toate cele **90 de programe** din [`assembly_to_machine_code/`](assembly_to_machine_code) (`2.310` instrucțiuni IA-32, incluzând toate string-urile, vectorii, simbolurile și relocările). Fiecare fișier trece verificarea **round-trip exact** (`orig.asm → .cx86 → decoded.asm → x86`).

| Metrică | `.asm` *(original)* | `LZMA2` *(pe x86)* | `Deflate-9` *(pe x86)* | `CX86 v2` | **`CX86 v3`** |
|---|---:|---:|---:|---:|---:|
| **Total (90 fișiere)** | `54.018 B` | `8.172 B` | `7.547 B` | `4.330 B` | **`4.294 B`** |
| **Medie / fișier** | `600,2 B` | `90,8 B` | `83,9 B` | `48,1 B` | **`47,7 B`** |
| **Compactare vs `.asm`** | `1,0×` | `6,6×` | `7,2×` | `12,5×` | **`12,6×`** |
| **Biți / instrucțiune x86** | `187,1` | `28,3` | `26,1` | `15,00` | **`14,87`** |
| **`CX86 v3` față de format** | `12,6× mai mic` | `1,9× mai mic` | `1,8× mai mic` | `-36 B` | **`—`** |

> **Referințe x86 standard:** `ELF32 (.o)` = `77.676 B` (**18,1×** mai mare decât `CX86 v3`) · secțiuni x86 raw = `9.429 B` (**2,2×** mai mare).  
> **Record individual:** [`6.asm`](assembly_to_machine_code/6.asm) — `608 B` ELF32 / `156 B` `.asm` → **`8 B`** CX86. Pe fișiere individuale, `CX86` bate `LZMA2` și `Deflate-9` pe **90 / 90** programe.

---

## Utilizare

```bash
# 1. Assembly AT&T -> ELF32 (.o), listing hex și binar raw .text
python cli.py x86-encode assembly_to_machine_code/86.asm -o 86.o --hex - --raw-text 86.bin

# 2. Compactare .asm -> .cx86
python cli.py cx86-encode assembly_to_machine_code/86.asm -o 86.cx86

# 3. Inspecție instrucțiuni CX86
python cli.py cx86-inspect 86.cx86

# 4. Decodare .cx86 -> .asm și/sau direct ELF32 (.o)
python cli.py cx86-decode 86.cx86 -o 86_decoded.asm --to-elf 86_decoded.o

# 5. Benchmark complet & teste
python cli.py benchmark assembly_to_machine_code
python -m unittest discover -s tests -v
```
