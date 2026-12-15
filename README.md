# x86-32 AT&T Standard Machine Code Coder & CX86 Compact Machine Code Suite

Implementare 100% dinamică în **Python 3.12 pur** (fără dependențe externe și fără nicio bibliotecă de generare/interpretare Assembly) pentru:
1. **Partea 1 (`x86-encode`)**: Coder Assembly x86 pe 32 de biți (sintaxă AT&T / GNU `as`) -> cod mașină standard IA-32 (fișier obiect relocabil **ELF32 `.o`**, listing hex stil `objdump -d -r` și binar raw `.text`).
2. **Partea 2 (`cx86-encode` / `cx86-decode` / `cx86-inspect`)**: Coder și Decoder pentru arhitectura compactă **`CX86`** (*Compact-x86 Bitstream ISA*), optimizată pentru eficiență maximă de stocare și acoperire completă a arhitecturii IA-32.

---

## Utilizare Rapidă (CLI)

### 1. Partea 1: Codificare Assembly AT&T -> Cod Mașină x86-32 Standard
```powershell
# Afișare listing hex adnotat (pentru verificare cu objdump / asamblor de referință)
python cli.py x86-encode assembly_to_machine_code/105.asm --hex -

# Generare fișier obiect ELF32 relocabil (.o) + octeți raw (.bin) + listing (.lst)
python cli.py x86-encode assembly_to_machine_code/105.asm -o 105.o --raw-text 105.bin --hex 105.lst
```

### 2. Partea 2: Codificare & Decodificare în Noul Cod Mașină Compact (`CX86`)
```powershell
# Codificare .asm -> .cx86 (mod compact implicit)
python cli.py cx86-encode assembly_to_machine_code/105.asm -o 105.cx86

# Opțional: păstrarea și a numelor etichetelor strict locale (pentru depanare GDB)
python cli.py cx86-encode assembly_to_machine_code/105.asm -o 105_named.cx86 --preserve-local-names

# Inspecție / Disassembly al instrucțiunilor CX86
python cli.py cx86-inspect 105.cx86

# Decodificare .cx86 -> Assembly AT&T (.asm) și/sau direct ELF32 (.o)
python cli.py cx86-decode 105.cx86 -o 105_decoded.asm --to-elf 105_decoded.o
```

### 3. Benchmark & Verificare Automată Round-Trip
```powershell
# Rulează verificarea completă pe toate programele dintr-un director
python cli.py benchmark assembly_to_machine_code

# Rulează suita completă de teste unitare, corpus (90 fișiere) și programe dinamice nevăzute
python -m unittest discover -s tests -v
```

---

## Rezultate de Compactitate (`CX86-Ultra`) pe Suita `assembly_to_machine_code` (90 Programe)

| Reprezentare | Dimensiune Totală (90 fișiere) | Raport față de `CX86-Ultra` |
|---|---:|---:|
| Fișiere obiect standard **ELF32 (`.o`)** | `70.240` octeți | **CX86-Ultra este de 16,13x mai mic (`6,20%`)** |
| Sursă Assembly **AT&T (`.asm`)** | `54.018` octeți | **CX86-Ultra este de 12,41x mai mic (`8,06%`)** |
| `lzma -9e` pe `.asm` (per fișier) | `29.532` octeți | **CX86-Ultra este de 6,78x mai mic** |
| `zlib -9` pe `.asm` (per fișier) | `23.237` octeți | **CX86-Ultra este de 5,34x mai mic** |
| Secțiuni x86 raw **(`.text + .data + .rodata`)** *(fără relocări/simboluri)* | `9.429` octeți | **CX86-Ultra este de 2,17x mai mic (`46,18%`)** *(incluzând simboluri & relocări!)* |
| Doar instrucțiuni x86 raw **(`.text`)** *(fără date/string-uri/simboluri)* | `7.270` octeți | **CX86-Ultra complet (cod+date+simboluri) = `59,89%` din `.text`-ul gol** |
| **Noul Cod Mașină `CX86-Ultra` (`--raw-bits`, fără codare aritmetică)** | `5.187` octeți | `55,01%` din secțiunile x86 |
| **Noul Cod Mașină `CX86-Ultra` (Final Compact)** | **`4.354` octeți** | **`15,08 biți` / instrucțiune IA-32 (cu tot cu date și simboluri)** |
