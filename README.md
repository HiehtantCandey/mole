# Mole

A local CPU (`mole.exe`) and CUDA GPU (`mole_gpu.exe`) hash search and benchmarking tool supporting **MD5**, **SHA-1**, and **SHA-256** across configurable numeric, alphanumeric, hybrid, and mask patterns.

## Features

- **Algorithms:** `md5` (32 hex chars), `sha1` (40 hex chars), and `sha256` (64 hex chars), auto-detected from digest length or set explicitly with `--algo`.
- **Pattern modes:**
  - **Numeric range:** `-p sameer1-31`, `-p sameer1-sameer31`, or zero-padded `-p user_01-09`
  - **Alphanumeric length + charset:** `[-p prefix] --len <N|min-max> [--charset <spec>]`
  - **Hybrid alphabet + number:** `[-p prefix] --alpha <A-Z|AAA-ZZZ> [--alpha-len <N|min-max>] --num <1-100>`
  - **Mask patterns:** `--mask <pattern> [--charset <spec>]`
  - **Interactive mode:** Run `mole_gpu.exe` or `mole.exe` with no arguments (or `-i` / `--interactive`)
- **GPU execution & CUDA event timing:** `mole_gpu.exe` auto-detects CUDA device `0` at startup, executes 1- and 2-block device hashers (up to 84-byte candidates), and measures synchronized kernel throughput via `cudaEventRecord` / `cudaEventElapsedTime` alongside wall-clock time.
- **Live progress & ETA:** Pass `--live` to see candidates tested, completion percentage, elapsed time, estimated time remaining (ETA), and throughput (`MH/s`).

---

## Project Files

| File | Description |
| :--- | :--- |
| `mole.cpp` | CPU CLI & pattern search |
| `hashes.h`, `hashes.cpp` | CPU MD5 and SHA-1 implementations |
| `sha256.h`, `sha256.cpp` | CPU SHA-256 implementation |
| `mole_gpu.cu` | CUDA GPU kernels (`MD5`, `SHA-1`, `SHA-256`) & CLI |
| `build_gpu.bat` | Builds `mole_gpu.exe` with CUDA + VS 2022 BuildTools (`-arch=native`) |
| `verify_and_bench.py` | Independent `hashlib` verification & CPU vs GPU benchmark suite |

---

## Building

### GPU (`mole_gpu.exe`)

Run the included batch script (configured for CUDA `v13.2`, VS 2022 BuildTools `14.44.35207`, and Windows SDK `10.0.26100.0`):

```bat
build_gpu.bat
```

### CPU (`mole.exe`)

With MSYS2 UCRT64 `g++` ahead of any conflicting DLL directories in `PATH`:

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
g++ -std=c++17 -O2 -Wall -Wextra -Wconversion -Werror -static mole.cpp hashes.cpp sha256.cpp -o mole.exe
```

---

## Usage

Replace `<hash>` with a real 32-, 40-, or 64-character hex string (do **not** type literal `<` or `>` in `cmd`, as `<` is interpreted as file input redirection).

### 1. Numeric Range
```bat
mole_gpu.exe -p sameer1-31 --hash <hash> --live
mole_gpu.exe -p user_01-09 --hash <hash> --live
```

### 2. Prefix + Alphanumeric Length & Charset
```bat
:: Default charset: a-z0-9 (36 chars)
mole_gpu.exe -p sameer --len 1-4 --hash <hash> --live

:: Upper + lower + digits (62 chars), no prefix
mole_gpu.exe --len 4 --charset A-Za-z0-9 --hash <hash> --live
```

Charset presets: `a-z0-9` / `alnum` (default), `a-z` / `lower`, `A-Z` / `upper`, `0-9` / `digits`, `A-Za-z` / `alpha`, `A-Za-z0-9` / `alnum62`, or custom specs like `A-F` or `a-z0-9_!`.

### 3. Hybrid Alphabet + Number
```bat
:: Explicit range AAA..ZZZ combined with 1..100 (tests AAA1..ZZZ100)
mole_gpu.exe --alpha AAA-ZZZ --num 1-100 --hash <hash> --live

:: Prefix + 4 lowercase letters + numbers 1..100
mole_gpu.exe -p Prath --alpha a-z --alpha-len 4 --num 1-100 --hash <hash> --live
```

### 4. Mask Mode
Mask placeholders:
- `?l` — lowercase `a-z`
- `?u` — uppercase `A-Z`
- `?d` — digits `0-9`
- `?a` — `a-z0-9`
- `?A` — `A-Za-z0-9`
- `?s` — symbols `!@#$%^&*_-+=.?`
- `?c` — custom charset from `--charset`
- `??` — literal `?`

```bat
mole_gpu.exe --mask "?u?u?u?d?d" --hash <hash> --live
mole_gpu.exe --mask "?c?d_?d" --charset A-F --hash <hash> --live
```

### 5. Interactive Mode
```bat
mole_gpu.exe
```

### Common Options
- `--algo md5|sha1|sha256` — Explicitly select hash algorithm (optional; auto-detected from hash length if omitted)
- `-u <user>` — Optional label shown in `--live` output
- `--batch <N>` — GPU candidates per kernel launch (default `16777216`, clamped to `cudaDevAttrMaxGridDimX * 256`)
- `--live` — Show device/range banner and periodic progress + ETA
- `-h`, `--help` — Print CLI usage

---

## Generating Test Hashes

Avoid `echo text | ...` because `echo` appends a trailing newline (`\r\n`). Use Python or PowerShell directly:

**Command Prompt (`cmd`):**
```bat
for /f %H in ('python -c "import hashlib; print(hashlib.sha256(b'AXS13').hexdigest())"') do mole_gpu.exe --mask "?u?u?u?d?d" --hash %H --live
```

**PowerShell:**
```powershell
$h = ([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes("AXS13")))).Replace("-","").ToLower()
.\mole_gpu.exe --mask "?u?u?u?d?d" --hash $h --live
```

---

## Verification & Benchmarks

Run the verification and benchmark suite (verifies all recovered candidates independently with Python's `hashlib`):

```bat
python verify_and_bench.py
```

Observed results on **NVIDIA GeForce RTX 3060 Laptop GPU** (`AAA1..ZZZ100`, `1,757,600` candidates):

| Algorithm | CPU Time (`mole.exe`) | CPU MH/s | GPU Wall (`mole_gpu.exe`) | GPU Kernel (CUDA Events) | GPU Kernel MH/s | Kernel Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MD5** | 1.3081s | 1.34 | 0.0010s | 0.0008s | 2261.40 | 1687.6x |
| **SHA-1** | 1.1987s | 1.47 | 0.0034s | 0.0030s | 579.87 | 394.5x |
| **SHA-256** | 1.1831s | 1.49 | 0.0025s | 0.0023s | 778.06 | 522.2x |

Sustained 50,000,000-candidate GPU kernel throughput (`bench1-50000000`):
- **MD5:** `1755.76 MH/s` kernel (`0.0285s`)
- **SHA-1:** `495.56 MH/s` kernel (`0.1009s`)
- **SHA-256:** `720.80 MH/s` kernel (`0.0694s`)
