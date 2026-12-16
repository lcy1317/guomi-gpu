#!/usr/bin/env python3
"""Convert a compiled .fatbin / .cubin / .kfatbin binary into a C byte array for libguomi_gpu."""
import sys
from pathlib import Path

def main():
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <input.fatbin> <output.c> <symbol_prefix>", file=sys.stderr)
        sys.exit(2)
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    sym = sys.argv[3]
    data = in_path.read_bytes()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("/* Auto-generated embedded KUDA module binary. Do not edit. */\n")
        f.write("#include <stddef.h>\n\n")
        f.write(f"const unsigned char {sym}_data[] = {{\n")
        for i in range(0, len(data), 16):
            chunk = data[i:i+16]
            f.write("  " + ",".join(f"0x{b:02x}" for b in chunk) + ",\n")
        if len(data) == 0:
            f.write("  0x00\n")
        f.write("};\n")
        f.write(f"const size_t {sym}_size = {len(data)}u;\n")

if __name__ == "__main__":
    main()
