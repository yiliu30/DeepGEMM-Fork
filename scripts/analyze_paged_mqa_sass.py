from __future__ import annotations

import argparse
import collections
import pathlib
import re
from typing import Iterable


OPCODE_RE = re.compile(r"/\*.*?\*/\s+(?:@!?P\d+\s+)?([A-Z0-9_.]+)")
HEX_OFFSET_RE = re.compile(r"\+0x([0-9a-fA-F]+)")

DEFAULT_OPCODE_PREFIXES = (
    "STS",
    "LDS",
    "LDL",
    "STL",
    "BAR.SYNC",
    "DEPBAR",
    "SHFL",
    "ISETP",
    "SEL",
    "FSEL",
    "FSETP",
    "FADD",
    "FFMA",
    "STG",
    "LDG",
)


def parse_opcodes(lines: Iterable[str]) -> collections.Counter[str]:
    counts: collections.Counter[str] = collections.Counter()
    for line in lines:
        match = OPCODE_RE.search(line)
        if match:
            counts[match.group(1)] += 1
    return counts


def parse_shared_offsets(lines: Iterable[str]) -> collections.Counter[int]:
    counts: collections.Counter[int] = collections.Counter()
    for line in lines:
        if "STS" not in line and "LDS" not in line:
            continue
        for match in HEX_OFFSET_RE.finditer(line):
            counts[int(match.group(1), 16)] += 1
    return counts


def summarize(path: pathlib.Path, top_offsets: int, bucket_size: int) -> str:
    lines = path.read_text().splitlines()
    opcode_counts = parse_opcodes(lines)
    shared_offsets = parse_shared_offsets(lines)
    buckets: collections.Counter[int] = collections.Counter()
    for offset, count in shared_offsets.items():
        buckets[(offset // bucket_size) * bucket_size] += count

    out: list[str] = [f"{path}"]
    out.append("opcodes:")
    for prefix in DEFAULT_OPCODE_PREFIXES:
        total = sum(count for op, count in opcode_counts.items() if op.startswith(prefix))
        out.append(f"  {prefix:8s} {total}")

    out.append("top shared offsets:")
    for offset, count in shared_offsets.most_common(top_offsets):
        out.append(f"  0x{offset:05x} {count}")
    out.append(f"top shared buckets (size=0x{bucket_size:x}):")
    for bucket, count in buckets.most_common(top_offsets):
        out.append(f"  0x{bucket:05x}-0x{bucket + bucket_size - 1:05x} {count}")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("sass", nargs="+", type=pathlib.Path)
    parser.add_argument("--top-offsets", type=int, default=16)
    parser.add_argument("--bucket-size", type=lambda x: int(x, 0), default=0x100)
    args = parser.parse_args()

    for idx, path in enumerate(args.sass):
        if idx:
            print()
        print(summarize(path, args.top_offsets, args.bucket_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
