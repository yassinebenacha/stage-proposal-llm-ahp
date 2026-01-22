"""
Merge multiple PDFs into one.
Usage: python scripts/merge_application_pdf.py out.pdf in1.pdf in2.pdf ...
"""
from __future__ import annotations

import sys
from pypdf import PdfMerger


def main() -> int:
    if len(sys.argv) < 4:
        print("Usage: python scripts/merge_application_pdf.py out.pdf in1.pdf in2.pdf ...")
        return 1

    out_path = sys.argv[1]
    inputs = sys.argv[2:]

    merger = PdfMerger()
    for path in inputs:
        merger.append(path)
    merger.write(out_path)
    merger.close()

    print(f"Merged {len(inputs)} files into {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
