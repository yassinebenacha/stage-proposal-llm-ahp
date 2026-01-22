#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DOCS_DIR="$ROOT_DIR/docs"

cd "$DOCS_DIR"

pdflatex -interaction=nonstopmode proposal_note.tex >/dev/null
pdflatex -interaction=nonstopmode proposal_note.tex >/dev/null

echo "PDF generated: $DOCS_DIR/proposal_note.pdf"
