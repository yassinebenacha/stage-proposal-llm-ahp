#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DOCS_DIR="$ROOT_DIR/docs"
TEX_FILE="$DOCS_DIR/proposal_note.tex"
PDF_FILE="$DOCS_DIR/proposal_note.pdf"
DIAGRAM_SRC="$DOCS_DIR/diagram.mmd"
DIAGRAM_PNG="$DOCS_DIR/diagram.png"

log() {
  printf "[export_pdf] %s\n" "$1"
}

if [[ ! -f "$TEX_FILE" ]]; then
  log "Erreur: fichier LaTeX introuvable: $TEX_FILE"
  exit 1
fi

if ! command -v pdflatex >/dev/null 2>&1; then
  log "Erreur: pdflatex n'est pas installe ou introuvable dans le PATH."
  exit 1
fi

if [[ -f "$DIAGRAM_SRC" ]]; then
  if command -v mmdc >/dev/null 2>&1; then
    log "Generation du diagramme PNG via mermaid-cli..."
    mmdc -i "$DIAGRAM_SRC" -o "$DIAGRAM_PNG"
  else
    log "mermaid-cli (mmdc) non installe. Diagramme PNG non genere."
  fi
else
  log "diagram.mmd introuvable, generation PNG ignoree."
fi

log "Compilation LaTeX (2 passes)..."
cd "$DOCS_DIR"
pdflatex -interaction=nonstopmode proposal_note.tex >/dev/null
pdflatex -interaction=nonstopmode proposal_note.tex >/dev/null

if [[ ! -f "$PDF_FILE" ]]; then
  log "Erreur: PDF non genere."
  exit 1
fi

cp -f "$PDF_FILE" "$DOCS_DIR/proposal_note.pdf"
log "PDF genere: $PDF_FILE"
