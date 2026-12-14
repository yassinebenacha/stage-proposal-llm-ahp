# stage-proposal-llm-ahp

[![CI](https://github.com/yassinebenacha/stage-proposal-llm-ahp/actions/workflows/ci.yml/badge.svg)](https://github.com/yassinebenacha/stage-proposal-llm-ahp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Preuve de concept pour une candidature de stage : combiner LLM + AHP afin d'apporter une structure decisionnelle interpretable a des choix a haut risque.

## Quick summary (English)
- Proof-of-concept repo for a 6-month internship application
- Compares LLM-only vs LLM + AHP for interpretable, auditable decisions
- Minimal, reproducible pipeline with a local stub (no API required)

## Contexte du stage
Les LLM sont puissants mais souvent opaques, ce qui pose probleme pour les decisions a haut risque (selection, priorisation, allocation de ressources). L'objectif est de reduire cette opacite en integrant une methode de decision multicritere (AHP) qui explicite les criteres, leurs poids et la coherence globale.

## Objectifs
- Evaluer un pipeline LLM seul (extraction directe de criteres et priorites) vs un pipeline hybride LLM + AHP.
- Ameliorer l'interpretabilite et la tracabilite des decisions en rendant visibles les comparaisons par paires et la coherence.

## Methodologie
- Pipeline general :
  1) prompt structure pour extraire criteres, definitions et poids initiaux ;
  2) normalisation et verification de la qualite des sorties ;
  3) construction de matrices de comparaison par paires (echelle de Saaty) ;
  4) calcul des poids AHP et du ratio de coherence ;
  5) synthese finale et justification lisible.
- Prompts structures : format impose (JSON ou tableau) pour faciliter l'extraction.
- Extraction : criteres + poids + justifications locales.
- AHP : matrices, vecteur propre, coherence (CR) et alerte en cas d'incoherence.

## Diagramme du pipeline (Mermaid)
Le fichier source est dans `docs/diagram.mmd`.

```mermaid
flowchart LR
  A[Faits / Scenario] --> B[Prompt structure]
  B --> C[LLM]
  C --> D[Extraction JSON]
  D --> E[AHP: poids et CR]
  E --> F[Ranking]
  F --> G[Justification]
  G --> H[Rapport]
```

## Exporter le diagramme en PNG (mermaid-cli)
```bash
# Option 1: installation globale
npm install -g @mermaid-js/mermaid-cli
mmdc -i docs/diagram.mmd -o assets/diagram.png

# Option 2: sans installation globale
npx -y @mermaid-js/mermaid-cli -i docs/diagram.mmd -o assets/diagram.png
```

## Indicateurs d'evaluation
- Coherence AHP (CR) : mesure de la rationalite interne des jugements.
- Stabilite : variabilite des poids quand on re-prompt ou qu'on perturbe legerement les criteres.
- Robustesse : sensibilite du ranking aux perturbations d'entree.
- Qualite des justifications : clarte, specificite, alignement avec les criteres.

## Plan de travail (6 mois)
| Mois | Activites principales | Livrables |
|---|---|---|
| M1 | Cadrage, revue de litterature, formalisation des scenarios | Note de cadrage, bibliographie commentee |
| M2 | Conception du pipeline LLM + AHP, formats de prompts | Spec de prompts + schema pipeline |
| M3 | Prototype PoC, extraction + AHP minimal | Demo fonctionnelle + mesures CR |
| M4 | Protocoles d'evaluation, tests stabilite/robustesse | Scripts d'evaluation + premiers resultats |
| M5 | Comparaison LLM seul vs LLM + AHP | Rapport comparatif et analyses |
| M6 | Redaction finale, consolidation, presentation | Rapport final + slides |

## Comment executer la demo
```bash
python -m venv .venv
. .venv/bin/activate  # ou .venv\Scripts\Activate.ps1 sous Windows
pip install -r requirements.txt
python -m src.evaluation
```

## Lancer les tests
```bash
pip install pytest
python -m pytest
```
Les tests (`tests/`) couvrent le calcul AHP (matrices de comparaison, vecteur de priorites, ratio de coherence, score final) et la demo de bout en bout avec le `llm_stub`. La CI GitHub Actions les execute sur Python 3.10 a 3.13 a chaque push.

## Structure du repo
```text
stage-proposal-llm-ahp/
|-- assets/               # ressources visuelles
|-- .github/workflows/    # CI (tests sur Python 3.10-3.13)
|-- docs/                 # note LaTeX, schema mermaid, CV
|   |-- Yassine-Ben-Acha-2.pdf
|   |-- diagram.mmd
|   `-- proposal_note.tex
|-- notebooks/            # notebooks de demo
|-- scripts/              # scripts utilitaires
|   |-- export_pdf.sh
|   `-- merge_application_pdf.py
|-- src/                  # coeur AHP + evaluation
|   |-- ahp.py
|   |-- evaluation.py
|   |-- llm_stub.py
|   `-- utils.py
|-- tests/                # tests pytest
|-- pytest.ini
|-- requirements.txt
`-- README.md
```

## Reproductibilite
- Le `llm_stub` est deterministe pour garantir des sorties stables en demo.
- Pour un LLM externe, fixer un seed quand l'API le permet et journaliser : prompts, versions, parametres, sorties.
- Conserver des logs d'execution pour rejouer et comparer les resultats.

## Disclaimer (LLM optionnel)
- L'usage d'une API LLM est optionnel : un fallback local `llm_stub.py` permet de reproduire la demo sans dependance reseau.
- Ce depot est une preuve de concept pour candidature, pas un produit industrialise.

## Lien vers CV / LinkedIn / GitHub
- CV : [docs/Yassine-Ben-Acha-2.pdf](docs/Yassine-Ben-Acha-2.pdf)
- LinkedIn : [yassine-ben-acha-64332b248](https://www.linkedin.com/in/yassine-ben-acha-64332b248/)
- GitHub : [yassinebenacha](https://github.com/yassinebenacha)
