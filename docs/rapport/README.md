# Rapport technique (LaTeX)

Fichier principal : `rapport.tex` (classe `report`, pdfLaTeX, français).

## À personnaliser avant compilation
- Ligne `\newcommand{\encadrant}{Pr.~[Nom de l'encadrant(e)]}` : nom de l'encadrant(e).
- Optionnel : déposer `logo_emsi.png` dans ce dossier ; il apparaît automatiquement sur la page de garde.

## Compilation
```bash
latexmk -pdf rapport.tex
# ou deux passes :
pdflatex rapport.tex && pdflatex rapport.tex
```
Overleaf : importer `rapport.tex` (compilateur pdfLaTeX). Pour les matrices de confusion,
créer `outputs/figures/` à côté et y copier `cm_*.png`, ou modifier `\figdir` dans le préambule.

Paquets requis (inclus dans TeX Live / MiKTeX complets) : babel-french, tikz, pgfplots,
tcolorbox, listings, booktabs, tabularx, multirow, titlesec, fancyhdr, csquotes, microtype.

Les matrices de confusion sont lues dans `../../outputs/figures/` (produites par
`python run_demo.py`). Si elles manquent, un cadre de remplacement s'affiche et la compilation continue.
