#!/usr/bin/env bash
# Rebuild the final report: figures from saved outputs, then the PDF.
#   ROOT=<checkout holding outputs/ and checkpoints/> ./scripts/build_report.sh
# Needs nix (for matplotlib) and pandoc + xelatex.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="${ROOT:-.}"

nix-shell -p 'python3.withPackages(p: [p.matplotlib p.numpy])' \
    --run "python scripts/make_figures.py --root '$ROOT' --out reports/figures"

hdr="$(mktemp --suffix=.tex)"
trap 'rm -f "$hdr"' EXIT
cat > "$hdr" <<'EOF'
\usepackage{caption}
\captionsetup{font=small}
\setlength{\parskip}{3pt}
\renewcommand{\topfraction}{0.9}
\renewcommand{\textfraction}{0.1}
\renewcommand{\floatpagefraction}{0.8}
EOF

cd reports/final
pandoc final_report.md -o final_report.pdf --pdf-engine=xelatex \
    -V geometry:margin=0.7in -V fontsize=10pt \
    -V mainfont="DejaVu Serif" -V monofont="DejaVu Sans Mono" -V colorlinks=true \
    -H "$hdr"
echo "wrote reports/final/final_report.pdf"
