#!/bin/sh
# Builds AttritionIQ_paper_latex.pdf using an IEEE-like preamble (use main.tex with IEEEtran.cls for submission).
python3 - <<'PY'
s = open("main.tex").read()
pre = open("ieee_preview_preamble.tex").read()
s = s.replace("\\documentclass[conference]{IEEEtran}\n", pre)
s = s.replace("\\usepackage{cite}\n", "")  # keep numbering simple in the preview
open("_preview.tex", "w").write(s)
PY
latexmk -pdf -interaction=nonstopmode -halt-on-error _preview.tex >/dev/null 2>&1 && cp _preview.pdf AttritionIQ_paper_latex.pdf && echo built
rm -f _preview.aux _preview.log _preview.fls _preview.fdb_latexmk _preview.out _preview.tex _preview.pdf
