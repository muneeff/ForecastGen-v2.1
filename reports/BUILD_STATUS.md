# LaTeX build status — clean release

**Status: Local PDF compilation completed; final log and visual QA remain pending.**

The single canonical source is `manuscript/main.tex`, with `manuscript/references.bib` and seven figures under `manuscript/figures/`. The available Wiley template files (`USG.cls`, `NJDapacite.sty`, `WileyNJD-APA.bst`) are included locally for continuity but excluded from Git commits by `.gitignore`.

The original local project supplied `LETTERSP.STY`, `images/openaccess`, and `Wiley_logo.eps`; the reorganization script copies the missing local build dependencies into `manuscript/` and excludes those local Wiley assets from Git. A subsequent local pdflatex run completed successfully and generated a 32-page PDF; BibTeX also completed successfully using references.bib. The generated PDF contains a visible reference list on pages 30?32. This confirms local compilation, not final submission readiness: the final main.log must still be checked for unresolved citations and references, and the complete PDF requires visual review. The PDF, TeX source, bibliography, and Wiley template assets are intentionally excluded from the public Git release. Failed build logs and temporary build files are not included in the clean release.
