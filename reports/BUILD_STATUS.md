# Local LaTeX Build Status and Public Release Note

**Status: Local PDF compilation completed; final log review and visual quality assurance remain pending.**

This document describes the author's local manuscript workspace. It does not indicate that the manuscript source files are included in the public GitHub release.

The canonical manuscript source retained in the local workspace is `manuscript/main.tex`, together with `manuscript/references.bib` and the seven manuscript figures under `manuscript/figures/`. In the public repository, the TeX source, bibliography, and generated PDF are intentionally excluded. The seven figure files are currently retained separately under `manuscript/figures/`.

The Wiley template support files used for local compilation include `USG.cls`, `NJDapacite.sty`, and `WileyNJD-APA.bst`. These files are kept in the author's local working copy and excluded from Git commits through `.gitignore`.

The original local project also supplied `LETTERSP.STY`, `images/openaccess`, and `Wiley_logo.eps`. The reorganization process copies the required local build dependencies into the manuscript workspace while excluding Wiley-specific support assets from the public Git release.

A subsequent local `pdflatex` run completed successfully and generated a 32-page PDF. BibTeX also completed successfully using `references.bib`. The generated PDF contains a visible reference list on pages 30–32.

Successful local compilation does not establish final submission readiness. The final `main.log` still needs to be checked for unresolved citations and references, and the complete PDF requires visual review.

The generated PDF, TeX source, bibliography, and Wiley template support assets are intentionally excluded from the public Git release. The seven study-figure image files are retained separately as noted above. Failed build logs and temporary build files are not included in the clean release.
