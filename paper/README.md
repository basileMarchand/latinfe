# LATIN manuscript

`LATIN_manuscript.tex` is the manuscript by Basile Marchand. The bibliography,
included tables, algorithm listings, and vector figures are versioned here. The
figures are the ones used for the final PDF; compiling does not rerun numerical
experiments or regenerate the plots.

On Debian or Ubuntu, install `latexmk`, `texlive-latex-extra`,
`texlive-fonts-recommended`, `lmodern`, and `poppler-utils`. From the repository
root, run:

```bash
bash paper/build.sh
```

The output is `paper/build/LATIN_manuscript.pdf`.

The [Build manuscript PDF](https://github.com/basileMarchand/latinfe/actions/workflows/build-paper.yml)
workflow builds the paper on relevant pushes and pull requests, or on demand.
Download `latin-manuscript-pdf` from the **Artifacts** section of a successful run.
The artifact is retained for 30 days. This is separate from M0 cross-validation.
