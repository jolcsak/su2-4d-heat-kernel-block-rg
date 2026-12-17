# Companion Computational Study: 4D Hurwitz $D_4$ $\{3,3,4,3\}$ Cell Complex

Following independent referee feedback on `v1.0.0`, the computational 4D Hurwitz $D_4$ $\{3,3,4,3\}$ extension—previously packed into the 10-page $\mathbb{Z}^4$ manuscript—has been separated from `journal_article/` so that `journal_article/main.tex` is a self-contained, single-focus analytical paper on hypercubic $(\mathbb{Z}/L\mathbb{Z})^4$ $\mathrm{SU}(2)$ heat-kernel lattice gauge theory.

## Status of Files Retained Here
- **Archival extended preprints (`../preprint_extended/`):** Retained verbatim from `v1.0.0` (with companion figures `../figures/fig5..fig7.{pdf,png}` and plot data in `../data/figure_datasets.json`) for provenance matching Zenodo `v1.0.0` (`10.5281/zenodo.25289587`).
- **Epistemic distinction:** The $D_4$ finite-volume Monte Carlo diagnostics ($L=4\to 6$ volume scaling, equatorial relief-valve curves) and deterministic IEEE-754 `float64` contractivity checks (`Bellman–Steklov`, $B_9^{(6)}$, $b=2$ Hölder brackets, Chernoff–Legendre and iterated Peierls rates) constitute computational evidence (`float64` numerical evaluation, not interval-arithmetic computer-assisted proofs).
- **Standalone verification:** Dedicated first-principles `D_4` computational verification scripts will be released alongside the separate $D_4$ companion paper; in this repository, `make verify` reproduces the complete $\mathbb{Z}^4$ analytical and numerical claims of `journal_article/main.tex` from scratch.
