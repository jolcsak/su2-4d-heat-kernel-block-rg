# Four-Dimensional SU(2) Heat-Kernel Block-RG Contraction, Orbit-Space Bakry–Émery Curvature, Coarse-Blocking SDPI, and 4D $D_4$ Cell-Complex Extensions

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25289587.svg)](https://doi.org/10.5281/zenodo.25289587)
[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25289586.svg)](https://doi.org/10.5281/zenodo.25289586)

- **Zenodo Archival Record (`v1.0.0`):** <https://zenodo.org/records/25289587> (`10.5281/zenodo.25289587`)
- **Zenodo Concept DOI (all versions):** <https://doi.org/10.5281/zenodo.25289586>

This repository contains the complete publication package, LaTeX sources, self-contained figure datasets, and reproduction scripts for the study of four-dimensional $\mathrm{SU}(2)$ (and $\mathrm{SU}(3)$ center-locking) heat-kernel and 4D $D_4$ $\{3,3,4,3\}$ lattice gauge theory.

> **Epistemic & Numerical Scope:** Closed analytic and geometric bounds are explicitly separated from open $L \to \infty$ constructive field-theory obligations (`O1`–`O2`, intermediate $D_4$ crossover window, and the infinite-4D Tomboulis twist-shift lemma). All numerical inequality checks are evaluated in deterministic IEEE 754 `float64` arithmetic (distinct from outward-rounded interval-arithmetic proofs).

## Contents

- **Journal Manuscript (`journal_article/`):**
  - `SU2_4D_Heat_Kernel_Block_RG_Journal_EN.pdf` — 10-page two-column manuscript (`Communications in Mathematical Physics` / `Physical Review D` style).
  - `main.tex` — LaTeX source (`0` errors, `0` overfull hboxes, `0` undefined references).
  - `SU2_4D_Heat_Kernel_Block_RG_arXiv_source.tar.gz` — Self-contained arXiv upload tarball (`main.tex` + `figures/fig1..fig7.pdf`).
- **Extended Preprints (`preprint_extended/`):**
  - `SU2_4D_Heat_Kernel_Block_RG_Extended_EN.{tex,pdf}` — 14-page extended English preprint.
  - `SU2_4D_Heat_Kernel_Block_RG_Extended_HU.{tex,pdf}` — 12-page extended Hungarian preprint.
- **Publication Figures (`figures/`) & Data (`data/`, `scripts/`):**
  - `figures/fig1..fig7.{pdf,png}` — 7 multi-panel 300-dpi figures regenerated deterministically from `data/figure_datasets.json`.
  - `scripts/generate_figures.py` — Standalone Python figure generator (zero external or machine-specific paths).

## Key Results Summary

1. **Covariant 8-Staple Blocking & $222.3\times$ Polymer Threshold Reduction:** Replacing axial blocking $\mathcal{Q}_l$ with gauge-covariant $8$-corner-path blocking $\mathcal{Q}_s$ boosts the uniform chromomagnetic pure-kernel stability radius by $+65.6\%$ ($\|I - U_p\| \le 0.485960 = 14.58\times$ Lüscher $1/30$) and reduces $L=4$ Schur mixing $\eta_{\mathrm{OR}}^2$ by $5.04\times$. Combined with a $4$-clique Fernández–Procacci cluster criterion, the rigorous UV polymer convergence threshold drops $222.3\times$ ($\beta_{\mathrm{KP}} = 5192.98 \to \beta_{\mathrm{FP}}^{\mathrm{marg}} = 23.361$), localizing the open hypercubic crossover core to **$22$ $b=2$ RG steps on $\beta \in (2.3, 8.0)$** above the temporal-gauge HK Log-Sobolev Inequality (LSI) basin ($\beta \le 0.397495$).
2. **Orbit-Space Quotient Ricci Theorem & Cut-Locus No-Go:** Averaging over equivalent tree-gauge roots gives $\mathrm{Ric}_{\mathrm{BE}}^{\mathcal{A}/\mathcal{G}_*} \ge 2 + \frac{1}{4}(1 - L^{-4}) \to 2.25$ ($\beta_{\mathrm{BE}}^{\mathcal{A}/\mathcal{G}_*} = 0.391292$, vs.\ $0$ for $\mathrm{U}(1)$), while the antipodal cut-locus Hessian $S_{\mathrm{HK}}''(\pi) \sim -\frac{\pi^2}{3}\beta^2$ breaks single-scale Bakry–Émery positivity for all $\beta \ge 0.50$.
3. **Four-Plaquette Convolution Erasure & Coarse-Blocking SDPI:** Under blocking concatenation, $K_{\mathrm{HK}}(\beta)^{*4} = K_{\mathrm{HK}}(\beta/4)$ yields $16^k\times$ cut-locus attenuation ($k_* \le 2$ steps at $\beta=8.0$), matching exact radial $S^3$ Sturm–Liouville spectral gaps ($\ge 3.000$ aligned, $\ge 2.045$ antipodal) and $L=6 \to 3$ finite-volume $\mathrm{SU}(2)$ variance erasure ($95.7\%\text{--}98.6\%$) versus $\mathrm{U}(1)$ massless-photon SDPI breakdown.
4. **Minimax Schur Weight $w_*$, $L$-Uniform UV-Shell Gap & Octahedral No-Go:** Tuning the $6$-staple coarse Jacobian to $w_* = (8\sqrt{2}-11)/2 \approx 0.15685425$ locks $\sup_K C_\perp^{\mathrm{Schur}}(w_*) = 4.0$ ($7.70\times 10^{10}$ tighter than $w=0.25$ over 22 steps) with an $L$-uniform UV-shell gap $\ge 1.5903$, whereas an octahedral monopole-junction staple counterexample collapses the pointwise conditional gap as $\sim e^{-1.136\beta}$.
5. **4D Hurwitz $D_4$ $\{3,3,4,3\}$ Extension:** Combines $143.4\times$ sharper twisted Casimir convergence and $L=4$ $\mathbb{Z}_2/\mathbb{Z}_3$ center locking, bilinear Bellman–Steklov and six-block $B_9^{(6)}$ infinite-4D uniqueness extending past $\beta_{D_4}=0.40$ to $0.413685$ ($m_{\mathrm{ax}} \ge 3.554\times 10^{-6}$), $16$-cell equatorial bypass melting, $L=4 \to 6$ volume scaling ($m_{01}=2.20 \pm 0.23$), exact $b=2$ Hölder free-energy brackets ($f_\infty^{D_4}(8.00) \in [5.742649, 6.777133]$), sharp $L=8$ Bloch UV and $12.493\times$ Abelian-smearing no-go walls, iterated $b=2$ Peierls decay, and $(127,4,1405)$ discrete Hodge–Osterwalder–Schrader equivalence.

## Independent Reproduction

```bash
# Regenerate all 7 publication figures (PDF + PNG) from the local dataset
python3 -W error -B scripts/generate_figures.py

# Compile the journal article
cd journal_article && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

# Compile the extended preprints (EN & HU)
cd ../preprint_extended
pdflatex -interaction=nonstopmode SU2_4D_Heat_Kernel_Block_RG_Extended_EN.tex && pdflatex -interaction=nonstopmode SU2_4D_Heat_Kernel_Block_RG_Extended_EN.tex && pdflatex -interaction=nonstopmode SU2_4D_Heat_Kernel_Block_RG_Extended_EN.tex
pdflatex -interaction=nonstopmode SU2_4D_Heat_Kernel_Block_RG_Extended_HU.tex && pdflatex -interaction=nonstopmode SU2_4D_Heat_Kernel_Block_RG_Extended_HU.tex && pdflatex -interaction=nonstopmode SU2_4D_Heat_Kernel_Block_RG_Extended_HU.tex
```

## Citation

```bibtex
@article{Olcsak2026_SU2_4D_HK_BlockRG,
  author       = {Olcsák, József},
  title        = {Orbit-Space Bakry--Émery Curvature, Optimal Schur Block-RG Contraction, Cut-Locus Convolution Erasure, and Non-Perturbative No-Go Obstructions in Four-Dimensional SU(2) Heat-Kernel Lattice Gauge Theory},
  year         = {2026},
  version      = {1.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25289587},
  url          = {https://doi.org/10.5281/zenodo.25289587}
}
```

## License

- Manuscripts, figures, and datasets: **CC BY 4.0**
- Scripts: **MIT License** (see `LICENSE`)
