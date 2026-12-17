# Orbit-Space Bakry–Émery Curvature, Minimax Schur Block-RG Contraction, and Cut-Locus No-Go Obstructions in Four-Dimensional SU(2) Heat-Kernel Lattice Gauge Theory

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25324602.svg)](https://doi.org/10.5281/zenodo.25324602)
[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25289586.svg)](https://doi.org/10.5281/zenodo.25289586)

- **Zenodo Concept DOI (always resolves to latest):** <https://doi.org/10.5281/zenodo.25289586>
- **Zenodo `v2.0.0` Archival Record:** <https://zenodo.org/records/25324602> (`10.5281/zenodo.25324602`)
- **Superseded `v1.0.0` Record:** <https://zenodo.org/records/25289587> (`10.5281/zenodo.25289587`)

This repository contains the `v2.0.0` standalone analytical manuscript (`journal_article/`), from-scratch symbolic/numerical verification suite (`scripts/verify_*.py`), publication figures (`figures/fig1..fig4.{pdf,png}`), and reproducible build configuration for four-dimensional $\mathrm{SU}(2)$ heat-kernel (HK) lattice gauge theory on periodic hypercubic tori $(\mathbb{Z}/L\mathbb{Z})^4$.

> **Epistemic Scope (`v2.0.0`):** Analytic theorems (with complete proofs in Appendices A–B of `journal_article/main.tex`) are strictly separated from uniform-background linear stability bounds, numerical Brillouin-zone/finite-volume diagnostics, and open infinite-volume obligations `(O1)`–`(O2)` on the intermediate crossover corridor $\beta \in (2.3, 8.0)$. Every theorem, closed-form formula, spectral bound, and counterexample in the main paper is reproduced from scratch by running `make verify` (zero precomputed JSON lookups). The 4D Hurwitz $D_4$ $\{3,3,4,3\}$ computational extension has been separated into `d4_companion/`, and the superseded `v1.0.0` extended preprints (`preprint_extended/SUPERSEDED.md`) were removed from the active branch (archived at Zenodo `v1.0.0`).

## Quick Verification (Runs in ~5 Seconds)

```bash
pip install -r requirements.txt
make verify
```

`make verify` executes four standalone `python3 -W error -B` scripts from scratch:

1. [`scripts/verify_orbit_space_ricci_and_cut_locus.py`](scripts/verify_orbit_space_ricci_and_cut_locus.py) — SymPy proofs of $D_U^T D_U + C_U^T C_U = 4d I$ and $d$-dimensional root averaging, full finite-difference geodesic Hessian cross-checks ($d=2$ plaquette $S^3_{r=1/2}$ $\mathrm{Ric}_{\mathrm{BE}}=8.0$; random $d=3$ cube error $3.39\times 10^{-9}$), exact periodic-torus spectra ($d=2,3,4$), full $12\times 12$ plaquette Hessian verification at $\beta=0.391292$, periodic/temporal Bakry–Émery LSI thresholds, and exact antipodal cut-locus crossings ($0.3913$, $0.5723$, $1.0715$).
2. [`scripts/verify_schur_minimax_and_octahedral_nogo.py`](scripts/verify_schur_minimax_and_octahedral_nogo.py) — Analytic SymPy Nyquist Schur formula $C_{\mathrm{Nyq}}(w) = (1+6w)^2/[2(1-2w)^2]$ and maximal-gap minimax weight $w_* = (8\sqrt{2}-11)/2 \approx 0.15685425$ (largest $w$ keeping $C_{\mathrm{Nyq}}(w)\le 4.0$, vs.\ $12.5$ at $w=0.25$), numerical $L=4$ real-space vs.\ Bloch equivalence ($<10^{-12}$), $5^4$ Brillouin-zone supremum check, $L=8\dots 128$ UV-shell gaps ($\ge 1.590284$), and octahedral frustrated-staple Rayleigh–Ritz upper bounds ($\lambda_1^{\mathrm{oct}} \le 1.2611\dots 2.29\times 10^{-4}$).
3. [`scripts/verify_s3_sturm_liouville_and_2loop_scaling.py`](scripts/verify_s3_sturm_liouville_and_2loop_scaling.py) — Self-adjoint $S^3$ Sturm–Liouville solver reproducing Haar eigenvalues ($0, 3, 8$), tabulating both radial ($\ell=0$) and angular ($\ell=1$) modes ($\lambda_{\mathrm{gap}} = \min(\lambda_{1,\ell=0}, \lambda_{0,\ell=1}) = 3.7534\dots 47.3383$ aligned; $\ge 2.0450$ antipodal), 2-loop RG running ($\xi(8.0)/\xi(2.3) = 2.777\times 10^6$, $21.41$ $b=2$ steps), and contrasting the 2D planar $K_{\mathrm{HK}}^{*4}$ semigroup identity with 4D RG flow.
4. [`scripts/verify_covariant_blocking_and_cluster_bounds.py`](scripts/verify_covariant_blocking_and_cluster_bounds.py) — Programmatic 4D $L=4$ plaquette adjacency graph ($\Delta=20$, $N[p] \to \{p\} \sqcup 4K_5$), SymPy 4-clique Fernández–Procacci animal polynomial $\Xi_{N[p]}(T) = 1 + 21T + 150T^2 + 500T^3 + 625T^4$, side-by-side monomer (KP $0.017518$, Dobrushin $0.017947$, Shearer $0.018868$) vs.\ connected-animal thresholds ($0.00913119 \to 0.01002673$), uniform Abelianized chromomagnetic pure-kernel stability radii ($\mathcal{Q}_l$ $0.293461$ vs.\ $\mathcal{Q}_s$ $0.485960$), and $L=4$ flat Schur mixing $\eta_{\mathrm{OR}}$ ($6.9146 \to 3.0810$).

## Contents

- **Main Analytical Manuscript (`journal_article/`):**
  - `SU2_4D_Heat_Kernel_Block_RG_Journal_EN.pdf` — Self-contained two-column $\mathbb{Z}^4$ manuscript with full proofs in Appendices A & B (`0` errors, `0` overfull hboxes, `0` undefined references).
  - `main.tex` — LaTeX source.
  - `SU2_4D_Heat_Kernel_Block_RG_arXiv_source.tar.gz` — Self-contained LaTeX tarball (`main.tex` + `figures/fig1..fig4.pdf`).
- **Companion Computational Archive (`d4_companion/`, `preprint_extended/`):**
  - See [`d4_companion/README.md`](d4_companion/README.md) for the separated 4D Hurwitz $D_4$ $\{3,3,4,3\}$ study and [`preprint_extended/SUPERSEDED.md`](preprint_extended/SUPERSEDED.md) for the superseded `v1.0.0` extended preprints (figures `fig5..fig7` remain archival only).
- **Figures & Build:** `figures/fig1..fig4.{pdf,png}`, `scripts/generate_figures.py`, `data/figure_datasets.json`, `Makefile`, `requirements.txt`, `CITATION.cff`.

## Main Results Summary (`v2.0.0`)

1. **Orbit-Space Bakry–Émery Ricci & $\Gamma_2$ Bounds and Single-Scale Cut-Locus No-Go (Theorem 1, Proposition 1):** On periodic tori $\Lambda_L = (\mathbb{Z}/L\mathbb{Z})^d$, any fixed based maximal-tree root obeys $\mathrm{Ric}_{\mathrm{BE}}^{\mathcal{A}/\mathcal{G}_*} \ge 2 + \frac{1}{2d}$ ($2.125$ in $d=4$), and averaging the Bochner–$\Gamma_2$ inequality over all $L^d$ root sites yields $\Gamma_2^{\mathcal{A}}(F, F) \ge [2 + \frac{1}{d}(1 - L^{-d})]\Gamma^{\mathcal{A}}(F, F)$ ($\to 2.25$ in $d=4$, vs.\ $0$ for $\mathrm{U}(1)$) on $\mathcal{G}_{\mathrm{full}}$-invariant smooth observables, lifting the periodic-torus HK LSI ceiling to $\beta_{\mathrm{BE}}^{\mathcal{A}/\mathcal{G}_*} \to 0.391292$ ($0.390633$ at $L=2$, $0.391251$ at $L=4$). Conversely, $S_{\mathrm{HK}}''(\pi) \sim -\frac{\pi^2}{3}\beta^2$ breaks single-scale pointwise Bakry–Émery positivity above $\beta = 0.3913$ ($24$-plaquette link sum), $0.5723$ ($6$-plaquette diagonal), and $1.0715$ (single plaquette).
2. **Full $S^3$ Spectral Gaps & 2D-vs-4D RG Contrast (Proposition 2, Remarks 1–2):** Including the controlling $\ell=1$ angular mode yields $\lambda_{\mathrm{gap}} \in [3.7534, 47.3383]$ (aligned) and $\ge 2.0450$ (antipodal equator) across $\beta \in [2.3, 8.0]$, while the 2D planar identity $K_{\mathrm{HK}}^{*4}(\beta) = K_{\mathrm{HK}}(\beta/4)$ is explicitly distinguished from 4D RG running ($\beta = 8.0 \to 7.7374$ per $b=2$ step; $21.41$ steps across $(2.3, 8.0)$).
3. **Analytic Maximal-Gap Minimax $w_*$, Numerical BZ/UV-Gap Evidence, & Octahedral No-Go (Theorem 2, Proposition 3):** Analytically, $C_{\mathrm{Nyq}}(w_*) = 4.0$ fixes the maximal-gap minimax weight $w_* = (8\sqrt{2}-11)/2 \approx 0.156854$ (the largest $w$ avoiding the $C_{\mathrm{Nyq}}(0.25)=12.5$ Nyquist spike). Numerical evaluation across a $5^4$ Brillouin-zone mesh and $L \in \{8,\dots,128\}$ supports $\sup_K C_\perp^{\mathrm{Schur}}(w)=4.0$ on $w \in [0, w_*]$ and UV-shell gap $\ge 1.590284$ (above the $k_0=0$ floor), while the octahedral frustrated staple set $S_{\mathrm{oct}} = \{\pm i, \pm j, \pm k\}$ creates antipodal HK double wells collapsing $\lambda_1^{\mathrm{oct}} \sim e^{-1.14\beta}$ (where Wilson is flat Haar $\lambda_1 \equiv 3.0$).
4. **Uniform-Background 8-Staple Stability & Connected-Animal Cluster Thresholds (Proposition 4):** On uniform Abelianized chromomagnetic backgrounds, $\mathcal{Q}_s$ increases pure-kernel stability $+65.6\%$ to $\|I-U_p\| = 0.485960$ and cuts flat $L=4$ $\eta_{\mathrm{OR}}^2$ by $5.04\times$, which paired with a 4-clique Fernández–Procacci animal bound ($0.00913119 \to 0.01002673$) lowers uniform-background HK tail conversion from $\beta = 5192.98$ to $23.361$. General inhomogeneous small-field / large-field control on $\beta \in (2.3, 8.0)$ remains open as `(O1)`–`(O2)`.

## Rebuilding PDF & Figures

```bash
make verify   # Run all 4 standalone verification scripts (python3 -W error -B)
make figures  # Regenerate figures/fig1..fig4.{pdf,png} (and archival fig5..fig7)
make tarball  # Build journal_article PDF + self-contained arXiv source tarball (uses fig1..fig4)
```

## License

- **Code & verification scripts (`scripts/*.py`, `Makefile`):** **MIT License** — see [`LICENSE`](LICENSE).
- **Manuscripts, figures & datasets (`journal_article/*`, `preprint_extended/*`, `figures/*`, `data/*`):** **CC BY 4.0** — see [`LICENSE-DOCS`](LICENSE-DOCS).

## Citation

See [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@article{Olcsak2026_SU2_4D_HK_BlockRG,
  author       = {Olcsák, József},
  title        = {Orbit-Space Bakry--Émery Curvature, Minimax Schur Block-RG Contraction, and Cut-Locus No-Go Obstructions in Four-Dimensional SU(2) Heat-Kernel Lattice Gauge Theory},
  year         = {2026},
  version      = {2.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25324602},
  url          = {https://doi.org/10.5281/zenodo.25324602}
}
```
