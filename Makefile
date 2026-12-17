PYTHON ?= python3
PYFLAGS ?= -W error -B

.PHONY: verify figures pdf tarball all

verify:
	$(PYTHON) $(PYFLAGS) scripts/verify_orbit_space_ricci_and_cut_locus.py
	$(PYTHON) $(PYFLAGS) scripts/verify_schur_minimax_and_octahedral_nogo.py
	$(PYTHON) $(PYFLAGS) scripts/verify_s3_sturm_liouville_and_2loop_scaling.py
	$(PYTHON) $(PYFLAGS) scripts/verify_covariant_blocking_and_cluster_bounds.py

figures:
	$(PYTHON) $(PYFLAGS) scripts/generate_figures.py

pdf:
	cd journal_article && pdflatex -interaction=nonstopmode main.tex >/dev/null
	cd journal_article && pdflatex -interaction=nonstopmode main.tex >/dev/null
	cd journal_article && pdflatex -interaction=nonstopmode main.tex >/dev/null
	mv journal_article/main.pdf journal_article/SU2_4D_Heat_Kernel_Block_RG_Journal_EN.pdf
	rm -f journal_article/main.aux journal_article/main.log journal_article/main.out

tarball: pdf
	rm -rf journal_article/.arxiv_pkg
	mkdir -p journal_article/.arxiv_pkg/figures
	cp journal_article/main.tex journal_article/.arxiv_pkg/main.tex
	cp figures/fig1_covariant_blocking_kp_collapse.pdf figures/fig2_orbit_quotient_cutlocus_3zone.pdf figures/fig3_coarse_sdpi_u1_su2_radial_s3.pdf figures/fig4_optimal_schur_uv_gap_octahedral_nogo.pdf journal_article/.arxiv_pkg/figures/
	tar -czf journal_article/SU2_4D_Heat_Kernel_Block_RG_arXiv_source.tar.gz -C journal_article/.arxiv_pkg main.tex figures
	rm -rf journal_article/.arxiv_pkg

all: verify figures tarball
