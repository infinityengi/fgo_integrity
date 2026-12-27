.PHONY: pdf fallback-pdf clean

OUT_PDF := ../runs/m07_release/fgo_integrity_report_6p.pdf

pdf:
	@if command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode fgo_integrity_report.tex; \
		bibtex fgo_integrity_report; \
		pdflatex -interaction=nonstopmode fgo_integrity_report.tex; \
		pdflatex -interaction=nonstopmode fgo_integrity_report.tex; \
	else \
		echo "pdflatex/bibtex not found; generating vector 6-page report via Matplotlib PdfPages fallback (D14)."; \
		$(MAKE) fallback-pdf; \
	fi

fallback-pdf:
	MPLCONFIGDIR=/tmp/matplotlib uv run --no-sync python ../scripts/build_m07_deliverables.py --skip-video --skip-gif
	@echo "Generated $(OUT_PDF)"

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.pdf
