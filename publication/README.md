# publication/

This directory contains the formal publication manuscript, Quarto project source files, reproducible figure/table generators, and render scripts for **Tensor-Native Operator Noncompartmental Analysis (TNO-NCA)**.

## Directory Structure

```
publication/
  ├── _quarto.yml             # Quarto project configuration (HTML/PDF/manuscript)
  ├── index.qmd               # Manuscript index and executive summary
  ├── README.md               # Publication guide and build instructions
  ├── chapters/               # Modular manuscript chapters (.qmd)
  │   ├── 01_introduction.qmd
  │   ├── 02_operator_algebra.qmd
  │   ├── 03_complexity_and_algorithms.qmd
  │   ├── 04_matched_reference_engine.qmd
  │   ├── 05_empirical_results.qmd
  │   └── 06_limitations_and_discussion.qmd
  ├── figures/                # Publication figure generation scripts
  │   ├── generate_figures.py # Python/matplotlib figure generator
  │   └── generate_figures.R  # R/ggplot2 figure generator
  ├── tables/                 # Quarto tables
  │   └── complexity_table.qmd
  └── scripts/
      └── render_manuscript.sh # End-to-end figure generation and Quarto render script
```

## How to Render the Manuscript

### Prerequisites
- [Quarto CLI](https://quarto.org/) (>= 1.4)
- Python 3 with `matplotlib` and `numpy` (or R with `ggplot2`)
- Rust toolchain (`cargo`)

### Rendering
To generate all live figures from latest benchmark data and render the manuscript:

```bash
bash publication/scripts/render_manuscript.sh
```

Or render directly via Quarto:

```bash
cd publication
quarto render
```
