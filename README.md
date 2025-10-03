# Synthetic Lethality Screen Analysis Pipeline

Automated analysis pipeline for high-content imaging-based synthetic lethality screens using siRNA knockdown in paired cell lines (e.g., wild-type vs. knockout).

## Overview

This pipeline processes cell count data from OMERO/high-content imaging to identify synthetic lethal interactions. It:
1. Normalizes cell counts to control siRNA pools
2. Calculates KO/WT viability ratios
3. Performs statistical testing across biological replicates
4. Generates publication-ready figures

## Prerequisites

### IFAnalysis Installation
First, install the IFAnalysis pipeline by Helfrid Hochegger:

    git clone https://github.com/HocheggerLab/IFanalysis
    pip install -e /path/to/IFanalysis

### Python Requirements
- pandas
- numpy
- matplotlib
- scipy
- statsmodels

## Directory Structure

Organize your data as follows:

    gene_name/               # Your knockout gene name
    ├── clone-1/
    │   ├── repeat-1/        # Biological replicate 1
    │   │   └── *.csv        # OMERO export files
    │   ├── repeat-2/        # Biological replicate 2
    │   │   └── *.csv
    │   └── repeat-3/        # Biological replicate 3
    │       └── *.csv
    └── clone-2/
        ├── repeat-1/
        ├── repeat-2/
        └── repeat-3/

## Configuration

Edit the configuration section in `analysis.py`:

    EXP_NAME = 'gene_name'           # Your knockout gene name
    CLONE_NUMBER = 1                 # Which clone to analyze (1 or 2)
    CONTROL_GENOTYPE = 'WT'          # Name of your control genotype
    KO_GENOTYPE = 'GENE'             # Name of your knockout genotype
    RATIO_THRESHOLD = 0.65           # SSL threshold (typically 0.65-0.70)
    ALL_CONTROLS = ['NT', 'Pool', 'iMAX only']  # Your control conditions
    EXCLUDE_CONDITIONS = []          # Conditions to exclude from analysis

## Running the Analysis

    python analysis.py

The pipeline will:
1. Load and combine data from all biological replicates
2. Normalize each genotype to its own Pool control
3. Calculate per-replicate KO/WT ratios
4. Test for significant synthetic lethality (one-sample t-test on log-transformed ratios)
5. Apply FDR correction for multiple testing
6. Generate figures and statistics

## Output

Results are saved in `final-data/gene_name_cloneX/`:

### Figures Generated:
- **ssl_screen_*.png/pdf** - Main SSL screening plot showing KO/WT ratios with significance markers
- **volcano_plot_*.png/pdf** - Volcano plot of effect size vs. statistical significance
- **absolute_counts_*.png/pdf** - Raw cell counts for WT and KO
- **relative_pool_*.png/pdf** - Pool-normalized values for each genotype
- **clone_comparison_*.png/pdf** - Side-by-side comparison of both clones

### Data Files:
- **ratios_*.csv** - Geometric mean ratios and SEMs for each condition
- **statistics_*.csv** - P-values, q-values, effect sizes for each condition
- **combined_normalized_data_*.csv** - Full normalized dataset
- **gene_combined_clones_summary.csv** - Combined results from both clones

### Example Output:
| Condition | Clone 1 ratio | Clone 1 p-value | Clone 2 ratio | Clone 2 p-value | Validated Hit |
|-----------|---------------|-----------------|---------------|-----------------|---------------|
| Gene_A    | 0.54          | 0.029          | 0.49          | 0.012          | ✓             |
| Gene_B    | 0.61          | 0.145          | 0.58          | 0.087          | ✗             |

## Statistical Methods

- **Normalization**: Each genotype normalized to its own Pool siRNA control
- **Ratio calculation**: Geometric mean of per-replicate KO/WT ratios
- **Statistical test**: One-sample t-test on log-transformed ratios vs. log(threshold)
- **Multiple testing correction**: Benjamini-Hochberg FDR correction
- **Significance threshold**: p < 0.05 (uncorrected) AND ratio < threshold

## Interpreting Results

**Validated SSL hits** must meet ALL criteria:
- Ratio < threshold in both clones
- p < 0.05 in both clones
- Consistent direction of effect

**Candidate SSL interactions** show:
- Ratio < threshold but p ≥ 0.05 (effect size without statistical significance)
- May warrant follow-up validation with increased sample size

## Troubleshooting

**No hits detected:**
- Check if threshold is appropriate for your assay
- Verify normalization is working (Pool controls should = 1.0)
- Examine individual repeat plots for consistency

**High variability:**
- Check for technical issues (siRNA degradation, cell passage number)
- Consider excluding problematic replicates with documented justification
- See code comments for handling specific cases

## Citation

If using this pipeline, please cite:
- IFAnalysis: Hochegger Lab (https://github.com/HocheggerLab/IFanalysis)

## License

MIT License