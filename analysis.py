"""
Synthetic Lethality Screen Analysis Pipeline

This script analyzes high-content imaging data from siRNA-based synthetic lethality screens.
It processes cell count data from paired cell lines (e.g., WT vs. KO) to identify genes whose
knockdown causes selective lethality in the knockout background.

Author: Joanna Renaut
Date: October 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import shapiro, ttest_1samp
from statsmodels.stats.multitest import multipletests
from pathlib import Path

# ============================================================================
# CONFIGURATION - Edit these values for your experiment
# ============================================================================

# Experiment identifiers
EXP_NAME = 'brca'  # Name of your knockout gene (name of your experiment folder, e.g. brca)
CLONE_NUMBER = 1  # Which clone to analyze (1, 2, etc.)
CLONES_TO_COMBINE = [1, 2]  # Clones for comparison plot (set to None to skip)

# Genotype labels (must match your data exactly)
CONTROL_GENOTYPE = 'WT'  # Control genotype name
KO_GENOTYPE = 'BRCA'  # Knockout genotype name

# Control conditions (non-targeting siRNAs)
ALL_CONTROLS = ['NT', 'Pool', 'iMAX only', 'RAD51', 'BCL2']

# Analysis parameters
RATIO_THRESHOLD = 0.65  # SSL threshold (KO/WT ratio below this = candidate hit)
EXCLUDE_CONDITIONS = []  # List of conditions to exclude from analysis

# Plotting style (optional - comment out if not using custom style)
STYLE_PATH = Path('Style_01.mplstyle')
if STYLE_PATH.expanduser().exists():
    plt.style.use(STYLE_PATH)

prop_cycle = plt.rcParams["axes.prop_cycle"]
colors = prop_cycle.by_key()["color"]


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def geomean_and_sem_from_ratios(ratios):
    """
    Calculate geometric mean and SEM for ratio data.

    Geometric mean is appropriate for fold-change data because it treats
    increases and decreases symmetrically on a multiplicative scale.

    Parameters:
    -----------
    ratios : array-like
        List of ratio values (must be positive)

    Returns:
    --------
    gm : float
        Geometric mean
    sem : float
        Standard error of the mean (back-transformed from log scale)
    """
    r = np.asarray(ratios, dtype=float)
    r = r[np.isfinite(r) & (r > 0)]

    if r.size == 0:
        return np.nan, np.nan

    logs = np.log(r)
    mu = logs.mean()
    se_log = logs.std(ddof=1) / np.sqrt(r.size) if r.size > 1 else 0.0

    gm = float(np.exp(mu))
    sem = float(gm * se_log)

    return gm, sem


def perform_statistical_tests(combined_data, conditions, control_genotype,
                              ko_genotype, all_controls, ratio_threshold):
    """
    Test whether KO/WT ratios are significantly below threshold.

    Uses one-sample t-test on log-transformed ratios against log(threshold).
    This is appropriate because ratios are multiplicative data.

    Parameters:
    -----------
    combined_data : DataFrame
        Combined data from all replicates with columns:
        - condition, genotype, experiment, normalized_count
    conditions : list
        List of conditions to test
    control_genotype : str
        Name of control genotype
    ko_genotype : str
        Name of knockout genotype
    all_controls : list
        List of control condition names
    ratio_threshold : float
        SSL threshold value

    Returns:
    --------
    results_df : DataFrame
        Statistical test results with columns:
        - condition, p_value, mean_ratio, effect_size, q_value, etc.
    """
    results = []

    for condition in conditions:
        condition_data = combined_data[combined_data['condition'] == condition]
        experiments = sorted(condition_data['experiment'].unique())
        ratios = []

        # Calculate ratio for each biological replicate
        for exp in experiments:
            exp_data = condition_data[condition_data['experiment'] == exp]

            ko_vals = exp_data[exp_data['genotype'] == ko_genotype]['normalized_count'].values
            wt_vals = exp_data[exp_data['genotype'] == control_genotype]['normalized_count'].values

            if len(ko_vals) == 1 and len(wt_vals) == 1:
                ratios.append(ko_vals[0] / wt_vals[0])

        # Perform statistical test
        if len(ratios) >= 2:
            try:
                # Log-transform and test against log(threshold)
                logs = np.log(ratios)
                t_stat, p_two_sided = ttest_1samp(logs, np.log(ratio_threshold))

                # One-sided test: are ratios < threshold?
                p_value = p_two_sided / 2.0 if t_stat < 0 else 1.0 - (p_two_sided / 2.0)

                mean_ratio = np.exp(np.mean(logs))  # Geometric mean
                effect_size = mean_ratio - ratio_threshold

                # Normality check (optional, for diagnostics)
                shapiro_p = shapiro(logs)[1] if len(ratios) >= 3 else np.nan

                test_type = f'one-sample t-test vs {ratio_threshold} (n={len(ratios)})'

            except Exception as e:
                print(f"Error testing condition {condition}: {e}")
                p_value = np.nan
                mean_ratio = np.nan
                effect_size = np.nan
                shapiro_p = np.nan
                test_type = 'failed'
        else:
            p_value = np.nan
            mean_ratio = np.mean(ratios) if len(ratios) > 0 else np.nan
            effect_size = np.nan
            shapiro_p = np.nan
            test_type = f'insufficient data (n={len(ratios)})'

        results.append({
            'condition': condition,
            'p_value': p_value,
            'mean_ratio': mean_ratio,
            'effect_size': effect_size,
            'shapiro_p': shapiro_p,
            'test_type': test_type,
            'n_repeats': len(ratios),
            'ratios': ratios
        })

    results_df = pd.DataFrame(results)

    # FDR correction for multiple testing
    valid_p = ~results_df['p_value'].isna()
    if valid_p.sum() > 0:
        results_df['q_value'] = np.nan
        reject, pvals_corrected, _, _ = multipletests(
            results_df.loc[valid_p, 'p_value'].values,
            alpha=0.1,
            method='fdr_bh'
        )
        results_df.loc[valid_p, 'q_value'] = pvals_corrected
        results_df.loc[valid_p, 'significant_fdr'] = reject
    else:
        results_df['q_value'] = np.nan
        results_df['significant_fdr'] = False

    return results_df


def add_significance_markers(ax, p_values, x_positions, data, ratio_threshold,
                             controls_to_skip, offset=0.05):
    """Add significance stars (*p<0.05, **p<0.01, ***p<0.001) to bar plot."""
    for x, p in zip(x_positions, p_values):
        condition = data.iloc[x]['condition']
        ratio = data.iloc[x]['plot_ratio']
        y = ratio + data.iloc[x]['sem'] + offset

        if (ratio < ratio_threshold) and (not np.isnan(p)) and \
            (p < 0.05) and (condition not in controls_to_skip):
            if p < 0.001:
                ax.text(x, y, '***', ha='center', va='bottom', color='black', fontsize=15)
            elif p < 0.01:
                ax.text(x, y, '**', ha='center', va='bottom', color='black', fontsize=15)
            else:
                ax.text(x, y, '*', ha='center', va='bottom', color='black', fontsize=15)


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_ssl_results(data, stats_df, ratio_threshold, control_genotype, ko_genotype,
                     all_controls, output_dir, exclude_conditions=None, suffix=''):
    """
    Create main SSL screening bar plot.

    Shows KO/WT ratios with error bars and significance markers.
    Bars below threshold are colored differently to highlight candidates.
    """
    if exclude_conditions is None:
        exclude_conditions = []

    # Merge ratio and statistics data
    plot_data = data.merge(
        stats_df[['condition', 'p_value', 'q_value', 'effect_size']],
        on='condition', how='left'
    )

    plot_data = plot_data[~plot_data['condition'].isin(exclude_conditions)]

    # Order: controls first, then alphabetically
    available_conditions = set(plot_data['condition'].unique())
    sorted_conditions = [c for c in all_controls if c in available_conditions] + \
                        sorted([c for c in available_conditions if c not in all_controls])

    plot_data = plot_data.set_index('condition').loc[sorted_conditions].reset_index()

    # Create plot
    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(plot_data))

    # Color bars based on threshold
    bar_colors = [colors[1] if r < ratio_threshold else colors[0]
                  for r in plot_data['plot_ratio']]

    ax.bar(x, plot_data['plot_ratio'], yerr=plot_data['sem'],
           color=bar_colors, capsize=5, edgecolor='black', linewidth=1.2, alpha=0.8)

    # Add reference lines
    ax.axhline(y=ratio_threshold, color='gray', linestyle='--', linewidth=1.5,
               label=f'SSL threshold ({ratio_threshold})')
    ax.axhline(y=1.0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)

    # Add significance markers
    add_significance_markers(ax, plot_data['p_value'].values, x, plot_data,
                             ratio_threshold, all_controls, offset=0.03)

    # Labels and formatting
    ax.set_xticks(x)
    ax.set_xticklabels(plot_data['condition'], rotation=90, ha='right')
    ax.set_xlabel('Condition (siRNA target)', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'{ko_genotype} / {control_genotype} Normalized Ratio',
                  fontsize=12, fontweight='bold')

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='none', marker='o', linestyle='none',
               markersize=10, label='* p < 0.05'),
        Line2D([0], [0], color='none', marker='o', linestyle='none',
               markersize=10, label='** p < 0.01'),
        Line2D([0], [0], color='none', marker='o', linestyle='none',
               markersize=10, label='*** p < 0.001'),
        Line2D([0], [0], color=colors[1], lw=8, label=f'Ratio < {ratio_threshold}'),
        Line2D([0], [0], color=colors[0], lw=8, label=f'Ratio ≥ {ratio_threshold}'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', frameon=True,
              fontsize=10, title='Significance (uncorrected)')

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(output_dir / f'ssl_screen_{ko_genotype}{suffix}.png',
                dpi=600, bbox_inches='tight')
    plt.savefig(output_dir / f'ssl_screen_{ko_genotype}{suffix}.pdf',
                bbox_inches='tight')
    plt.show()

    # Print significant hits
    sig_hits = plot_data[
        (plot_data['p_value'] < 0.05) &
        (plot_data['plot_ratio'] < ratio_threshold) &
        (~plot_data['condition'].isin(all_controls))
        ]

    if len(sig_hits) > 0:
        print(f"\n{'=' * 60}")
        print(f"SIGNIFICANT HITS (p < 0.05, ratio < {ratio_threshold}){suffix}:")
        print(f"{'=' * 60}")
        for _, row in sig_hits.sort_values('p_value').iterrows():
            print(f"{row['condition']:20s} | Ratio: {row['plot_ratio']:.3f} | "
                  f"p-value: {row['p_value']:.4f} | effect: {row['effect_size']:.3f}")
        print(f"{'=' * 60}\n")


def plot_volcano_ssl(data, stats_df, ratio_threshold, all_controls, output_dir,
                     exp_name, clone_label, ko_genotype, control_genotype,
                     exclude_conditions=None):
    """
    Create volcano plot: ratio vs. -log10(p-value).

    Highlights four categories:
    - SSL candidates (ratio < threshold AND p < 0.05) - red
    - Below threshold but not significant - orange
    - Significant but above threshold - blue
    - Not significant - gray
    """
    if exclude_conditions is None:
        exclude_conditions = []

    # Merge data
    plot_data = data[['condition', 'plot_ratio', 'sem']].merge(
        stats_df[['condition', 'p_value', 'effect_size']],
        on='condition', how='left'
    )

    plot_data = plot_data[~plot_data['condition'].isin(all_controls + exclude_conditions)]
    plot_data['neg_log_p'] = -np.log10(plot_data['p_value'].replace(0, 1e-300))

    # Categorize points
    plot_data['category'] = 'Not significant'
    plot_data.loc[
        (plot_data['plot_ratio'] < ratio_threshold) & (plot_data['p_value'] < 0.05),
        'category'
    ] = 'SSL candidate'
    plot_data.loc[
        (plot_data['plot_ratio'] >= ratio_threshold) & (plot_data['p_value'] < 0.05),
        'category'
    ] = 'Significant (ratio > threshold)'
    plot_data.loc[
        (plot_data['plot_ratio'] < ratio_threshold) & (plot_data['p_value'] >= 0.05),
        'category'
    ] = 'Below threshold (not significant)'

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))

    color_map = {
        'SSL candidate': colors[1],
        'Not significant': 'lightgray',
        'Significant (ratio > threshold)': colors[2],
        'Below threshold (not significant)': 'orange'
    }

    for category in ['Not significant', 'Below threshold (not significant)',
                     'Significant (ratio > threshold)', 'SSL candidate']:
        subset = plot_data[plot_data['category'] == category]
        ax.scatter(subset['plot_ratio'], subset['neg_log_p'],
                   c=color_map[category], label=category,
                   s=50, alpha=0.7, edgecolors='black', linewidth=0.5)

    # Threshold lines
    ax.axvline(x=ratio_threshold, color='gray', linestyle='--', linewidth=1.5,
               label=f'Ratio threshold ({ratio_threshold})')
    ax.axhline(y=-np.log10(0.05), color='gray', linestyle='--', linewidth=1.5,
               label='p = 0.05')

    # Label SSL candidates
    ssl_hits = plot_data[plot_data['category'] == 'SSL candidate'].copy()
    for _, row in ssl_hits.iterrows():
        ax.annotate(row['condition'],
                    xy=(row['plot_ratio'], row['neg_log_p']),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=9, fontweight='bold', color=colors[1])

    # Label borderline candidates
    borderline = plot_data[plot_data['category'] == 'Below threshold (not significant)'].copy()
    for _, row in borderline.iterrows():
        ax.annotate(row['condition'],
                    xy=(row['plot_ratio'], row['neg_log_p']),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, fontweight='normal', color='orange', alpha=0.8)

    # Formatting
    ax.set_xlabel(f'{ko_genotype} / {control_genotype} Normalized Ratio',
                  fontsize=12, fontweight='bold')
    ax.set_ylabel('-log10(p-value)', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', frameon=True, fontsize=9)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_xlim(0, max(2.0, plot_data['plot_ratio'].max() * 1.1))
    ax.set_ylim(0, max(3, plot_data['neg_log_p'].max() * 1.1))

    plt.tight_layout()
    plt.savefig(output_dir / f'volcano_plot_{exp_name}_{clone_label}.png',
                dpi=600, bbox_inches='tight')
    plt.savefig(output_dir / f'volcano_plot_{exp_name}_{clone_label}.pdf',
                bbox_inches='tight')
    plt.show()

    # Print summary
    print(f"\nVolcano plot summary ({clone_label}):")
    print(f"  SSL candidates (ratio < {ratio_threshold} AND p < 0.05): "
          f"{(plot_data['category'] == 'SSL candidate').sum()}")
    print(f"  Below threshold but not significant: "
          f"{(plot_data['category'] == 'Below threshold (not significant)').sum()}")


def plot_combined_clones_comparison(data_clone1, data_clone2, ratio_threshold,
                                    control_genotype, ko_genotype, all_controls,
                                    output_dir, exp_name, exclude_conditions=None):
    """
    Create side-by-side bar plot comparing two clones.
    Shows ratio agreement between independent clonal lines.
    """
    if exclude_conditions is None:
        exclude_conditions = []

    # Normalize condition names
    combined = data_clone1[['condition', 'plot_ratio', 'sem']].copy()
    combined['condition'] = combined['condition'].str.strip().str.upper()
    combined.columns = ['condition', 'ratio_clone1', 'sem_clone1']

    clone2_data = data_clone2[['condition', 'plot_ratio', 'sem']].copy()
    clone2_data['condition'] = clone2_data['condition'].str.strip().str.upper()
    clone2_data.columns = ['condition', 'ratio_clone2', 'sem_clone2']

    plot_data = combined.merge(clone2_data, on='condition', how='inner')

    all_controls_normalized = [c.upper() for c in all_controls]
    exclude_normalized = [c.upper() for c in exclude_conditions]

    plot_data = plot_data[~plot_data['condition'].isin(exclude_normalized)]

    # Order conditions
    available_conditions = set(plot_data['condition'].unique())
    sorted_conditions = [c for c in all_controls_normalized if c in available_conditions] + \
                        sorted([c for c in available_conditions if c not in all_controls_normalized])

    plot_data = plot_data.set_index('condition').loc[sorted_conditions].reset_index()

    # Create figure
    fig, ax = plt.subplots(figsize=(16, 8))
    x = np.arange(len(plot_data))
    width = 0.35

    # Clone 1 bars
    ax.bar(x - width / 2, plot_data['ratio_clone1'], width,
           yerr=plot_data['sem_clone1'],
           label='Clone 1', capsize=5, edgecolor='black',
           linewidth=1.2, alpha=0.8, color=colors[0])

    # Clone 2 bars
    ax.bar(x + width / 2, plot_data['ratio_clone2'], width,
           yerr=plot_data['sem_clone2'],
           label='Clone 2', capsize=5, edgecolor='black',
           linewidth=1.2, alpha=0.8, color=colors[2])

    # Threshold lines
    ax.axhline(y=ratio_threshold, color='gray', linestyle='--', linewidth=1.5,
               label=f'SSL threshold ({ratio_threshold})')
    ax.axhline(y=1.0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)

    # Formatting
    ax.set_xticks(x)
    ax.set_xticklabels(plot_data['condition'], rotation=90, ha='right')
    ax.set_xlabel('Condition (siRNA target)', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'{ko_genotype} / {control_genotype} Normalized Ratio',
                  fontsize=12, fontweight='bold')

    ax.legend(loc='upper right', frameon=True, fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(output_dir / f'clone_comparison_{exp_name}.png', dpi=600, bbox_inches='tight')
    plt.savefig(output_dir / f'clone_comparison_{exp_name}.pdf', bbox_inches='tight')
    plt.show()

    # Print comparison
    print(f"\n{'=' * 80}")
    print(f"CLONE COMPARISON: Hits below threshold (ratio < {ratio_threshold})")
    print(f"{'=' * 80}")
    print(f"{'Condition':<20} {'Clone 1 Ratio':<15} {'Clone 2 Ratio':<15} {'Agreement'}")
    print(f"{'─' * 80}")

    hits = plot_data[
        ((plot_data['ratio_clone1'] < ratio_threshold) |
         (plot_data['ratio_clone2'] < ratio_threshold)) &
        (~plot_data['condition'].isin(all_controls_normalized))
        ]

    for _, row in hits.iterrows():
        c1_hit = '✓' if row['ratio_clone1'] < ratio_threshold else '✗'
        c2_hit = '✓' if row['ratio_clone2'] < ratio_threshold else '✗'
        agreement = '✓✓ Both' if (c1_hit == '✓' and c2_hit == '✓') else 'One only'

        print(f"{row['condition']:<20} {row['ratio_clone1']:<15.3f} "
              f"{row['ratio_clone2']:<15.3f} {agreement}")
    print(f"{'=' * 80}\n")


def plot_volcano_combined_clones(data_c1, stats_c1, data_c2, stats_c2,
                                 ratio_threshold, all_controls, output_dir,
                                 exp_name, ko_genotype, control_genotype,
                                 exclude_conditions=None):
    """
    Combined volcano plot showing both clones on same axes.
    Validated hits (both clones) shown in bold red, single-clone hits in orange.
    """
    if exclude_conditions is None:
        exclude_conditions = []

    # Normalize condition names
    data_c1 = data_c1.copy()
    data_c2 = data_c2.copy()
    stats_c1 = stats_c1.copy()
    stats_c2 = stats_c2.copy()

    data_c1['condition'] = data_c1['condition'].str.strip().str.upper()
    data_c2['condition'] = data_c2['condition'].str.strip().str.upper()
    stats_c1['condition'] = stats_c1['condition'].str.strip().str.upper()
    stats_c2['condition'] = stats_c2['condition'].str.strip().str.upper()
    all_controls = [c.upper() for c in all_controls]
    exclude_normalized = [c.upper() for c in exclude_conditions]

    # Prepare clone data
    plot_c1 = data_c1[['condition', 'plot_ratio']].merge(
        stats_c1[['condition', 'p_value']], on='condition', how='left'
    )
    plot_c1['neg_log_p'] = -np.log10(plot_c1['p_value'].replace(0, 1e-300))
    plot_c1 = plot_c1[~plot_c1['condition'].isin(all_controls + exclude_normalized)]

    plot_c2 = data_c2[['condition', 'plot_ratio']].merge(
        stats_c2[['condition', 'p_value']], on='condition', how='left'
    )
    plot_c2['neg_log_p'] = -np.log10(plot_c2['p_value'].replace(0, 1e-300))
    plot_c2 = plot_c2[~plot_c2['condition'].isin(all_controls + exclude_normalized)]

    # Identify validated hits (both clones meet criteria)
    c1_hits = set(plot_c1[(plot_c1['plot_ratio'] < ratio_threshold) &
                          (plot_c1['p_value'] < 0.05)]['condition'])
    c2_hits = set(plot_c2[(plot_c2['plot_ratio'] < ratio_threshold) &
                          (plot_c2['p_value'] < 0.05)]['condition'])
    validated_hits = c1_hits & c2_hits

    # All genes below threshold in either clone
    c1_below = set(plot_c1[plot_c1['plot_ratio'] < ratio_threshold]['condition'])
    c2_below = set(plot_c2[plot_c2['plot_ratio'] < ratio_threshold]['condition'])
    all_below_threshold = c1_below | c2_below

    plot_c1['validated'] = plot_c1['condition'].isin(validated_hits)
    plot_c2['validated'] = plot_c2['condition'].isin(validated_hits)

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))

    # Plot clone 1 (circles)
    for validated in [False, True]:
        subset = plot_c1[plot_c1['validated'] == validated]
        ax.scatter(subset['plot_ratio'], subset['neg_log_p'],
                   c=colors[1] if validated else colors[0],
                   marker='o', s=80, alpha=0.6,
                   edgecolors='black', linewidth=0.5,
                   label=f'Clone 1 {"(validated)" if validated else ""}')

    # Plot clone 2 (triangles)
    for validated in [False, True]:
        subset = plot_c2[plot_c2['validated'] == validated]
        ax.scatter(subset['plot_ratio'], subset['neg_log_p'],
                   c=colors[1] if validated else colors[2],
                   marker='^', s=80, alpha=0.6,
                   edgecolors='black', linewidth=0.5,
                   label=f'Clone 2 {"(validated)" if validated else ""}')

    # Threshold lines
    ax.axvline(x=ratio_threshold, color='gray', linestyle='--', linewidth=1.5)
    ax.axhline(y=-np.log10(0.05), color='gray', linestyle='--', linewidth=1.5)

    # Label genes below threshold
    for cond in all_below_threshold:
        c1_data = plot_c1[plot_c1['condition'] == cond]
        c2_data = plot_c2[plot_c2['condition'] == cond]

        # Styling based on validation
        fontweight = 'bold' if cond in validated_hits else 'normal'
        color = colors[1] if cond in validated_hits else 'orange'

        # Label both clone positions
        if not c1_data.empty:
            ax.annotate(cond,
                        xy=(c1_data.iloc[0]['plot_ratio'], c1_data.iloc[0]['neg_log_p']),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=9, fontweight=fontweight, color=color)

        if not c2_data.empty:
            ax.annotate(cond,
                        xy=(c2_data.iloc[0]['plot_ratio'], c2_data.iloc[0]['neg_log_p']),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=9, fontweight=fontweight, color=color)

    # Formatting
    ax.set_xlabel(f'{ko_genotype} / {control_genotype} Normalized Ratio',
                  fontsize=12, fontweight='bold')
    ax.set_ylabel('-log10(p-value)', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', frameon=True, fontsize=9)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_xlim(0, 2.0)

    plt.tight_layout()
    plt.savefig(output_dir / f'volcano_combined_{exp_name}.png',
                dpi=600, bbox_inches='tight')
    plt.savefig(output_dir / f'volcano_combined_{exp_name}.pdf',
                bbox_inches='tight')
    plt.show()

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"Validated SSL hits (ratio < {ratio_threshold} AND p < 0.05 in BOTH clones): {len(validated_hits)}")
    for hit in sorted(validated_hits):
        c1_row = plot_c1[plot_c1['condition'] == hit]
        c2_row = plot_c2[plot_c2['condition'] == hit]
        if not c1_row.empty and not c2_row.empty:
            print(f"  - {hit}: C1 ratio={c1_row.iloc[0]['plot_ratio']:.3f} p={c1_row.iloc[0]['p_value']:.4f} | "
                  f"C2 ratio={c2_row.iloc[0]['plot_ratio']:.3f} p={c2_row.iloc[0]['p_value']:.4f}")

    print(f"\nBorderline candidates (ratio < {ratio_threshold} but not significant in both):")
    borderline = all_below_threshold - validated_hits
    for hit in sorted(borderline):
        c1_row = plot_c1[plot_c1['condition'] == hit]
        c2_row = plot_c2[plot_c2['condition'] == hit]
        c1_str = f"C1 ratio={c1_row.iloc[0]['plot_ratio']:.3f} p={c1_row.iloc[0]['p_value']:.4f}" if not c1_row.empty else "C1: N/A"
        c2_str = f"C2 ratio={c2_row.iloc[0]['plot_ratio']:.3f} p={c2_row.iloc[0]['p_value']:.4f}" if not c2_row.empty else "C2: N/A"
        print(f"  - {hit}: {c1_str} | {c2_str}")
    print(f"{'=' * 60}\n")


def plot_absolute_counts(combined_data, conditions, control_genotype, ko_genotype,
                         all_controls, output_dir, exp_name, suffix=''):
    """Plot absolute (non-normalized) cell counts for quality control."""

    abs_data = combined_data.groupby(['condition', 'genotype']).agg({
        'tech_repeat_mean': 'mean',
        'tech_repeat_sem': 'mean'
    }).reset_index()

    abs_pivot = abs_data.pivot(index='condition', columns='genotype',
                               values=['tech_repeat_mean', 'tech_repeat_sem'])
    abs_pivot.columns = [f'{val}_{gen}' for val, gen in abs_pivot.columns]
    abs_pivot = abs_pivot.reset_index()

    # Order conditions
    available = set(abs_pivot['condition'].unique())
    sorted_conds = [c for c in all_controls if c in available] + \
                   sorted([c for c in available if c not in all_controls])
    abs_pivot = abs_pivot.set_index('condition').loc[sorted_conds].reset_index()

    # Plot
    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(abs_pivot))
    width = 0.35

    ax.bar(x - width / 2, abs_pivot[f'tech_repeat_mean_{control_genotype}'], width,
           yerr=abs_pivot[f'tech_repeat_sem_{control_genotype}'],
           label=control_genotype, capsize=5, edgecolor='black',
           linewidth=1.2, alpha=0.8, color=colors[0])

    ax.bar(x + width / 2, abs_pivot[f'tech_repeat_mean_{ko_genotype}'], width,
           yerr=abs_pivot[f'tech_repeat_sem_{ko_genotype}'],
           label=ko_genotype, capsize=5, edgecolor='black',
           linewidth=1.2, alpha=0.8, color=colors[1])

    ax.set_xticks(x)
    ax.set_xticklabels(abs_pivot['condition'], rotation=90, ha='right')
    ax.set_xlabel('Condition (siRNA target)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Absolute Cell Count', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', frameon=True, fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(output_dir / f'absolute_counts_{exp_name}{suffix}.png', dpi=600, bbox_inches='tight')
    plt.savefig(output_dir / f'absolute_counts_{exp_name}{suffix}.pdf', bbox_inches='tight')
    plt.show()


def plot_relative_to_pool(comparison_data_complete, control_genotype, ko_genotype,
                          all_controls, output_dir, exp_name, suffix=''):
    """Plot Pool-normalized values (quality control - should center at 1.0)."""

    pool_norm_data = comparison_data_complete.groupby(['condition', 'genotype']).agg({
        'normalized_count': 'mean',
        'normalized_sem': lambda x: np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0
    }).reset_index()

    pool_pivot = pool_norm_data.pivot(index='condition', columns='genotype',
                                      values=['normalized_count', 'normalized_sem'])
    pool_pivot.columns = [f'{val}_{gen}' for val, gen in pool_pivot.columns]
    pool_pivot = pool_pivot.reset_index()

    # Order conditions
    available = set(pool_pivot['condition'].unique())
    sorted_conds = [c for c in all_controls if c in available] + \
                   sorted([c for c in available if c not in all_controls])
    pool_pivot = pool_pivot.set_index('condition').loc[sorted_conds].reset_index()

    ko_col = f'normalized_count_{ko_genotype}'
    wt_col = f'normalized_count_{control_genotype}'
    sem_ko = f'normalized_sem_{ko_genotype}'
    sem_wt = f'normalized_sem_{control_genotype}'

    # Plot
    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(pool_pivot))
    width = 0.35

    ax.bar(x - width / 2, pool_pivot[wt_col], width,
           yerr=pool_pivot[sem_wt],
           label=f'{control_genotype} (Pool-normalized)',
           capsize=5, edgecolor='black',
           linewidth=1.2, alpha=0.8, color=colors[0])

    ax.bar(x + width / 2, pool_pivot[ko_col], width,
           yerr=pool_pivot[sem_ko],
           label=f'{ko_genotype} (Pool-normalized)',
           capsize=5, edgecolor='black',
           linewidth=1.2, alpha=0.8, color=colors[1])

    ax.axhline(y=1.0, color='black', linestyle='-', linewidth=0.8,
               label='Pool baseline', alpha=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(pool_pivot['condition'], rotation=90, ha='right')
    ax.set_xlabel('Condition (siRNA target)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Normalized to Pool', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', frameon=True, fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(output_dir / f'relative_pool_{exp_name}{suffix}.png', dpi=600, bbox_inches='tight')
    plt.savefig(output_dir / f'relative_pool_{exp_name}{suffix}.pdf', bbox_inches='tight')
    plt.show()


# ============================================================================
# MAIN ANALYSIS
# ============================================================================

if __name__ == '__main__':
    base_dir = Path.cwd()

    print(f"\n{'=' * 80}")
    print(f"SYNTHETIC LETHALITY SCREEN ANALYSIS")
    print(f"{'=' * 80}")
    print(f"Experiment: {EXP_NAME}")
    print(f"Clone: {CLONE_NUMBER}")
    print(f"Control genotype: {CONTROL_GENOTYPE}")
    print(f"Test genotype: {KO_GENOTYPE}")
    print(f"SSL threshold: ratio < {RATIO_THRESHOLD}")
    print(f"{'=' * 80}\n")

    # Setup output directory
    final_data_dir = base_dir / 'final-data' / f'{EXP_NAME}_clone{CLONE_NUMBER}'
    final_data_dir.mkdir(parents=True, exist_ok=True)

    # Define paths to biological replicates
    bio_repeat_folders = [
        f'{EXP_NAME}/clone-{CLONE_NUMBER}/repeat-1',
        f'{EXP_NAME}/clone-{CLONE_NUMBER}/repeat-2',
        f'{EXP_NAME}/clone-{CLONE_NUMBER}/repeat-3'
    ]

    # ========================================================================
    # LOAD AND PROCESS DATA
    # ========================================================================

    all_data = []

    for repeat_folder in bio_repeat_folders:
        repeat_path = base_dir / repeat_folder
        repeat_number = repeat_folder.split('-')[-1]
        experiment_name = f'{EXP_NAME}_clone{CLONE_NUMBER}_repeat{repeat_number}'

        print(f"Processing {experiment_name}...")

        csv_files = list(repeat_path.glob('*.csv'))
        if len(csv_files) == 0:
            print(f"  [WARNING] No CSV files found in {repeat_path}")
            continue

        # Load all CSV files from this repeat
        df = pd.DataFrame()
        for file in csv_files:
            data = pd.read_csv(file, index_col=0, low_memory=False)
            data['experiment'] = experiment_name
            data['clone'] = CLONE_NUMBER
            df = pd.concat([df, data])

        df.reset_index(drop=True, inplace=True)
        df['condition'] = df['condition'].astype(str)

        # Count cells per well
        cell_counts = df.groupby(
            ['experiment', 'plate_id', 'well', 'cell_line', 'condition', 'genotype']
        ).size().reset_index(name='cell_count')

        # Average technical replicates (multiple wells per condition)
        avg_cell_counts = cell_counts.groupby(
            ['experiment', 'cell_line', 'condition', 'genotype', 'plate_id']
        ).agg(
            tech_repeat_mean=('cell_count', 'mean'),
            tech_repeat_sem=('cell_count', 'sem')
        ).reset_index()

        avg_cell_counts['clone'] = CLONE_NUMBER

        # Normalize to Pool control (separately for each genotype)
        pool_rows = avg_cell_counts[avg_cell_counts['condition'] == 'Pool']
        pool_map = pool_rows.groupby(['experiment', 'genotype'])['tech_repeat_mean'].mean().reset_index()
        pool_map.columns = ['experiment', 'genotype', 'pool_value']

        avg_cell_counts = avg_cell_counts.merge(pool_map, on=['experiment', 'genotype'], how='left')
        avg_cell_counts['normalized_count'] = (
            avg_cell_counts['tech_repeat_mean'] / avg_cell_counts['pool_value']
        )
        avg_cell_counts['normalized_sem'] = (
            avg_cell_counts['tech_repeat_sem'] / avg_cell_counts['pool_value']
        )

        all_data.append(avg_cell_counts)
        print(f"  ✓ Processed {len(avg_cell_counts)} condition-genotype combinations")

    # ========================================================================
    # COMBINE DATA AND CALCULATE RATIOS
    # ========================================================================

    combined_data = pd.concat(all_data, ignore_index=True)
    combined_data.to_csv(
        final_data_dir / f'combined_normalized_data_{EXP_NAME}_clone{CLONE_NUMBER}.csv',
        index=False
    )

    print(f"\n✓ Combined data from {len(all_data)} biological repeats")
    print(f"  Total observations: {len(combined_data)}")

    # Filter to comparison genotypes
    comparison_data = combined_data[
        combined_data['genotype'].isin([CONTROL_GENOTYPE, KO_GENOTYPE])
    ]

    # Check which conditions have complete data
    genotype_counts = comparison_data.groupby(['condition', 'genotype']).size().reset_index(name='n_repeats')
    complete_conditions = genotype_counts.groupby('condition').filter(
        lambda x: len(x) == 2
    )['condition'].unique()

    print(f"  Using {len(complete_conditions)} conditions with complete data")

    comparison_data_complete = comparison_data[
        comparison_data['condition'].isin(complete_conditions)
    ]
    comparison_data_complete = comparison_data_complete[
        ~comparison_data_complete['condition'].isin(EXCLUDE_CONDITIONS)
    ]

    # Calculate per-repeat ratios, then geometric mean
    ratio_data = []

    for condition in comparison_data_complete['condition'].unique():
        cond_data = comparison_data_complete[comparison_data_complete['condition'] == condition]
        experiments = sorted(cond_data['experiment'].unique())
        ratios = []

        for exp in experiments:
            exp_data = cond_data[cond_data['experiment'] == exp]
            ko_vals = exp_data[exp_data['genotype'] == KO_GENOTYPE]['normalized_count'].values
            wt_vals = exp_data[exp_data['genotype'] == CONTROL_GENOTYPE]['normalized_count'].values

            if len(ko_vals) == 1 and len(wt_vals) == 1:
                ratios.append(ko_vals[0] / wt_vals[0])

        if len(ratios) > 0:
            gm, sem = geomean_and_sem_from_ratios(ratios)
            ratio_data.append({
                'condition': condition,
                'plot_ratio': gm,
                'sem': sem,
                'n_repeats': len(ratios)
            })

    final_data_pivot = pd.DataFrame(ratio_data)

    # Order conditions
    sorted_conditions = [c for c in ALL_CONTROLS if c in final_data_pivot['condition'].unique()] + \
                        sorted([c for c in final_data_pivot['condition'].unique()
                                if c not in ALL_CONTROLS and c not in EXCLUDE_CONDITIONS])

    final_data_pivot = final_data_pivot.set_index('condition').loc[sorted_conditions].reset_index()

    final_data_pivot.to_csv(
        final_data_dir / f'ratios_{EXP_NAME}_clone{CLONE_NUMBER}_{KO_GENOTYPE}_vs_{CONTROL_GENOTYPE}.csv',
        index=False
    )

    # ========================================================================
    # STATISTICAL TESTING
    # ========================================================================

    stats_results = perform_statistical_tests(
        comparison_data_complete,
        sorted_conditions,
        CONTROL_GENOTYPE,
        KO_GENOTYPE,
        ALL_CONTROLS,
        RATIO_THRESHOLD
    )

    stats_results.to_csv(
        final_data_dir / f'statistics_{EXP_NAME}_clone{CLONE_NUMBER}_{KO_GENOTYPE}_vs_{CONTROL_GENOTYPE}.csv',
        index=False
    )

    # Print top candidates
    print(f"\n  Top candidates (ratio < {RATIO_THRESHOLD}):")
    print(f"  {'─' * 80}")
    print(f"  {'Condition':<20} {'Ratio':<10} {'p-value':<12} {'Status'}")
    print(f"  {'─' * 80}")

    candidates = final_data_pivot.merge(
        stats_results[['condition', 'p_value']], on='condition', how='left'
    )
    candidates = candidates[candidates['plot_ratio'] < RATIO_THRESHOLD]
    candidates = candidates[~candidates['condition'].isin(ALL_CONTROLS)]
    candidates = candidates.sort_values('p_value')

    for _, row in candidates.head(10).iterrows():
        if row['p_value'] < 0.001:
            status = '✓✓✓ p<0.001'
        elif row['p_value'] < 0.01:
            status = '✓✓ p<0.01'
        elif row['p_value'] < 0.05:
            status = '✓ p<0.05'
        else:
            status = '~ trend'

        print(f"  {row['condition']:<20} {row['plot_ratio']:<10.3f} "
              f"{row['p_value']:<12.4f} {status} (n={row.get('n_repeats', 'N/A')})")
    print(f"  {'─' * 80}\n")

    # ========================================================================
    # GENERATE PLOTS
    # ========================================================================

    # Main SSL plot
    plot_ssl_results(
        final_data_pivot,
        stats_results,
        RATIO_THRESHOLD,
        CONTROL_GENOTYPE,
        KO_GENOTYPE,
        ALL_CONTROLS,
        final_data_dir,
        exclude_conditions=EXCLUDE_CONDITIONS,
        suffix=f'_clone{CLONE_NUMBER}'
    )

    # Volcano plot
    plot_volcano_ssl(
        final_data_pivot,
        stats_results,
        RATIO_THRESHOLD,
        ALL_CONTROLS,
        final_data_dir,
        EXP_NAME,
        f'clone{CLONE_NUMBER}',
        KO_GENOTYPE,
        CONTROL_GENOTYPE,
        exclude_conditions=EXCLUDE_CONDITIONS
    )

    # Quality control plots
    plot_absolute_counts(
        comparison_data_complete,
        sorted_conditions,
        CONTROL_GENOTYPE,
        KO_GENOTYPE,
        ALL_CONTROLS,
        final_data_dir,
        EXP_NAME,
        suffix=f'_clone{CLONE_NUMBER}'
    )

    plot_relative_to_pool(
        comparison_data_complete,
        CONTROL_GENOTYPE,
        KO_GENOTYPE,
        ALL_CONTROLS,
        final_data_dir,
        EXP_NAME,
        suffix=f'_clone{CLONE_NUMBER}'
    )

    print(f"\n✓ Analysis complete for Clone {CLONE_NUMBER}")

    # ========================================================================
    # CLONE COMPARISON (if multiple clones specified)
    # ========================================================================

    if CLONES_TO_COMBINE and len(CLONES_TO_COMBINE) == 2:
        print(f"\n{'=' * 80}")
        print(f"CLONE COMPARISON VISUALIZATION")
        print(f"{'=' * 80}\n")

        comparison_dir = base_dir / 'final-data' / f'{EXP_NAME}_clone_comparison'
        comparison_dir.mkdir(parents=True, exist_ok=True)

        clone1_dir = base_dir / 'final-data' / f'{EXP_NAME}_clone{CLONES_TO_COMBINE[0]}'
        clone2_dir = base_dir / 'final-data' / f'{EXP_NAME}_clone{CLONES_TO_COMBINE[1]}'

        if not clone1_dir.exists() or not clone2_dir.exists():
            print(f"  [INFO] Clone comparison requires both clones to be analyzed first.")
            if not clone1_dir.exists():
                print(f"    - Clone {CLONES_TO_COMBINE[0]} not found at {clone1_dir}")
            if not clone2_dir.exists():
                print(f"    - Clone {CLONES_TO_COMBINE[1]} not found at {clone2_dir}")
            print(f"  Run analysis for each clone individually before creating comparison.\n")
        else:
            try:
                # Load ratio and statistics data
                clone1_ratios = pd.read_csv(
                    clone1_dir / f'ratios_{EXP_NAME}_clone{CLONES_TO_COMBINE[0]}_{KO_GENOTYPE}_vs_{CONTROL_GENOTYPE}.csv'
                )
                clone2_ratios = pd.read_csv(
                    clone2_dir / f'ratios_{EXP_NAME}_clone{CLONES_TO_COMBINE[1]}_{KO_GENOTYPE}_vs_{CONTROL_GENOTYPE}.csv'
                )
                clone1_stats = pd.read_csv(
                    clone1_dir / f'statistics_{EXP_NAME}_clone{CLONES_TO_COMBINE[0]}_{KO_GENOTYPE}_vs_{CONTROL_GENOTYPE}.csv'
                )
                clone2_stats = pd.read_csv(
                    clone2_dir / f'statistics_{EXP_NAME}_clone{CLONES_TO_COMBINE[1]}_{KO_GENOTYPE}_vs_{CONTROL_GENOTYPE}.csv'
                )

                # Side-by-side comparison
                plot_combined_clones_comparison(
                    clone1_ratios,
                    clone2_ratios,
                    RATIO_THRESHOLD,
                    CONTROL_GENOTYPE,
                    KO_GENOTYPE,
                    ALL_CONTROLS,
                    comparison_dir,
                    EXP_NAME,
                    exclude_conditions=EXCLUDE_CONDITIONS
                )

                # Combined volcano plot
                plot_volcano_combined_clones(
                    clone1_ratios,
                    clone1_stats,
                    clone2_ratios,
                    clone2_stats,
                    RATIO_THRESHOLD,
                    ALL_CONTROLS,
                    comparison_dir,
                    EXP_NAME,
                    KO_GENOTYPE,
                    CONTROL_GENOTYPE,
                    exclude_conditions=EXCLUDE_CONDITIONS
                )

                # Save combined summary CSV
                clone1_ratios_norm = clone1_ratios.copy()
                clone2_ratios_norm = clone2_ratios.copy()
                clone1_stats_norm = clone1_stats.copy()
                clone2_stats_norm = clone2_stats.copy()

                clone1_ratios_norm['condition'] = clone1_ratios_norm['condition'].str.strip().str.upper()
                clone2_ratios_norm['condition'] = clone2_ratios_norm['condition'].str.strip().str.upper()
                clone1_stats_norm['condition'] = clone1_stats_norm['condition'].str.strip().str.upper()
                clone2_stats_norm['condition'] = clone2_stats_norm['condition'].str.strip().str.upper()

                # Merge clone 1 data
                combined_summary = clone1_ratios_norm[['condition', 'plot_ratio', 'sem']].copy()
                combined_summary.columns = ['condition', 'clone1_ratio', 'clone1_sem']
                combined_summary = combined_summary.merge(
                    clone1_stats_norm[['condition', 'p_value', 'effect_size']],
                    on='condition', how='left'
                )
                combined_summary.columns = ['condition', 'clone1_ratio', 'clone1_sem',
                                            'clone1_p_value', 'clone1_effect_size']

                # Merge clone 2 data
                clone2_summary = clone2_ratios_norm[['condition', 'plot_ratio', 'sem']].copy()
                clone2_summary.columns = ['condition', 'clone2_ratio', 'clone2_sem']
                clone2_summary = clone2_summary.merge(
                    clone2_stats_norm[['condition', 'p_value', 'effect_size']],
                    on='condition', how='left'
                )
                clone2_summary.columns = ['condition', 'clone2_ratio', 'clone2_sem',
                                          'clone2_p_value', 'clone2_effect_size']

                # Combine both clones
                combined_summary = combined_summary.merge(clone2_summary, on='condition', how='outer')

                # Add metrics
                combined_summary['mean_ratio'] = combined_summary[['clone1_ratio', 'clone2_ratio']].mean(axis=1)
                combined_summary['validated_hit'] = (
                    (combined_summary['clone1_ratio'] < RATIO_THRESHOLD) &
                    (combined_summary['clone1_p_value'] < 0.05) &
                    (combined_summary['clone2_ratio'] < RATIO_THRESHOLD) &
                    (combined_summary['clone2_p_value'] < 0.05)
                )

                combined_summary = combined_summary.sort_values('mean_ratio')

                combined_summary.to_csv(
                    comparison_dir / f'{EXP_NAME}_combined_clones_summary.csv',
                    index=False
                )

                print(f"\n✓ Clone comparison complete")
                print(f"✓ Combined summary saved to: {comparison_dir / f'{EXP_NAME}_combined_clones_summary.csv'}\n")

            except FileNotFoundError as e:
                print(f"  [ERROR] Could not load clone data files: {e}")
                print(f"  Make sure both clones have been fully analyzed.\n")

    print(f"✓ All analysis complete!")
    print(f"✓ Results saved to: {final_data_dir}\n")