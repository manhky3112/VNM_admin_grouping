import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
import glob
import os
import numpy as np
from scipy.stats import pearsonr, spearmanr, entropy

original_shapefile = r"Shape file/Census2019_All_of_Vietnam.shp"
merged_output_dir = r"merged_outputs"

# Load original shapefile
gdf_orig = gpd.read_file(original_shapefile)

# Find all merged shapefiles
merged_files = sorted(glob.glob(os.path.join(merged_output_dir, "*.shp")))
print(f"Found {len(merged_files)} merged shapefiles")

# Load all merged shapefiles
merged_gdfs = []
for fpath in merged_files:
    fname = os.path.basename(fpath)
    label_name = fname.replace('merged_communes_', '').replace('.shp', '')
    merged_gdfs.append((label_name, fpath))
    print(f"  Found: {label_name}")

# Create multiple figure windows with 4 comparisons each (2x2 grid)
num_comparisons = len(merged_gdfs)
comparisons_per_figure = 4
num_figures = (num_comparisons + comparisons_per_figure - 1) // comparisons_per_figure

for fig_num in range(num_figures):
    start_idx = fig_num * comparisons_per_figure
    end_idx = min(start_idx + comparisons_per_figure, num_comparisons)
    current_comparisons = merged_gdfs[start_idx:end_idx]
    
    num_plots = len(current_comparisons)
    fig, axs = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(f'Population Distribution Comparison (Page {fig_num+1}/{num_figures})', fontsize=16, fontweight='bold')
    
    axs_flat = axs.flatten()
    
    for idx, (label_name, fpath) in enumerate(current_comparisons):
        global_idx = start_idx + idx
        print(f"Processing {global_idx+1}/{num_comparisons}: {label_name}")
        gdf_merged = gpd.read_file(fpath)
        
        ax = axs_flat[idx]
        # Use fixed bin width of 1000 for both original and merged, aligned
        pop_orig = gdf_orig['Total_popu'].dropna()
        pop_merged = gdf_merged['Total_popu'].dropna()
        if len(pop_orig) == 0 and len(pop_merged) == 0:
            continue
        max_pop = max(pop_orig.max() if len(pop_orig) else 0,
                      pop_merged.max() if len(pop_merged) else 0)
        bin_edges = list(range(0, int(max_pop) + 1000, 1000)) or [0, 1000]

        # Histogram counts
        orig_hist, _ = np.histogram(pop_orig, bins=bin_edges)
        merged_hist, _ = np.histogram(pop_merged, bins=bin_edges)

        # Normalize for Jensen-Shannon
        orig_prob = orig_hist / orig_hist.sum() if orig_hist.sum() > 0 else orig_hist
        merged_prob = merged_hist / merged_hist.sum() if merged_hist.sum() > 0 else merged_hist
        m = 0.5 * (orig_prob + merged_prob)
        js_score = 0.5 * (entropy(orig_prob, m) + entropy(merged_prob, m)) if orig_prob.sum() > 0 and merged_prob.sum() > 0 else np.nan

        # Pearson, Spearman, MSE
        pearson_score = pearsonr(orig_hist, merged_hist)[0] if np.any(orig_hist) and np.any(merged_hist) else np.nan
        spearman_score = spearmanr(orig_hist, merged_hist)[0] if np.any(orig_hist) and np.any(merged_hist) else np.nan
        mse_score = np.mean((orig_hist - merged_hist) ** 2)

        print(f"  Scores for {label_name}:")
        print(f"    Pearson: {pearson_score:.4f}")
        print(f"    Spearman: {spearman_score:.4f}")
        print(f"    MSE: {mse_score:.2f}")
        print(f"    Jensen-Shannon: {js_score:.4f}")

        ax.hist(pop_orig, bins=bin_edges, alpha=0.6, label='Original', color='blue', edgecolor='blue')
        ax.hist(pop_merged, bins=bin_edges, alpha=0.6, label=label_name, color='red', edgecolor='red')
        ax.set_xlabel('Population', fontsize=10)
        ax.set_ylabel('Number of Admins', fontsize=10)
        ax.set_title(f'{label_name}', fontsize=11, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')

        # Add scores as text box on the plot
        score_text = (f"Pearson: {pearson_score:.4f}\n"
                      f"Spearman: {spearman_score:.4f}\n"
                      f"MSE: {mse_score:.2f}\n"
                      f"Jensen-Shannon: {js_score:.4f}")
        ax.text(0.98, 0.98, score_text, transform=ax.transAxes,
                fontsize=9, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
    
    # Hide any unused subplots
    for idx in range(num_plots, 4):
        axs_flat[idx].set_visible(False)
    
    plt.tight_layout()

plt.show()

print(f"\nCompleted comparison of all {len(merged_files)} combinations.")
