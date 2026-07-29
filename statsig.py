import pandas as pd
import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon
import matplotlib.pyplot as plt
import seaborn as sns
import itertools
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Force every single text element in the figure to use Times New Roman
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']


def load_results(csv_path='resultsnw.csv', strategy='WalkForward'):


    rows = []

    # utf-8 for new files; errors='replace' keeps legacy files readable.
    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('Model'):
            continue


        line = (line
                .replace('+/-',   '+/-')   # already correct - no-op
                .replace('\xb1',  '+/-')   # latin-1 plus-minus
                .replace('\ufffd', '+/-')  # UTF-8 replacement char
                .replace('\u00b1', '+/-')) # Unicode plus-minus

        parts = line.split(',')

        if len(parts) == 10:
            rows.append(parts)
        elif len(parts) == 9:
            print(f"  Skipping legacy 9-col row (no Strategy): "
                  f"{line[:60]}...")
        else:
            print(f"  Skipping malformed row ({len(parts)} cols): "
                  f"{line[:60]}...")

    print(f"  Found {len(rows)} current-format rows (10 cols)")

    if len(rows) == 0:
        print("\nNo current-format rows found.")
        print("Re-run all models with the updated main.py.")
        return {}

    df = pd.DataFrame(rows, columns=[
        'Model', 'Strategy', 'seq_length', 'Num_RNN_layers',
        'Fold', 'Seed', 'mae', 'mse', 'rmse', 'rsquared'])

    print(f"\n  Strategies found: {df['Strategy'].unique().tolist()}")
    print(f"  Models found:     {df['Model'].unique().tolist()}")

    df = df[df['Strategy'] == strategy]
    if len(df) == 0:
        print(f"\n  ERROR: No rows found for strategy='{strategy}'.")
        return {}

    # Keep only Seed=='mean' rows (one per fold per model).
    df = df[df['Seed'] == 'mean'].copy()

    # Drop the 'Mean+/-Std' summary row — Fold will not parse as int.
    df = df[pd.to_numeric(df['Fold'], errors='coerce').notna()].copy()
    df['Fold'] = df['Fold'].astype(int)

    for col in ['mae', 'mse', 'rmse', 'rsquared']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['mae', 'mse', 'rmse', 'rsquared'])
    df = df.drop_duplicates(subset=['Model', 'Fold'], keep='last')

    all_model_results = {}
    for model in df['Model'].unique():
        mdf  = df[df['Model'] == model].sort_values('Fold')
        vals = mdf[['mae', 'mse', 'rmse', 'rsquared']].values.astype(float)
        if len(vals) >= 2:
            all_model_results[model] = vals
            print(f"  Loaded {model}: {len(vals)} folds | "
                  f"MAE={vals[:,0].mean():.4f} +/- {vals[:,0].std():.4f}")
        else:
            print(f"  Skipped {model}: only {len(vals)} fold(s) "
                  f"-- need at least 2")

    return all_model_results


def run_statistical_tests(all_model_results,
                          strategy_name='WalkForward',
                          output_dir='.'):
    """
    1. Friedman Test        -- overall difference across all models
    2. Wilcoxon Signed-Rank -- pairwise with Bonferroni correction
    """
    os.makedirs(output_dir, exist_ok=True)

    metric_names = ['MAE', 'MSE', 'RMSE', 'R2']
    model_names  = list(all_model_results.keys())
    n_models     = len(model_names)

    if n_models < 2:
        print("Need at least 2 models for statistical testing.")
        return

    pairs = list(itertools.combinations(model_names, 2))

    friedman_rows = []
    wilcoxon_rows = []
    summary_rows  = []

    print("\n" + "="*65)
    print(f"  STATISTICAL SIGNIFICANCE TESTS -- {strategy_name}")
    print("="*65)

    print("\n  Descriptive Statistics (Mean +/- Std across folds):")
    print(f"  {'Model':12s} | {'MAE':>18s} | {'MSE':>18s} | "
          f"{'RMSE':>18s} | {'R2':>18s}")
    print("  " + "-"*90)
    for m in model_names:
        vals = all_model_results[m]
        stats_str = " | ".join(
            [f"{vals[:,i].mean():.4f} +/- {vals[:,i].std():.4f}"
             for i in range(4)])
        print(f"  {m:12s} | {stats_str}")

    for mi, metric in enumerate(metric_names):

        scores = {m: all_model_results[m][:, mi] for m in model_names}

        print(f"\n{'-'*65}")
        print(f"  Metric: {metric}")
        print(f"{'-'*65}")


        # FRIEDMAN TEST

        print(f"\n  TEST 1: Friedman Test")
        score_arrays = [scores[m] for m in model_names]

        if n_models >= 3:
            min_folds = min(len(s) for s in score_arrays)
            aligned   = [s[:min_folds] for s in score_arrays]

            stat, p_friedman = friedmanchisquare(*aligned)
            sig = "SIGNIFICANT" if p_friedman < 0.05 else "not significant"
            print(f"  chi2 = {stat:.4f},  p = {p_friedman:.4f}  --> {sig}")
            print("  Interpretation: " +
                  ("At least one model performs significantly differently."
                   if p_friedman < 0.05
                   else "No significant overall difference detected."))

            friedman_rows.append({
                'Metric'        : metric,
                'Chi2_statistic': round(stat, 4),
                'p_value'       : round(p_friedman, 4),
                'Significant'   : p_friedman < 0.05,
                'Interpretation': ('Significant difference exists'
                                   if p_friedman < 0.05
                                   else 'No significant difference')
            })
        else:
            print("  Skipped -- requires >= 3 models.")


        # WILCOXON SIGNED-RANK TEST (pairwise + Bonferroni)

        print(f"\n  TEST 2: Wilcoxon Signed-Rank Test (pairwise)")

        alpha            = 0.05
        n_comparisons    = len(pairs)
        alpha_bonferroni = alpha / n_comparisons
        print(f"  Bonferroni-corrected alpha = {alpha:.2f} / "
              f"{n_comparisons} = {alpha_bonferroni:.4f}")
        print(f"\n  {'Pair':30s} | {'W':>8s} | {'p':>8s} | "
              f"{'Sig (corrected)':>16s} | {'Cohen d':>8s} | Effect")
        print("  " + "-"*90)

        p_matrix = np.ones((n_models, n_models))
        d_matrix = np.zeros((n_models, n_models))

        for mA, mB in pairs:
            iA = model_names.index(mA)
            iB = model_names.index(mB)
            a  = scores[mA]
            b  = scores[mB]

            min_len = min(len(a), len(b))
            a, b    = a[:min_len], b[:min_len]

            if np.all(a == b):
                w, p = 0.0, 1.0
            else:
                try:
                    w, p = wilcoxon(a, b)
                except ValueError:
                    w, p = 0.0, 1.0

            pooled_std = np.sqrt(
                ((len(a)-1)*a.std()**2 + (len(b)-1)*b.std()**2) /
                (len(a) + len(b) - 2 + 1e-10))
            d = abs(a.mean() - b.mean()) / (pooled_std + 1e-10)

            if   d < 0.2: effect = "negligible"
            elif d < 0.5: effect = "small"
            elif d < 0.8: effect = "medium"
            else:          effect = "large"

            p_matrix[iA, iB] = p
            p_matrix[iB, iA] = p
            d_matrix[iA, iB] = d
            d_matrix[iB, iA] = d

            sig_marker = "YES" if p < alpha_bonferroni else "no"
            pair_label = f"{mA} vs {mB}"
            print(f"  {pair_label:30s} | {w:8.2f} | {p:8.4f} | "
                  f"{sig_marker:>16s} | {d:8.4f} | {effect}")

            wilcoxon_rows.append({
                'Metric'           : metric,
                'Model_A'          : mA,
                'Model_B'          : mB,
                'W_statistic'      : round(w, 4),
                'p_value'          : round(p, 4),
                'alpha_bonferroni' : round(alpha_bonferroni, 4),
                'Significant'      : p < alpha_bonferroni,
                'Cohens_d'         : round(d, 4),
                'Effect_size'      : effect
            })

            summary_rows.append({
                'Metric'  : metric,
                'Model_A' : mA,
                'Model_B' : mB,
                'p_value' : round(p, 4),
                'Cohens_d': round(d, 4),
                'Effect'  : effect,
                'Sig'     : p < alpha_bonferroni
            })

        # Heatmaps
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.5))

        mask = np.eye(n_models, dtype=bool)

        # Subplot 1: Wilcoxon p-values
        p_df = pd.DataFrame(p_matrix, index=model_names, columns=model_names)
        sns.heatmap(p_df, annot=True, fmt='.3f',
                    cmap='RdYlGn', vmin=0, vmax=0.1,
                    linewidths=0.5, ax=axes[0], mask=mask,
                    xticklabels=model_names, yticklabels=model_names,
                    annot_kws={'size': 9}) # Fixed size to prevent text overlapping in smaller box
        axes[0].set_title(f'Wilcoxon p-values -- {metric}\n', fontsize=10)

        # Subplot 2: Cohen's d Effect Size
        d_df = pd.DataFrame(d_matrix, index=model_names, columns=model_names)
        sns.heatmap(d_df, annot=True, fmt='.3f',
                    cmap='Blues', vmin=0, vmax=1.0,
                    linewidths=0.5, ax=axes[1], mask=mask,
                    xticklabels=model_names, yticklabels=model_names,
                    annot_kws={'size': 9}) # Fixed size to prevent text overlapping
        axes[1].set_title(
            f"Cohen's d Effect Size -- {metric}\n"
            f"(0.2=small, 0.5=medium, 0.8=large)", fontsize=9
        )

        # Figure Super Title
        # plt.suptitle(
        #     f'Statistical Tests -- {metric} | {strategy_name}',
        #     fontsize=11, fontweight='bold'
        # )

        # Use tight layout to prevent labels from stretching out of bounds
        plt.tight_layout()

        # --- EXPORT CONFIGURATION ---
        # Change the file name extension to .tif
        fname = os.path.join(output_dir, f'stat_test_{metric}_{strategy_name}.tif')

        # Export at 300 DPI using LZW compression to keep file size well under 10MB
        plt.savefig(
            fname, 
            dpi=300, 
            format='tiff', 
            bbox_inches='tight', 
            pil_kwargs={'compression': 'tiff_lzw'}
        )

        plt.close()
        # fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.5))

        # mask = np.eye(n_models, dtype=bool)
        # p_df = pd.DataFrame(p_matrix, index=model_names, columns=model_names)
        # sns.heatmap(p_df, annot=True, fmt='.3f',
        #             cmap='RdYlGn', vmin=0, vmax=0.1,
        #             linewidths=0.5, ax=axes[0], mask=mask,
        #             xticklabels=model_names, yticklabels=model_names,
        #             annot_kws={'size': 12})
        # axes[0].set_title(
        #     f'Wilcoxon p-values -- {metric}\n')

        # d_df = pd.DataFrame(d_matrix, index=model_names, columns=model_names)
        # sns.heatmap(d_df, annot=True, fmt='.3f',
        #             cmap='Blues', vmin=0, vmax=1.0,
        #             linewidths=0.5, ax=axes[1], mask=mask,
        #             xticklabels=model_names, yticklabels=model_names,
        #             annot_kws={'size': 12})
        # axes[1].set_title(
        #     f"Cohen's d Effect Size -- {metric}\n"
        #     f"(0.2=small, 0.5=medium, 0.8=large)")

        # plt.suptitle(
        #     f'Statistical Tests -- {metric} | {strategy_name}',
        #     fontsize=12, fontweight='bold')
        # plt.tight_layout()
        # fname = os.path.join(output_dir,
        #                      f'stat_test_{metric}_{strategy_name}.png')
        # plt.savefig(fname, dpi=300)
        # plt.close()
        # print(f"\n  Saved: {fname}")

    # Save CSVs
    pd.DataFrame(friedman_rows).to_csv(
        os.path.join(output_dir,
                     f'stat_friedman_{strategy_name}.csv'), index=False)
    pd.DataFrame(wilcoxon_rows).to_csv(
        os.path.join(output_dir,
                     f'stat_wilcoxon_{strategy_name}.csv'), index=False)
    print(f"\n  Saved: stat_friedman_{strategy_name}.csv, "
          f"stat_wilcoxon_{strategy_name}.csv")

    _plot_combined_summary(summary_rows, model_names,
                           metric_names, strategy_name, output_dir)


def _plot_combined_summary(summary_rows, model_names,
                           metric_names, strategy_name, output_dir):
    """4-subplot figure: one per metric, p-value + Cohen's d annotated."""
    df_summ  = pd.DataFrame(summary_rows)
    n_models = len(model_names)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for mi, metric in enumerate(metric_names):
        p_matrix = np.ones((n_models, n_models))
        annot    = np.empty((n_models, n_models), dtype=object)
        annot[:] = ''

        sub = df_summ[df_summ['Metric'] == metric]
        for _, row in sub.iterrows():
            iA = model_names.index(row['Model_A'])
            iB = model_names.index(row['Model_B'])
            p  = row['p_value']
            d  = row['Cohens_d']
            ef = row['Effect']
            p_matrix[iA, iB] = p
            p_matrix[iB, iA] = p
            label = f"p={p:.3f}\nd={d:.3f}\n({ef})"
            annot[iA, iB] = label
            annot[iB, iA] = label

        mask = np.eye(n_models, dtype=bool)
        p_df = pd.DataFrame(p_matrix, index=model_names, columns=model_names)
        sns.heatmap(p_df, annot=annot, fmt='',
                    cmap='RdYlGn', vmin=0, vmax=0.1,
                    linewidths=0.8, ax=axes[mi], mask=mask,
                    xticklabels=model_names, yticklabels=model_names,
                    annot_kws={'size': 12})
        axes[mi].set_title(f'{metric}', fontsize=14, fontweight='bold')

    plt.suptitle(
        f'Pairwise Statistical Comparison -- {strategy_name}\n'
        "p-value (Wilcoxon + Bonferroni) & Cohen's d effect size",
        fontsize=13, fontweight='bold')
    plt.tight_layout()
    fname = os.path.join(output_dir, f'stat_summary_{strategy_name}.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Saved: {fname}")


def report_chronological_split(csv_path='resultsnw.csv',
                               output_dir='stat_results'):
    """
    Loads ChronSplit results and prints descriptive statistics only.
    Friedman and Wilcoxon cannot be run because there is only one
    test window (no fold-level variance to compare across).
    Results are saved as a summary CSV for inclusion in papers.
    """
    import os
    print("\nLoading ChronSplit results...")
    results = load_results(csv_path=csv_path, strategy='ChronSplit')

    if len(results) == 0:
        print("  No ChronSplit results found.")
        return

    model_names = list(results.keys())

    print("\n" + "="*65)
    print("  CHRONOLOGICAL SPLIT -- DESCRIPTIVE SUMMARY")
    print("  (Single 80/10/10 split; Friedman/Wilcoxon not applicable)")
    print("="*65)
    print(f"\n  {'Model':12s} | {'MAE':>10s} | {'MSE':>10s} | "
          f"{'RMSE':>10s} | {'R2':>10s}")
    print("  " + "-"*60)

    rows = []
    for m in model_names:
        vals = results[m]   # shape (1, 4) -- single fold = the split
        v    = vals[0]
        print(f"  {m:12s} | {v[0]:10.4f} | {v[1]:10.4f} | "
              f"{v[2]:10.4f} | {v[3]:10.4f}")
        rows.append({
            'Model'   : m,
            'Strategy': 'ChronSplit',
            'MAE'     : round(float(v[0]), 4),
            'MSE'     : round(float(v[1]), 4),
            'RMSE'    : round(float(v[2]), 4),
            'R2'      : round(float(v[3]), 4),
        })

    os.makedirs(output_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        os.path.join(output_dir, 'chronsplit_summary.csv'), index=False)
    print("\n  Saved: chronsplit_summary.csv")
    print("  Note: use walk-forward / blocked CV for significance testing;")
    print("  chronsplit metrics represent the deployment-scenario estimate.")


if __name__ == "__main__":

    # Walk-Forward
    print("Loading WalkForward results...")
    wf_results = load_results(csv_path='resultsnw.csv', strategy='WalkForward')

    if len(wf_results) < 2:
        print("\nNot enough models loaded for WalkForward.")
        print("Check the strategy list printed above.")
    else:
        print(f"\nModels loaded: {list(wf_results.keys())}")
        run_statistical_tests(
            wf_results,
            strategy_name='WalkForward',
            output_dir='stat_results')

    # Blocked CV
    print("\n\nLoading BlockedCV results...")
    bcv_results = load_results(csv_path='resultsnw.csv', strategy='BlockedCV')

    if len(bcv_results) < 2:
        print("\nNot enough models loaded for BlockedCV.")
        print("Check the strategy list printed above.")
    else:
        print(f"\nModels loaded: {list(bcv_results.keys())}")
        run_statistical_tests(
            bcv_results,
            strategy_name='BlockedCV',
            output_dir='stat_results')

    # Chronological Split -- descriptive only
    report_chronological_split(
        csv_path='resultsnw.csv',
        output_dir='stat_results')

# import pandas as pd
# import numpy as np
# from scipy.stats import friedmanchisquare, wilcoxon
# import matplotlib.pyplot as plt
# import seaborn as sns
# import itertools
# import os

# # ─── Load and Clean Results CSV ───────────────────────────────────────────────
# def load_results(csv_path='resultsnw.csv', strategy='WalkForward'):
#     """
#     Reads CSV line by line to handle mixed encodings and
#     mixed row lengths (old 7-col and new 9-col formats).
#     """
#     rows_new = []
#     rows_old = []

#     # Read raw lines with latin-1 to handle ± symbol
#     with open(csv_path, 'r', encoding='latin-1') as f:
#         lines = f.readlines()

#     for line in lines:
#         line = line.strip()
#         if not line:
#             continue

#         # Skip header row if present
#         if line.startswith('Model'):
#             continue

#         # Replace ± with +/- to avoid parsing issues
#         line = line.replace('±', '+/-').replace('\xb1', '+/-')

#         parts = line.split(',')

#         if len(parts) == 9:
#             rows_new.append(parts)
#         elif len(parts) == 7:
#             rows_old.append(parts)
#         else:
#             # Skip malformed rows
#             print(f"  Skipping malformed row ({len(parts)} cols): "
#                   f"{line[:60]}...")
#             continue

#     print(f"  Found {len(rows_new)} new-format rows (9 cols)")
#     print(f"  Found {len(rows_old)} old-format rows (7 cols)")

#     if len(rows_new) == 0:
#         print("\nNo new-format rows found.")
#         print("Only old-format rows available — these have no "
#               "Strategy or Fold columns so statistical tests "
#               "cannot be run.")
#         print("Please rerun all models with the updated main.py "
#               "to generate per-fold results.")
#         return {}

#     # Build DataFrame from new-format rows
#     df_new = pd.DataFrame(rows_new, columns=[
#         'Model', 'Strategy', 'seq_length',
#         'Num_RNN_layers', 'Fold',
#         'mae', 'mse', 'rmse', 'rsquared'])

#     print(f"\n  Strategies found in CSV: "
#           f"{df_new['Strategy'].unique().tolist()}")
#     print(f"  Models found in CSV:     "
#           f"{df_new['Model'].unique().tolist()}")

#     # Filter to requested strategy
#     df_new = df_new[df_new['Strategy'] == strategy]
#     if len(df_new) == 0:
#         print(f"\n  ERROR: No rows found for strategy='{strategy}'.")
#         available = pd.DataFrame(rows_new, columns=[
#             'Model', 'Strategy', 'seq_length',
#             'Num_RNN_layers', 'Fold',
#             'mae', 'mse', 'rmse', 'rsquared'
#         ])['Strategy'].unique().tolist()
#         print(f"  Available strategies: {available}")
#         return {}

#     # Keep only numeric fold rows (drop Mean+/-Std rows)
#     df_new = df_new[pd.to_numeric(
#         df_new['Fold'], errors='coerce').notna()].copy()

#     # Convert to numeric
#     df_new['Fold'] = df_new['Fold'].astype(int)
#     for col in ['mae', 'mse', 'rmse', 'rsquared']:
#         df_new[col] = pd.to_numeric(df_new[col], errors='coerce')

#     df_new = df_new.dropna(subset=['mae', 'mse', 'rmse', 'rsquared'])

#     # Keep most recent run per model/fold if duplicates exist
#     df_new = df_new.drop_duplicates(
#         subset=['Model', 'Fold'], keep='last')

#     # Build result dict
#     all_model_results = {}
#     for model in df_new['Model'].unique():
#         mdf  = df_new[df_new['Model'] == model].sort_values('Fold')
#         vals = mdf[['mae', 'mse', 'rmse',
#                     'rsquared']].values.astype(float)
#         if len(vals) >= 2:
#             all_model_results[model] = vals
#             print(f"  Loaded {model}: {len(vals)} folds | "
#                   f"MAE={vals[:,0].mean():.4f} ± "
#                   f"{vals[:,0].std():.4f}")
#         else:
#             print(f"  Skipped {model}: only {len(vals)} fold(s) "
#                   f"— need at least 2")

#     return all_model_results
# # ─── Statistical Tests ────────────────────────────────────────────────────────
# def run_statistical_tests(all_model_results,
#                           strategy_name='WalkForward',
#                           output_dir='.'):
#     """
#     Runs two statistical tests:
#       1. Friedman Test       — overall difference across all models
#       2. Wilcoxon Signed-Rank — pairwise with Bonferroni correction

#     Parameters
#     ----------
#     all_model_results : dict
#         {model_name: np.array(n_folds, 4)}
#         Columns: [MAE, MSE, RMSE, R2]
#     strategy_name : str
#         Used for plot titles and filenames.
#     output_dir : str
#         Directory to save output files.
#     """
#     os.makedirs(output_dir, exist_ok=True)

#     metric_names = ['MAE', 'MSE', 'RMSE', 'R2']
#     model_names  = list(all_model_results.keys())
#     n_models     = len(model_names)

#     if n_models < 2:
#         print("Need at least 2 models for statistical testing.")
#         return

#     pairs = list(itertools.combinations(model_names, 2))

#     friedman_rows   = []
#     wilcoxon_rows   = []
#     summary_rows    = []

#     print("\n" + "="*65)
#     print(f"  STATISTICAL SIGNIFICANCE TESTS — {strategy_name}")
#     print("="*65)

#     # Print descriptive statistics first
#     print("\n  Descriptive Statistics (Mean ± Std across folds):")
#     print(f"  {'Model':12s} | {'MAE':>18s} | {'MSE':>18s} | "
#           f"{'RMSE':>18s} | {'R²':>18s}")
#     print("  " + "-"*90)
#     for m in model_names:
#         vals = all_model_results[m]
#         stats_str = " | ".join(
#             [f"{vals[:,i].mean():.4f} ± {vals[:,i].std():.4f}"
#              for i in range(4)])
#         print(f"  {m:12s} | {stats_str}")

#     # ── Per-metric tests ──────────────────────────────────────────────────
#     for mi, metric in enumerate(metric_names):

#         scores = {m: all_model_results[m][:, mi]
#                   for m in model_names}

#         print(f"\n{'─'*65}")
#         print(f"  Metric: {metric}")
#         print(f"{'─'*65}")

#         # ══════════════════════════════════════════════════════════════════
#         # TEST 1 — FRIEDMAN TEST
#         # Non-parametric equivalent of one-way repeated-measures ANOVA.
#         # Null hypothesis: all models perform equally.
#         # Requires ≥ 3 models; if only 2, skip to Wilcoxon directly.
#         # ══════════════════════════════════════════════════════════════════
#         print(f"\n  TEST 1: Friedman Test")
#         score_arrays = [scores[m] for m in model_names]

#         if n_models >= 3:
#             # Align fold counts — use minimum folds across models
#             min_folds = min(len(s) for s in score_arrays)
#             score_arrays_aligned = [s[:min_folds] for s in score_arrays]

#             stat, p_friedman = friedmanchisquare(*score_arrays_aligned)
#             sig = "SIGNIFICANT ✓" if p_friedman < 0.05 else "not significant ✗"
#             print(f"  χ² = {stat:.4f},  p = {p_friedman:.4f}  → {sig}")
#             print(f"  Interpretation: "
#                   + ("At least one model performs significantly differently."
#                      if p_friedman < 0.05
#                      else
#                      "No significant overall difference detected across models."))

#             friedman_rows.append({
#                 'Metric':          metric,
#                 'Chi2_statistic':  round(stat, 4),
#                 'p_value':         round(p_friedman, 4),
#                 'Significant':     p_friedman < 0.05,
#                 'Interpretation':  ('Significant difference exists'
#                                     if p_friedman < 0.05
#                                     else 'No significant difference')
#             })
#         else:
#             p_friedman = None
#             print("  Skipped — requires ≥ 3 models "
#                   "(only 2 found; proceed directly to Wilcoxon).")

#         # ══════════════════════════════════════════════════════════════════
#         # TEST 2 — WILCOXON SIGNED-RANK TEST (pairwise + Bonferroni)
#         # Non-parametric pairwise test.
#         # Null hypothesis: two models have equal performance.
#         # Bonferroni correction controls family-wise error rate.
#         # ══════════════════════════════════════════════════════════════════
#         print(f"\n  TEST 2: Wilcoxon Signed-Rank Test (pairwise)")

#         alpha             = 0.05
#         n_comparisons     = len(pairs)
#         alpha_bonferroni  = alpha / n_comparisons
#         print(f"  Bonferroni-corrected α = {alpha:.2f} / {n_comparisons} "
#               f"= {alpha_bonferroni:.4f}")
#         print(f"\n  {'Pair':30s} | {'W':>8s} | {'p':>8s} | "
#               f"{'Sig (corrected)':>16s} | {'Cohen d':>8s} | Effect")
#         print("  " + "-"*90)

#         # Build p-value matrix for heatmap
#         p_matrix = np.ones((n_models, n_models))
#         d_matrix = np.zeros((n_models, n_models))

#         for mA, mB in pairs:
#             iA = model_names.index(mA)
#             iB = model_names.index(mB)
#             a  = scores[mA]
#             b  = scores[mB]

#             # Align lengths
#             min_len = min(len(a), len(b))
#             a, b    = a[:min_len], b[:min_len]

#             # Wilcoxon test
#             if np.all(a == b):
#                 w, p = 0.0, 1.0
#             else:
#                 try:
#                     w, p = wilcoxon(a, b)
#                 except ValueError:
#                     # Happens if all differences are zero
#                     w, p = 0.0, 1.0

#             # Cohen's d effect size
#             pooled_std = np.sqrt(
#                 ((len(a)-1)*a.std()**2 + (len(b)-1)*b.std()**2) /
#                 (len(a) + len(b) - 2 + 1e-10))
#             d = abs(a.mean() - b.mean()) / (pooled_std + 1e-10)

#             if   d < 0.2: effect = "negligible"
#             elif d < 0.5: effect = "small"
#             elif d < 0.8: effect = "medium"
#             else:          effect = "large"

#             p_matrix[iA, iB] = p
#             p_matrix[iB, iA] = p
#             d_matrix[iA, iB] = d
#             d_matrix[iB, iA] = d

#             sig_marker = "YES ✓" if p < alpha_bonferroni else "no"
#             pair_label = f"{mA} vs {mB}"
#             print(f"  {pair_label:30s} | {w:8.2f} | {p:8.4f} | "
#                   f"{sig_marker:>16s} | {d:8.4f} | {effect}")

#             wilcoxon_rows.append({
#                 'Metric':             metric,
#                 'Model_A':            mA,
#                 'Model_B':            mB,
#                 'W_statistic':        round(w, 4),
#                 'p_value':            round(p, 4),
#                 'alpha_bonferroni':   round(alpha_bonferroni, 4),
#                 'Significant':        p < alpha_bonferroni,
#                 'Cohens_d':           round(d, 4),
#                 'Effect_size':        effect
#             })

#             summary_rows.append({
#                 'Metric':    metric,
#                 'Model_A':   mA,
#                 'Model_B':   mB,
#                 'p_value':   round(p, 4),
#                 'Cohens_d':  round(d, 4),
#                 'Effect':    effect,
#                 'Sig':       p < alpha_bonferroni
#             })

#         # ── Heatmaps ──────────────────────────────────────────────────────
#         fig, axes = plt.subplots(1, 2, figsize=(14, 5))

#         # p-value heatmap
#         mask = np.eye(n_models, dtype=bool)
#         p_df = pd.DataFrame(p_matrix,
#                             index=model_names,
#                             columns=model_names)
#         sns.heatmap(p_df, annot=True, fmt='.3f',
#                     cmap='RdYlGn', vmin=0, vmax=0.1,
#                     linewidths=0.5, ax=axes[0], mask=mask,
#                     xticklabels=model_names,
#                     yticklabels=model_names, annot_kws={'size': 10})
#         axes[0].set_title(
#             f'Wilcoxon p-values — {metric}\n'
#             f'(green = p < {alpha_bonferroni:.3f} after Bonferroni)')

#         # Cohen's d heatmap
#         d_df = pd.DataFrame(d_matrix,
#                             index=model_names,
#                             columns=model_names)
#         sns.heatmap(d_df, annot=True, fmt='.3f',
#                     cmap='Blues', vmin=0, vmax=1.0,
#                     linewidths=0.5, ax=axes[1], mask=mask,
#                     xticklabels=model_names,
#                     yticklabels=model_names, annot_kws={'size': 10})
#         axes[1].set_title(
#             f"Cohen's d Effect Size — {metric}\n"
#             f"(0.2=small, 0.5=medium, 0.8=large)")

#         plt.suptitle(
#             f'Statistical Tests — {metric} | {strategy_name}',
#             fontsize=13, fontweight='bold')
#         plt.tight_layout()
#         fname = os.path.join(
#             output_dir,
#             f'stat_test_{metric}_{strategy_name}.png')
#         plt.savefig(fname, dpi=150)
#         plt.close()
#         print(f"\n  Saved: {fname}")

#     # ─── Save CSVs ────────────────────────────────────────────────────────
#     pd.DataFrame(friedman_rows).to_csv(
#         os.path.join(output_dir, 'stat_friedman.csv'), index=False)
#     pd.DataFrame(wilcoxon_rows).to_csv(
#         os.path.join(output_dir, 'stat_wilcoxon.csv'), index=False)
#     print("\n  Saved: stat_friedman.csv, stat_wilcoxon.csv")

#     # ─── Combined Summary Heatmap (all metrics, p-values only) ───────────
#     _plot_combined_summary(summary_rows, model_names,
#                            metric_names, strategy_name, output_dir)


# def _plot_combined_summary(summary_rows, model_names,
#                            metric_names, strategy_name, output_dir):
#     """
#     One figure with 4 subplots (one per metric) showing
#     p-values and effect sizes together as annotated heatmaps.
#     """
#     pairs    = list(itertools.combinations(model_names, 2))
#     df_summ  = pd.DataFrame(summary_rows)
#     n_models = len(model_names)

#     fig, axes = plt.subplots(2, 2, figsize=(14, 10))
#     axes = axes.flatten()

#     for mi, metric in enumerate(metric_names):
#         p_matrix = np.ones((n_models, n_models))
#         annot    = np.empty((n_models, n_models), dtype=object)
#         annot[:]  = ''

#         sub = df_summ[df_summ['Metric'] == metric]
#         for _, row in sub.iterrows():
#             iA = model_names.index(row['Model_A'])
#             iB = model_names.index(row['Model_B'])
#             p  = row['p_value']
#             d  = row['Cohens_d']
#             ef = row['Effect']
#             p_matrix[iA, iB] = p
#             p_matrix[iB, iA] = p
#             label = f"p={p:.3f}\nd={d:.3f}\n({ef})"
#             annot[iA, iB] = label
#             annot[iB, iA] = label

#         mask = np.eye(n_models, dtype=bool)
#         p_df = pd.DataFrame(p_matrix,
#                             index=model_names,
#                             columns=model_names)
#         sns.heatmap(p_df, annot=annot, fmt='',
#                     cmap='RdYlGn', vmin=0, vmax=0.1,
#                     linewidths=0.8, ax=axes[mi], mask=mask,
#                     xticklabels=model_names,
#                     yticklabels=model_names,
#                     annot_kws={'size': 10})
#         axes[mi].set_title(f'{metric}', fontsize=14, fontweight='bold')

#     plt.suptitle(
#         f'Pairwise Statistical Comparison — {strategy_name}\n'
#         f'p-value (Wilcoxon + Bonferroni) & Cohen\'s d effect size',
#         fontsize=13, fontweight='bold')
#     plt.tight_layout()
#     fname = os.path.join(output_dir,
#                          f'stat_summary_{strategy_name}.png')
#     plt.savefig(fname, dpi=150)
#     plt.close()
#     print(f"  Saved: {fname}")



# # ─── Main ─────────────────────────────────────────────────────────────────────
# if __name__ == "__main__":

#     print("Loading WalkForward results...")
#     all_model_results = load_results(
#         csv_path='results.csv',
#         strategy='WalkForward')

#     if len(all_model_results) < 2:
#         print("\nNot enough models loaded.")
#         print("Tip: Check which strategies are available by "
#               "looking at the printed strategies above, then "
#               "change strategy='WalkForward' to match.")
#     else:
#         print(f"\nModels loaded: {list(all_model_results.keys())}")
#         run_statistical_tests(
#             all_model_results,
#             strategy_name='WalkForward',
#             output_dir='stat_results')

#         # Also run BlockedCV if available
#         print("\n\nLoading BlockedCV results...")
#         blocked_results = load_results(
#             csv_path='results.csv',
#             strategy='BlockedCV')
#         if len(blocked_results) >= 2:
#             run_statistical_tests(
#                 blocked_results,
#                 strategy_name='BlockedCV',
#                 output_dir='stat_results')
#         else:
#             print("Skipping BlockedCV — fewer than 2 models available.")