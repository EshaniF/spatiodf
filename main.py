import pandas as pd
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from spationn import ConvBiLSTM, ConvGRU, ConvLSTM, STGAT, STGCN
import torch
from torch_geometric.utils import grid
import argparse
import os
import csv
from scipy import stats
from scipy.stats import wilcoxon, friedmanchisquare
# import scikit_posthocs as sp
import itertools

def main(args):

    # ─── Data Preprocessing ───────────────────────────────────────────────────
    df = pd.read_csv('data.csv')
    df['timetuple'] = list(zip(df.day, df.month, df.year))
    df["date"] = (df['day'].astype(str) + '/' +
                  df['month'].astype(str) + '/' +
                  df['year'].astype(str))
    df['fulldate'] = pd.to_datetime(df['date'], format='%d/%m/%Y')
    df = df.sort_values('fulldate')
    df['Longitude'] = df['Longitude'].replace('', np.nan)
    df.dropna(subset=['Longitude'], inplace=True)
    df['time_diff'] = (df['fulldate'] - df['fulldate'].shift(1)).dt.total_seconds()
    df['time_diff'].fillna(0.0, inplace=True)
    df['time_diff_days'] = df['time_diff'] / (60 * 60 * 24)
    df['Latitude']  = df['Latitude'].astype(float)
    df['Longitude'] = df['Longitude'].astype(float)

    dff = df[['Latitude', 'Longitude', 'fulldate']]
    print(f"Latitude  range: {dff['Latitude'].min():.4f} → {dff['Latitude'].max():.4f}")
    print(f"Longitude range: {dff['Longitude'].min():.4f} → {dff['Longitude'].max():.4f}")

    min_lati, max_lati = 6.5, 7.0
    min_long, max_long = 79.5, 80.0
    grid_size = (2, 2)

    # ─── Grid Helpers ─────────────────────────────────────────────────────────
    def lat_lon_to_grid(lat, lon, grid_size, lat_range, lon_range):
        lat_idx = int((lat - lat_range[0]) / (lat_range[1] - lat_range[0]) * grid_size[0])
        lon_idx = int((lon - lon_range[0]) / (lon_range[1] - lon_range[0]) * grid_size[1])
        return np.clip(lat_idx, 0, grid_size[0]-1), np.clip(lon_idx, 0, grid_size[1]-1)

    def create_grid_sequence(dff, grid_size, lat_range, lon_range):
        timestamps     = dff['fulldate'].unique()
        grid_sequence  = []
        for ts in timestamps:
            g = np.zeros(grid_size)
            for _, row in dff[dff['fulldate'] == ts].iterrows():
                li, lj = lat_lon_to_grid(
                    row['Latitude'], row['Longitude'],
                    grid_size, lat_range, lon_range)
                g[li, lj] += 1
            grid_sequence.append(np.log1p(g))
        return np.array(grid_sequence), timestamps

    grid_sequence, timestamps = create_grid_sequence(
        dff, grid_size, (min_lati, max_lati), (min_long, max_long))

    # Save initial grid visualisation
    plt.figure()
    plt.imshow(grid_sequence[0], cmap="Reds", interpolation="nearest")
    plt.xlabel("Longitude Index"); plt.ylabel("Latitude Index")
    plt.colorbar(label="log(1+count)")
    plt.title("Grid at First Timestamp")
    plt.tight_layout(); plt.savefig('grid.png', dpi=150); plt.close()

    def create_sequences(gs, seq_length):
        return [(gs[i:i+seq_length], gs[i+seq_length])
                for i in range(len(gs) - seq_length)]

    def to_tensor(seqs):
        X = torch.FloatTensor(np.array([s[0] for s in seqs]))
        y = torch.FloatTensor(np.array([s[1] for s in seqs]))
        return X, y

    seq_length = args.seqlen
    numrnnlyrs = args.rnnlayers
    sequences  = create_sequences(grid_sequence, seq_length)
    print(f"\nTotal sequences: {len(sequences)}")

    # ─── Model Factory ────────────────────────────────────────────────────────
    def build_model():
        ic, hc, ks = 1, 32, (2, 2)
        name = args.modelname
        if name == 'cbilstm':
            return ConvBiLSTM(ic, hc, ks, seq_length, grid_size, numrnnlyrs)
        elif name == 'clstm':
            return ConvLSTM(ic, hc, ks, seq_length, grid_size, numrnnlyrs)
        elif name == 'cgru':
            return ConvGRU(ic, hc, ks, seq_length, grid_size, numrnnlyrs)
        elif name in ('stgat', 'stgcn'):
            ei, _ = grid(grid_size[0], grid_size[1])
            if name == 'stgat':
                return STGAT(ic, hc, seq_length, grid_size, ei, numrnnlyrs)
            else:
                return STGCN(ic, hc, seq_length, grid_size, ei, numrnnlyrs)
        else:
            raise ValueError(f"Unknown model: {name}")

    # ─── Metrics ──────────────────────────────────────────────────────────────
    def calculate_metrics(y_true, y_pred):
        yt = y_true.numpy().flatten()
        yp = y_pred.numpy().flatten()
        mae  = np.mean(np.abs(yt - yp))
        mse  = np.mean((yt - yp) ** 2)
        rmse = np.sqrt(mse)
        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - yt.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-10)
        return mae, mse, rmse, r2

    def evaluate_model(model, X_te, y_te):
        model.eval()
        with torch.no_grad():
            yp = model(X_te.unsqueeze(2)).squeeze(1)
        return calculate_metrics(y_te, yp)

    # ─── Core Train Function ───────────────────────────────────────────────────
    def train_one_fold(model, X_tr, y_tr, X_vl, y_vl,
                       epochs=100, label=''):
        """
        Trains model for `epochs` epochs.
        Returns (train_losses, val_losses) — one value per epoch.
        Also plots and saves the train/val loss curve for this fold.
        """
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        tr_losses, vl_losses = [], []

        for epoch in range(epochs):
            # ── train step ──
            model.train()
            optimizer.zero_grad()
            out  = model(X_tr.unsqueeze(2))
            loss = criterion(out, y_tr.unsqueeze(1))
            loss.backward()
            optimizer.step()
            tr_losses.append(loss.item())

            # ── val step ──
            model.eval()
            with torch.no_grad():
                vl_out  = model(X_vl.unsqueeze(2))
                vl_loss = criterion(vl_out, y_vl.unsqueeze(1))
            vl_losses.append(vl_loss.item())

            if epoch % 10 == 0:
                print(f"  {label} | Epoch {epoch:3d}/{epochs} | "
                      f"Train {loss.item():.4f} | Val {vl_loss.item():.4f}")

        # ── Plot train/val loss curve for this fold ──
        safe_label = label.replace(' ', '_').replace('/', '-')
        plt.figure(figsize=(8, 4))
        plt.plot(tr_losses, label='Train Loss',      color='steelblue')
        plt.plot(vl_losses, label='Validation Loss', color='tomato',
                 linestyle='--')
        plt.xlabel('Epoch'); plt.ylabel('MSE Loss')
        plt.title(f'Train / Validation Loss — {label}')
        plt.legend(); plt.tight_layout()
        plt.savefig(f'loss_curve_{safe_label}.png', dpi=150)
        plt.close()

        return tr_losses, vl_losses

    # ══════════════════════════════════════════════════════════════════════════
    # VALIDATION STRATEGY 1 — Chronological 80/20 Split
    # ══════════════════════════════════════════════════════════════════════════
    def chronological_split(sequences, epochs=100):
        print("\n" + "="*60)
        print("STRATEGY 1 — Chronological Train / Test Split")
        print("="*60)

        split      = int(len(sequences) * 0.80)
        train_seqs = sequences[:split]
        test_seqs  = sequences[split:]

        # Hold out last 10 % of train as validation
        val_split  = int(len(train_seqs) * 0.90)
        val_seqs   = train_seqs[val_split:]
        train_seqs = train_seqs[:val_split]

        X_tr, y_tr = to_tensor(train_seqs)
        X_vl, y_vl = to_tensor(val_seqs)
        X_te, y_te = to_tensor(test_seqs)

        print(f"  Train: {len(train_seqs)} | Val: {len(val_seqs)} | Test: {len(test_seqs)}")

        model = build_model()
        tr_l, vl_l = train_one_fold(
            model, X_tr, y_tr, X_vl, y_vl,
            epochs=epochs, label='Chrono_Split')

        mae, mse, rmse, r2 = evaluate_model(model, X_te, y_te)
        print(f"\n  ► Chrono Split Results | "
              f"MAE={mae:.4f} | MSE={mse:.4f} | RMSE={rmse:.4f} | R²={r2:.4f}")

        # Prediction vs ground-truth heatmap
        _save_pred_heatmap(model, X_te, y_te, tag='chrono_split')

        return model, (mae, mse, rmse, r2), tr_l, vl_l

    # ══════════════════════════════════════════════════════════════════════════
    # VALIDATION STRATEGY 2 — Walk-Forward (Rolling) Validation
    # ══════════════════════════════════════════════════════════════════════════
    def walk_forward_validation(sequences, n_splits=5, epochs=100):
        """
        Fold diagram (n_splits = 5):

        Fold 1: [===Train===|=Val=|Test |     |     |     ]
        Fold 2: [===Train========|=Val=|Test |     |     ]
        Fold 3: [===Train=============|=Val=|Test |     ]
        Fold 4: [===Train==================|=Val=|Test ]
        Fold 5: [===Train=======================|=Val=|Test]

        Training window expands each fold.
        Test window is always the block immediately after val.
        No future data ever enters training.
        """
        print("\n" + "="*60)
        print(f"STRATEGY 2 — Walk-Forward Validation  ({n_splits} folds)")
        print("="*60)

        total     = len(sequences)
        min_train = int(total * 0.50)          # first fold uses 50 % as train
        remaining = total - min_train
        fold_size = max(1, remaining // (n_splits + 1))

        fold_results     = []
        all_tr_losses    = []
        all_vl_losses    = []

        for fold in range(1, n_splits + 1):
            train_end = min_train + (fold - 1) * fold_size
            val_end   = train_end + fold_size
            test_end  = val_end   + fold_size

            if test_end > total:
                print(f"  Fold {fold}: insufficient data — skipping.")
                break

            train_seqs = sequences[:train_end]
            val_seqs   = sequences[train_end:val_end]
            test_seqs  = sequences[val_end:test_end]

            X_tr, y_tr = to_tensor(train_seqs)
            X_vl, y_vl = to_tensor(val_seqs)
            X_te, y_te = to_tensor(test_seqs)

            print(f"\n  Fold {fold}: "
                  f"Train={len(train_seqs)} | Val={len(val_seqs)} | "
                  f"Test={len(test_seqs)}")

            model = build_model()
            tr_l, vl_l = train_one_fold(
                model, X_tr, y_tr, X_vl, y_vl,
                epochs=epochs, label=f'WalkFwd_Fold{fold}')

            all_tr_losses.append(tr_l)
            all_vl_losses.append(vl_l)

            mae, mse, rmse, r2 = evaluate_model(model, X_te, y_te)
            fold_results.append((mae, mse, rmse, r2))
            print(f"  ► Fold {fold} | MAE={mae:.4f} | MSE={mse:.4f} | "
                  f"RMSE={rmse:.4f} | R²={r2:.4f}")

            _save_pred_heatmap(model, X_te, y_te,
                               tag=f'walkfwd_fold{fold}')

        fold_results = np.array(fold_results)
        _print_summary("Walk-Forward", fold_results)
        _plot_metrics_per_fold(fold_results, "Walk-Forward")
        # _plot_all_loss_curves(all_tr_losses, all_vl_losses, "WalkFwd")

        return fold_results

    # ══════════════════════════════════════════════════════════════════════════
    # VALIDATION STRATEGY 3 — Blocked Time-Series Cross-Validation
    # ══════════════════════════════════════════════════════════════════════════
    def blocked_cv(sequences, n_blocks=5, epochs=100):
        """
        Splits the full timeline into n_blocks contiguous blocks.
        Each iteration uses one block as test, the preceding blocks as train,
        and the last 10 % of that train window as validation.

        Block layout (n_blocks = 5):

        Fold 1: [Test | Blk2 | Blk3 | Blk4 | Blk5]   ← not used (no prior train)
        Fold 2: [Blk1 | Test | Blk3 | Blk4 | Blk5]   Train=Blk1
        Fold 3: [Blk1 | Blk2 | Test | Blk4 | Blk5]   Train=Blk1+2
        Fold 4: [Blk1 | Blk2 | Blk3 | Test | Blk5]   Train=Blk1+2+3
        Fold 5: [Blk1 | Blk2 | Blk3 | Blk4 | Test]   Train=Blk1+2+3+4
        """
        print("\n" + "="*60)
        print(f"STRATEGY 3 — Blocked Time-Series CV  ({n_blocks} blocks)")
        print("="*60)

        total      = len(sequences)
        block_size = total // n_blocks
        blocks     = [sequences[i*block_size:(i+1)*block_size]
                      for i in range(n_blocks)]
        # Remainder goes into the last block
        if total % n_blocks:
            blocks[-1] = sequences[(n_blocks-1)*block_size:]

        fold_results  = []
        all_tr_losses = []
        all_vl_losses = []

        # Start from fold index 1 so there is always at least one train block
        for test_block_idx in range(1, n_blocks):
            test_seqs  = blocks[test_block_idx]
            train_seqs = []
            for b in range(test_block_idx):          # all preceding blocks
                train_seqs.extend(blocks[b])

            # Hold out last 10 % of train as val
            val_split  = int(len(train_seqs) * 0.90)
            val_seqs   = train_seqs[val_split:]
            train_seqs = train_seqs[:val_split]

            X_tr, y_tr = to_tensor(train_seqs)
            X_vl, y_vl = to_tensor(val_seqs)
            X_te, y_te = to_tensor(test_seqs)

            fold_label = f"Blocked_Fold{test_block_idx}"
            print(f"\n  Block fold {test_block_idx}: "
                  f"Train={len(train_seqs)} | Val={len(val_seqs)} | "
                  f"Test (block {test_block_idx})={len(test_seqs)}")

            model = build_model()
            tr_l, vl_l = train_one_fold(
                model, X_tr, y_tr, X_vl, y_vl,
                epochs=epochs, label=fold_label)

            all_tr_losses.append(tr_l)
            all_vl_losses.append(vl_l)

            mae, mse, rmse, r2 = evaluate_model(model, X_te, y_te)
            fold_results.append((mae, mse, rmse, r2))
            print(f"  ► Block fold {test_block_idx} | "
                  f"MAE={mae:.4f} | MSE={mse:.4f} | "
                  f"RMSE={rmse:.4f} | R²={r2:.4f}")

            _save_pred_heatmap(model, X_te, y_te,
                               tag=f'blocked_fold{test_block_idx}')

        fold_results = np.array(fold_results)
        _print_summary("Blocked CV", fold_results)
        _plot_metrics_per_fold(fold_results, "Blocked-CV")
        # _plot_all_loss_curves(all_tr_losses, all_vl_losses, "BlockedCV")

        return fold_results

    # ─── Shared Plot / Print Utilities ────────────────────────────────────────
    def _save_pred_heatmap(model, X_te, y_te, tag=''):
        model.eval()
        with torch.no_grad():
            pred = model(X_te[0].unsqueeze(0).unsqueeze(2))
            pred = pred.squeeze(0).squeeze(0).numpy()
        gt = y_te[0].numpy()

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, data, title in zip(axes,
                                   [gt, pred],
                                   ['Ground Truth', 'Prediction']):
            im = ax.imshow(data, cmap='Reds')
            ax.set_title(f'{title} [{tag}]')
            plt.colorbar(im, ax=ax)
        # plt.tight_layout()
        # plt.savefig(f'prediction_{tag}.png', dpi=150)
        # plt.close()

    def _print_summary(name, results):
        metrics = ['MAE', 'MSE', 'RMSE', 'R²']
        print(f"\n{'─'*50}")
        print(f"  Summary — {name}  "
              f"({results.shape[0]} folds)")
        print(f"{'─'*50}")
        for i, m in enumerate(metrics):
            print(f"  {m:6s}: {results[:,i].mean():.4f} "
                  f"± {results[:,i].std():.4f}")

    def _plot_metrics_per_fold(results, strategy_name):
        """Bar chart of each metric across folds with mean line."""
        metrics = ['MAE', 'MSE', 'RMSE', 'R²']
        colors  = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
        n_folds = results.shape[0]
        fold_labels = [f'Fold {i+1}' for i in range(n_folds)]

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            axes[i].bar(fold_labels, results[:, i],
                        color=color, alpha=0.8, edgecolor='black')
            axes[i].axhline(results[:, i].mean(), color='black',
                            linestyle='--', linewidth=1.2,
                            label=f'Mean={results[:,i].mean():.4f}')
            axes[i].set_title(metric)
            axes[i].set_xlabel('Fold')
            axes[i].legend(fontsize=8)
            axes[i].tick_params(axis='x', rotation=30)

        safe = strategy_name.replace(' ', '_')
        # plt.suptitle(f'{strategy_name} — Metrics per Fold | '
        #              f'{args.modelname.upper()}',
        #              fontsize=12, fontweight='bold')
        # plt.tight_layout()
        # # plt.savefig(f'metrics_per_fold_{safe}.png', dpi=150)
        # plt.close()
        # print(f"  Saved: metrics_per_fold_{safe}.png")

    def _plot_all_loss_curves(all_tr, all_vl, strategy_tag):
        """
        One subplot per fold showing train vs val loss.
        All subplots share the same y-axis for easy comparison.
        """
        n = len(all_tr)
        fig, axes = plt.subplots(1, n, figsize=(5*n, 4), sharey=True)
        if n == 1:
            axes = [axes]
        for i, (tr, vl) in enumerate(zip(all_tr, all_vl)):
            axes[i].plot(tr, label='Train',      color='steelblue')
            axes[i].plot(vl, label='Validation', color='tomato',
                         linestyle='--')
            axes[i].set_title(f'Fold {i+1}')
            axes[i].set_xlabel('Epoch')
            if i == 0:
                axes[i].set_ylabel('MSE Loss')
            axes[i].legend(fontsize=8)

        plt.suptitle(f'Train / Val Loss Curves — {strategy_tag} | '
                     f'{args.modelname.upper()}',
                     fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'loss_curves_{strategy_tag}.png', dpi=150)
        plt.close()
        print(f"  Saved: loss_curves_{strategy_tag}.png")

    def _plot_summary_bar(all_results_dict):
        """
        Side-by-side mean±std bar chart comparing all three strategies.
        """
        metrics = ['MAE', 'MSE', 'RMSE', 'R²']
        strategy_names = list(all_results_dict.keys())
        x = np.arange(len(metrics))
        width = 0.25
        colors = ['#4C72B0', '#DD8452', '#55A868']

        fig, ax = plt.subplots(figsize=(12, 5))
        for i, (sname, color) in enumerate(zip(strategy_names, colors)):
            res    = all_results_dict[sname]
            means  = res.mean(axis=0)
            stds   = res.std(axis=0)
            bars   = ax.bar(x + i*width, means, width,
                            yerr=stds, capsize=5,
                            label=sname, color=color,
                            alpha=0.85, edgecolor='black')
            for bar, m, s in zip(bars, means, stds):
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + s + 0.002,
                        f'{m:.3f}', ha='center', va='bottom',
                        fontsize=7)

        ax.set_xticks(x + width)
        ax.set_xticklabels(metrics, fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(f'Validation Strategy Comparison — '
                     f'{args.modelname.upper()}',
                     fontsize=13, fontweight='bold')
        ax.legend()
        plt.tight_layout()
        plt.savefig('summary_all_strategies.png', dpi=150)
        plt.close()
        print("  Saved: summary_all_strategies.png")

    # ─── Save Results to CSV ──────────────────────────────────────────────────
    def save_results_csv(strategy, fold_results):
        filename   = 'results.csv'
        file_exists = os.path.isfile(filename)
        fieldnames = ['Model', 'Strategy', 'seq_length',
                      'Num_RNN_layers', 'Fold',
                      'mae', 'mse', 'rmse', 'rsquared']

        with open(filename, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()

            for fi, (mae, mse, rmse, r2) in enumerate(fold_results, 1):
                writer.writerow({
                    'Model':          args.modelname,
                    'Strategy':       strategy,
                    'seq_length':     args.seqlen,
                    'Num_RNN_layers': args.rnnlayers,
                    'Fold':           fi,
                    'mae':            round(float(mae),  4),
                    'mse':            round(float(mse),  4),
                    'rmse':           round(float(rmse), 4),
                    'rsquared':       round(float(r2),   4),
                })

            # Summary row
            means = fold_results.mean(axis=0)
            stds  = fold_results.std(axis=0)
            writer.writerow({
                'Model':          args.modelname,
                'Strategy':       strategy,
                'seq_length':     args.seqlen,
                'Num_RNN_layers': args.rnnlayers,
                'Fold':           'Mean±Std',
                'mae':            f"{means[0]:.4f}±{stds[0]:.4f}",
                'mse':            f"{means[1]:.4f}±{stds[1]:.4f}",
                'rmse':           f"{means[2]:.4f}±{stds[2]:.4f}",
                'rsquared':       f"{means[3]:.4f}±{stds[3]:.4f}",
            })
        print(f"  Results appended to {filename}")

    def run_statistical_tests(all_model_results, metric_names=None):
        """
        all_model_results: dict of
            {model_name: np.array of shape (n_folds, 4)}
            where 4 columns = [MAE, MSE, RMSE, R2]
        
        Runs:
        1. Friedman test across all models
        2. Wilcoxon signed-rank pairwise tests
        # 3. Nemenyi post-hoc test
        4. Effect size (Cohen's d) for each pair
        Saves plots and a CSV summary.
        """
        if metric_names is None:
            metric_names = ['MAE', 'MSE', 'RMSE', 'R2']

        model_names = list(all_model_results.keys())
        n_metrics   = len(metric_names)

        print("\n" + "="*60)
        print("STATISTICAL SIGNIFICANCE TESTING")
        print("="*60)

        # ── storage for all results ──
        friedman_rows  = []   # for CSV
        wilcoxon_rows  = []
        effectsize_rows= []

        for mi, metric in enumerate(metric_names):

            # Collect per-fold scores for this metric across all models
            # scores[model] = 1-D array of length n_folds
            scores = {m: all_model_results[m][:, mi]
                    for m in model_names}

            print(f"\n{'─'*50}")
            print(f"  Metric: {metric}")
            print(f"{'─'*50}")
            for m, v in scores.items():
                print(f"  {m:12s}: {v.mean():.4f} ± {v.std():.4f}")

            # ══════════════════════════════════════════════════════
            # 1. FRIEDMAN TEST
            # ══════════════════════════════════════════════════════
            score_arrays = [scores[m] for m in model_names]

            # Friedman requires ≥ 3 groups; fall back to Wilcoxon if only 2
            if len(model_names) >= 3:
                stat, p_friedman = friedmanchisquare(*score_arrays)
                sig = "✓ SIGNIFICANT" if p_friedman < 0.05 else "✗ not significant"
                print(f"\n  Friedman Test → χ²={stat:.4f}, p={p_friedman:.4f}  {sig}")
                friedman_rows.append({
                    'Metric': metric,
                    'Friedman_stat': round(stat, 4),
                    'Friedman_p':    round(p_friedman, 4),
                    'Significant':   p_friedman < 0.05
                })
            else:
                p_friedman = None
                print("\n  (Fewer than 3 models — Friedman test skipped)")

            # ══════════════════════════════════════════════════════
            # 2. WILCOXON SIGNED-RANK TEST (pairwise)
            # ══════════════════════════════════════════════════════
            pairs        = list(itertools.combinations(model_names, 2))
            p_matrix     = np.ones((len(model_names), len(model_names)))
            p_values_raw = {}

            print(f"\n  Wilcoxon Signed-Rank (pairwise, Bonferroni corrected):")
            alpha         = 0.05
            n_comparisons = len(pairs)
            alpha_corrected = alpha / n_comparisons   # Bonferroni correction

            for mA, mB in pairs:
                iA = model_names.index(mA)
                iB = model_names.index(mB)
                a, b = scores[mA], scores[mB]

                # Wilcoxon requires non-identical arrays
                if np.all(a == b):
                    p = 1.0
                    w = 0.0
                else:
                    try:
                        w, p = wilcoxon(a, b)
                    except ValueError:
                        w, p = 0.0, 1.0

                p_matrix[iA, iB] = p
                p_matrix[iB, iA] = p
                p_values_raw[(mA, mB)] = p

                sig_marker = ("*"  if p < alpha_corrected else
                            "(~)" if p < alpha          else "")
                print(f"    {mA:12s} vs {mB:12s} | "
                    f"W={w:.2f}, p={p:.4f} "
                    f"(α_bonf={alpha_corrected:.4f}) {sig_marker}")

                wilcoxon_rows.append({
                    'Metric':        metric,
                    'Model_A':       mA,
                    'Model_B':       mB,
                    'W_statistic':   round(w, 4),
                    'p_value':       round(p, 4),
                    'p_bonferroni':  round(alpha_corrected, 4),
                    'Significant':   p < alpha_corrected
                })

            # # ══════════════════════════════════════════════════════
            # # 3. NEMENYI POST-HOC TEST
            # # ══════════════════════════════════════════════════════
            # if len(model_names) >= 3:
            #     try:
            #         # Build matrix: rows=folds, cols=models
            #         data_matrix = np.column_stack(score_arrays)
            #         nemenyi_p   = sp.posthoc_nemenyi_friedman(data_matrix)
            #         nemenyi_p.columns = model_names
            #         nemenyi_p.index   = model_names

            #         print(f"\n  Nemenyi Post-Hoc p-values ({metric}):")
            #         print(nemenyi_p.round(4).to_string())

            #         # Save Nemenyi heatmap
            #         fig, ax = plt.subplots(figsize=(7, 5))
            #         mask = np.eye(len(model_names), dtype=bool)
            #         sns.heatmap(
            #             nemenyi_p, annot=True, fmt='.3f',
            #             cmap='RdYlGn_r', vmin=0, vmax=1,
            #             linewidths=0.5, ax=ax,
            #             mask=mask,
            #             xticklabels=model_names,
            #             yticklabels=model_names
            #         )
            #         ax.set_title(f'Nemenyi Post-Hoc p-values — {metric}\n'
            #                     f'(green = significant difference, '
            #                     f'red = no significant difference)')
            #         plt.tight_layout()
            #         plt.savefig(f'nemenyi_{metric}.png', dpi=150)
            #         plt.close()
            #         print(f"  Saved: nemenyi_{metric}.png")
            #     except Exception as e:
            #         print(f"  Nemenyi test failed: {e}")

            # ══════════════════════════════════════════════════════
            # 4. EFFECT SIZE — Cohen's d (pairwise)
            # ══════════════════════════════════════════════════════
            print(f"\n  Cohen's d effect size ({metric}):")
            for mA, mB in pairs:
                a, b = scores[mA], scores[mB]
                pooled_std = np.sqrt(
                    ((len(a)-1)*a.std()**2 + (len(b)-1)*b.std()**2) /
                    (len(a) + len(b) - 2) + 1e-10)
                d = abs(a.mean() - b.mean()) / pooled_std

                # Interpret effect size
                if   d < 0.2:  interp = "negligible"
                elif d < 0.5:  interp = "small"
                elif d < 0.8:  interp = "medium"
                else:           interp = "large"

                print(f"    {mA:12s} vs {mB:12s} | d={d:.4f} ({interp})")
                effectsize_rows.append({
                    'Metric':      metric,
                    'Model_A':     mA,
                    'Model_B':     mB,
                    'Cohens_d':    round(d, 4),
                    'Interpretation': interp
                })

            # ══════════════════════════════════════════════════════
            # 5. WILCOXON p-VALUE HEATMAP
            # ══════════════════════════════════════════════════════
            fig, ax = plt.subplots(figsize=(7, 5))
            p_df = pd.DataFrame(p_matrix,
                                index=model_names,
                                columns=model_names)
            mask = np.eye(len(model_names), dtype=bool)
            sns.heatmap(
                p_df, annot=True, fmt='.3f',
                cmap='RdYlGn_r', vmin=0, vmax=1,
                linewidths=0.5, ax=ax, mask=mask,
                xticklabels=model_names,
                yticklabels=model_names
            )
            ax.set_title(f'Wilcoxon p-values — {metric}\n'
                        f'(green = significant p<{alpha_corrected:.3f} '
                        f'after Bonferroni correction)')
            plt.tight_layout()
            plt.savefig(f'wilcoxon_pvalues_{metric}.png', dpi=150)
            plt.close()
            print(f"  Saved: wilcoxon_pvalues_{metric}.png")

        # ─── Save all statistical results to CSV ──────────────────────────────
        pd.DataFrame(friedman_rows).to_csv(
            'stat_friedman.csv', index=False)
        pd.DataFrame(wilcoxon_rows).to_csv(
            'stat_wilcoxon.csv', index=False)
        pd.DataFrame(effectsize_rows).to_csv(
            'stat_effectsize.csv', index=False)
        print("\n  Saved: stat_friedman.csv, "
            "stat_wilcoxon.csv, stat_effectsize.csv")

        # ─── Critical Difference Diagram (CD diagram) ─────────────────────────
        _plot_cd_diagram(all_model_results, metric_names)


    def _plot_cd_diagram(all_model_results, metric_names):
        """
        Plots average rank of each model across folds for each metric.
        Lower rank = better performance (for error metrics MAE/MSE/RMSE).
        Higher rank = better performance (for R²).
        """
        model_names = list(all_model_results.keys())
        n_folds     = next(iter(all_model_results.values())).shape[0]

        fig, axes = plt.subplots(1, len(metric_names),
                                figsize=(5 * len(metric_names), 5))
        if len(metric_names) == 1:
            axes = [axes]

        for mi, metric in enumerate(metric_names):
            # Stack scores: shape (n_folds, n_models)
            scores_matrix = np.column_stack(
                [all_model_results[m][:, mi] for m in model_names])

            # Rank models per fold (rank 1 = best)
            # For R² higher is better → reverse rank
            ascending = (metric != 'R2')
            ranked = np.apply_along_axis(
                lambda x: stats.rankdata(x if ascending
                                        else -x),
                axis=1, arr=scores_matrix)

            avg_ranks = ranked.mean(axis=0)

            axes[mi].barh(model_names, avg_ranks,
                        color='steelblue', alpha=0.8,
                        edgecolor='black')
            axes[mi].set_xlim(0, len(model_names) + 0.5)
            axes[mi].axvline(1, color='green', linestyle='--',
                            linewidth=1, label='Best Rank')
            axes[mi].set_title(f'Avg Rank — {metric}\n'
                            f'(lower = better'
                            f'{" except R²" if metric=="R2" else ""})')
            axes[mi].set_xlabel('Average Rank across Folds')
            for j, (name, rank) in enumerate(
                    zip(model_names, avg_ranks)):
                axes[mi].text(rank + 0.05, j,
                            f'{rank:.2f}', va='center', fontsize=9)

        plt.suptitle(f'Model Average Ranks across Folds',
                    fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig('cd_diagram_avg_ranks.png', dpi=150)
        plt.close()
        print("  Saved: cd_diagram_avg_ranks.png")

    # ══════════════════════════════════════════════════════════════════════════
    # RUN ALL THREE STRATEGIES
    # ══════════════════════════════════════════════════════════════════════════
    epochs = 100

    # 1. Chronological split
    _, chrono_result, _, _ = chronological_split(sequences, epochs=epochs)
    chrono_arr = np.array([chrono_result])   # shape (1, 4) for uniform handling
    save_results_csv('Chronological', chrono_arr)

    # 2. Walk-forward validation
    wf_results = walk_forward_validation(sequences, n_splits=5, epochs=epochs)
    save_results_csv('WalkForward', wf_results)

    # 3. Blocked cross-validation
    bc_results = blocked_cv(sequences, n_blocks=5, epochs=epochs)
    save_results_csv('BlockedCV', bc_results)

    # ─── Combined Summary Plot ─────────────────────────────────────────────
    _plot_summary_bar({
        'Chronological': chrono_arr,
        'Walk-Forward':  wf_results,
        'Blocked CV':    bc_results,
    })

    # ══════════════════════════════════════════════════════════════════════════
    # FUTURE FORECAST — retrain on all data then forecast 20 steps
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("FINAL MODEL — Retrain on full data → 20-step forecast")
    print("="*60)

    val_split_final = int(len(sequences) * 0.90)
    X_all, y_all    = to_tensor(sequences[:val_split_final])
    X_vf,  y_vf     = to_tensor(sequences[val_split_final:])

    final_model = build_model()
    train_one_fold(final_model, X_all, y_all, X_vf, y_vf,
                   epochs=epochs, label='Final_Full')

    X_full, y_full = to_tensor(sequences)

    def forecast_future(model, X_start, steps=20):
        model.eval()
        preds, cur = [], X_start.unsqueeze(0)
        with torch.no_grad():
            for _ in range(steps):
                p = model(cur.unsqueeze(2))
                preds.append(p.squeeze(0).squeeze(0).numpy())
                cur = torch.cat([cur[:, 1:, ...], p], dim=1)
        return np.array(preds)

    future_preds = forecast_future(final_model, X_full[-1], steps=20)
    y_actual     = [y_full[i].numpy()
                    for i in range(min(20, len(y_full)))]

    plt.figure(figsize=(10, 5))
    plt.plot([np.mean(y) for y in y_actual],
             label='Actual', marker='o', color='steelblue')
    plt.plot([np.mean(y) for y in future_preds],
             label=f'Predicted ({args.modelname.upper()})',
             marker='x', color='tomato', linestyle='--')
    plt.xlabel('Time Steps'); plt.ylabel('Grid Occupancy (Mean)')
    plt.title(f'Actual vs Predicted — 20 Steps Ahead | '
              f'{args.modelname.upper()}')
    plt.legend(); plt.tight_layout()
    plt.savefig('actualvspredicted.png', dpi=150)
    plt.close()
    print("Saved: actualvspredicted.png")

    


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Arguments for STNN')
    parser.add_argument('--modelname',
                        choices=['clstm', 'cgru', 'cbilstm', 'stgcn', 'stgat'],
                        required=True,
                        help='Model architecture choice')
    parser.add_argument('--seqlen',    type=int, default=7,
                        help='Sequence length')
    parser.add_argument('--rnnlayers', type=int, default=2,
                        help='Number of RNN layers')
    args = parser.parse_args()
    main(args)