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

SEEDS = [42, 123, 456, 789, 1011]   # 5 independent runs per fold

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)

def main(args):

    # Data Preprocessing ───────────────────────────────────────────────────
    df = pd.read_csv('data.csv')
    df["date"] = (df['day'].astype(str) + '/' +
                  df['month'].astype(str) + '/' +
                  df['year'].astype(str))
    df['fulldate'] = pd.to_datetime(df['date'], format='%d/%m/%Y')
    df = df.sort_values('fulldate')
    df['Longitude'] = df['Longitude'].replace('', np.nan)
    df.dropna(subset=['Longitude'], inplace=True)
    df['Latitude']  = df['Latitude'].astype(float)
    df['Longitude'] = df['Longitude'].astype(float)

    dff = df[['Latitude', 'Longitude', 'fulldate']]

    min_lati, max_lati = 6.5, 7.0
    min_long, max_long = 79.5, 80.0
    grid_size = (2, 2)

    # Grid Helpers ─────────────────────────────────────────────────────────
    def lat_lon_to_grid(lat, lon, grid_size, lat_range, lon_range):
        lat_idx = int((lat - lat_range[0]) /
                      (lat_range[1] - lat_range[0]) * grid_size[0])
        lon_idx = int((lon - lon_range[0]) /
                      (lon_range[1] - lon_range[0]) * grid_size[1])
        return (np.clip(lat_idx, 0, grid_size[0]-1),
                np.clip(lon_idx, 0, grid_size[1]-1))

    def create_grid_sequence(dff, grid_size, lat_range, lon_range):
        timestamps    = dff['fulldate'].unique()
        grid_sequence = []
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
    print(f"Total sequences: {len(sequences)}")

    # Model ────────────────────────────────────────────────────────────────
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

    # Metrics ──────────────────────────────────────────────────────────────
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

    # Train ────────────────────────────────────────────────────────────────
    SAVE_LOSS_CURVE_MODELS = {'clstm', 'cgru', 'cbilstm', 'stgat'}

    def train_one_fold(model, X_tr, y_tr, X_vl, y_vl,
                       epochs=100, label='', modelname=args.modelname):
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        tr_losses, vl_losses = [], []

        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            out  = model(X_tr.unsqueeze(2))
            loss = criterion(out, y_tr.unsqueeze(1))
            loss.backward()
            optimizer.step()
            tr_losses.append(loss.item())

            model.eval()
            with torch.no_grad():
                vl_loss = criterion(
                    model(X_vl.unsqueeze(2)),
                    y_vl.unsqueeze(1))
            vl_losses.append(vl_loss.item())

            if epoch % 10 == 0:
                print(f"    {label} | Epoch {epoch:3d} | "
                      f"Train {loss.item():.4f} | "
                      f"Val {vl_loss.item():.4f}")

        # if modelname in SAVE_LOSS_CURVE_MODELS:
        #     safe_label = label.replace(' ', '_').replace('/', '-')
        #     plt.figure(figsize=(8, 4))
        #     plt.plot(tr_losses, label='Train Loss',
        #              color='steelblue', linewidth=1.5)
        #     plt.plot(vl_losses, label='Validation Loss',
        #              color='tomato', linestyle='--', linewidth=1.5)
        #     plt.xlabel('Epoch')
        #     plt.ylabel('MSE Loss')
        #     plt.title(f'MSE Loss — {modelname.upper()}\n{label}')
        #     plt.legend()
        #     plt.tight_layout()
        #     fname = f'loss_curve_{modelname}_{safe_label}.png'
        #     plt.savefig(fname, dpi=150)
        #     plt.close()
        #     print(f"  Saved: {fname}")

        return tr_losses, vl_losses


    # WALK-FORWARD VALIDATION

    def walk_forward_validation_multiseed(sequences,
                                          n_splits=5,
                                          epochs=100,
                                          seeds=SEEDS):
        print("\n" + "="*60)
        print(f"Walk-Forward Validation | {n_splits} folds | "
              f"{len(seeds)} seeds per fold")
        print("="*60)

        total     = len(sequences)
        min_train = int(total * 0.50)
        remaining = total - min_train
        fold_size = max(1, remaining // (n_splits + 1))

        fold_results     = []
        detailed_results = []

        for fold in range(1, n_splits + 1):
            train_end = min_train + (fold - 1) * fold_size
            val_end   = train_end + fold_size
            test_end  = val_end   + fold_size

            if test_end > total:
                print(f"Fold {fold}: insufficient data — skipping.")
                break

            train_seqs = sequences[:train_end]
            val_seqs   = sequences[train_end:val_end]
            test_seqs  = sequences[val_end:test_end]

            X_tr, y_tr = to_tensor(train_seqs)
            X_vl, y_vl = to_tensor(val_seqs)
            X_te, y_te = to_tensor(test_seqs)

            print(f"\nFold {fold}: "
                  f"Train={len(train_seqs)} | "
                  f"Val={len(val_seqs)} | "
                  f"Test={len(test_seqs)}")

            seed_results = []

            for seed in seeds:
                print(f"  ► Seed {seed}")
                set_seed(seed)
                model = build_model()

                train_one_fold(
                    model, X_tr, y_tr, X_vl, y_vl,
                    epochs=epochs,
                    label=f'WF_Fold{fold}_Seed{seed}',
                    modelname=args.modelname)

                mae, mse, rmse, r2 = evaluate_model(model, X_te, y_te)
                seed_results.append([mae, mse, rmse, r2])
                print(f"    MAE={mae:.4f} | MSE={mse:.4f} | "
                      f"RMSE={rmse:.4f} | R²={r2:.4f}")

            seed_results = np.array(seed_results)
            fold_mean    = seed_results.mean(axis=0)
            fold_std     = seed_results.std(axis=0)
            fold_results.append(fold_mean)
            detailed_results.append(seed_results)

            print(f"\n  Fold {fold} Summary (mean ± std across seeds):")
            for i, m in enumerate(['MAE', 'MSE', 'RMSE', 'R²']):
                print(f"    {m}: {fold_mean[i]:.4f} ± {fold_std[i]:.4f}")

        fold_results = np.array(fold_results)

        print(f"\n{'─'*50}")
        print(f"Walk-Forward Final — {args.modelname.upper()} "
              f"(mean ± std across {len(fold_results)} folds)")
        print(f"{'─'*50}")
        for i, m in enumerate(['MAE', 'MSE', 'RMSE', 'R²']):
            print(f"  {m}: {fold_results[:,i].mean():.4f} ± "
                  f"{fold_results[:,i].std():.4f}")

        return fold_results, detailed_results


    # BLOCKED CV

    def blocked_cv_multiseed(sequences,
                             n_splits=5,
                             epochs=100,
                             seeds=SEEDS):
        print("\n" + "="*60)
        print(f"Blocked CV | {n_splits} folds | "
              f"{len(seeds)} seeds per fold")
        print("="*60)

        total     = len(sequences)
        fold_size = total // n_splits

        if fold_size < 3:
            print("Not enough data for Blocked CV with "
                  f"{n_splits} splits — skipping.")
            return np.array([]), []

        fold_results     = []
        detailed_results = []

        for fold in range(n_splits):
            # Test block: fold-th contiguous chunk
            test_start = fold * fold_size
            test_end   = test_start + fold_size


            if fold == 0:
                val_start = test_end
                val_end   = val_start + fold_size
                if val_end > total:
                    print(f"Fold {fold+1}: insufficient data — skipping.")
                    continue
            else:
                val_start = test_start - fold_size
                val_end   = test_start

            # Training set: all indices outside test and val blocks
            test_idx  = set(range(test_start, test_end))
            val_idx   = set(range(val_start,  val_end))
            train_idx = [i for i in range(total)
                         if i not in test_idx and i not in val_idx]

            if len(train_idx) == 0:
                print(f"Fold {fold+1}: no training data — skipping.")
                continue

            train_seqs = [sequences[i] for i in train_idx]
            val_seqs   = [sequences[i] for i in sorted(val_idx)]
            test_seqs  = [sequences[i] for i in sorted(test_idx)]

            X_tr, y_tr = to_tensor(train_seqs)
            X_vl, y_vl = to_tensor(val_seqs)
            X_te, y_te = to_tensor(test_seqs)

            print(f"\nFold {fold+1}: "
                  f"Train={len(train_seqs)} | "
                  f"Val={len(val_seqs)} | "
                  f"Test={len(test_seqs)}")

            seed_results = []

            for seed in seeds:
                print(f"  ► Seed {seed}")
                set_seed(seed)
                model = build_model()

                train_one_fold(
                    model, X_tr, y_tr, X_vl, y_vl,
                    epochs=epochs,
                    label=f'BCV_Fold{fold+1}_Seed{seed}',
                    modelname=args.modelname)

                mae, mse, rmse, r2 = evaluate_model(model, X_te, y_te)
                seed_results.append([mae, mse, rmse, r2])
                print(f"    MAE={mae:.4f} | MSE={mse:.4f} | "
                      f"RMSE={rmse:.4f} | R²={r2:.4f}")

            seed_results = np.array(seed_results)
            fold_mean    = seed_results.mean(axis=0)
            fold_std     = seed_results.std(axis=0)
            fold_results.append(fold_mean)
            detailed_results.append(seed_results)

            print(f"\n  Fold {fold+1} Summary (mean ± std across seeds):")
            for i, m in enumerate(['MAE', 'MSE', 'RMSE', 'R²']):
                print(f"    {m}: {fold_mean[i]:.4f} ± {fold_std[i]:.4f}")

        if len(fold_results) == 0:
            return np.array([]), []

        fold_results = np.array(fold_results)

        print(f"\n{'─'*50}")
        print(f"Blocked CV Final — {args.modelname.upper()} "
              f"(mean ± std across {len(fold_results)} folds)")
        print(f"{'─'*50}")
        for i, m in enumerate(['MAE', 'MSE', 'RMSE', 'R²']):
            print(f"  {m}: {fold_results[:,i].mean():.4f} ± "
                  f"{fold_results[:,i].std():.4f}")

        return fold_results, detailed_results


    # CHRONOLOGICAL SPLIT

    def chronological_split_multiseed(sequences,
                                      train_ratio=0.80,
                                      val_ratio=0.10,
                                      epochs=100,
                                      seeds=SEEDS):
        print("\n" + "="*60)
        print(f"Chronological Split | "
              f"train={int(train_ratio*100)}% "
              f"val={int(val_ratio*100)}% "
              f"test={int((1-train_ratio-val_ratio)*100)}% | "
              f"{len(seeds)} seeds")
        print("="*60)

        total      = len(sequences)
        train_end  = int(total * train_ratio)
        val_end    = int(total * (train_ratio + val_ratio))

        if val_end >= total:
            print("Not enough data for chronological split -- skipping.")
            return np.array([]), []

        train_seqs = sequences[:train_end]
        val_seqs   = sequences[train_end:val_end]
        test_seqs  = sequences[val_end:]

        X_tr, y_tr = to_tensor(train_seqs)
        X_vl, y_vl = to_tensor(val_seqs)
        X_te, y_te = to_tensor(test_seqs)

        print(f"  Train={len(train_seqs)} | "
              f"Val={len(val_seqs)} | "
              f"Test={len(test_seqs)}")

        seed_results = []

        for seed in seeds:
            print(f"  ► Seed {seed}")
            set_seed(seed)
            model = build_model()

            train_one_fold(
                model, X_tr, y_tr, X_vl, y_vl,
                epochs=epochs,
                label=f'CS_Seed{seed}',
                modelname=args.modelname)

            mae, mse, rmse, r2 = evaluate_model(model, X_te, y_te)
            seed_results.append([mae, mse, rmse, r2])
            print(f"    MAE={mae:.4f} | MSE={mse:.4f} | "
                  f"RMSE={rmse:.4f} | R2={r2:.4f}")

        seed_results = np.array(seed_results)   # (n_seeds, 4)
        mean_results = seed_results.mean(axis=0)
        std_results  = seed_results.std(axis=0)

        print(f"\n  Summary (mean +/- std across seeds):")
        for i, m in enumerate(['MAE', 'MSE', 'RMSE', 'R2']):
            print(f"    {m}: {mean_results[i]:.4f} +/- {std_results[i]:.4f}")


        fold_results = mean_results.reshape(1, 4)
        return fold_results, [seed_results]

    # ── Run all three strategies ───────────────────────────────────────────
    wf_fold_results, wf_detailed   = walk_forward_validation_multiseed(
        sequences, n_splits=5, epochs=100, seeds=SEEDS)

    bcv_fold_results, bcv_detailed = blocked_cv_multiseed(
        sequences, n_splits=5, epochs=100, seeds=SEEDS)

    cs_fold_results, cs_detailed   = chronological_split_multiseed(
        sequences, train_ratio=0.80, val_ratio=0.10,
        epochs=100, seeds=SEEDS)

    # Save Results to CSV ──────────────────────────────────────────────────
    filename    = 'resultsnw.csv'
    file_exists = os.path.isfile(filename)

    fieldnames = ['Model', 'Strategy', 'seq_length', 'Num_RNN_layers',
                  'Fold', 'Seed', 'mae', 'mse', 'rmse', 'rsquared']

    def write_strategy_results(writer, fold_results, detailed_results,
                               strategy_name):
        """Write per-seed rows, fold-mean rows, and overall summary row."""
        if len(fold_results) == 0:
            return

        # Per-fold per-seed rows
        for fi, seed_results in enumerate(detailed_results, 1):
            for si, seed in enumerate(SEEDS):
                mae, mse, rmse, r2 = seed_results[si]
                writer.writerow({
                    'Model'         : args.modelname,
                    'Strategy'      : strategy_name,
                    'seq_length'    : args.seqlen,
                    'Num_RNN_layers': args.rnnlayers,
                    'Fold'          : fi,
                    'Seed'          : seed,
                    'mae'           : round(float(mae),  4),
                    'mse'           : round(float(mse),  4),
                    'rmse'          : round(float(rmse), 4),
                    'rsquared'      : round(float(r2),   4),
                })

        # Fold-mean rows (used by stat_tests.py)
        for fi, fold_mean in enumerate(fold_results, 1):
            writer.writerow({
                'Model'         : args.modelname,
                'Strategy'      : strategy_name,
                'seq_length'    : args.seqlen,
                'Num_RNN_layers': args.rnnlayers,
                'Fold'          : fi,
                'Seed'          : 'mean',
                'mae'           : round(float(fold_mean[0]), 4),
                'mse'           : round(float(fold_mean[1]), 4),
                'rmse'          : round(float(fold_mean[2]), 4),
                'rsquared'      : round(float(fold_mean[3]), 4),
            })

        # Overall mean +/- std summary row  (ASCII-safe: avoids ± encoding issues)
        means = fold_results.mean(axis=0)
        stds  = fold_results.std(axis=0)
        writer.writerow({
            'Model'         : args.modelname,
            'Strategy'      : strategy_name,
            'seq_length'    : args.seqlen,
            'Num_RNN_layers': args.rnnlayers,
            'Fold'          : 'Mean+/-Std',
            'Seed'          : 'all',
            'mae'           : f"{means[0]:.4f}+/-{stds[0]:.4f}",
            'mse'           : f"{means[1]:.4f}+/-{stds[1]:.4f}",
            'rmse'          : f"{means[2]:.4f}+/-{stds[2]:.4f}",
            'rsquared'      : f"{means[3]:.4f}+/-{stds[3]:.4f}",
        })

    with open(filename, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        write_strategy_results(
            writer, wf_fold_results,  wf_detailed,  'WalkForward')
        write_strategy_results(
            writer, bcv_fold_results, bcv_detailed, 'BlockedCV')
        write_strategy_results(
            writer, cs_fold_results,  cs_detailed,  'ChronSplit')

    print(f"\nResults saved to {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Arguments for STNN')
    parser.add_argument('--modelname',
                        choices=['clstm', 'cgru', 'cbilstm',
                                 'stgcn', 'stgat'],
                        required=True,
                        help='Model architecture choice')
    parser.add_argument('--seqlen',    type=int, default=7,
                        help='Sequence length')
    parser.add_argument('--rnnlayers', type=int, default=2,
                        help='Number of RNN layers')
    args = parser.parse_args()
    main(args)

# import pandas as pd
# import torch.nn as nn
# import torch.optim as optim
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from spationn import ConvBiLSTM, ConvGRU, ConvLSTM, STGAT, STGCN
# import torch
# from torch_geometric.utils import grid
# import argparse
# import os
# import csv

# SEEDS = [42, 123, 456, 789, 1011]   # 5 independent runs per fold

# def set_seed(seed):
#     torch.manual_seed(seed)
#     np.random.seed(seed)
#     torch.cuda.manual_seed_all(seed)

# def main(args):

#     # Data Preprocessing ───────────────────────────────────────────────────
#     df = pd.read_csv('data.csv')
#     df["date"] = (df['day'].astype(str) + '/' +
#                   df['month'].astype(str) + '/' +
#                   df['year'].astype(str))
#     df['fulldate'] = pd.to_datetime(df['date'], format='%d/%m/%Y')
#     df = df.sort_values('fulldate')
#     df['Longitude'] = df['Longitude'].replace('', np.nan)
#     df.dropna(subset=['Longitude'], inplace=True)
#     df['Latitude']  = df['Latitude'].astype(float)
#     df['Longitude'] = df['Longitude'].astype(float)

#     dff = df[['Latitude', 'Longitude', 'fulldate']]

#     min_lati, max_lati = 6.5, 7.0
#     min_long, max_long = 79.5, 80.0
#     grid_size = (2, 2)

#     # Grid Helpers ─────────────────────────────────────────────────────────
#     def lat_lon_to_grid(lat, lon, grid_size, lat_range, lon_range):
#         lat_idx = int((lat - lat_range[0]) /
#                       (lat_range[1] - lat_range[0]) * grid_size[0])
#         lon_idx = int((lon - lon_range[0]) /
#                       (lon_range[1] - lon_range[0]) * grid_size[1])
#         return (np.clip(lat_idx, 0, grid_size[0]-1),
#                 np.clip(lon_idx, 0, grid_size[1]-1))

#     def create_grid_sequence(dff, grid_size, lat_range, lon_range):
#         timestamps    = dff['fulldate'].unique()
#         grid_sequence = []
#         for ts in timestamps:
#             g = np.zeros(grid_size)
#             for _, row in dff[dff['fulldate'] == ts].iterrows():
#                 li, lj = lat_lon_to_grid(
#                     row['Latitude'], row['Longitude'],
#                     grid_size, lat_range, lon_range)
#                 g[li, lj] += 1
#             grid_sequence.append(np.log1p(g))
#         return np.array(grid_sequence), timestamps

#     grid_sequence, timestamps = create_grid_sequence(
#         dff, grid_size, (min_lati, max_lati), (min_long, max_long))

#     def create_sequences(gs, seq_length):
#         return [(gs[i:i+seq_length], gs[i+seq_length])
#                 for i in range(len(gs) - seq_length)]

#     def to_tensor(seqs):
#         X = torch.FloatTensor(np.array([s[0] for s in seqs]))
#         y = torch.FloatTensor(np.array([s[1] for s in seqs]))
#         return X, y

#     seq_length = args.seqlen
#     numrnnlyrs = args.rnnlayers
#     sequences  = create_sequences(grid_sequence, seq_length)
#     print(f"Total sequences: {len(sequences)}")

#     # Model ────────────────────────────────────────────────────────
#     def build_model():
#         ic, hc, ks = 1, 32, (2, 2)
#         name = args.modelname
#         if name == 'cbilstm':
#             return ConvBiLSTM(ic, hc, ks, seq_length, grid_size, numrnnlyrs)
#         elif name == 'clstm':
#             return ConvLSTM(ic, hc, ks, seq_length, grid_size, numrnnlyrs)
#         elif name == 'cgru':
#             return ConvGRU(ic, hc, ks, seq_length, grid_size, numrnnlyrs)
#         elif name in ('stgat', 'stgcn'):
#             ei, _ = grid(grid_size[0], grid_size[1])
#             if name == 'stgat':
#                 return STGAT(ic, hc, seq_length, grid_size, ei, numrnnlyrs)
#             else:
#                 return STGCN(ic, hc, seq_length, grid_size, ei, numrnnlyrs)
#         else:
#             raise ValueError(f"Unknown model: {name}")

#     # Metrics ──────────────────────────────────────────────────────────────
#     def calculate_metrics(y_true, y_pred):
#         yt = y_true.numpy().flatten()
#         yp = y_pred.numpy().flatten()
#         mae  = np.mean(np.abs(yt - yp))
#         mse  = np.mean((yt - yp) ** 2)
#         rmse = np.sqrt(mse)
#         ss_res = np.sum((yt - yp) ** 2)
#         ss_tot = np.sum((yt - yt.mean()) ** 2)
#         r2 = 1 - ss_res / (ss_tot + 1e-10)
#         return mae, mse, rmse, r2

#     def evaluate_model(model, X_te, y_te):
#         model.eval()
#         with torch.no_grad():
#             yp = model(X_te.unsqueeze(2)).squeeze(1)
#         return calculate_metrics(y_te, yp)

#     # Train ────────────────────────────────────────────────────────────────
#     # Models for which loss curves should be saved
#     SAVE_LOSS_CURVE_MODELS = {'clstm', 'cgru', 'cbilstm', 'stgat'}

#     def train_one_fold(model, X_tr, y_tr, X_vl, y_vl,
#                     epochs=100, label='', modelname=args.modelname):
#         criterion = nn.MSELoss()
#         optimizer = optim.Adam(model.parameters(), lr=0.001)
#         tr_losses, vl_losses = [], []

#         for epoch in range(epochs):
#             model.train()
#             optimizer.zero_grad()
#             out  = model(X_tr.unsqueeze(2))
#             loss = criterion(out, y_tr.unsqueeze(1))
#             loss.backward()
#             optimizer.step()
#             tr_losses.append(loss.item())

#             model.eval()
#             with torch.no_grad():
#                 vl_loss = criterion(
#                     model(X_vl.unsqueeze(2)),
#                     y_vl.unsqueeze(1))
#             vl_losses.append(vl_loss.item())

#             if epoch % 10 == 0:
#                 print(f"    {label} | Epoch {epoch:3d} | "
#                     f"Train {loss.item():.4f} | "
#                     f"Val {vl_loss.item():.4f}")

#         # ── Only save loss curve for recurrent models ──────────────────
#         if modelname in SAVE_LOSS_CURVE_MODELS:
#             safe_label = label.replace(' ', '_').replace('/', '-')
#             plt.figure(figsize=(8, 4))
#             plt.plot(tr_losses, label='Train Loss',
#                     color='steelblue', linewidth=1.5)
#             plt.plot(vl_losses, label='Validation Loss',
#                     color='tomato', linestyle='--', linewidth=1.5)
#             plt.xlabel('Epoch')
#             plt.ylabel('MSE Loss')
#             plt.title(f'MSE Loss — {modelname.upper()}\n{label}')
#             plt.legend()
#             plt.tight_layout()

#             # Filename always contains model name
#             fname = f'loss_curve_{modelname}_{safe_label}.png'
#             plt.savefig(fname, dpi=150)
#             plt.close()
#             print(f"  Saved: {fname}")

#         return tr_losses, vl_losses
#     # def train_one_fold(model, X_tr, y_tr, X_vl, y_vl,
#     #                    epochs=100, label=''):
#     #     criterion = nn.MSELoss()
#     #     optimizer = optim.Adam(model.parameters(), lr=0.001)
#     #     tr_losses, vl_losses = [], []

#     #     for epoch in range(epochs):
#     #         model.train()
#     #         optimizer.zero_grad()
#     #         out  = model(X_tr.unsqueeze(2))
#     #         loss = criterion(out, y_tr.unsqueeze(1))
#     #         loss.backward()
#     #         optimizer.step()
#     #         tr_losses.append(loss.item())

#     #         model.eval()
#     #         with torch.no_grad():
#     #             vl_loss = criterion(
#     #                 model(X_vl.unsqueeze(2)),
#     #                 y_vl.unsqueeze(1))
#     #         vl_losses.append(vl_loss.item())

#     #         if epoch % 10 == 0:
#     #             print(f"    {label} | Epoch {epoch:3d} | "
#     #                   f"Train {loss.item():.4f} | "
#     #                   f"Val {vl_loss.item():.4f}")

#     #     return tr_losses, vl_losses

#     # WALK-FORWARD VALIDATION WITH MULTIPLE SEEDS PER FOLD

#     def walk_forward_validation_multiseed(sequences,
#                                           n_splits=5,
#                                           epochs=100,
#                                           seeds=SEEDS):
#         """
#         For each fold:
#             For each seed:
#                 - Reinitialise model with that seed
#                 - Train and evaluate
#             Fold result = mean across seeds   ← fed into statistical tests

#         Final output shape per model: (n_folds, 4)
#         where 4 = [MAE, MSE, RMSE, R2]
#         """
#         print("\n" + "="*60)
#         print(f"Walk-Forward Validation | {n_splits} folds | "
#               f"{len(seeds)} seeds per fold")
#         print("="*60)

#         total     = len(sequences)
#         min_train = int(total * 0.50)
#         remaining = total - min_train
#         fold_size = max(1, remaining // (n_splits + 1))

#         # fold_results[fold] = mean of seed results → shape (n_folds, 4)
#         fold_results     = []
#         # detailed_results[fold][seed] = (mae,mse,rmse,r2)
#         detailed_results = []

#         for fold in range(1, n_splits + 1):
#             train_end = min_train + (fold - 1) * fold_size
#             val_end   = train_end + fold_size
#             test_end  = val_end   + fold_size

#             if test_end > total:
#                 print(f"Fold {fold}: insufficient data — skipping.")
#                 break

#             train_seqs = sequences[:train_end]
#             val_seqs   = sequences[train_end:val_end]
#             test_seqs  = sequences[val_end:test_end]

#             X_tr, y_tr = to_tensor(train_seqs)
#             X_vl, y_vl = to_tensor(val_seqs)
#             X_te, y_te = to_tensor(test_seqs)

#             print(f"\nFold {fold}: "
#                   f"Train={len(train_seqs)} | "
#                   f"Val={len(val_seqs)} | "
#                   f"Test={len(test_seqs)}")

#             seed_results = []   # results for each seed this fold

#             for seed in seeds:
#                 print(f"  ► Seed {seed}")
#                 set_seed(seed)          # reproducible initialisation
#                 model = build_model()   # fresh model every seed

#                 train_one_fold(
#                     model, X_tr, y_tr, X_vl, y_vl,
#                     epochs=epochs,
#                     label=f'Fold{fold}_Seed{seed}', modelname=args.modelname)

#                 mae, mse, rmse, r2 = evaluate_model(model, X_te, y_te)
#                 seed_results.append([mae, mse, rmse, r2])

#                 print(f"    MAE={mae:.4f} | MSE={mse:.4f} | "
#                       f"RMSE={rmse:.4f} | R²={r2:.4f}")

#             # Mean across seeds for this fold ────────────────────
#             seed_results = np.array(seed_results)  # (n_seeds, 4)
#             fold_mean    = seed_results.mean(axis=0)
#             fold_std     = seed_results.std(axis=0)
#             fold_results.append(fold_mean)
#             detailed_results.append(seed_results)

#             print(f"\n  Fold {fold} Summary (mean ± std across seeds):")
#             for i, m in enumerate(['MAE','MSE','RMSE','R²']):
#                 print(f"    {m}: {fold_mean[i]:.4f} ± "
#                       f"{fold_std[i]:.4f}")

#         fold_results = np.array(fold_results)   # (n_folds, 4)

#         # Overall summary across folds ──────────────────────────
#         print(f"\n{'─'*50}")
#         print(f"Final Summary — {args.modelname.upper()} "
#               f"(mean ± std across {len(fold_results)} folds)")
#         print(f"{'─'*50}")
#         for i, m in enumerate(['MAE', 'MSE', 'RMSE', 'R²']):
#             print(f"  {m}: {fold_results[:,i].mean():.4f} ± "
#                   f"{fold_results[:,i].std():.4f}")

#         return fold_results, detailed_results

#     # Run ───────────────────────────────────────────────────────────────────
#     fold_results, detailed_results = walk_forward_validation_multiseed(
#         sequences, n_splits=5, epochs=100, seeds=SEEDS)

#     # Save Results to CSV ──────────────────────────────────────────────────
#     filename   = 'results.csv'
#     file_exists = os.path.isfile(filename)
#     fieldnames  = ['Model', 'seq_length', 'Num_RNN_layers',
#                    'Fold', 'Seed',
#                    'mae', 'mse', 'rmse', 'rsquared']

#     with open(filename, 'a', newline='') as f:
#         writer = csv.DictWriter(f, fieldnames=fieldnames)
#         if not file_exists:
#             writer.writeheader()

#         # Per-fold per-seed rows
#         for fi, seed_results in enumerate(detailed_results, 1):
#             for si, seed in enumerate(SEEDS):
#                 mae, mse, rmse, r2 = seed_results[si]
#                 writer.writerow({
#                     'Model'         : args.modelname,
#                     'seq_length'    : args.seqlen,
#                     'Num_RNN_layers': args.rnnlayers,
#                     'Fold'          : fi,
#                     'Seed'          : seed,
#                     'mae'           : round(float(mae),  4),
#                     'mse'           : round(float(mse),  4),
#                     'rmse'          : round(float(rmse), 4),
#                     'rsquared'      : round(float(r2),   4),
#                 })

#         # Fold-mean summary rows (used for statistical tests)
#         for fi, fold_mean in enumerate(fold_results, 1):
#             writer.writerow({
#                 'Model'         : args.modelname,
#                 'seq_length'    : args.seqlen,
#                 'Num_RNN_layers': args.rnnlayers,
#                 'Fold'          : fi,
#                 'Seed'          : 'mean',
#                 'mae'           : round(float(fold_mean[0]), 4),
#                 'mse'           : round(float(fold_mean[1]), 4),
#                 'rmse'          : round(float(fold_mean[2]), 4),
#                 'rsquared'      : round(float(fold_mean[3]), 4),
#             })

#         # Overall mean ± std row
#         means = fold_results.mean(axis=0)
#         stds  = fold_results.std(axis=0)
#         writer.writerow({
#             'Model'         : args.modelname,
#             'seq_length'    : args.seqlen,
#             'Num_RNN_layers': args.rnnlayers,
#             'Fold'          : 'Mean±Std',
#             'Seed'          : 'all',
#             'mae'           : f"{means[0]:.4f}±{stds[0]:.4f}",
#             'mse'           : f"{means[1]:.4f}±{stds[1]:.4f}",
#             'rmse'          : f"{means[2]:.4f}±{stds[2]:.4f}",
#             'rsquared'      : f"{means[3]:.4f}±{stds[3]:.4f}",
#         })

#     print(f"\nResults saved to {filename}")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description='Arguments for STNN')
#     parser.add_argument('--modelname',
#                         choices=['clstm', 'cgru', 'cbilstm',
#                                  'stgcn', 'stgat'],
#                         required=True,
#                         help='Model architecture choice')
#     parser.add_argument('--seqlen',    type=int, default=7,
#                         help='Sequence length')
#     parser.add_argument('--rnnlayers', type=int, default=2,
#                         help='Number of RNN layers')
#     args = parser.parse_args()
#     main(args)