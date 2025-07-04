
import pandas as pd
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import seaborn as sns
from spationn import ConvBiLSTM, ConvGRU, ConvLSTM, STGAT, STGCN
import torch
from torch_geometric.nn import GCNConv
from torch_geometric.nn import GATConv
from torch_geometric.utils import grid
import argparse
import os
import csv

def main(args):
    
    #data preprocessing
    df = pd.read_csv('data.csv')
    df['timetuple'] = list(zip(df.day, df.month, df.year))
    cols =['day','month', 'year']

    df["date"] = df['day'].astype(str)+'/'+df['month'].astype(str)+'/'+df['year'].astype(str)
    df['fulldate'] = pd.to_datetime(df['date'], format='%d/%m/%Y')
    df['fulldate'] = pd.to_datetime(df['fulldate'])  # Ensure date is in datetime format
    df = df.sort_values('fulldate')  # Sort by date
    df['Longitude'].isnull().sum()
    df['Longitude'] = df['Longitude'].replace('', np.nan)
    # df['Longitude'].replace('', np.nan, inplace=True)
    df.dropna(subset=['Longitude'], inplace=True)
    # Calculate time difference between rows in seconds (or days, etc.)
    df['time_diff'] = (df['fulldate'] - df['fulldate'].shift(1)).dt.total_seconds()
    df['time_diff'].fillna(0.0, inplace=True)
    df['time_diff_days'] = df['time_diff']/(60*60*24)
    df['Latitude']=df['Latitude'].astype(float)
    df['Longitude']=df['Longitude'].astype(float)
    
    dff =  df[['Latitude','Longitude', 'fulldate']]
    
    print(f"Latitude range in data: {dff['Latitude'].min()} to {dff['Latitude'].max()}")
    print(f"Longitude range in data: {dff['Longitude'].min()} to {dff['Longitude'].max()}")

    min_lat, max_lat = dff['Latitude'].min(),dff['Latitude'].max()
    min_lon, max_lon = dff['Longitude'].min(),dff['Longitude'].max()
    print(min_lat, max_lat, min_lon, max_lon)

    min_lati, max_lati, min_long, max_long = 6.5, 7, 79.5, 80
    # Grid resolution (number of cells in latitude and longitude directions)
    grid_size = (2, 2)
    
    # function to map latitude and longitude to grid cell
    def lat_lon_to_grid(lat, lon, grid_size, lat_range, lon_range):
        lat_idx = int((lat - lat_range[0]) / (lat_range[1] - lat_range[0]) * grid_size[0])
        lon_idx = int((lon - lon_range[0]) / (lon_range[1] - lon_range[0]) * grid_size[1])
        lat_idx = np.clip(lat_idx, 0, grid_size[0] - 1)
        lon_idx = np.clip(lon_idx, 0, grid_size[1] - 1)
        return lat_idx, lon_idx

    # Fill each grid based on lat/lon data at each timestamp
    def create_grid_sequence(dff, grid_size, lat_range, lon_range):
        timestamps = dff['fulldate'].unique()
        grid_sequence = []

        for timestamp in timestamps:
            grid = np.zeros(grid_size)
            data_at_time = dff[dff['fulldate'] == timestamp]
            for _, row in data_at_time.iterrows():
                lat_idx, lon_idx = lat_lon_to_grid(row['Latitude'], row['Longitude'], grid_size, lat_range, lon_range)
                grid[lat_idx, lon_idx] += 1  # Increment grid cell for location
            grid = np.log1p(grid)
            grid_sequence.append(grid)

        return np.array(grid_sequence), timestamps

    grid_sequence, timestamps = create_grid_sequence(dff, grid_size, (min_lati, max_lati), (min_long, max_long))
    grid_sequence, timestamps
    # grid_sequence = grid_sequence / (np.max(grid_sequence) + 1e-6)

    # Visualize one of the grids (e.g., for the first timestamp)
    plt.imshow(grid_sequence[0], cmap="Reds", interpolation="nearest")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.colorbar(label="Location Density")
    # plt.show()
    plt.savefig('grid.png')
    # Prepare the training data
    def create_sequences(grid_sequence, seq_length):
        sequences = []
        for i in range(len(grid_sequence) - seq_length):
            seq_input = grid_sequence[i:i + seq_length]  # Input sequence
            seq_output = grid_sequence[i + seq_length]   # Output (next grid)
            sequences.append((seq_input, seq_output))
        return sequences

    seq_length = args.seqlen  # How many grids to use as input
    numrnnlyrs = args.rnnlayers  #Number of RNN layers in the model
    sequences = create_sequences(grid_sequence, seq_length)
    # Split the data into training and testing sets
    train_sequences, test_sequences = train_test_split(sequences, test_size=0.2, random_state=42)
    # Convert sequences to PyTorch tensors
    def to_tensor(sequences):
        X, y = [], []
        for seq_input, seq_output in sequences:
            X.append(seq_input)
            y.append(seq_output)
        return torch.FloatTensor(X), torch.FloatTensor(y)

    X_train, y_train = to_tensor(train_sequences)
    X_test, y_test = to_tensor(test_sequences)

    if args.modelname == 'cbilstm':
        print('convbilstm')
        # Model initialization with BiLSTM
        input_channels = 1  # Each grid has 1 channel (density)
        hidden_channels = 32  # Number of hidden units in the LSTM
        kernel_size = (2, 2)  # Kernel size for convolution (though not directly used in this implementation)
        model = ConvBiLSTM(input_channels, hidden_channels, kernel_size, seq_length, grid_size, numrnnlyrs)
    
    if args.modelname == 'clstm':
        print('convlstm')
        # Model initialization
        input_channels = 1  # Each grid has 1 channel (density)
        hidden_channels = 32  # Number of hidden units in the LSTM
        kernel_size = (2, 2)  # Kernel size for convolution
        model = ConvLSTM(input_channels, hidden_channels, kernel_size, seq_length, grid_size, numrnnlyrs)

    if args.modelname == 'cgru':
        print('convgru')
        input_channels = 1  # Each grid has 1 channel (density)
        hidden_channels = 32  # Number of hidden units in the LSTM
        kernel_size = (2, 2)  # Kernel size for convolution
        model = ConvGRU(input_channels, hidden_channels, kernel_size, seq_length, grid_size, numrnnlyrs)

    if args.modelname == 'stgat':
        print('stgat')
        def create_grid_edge_index(grid_size):
            rows, cols = grid_size
            # edge_index, _ = grid(rows, cols)
            # edge_index = grid(rows, cols)
            return grid(rows, cols)

        # Prepare edge_index for GCN
        edge_index, _ = create_grid_edge_index(grid_size)
        # edge_index = create_grid_edge_index(grid_size)

        input_channels = 1
        hidden_channels = 32
        model = STGAT(input_channels, hidden_channels, seq_length, grid_size, edge_index, numrnnlyrs)

    if args.modelname == 'stgcn':
        print('stgcn')
        def create_grid_edge_index(grid_size):
            rows, cols = grid_size
            # edge_index, _ = grid(rows, cols)
            # edge_index = grid(rows, cols)
            return grid(rows, cols)

        # Prepare edge_index for GCN
        edge_index, _ = create_grid_edge_index(grid_size)
        # edge_index = create_grid_edge_index(grid_size)

        input_channels = 1
        hidden_channels = 32
        model = STGCN(input_channels, hidden_channels, seq_length, grid_size, edge_index, numrnnlyrs)

    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Helper function for calculating evaluation metrics
    def calculate_metrics(y_true, y_pred):
        y_true = y_true.numpy()
        y_pred = y_pred.numpy()

        # Flatten the grids
        y_true_flat = y_true.flatten()
        y_pred_flat = y_pred.flatten()

        # Mean Absolute Error (MAE)
        mae = np.mean(np.abs(y_true_flat - y_pred_flat))

        # Mean Squared Error (MSE)
        mse = np.mean((y_true_flat - y_pred_flat) ** 2)

        # Root Mean Squared Error (RMSE)
        rmse = np.sqrt(mse)

        # R-squared (R²)
        ss_res = np.sum((y_true_flat - y_pred_flat) ** 2)
        ss_tot = np.sum((y_true_flat - np.mean(y_true_flat)) ** 2)
        r2_score = 1 - (ss_res / ss_tot)

        return mae, mse, rmse, r2_score

    # Evaluation loop with metrics
    def evaluate_model(model, X_test, y_test):
        model.eval()
        with torch.no_grad():
            y_pred = model(X_test.unsqueeze(2))  # Model prediction
            y_pred = y_pred.squeeze(1)  # Remove unnecessary dimensions

        # Calculate evaluation metrics
        mae, mse, rmse, r2_score = calculate_metrics(y_test, y_pred)
        
        print(f'Mean Absolute Error (MAE): {mae:.4f}')
        print(f'Mean Squared Error (MSE): {mse:.4f}')
        print(f'Root Mean Squared Error (RMSE): {rmse:.4f}')
        print(f'R-Squared (R²): {r2_score:.4f}')
        
        return mae, mse, rmse, r2_score

    train_losses = []  # To store the loss for each epoch

    # Training loop
    def train_model(model, X_train, y_train, epochs=100):
        model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            output = model(X_train.unsqueeze(2))  # Add channel dimension
            loss = criterion(output, y_train.unsqueeze(1))  # Add channel dimension
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())  # Record the training loss

            if epoch % 5 == 0:
                print(f'Epoch {epoch}/{epochs}, Loss: {loss.item():.4f}')

    # Training the model
    train_model(model, X_train, y_train, epochs=100)

    # Plot the Loss vs. Epoch graph
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss vs. Epoch (BiLSTM)')
    plt.legend()
    # plt.show()
    plt.savefig('loss.png')
    # Evaluating the model with metrics
    mae, mse, rmse, r2_score = evaluate_model(model, X_test, y_test)
    mae, mse, rmse, r2_score

    filename = 'results' + ".csv"
    if os.path.isfile(filename) == False:# If the file does not exist, create it
        with open (filename,'w', newline='') as f:
            fieldnames=['Model','seq_length','Num_RNN_layers','mae','mse','rmse','rsquared']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
    with open (filename,'a', newline='') as f:
        writer = csv.writer(f)
        row={'Model':args.modelname,'seq_length':args.seqlen,'Num_RNN_layers':args.rnnlayers,'mae':mae,'mse':mse, 'rmse':rmse,'rsquared':r2_score}
        writer.writerow(row.values())

    # Visualization of one prediction vs ground truth
    with torch.no_grad():
        prediction = model(X_test[0].unsqueeze(0).unsqueeze(2))
        prediction = prediction.squeeze(0).squeeze(0).numpy()
        ground_truth = y_test[0].numpy()

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.title('Ground Truth')
    plt.imshow(ground_truth, cmap="Reds")
    plt.colorbar()

    plt.subplot(1, 2, 2)
    plt.title('Prediction ')
    plt.imshow(prediction, cmap="Reds")
    plt.colorbar()

    # plt.show()
    plt.savefig('prediction.png')


    def forecast_future(model, X_start, steps=20):
        model.eval()
        predictions = []
        current_input = X_start.unsqueeze(0)  # Add batch dimension
        
        with torch.no_grad():
            for _ in range(steps):
                prediction = model(current_input.unsqueeze(2))  # Add channel dimension
                predictions.append(prediction.squeeze(0).squeeze(0).numpy())
                
                # Update the current_input by removing the oldest grid and adding the prediction
                # This keeps the sequence length consistent for the BiLSTM
                new_sequence = torch.cat([
                    current_input[:, 1:, ...],  # Remove the first grid in the sequence
                    prediction  # Add the prediction as the newest grid
                ], dim=1)
                current_input = new_sequence
        
        return np.array(predictions)

    # Forecast 20 steps ahead
    future_predictions = forecast_future(model, X_test[0], steps=20)

    # Extract actual values for comparison
    y_actual = [y_test[i].numpy() for i in range(min(20, len(y_test)))]

    # Plot actual vs predicted values over time
    plt.figure(figsize=(10, 5))
    plt.plot(range(20), [np.mean(y) for y in y_actual], label="Actual", marker='o')
    plt.plot(range(20), [np.mean(y) for y in future_predictions], label="Predicted (BiLSTM)", marker='x')
    plt.xlabel("Time Steps")
    plt.ylabel("Grid Occupancy (Mean Value)")
    plt.title("Actual vs Predicted Grid Occupancy Over 20 Steps Ahead (BiLSTM)")
    plt.legend()
    # plt.show()
    plt.savefig('actualvspredicted.png')

    
if __name__ == "__main__":
    # Create argument parser
    parser = argparse.ArgumentParser(description='Arguments for STNN')
    
    # Add different types of arguments
    # parser.add_argument('input_file', help='Input file path (required)')
    # parser.add_argument('--verbose', '-v', action='store_true', help='Enable verbose output')
    parser.add_argument('--modelname', choices=['clstm', 'cgru', 'cbilstm', 'stgcn', 'stgat'], 
                       help='Model architecture choice')
    # parser.add_argument('--gridsize', nargs=2, type=int, help='Grid size as two integers')
    parser.add_argument("--seqlen", type=int, default=7, help="sequence length")
    parser.add_argument("--rnnlayers", type=int, default=2, help="number of rnn layers")

    args = parser.parse_args()

    main(args)





