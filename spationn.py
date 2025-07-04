# ConvLSTM model definition

import pandas as pd
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch
from torch_geometric.nn import GCNConv
from torch_geometric.nn import GATConv


class ConvLSTM(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size, seq_length, grid_size, numrnnlyrs):
        super(ConvLSTM, self).__init__()
        self.hidden_channels = hidden_channels
        self.conv_lstm = nn.LSTM(input_channels * grid_size[0] * grid_size[1], hidden_channels, num_layers=numrnnlyrs)
        self.fc = nn.Linear(hidden_channels, input_channels * grid_size[0] * grid_size[1])
        self.grid_size = grid_size
        self.input_channels = input_channels

    def forward(self, x):
        # x: (batch_size, seq_length, height, width)
        batch_size = x.size(0)
        seq_len = x.size(1)
        x = x.view(batch_size, seq_len, -1)  # Flatten grid to a single vector for each time step
        x = x.permute(1, 0, 2)  # Switch batch and sequence dimensions for LSTM
        _, (hn, _) = self.conv_lstm(x)  # hn: hidden state from LSTM
        out = self.fc(hn[-1])  # Output from the last hidden state
        out = out.view(batch_size, self.input_channels, *self.grid_size)  # Reshape back to grid
        return out
    
class ConvGRU(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size, seq_length, grid_size, numrnnlyrs):
        super(ConvGRU, self).__init__()
        self.hidden_channels = hidden_channels
        self.conv_gru = nn.GRU(input_channels * grid_size[0] * grid_size[1], hidden_channels, num_layers=numrnnlyrs)
        self.fc = nn.Linear(hidden_channels, input_channels * grid_size[0] * grid_size[1])
        self.grid_size = grid_size
        self.input_channels = input_channels

    def forward(self, x):
        # x: (batch_size, seq_length, height, width)
        batch_size = x.size(0)
        seq_len = x.size(1)
        x = x.view(batch_size, seq_len, -1)  # Flatten grid to a single vector for each time step
        x = x.permute(1, 0, 2)  # Switch batch and sequence dimensions for LSTM
        _, hn  = self.conv_gru(x)  # hn: hidden state from LSTM
        out = self.fc(hn[-1])  # Output from the last hidden state
        out = out.view(batch_size, self.input_channels, *self.grid_size)  # Reshape back to grid
        return out
    
class ConvBiLSTM(nn.Module):
        def __init__(self, input_channels, hidden_channels, kernel_size, seq_length, grid_size, numrnnlyrs):
            super(ConvBiLSTM, self).__init__()
            self.hidden_channels = hidden_channels
            # Replace the regular LSTM with a Bidirectional LSTM
            self.conv_bilstm = nn.LSTM(
                input_size=input_channels * grid_size[0] * grid_size[1],
                hidden_size=hidden_channels,
                batch_first=False,  # Keep same as original (seq, batch, feature)
                bidirectional=True, 
                num_layers=numrnnlyrs  # Enable bidirectional processing
            )
            # Adjust the fully connected layer to handle output from both directions
            self.fc = nn.Linear(hidden_channels * 2, input_channels * grid_size[0] * grid_size[1])
            self.grid_size = grid_size
            self.input_channels = input_channels

        def forward(self, x):
            # x: (batch_size, seq_length, height, width)
            batch_size = x.size(0)
            seq_len = x.size(1)
            x = x.view(batch_size, seq_len, -1)  # Flatten grid to a single vector for each time step
            x = x.permute(1, 0, 2)  # Switch batch and sequence dimensions for LSTM (seq_len, batch, features)
            
            # Process through BiLSTM - returns output for each step and final hidden states
            output, (hn, cn) = self.conv_bilstm(x)
            
            # Concatenate the final hidden states from both directions
            # hn shape: (num_layers * num_directions, batch, hidden_size)
            # We take the last layer's hidden states (idx 0 for forward, idx 1 for backward)
            last_hidden_forward = hn[0]  # Forward direction's hidden state
            last_hidden_backward = hn[1]  # Backward direction's hidden state
            combined_hidden = torch.cat([last_hidden_forward, last_hidden_backward], dim=1)
            
            # Pass through fully connected layer
            out = self.fc(combined_hidden)
            
            # Reshape back to grid format
            out = out.view(batch_size, self.input_channels, *self.grid_size)
            return out
        
class STGAT(nn.Module):
    def __init__(self, input_channels, hidden_channels, seq_length, grid_size, edge_index,numrnnlyrs, heads=2):
        super(STGAT, self).__init__()
        self.hidden_channels = hidden_channels
        self.seq_length = seq_length
        self.grid_size = grid_size
        self.num_nodes = grid_size[0] * grid_size[1]

        # GAT layers (input → hidden)
        self.gat1 = GATConv(input_channels, hidden_channels, heads=heads, concat=True)
        self.relu = nn.ReLU()
        self.gat2 = GATConv(hidden_channels * heads, hidden_channels, heads=1, concat=False)

        # Temporal modeling with GRU
        self.gru = nn.GRU(hidden_channels, hidden_channels, num_layers=numrnnlyrs)
        self.norm = nn.LayerNorm(hidden_channels)
        self.dropout = nn.Dropout(0.2)

        # Output projection
        self.fc = nn.Linear(hidden_channels, input_channels)

        self.register_buffer('edge_index', edge_index)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B, T, C, -1).permute(1, 0, 3, 2)  # (T, B, N, C)

        outputs = []
        for t in range(T):
            xt = x[t].reshape(B * self.num_nodes, C)
            out = self.gat1(xt, self.edge_index)
            out = self.relu(out)
            out = self.gat2(out, self.edge_index)
            out = out.view(B, self.num_nodes, self.hidden_channels)
            outputs.append(out)

        x_seq = torch.stack(outputs, dim=0)
        x_seq = x_seq.permute(0, 1, 2, 3).reshape(T, B * self.num_nodes, self.hidden_channels)
        _, hn = self.gru(x_seq)
        hn = self.norm(hn[-1])
        hn = self.dropout(hn)
        out = self.fc(hn).view(B, C, H, W)
        return out
    
class STGCN(nn.Module):
    def __init__(self, input_channels, hidden_channels, seq_length, grid_size, edge_index, numrnnlyrs):
        super(STGCN, self).__init__()
        self.hidden_channels = hidden_channels
        self.seq_length = seq_length
        self.grid_size = grid_size
        self.num_nodes = grid_size[0] * grid_size[1]

        # GCN layer: Projects input channel to hidden state
        self.gcn1 = GCNConv(input_channels, hidden_channels)
        self.relu = nn.ReLU()
        self.gcn2 = GCNConv(hidden_channels, hidden_channels)
        # Temporal model
        self.gru = nn.GRU(hidden_channels, hidden_channels, num_layers=numrnnlyrs)
        self.norm = nn.LayerNorm(hidden_channels)
        self.dropout = nn.Dropout(0.2)
        # Output projection
        self.fc = nn.Linear(hidden_channels, input_channels)

        # Edge index for the graph (non-trainable)
        self.register_buffer('edge_index', edge_index)


    def forward(self, x):
        # x: (B, T, C=1, H, W)
        B, T, C, H, W = x.shape
        x = x.view(B, T, C, -1).permute(1, 0, 3, 2)  # (T, B, N, C)
        
        outputs = []
        for t in range(T):
            xt = x[t].reshape(B * self.num_nodes, C)
            out = self.gcn1(xt, self.edge_index)
            out = self.relu(out)
            out = self.gcn2(out, self.edge_index)
            out = out.view(B, self.num_nodes, self.hidden_channels)
            outputs.append(out)

        x_seq = torch.stack(outputs, dim=0)
        x_seq = x_seq.permute(0, 1, 2, 3).reshape(T, B * self.num_nodes, self.hidden_channels)
        _, hn = self.gru(x_seq)
        hn = self.norm(hn[-1])
        hn = self.dropout(hn)
        out = self.fc(hn).view(B, C, H, W)
        return out