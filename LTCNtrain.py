# -*- coding: utf-8 -*-
"""
Created on Mon Dec 30 10:50:26 2024

@author: 87182
"""
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 19 20:35:30 2024

@author: 87182
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import h5py
import numpy as np
from sklearn.model_selection import train_test_split
from torch.cuda.amp import autocast, GradScaler

# ==========================
# LTCN）
# ==========================
class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, stride=1):
        super(DepthwiseSeparableConv1d, self).__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, 
                                   padding=padding, stride=stride, groups=in_channels, bias=False)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=False) 

    def forward(self, x):
        out = self.depthwise(x)
        out = self.pointwise(out)
        out = self.bn(out)
        out = self.relu(out)
        return out

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super(ResidualBlock, self).__init__()
        self.conv1 = DepthwiseSeparableConv1d(in_channels, out_channels, kernel_size, padding)
        self.conv2 = DepthwiseSeparableConv1d(out_channels, out_channels, kernel_size, padding)
        self.downsample = None
        if in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.conv2(out)

        if self.downsample:
            identity = self.downsample(identity)

        out = out + identity  
        out = self.relu(out)
        return out

# ==========================
# ATAM
# ==========================
class LocalAttention(nn.Module):
    def __init__(self, in_channels, kernel_size=7):
        super(LocalAttention, self).__init__()
        self.attn = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, padding=kernel_size//2, groups=in_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attn_weights = self.sigmoid(self.attn(x))
        return x * attn_weights

class GlobalAttention(nn.Module):
    def __init__(self, in_channels):
        super(GlobalAttention, self).__init__()
        self.query = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.key = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.value = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch, C, T = x.size()
        Q = self.query(x).view(batch, -1, T).permute(0, 2, 1)  # (batch, T, C//8)
        K = self.key(x).view(batch, -1, T)  # (batch, C//8, T)
        attn_scores = torch.bmm(Q, K)  # (batch, T, T)
        attn_weights = self.softmax(attn_scores)  # (batch, T, T)
        V = self.value(x).view(batch, -1, T)  # (batch, C, T)
        out = torch.bmm(V, attn_weights.permute(0, 2, 1))  # (batch, C, T)
        return out

class AdaptiveTemporalAttention(nn.Module):
    def __init__(self, in_channels):
        super(AdaptiveTemporalAttention, self).__init__()
        self.local_attn = LocalAttention(in_channels)
        self.global_attn = GlobalAttention(in_channels)
        self.conv = nn.Conv1d(in_channels * 2, in_channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        local = self.local_attn(x)
        global_ = self.global_attn(x)
        out = torch.cat([local, global_], dim=1)  
        out = self.conv(out)
        out = self.relu(out)
        return out

# ==========================
# ==========================
class SeismoWavePredictor(nn.Module):
    def __init__(self, input_channels=3, num_residual_blocks=4, kernel_size=7, hidden_channels=64):
        super(SeismoWavePredictor, self).__init__()
        self.initial_conv = DepthwiseSeparableConv1d(input_channels, hidden_channels, kernel_size=kernel_size, padding=kernel_size//2)

        self.residual_blocks = nn.ModuleList([
            ResidualBlock(hidden_channels, hidden_channels, kernel_size=kernel_size, padding=kernel_size//2)
            for _ in range(num_residual_blocks)
        ])

        self.attention = AdaptiveTemporalAttention(hidden_channels)

        self.multi_scale_convs = nn.ModuleList([
            DepthwiseSeparableConv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            DepthwiseSeparableConv1d(hidden_channels, hidden_channels, kernel_size=5, padding=2),
            DepthwiseSeparableConv1d(hidden_channels, hidden_channels, kernel_size=7, padding=3)
        ])

        self.output_conv = nn.Conv1d(hidden_channels * 3, 2, kernel_size=1)

    def forward(self, x):
        if x.size(1) != 3:
            raise ValueError(f"Expected input with 3 channels, but got {x.size(1)} channels instead.")
        out = self.initial_conv(x)

        for block in self.residual_blocks:
            out = block(out)

        out = self.attention(out)


        multi_scale_features = []
        for conv in self.multi_scale_convs:
            feature = conv(out)
            multi_scale_features.append(feature)

        fused_features = torch.cat(multi_scale_features, dim=1)
        output = self.output_conv(fused_features)
        return output

# ==========================
# ==========================
class SeismogramDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]
        sample = torch.tensor(sample, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.float32)
        return sample, label

# ==========================
# ==========================
def train_model(model, dataloader, criterion, optimizer, device, scaler):
    model.train()
    running_loss = 0.0
    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * inputs.size(0)
    return running_loss / len(dataloader.dataset)

def evaluate_model(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
    return running_loss / len(dataloader.dataset)

def lossfn(self, x, d):
    loss = - (d * torch.log(x+1e-9)).sum()
    return loss 
# ==========================
# ==========================
def main():
    labels = np.load('all_labels5000.npy')
    data = np.load('all_rdata5000.npy', mmap_mode='r')
    labels = np.squeeze(labels, axis=1)
    labels = torch.tensor(labels[:, :2, :])
    #labels =torch.sigmoid(labels[:, :2, :]) 
    #print(f"Input data range: min={data.min()}, max={data.max()}")
    #print(f"Input data range: min={labels.min()}, max={labels.max()}")


    X_train, X_val, y_train, y_val = train_test_split(data, labels, test_size=0.2, random_state=42)
    train_dataset = SeismogramDataset(X_train, y_train)
    val_dataset = SeismogramDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SeismoWavePredictor(input_channels=3, num_residual_blocks=4, kernel_size=7, hidden_channels=64).to(device)

    #criterion = nn.BCEWithLogitsLoss()
    criterion=lossfn()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scaler = GradScaler()

    for epoch in range(50):
        train_loss = train_model(model, train_loader, criterion, optimizer, device, scaler)
        torch.cuda.empty_cache()
        val_loss = evaluate_model(model, val_loader, criterion, device)
        print(f'Epoch {epoch+1}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')

if __name__ == "__main__":
    main()

"""

    with h5py.File('all_data.h5', 'r') as f:
        # rdata 和 label2 
        data = f['rdata'][:]
        labels = f['label2'][:]
        data= data.transpose(0, 2, 1)
        labels = np.squeeze(labels, axis=1)
        labels = torch.tensor(labels)  
        labels =torch.sigmoid(labels[:, :2, :])  # P/S
        print(f"data shape: {data.shape}")
        print(f"labels shape: {labels.shape}")

        X_train, X_val, y_train, y_val = train_test_split(
            data, labels, test_size=0.2, random_state=42
        )
        
        train_dataset = SeismogramDataset(X_train, y_train)
        val_dataset = SeismogramDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SeismoWavePredictor(input_channels=3, num_residual_blocks=4, kernel_size=7, hidden_channels=64)
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        criterion = nn.MSELoss()  
        num_epochs = 10
        for epoch in range(num_epochs):
            model.train()
            running_loss = 0.0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                
                optimizer.zero_grad()
                
                with autocast(): 
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        
                running_loss += loss.item() * inputs.size(0)
        
            epoch_loss = running_loss / len(train_loader.dataset)
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}")
            
            torch.cuda.empty_cache()
        
        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
            
            val_loss /= len(val_loader.dataset)
            print(f"Validation Loss: {val_loss:.4f}")

if __name__ == "__main__":
    main()
"""



