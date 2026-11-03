import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN_BiLSTM(nn.Module):
    def __init__(self, in_channels=20, cnn_filters=[32, 64], lstm_hidden=64, num_classes=1):
        super().__init__()
        
        # 1. Tầng CNN trích xuất đặc trưng không gian (từ 20 kênh curves)
        self.conv1 = nn.Conv1d(in_channels, cnn_filters[0], kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(cnn_filters[0])
        
        self.conv2 = nn.Conv1d(cnn_filters[0], cnn_filters[1], kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(cnn_filters[1])
        
        self.pool = nn.MaxPool1d(kernel_size=2)
        
        # 2. Tầng BiLSTM học ngữ cảnh chuỗi theo thời gian
        self.lstm = nn.LSTM(
            input_size=cnn_filters[1], 
            hidden_size=lstm_hidden, 
            num_layers=1, 
            batch_first=True, 
            bidirectional=True
        )
        
        # 3. Fully Connected (Classifier)
        self.fc1 = nn.Linear(lstm_hidden * 2, 32)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(32, num_classes)
        
    def forward(self, x):
        # x shape: (batch_size, 20, 50)
        
        # CNN Block
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)                     # -> (batch, 32, 25)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)                     # -> (batch, 64, 12)
        
        # LSTM Block
        x = x.permute(0, 2, 1)               # Đảo chiều -> (batch, 12, 64)
        lstm_out, _ = self.lstm(x)           # -> (batch, 12, hidden*2)
        
        # Global Pooling dọc theo trục thời gian
        x = torch.mean(lstm_out, dim=1)      # -> (batch, hidden*2)
        
        # Classifier Block
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)                      # -> (batch, 1)
        
        return torch.sigmoid(x).squeeze()