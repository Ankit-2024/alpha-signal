import torch
import torch.nn as nn

class StockLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2, output_size=1, dropout_rate=0.2):
        super(StockLSTM, self).__init__()
        
        # 1. The LSTM Layer
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True, 
            # PyTorch warns if dropout > 0 but num_layers == 1, so we handle that safely
            dropout=dropout_rate if num_layers > 1 else 0
        )
        
        # 2. Explicit Dropout: Crucial for preventing overfitting on the final output
        self.dropout = nn.Dropout(dropout_rate)
        
        # 3. Upgraded Fully Connected Block: Gives the model more capacity to decode
        self.fc1 = nn.Linear(hidden_size, 25)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(25, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        last_time_step = out[:, -1, :]
        
        # Apply the explicit dropout
        out = self.dropout(last_time_step)
        
        # Pass through the new dense block
        out = self.fc1(out)
        out = self.relu(out)
        prediction = self.fc2(out)
        
        return prediction