import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import os
from src.lstm_model import StockLSTM

class ModelTrainer:
    def __init__(self, ticker, data_dir="data/processed", model_dir="models"):
        self.ticker = ticker
        self.data_dir = os.path.join(data_dir, ticker)
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Hyperparameters
        self.input_size = 1
        self.hidden_size = 64
        self.num_layers = 2
        self.output_size = 1
        self.learning_rate = 0.001
        self.epochs = 50
        self.batch_size = 32 # Added batch size!

    def load_data(self):
        """Loads train AND test data, converts to Tensors"""
        X_train = torch.tensor(np.load(os.path.join(self.data_dir, "X_train.npy")), dtype=torch.float32)
        y_train = torch.tensor(np.load(os.path.join(self.data_dir, "y_train.npy")), dtype=torch.float32).view(-1, 1)
        
        # Load validation data
        X_test = torch.tensor(np.load(os.path.join(self.data_dir, "X_test.npy")), dtype=torch.float32)
        y_test = torch.tensor(np.load(os.path.join(self.data_dir, "y_test.npy")), dtype=torch.float32).view(-1, 1)
        
        return X_train, y_train, X_test, y_test

    def train(self):
        print(f"🚀 Starting training for {self.ticker}...")
        
        X_train, y_train, X_test, y_test = self.load_data()
        
        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=False)
        
        model = StockLSTM(self.input_size, self.hidden_size, self.num_layers, self.output_size)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
        
        for epoch in range(self.epochs):
            model.train() 
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * batch_X.size(0)
                
            train_loss /= len(train_loader.dataset)
            
            model.eval() 
            with torch.no_grad():
                val_outputs = model(X_test)
                val_loss = criterion(val_outputs, y_test)
            
            # --- THE TELEMETRY UPGRADE ---
            # Instead of printing, we yield the metrics back to the dashboard
            yield epoch + 1, self.epochs, train_loss, val_loss.item()
            # -----------------------------

        # Save Model (This runs after the loop finishes)
        save_path = os.path.join(self.model_dir, f"{self.ticker}_lstm.pth")
        torch.save(model.state_dict(), save_path)
        print(f"💾 Model saved to {save_path}")

if __name__ == "__main__":
    trainer = ModelTrainer(ticker="GOOGL")
    trainer.train()