import torch
import torch.nn as nn

class CalorieRegressor(nn.Module):
    def __init__(self, input_size, hidden1, hidden2):
        super(CalorieRegressor, self).__init__()
        
        # Architecture Séquentielle paramtre dans config
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden1), # Couche 1
            nn.ReLU(),          #ReLu
            nn.Linear(hidden1, hidden2),    # Couche 2
            nn.ReLU(),          #ReLu
            nn.Linear(hidden2, 1)           # Sortie
        )

    def forward(self, x):
        return self.layers(x)
    
