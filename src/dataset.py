import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np

class CalorieDataset(Dataset):
    def __init__(self, csv_file, is_train=True):
        # 1. On charge le fichier CSV
        self.data = pd.read_csv(csv_file)
        self.is_train = is_train
        
        # 2. Nettoyage : On transforme 'male'/'female' en 0 et 1
        # (Sinon le code plante car il ne peut pas multiplier du texte)
        self.data['Sex'] = self.data['Sex'].map({'male': 0, 'female': 1})
        
        # 3. On définit les colonnes qu'on utilise
        self.features = ['Sex', 'Age', 'Height', 'Weight', 'Duration', 'Heart_Rate', 'Body_Temp']

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # On récupère les features et on convertit en Tenseur (chiffres pour PyTorch)
        x = torch.tensor(self.data.iloc[idx][self.features].values, dtype=torch.float32)
        
        if self.is_train:
            # On récupère la cible (Calories) et on applique le Logarithme
            y_val = self.data.iloc[idx]['Calories']
            y = torch.tensor(np.log1p(y_val), dtype=torch.float32)
            return x, y
            
        return x