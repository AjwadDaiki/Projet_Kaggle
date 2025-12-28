import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset import CalorieDataset
from model import CalorieRegressor
import config as cfg

# Chargement
full_dataset = CalorieDataset(cfg.TRAIN_FILE, is_train=True)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_data, val_data = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_data, batch_size=cfg.BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=cfg.BATCH_SIZE)

#CALCUL DE LA BASELINE (Nul)
all_targets = torch.cat([y for _, y in train_loader])
mean_val = all_targets.mean()
baseline_mse = ((all_targets - mean_val) ** 2).mean().item()
print(f"BASELINE (Erreur Moyenne Naïve) : {baseline_mse:.5f} ---")

# Initialisation
model = CalorieRegressor(cfg.INPUT_SIZE, cfg.HIDDEN_1, cfg.HIDDEN_2)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)

print("Démarrage de l'entraînement")
for epoch in range(cfg.EPOCHS):
    # 1. Phase d'Apprentissage
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        y_pred = model(X_batch).squeeze()
        loss = criterion(y_pred, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # 2. Phase de Validation (Test)
    model.eval()
    val_loss = 0
    with torch.no_grad(): # On coupe le calcul de gradient pour le test
        for X_val, y_val in val_loader:
            pred_val = model(X_val).squeeze()
            val_loss += criterion(pred_val, y_val).item()

    if (epoch+1) % 10 == 0:
        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

print("Entraînement terminé sans pb")