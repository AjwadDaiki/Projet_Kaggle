import os

#CHEMINS
DATA_DIR = "data"
TRAIN_FILE = os.path.join(DATA_DIR, "train.csv")

#HYPERPARAMÈTRES DU MODÈLE
INPUT_SIZE = 7      # Nombre de features
HIDDEN_1 = 32       # Taille couche cachée 1
HIDDEN_2 = 16       # Taille couche cachée 2

#ENTRAÎNEMENT
LEARNING_RATE = 0.001  # Vitesse d'apprentissage S
BATCH_SIZE = 64        # Paquets de données
EPOCHS = 100           # Nombre d'itérations