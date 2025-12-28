import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# On charge les données
df = pd.read_csv('data/train.csv')

# HEATMAP 
plt.figure(figsize=(10, 8))

# On prend que les chiffres et on enleve l'ID
numeric_cols = df.select_dtypes(include=['number']).columns.drop('id')
sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap='coolwarm') # Heatmap avec de la deco
plt.title("Matrice de Corrélation") # Titre du graphe
plt.savefig("heatmap_proof.png") # Sauvegarde l'image
print("Image 1 (Heatmap) générée.")

# HISTOGRAMME
plt.figure(figsize=(10, 6))
sns.histplot(df['Calories'], kde=True, color='purple', bins=50)
plt.title("Distribution des Calories")
plt.savefig("dist_proof.png") # Sauvegarde l'image
print("Image 2 (Histogramme) générée.")