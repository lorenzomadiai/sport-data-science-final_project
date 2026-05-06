
import matplotlib.pyplot as plt
import pandas as pd

# Carica il file CSV contenente i dati delle perdite di possesso
df = pd.read_csv("data/WC_ball_loss_threats_filtered.csv")

# Filtra i punti con pericolosità alta (>= 0.7)
high_threat_df = df[df["is_threat"] >= 0.5]

# print how many datapoints have threat greater than 0.9
print(f"Number of data points with threat greater than 0.9: {len(high_threat_df)}")

# Crea un grafico a dispersione
plt.figure(figsize=(10, 7))
plt.scatter(high_threat_df["x"], high_threat_df["y"], alpha=0.7, edgecolors='black', s=100)
plt.title("Ball Losses Leading to High Threat (≥ 0.9)")
plt.xlabel("X Position on Pitch")
plt.ylabel("Y Position on Pitch")
plt.xlim(0, 100)
plt.ylim(0, 100)
plt.grid(True)
plt.gca().invert_yaxis()  # Per allineare il campo alla vista tattica
plt.show()