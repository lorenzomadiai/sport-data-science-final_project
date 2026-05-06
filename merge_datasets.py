import pandas as pd

# Percorsi ai tuoi file CSV
csv1 = "data/England_ball_loss_threats_filtered.csv"
csv2 = "data/Italy_ball_loss_threats_filtered.csv"
csv3 = "data/Spain_ball_loss_threats_filtered.csv"

# Leggi tutti i file
df1 = pd.read_csv(csv1)
df2 = pd.read_csv(csv2)
df3 = pd.read_csv(csv3)

# Unisci i DataFrame
df_combined = pd.concat([df1, df2, df3], ignore_index=True)

# Salva il file unito
df_combined.to_csv("data/merged_output.csv", index=False)

print("File uniti correttamente! Righe totali:", len(df_combined))

# SAve the combined DataFrame to a new CSV file
df_combined.to_csv("data/merged_output.csv", index=False)