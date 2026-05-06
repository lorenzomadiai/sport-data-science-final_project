# --------------------------------------------------
# 🧠 Imports
# --------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# --------------------------------------------------
# ⚙️  Setup device
# --------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --------------------------------------------------
# 📥 Load and prepare data
# --------------------------------------------------
df = pd.read_csv("data/merged_output.csv")
df = df[df["is_threat"] >= 0].copy()

# Separate and downsample
zero_threat = df[df["is_threat"] == 0]
non_zero_threat = df[df["is_threat"] > 0]

print(f"Original zero-threat rows: {len(zero_threat)}")
print(f"Original non-zero-threat rows: {len(non_zero_threat)}")
print(f"Original ratio: {len(zero_threat) / len(non_zero_threat):.2f} (zero:non-zero)")

zero_threat_sample = zero_threat.sample(frac=0.95, random_state=42)
df_reduced = pd.concat([non_zero_threat, zero_threat.drop(zero_threat_sample.index)], ignore_index=True)

new_zero = df_reduced[df_reduced["is_threat"] == 0]
new_non_zero = df_reduced[df_reduced["is_threat"] > 0]

print("\nAfter downsampling:")
print(f"Zero-threat rows: {len(new_zero)}")
print(f"Non-zero-threat rows: {len(new_non_zero)}")
print(f"New ratio: {len(new_zero) / len(new_non_zero):.2f} (zero:non-zero)")

# Features and target
X = df_reduced[["x", "y"]].values.astype(np.float32)
y = df_reduced["is_threat"].values.astype(np.float32).reshape(-1, 1)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
X_train_tensor = torch.tensor(X_train).to(device)
y_train_tensor = torch.tensor(y_train).to(device)
# Shuffle the training data
indices = torch.randperm(X_train_tensor.size(0))
X_train_tensor = X_train_tensor[indices]
y_train_tensor = y_train_tensor[indices]

# --------------------------------------------------
# 🧠 Define model
# --------------------------------------------------
class ThreatNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()  # Sigmoid to output threat probability

        )

    def forward(self, x):
        return self.model(x)

model = ThreatNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

# --------------------------------------------------
# 🏋️ Training
# --------------------------------------------------
losses = []
for epoch in tqdm(range(500), desc="Training"):
    model.train()
    optimizer.zero_grad()
    output = model(X_train_tensor)
    # Peso proporzionale alla minaccia target (più alta = più importante)
    weight = 1 + 1 * y_train_tensor  # puoi cambiare "4" per pesare di più o meno
    loss = torch.mean(weight * (output - y_train_tensor)**2)

    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    if epoch % 20 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

# plot training loss
plt.figure(figsize=(10, 5))
plt.plot(losses, label='Training Loss', color='blue')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training Loss Over Epochs')
plt.legend()
plt.grid()
plt.show()

# --------------------------------------------------
# ⚽ Pitch drawing function
# --------------------------------------------------
def draw_pitch(ax):
    line_color = 'black'
    line_width = 2

    # Outer boundaries
    ax.plot([0, 0], [0, 100], color=line_color, lw=line_width)
    ax.plot([0, 100], [100, 100], color=line_color, lw=line_width)
    ax.plot([100, 100], [100, 0], color=line_color, lw=line_width)
    ax.plot([100, 0], [0, 0], color=line_color, lw=line_width)

    # Midline and circle
    ax.plot([50, 50], [0, 100], color=line_color, lw=line_width)
    ax.add_patch(plt.Circle((50, 50), 9.15, edgecolor=line_color, lw=line_width, fill=False))
    ax.plot(50, 50, 'o', color=line_color, markersize=5)

    # Penalty and 6-yard areas
    ax.plot([0, 16.5], [21.1, 21.1], color=line_color, lw=line_width)
    ax.plot([16.5, 16.5], [21.1, 78.9], color=line_color, lw=line_width)
    ax.plot([16.5, 0], [78.9, 78.9], color=line_color, lw=line_width)

    ax.plot([100, 83.5], [21.1, 21.1], color=line_color, lw=line_width)
    ax.plot([83.5, 83.5], [21.1, 78.9], color=line_color, lw=line_width)
    ax.plot([83.5, 100], [78.9, 78.9], color=line_color, lw=line_width)

    ax.plot([0, 5.5], [36.8, 36.8], color=line_color, lw=line_width)
    ax.plot([5.5, 5.5], [36.8, 63.2], color=line_color, lw=line_width)
    ax.plot([5.5, 0], [63.2, 63.2], color=line_color, lw=line_width)

    ax.plot([100, 94.5], [36.8, 36.8], color=line_color, lw=line_width)
    ax.plot([94.5, 94.5], [36.8, 63.2], color=line_color, lw=line_width)
    ax.plot([94.5, 100], [63.2, 63.2], color=line_color, lw=line_width)

    ax.plot(11, 50, 'o', color=line_color, markersize=5)
    ax.plot(89, 50, 'o', color=line_color, markersize=5)

    ax.set_xlim(-10, 110)
    ax.set_ylim(-20, 100)
    ax.set_aspect('equal')
    ax.axis('off')

# --------------------------------------------------
# 🔮 Predict on 10 custom points and plot
# --------------------------------------------------
model.eval()
# Evaluate on test set
X_test_tensor = torch.tensor(X_test).to(device)
with torch.no_grad():
    y_pred_tensor = model(X_test_tensor)
y_pred = y_pred_tensor.cpu().numpy()
print(f"Test predictions shape: {y_pred.shape}")
# Perfomance metrics
from sklearn.metrics import mean_squared_error, r2_score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Test MSE: {mse:.4f}, R²: {r2:.4f}")

# Create a 100x100 grid of (x, y) positions
x = np.linspace(0, 100, 100)
y = np.linspace(0, 100, 100)
xx, yy = np.meshgrid(x, y)
grid_points = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)

# Predict with the trained neural network
with torch.no_grad():
    grid_tensor = torch.tensor(grid_points).to(device)
    grid_pred = model(grid_tensor).cpu().numpy().reshape(100, 100)

# --------------------------------------------------
# 🎨 Plot full field threat map
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 8))
draw_pitch(ax)

# Show heatmap
heatmap = ax.imshow(grid_pred, extent=[0, 100, 0, 100],
                    origin='lower', cmap='coolwarm', alpha=0.85)

cbar = plt.colorbar(heatmap, ax=ax)
cbar.set_label('Predicted Threat Level')

## 🏷️ Title and attack direction
ax.set_title("Threat Map Based on Ball Loss (Neural Network Prediction)\nSerie A – Premier League – La Liga",
             fontsize=16, loc='center', pad=20)

# 🧭 Add directional cue
ax.text(0.5, 0.9, "ATTACK DIRECTION  ➜", transform=ax.transAxes,
        fontsize=12, ha='center', va='bottom')

plt.xlabel("Field Width (m)")
plt.ylabel("Field Length (m)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Save model
torch.save(model.state_dict(), "threat_net.pth")
# --------------------------------------------------
