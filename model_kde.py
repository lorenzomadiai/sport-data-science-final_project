import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import matplotlib.patches as patches

# === Load and prepare data ===
df = pd.read_csv("data/Italy_ball_loss_threats_filtered.csv")
df = df[df["is_threat"] >= 0].copy()
df["log_threat"] = np.log1p(df["is_threat"])

# positions = df[["x", "y"]].T.values
# weights = df["is_threat"].values

'''
# Filter for team id 3161 (Inter Milan)
team_id = 3161
df = df[df["attacking_teamId"] == team_id]
positions = df[["x", "y"]].T.values
weights = df["is_threat"].values
'''

# Filter for team id 3162 (Lazio)
team_id = 3162
df = df[df["attacking_teamId"] == team_id]
positions = df[["x", "y"]].T.values
weights = df["is_threat"].values

print(len(df))
print(f"Number of unique matches: {df['matchId'].nunique()}")
# KDE
kde = gaussian_kde(positions, weights=weights, bw_method=0.2)
x = np.linspace(0, 100, 200)
y = np.linspace(0, 100, 200)
xx, yy = np.meshgrid(x, y)
grid_positions = np.vstack([xx.ravel(), yy.ravel()])
zz = kde(grid_positions).reshape(xx.shape)
zz = (zz - zz.min()) / (zz.max() - zz.min())


# === Field drawing adjusted for 100x100 scale ===
def draw_pitch(ax):
    # Field boundary
    ax.plot([0, 0], [0, 100], color='black')
    ax.plot([0, 100], [100, 100], color='black')
    ax.plot([100, 100], [100, 0], color='black')
    ax.plot([100, 0], [0, 0], color='black')

    # Halfway line
    ax.plot([50, 50], [0, 100], color='black')

    # Center circle
    ax.add_patch(plt.Circle((50, 50), 9.15, color='black', fill=False))
    ax.plot(50, 50, 'ko')  # center spot

    # Penalty areas (scaled for 100x100)
    ax.plot([0, 16.5], [21.1, 21.1], color='black')
    ax.plot([16.5, 16.5], [21.1, 78.9], color='black')
    ax.plot([16.5, 0], [78.9, 78.9], color='black')

    ax.plot([100, 83.5], [21.1, 21.1], color='black')
    ax.plot([83.5, 83.5], [21.1, 78.9], color='black')
    ax.plot([83.5, 100], [78.9, 78.9], color='black')

    # 6-yard boxes
    ax.plot([0, 5.5], [36.8, 36.8], color='black')
    ax.plot([5.5, 5.5], [36.8, 63.2], color='black')
    ax.plot([0, 5.5], [63.2, 63.2], color='black')

    ax.plot([100, 94.5], [36.8, 36.8], color='black')
    ax.plot([94.5, 94.5], [36.8, 63.2], color='black')
    ax.plot([100, 94.5], [63.2, 63.2], color='black')

    # Penalty spots
    ax.plot(11, 50, 'ko')
    ax.plot(89, 50, 'ko')

    # Direction arrow pointing LEFT in bottom-right corner
    arrow = patches.FancyArrow(90, 2, -15, 0, width=1.5, head_width=3, head_length=3, color='black')
    ax.add_patch(arrow)

    # Text label next to the arrow
    ax.text(82.5, 5, 'ATTACK', ha='center', va='bottom', fontsize=12, weight='bold')


    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect('equal')
    ax.axis('off')

# === Plot ===
fig, ax = plt.subplots(figsize=(12, 8))
contour = ax.contourf(xx, yy, zz, levels=15, cmap="coolwarm", alpha=0.9)
draw_pitch(ax)
cbar = plt.colorbar(contour, ax=ax, label="Normalized Threat")


# Titolo principale
plt.title("Threat Heatmap from Ball Recovered - Lazio", fontsize=16, pad=20)


# Sottotitolo subito sotto
ax.text(0.5, 1.01, "Offensive threat following ball recovery", 
        fontsize=12, color='black', ha='center', transform=ax.transAxes)


plt.show()