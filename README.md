# Modeling Threat from Ball Loss in Football Using Spatial Event Data

Sports Data Science project focused on analyzing football possession turnovers using spatio-temporal event data, Kernel Density Estimation (KDE), and neural networks to identify dangerous ball-loss zones and effective pressing areas for tactical match preparation. :contentReference[oaicite:0]{index=0}

---

# Project Overview

The objective of this project was to develop a data-driven framework capable of helping football coaches and analysts answer tactical questions such as:

- Where are the most dangerous zones to lose possession?
- Which areas generate the highest opponent threat after turnovers?
- Where should pressing be applied to maximize ball recovery effectiveness?
- Which zones are most vulnerable to counter-attacks?

The project combines:
- spatial football analytics,
- event-based match data,
- heatmap visualization,
- neural-network-based threat estimation.

---

# Dataset

The analysis was conducted using the publicly available Wyscout spatio-temporal football event dataset containing:
- over 3.2 million match events,
- 1941 matches,
- detailed positional and contextual event metadata. :contentReference[oaicite:1]{index=1}

The project specifically focused on:
- Serie A
- Premier League
- La Liga

For each turnover event, the system analyzed whether a dangerous action or goal occurred within the following 15 seconds.

Each event included:
- ball-loss coordinates,
- timestamps,
- event types,
- attacking/defending teams,
- contextual match information,
- weighted threat values.

---

# Methodology

## Possession Turnover Detection

A custom pipeline was implemented to:
- detect possession changes,
- identify turnover sequences,
- track dangerous transitions,
- assign threat values to ball losses.

Threat values were weighted according to:
- goals,
- accurate shots,
- blocked shots,
- shots hitting the post,
- off-target attempts.

This created a quantitative estimate of how dangerous losing possession in a specific pitch area could be.

---

# Kernel Density Estimation (KDE)

Kernel Density Estimation was used to generate:
- spatial threat maps,
- tactical heatmaps,
- smooth danger distributions across the pitch.

The resulting heatmaps visually highlight:
- high-risk possession zones,
- dangerous counter-attacking areas,
- effective pressing regions.

These visualizations were designed to support tactical preparation and coaching analysis.

---

# Neural Network Threat Predictor

In addition to KDE, a fully connected neural network was trained to estimate:
- the threat associated with losing possession at position (x, y),
- generalized danger patterns across different leagues and teams.

The model architecture consisted of:
- 3 fully connected layers,
- spatial input features,
- continuous threat prediction output.

The neural network was designed to:
- improve generalization,
- capture abstract tactical patterns,
- support opponent-specific tactical simulations.

---

# Tactical Applications

The project explored several real-world football analytics applications:

## Opponent Analysis

- Identify opponent pressing strengths
- Detect vulnerable build-up zones
- Prepare tactical match plans

## Defensive Analysis

- Analyze effective pressing locations
- Study successful ball recoveries
- Improve transition defense

## Match Preparation

Example tactical scenarios were developed for:
- Inter Milan
- Lazio

The generated heatmaps highlighted:
- dangerous turnover areas,
- pressing opportunities,
- vulnerable tactical zones.

---

# Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- PyTorch
- Kernel Density Estimation (KDE)
- Neural Networks
- Wyscout Event Data
