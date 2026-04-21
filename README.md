# 🎓 AI-Based Teacher Effectiveness Predictor

> A production-ready Streamlit web application that leverages machine learning
>🔗 **Live Demo:** https://ai-teacher-effectiveness-predictor-zdhmwj2mk9mvbxsclelhvq.streamlit.app/
> to predict and compare teacher effectiveness based on academic and professional indicators.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Quick Start (Local)](#quick-start-local)
- [Deploy on Streamlit Cloud](#deploy-on-streamlit-cloud)
- [Upload to GitHub](#upload-to-github)
- [Feature Engineering](#feature-engineering)
- [Score Labels](#score-labels)
- [Tech Stack](#tech-stack)

---

## Overview

The **AI-Based Teacher Effectiveness Predictor** applies a trained
`RandomForestRegressor` (scikit-learn) to evaluate teaching quality.
Users enter three simple inputs — AI Knowledge score, GPA, and Year of Study —
which are automatically transformed into five model features before prediction.

---

## Features

| Feature | Description |
|---|---|
| 🔮 **Predict** | Single-teacher effectiveness prediction with score card |
| ⚖️ **Compare** | Side-by-side comparison of two teachers |
| 📊 **Analytics** | Model charts, feature importance, score distribution |
| ⬇️ **CSV Export** | Download prediction results as `.csv` |
| 🎨 **Dark UI** | Refined dark-academic aesthetic, mobile-friendly |

---

## Project Structure

```
Teacher-ML-Project/
│
├── app_1.py                  ← Main Streamlit application
├── generate_model_1.py       ← Script to create model/scaler/charts
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
│
├── model/
│   ├── best_model.pkl      ← Trained RandomForestRegressor
│   └── scaler.pkl          ← Fitted StandardScaler
│
└── charts/
    ├── actual_vs_predicted.png
    └── feature_importance.png
```

---

## Quick Start (Local)

### 1 — Clone / download the repo

```bash
git clone https://github.com/madhub2006/ai-teacher-effectiveness-predictor.git
cd Teacher-ML-Project
```

### 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Generate model & chart files

```bash
python generate_model.py
```

This creates `model/best_model.pkl`, `model/scaler.pkl`,
`charts/actual_vs_predicted.png`, and `charts/feature_importance.png`.

### 5 — Run the app

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501** 🎉

---

## Deploy on Streamlit Cloud

1. **Push your repo to GitHub** (see section below).

2. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.

3. Click **"New app"** → select your repository.

4. Set:
   - **Main file path:** `app.py`
   - **Branch:** `main`

5. Click **"Deploy!"** — Streamlit Cloud will install requirements and launch your app.

> **Note:** The `model/` and `charts/` directories **must be committed to your repo**.
> Run `python generate_model.py` locally, then `git add model/ charts/` before pushing.

---

## Upload to GitHub

```bash
# 1. Initialise git (if not already done)
git init

# 2. Generate model files first
python generate_model.py

# 3. Stage everything
git add .

# 4. Commit
git commit -m "Initial commit: AI Teacher Effectiveness Predictor"

# 5. Add remote (replace with your repo URL)
git remote add origin https://github.com/YOUR_USERNAME/Teacher-ML-Project.git

# 6. Push
git push -u origin main
```

---

## Feature Engineering

Raw inputs are converted into model features as follows:

| Feature | Formula |
|---|---|
| Attendance | `AI Knowledge × 10` |
| Feedback | `GPA ÷ 2` |
| Results | `GPA × 10` |
| Experience | `Year of Study` |
| Method | `AI Knowledge ÷ 2` |

All five features are passed through a **StandardScaler** before reaching
the model.

---

## Score Labels

| Label | Score Range | Meaning |
|---|---|---|
| 🌟 Excellent | ≥ 75 | Outstanding teaching effectiveness |
| 👍 Good | 50 – 74 | Solid performance with room to grow |
| ⚠️ Needs Improvement | < 50 | Targeted development recommended |

---

## Tech Stack

- **[Streamlit](https://streamlit.io)** — Interactive web UI
- **[scikit-learn](https://scikit-learn.org)** — RandomForestRegressor + StandardScaler
- **[joblib](https://joblib.readthedocs.io)** — Model serialization
- **[Pandas](https://pandas.pydata.org)** — Data manipulation
- **[NumPy](https://numpy.org)** — Numerical computing
- **[Matplotlib](https://matplotlib.org)** — Charting

---

## License

MIT © 2024 — Free to use, modify, and distribute.
