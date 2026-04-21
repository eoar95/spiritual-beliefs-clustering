# Three Worlds of Belief
### Exploratory Data Analysis & K-Means Clustering on Global Spiritual and Religious Beliefs

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Pew Research](https://img.shields.io/badge/Source-Pew%20Research%202023--2024-lightgrey) ![K-Means](https://img.shields.io/badge/Method-K--Means%20k%3D3-green) ![Countries](https://img.shields.io/badge/Countries-35-orange)

---

## Overview

This project explores a Pew Research dataset measuring five spiritual and religious belief dimensions across 36 countries (2023–2024). The goal was to discover insights organically — without external bias — following a step-by-step CRISP-DM approach.

**Central question:** Do religious affiliation and esoteric practices coexist, or are they mutually exclusive?

**Short answer:** The data found three distinct world profiles — not two.

---

## Dataset

**Source:** [Pew Research Center — Spirituality and Religion: How Does the U.S. Compare With Other Countries? (June 2025)](https://www.pewresearch.org/religion/2025/06/25/spirituality-and-religion-us-comparison-to-other-countries/)

**Coverage:** 36 countries representing approximately 4 billion people — roughly half the world's population.

**Variables measured (% of adults who...):**
| Variable | Description |
|---|---|
| `Religious affiliation` | Identify with a religion (Christianity, Islam, Buddhism, Hinduism, or other) |
| `Life after death` | Believe there is definitely/probably life after death |
| `Spirits in nature` | Believe parts of nature such as mountains, rivers or trees can have spirits or spiritual energies |
| `Pray daily` | Pray at least once a day |
| `Consult the future` | Consult a fortune teller, horoscope or other way to see the future |

### Setup

1. Download the dataset from the Pew Research link above
2. Save the CSV file in the same directory as the notebook
3. Rename it to match the filename in Step 1 of the notebook, or update the `pd.read_csv()` path directly

---

## Repository Structure

```
├── exploracion_creencias v2.0.ipynb   # Main analysis notebook (Steps 1–16)
├── exploracion_creencias v2.0.py      # Equivalent Python script
├── requirements.txt                   # Required libraries
└── README.md                          # This file
```

Output images are generated locally when the notebook is run (`.png` files, not versioned).

---

## Analysis Steps

| Step | Description |
|---|---|
| 1–4 | Load, recognition, data quality, column rename |
| 5–6 | Full country list, identification of missing data (Tunisia) |
| 7–8 | Coefficient of Variation, extreme countries per variable |
| 9 | Decision on Tunisia → `df_clean` (35 countries) |
| 10 | Pearson correlation matrix + heatmap |
| 11 | Exploratory scatter plots (3 selected pairs) |
| 12 | Lollipop charts — gap ranking + Consult the future ranking |
| 13 | Quadrant chart (manual segmentation by medians) |
| 14A | Distribution diagnostics — histograms, skewness, kurtosis, boxplots |
| 14B | Preprocessing (log1p + StandardScaler) + Elbow Method |
| 14C | K-Means k=3 — cluster assignment + comparison with Step 13 |
| 14D | Scatter matrix — all 10 variable pairs colored by cluster |
| 14E | Scatter matrix with 90% confidence ellipses |
| 14F | Discriminant pairs — individual high-resolution plots |
| 15 | Final storytelling visualization — *Three Worlds of Belief* |
| 16 | Colombia deep-dive — profile, rankings, position within cluster |

---

## Key Findings

**Three world profiles emerged from K-Means clustering (k=3):**

🔵 **Secular World (16 countries)** — Low religious practice, low esoteric consultation. Mainly Europe and East Asia. Notable: Poland has a 77-point gap between religious affiliation (96%) and daily prayer (19%) — religion as cultural identity, not daily practice.

🟢 **Institutional Faith (16 countries)** — High daily prayer, low esoteric consultation. Latin America, Africa, Southeast Asia. Unexpected finding: these countries average 63% in belief that nature has spirits — coexisting with formal religious practice.

🔴 **Spiritual Blend (3 countries: India, South Africa, Thailand)** — High across all dimensions simultaneously. Daily prayer, belief in nature spirits, AND consulting fortune tellers. This cluster broke the initial hypothesis that religious and esoteric beliefs are mutually exclusive.

**The variable pair that best separates the three clusters:**

`Pray daily` vs `Consult the future` — the only pair with **perfect separation** (no ellipse overlap at 90% confidence). Not coincidentally, these are also the two variables with the highest Coefficient of Variation in the dataset (CV = 55.6% and 62.5% respectively).

---

## Preprocessing Decisions

| Variable | Treatment | Reason |
|---|---|---|
| `Consult the future` | log1p → StandardScaler | Skewness = 1.998, Kurtosis = 4.133 → heavy right tail |
| All others | StandardScaler directly | Skewness within acceptable range (\|skew\| < 1) |

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scipy
scikit-learn
```

Install with:
```bash
pip install -r requirements.txt
```

---

## Author

**Edgar Ayala** — Operations Analytics & Business Performance  
Master's in Business Intelligence Analytics — Pontificia Universidad Javeriana (2026)  
[LinkedIn](https://www.linkedin.com/in/eoar95/)

---

*Data source: Pew Research Center 2023–2024. Analysis conducted independently for learning purposes.*
