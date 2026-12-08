# Google Stitch MCP Design Assets — CineNext AI (Team 39)

<!--
Project: CineNext AI — Team 39
File: design/stitch/README.md
Owner: @frontend
Contributing Agent: @leader (executed StitchMCP tool calls due to worker MCP context restriction)
AI Model: Gemini 4 Hydrogen (XHigh) / Gemini 4 Neon (XHigh)
Responsible Student: Quách Tú Mỹ
Purpose: Inventory of Google Stitch MCP design tokens, 4 screen previews, and Streamlit adaptation map
-->

## 1. Stitch Project & Design System

- **Project**: `CineNext AI — Team 39 Sequential Movie Recommender` (`projects/5473965346897709070`)
- **Design System**: `CineNext AI Dark Cinematic` (`assets/8629299808336215237`)
- **Mode & Shape**: `DARK`, `ROUND_EIGHT` (8px rounded surfaces), minimal animation, high-contrast academic legibility.
- **Core Palette** (stored in `design/stitch/design_tokens.json`):
  - Canvas background: `#0B0F1A` (deep navy)
  - Secondary / sidebar surface: `#131B2E`
  - Elevated card surface: `#182238` with `#263352` subtle border
  - Primary accent: `#6366F1` (indigo) | Secondary accent: `#8B5CF6` (violet)
  - Best-model highlight: `#10B981` (emerald)
  - Typography: `#F1F5F9` primary / `#94A3B8` secondary (`Space Grotesk` headings, `Inter` body, `JetBrains Mono` tabular metrics)

## 2. Generated Screens & Streamlit Mapping

| Screen | Stitch Screen ID | Saved Preview & Reference | Adapted Streamlit Page |
|---|---|---|---|
| **1. Project Overview** | `f06da8cf6007420f82366c76c406cd83` | `screens/1_overview.png`, `screens/1_overview.html` | `app/Home.py` |
| **2. Movie Recommendations** | `756a124bec6542a98d33c2c7e0ada3ef` | `screens/2_recommendations.png`, `screens/2_recommendations.html` | `app/pages/1_Recommendations.py` |
| **3. Model Evaluation** | `a4747645d46641239698eeaa5fd339ac` | `screens/3_evaluation.png`, `screens/3_evaluation.html` | `app/pages/2_Evaluation.py` |
| **4. About the Project** | `ddb36f34ad494afd8111a59b37aab719` | `screens/4_about.png`, `screens/4_about.html` | `app/pages/3_About.py` |

## 3. Adaptation Principle

Google Stitch is used strictly as a UI/UX design reference (layout hierarchy, dark cinematic color tokens, card framing, badge styling). The functional web application is implemented cleanly in native Streamlit (`app/`) with minimal CSS (`app/assets/theme.css`) and real CPU model inference (`src/inference/recommend_movies.py`) reading verified experiment outputs from `experiments/` and `data/processed/`. No Stitch credentials or secrets are stored in this directory.
