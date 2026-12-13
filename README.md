# ScalePulse AI — Business Growth & Marketing Automation Platform

**Problem Statement 02:** AI-Powered Business Growth & Marketing Automation Platform

ScalePulse AI is a full-stack web platform that unifies sales lead conversion and marketing execution for SMBs and startups. It combines a **Hybrid AI architecture**—a Scikit-learn supervised ML pipeline for predictive lead scoring and the **Google Gemini API** for generative outreach, content creation, and campaign planning—backed by a live analytics dashboard.

---

## Core Modules & Features

1. **Intelligent Lead Management:** Full CRUD CRM pipeline (`New → Contacted → Qualified → Converted`) stored in SQLite with real-time stage updates.
2. **AI Lead Scoring:** Predicts a 0–100 conversion probability score, assigns a tier (`Hot`, `Warm`, `Cold`), and surfaces explainable top score drivers for every lead.
3. **Bulk CSV Import & Batch ML Scoring:** Includes a 1-click downloadable sample CSV and batch upload endpoint to score multiple leads simultaneously.
4. **Automated Follow-up Assistant:** Drafts personalised Email, WhatsApp, and LinkedIn DM follow-ups tailored to each lead's AI score, stage, and company profile.
5. **AI Content Marketing Studio:** Generates SEO blog outlines, Google & Meta ad copy, email newsletters, product descriptions, and LinkedIn posts by target audience and tone.
6. **Social Media Content Planner:** Schedules multi-channel posts across LinkedIn, Instagram, and X with AI-suggested captions, hashtags, and `Scheduled → Published` tracking.
7. **AI Marketing Campaign Generator:** Produces structured multi-channel campaign blueprints with target personas, INR budget splits, execution timelines, ad headlines, and projected KPIs.
8. **Interactive Campaign ROI & ROAS Simulator:** Real-time sliders for Ad Spend (₹), Avg CPC, Lead Conversion %, Close Rate %, and Avg Deal Value to forecast Clicks, Leads, Customers, CAC, Revenue, and ROAS—with 1-click budget sync to the Campaign Generator.
9. **Business Analytics Dashboard:** Live KPI cards, interactive Chart.js visualisations (AI Lead Tiers, Sales Pipeline Funnel, Acquisition Channels), and test-set ML model performance metrics.

---

## Hybrid AI & ML Architecture

* **Predictive ML Layer (Local CPU):** A Scikit-learn `Pipeline` with `PolynomialFeatures(degree=2)` interaction engineering, `StandardScaler`, and `OneHotEncoder` trained on a 3,000-row SMB lead dataset (`2,400` train / `600` stratified test). Three classifiers are benchmarked and the highest ROC-AUC model is automatically serialised to `models/lead_scorer.pkl`.
* **Generative AI Layer (Cloud API):** Google Gemini API (`gemini-2.5-flash`) powers follow-up drafting, marketing copy, social caption suggestions, and campaign blueprints, with an automatic offline smart-template fallback if no API key is configured.

### ML Lead Scoring Benchmark (600-Lead Stratified Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression (Selected)** | 85.67% | 93.70% | 84.44% | 88.83% | **0.9334** |
| **Gradient Boosting** | 86.67% | 89.35% | 91.11% | 90.22% | 0.9198 |
| **Random Forest** | 84.33% | 88.97% | 87.65% | 88.31% | 0.9003 |

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Backend** | Python, Flask, SQLite |
| **Machine Learning** | Scikit-learn, Pandas, NumPy, Joblib |
| **Generative AI** | Google Gemini API (`gemini-2.5-flash`), `python-dotenv`, `requests` |
| **Frontend** | HTML5, Tailwind CSS, Chart.js, Vanilla JavaScript |

---

## Project Structure

```text
scalepulse-ai/
├── app.py                  # Flask REST API, SQLite init, ML inference & Gemini integration
├── train_model.py          # 3,000-row dataset generator, 3-model benchmark & model export
├── requirements.txt        # Python dependencies
├── .gitignore              # Excludes venv, .env, cache, and local DB
├── data/
│   └── leads_dataset.csv   # Generated SMB lead scoring dataset
├── models/
│   ├── lead_scorer.pkl     # Auto-selected best ML pipeline (Logistic Regression)
│   └── metrics.json        # Saved evaluation metrics & model comparison
└── templates/
    └── index.html          # Single-page SaaS dashboard (all modules + Chart.js)
```
## Application Screenshots

### Business Analytics Dashboard
![Analytics Dashboard](screenshots/dashboard.png)

### Intelligent Lead Management & AI Scoring
![Leads & AI Scoring](screenshots/leads_scoring.png)

### Automated Follow-up Assistant
![Follow-up Assistant](screenshots/followup.png)

### AI Content Marketing Studio
![AI Content Studio](screenshots/content_studio.png)

### Social Media Content Planner
![Social Media Planner](screenshots/social_planner.png)

### Campaign Generator & ROI Simulator
![Campaign & ROI Lab](screenshots/campaign_roi.png)
---

## Setup & Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/JananiM2007/scalepulse-ai.git
   cd scalepulse-ai
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   source venv/Scripts/activate   # Windows Git Bash
   # venv\Scripts\activate        # Windows CMD
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Generate the dataset and train the ML model**
   ```bash
   python train_model.py
   ```

5. **Configure Gemini API key (optional)**
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
   *(If omitted, generative features automatically run via the built-in offline smart-template engine.)*

6. **Run the application**
   ```bash
   python app.py
   ```
   Open `[http://127.0.0.1:5000](http://127.0.0.1:5000)` in your browser.

---

## REST API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/leads` | `GET`, `POST` | List scored leads / add & ML-score a new lead |
| `/api/leads/<id>` | `PATCH`, `DELETE` | Update pipeline stage / remove a lead |
| `/api/leads/sample-csv` | `GET` | Download sample CSV for bulk upload |
| `/api/leads/bulk` | `POST` | Bulk CSV upload & batch ML scoring |
| `/api/followup` | `POST` | Generate personalised Email/WhatsApp/LinkedIn follow-up |
| `/api/content` | `POST` | Generate SEO blogs, ad copy, newsletters & posts |
| `/api/posts` | `GET`, `POST` | List & schedule social media posts |
| `/api/posts/suggest` | `POST` | AI-suggested social caption & hashtags |
| `/api/campaigns` | `GET`, `POST` | List & generate AI marketing campaign blueprints |
| `/api/analytics` | `GET` | Live KPIs, chart distributions & ML model metrics |