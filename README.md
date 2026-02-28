# FinAccess Platform 🏦

> A secure, predictive loan risk assessment platform combining advanced ML modeling with a robust, scalable backend.

![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104.1-009688.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-EE4C2C.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Problem Statement
Traditional loan approval processes are often opaque and inherently biased against underrepresented demographics. FinAccess solves this by combining powerful predictive modeling techniques (Tabular, Temporal, and Relational) into an ensemble risk assessment engine, simultaneously ensuring transparent decision-making through automated fairness audits and explainable AI (SHAP).

## Architecture Overview

<details>
<summary>Click to expand architecture details</summary>

FinAccess utilizes a modern decoupled full-stack architecture:
- **Frontend**: Streamlit-based interactive dashboard for applicants to apply and admins to monitor system KPIs.
- **Backend API**: FastAPI framework supporting asynchronous concurrent ML processing via `ThreadPoolExecutor` and optimized PostgreSQL database transactions.
- **Machine Learning Core**: 
  - An ensemble prediction engine incorporating an XGBoost model for tabular features, a BiLSTM for temporal history, and a Graph Neural Network (GNN) for relational insights.
  - Explanations powered by SHAP.
- **Data Layer**: Asynchronous PostgreSQL with UUID indexing for efficient lookup.

*(Architecture Diagram PDF maintained by Team A)*
</details>

## Quick Start

### Prerequisites
- Python 3.11
- PostgreSQL (or Docker for containerized setup)

### Local Development Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd finaccess
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment**
   ```bash
   cp .env.template .env
   # Edit .env with your specific DATABASE_URL and SECRET_KEY
   ```

4. **Initialize Database**
   ```bash
   python -c "import asyncio; from db.database import init_db; asyncio.run(init_db())"
   ```

5. **Start the API Server**
   ```bash
   uvicorn api.main:app --reload
   ```

### Docker Setup
```bash
docker-compose up --build
```

## API Documentation

| Method | Path | Auth Required | Description |
|--------|------|---------------|-------------|
| GET | `/health` | No | System status check and loaded models verification |
| POST | `/auth/register` | No | Register a new user |
| POST | `/auth/login` | No | Login to receive a JWT access token |
| GET | `/auth/me` | Yes | Retrieve current logged-in user profile |
| POST | `/predict/single` | Yes | Submit a single loan application and receive risk score + SHAP values |
| GET | `/predict/{id}` | Yes | Retrieve details of a specific past forecast |
| POST | `/admin/predict/batch` | Yes (Admin) | Submit a CSV of multiple applicant records for batch scoring |
| GET | `/admin/stats` | Yes (Admin) | Fetch platform KPIs (Applications, Approval rate, Avg Risk) |
| GET | `/admin/applications`| Yes (Admin) | Retrieve paginated application history |
| GET | `/admin/fairness-report`| Yes (Admin)| Fetch demographic disparity metrics and True Positive Rates |
| GET | `/admin/benchmark-report`| Yes (Admin)| Fetch concurrent system load performance (Locust outputs) |

## ML Models
- **Tabular (XGBoost):** Processes structured data such as income, age, and loan amount to capture non-linear relationships.
- **Temporal (BiLSTM):** Analyzes sequence data like payment history over time.
- **Relational (GNN):** Identifies credit risk correlations across user networks and shared financial properties.
- **Fusion Engine:** A meta-learner that intelligently weights the outputs of the underlying models to generate the final Risk Score, heavily monitored for bias.

## Running Benchmarks
System concurrency is validated using Locust. To generate the final benchmark report:
```bash
python benchmarks/generate_report.py
```
*(Ensure Locust `_stats.csv` runs for 10, 50, and 100 users are present in the `benchmarks/` folder prior to generating)*

## Running Tests
Run the automated test suite using pytest:
```bash
pytest tests/ -v
```

## Deployment

Deploying FinAccess is configured seamlessly using Render.com via a blueprint YAML.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy)

**Manual Deploy Steps:**
1. Create a [Render account](https://render.com/) (Free tier available).
2. Go to `New` → `Blueprint` → connect your GitHub repository.
3. Apply the `render.yaml` configuration.
4. Once deployed, copy the API service URL and set it as the `API_URL` environment variable in your frontend service settings.

**Expected URLs:**
- **API (Swagger Docs):** `https://finaccess-api.onrender.com/docs`
- **Frontend Dashboard:** `https://finaccess-frontend.onrender.com`

*💡 Note: Render free tier instances enter sleep mode after 15 minutes of inactivity. When demonstrating the application, there may be a 30-60 second cold start delay on the first request.*

## Team
- **Data/ML (A1):** [Name]
- **DL/Graph (A2):** [Name]
- **Backend (B1):** [Name]
- **Frontend (B2):** [Name]

## License
MIT License
