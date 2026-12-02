# Agentic AI Data Scientist — V2

### Automated Machine Learning and Business Intelligence Platform

An end-to-end machine learning platform that automates
data analysis, model selection, hyperparameter optimization,
explainability, prediction and business intelligence through
a LangGraph-based agentic workflow.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-green)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-teal)
![Docker](https://img.shields.io/badge/Docker-Supported-blue)
![Tests](https://img.shields.io/badge/Local_Tests-172_passed-success)
![Coverage](https://img.shields.io/badge/Local_Coverage-69.42%25-green)

## Project Overview

Traditional machine learning development requires manual
data preparation, exploratory analysis, model comparison,
optimization and evaluation.

This platform automates these processes using a modular,
goal-driven agentic architecture with iterative improvement
and bounded optimization.

The platform supports general-purpose tabular machine
learning and includes banking customer churn analytics
as a practical business intelligence case study.

## Key Features

### Data Engineering

- CSV, Excel and MySQL data ingestion
- Automated data validation and cleaning
- Exploratory data analysis
- Adaptive preprocessing
- Feature engineering and feature selection
- Leakage-aware dataset splitting

### Automated Machine Learning

- Binary classification
- Multiclass classification
- Regression
- Unsupervised clustering
- Cross-validation
- Automated model comparison
- Hyperparameter optimization
- Classification threshold optimization
- Class imbalance handling
- Model persistence and reusable predictions

### Agentic AI

- LangGraph-based workflow orchestration
- Automated problem identification
- Model training and evaluation agents
- Goal-driven decision-making
- Iterative model improvement
- Configurable optimization budgets
- Automated stopping criteria
- Final evaluation and report generation

The agentic workflow uses deterministic decision logic
and does not require a paid LLM API.

### Explainable AI

- SHAP feature importance
- Global and local explanations
- Binary and multiclass explanations
- Regression explanations
- Automated explanation reports

### Banking Business Intelligence

- Customer churn analysis
- Customer risk scoring
- Customer segmentation
- Geographic and demographic analytics
- Product and membership analysis
- SQL-based business intelligence
- Evidence-based business recommendations
- Automated banking reports
- 15 banking visualizations

### Application and MLOps

- Interactive Streamlit frontend
- FastAPI prediction endpoints
- Saved-model prediction
- Model and experiment history
- MLflow experiment tracking
- Docker containerization
- Read-only MySQL integration
- Pytest automated testing
- GitHub Actions continuous integration

## System Architecture

```mermaid
flowchart TD
    A[CSV / Excel / MySQL] --> B[Data Validation]
    B --> C[Cleaning and EDA]
    C --> D[Problem Identification]

    D --> E[Supervised Learning]
    D --> F[Clustering]

    E --> G[Data Splitting]
    G --> H[Feature Engineering and Preprocessing]
    H --> I[Model Training]
    I --> J[Model Evaluation]
    J --> K{Improvement Required?}

    K -->|Yes| L[Hyperparameter Optimization]
    L --> I
    K -->|No| M[Final Evaluation]

    M --> N[SHAP Explainability]
    N --> O[Save Model and Reports]
    F --> O

    O --> P[FastAPI Predictions]
    O --> Q[MLflow Tracking]
    O --> R[Streamlit Dashboard]
    O --> S[Banking Intelligence]
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Agentic AI | LangGraph |
| Explainability | SHAP |
| Visualization | Matplotlib, Plotly |
| Frontend | Streamlit |
| Backend | FastAPI |
| Database | MySQL |
| Experiment Tracking | MLflow |
| Model Persistence | Joblib |
| Testing | Pytest, Coverage |
| Containerization | Docker, Docker Compose |
| Continuous Integration | GitHub Actions |

## Project Structure

```text
agentic-ai-data-scientist-v2/
├── .github/workflows/
│   └── ci.yml
├── agents/
├── analytics/
├── api/
├── core/
├── frontend/
├── scripts/
│   └── setup_docker.py
├── tests/
├── tracking/
├── main.py
├── streamlit_app.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
├── .dockerignore
└── README.md
```

## Installation

### Option 1: Docker

Prerequisites:

- Python 3
- Docker Engine or Docker Desktop
- Docker Compose

From the project root, run:

```bash
python3 scripts/setup_docker.py
docker compose up -d --build
docker compose ps
```

The setup script generates local database credentials
and configures a read-only MySQL account.

Existing configuration files are preserved.

### Application Services

| Service | URL |
|---|---|
| Streamlit | http://localhost:8505 |
| FastAPI documentation | http://localhost:8001/docs |
| MLflow | http://localhost:5001 |
| MySQL | localhost:3307 |

Stop the services:

```bash
docker compose stop
```

### Option 2: Local Python Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
mkdir -p data outputs
```

Run Streamlit:

```bash
python -m streamlit run streamlit_app.py
```

Run the command-line application:

```bash
python main.py
```

Run FastAPI:

```bash
python -m uvicorn api.app:app --port 8001
```

Local MySQL and MLflow features require their respective
services and configuration.

## Application Workflow

1. Upload a CSV or Excel dataset.
2. Inspect data validation and EDA results.
3. Select a prediction target or clustering objective.
4. Configure feature engineering and training settings.
5. Execute the automated ML workflow.
6. Review model performance and experiment history.
7. Generate SHAP explanations.
8. Save the trained model.
9. Predict new observations using Streamlit or FastAPI.

## FastAPI Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | API information |
| GET | /health | Health verification |
| GET | /models | Available saved models |
| GET | /models/{run_id} | Model metadata |
| POST | /predict | JSON predictions |
| POST | /predict/csv | Batch CSV predictions |

The prediction endpoints reuse saved models without
retraining them.

## Banking Case Study

The platform was evaluated using a banking customer
churn dataset containing 10,000 records.

### Business Analytics Results

| Metric | Result |
|---|---:|
| Total customers | 10,000 |
| Churned customers | 2,037 |
| Retained customers | 7,963 |
| Churn rate | 20.37% |
| Retention rate | 79.63% |
| Business insights | 10 |
| Customer clusters | 2 |
| SQL analytics queries | 7 |
| Generated visualizations | 15 |

### Churn Prediction Results

Random Forest held-out test results from the
banking case study:

| Metric | Score |
|---|---:|
| Accuracy | 84.20% |
| Precision | 59.71% |
| Recall | 68.52% |
| F1-score | 63.82% |
| ROC-AUC | 86.91% |

These results are dataset-specific and do not establish
production performance on future customer populations.

## Testing and Quality Assurance

The complete local test suite passed on December 2, 2026.

| Metric | Result |
|---|---:|
| Automated tests passed | 172 |
| Failed tests | 0 |
| Statement coverage | 69.42% |
| Statements covered | 3,049 / 4,392 |
| Execution time | 111.83 seconds |

Testing includes:

- Data ingestion and validation
- Machine learning engines and optimizers
- Agentic workflow
- SHAP explainability
- FastAPI endpoints
- Streamlit components
- MLflow tracking
- MySQL integration and permissions
- Banking analytics and visualizations
- End-to-end banking workflow

### Selected Module Coverage

| Module | Coverage |
|---|---:|
| Data Loader | 100% |
| LangGraph Optimization Graph | 100% |
| Multiclass Optimizer | 100% |
| Classification Optimizer | 99% |
| Regression Optimizer | 99% |
| Customer Segmentation | 95% |
| Preprocessing | 95% |
| SHAP Explainability | 90% |
| Banking Visualizations | 90% |
| Automatic MLflow Tracking | 89% |
| Banking Workflow | 78% |
| FastAPI | 77% |

### Run Portable Tests

```bash
MPLBACKEND=Agg ENABLE_MLFLOW_TRACKING=false RUN_MYSQL_TESTS=false RUN_BANKING_REPORT_TESTS=false python -m pytest tests/
```

The portable suite is expected to run 150 tests and
skip 22 local integration tests.

The complete integration suite additionally requires
the banking dataset, saved models, generated reports
and configured MySQL database.

GitHub Actions is configured to execute portable tests,
generate coverage reports and verify the Docker build.

## Security and Data Privacy

- Database credentials are excluded from Git.
- Local datasets and trained models are not published.
- MySQL frontend access uses a read-only account.
- Docker services are bound to localhost.
- Prediction APIs validate submitted input.
- Sensitive raw customer files are excluded from
  automatic experiment artifact logging.

Only trusted saved Joblib models should be loaded.

## Limitations

- Banking risk scores are historical demonstrations,
  not validated forecasts of future churn.
- Business associations do not establish causation.
- Clustering quality depends on dataset characteristics.
- Frontend coverage is lower than core ML coverage.
- Authentication and public production deployment
  are outside the current project scope.
- A fresh installation requires its own datasets,
  banking data import and trained models to reproduce
  the complete banking case study.

## Author

Sakshi Vishwakarma

M.Sc. Computer Science
National Institute of Technology, Tiruchirappalli

Interests: Artificial Intelligence, Machine Learning,
Data Science, Data Analytics and MLOps.

