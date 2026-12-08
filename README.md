# Credit Risk MLOps — Home Credit Default Risk

An in-progress machine-learning operations project exploring an end-to-end credit-default risk workflow using the Home Credit Default Risk dataset.

The repository contains a modular Python pipeline for data ingestion, validation, transformation, model training, evaluation, and model pushing. It also includes configuration, experiment-tracking integration, a FastAPI serving scaffold, Docker and CI/CD placeholders.

> **Current status: Work in progress.** The training pipeline has implemented components, but the prediction pipeline, API application, Docker image, and GitHub Actions workflow files are not yet complete. This repository should not be treated as a fully deployed or production-ready credit-scoring service.

## Project goals

The intended workflow is:

```text
Home Credit dataset
        |
        v
Data ingestion and validation
        |
        v
Data transformation
        |
        v
Model training and comparison
        |
        v
Model evaluation and model pushing
        |
        v
Prediction API and deployment (planned)
        |
        v
Monitoring and ongoing evaluation (planned)
```

The project is designed to explore:

- Structured, modular ML pipeline components
- Schema-based data validation
- Model comparison across Logistic Regression, Random Forest, and LightGBM
- Evaluation using ROC-AUC, PR-AUC, F1, precision, and recall
- MLflow experiment tracking, with DagsHub integration
- Reproducible project configuration and packaging
- Containerization, CI/CD, and model monitoring as future milestones

## Technology

- Python 3.10+
- pandas, NumPy, scikit-learn, LightGBM
- FastAPI and Uvicorn (serving scaffold)
- MongoDB/PyMongo utilities and Kaggle data access
- MLflow, DVC, DagsHub
- Evidently and Pandera
- Docker and GitHub Actions (planned/incomplete)

## Repository structure

```text
.
├── config/                 # Model and dataset schema configuration
├── scripts/                # Dataset/schema helper scripts
├── src/
│   ├── components/         # Ingestion, validation, transformation, training, evaluation
│   ├── configuration/      # Database and MLflow configuration
│   ├── data_access/        # Dataset access helpers
│   ├── entity/             # Config and artifact data classes
│   ├── pipeline/           # Training pipeline orchestration
│   └── utils/              # Shared utilities
├── tests/                  # Test scaffolding; coverage is incomplete
├── app.py                  # API entry point scaffold
├── requirements.txt
└── pyproject.toml
```

## Local setup

Create and activate a Python 3.10 environment:

```bash
conda create -n creditrisk python=3.10 -y
conda activate creditrisk
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The project uses the Home Credit Default Risk dataset. Download the required competition data from Kaggle and place the expected CSV file in the configured local data path. Review the configuration and source code before running the pipeline; database credentials, Kaggle authentication, and MLflow/DagsHub settings may need local configuration.

The full training pipeline is not yet a one-command, fully verified setup. Follow the source modules and project notes as implementation progresses.

## Model development

The current model trainer defines three candidate classifiers:

- Logistic Regression
- Random Forest
- LightGBM

The trainer evaluates candidate models using ROC-AUC, PR-AUC, F1 score, recall, and precision, and selects a model based on ROC-AUC subject to a configured minimum threshold.

No validated model performance results are published in this README. Metrics should only be reported after running the pipeline against a documented data split and verifying the evaluation output.

## Current limitations and roadmap

- Complete and validate the end-to-end training pipeline with reproducible data/configuration.
- Add automated unit and integration tests.
- Implement the prediction pipeline and FastAPI endpoints.
- Complete the Dockerfile and CI/CD workflows.
- Add model/data monitoring and documented deployment instructions.
- Document model performance, validation methodology, and known limitations.

Credit-risk predictions can affect access to financial services. Any future model must be assessed for data quality, calibration, bias, explainability, privacy, and applicable regulatory requirements before real-world use. This project is not a lending decision system.

## Author

**Farhan Naeem**

- GitHub: [@farhannaeem00](https://github.com/farhannaeem00)
- LinkedIn: [Farhan Naeem](https://www.linkedin.com/in/farhan-naeem-297bb1373)
