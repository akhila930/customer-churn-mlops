# Customer Churn Prediction — MLOps Midterm

This repository implements the STDE 301 MLOps midterm requirements using the supplied customer churn training and testing CSV files.

## Main artifact

`notebooks/customer_churn_mlops.ipynb` is the single detailed coding notebook. It contains:
- data ingestion and quality checks
- preprocessing
- exploratory analysis
- train/validation split
- Logistic Regression, Random Forest, and HistGradientBoosting
- validation and final test evaluation
- MLflow experiment tracking
- model artifact creation
- notebook-level validation checks

## MLOps components

- **DVC:** dataset versioning and reproducible pipeline metadata
- **MLflow:** experiment, parameter, metric, and model tracking
- **Pytest:** automated tests in `tests/test_pipeline.py`
- **Git/GitHub:** source-code version control
- **GitHub Actions:** automatically runs Pytest on push and pull request
- **DVC pipeline:** `dvc.yaml` can execute the notebook and track generated model/metrics

## Project structure

```text
customer_churn_mlops/
├── data/
│   └── raw/
│       ├── customer_churn_train.csv
│       └── customer_churn_test.csv
├── notebooks/
│   └── customer_churn_mlops.ipynb
├── models/
├── reports/
├── tests/
│   └── test_pipeline.py
├── .github/
│   └── workflows/
│       └── tests.yml
├── params.yaml
├── dvc.yaml
├── requirements.txt
├── requirements-ci.txt
├── .gitignore
├── .dvcignore
├── README.md
└── SETUP_GUIDE.md
```

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

Then run the notebook from the repository root:

```bash
jupyter notebook
```

or:

```bash
jupyter lab
```

After MLflow has logged runs, launch the local MLflow UI:

```bash
mlflow server --port 5000
```

Then open `http://localhost:5000`.

Run tests:

```bash
pytest -q
```

Run the DVC pipeline after DVC has been initialized and the data is tracked:

```bash
dvc repro
```

## Important dataset observation

The supplied training CSV has one completely empty row; the notebook removes that all-null row. The testing CSV has no missing values.

The notebook also compares validation and final test performance because the supplied train/test files have noticeable distribution differences. A large performance drop on the final test set should be reported and discussed rather than hidden.
