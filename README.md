# Machine Learning Practicals

A collection of machine learning implementations including K-Fold Cross-Validation, classification tasks, and data analysis.

## Project Structure
```
ml Practicals/
├── Datasets/
│   ├── btcusd_1-min_data.csv
│   ├── Dataset of Diabetes  - Dataset of Diabetes .csv
│   ├── datasets.csv
│   ├── heart - heart.csv
│   ├── covid 19/
│   │   └── Covid Data.csv
│   ├── Nifty/
│   │   └── (Multiple stock CSV files)
│   ├── spotify/
│   │   └── spotify_churn_dataset.csv
│   └── student/
│       └── academic Stress level - maintainance 1.csv
├── p1.py through p16.py
└── requirements.txt
```

## Setup Instructions

### Prerequisites
- Python 3.x
- pip (Python package installer)

### Installation

1. Install required packages:
```bash
# Using pip
pip install pandas numpy scikit-learn

# Or install from requirements.txt
pip install -r requirements.txt
```

## Running the Programs

### K-Fold Cross-Validation (p16.py)
Performs K-Fold Cross-Validation using Logistic Regression:
```bash
python p16.py
```
- Uses heart disease dataset
- Performs 10-fold cross-validation
- Outputs accuracy for each fold and summary statistics

Features:
- Data loading and validation
- Automatic numeric feature selection
- Standardization of features
- Logistic Regression with cross-validation
- Detailed performance metrics

### Dataset Requirements
- CSV format
- Must contain numeric columns
- Last column is treated as the target variable
- Files should be in the Datasets directory

## Files to Exclude from Version Control
Create a `.gitignore` file containing:
```
# Python
__pycache__/
*.py[cod]
*$py.class

# Virtual Environment
venv/
env/
.env/
.venv/
practicals/

# IDE
.vscode/
.idea/

# Jupyter Notebooks
.ipynb_checkpoints

# Large datasets (optional)
# Datasets/*.csv
```

## Troubleshooting

### Common Issues and Solutions

1. ModuleNotFoundError
```bash
pip install pandas numpy scikit-learn
```

2. FileNotFoundError
- Ensure dataset files are in the correct directory
- Check file paths in the code match your directory structure

3. Convergence Warnings
- Increase max_iter in LogisticRegression if needed
- Current setting: max_iter=1000

4. Python Environment Issues
```bash
# For fish shell
source practicals/bin/activate.fish

# Or use system Python with
/usr/bin/python3 your_script.py
```

## Contributing
1. Fork the repository
2. Create your feature branch
3. Make your changes
4. Submit a pull request

## License
This project is open source and available under the MIT License.