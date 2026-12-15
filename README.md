# Iris Flower Classification

A machine learning project that predicts the species of an Iris flower from
four physical measurements:

- Sepal length
- Sepal width
- Petal length
- Petal width

The project trains a Random Forest classifier, saves the trained model, and
provides a prediction script for making species predictions.

## Features

- Exploratory data analysis with Pandas, Matplotlib, and Seaborn
- 80/20 train-test split with a reproducible random seed
- Random Forest classification with 100 estimators
- Model persistence using Joblib
- Ready-to-run training and prediction scripts

## Dataset

The project uses the [Iris dataset](https://www.kaggle.com/datasets/uciml/iris),
a classic 150-record dataset with 50 samples from each of three species:

- `Iris-setosa`
- `Iris-versicolor`
- `Iris-virginica`

The CSV file is included at `data/iris.csv` and has the following columns:

| Column | Description |
| --- | --- |
| `SepalLengthCm` | Sepal length in centimeters |
| `SepalWidthCm` | Sepal width in centimeters |
| `PetalLengthCm` | Petal length in centimeters |
| `PetalWidthCm` | Petal width in centimeters |
| `Species` | Target species |

## Project Structure

```text
iris-classification/
├── data/
│   └── iris.csv
├── models/
│   └── best_model.joblib
├── notebooks/
│   └── eda.ipynb
├── src/
│   ├── predict.py
│   └── train.py
├── requirements.txt
└── README.md
```

## Installation

Requires Python 3.9 or newer.

### 1. Clone the repository

```bash
git clone https://github.com/Kavin-06/iris-classification.git
cd iris-classification
```

### 2. Create and activate a virtual environment

**macOS/Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows**

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

### Train the model

```bash
python src/train.py
```

The script trains the Random Forest model and saves it to
`models/best_model.joblib`.

### Make a prediction

```bash
python src/predict.py
```

The included example predicts the species for a flower with:

| Measurement | Value (cm) |
| --- | ---: |
| Sepal length | 5.1 |
| Sepal width | 3.5 |
| Petal length | 1.4 |
| Petal width | 0.2 |

Example output:

```text
Predicted species: Iris-setosa
```

To predict different measurements, update the `sample` DataFrame in
`src/predict.py` and run the script again.

### Explore the analysis

Launch Jupyter Notebook to open the EDA notebook:

```bash
jupyter notebook notebooks/eda.ipynb
```

## Model and Results

- **Algorithm:** Random Forest Classifier
- **Estimators:** 100
- **Train/test split:** 80% / 20%
- **Random seed:** 42
- **Test accuracy:** 100%

The reported accuracy was produced with the current dataset and split using
`src/train.py`.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook

## Contributing

Contributions are welcome. Fork the repository, create a feature branch,
and submit a pull request with a clear description of your changes.
