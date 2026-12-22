# Heart Disease Risk Predictor

A small machine learning project I built while learning Python, data
analytics and ML in my second year of BCA. It generates a synthetic
heart-disease-like dataset, trains three classification models, compares
them properly, saves the best one, and lets you predict a risk
probability from the command line.

**Important:** the data in this project is synthetic — I generated it
myself with NumPy (see `src/data.py`). This is a learning project only
and is **not medical advice**. Please don't use it for real health
decisions.

## What it does

- Generates a seeded synthetic dataset (800 rows by default) with
  realistic-looking features: age, sex, chest pain type, resting blood
  pressure, cholesterol, fasting blood sugar, max heart rate, exercise
  angina, oldpeak and number of major vessels.
- Preprocesses the data inside a scikit-learn `Pipeline`:
  `StandardScaler` for numeric columns and `OneHotEncoder` for the
  text columns, combined with a `ColumnTransformer`. Keeping this
  inside the pipeline means training and prediction always use exactly
  the same steps.
- Splits the data into train/test sets (80/20, stratified).
- Trains and compares three models:
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
- Reports accuracy, precision, recall, F1 score and ROC-AUC for each.
- Saves the best model (by ROC-AUC) with joblib.
- Predicts a risk probability for one person from CLI arguments.

## Results on the synthetic data

One run with the default settings (800 rows, seed 42) gave:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.750 | 0.753 | 0.753 | 0.753 | 0.799 |
| Random Forest | 0.719 | 0.725 | 0.716 | 0.720 | 0.767 |
| Gradient Boosting | 0.719 | 0.714 | 0.741 | 0.727 | 0.756 |

Logistic regression won here, which honestly surprised me a little —
but it makes sense, because I generated the labels from a logistic-style
risk score, so a linear model matches how the data was made. That was a
good lesson for me: the "best" model depends on the data, not on how
fancy the model sounds. These numbers only describe my synthetic data;
they say nothing about real patients.

## Tech stack

- Python 3.10+
- pandas and NumPy for data handling
- scikit-learn for preprocessing, models and metrics
- joblib for saving/loading the trained model
- pytest for tests

## Setup

```bash
git clone https://github.com/Shhrinkss/heart-disease-risk-predictor.git
cd heart-disease-risk-predictor
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Train the models and save the best one:

```bash
python -m src.cli train
```

You can also change the dataset size/seed, and save the generated CSV:

```bash
python -m src.cli train --n-samples 1000 --seed 7 --save-data data/synthetic_heart_data.csv
```

Predict for one person (train first, so `models/best_model.joblib` exists):

```bash
python -m src.cli predict \
  --age 55 --sex male --chest-pain-type asymptomatic \
  --resting-bp 140 --cholesterol 260 --fasting-blood-sugar 0 \
  --max-heart-rate 145 --exercise-angina 1 \
  --oldpeak 1.5 --num-vessels 1
```

Example output:

```text
Model used: logistic_regression
Estimated risk probability: 0.878 (87.8%)
This is on the higher side of the 0.5 mark.
Note: trained on synthetic data for learning only, not medical advice.
```

Run the tests:

```bash
python -m pytest
```

## Project structure

```text
heart-disease-risk-predictor/
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── data.py      # synthetic dataset generation
│   ├── model.py     # preprocessing, training, evaluation, save/load, predict
│   └── cli.py       # train and predict commands
└── tests/
    ├── test_data.py
    └── test_model.py
```

Trained models are saved to `models/` and generated CSVs to `data/`
when you run the CLI; both are git-ignored.

## What I learned

- How to build a proper scikit-learn pipeline so preprocessing can't
  leak or drift between training and prediction.
- Why accuracy alone is not enough, and what precision, recall, F1 and
  ROC-AUC each tell you.
- How to compare models fairly on the same test split and save the
  winner for later use.

Next, I want to try this same pipeline structure on a real, properly
sourced dataset and add cross-validation.

## Author

**Rinku Kumawat** — second-year BCA student at Avantika University,
Ujjain. I'm learning Python, data analytics and machine learning, and
I build small projects like this to practise. GitHub:
[@Shhrinkss](https://github.com/Shhrinkss)

## License

MIT — see [LICENSE](LICENSE).
