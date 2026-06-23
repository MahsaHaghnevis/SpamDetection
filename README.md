# Spam Classification with TF-IDF, SVD, and Neural Network

This project is developed for a **Numerical Linear Algebra** course.

The goal of the project is to classify SMS messages as **spam** or **ham** using text preprocessing, TF-IDF vectorization, SVD dimensionality reduction, and machine learning models.

---

## Project Pipeline

The general workflow of the project is:

```text
Raw SMS Dataset
→ Text Preprocessing
→ TF-IDF Vectorization
→ SVD Dimensionality Reduction
→ Classification
→ Evaluation
```

The preprocessing steps include:

```text
Lowercasing
Removing punctuation and numbers
Tokenization
Stopwords removal
Lemmatization
```

---

## Models

The project includes these main models:

```text
TF-IDF + SVD + Logistic Regression
TF-IDF + SVD + Neural Network
```

A comparison notebook is also included to compare the final results of Logistic Regression and Neural Network.

---

## Dataset

The dataset used in this project is the SMS Spam Collection Dataset.

The dataset file should be placed inside the `data/` folder:

```text
data/spam.csv
```

The original dataset contains labels such as:

```text
ham
spam
```

These labels are converted into numerical values:

```text
ham  → 0
spam → 1
```

---

## Project Structure

```text
## Project Structure

```text
spam-svd-project/
│
├── data/
│   └── spamCollection.csv
│
├── outputs/
│   ├── figures/
│   │   ├── logistic_vs_neural_network_comparison.png
│   │   └── model_comparison_chart.png
│   │
│   └── results/
│       ├── logistic_vs_neural_network_comparison.csv
│       └── model_comparison_results.csv
│
├── SmallDataModel/
│   ├── BOWShortData.ipynb
│   ├── SVDShortData.ipynb
│   ├── TFIDFWithoutSVD.ipynb
│   └── shortModelComparison.ipynb
│
├── SpamClassifier.ipynb
├── NNSpamClassifier.ipynb
├── comparison.ipynb
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Requirements

The main libraries used in this project are:

```text
numpy
pandas
scikit-learn
matplotlib
nltk
jupyter
notebook
```

Install all required packages using:

```bash
pip install -r requirements.txt
```

---

## How to Run

First, clone the project or open the project folder.

Then install the required packages:

```bash
pip install -r requirements.txt
```

Make sure the dataset file is placed here:

```text
data/spam.csv
```

Then run the notebooks in this order:

```text
1. model_2_real_dataset.ipynb
2. model_4_tfidf_svd_neural_network.ipynb
3. model_comparison_lr_vs_nn.ipynb
```

---

## Outputs

The project saves results and figures inside the `outputs/` folder.

```text
outputs/results/
outputs/figures/
```

The results folder is used for saved evaluation tables.  
The figures folder is used for saved charts and visual comparisons.

---

## Notes

The main focus of this project is the use of **SVD** for dimensionality reduction.

TF-IDF creates a high-dimensional text feature matrix.  
SVD reduces this feature space before classification.

This makes the project connected to numerical linear algebra while still solving a real text classification problem.

Developed by Mahsa Haghnevis
