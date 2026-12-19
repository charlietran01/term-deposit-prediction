# Predicting Term Deposit Subscriptions with Machine Learning

**KNN vs. support vector machines on the UCI Bank Marketing dataset (R)**

Charlie Tran · MATH 4323 course project, University of Houston, Fall 2024
Team project with Jesus Leon, Diego Gutierrez, and John Kriekenbeek.

---

A Portuguese bank ran phone campaigns to sell term deposits. Calling everyone wastes money and annoys customers,
so the useful question is **which clients are likely to subscribe?** This project frames that as binary
classification. It compares K-nearest neighbors with linear and RBF-kernel support vector machines, each tuned by
cross-validation and evaluated on a held-out test set.

## Results

Held-out test set (20% of the cleaned data, n = 1,568, stratified). The positive class is **subscribed**, the
class the bank wants to find.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline: predict no one subscribes | 78.1% | n/a | 0.0% | n/a |
| KNN (k = 16) | 82.0% | 62.8% | 43.6% | 0.515 |
| SVM, linear kernel (C = 0.1) | 82.9% | 66.5% | 44.5% | 0.533 |
| **SVM, RBF kernel (C = 1, γ = 0.1)** | **83.0%** | **65.0%** | **48.5%** | **0.556** |

The RBF SVM is the best model. It beats the majority-class baseline by about 5 points of accuracy and finds about
half of the clients who subscribe; roughly two in three of the clients it flags actually subscribe. Recall is the
main limitation: the models miss about half of the subscribers, which is typical when one class is only about
23% of the data.

<p align="center">
  <img src="figures/svm_decision_boundary.png" width="70%" alt="RBF SVM decision boundary on balance and call duration">
</p>

The plot shows the RBF SVM refit on just two standardized features, account balance and last-call duration, to
show the shape of its non-linear boundary. Longer calls are the strongest sign of a subscription.

## Data and preprocessing

- **Source:** [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
  (Moro, Cortez & Rita, 2014; CC BY 4.0), `bank-full.csv`: 45,211 clients, 16 features, and the target `y`.
- **Missing values:** "unknown" entries were treated as missing and rows with any missing value were dropped,
  which leaves **7,842 clients** (22.8% subscribed). Most dropped rows have an unknown previous-campaign outcome,
  so the model applies to clients who were contacted in an earlier campaign.
- **Encoding:** multi-level categorical features (job, marital, education, contact, month, previous outcome) are
  frequency-encoded, so each category becomes its share of the data. This keeps the feature space small compared
  with one-hot encoding. Binary features become 0/1.
- **Scaling:** non-binary features are standardized to mean 0 and SD 1, since KNN and SVM are distance-based.

## Methods

- **KNN:** k from 1 to 20, chosen by 10-fold cross-validation on the training set.
- **SVM:** linear kernel with cost C in {0.001, 0.01, 0.1, 1, 5, 10}; RBF kernel with C in {0.1, 1, 10} and γ in
  {0.01, 0.1, 1}. Both are tuned by 10-fold cross-validation on the training set with `e1071::tune`.
- **Evaluation:** a stratified 80/20 split (seed 123). The test set is used once, for the final numbers above.

## Repository layout

```
R/analysis.R              end-to-end analysis: preprocessing, tuning, test metrics, figures
data/bank-full.csv        UCI Bank Marketing data (semicolon-separated)
data/bank-names.txt       variable descriptions from UCI
results/test_metrics.csv  held-out metrics written by R/analysis.R
figures/                  decision boundary and feature correlation plots
report/                   original course report (Quarto source and PDF)
```

## How to run

Requires R 4.x with `class`, `e1071`, `caret`, `ggplot2` and `corrplot`.

```bash
Rscript -e 'install.packages(c("class", "e1071", "caret", "ggplot2", "corrplot"))'
Rscript R/analysis.R     # about 4 minutes; SVM tuning is the slow part
```

## About the original report

`report/` holds the report as submitted in December 2024. When I revisited the project I found two problems in
its final metrics, and `R/analysis.R` corrects both:

1. The headline numbers (87.8% accuracy, 0.92 F1) came from refitting on the **full dataset and scoring the same
   data**, so they measure fit, not generalization. The tables above use only the held-out test set.
2. They used R's default positive class, which is "did not subscribe". F1 for the majority class is high almost
   by default; F1 for subscribers, the class that matters to the bank, is 0.56.

KNN's k is now also chosen by cross-validation rather than on the test set. Exact test numbers can differ a
little from the report's held-out tables because of package versions.

## Limitations and next steps

- **Call duration leaks the outcome.** UCI notes that duration isn't known until a call ends, so a model meant to
  decide *whom to call* should drop it. It is kept here to match the original study; removing it is the first
  change I'd make.
- **Class imbalance isn't handled directly.** Class weights, threshold tuning or resampling would trade some
  precision for the recall the bank likely cares about more. Precision-recall curves and AUROC would show that
  trade-off better than a single threshold.
- **Dropping rows with unknowns** discards 83% of the data. Treating "unknown" as its own category would let the
  model cover all clients.
