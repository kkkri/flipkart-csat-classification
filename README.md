# Flipkart Customer Service Satisfaction (CSAT) Classification

Predicting which customer-support interactions end with a **dissatisfied customer**, and finding what drives low satisfaction, using one month of Flipkart support data.

**Project type:** EDA + Classification · **Contribution:** Individual · **Author:** Karissa Berti Khonglam

**Video Link:** [https://youtu.be/25s_QAGqGTc]

---

## Problem statement

Flipkart's support teams handle tens of thousands of interactions a month across inbound calls, outbound calls and email. After each one, the customer rates the experience on a 1–5 CSAT scale. This project:

1. identifies the drivers of customer dissatisfaction across channels, issue types, products and agent teams, and
2. builds a classification model that flags interactions likely to end with a dissatisfied customer (CSAT 1–3), so the business can step in early.

## Dataset

- **85,907 interactions**, 28 July – 31 August 2023, 20 columns
- Channel, issue category and sub-category, timestamps, customer remarks, order and product details, agent, supervisor, manager, tenure, shift and **CSAT score** (target)
- No duplicates. Order-level fields are about 80% missing; handling time is 99.7% missing.

## Approach

| Step | What was done |
|---|---|
| Data wrangling | Parsed timestamps; built first-response time; flagged 3,128 negative response times as logging errors; created the binary target (dissatisfied = CSAT 1–3, 17.5% of rows) |
| EDA | 20 charts following the Univariate–Bivariate–Multivariate (UBM) structure, each with insights and business impact |
| Hypothesis testing | Mann-Whitney U (response time), chi-square (channel), Kruskal-Wallis (tenure); all significant at p < 0.001 |
| Feature engineering | Missing-value flags, 99th-percentile capping, log transforms, time and workload features, text cleaning, VADER sentiment, TF-IDF, one-hot encoding, VIF check, Min-Max scaling |
| Modelling | Logistic Regression, Random Forest and XGBoost, each tuned with RandomizedSearchCV (3-fold stratified CV); class weights for the 4.7 : 1 imbalance |
| Explainability | XGBoost gain importance and permutation importance; an operational-features-only model as a robustness check |

## Key findings

- **Response time is the biggest operational driver.** Dissatisfaction rises from **11%** (first reply within 5 minutes) to **23%** (15–30 minutes) and **40%** (over 24 hours), in every channel.
- **Email underperforms:** 26.5% dissatisfied, versus about 17% on phone, and worse at every response speed.
- **Complex, third-party and high-value issues hurt most:** technician visits 36%, seller-cancelled orders 35%, installation/demo 28%; furniture, mobiles and appliances 32–34%; orders above ₹20,000 40%.
- **Agent experience matters:** agents on job training 20%, against 15% for agents with 61–90 days' tenure. Agent-level rates range from 0% to 46%.

## Model results (test set)

| Model | ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| **XGBoost (tuned), final model** | **0.786** | **0.526** | 0.666 | 0.363 | 0.470 |
| XGBoost | 0.782 | 0.523 | 0.641 | 0.372 | 0.470 |
| Random Forest (tuned) | 0.779 | 0.510 | 0.678 | 0.350 | 0.462 |
| Logistic Regression (tuned) | 0.774 | 0.494 | 0.651 | 0.356 | 0.460 |
| Logistic Regression | 0.774 | 0.494 | 0.651 | 0.354 | 0.459 |
| Random Forest (overfit: train AUC 1.00) | 0.760 | 0.456 | 0.414 | 0.485 | 0.447 |

At the F1-optimal threshold of **0.60**, the final model flags **19%** of interactions and catches **51%** of dissatisfied customers at **47% precision**, 2.7 times better than random. A model using only operational features (no customer remarks) still reaches **ROC-AUC 0.711**, so risk can be scored as soon as an interaction closes.

## Recommendations

1. A first-response target of **15 minutes or less**; under 5 minutes for priority queues and orders above ₹5,000
2. An **email improvement programme**: reply targets, templates, and escalation to a call
3. **Specialist queues** for installation, technician visits, seller cancellations and big-ticket products
4. Stronger **onboarding and coaching**, modelled on top-performing agents and teams
5. **Extra capacity in the 9 am – 12 pm peak**
6. A **daily recovery list** from the model, with an A/B test to measure the CSAT lift

## Repository contents

| File | Description |
|---|---|
| `Flipkart_CSAT_Classification.ipynb` | Full notebook: data cleaning, EDA, hypothesis tests, feature engineering, models, explainability |
| `Flipkart_CSAT_Report.pdf` | Concise report of findings and recommendations |
| `Customer_support_data.csv` | Dataset used in the project |
| `requirements.txt` | Python libraries needed to run the notebook |

## How to run

```bash
git clone https://github.com/kkkri/flipkart-csat-classification.git
cd flipkart-csat-classification
pip install -r requirements.txt
jupyter notebook Flipkart_CSAT_Classification.ipynb
```

Keep `Customer_support_data.csv` in the same folder as the notebook, then use **Run All**. The whole notebook runs top to bottom without errors in about 4–6 minutes. It also runs on Google Colab: upload the notebook and the CSV, then choose Runtime › Run all.

## Tools

Python · pandas · NumPy · Matplotlib · Seaborn · SciPy · scikit-learn · XGBoost · VADER Sentiment · joblib
