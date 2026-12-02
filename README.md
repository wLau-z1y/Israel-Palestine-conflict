# What Drives Online Controversy?

A computational analysis of Reddit discussions about the Israel-Palestine conflict, with a focus on whether controversiality is explained more by **comment content** or by **community and behavioural context**.

## Project Overview

This project uses the Kaggle dataset `reddit_opinion_PSE_ISR.csv` (Asaniczka, 2023), containing approximately 4.31 million Reddit comments posted between September 2023 and November 2026.

The analysis addresses four research questions:

1. Which textual, user, behavioural-context, and temporal features can predict comment controversiality?
2. How does controversiality differ among Pro-Israel, Pro-Palestine, and Neutral comments?
3. What are the main discussion topics in Israel-Palestine-related Reddit comments?
4. How do comment volume, controversiality, and political stance evolve over time?

> **Definition:** `controversiality` is Reddit's platform-generated indicator of mixed voting behaviour. It is not a direct measure of toxicity, extremism, misinformation, or factual inaccuracy.

## Analytical Workflow

### Block A: Preprocessing and Exploratory Data Analysis

Block A:

- removes duplicate, deleted, removed, and AutoModerator comments;
- excludes comment-level vote variables such as `ups`, `downs`, and `score` from prediction;
- creates lightly cleaned text for sentiment and stance classification;
- creates more strongly cleaned text for topic modelling;
- extracts structural and VADER sentiment features;
- examines overall controversiality, subreddit differences, comment volume, and temporal controversiality trends;
- saves reusable Parquet feature files.

Main outputs:

- `reddit_features_after_block_a.parquet`
- `reddit_model_sample.parquet`

### Block B: Controversiality Prediction and Ablation Study

Block B trains XGBoost classifiers using a temporal 70/15/15 train-validation-test split. The modelling sample contains 71,625 comments.

Feature configurations:

- **Text Only:** length, punctuation, capitalization, and VADER sentiment;
- **User Only:** account age, karma, and verification;
- **Community and Behavioural Context Only:** author, subreddit, and thread controversiality histories plus author-community interaction;
- **Full:** text, user, contextual, and temporal features;
- **Full + Stance:** all Full features plus stance probabilities, strength, and direction.

Reported metrics:

- ROC-AUC
- PR-AUC
- F1
- Precision
- Recall

Accuracy is not used as the primary Block B metric because only about 6.6% of the full corpus is labelled controversial.

### Block C: Topic Modelling and Stance Classification

#### Topic modelling

The final group LDA model uses a sample of 3,000 comments and seven topics:

1. State and Palestinian politics
2. Political perspectives and opinions
3. Human impact
4. Hamas and the Gaza war
5. Iran, Russia, and international relations
6. Genocide and anti-Zionism discourse
7. Historical and territorial claims

#### Stance classification

A sample of 3,000 comments was used to construct an AI-assisted stance-training dataset. Annotation categories were:

- Pro-Israel
- Pro-Palestine
- Neutral
- Unclear

`Unclear` comments were excluded from supervised training. The remaining labels are AI-assisted weak labels rather than fully human-verified ground truth.

Cleaned comments are represented using TF-IDF unigrams and bigrams and classified using class-balanced multiclass Logistic Regression. Although Logistic Regression is often introduced as binary, scikit-learn supports multiclass prediction by estimating one probability for each class and selecting the highest-probability stance.

Generated features:

- `stance_prob_israel`
- `stance_prob_palestine`
- `stance_prob_neutral`
- `stance_strength = 1 - P(Neutral)`
- `stance_direction = P(Pro-Israel) - P(Pro-Palestine)`

Main outputs:

- `stance_predictions.parquet`
- `stance_model.joblib`

## Key Results

### Descriptive findings

- Approximately 4.23 million comments remained after preprocessing.
- Overall controversiality was approximately 6.6%.
- Controversiality differed across communities, including approximately 11.1% in `worldnews`, 9.4% in `CombatFootage`, and 0.9% in `Palestine`.

### Stance findings

- Stance classifier accuracy: approximately 0.88
- Macro F1: approximately 0.69
- Predicted distribution: 84.10% Neutral, 11.20% Pro-Palestine, and 4.70% Pro-Israel
- Controversiality rates: 6.37% Neutral, 7.62% Pro-Palestine, and 7.60% Pro-Israel

Explicitly positioned comments were more likely to be labelled controversial than Neutral comments, but the difference between Pro-Israel and Pro-Palestine comments was negligible.

### Block B ablation findings

| Feature configuration | ROC-AUC | PR-AUC | F1 |
|---|---:|---:|---:|
| Text Only | 0.5663 | 0.4919 | 0.5985 |
| User Only | 0.5216 | 0.4417 | 0.6031 |
| Community and Behavioural Context Only | 0.9555 | 0.9316 | 0.8825 |
| Full | 0.9554 | 0.9306 | 0.8804 |
| Full + Stance | 0.9554 | 0.9306 | 0.8804 |

These results suggest that the historical behavioural-context features used in this analysis were more informative than the tested sentiment and surface-level textual features.

## Important Methodological Caution

Author, subreddit, and post controversiality histories are target-derived features. They should be calculated using training-period or strictly prior observations only. If they were calculated from the complete dataset before the temporal split, validation and test outcomes may leak into the predictors and inflate performance.

Accordingly, the high context-model results should be treated as exploratory unless leakage-safe historical encoding is confirmed.

## Project Structure

A suggested repository structure is:

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── block_a_preprocessing_eda.ipynb
│   ├── block_b_controversy_ablation.ipynb
│   └── block_c_stance_topics.ipynb
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── controversy_model.py
│   └── stance_model.py
├── reports/
│   ├── final_report.pdf
│   └── presentation.pdf
├── figures/
└── data/
    └── README.md
```

Do not commit the raw 4.31-million-row CSV or large generated Parquet files to a normal Git repository. Provide dataset acquisition instructions instead, or use Git LFS only if institutional storage rules permit it.

## Installation

Create a Python environment and install the core dependencies:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install pandas numpy pyarrow scikit-learn xgboost matplotlib seaborn nltk joblib openpyxl
```

Download the VADER lexicon once:

```python
import nltk
nltk.download("vader_lexicon")
```

## Running the Analysis

1. Download `reddit_opinion_PSE_ISR.csv` from the Kaggle dataset page and place it in the local data directory.
2. Run Block A to clean the data, generate features, create EDA outputs, and save the Parquet feature store.
3. Run Block C to train the stance classifier and save stance predictions.
4. Run Block B to merge the stance features and perform the controversiality ablation study.
5. Export the final figures and tables for the report.

Recommended execution order:

```text
Block A -> Block C -> Block B
```

Block C is run before Block B because Block B's Full + Stance configuration depends on the stance probabilities produced in Block C.

## Reproducibility

- Random seed: `42`
- Block B split: chronological 70% training, 15% validation, 15% testing
- Block B modelling sample: 71,625 comments
- LDA sample: 3,000 comments
- Stance annotation sample: 3,000 comments

For the AI-assisted stance annotation, record the exact LLM name and version, annotation date, annotation prompt, confidence threshold, number of `Unclear` cases, and any human-review procedure.

## Limitations

- Reddit users are not representative of the general population.
- Controversiality is a platform-specific binary indicator.
- The target class is highly imbalanced.
- AI-assisted stance labels may contain errors, especially for sarcasm, quotation, and implicit language.
- The stance classifier performs less evenly across minority classes than overall accuracy suggests.
- The tested text features focus mainly on sentiment and surface-level language.
- Richer toxicity, emotion, semantic, sarcasm, and argumentation features were not fully evaluated.
- Historical controversiality features may inflate prediction performance if not constructed using only prior observations.
- The analysis is observational and does not establish causality.

## Ethical Use

The models should be used for aggregate research and exploratory analysis, not automatic content removal or targeting individual users. Predictions can contain false positives and may reflect platform moderation practices or historical community biases.

## Data Source

Asaniczka. (2023). *Reddit Opinion: Israel-Palestine Conflict*. Kaggle. Add the exact Kaggle URL and access date in the final report and repository citation.

## Team and Course

- Course: SDSC3013
- Project: Computational analysis of controversiality in Israel-Palestine Reddit discussions
- Group: Group 6

Add member names, student IDs, and contribution details here if required by the course submission guidelines.
