# Safety Framework

Safety Framework is an experimental NLP project for comparing toxicity and cyberbullying classifiers across different text domains. It combines exploratory data analysis, baseline text models, a fine-tuned HateBERT classifier, context-adaptive probability thresholds, toxic-span explainability, and error analysis.

The project is implemented primarily in two Jupyter notebooks:

- `notebooks/EDA.ipynb` explores the data distributions and context behind YouTube toxicity labels.
- `notebooks/Modelling.ipynb` cleans the data, trains and compares models, tunes thresholds, analyzes toxic spans, and exports evaluation artifacts.

## Overview

The cyberbullying dataset is used as the source-domain training and validation set. It contains text, platform, label, and annotated toxic-span offsets. The YouTube dataset is used as an out-of-domain test set and contains translated video titles and comments, language, sentiment, toxicity, and spam labels.

The modeling pipeline evaluates three approaches:

1. **Complement Naive Bayes** with word and character TF-IDF features.
2. **Random Forest + TruncatedSVD** over the same combined text features.
3. **HateBERT** fine-tuned for binary toxic/non-toxic classification.

In addition to standard classification, the project compares:

- Default versus FPR-calibrated decision thresholds.
- Global and comment-length-adaptive thresholds.
- Whole-comment versus token-occlusion toxic-span highlighting.
- Failure patterns across short, long, and zero-word comments.
- Data suitable for further visual analysis in Orange Data Mining.

## Repository Contents

| Path | Description |
| --- | --- |
| `cyberbullying.csv` | 75,000 source-domain text samples with labels, platforms, and toxic-span offsets. |
| `youtube_finished.csv` | 45,000 YouTube video/comment records with translated text and sentiment, toxicity, and spam labels. |
| `notebooks/EDA.ipynb` | Dataset quality checks, label merging, sentiment analysis, VADER analysis, and LDA context analysis. |
| `notebooks/Modelling.ipynb` | Training, cross-domain evaluation, thresholding, toxic-span explainability, and error analysis. |
| `requirements.txt` | Pinned Python environment for the analysis and modeling work. |
| `results/final_model_comparison.csv` | Validation and YouTube test metrics for all models. |
| `results/threshold_config.json` | Default, global, and context-adaptive threshold configuration. |
| `results/threshold_results.csv` | Precision, recall, FPR, and confusion-matrix metrics for threshold strategies. |
| `results/hatebert_training_history.csv` | HateBERT training and validation history for two epochs. |
| `results/toxic_span_evaluation.csv` | Character-level toxic-span evaluation for the whole-comment and occlusion methods. |
| `results/toxic_span_threshold_tuning.csv` | Character-level results across token-importance thresholds. |
| `results/feature_coverage.csv` | Active-feature and zero-feature coverage across datasets and comment slices. |
| `results/error_feature_summary.csv` | Mean linguistic features for true positives, true negatives, false positives, and false negatives. |
| `results/orange/youtube_error_analysis.csv` | Row-level YouTube predictions and error categories for Orange Data Mining. |

## Data

### Cyberbullying Dataset

The source dataset has 75,000 rows and these columns:

- `id`
- `text`
- `label`
- `platform`
- `toxic_span_start`
- `toxic_span_end`

The original dataset contains seven labels:

- `Harassment_Stalking`
- `Homophobia_LGBTQphobia`
- `Misogyny_Sexism`
- `Profanity_Insult`
- `Racism_Xenophobia`
- `Religious_Hate`
- `Non_Toxic`

The six toxic classes are merged into a binary `Toxic` label, producing approximately 64,286 toxic and 10,714 non-toxic samples.

### YouTube Dataset

The YouTube dataset has 45,000 rows and includes translated video titles and comments. It is used to test cross-domain generalization after rows without usable comments or with spam labels are removed.

The full model test set contains 43,945 comments. It is also divided into:

- Short comments: 17,912 samples, 1-5 words.
- Long comments: 22,888 samples, more than 5 words.
- Zero-word comments: 3,145 samples.

The YouTube label distribution differs substantially from the balanced source classes, making accuracy a weak standalone measure. F1, macro F1, false-positive rate, precision-recall AUC, and the confusion matrix provide more useful comparisons.

## EDA Findings

Key findings from `EDA.ipynb` include:

- Converting the six toxic source classes to a binary label creates a roughly 6:1 toxic/non-toxic imbalance.
- VADER classifies 60.0% of extracted toxic spans as negative, 25.7% as neutral, and 14.3% as positive.
- Every non-toxic row has an empty toxic span. Toxic spans in the source dataset average about 9.28 words.
- In the YouTube analysis, positive or neutral sentiment does not always indicate a genuinely benign comment; video context can strongly influence labels.
- Geopolitics/conflict video contexts have substantially higher toxic-label rates than entertainment or cooking contexts.
- The analysis identified substantial possible label noise and contextual false positives in the YouTube data.

## Modeling Workflow

`Modelling.ipynb` follows this workflow:

1. Remove reference-node suffixes, normalize text, and detect duplicate or conflicting labels.
2. Convert source labels to binary toxic/non-toxic labels.
3. Create a stratified 80/20 train-validation split.
4. Remove URLs and normalize YouTube text for cross-domain inference.
5. Fit word and character TF-IDF features for the baseline models.
6. Evaluate Complement Naive Bayes and Random Forest with TruncatedSVD.
7. Fine-tune `GroNLP/hateBERT` for binary classification.
8. Compare validation and YouTube test performance.
9. Tune global and context-adaptive thresholds with a 5% maximum false-positive constraint.
10. Explain toxic spans with token occlusion and character-level annotation metrics.
11. Export prediction, threshold, coverage, and error-analysis artifacts.

## Model Results

All three models achieve 1.0 on the 630-sample source-domain validation set.

| Model | YouTube Accuracy | YouTube Precision | YouTube Recall | YouTube Macro F1 | YouTube FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complement Naive Bayes | 0.3804 | 0.0544 | 0.8177 | 0.3145 | 0.6393 |
| Random Forest + SVD | 0.0431 | 0.0430 | 0.9995 | 0.0413 | 0.9999 |
| HateBERT | 0.1880 | 0.0463 | 0.9117 | 0.1782 | 0.8445 |

The validation results should not be generalized as cross-domain performance. The YouTube test set demonstrates substantial domain shift and severe false-positive behavior for the baseline models.

## Threshold Results

The project configures an FPR ceiling of 5% and produces three HateBERT threshold strategies:

| Strategy | Threshold | Accuracy | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 0.5000 | 0.1890 | 0.0452 | 0.9150 | 0.8427 |
| Global | 0.9993305 | 0.9223 | 0.1608 | 0.2036 | 0.0464 |
| Context-adaptive | Short 0.9984093 / Long 0.9995226 / Zero-word 0.9993305 | 0.9240 | 0.1557 | 0.1849 | 0.0437 |

The calibrated thresholds greatly reduce false positives, but also reduce recall. This is a deliberate precision/FPR tradeoff and is not a claim that the default 0.5 threshold is universally invalid.

## Toxic-Span Explainability

The notebook applies token occlusion to identify character regions that have the greatest influence on HateBERT's toxicity score. It compares selective highlighting with a whole-comment baseline.

| Method | Character Precision | Character Recall | Character F1 |
| --- | ---: | ---: | ---: |
| Whole-comment baseline | 0.6522 | 1.0000 | 0.7895 |
| Token occlusion | 0.6676 | 0.8336 | 0.7414 |

The whole-comment baseline has perfect recall but lower precision. The occlusion method identifies a smaller portion of each comment, with slightly higher character precision but lower character recall.

## Error Analysis

Row-level YouTube predictions are exported to `results/orange/youtube_error_analysis.csv`, including:

- Toxicity and prediction labels.
- Comment length group.
- Word and character counts.
- Punctuation and uppercase ratios.
- Active and zero-valued feature counts.
- Toxicity score and adaptive threshold.
- Default, global, and adaptive prediction outcomes.
- TP, TN, FP, FN error categories.
- Detected language and original toxicity label.

The feature summary shows that false-negative comments tend to have higher word and character counts and lower probability scores than true positives. False positives can receive nearly 1.0 toxicity scores, confirming that probability calibration alone cannot resolve every context mismatch.

## Environment

Install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The environment includes Jupyter, pandas, NumPy, scikit-learn, SciPy, seaborn, matplotlib, NLTK, PyTorch, Transformers, Hugging Face Hub, wordcloud, and Orange-export-compatible dependencies.

Launch the notebooks with:

```bash
jupyter notebook
```

Run `notebooks/EDA.ipynb` before `notebooks/Modelling.ipynb`. The modeling notebook expects both CSV datasets in the repository root. HateBERT training is GPU-dependent in the notebook's full fine-tuning branch: if no GPU is available, the notebook uses CPU partial fine-tuning for the final transformer layers.
