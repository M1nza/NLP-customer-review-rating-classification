
# NLP-Based Customer Review Rating Classification

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Text%20Classification-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-green)
![NumPy](https://img.shields.io/badge/NumPy-Deep%20Learning-013243)
![Accuracy](https://img.shields.io/badge/Validation%20Accuracy-67.9%25-brightgreen)
![Dataset](https://img.shields.io/badge/Dataset-377K%20Reviews-blue)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?logo=kaggle)

## Overview

An end-to-end Natural Language Processing (NLP) and machine learning system for predicting customer star ratings from unstructured Google Maps review text.

The project addresses five-class text classification through statistical text representation, linguistic feature engineering, classical machine learning, sequence-based deep learning and weighted ensemble learning.

The final reported ensemble achieved **67.9% validation accuracy**, combining Support Vector Machines, LightGBM and a Long Short-Term Memory (LSTM) neural network implemented entirely from scratch using NumPy.

The project also incorporates unsupervised topic modelling to identify recurring themes and behavioural differences between positive and negative customer reviews.

## Project Highlights

- 288,000 labelled training reviews.
- 89,100 unlabelled test reviews.
- Five-class customer rating prediction.
- 100,016-dimensional development feature space.
- 16 handcrafted linguistic features.
- Systematic model benchmarking and hyperparameter optimization.
- LSTM implementation from scratch using NumPy.
- Weighted machine learning and deep learning ensemble.
- LDA-based customer feedback topic modelling.
- Kaggle competition submissions.

## Dataset

| Parameter | Description |
|---|---:|
| Training samples | 288,000 |
| Test samples | 89,100 |
| Total samples | 377,100 |
| Development training split | 268,000 |
| Validation samples | 20,000 |
| Target classes | 5 |
| Data source | Google Maps reviews |

The dataset contains customer review text and corresponding star ratings ranging from one to five.

Significant class imbalance was identified, with one-star reviews accounting for approximately 38.1% of the training dataset and five-star reviews accounting for approximately 10%.

Stratified sampling and balanced class weighting were employed to mitigate classification bias.

## System Architecture

```mermaid
flowchart TD
    A[Google Maps Reviews] --> B[Exploratory Data Analysis]
    B --> C[Text Preprocessing]

    C --> D[TF-IDF Vectorization]
    C --> E[Linguistic Feature Extraction]
    C --> F[Sequence Encoding]

    D --> G[Combined Feature Matrix]
    E --> G

    G --> H[Support Vector Machine]
    G --> I[LightGBM]
    G --> J[Logistic Regression]
    G --> K[SGD Classifier]

    F --> L[NumPy LSTM]

    H --> M[Weighted Ensemble]
    I --> M
    L --> M

    M --> N[Rating Prediction]

    C --> O[LDA Topic Modelling]
    O --> P[Customer Feedback Insights]
```

## Methodology

### 1. Exploratory Data Analysis

Exploratory analysis was conducted to identify meaningful patterns within customer reviews.

The analysis included:

- Rating distribution and class imbalance.
- Review length and word count distributions.
- Rating-specific vocabulary.
- Lexical sentiment polarity.
- Punctuation frequency.
- Capitalization patterns.
- Negation and sentiment indicators.

Negative reviews were generally found to contain more detailed descriptions than positive reviews, motivating the inclusion of text length as a predictive feature.

### 2. Text Preprocessing

Multiple text normalization strategies were implemented and evaluated:

- Lowercasing.
- URL and email normalization.
- Punctuation removal.
- Stopword removal.
- Digit removal.
- Porter stemming.
- Snowball stemming.
- WordNet lemmatization.

Nine preprocessing configurations were benchmarked to evaluate classification performance and computational efficiency.

Experimental results demonstrated that removing conventional stopwords could negatively affect classification accuracy by eliminating important negation terms such as `not`, `never` and `no`.

### 3. Text Representation

Several statistical text representation techniques were investigated.

| Representation | Validation Accuracy |
|---|---:|
| Binary Bag of Words | 60.53% |
| Count Bag of Words | 58.05% |
| TF-IDF Unigrams | 65.35% |
| TF-IDF Unigrams + Bigrams | 66.81% |
| TF-IDF Unigrams + Bigrams + Trigrams | 66.75% |
| Character N-grams | 65.76% |

TF-IDF with unigrams and bigrams provided the strongest performance in the representation experiments, capturing both individual sentiment terms and contextual phrases.

### 4. Feature Engineering

The development pipeline combined TF-IDF vectorization with 16 handcrafted linguistic features.

These features captured:

- Character count.
- Word count.
- Lexical diversity.
- Exclamation mark counts and rates.
- Question mark counts and rates.
- Capitalization counts and ratios.
- Sentiment lexicon indicators.
- Negation indicators.
- Explicit star-rating mentions.

#### Development Feature Configuration

| Parameter | Configuration |
|---|---|
| Vectorizer | TF-IDF |
| N-gram range | (1, 2) |
| Maximum TF-IDF features | 100,000 |
| Minimum document frequency | 3 |
| Maximum document frequency | 0.95 |
| Sublinear term frequency | Enabled |
| Handcrafted features | 16 |
| Total feature dimensions | 100,016 |

The resulting sparse feature matrix supported efficient training on high-dimensional textual data.

## Machine Learning Models

### Logistic Regression

- L2 regularization.
- SAGA optimization.
- Balanced class weighting.
- Probability-based classification.

### Stochastic Gradient Descent

- Modified Huber loss.
- Hinge and log-loss experiments.
- Regularization optimization.
- Efficient high-dimensional classification.

### Support Vector Machine

- Linear Support Vector Classification.
- Maximum-margin classification.
- Balanced class weighting.
- Sigmoid probability calibration using Platt scaling.

### LightGBM

- Gradient-boosted decision trees.
- Non-linear feature interaction modelling.
- Hyperparameter optimization.
- Early stopping.
- Feature importance analysis.

## Hyperparameter Optimization

Stratified cross-validation was employed to evaluate model configurations and identify suitable hyperparameters.

| Model | Hyperparameter | Selected Value |
|---|---|---:|
| Logistic Regression | C | 5.0 |
| Linear SVM | C | 0.5 |
| LightGBM | num_leaves | 127 |
| SGD Classifier | alpha | 0.00001 |

## LSTM Implementation From Scratch

A Long Short-Term Memory neural network was implemented entirely using NumPy without relying on deep learning frameworks such as TensorFlow or PyTorch.

The implementation investigates sequential text classification and contextual dependencies that conventional statistical text representations cannot explicitly capture.

### Network Architecture

```mermaid
flowchart TD
    A[Review Text] --> B[Tokenization]
    B --> C[Sequence Encoding and Padding]
    C --> D[Embedding Layer - 64 Dimensions]
    D --> E[LSTM Layer - 128 Hidden Units]
    E --> F[Mean Pooling]
    F --> G[Dense Output Layer]
    G --> H[Softmax]
    H --> I[Five-Class Prediction]
```

### Training Configuration

| Parameter | Value |
|---|---:|
| Vocabulary size | 30,000 |
| Embedding dimensions | 64 |
| Hidden dimensions | 128 |
| Maximum sequence length | 100 |
| Batch size | 512 |
| Epochs | 5 |
| Learning rate | 0.003 |
| Optimizer | Adam |
| Training samples | 15,000 |
| Validation samples | 20,000 |
| Implementation | NumPy |

The LSTM was trained on a stratified subset of the available dataset due to computational constraints.

The vocabulary was constructed exclusively from training data to prevent validation and test data leakage.

### Training Results

| Epoch | Training Loss | Validation Accuracy |
|---|---:|---:|
| 1 | 1.3979 | 53.59% |
| 2 | 1.1640 | 58.24% |
| 3 | 0.9426 | 60.42% |
| 4 | 0.7788 | 60.35% |
| 5 | 0.6722 | 59.71% |

The highest recorded epoch-level validation accuracy was 60.42%.

Despite being trained on a substantially smaller dataset, the LSTM demonstrated effective sequence-based sentiment learning.

## Weighted Ensemble Learning

Multiple ensemble configurations were evaluated to combine the complementary predictive capabilities of classical machine learning and deep learning models.

The final reported ensemble consisted of:

| Model | Weight |
|---|---:|
| Support Vector Machine | 54% |
| LightGBM | 36% |
| NumPy LSTM | 10% |

The ensemble combines class probability distributions through weighted averaging:

$$
P_{ensemble}(y|x) =
0.54P_{SVM}(y|x) +
0.36P_{LGBM}(y|x) +
0.10P_{LSTM}(y|x)
$$

The predicted rating is selected from the class with the highest combined probability.

The final submission pipeline used TF-IDF with unigrams, bigrams and trigrams, an 80,000-feature vocabulary limit and a minimum document frequency of two.

## Model Performance

| Model | Reported Validation Accuracy |
|---|---:|
| TF-IDF Representation Baseline | 66.81% |
| Calibrated Linear SVM | 67.14% |
| LightGBM | 67.15% |
| NumPy LSTM — Best Recorded Epoch | 60.42% |
| **Final Weighted Ensemble** | **67.90%** |

The final reported ensemble achieved the strongest overall validation performance.

Three-star reviews remained particularly challenging due to mixed sentiment and overlapping linguistic characteristics between neighbouring rating categories.

The reported accuracy represents validation performance rather than independently verified test-set or Kaggle leaderboard accuracy.

## Topic Modelling

Latent Dirichlet Allocation (LDA) was applied to identify recurring themes within positive and negative customer feedback.

### Configuration

| Parameter | Value |
|---|---:|
| One-star reviews | 3,000 |
| Five-star reviews | 3,000 |
| Total analysed reviews | 6,000 |
| Topics per rating group | 12 |
| Maximum vocabulary size | 2,000 |
| Vectorizer | CountVectorizer |
| Algorithm | Latent Dirichlet Allocation |

### Identified Customer Feedback Themes

| Negative Reviews | Positive Reviews |
|---|---|
| Poor customer service | Staff professionalism |
| Food quality complaints | Food quality appreciation |
| Long waiting times | Positive customer experiences |
| Pricing and billing disputes | Value for money |
| Hygiene concerns | Atmosphere and ambience |
| Operational failures | Customer loyalty and recommendations |

Staff interactions emerged as a prominent recurring theme across both positive and negative customer reviews.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| NumPy | Neural network implementation |
| Scikit-learn | Machine learning and evaluation |
| LightGBM | Gradient boosting |
| NLTK | Text preprocessing |
| TF-IDF | Statistical text representation |
| LSTM | Sequence-based classification |
| LDA | Unsupervised topic modelling |
| Kaggle | Competition experimentation and submissions |

## Key Findings

- Preserving negation terms is important for sentiment-based text classification.
- TF-IDF with unigrams and bigrams provides an effective balance between contextual information and feature sparsity.
- Handcrafted linguistic features provide supplementary predictive information.
- Class imbalance significantly affects minority-class classification performance.
- Classical machine learning remains competitive for large-scale text classification.
- Sequence-based neural networks can capture contextual information absent from conventional bag-of-words representations.
- Weighted ensemble learning can improve predictive performance by combining complementary models.
- Topic modelling provides interpretable insights into customer satisfaction and dissatisfaction.

## Potential Applications

- Automated customer feedback analysis.
- Customer experience intelligence.
- Business reputation monitoring.
- Review rating prediction.
- Customer complaint classification.
- Service quality assessment.
- Sentiment analysis platforms.
- Market research and consumer behaviour analytics.

## Limitations

- Significant class imbalance across rating categories.
- Reduced classification performance on mixed-sentiment reviews.
- Computational constraints limiting LSTM training data.
- Absence of pretrained word embeddings.
- Absence of pretrained transformer-based language models.
- Limited contextual understanding in statistical text representations.

## Future Improvements

- Fine-tune transformer-based models such as DistilBERT and RoBERTa.
- Incorporate pretrained GloVe or FastText embeddings.
- Enable GPU-accelerated neural network training.
- Investigate focal loss and minority-class resampling.
- Explore ordinal classification techniques.
- Implement automated experiment tracking.
- Introduce model explainability using SHAP.
- Develop a REST API for real-time rating prediction.
- Build an interactive customer feedback analytics dashboard.
- Containerize the inference pipeline using Docker.

## Project Background

Developed collaboratively as part of an academic NLP and machine learning project at Heriot-Watt University.

The project demonstrates the practical application of natural language processing, statistical machine learning, deep learning, feature engineering, ensemble learning and unsupervised topic modelling to large-scale customer review datasets.
