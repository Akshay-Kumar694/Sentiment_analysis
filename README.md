# Amazon Reviews Sentiment Analysis

## Overview

This project performs sentiment analysis on Amazon customer reviews using Natural Language Processing (NLP) and Machine Learning techniques. The goal is to analyze customer feedback, identify sentiment patterns, visualize insights, and build a predictive model capable of classifying reviews as positive or negative.

## Features

* Data loading and preprocessing
* Missing value analysis
* Exploratory Data Analysis (EDA)
* Sentiment analysis using NLP techniques
* Data visualization with Matplotlib and Seaborn
* Text feature extraction using TF-IDF
* Sentiment classification using Logistic Regression
* Model evaluation using:

  * Accuracy Score
  * Classification Report
  * Confusion Matrix
* Country-wise sentiment analysis
* Country-wise model performance comparison

## Dataset

The project uses an Amazon reviews dataset (`Amazon_Reviews.csv`) containing:

* Review Text
* Numerical Rating
* Country
* Date of Experience
* Other review-related attributes

## Technologies Used

### Programming Language

* Python 3.x

### Libraries

* Pandas
* NumPy
* NLTK
* TextBlob
* Scikit-learn
* Matplotlib
* Seaborn
* WordCloud
* Cufflinks

## Installation

Install the required packages:

```bash
pip install pandas numpy nltk textblob scikit-learn matplotlib seaborn wordcloud cufflinks
```

Download NLTK resources:

```python
import nltk
nltk.download('vader_lexicon')
```

## Project Workflow

### 1. Data Loading

Load the Amazon reviews dataset into a Pandas DataFrame.

### 2. Data Cleaning

* Handle missing values
* Remove incomplete records
* Prepare data for analysis

### 3. Exploratory Data Analysis

* Missing value visualization
* Rating distribution analysis
* Statistical summaries

### 4. Sentiment Analysis

Generate sentiment labels from review text using NLP techniques.

### 5. Feature Engineering

Convert review text into numerical vectors using:

* TF-IDF Vectorization

### 6. Machine Learning Model

Train a Logistic Regression classifier to predict sentiment.

### 7. Model Evaluation

Evaluate performance using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

### 8. Country-Level Insights

Analyze:

* Sentiment distribution by country
* Average ratings by country
* Model accuracy by country

## Example Results

The notebook provides:

* Rating distribution plots
* Sentiment distribution charts
* Confusion matrix visualization
* Country-wise accuracy comparisons
* Sentiment percentage analysis

## File Structure

```
├── Amazon_Reviews.csv
├── sentiment_analysis.ipynb
├── README.md
```

## Running the Project

1. Place `Amazon_Reviews.csv` in the project directory.
2. Open Jupyter Notebook.
3. Launch:

```bash
jupyter notebook
```

4. Open:

```text
sentiment_analysis.ipynb
```

5. Run all cells sequentially.

## Future Improvements

* Deploy as a web application using Flask or Streamlit
* Experiment with advanced models such as:

  * Random Forest
  * XGBoost
  * BERT
  * RoBERTa
* Hyperparameter tuning
* Real-time sentiment prediction API
* Interactive dashboard creation

## Author

Akshay Saini

## License

This project is intended for educational and research purposes.
