#!/usr/bin/env python
# coding: utf-8

# In[17]:


get_ipython().system('pip install textblob')
get_ipython().system('pip install wordcloud')
import numpy as np
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import re
from textblob import TextBlob
from wordcloud import WordCloud
import seaborn as sns
import matplotlib.pyplot as plt
import cufflinks as cf
get_ipython().run_line_magic('matplotlib', 'inline')
from plotly.offline import init_notebook_mode, iplot
init_notebook_mode(connected=True)
cf.go_offline();
import plotly.graph_objs as go
from plotly.subplots import make_subplots

import warnings
warnings.filterwarnings("ignore")
warnings.warn("this will not show")

pd.set_option('display.max_columns',None)


# In[5]:


df = pd.read_csv("Amazon_Reviews.csv", engine="python")


# In[6]:


df.head(10)


# In[8]:


df.columns


# In[28]:


def missing_values_analysis(df):
    '''
    Analyzes missing values in a DataFrame and returns a DataFrame
    with the count and percentage of missing values per column.
    '''
    missing_values = df.isnull().sum()
    missing_percentage = 100 * df.isnull().sum() / len(df)
    missing_df = pd.DataFrame({
        'Missing Value Count': missing_values,
        'Missing Value %': missing_percentage
    })
    # Filter to show only columns with missing values and sort
    missing_df = missing_df[missing_df['Missing Value Count'] > 0].sort_values(
        by='Missing Value Count', ascending=False
    )
    return missing_df


# In[29]:


missing_df_analysis = missing_values_analysis(df)
display(missing_df_analysis)


# In[30]:


import matplotlib.pyplot as plt
import seaborn as sns

if not missing_df_analysis.empty:
    plt.figure(figsize=(10, 6))
    sns.barplot(x=missing_df_analysis.index, y='Missing Value Count', data=missing_df_analysis, palette='viridis')
    plt.title('Missing Value Counts by Column')
    plt.xlabel('Column Name')
    plt.ylabel('Missing Value Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
else:
    print("No missing values found in the DataFrame.")


# In[31]:


initial_rows = df.shape[0]
df.dropna(subset=['Date of Experience'], inplace=True)

print(f"Number of rows before dropping: {initial_rows}")
print(f"Number of rows after dropping: {df.shape[0]}")
print(f"Dropped {initial_rows - df.shape[0]} rows with missing 'Date of Experience'.")


# In[32]:


print("Re-running missing values analysis to confirm:")
missing_df_analysis = missing_values_analysis(df)
display(missing_df_analysis)


# In[33]:


plt.figure(figsize=(8, 5))
sns.histplot(df['numerical_rating'], bins=5, kde=True, palette='viridis')
plt.title('Distribution of Numerical Ratings')
plt.xlabel('Numerical Rating (1-5)')
plt.ylabel('Count')
plt.xticks(ticks=[1, 2, 3, 4, 5])
plt.tight_layout()
plt.show()


# In[34]:


mean_rating = df['numerical_rating'].mean()
median_rating = df['numerical_rating'].median()

print(f"Mean of 'numerical_rating': {mean_rating:.2f}")
print(f"Median of 'numerical_rating': {median_rating:.2f}")


# In[35]:


## Comparison of Numerical Rating vs. Positive Sentiment Percentage by Country

#Let's analyze if there's a relationship between the average numerical rating given by reviewers in a country and the overall percentage of positive sentiment (based on our model's classification) for that same country.

# Calculate the average numerical rating per country
avg_numerical_rating_by_country = df.groupby('Country')['numerical_rating'].mean().reset_index()
avg_numerical_rating_by_country.rename(columns={'numerical_rating': 'Average_Numerical_Rating'}, inplace=True)

# Merge with the sentiment_counts DataFrame
comparison_df = pd.merge(sentiment_counts, avg_numerical_rating_by_country, on='Country', how='inner')

# Select relevant columns for correlation
correlation_data_rating_sentiment = comparison_df[['Average_Numerical_Rating', 'Positive_Sentiment_Percentage', 'Total_Reviews']]

# Calculate Pearson correlation
correlation_rating_sentiment = correlation_data_rating_sentiment.corr(method='pearson')

print("Correlation Matrix between Average Numerical Rating, Positive Sentiment Percentage, and Total Reviews by Country:")
display(correlation_rating_sentiment)


# In[36]:


plt.figure(figsize=(10, 7))
sns.scatterplot(x='Average_Numerical_Rating', y='Positive_Sentiment_Percentage', size='Total_Reviews', sizes=(20, 1000), data=comparison_df, hue='Country', legend=False)
plt.title('Average Numerical Rating vs. Positive Sentiment Percentage by Country')
plt.xlabel('Average Numerical Rating (1-5)')
plt.ylabel('Positive Sentiment Percentage (%)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()


# In[10]:


## Preparing Data for Machine Learning

#First, let's clean the `Rating` column to extract numerical values and prepare our features and target for an ML model.

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Extract numerical rating from the 'Rating' column
# Fill NaN/None values in 'Rating' with an empty string to avoid TypeError with re.search
df['numerical_rating'] = df['Rating'].fillna('').apply(lambda x: int(re.search(r'\d', x).group()) if re.search(r'\d', x) else None)

# Drop rows where numerical_rating is None (if any)
df.dropna(subset=['numerical_rating'], inplace=True)

# For a simpler classification task, let's convert the numerical rating to a binary sentiment (e.g., positive if >= 4, negative if < 4)
# You can adjust this threshold or perform multi-class classification based on your needs.
df['sentiment'] = df['numerical_rating'].apply(lambda x: 1 if x >= 4 else 0)

# Display the value counts for the new sentiment column
print("Sentiment Distribution:")
print(df['sentiment'].value_counts())

df.head()


# In[11]:


## Feature Engineering and Model Training

#Now, we'll convert the `Review Text` into numerical features using `TfidfVectorizer` and then train a `LogisticRegression` model.

# Define features (X) and target (y)
X = df['Review Text']
y = df['sentiment']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Initialize TF-IDF Vectorizer
tfidf_vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')

# Fit and transform the training data, transform the test data
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train.fillna(''))
X_test_tfidf = tfidf_vectorizer.transform(X_test.fillna(''))

# Initialize and train a Logistic Regression model
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_tfidf, y_train)

print("Model training complete.")


# In[12]:


## Model Evaluation

#Finally, let's evaluate the performance of our trained model on the test set.

# Make predictions on the test set
y_pred = model.predict(X_test_tfidf)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print("Classification Report:")
print(report)


# In[18]:


from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Calculate the confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Display the confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Negative Sentiment', 'Positive Sentiment'])
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.show()


# In[19]:


## Model Performance by Country

#Let's analyze how the model performs on reviews from different countries within our test set.

# Get the 'Country' information for the test set by aligning indices with the original DataFrame
test_countries = df.loc[X_test.index, 'Country']

unique_countries = test_countries.unique()

print("Model Performance by Country:")
results_by_country = {}

for country in unique_countries:
    print(f"\n--- Country: {country} ---")

    # Get indices for the current country in the test set
    country_indices = test_countries[test_countries == country].index

    # Filter X_test and y_test for the current country
    X_test_country = X_test.loc[country_indices]
    y_test_country = y_test.loc[country_indices]

    # Transform the country-specific review text using the *already fitted* TF-IDF vectorizer
    X_test_country_tfidf = tfidf_vectorizer.transform(X_test_country.fillna(''))

    # Make predictions for the current country using the *already trained* model
    y_pred_country = model.predict(X_test_country_tfidf)

    # Evaluate performance for the current country
    accuracy_country = accuracy_score(y_test_country, y_pred_country)
    report_country = classification_report(y_test_country, y_pred_country, zero_division=0)

    results_by_country[country] = {
        'accuracy': accuracy_country,
        'report': report_country
    }

    print(f"Accuracy: {accuracy_country:.4f}")
    print("Classification Report:")
    print(report_country)


# In[20]:


## Visualize Accuracy by Country

#Let's create a bar chart to compare the accuracy of the model across different countries.

import matplotlib.pyplot as plt
import seaborn as sns

# Extract country names and their accuracies
country_accuracies = [
    {'Country': country, 'Accuracy': data['accuracy']}
    for country, data in results_by_country.items()
]

# Convert to a DataFrame for easier plotting
accuracy_df = pd.DataFrame(country_accuracies)

# Sort by accuracy for better visualization
accuracy_df = accuracy_df.sort_values(by='Accuracy', ascending=False)

# Create the bar chart
plt.figure(figsize=(15, 8))
sns.barplot(x='Country', y='Accuracy', data=accuracy_df, palette='viridis')
plt.title('Model Accuracy by Country')
plt.xlabel('Country')
plt.ylabel('Accuracy Score')
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()


# In[21]:


## Sentiment Distribution by Country

#Let's analyze the distribution of positive (1) and negative (0) sentiments across different countries in the original dataset.

# Calculate sentiment counts by country
sentiment_counts = df.groupby(['Country', 'sentiment']).size().unstack(fill_value=0)

# Rename columns for clarity
sentiment_counts.columns = ['Negative_Sentiment_Count', 'Positive_Sentiment_Count']

# Calculate total reviews per country
sentiment_counts['Total_Reviews'] = sentiment_counts['Negative_Sentiment_Count'] + sentiment_counts['Positive_Sentiment_Count']

# Calculate percentages
sentiment_counts['Negative_Sentiment_Percentage'] = (sentiment_counts['Negative_Sentiment_Count'] / sentiment_counts['Total_Reviews']) * 100
sentiment_counts['Positive_Sentiment_Percentage'] = (sentiment_counts['Positive_Sentiment_Count'] / sentiment_counts['Total_Reviews']) * 100

# Sort by Total_Reviews for better readability if desired
sentiment_counts = sentiment_counts.sort_values(by='Total_Reviews', ascending=False)

display(sentiment_counts.head(10))


# In[22]:


# Prepare data for plotting (using the sentiment_counts DataFrame)
plot_df = sentiment_counts[['Negative_Sentiment_Percentage', 'Positive_Sentiment_Percentage']].reset_index()

# Melt the DataFrame for seaborn stacked bar chart
plot_df_melted = plot_df.melt(id_vars='Country', var_name='Sentiment_Type', value_name='Percentage')

# Filter out countries with very few reviews for clearer visualization if needed
# For example, let's consider countries with at least 50 reviews for the plot
min_reviews_for_plot = 50
countries_to_plot = sentiment_counts[sentiment_counts['Total_Reviews'] >= min_reviews_for_plot].index
plot_df_melted_filtered = plot_df_melted[plot_df_melted['Country'].isin(countries_to_plot)]

plt.figure(figsize=(18, 9))
sns.barplot(x='Country', y='Percentage', hue='Sentiment_Type', data=plot_df_melted_filtered, palette={'Negative_Sentiment_Percentage': 'red', 'Positive_Sentiment_Percentage': 'green'}, dodge=False)
plt.title('Sentiment Distribution by Country (Countries with >= {} Reviews)'.format(min_reviews_for_plot))
plt.xlabel('Country')
plt.ylabel('Percentage')
plt.xticks(rotation=90)
plt.legend(title='Sentiment Type')
plt.tight_layout()
plt.show()


# In[23]:


## Correlation between Sentiment and Review Count by Country

#Let's investigate if there's a correlation between the total number of reviews a country has and its overall sentiment (measured by the percentage of positive reviews).

# Ensure sentiment_counts is available and up-to-date
# (It should be from the previous step, but adding this for clarity/robustness)
if 'sentiment_counts' not in locals():
    print("Re-calculating sentiment counts...")
    sentiment_counts = df.groupby(['Country', 'sentiment']).size().unstack(fill_value=0)
    sentiment_counts.columns = ['Negative_Sentiment_Count', 'Positive_Sentiment_Count']
    sentiment_counts['Total_Reviews'] = sentiment_counts['Negative_Sentiment_Count'] + sentiment_counts['Positive_Sentiment_Count']
    sentiment_counts['Negative_Sentiment_Percentage'] = (sentiment_counts['Negative_Sentiment_Count'] / sentiment_counts['Total_Reviews']) * 100
    sentiment_counts['Positive_Sentiment_Percentage'] = (sentiment_counts['Positive_Sentiment_Count'] / sentiment_counts['Total_Reviews']) * 100
    sentiment_counts = sentiment_counts.sort_values(by='Total_Reviews', ascending=False)

# Select the columns for correlation
correlation_data = sentiment_counts[['Positive_Sentiment_Percentage', 'Total_Reviews']]

# Calculate the Pearson correlation
correlation = correlation_data.corr(method='pearson')

print("Correlation Matrix between Positive Sentiment Percentage and Total Reviews by Country:")
display(correlation)


# In[26]:


## Countries with Highest Review Counts and Their Sentiment

#Let's look at countries that have the most reviews and see how their sentiments are distributed.

# Sort sentiment_counts by Total_Reviews in descending order
top_countries_by_reviews = sentiment_counts.sort_values(by='Total_Reviews', ascending=False)

print("Top Countries by Total Reviews and their Sentiment Distribution:")
display(top_countries_by_reviews[['Total_Reviews', 'Positive_Sentiment_Percentage', 'Negative_Sentiment_Percentage']].head(20))


# In[27]:


## Correlation after filtering out countries with few reviews

#Let's re-calculate the correlation after filtering out countries with less than {} reviews. This might provide a clearer picture of the relationship between sentiment and review count for countries with a more substantial number of reviews.

#We will use `min_reviews_for_plot` (which is set to 50) as the threshold for filtering. Countries with fewer reviews than this will be excluded from the correlation analysis.

correlation_data_filtered = sentiment_counts[sentiment_counts['Total_Reviews'] >= min_reviews_for_plot][['Positive_Sentiment_Percentage', 'Total_Reviews']]

correlation_filtered = correlation_data_filtered.corr(method='pearson')

print("Correlation Matrix between Positive Sentiment Percentage and Total Reviews (Filtered Countries):")
display(correlation_filtered)

