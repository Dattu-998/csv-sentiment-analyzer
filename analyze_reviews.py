import pandas as pd
from transformers import pipeline

def get_sentiment(review_text, classifier):
    if not isinstance(review_text, str) or not review_text.strip():
        return "Invalid"
    try:
        result = classifier(review_text, truncation=True, max_length=512)[0]
        return result['label'].capitalize()
    except Exception as e:
        print(f"An error occurred while processing a review: {e}")
        return "Error"

input_filename = 'reviews.csv'
output_filename = 'results.csv'

try:
    df = pd.read_csv(input_filename)
except FileNotFoundError:
    print(f"Error: The input file '{input_filename}' was not found.")
    exit()

print("Loading the free AI model... (This may take a moment on the first run)")
sentiment_classifier = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)
print("Model loaded successfully!")

sentiments = []
total_reviews = len(df)

print("\nStarting sentiment analysis...")

for index, row in df.iterrows():
    print(f"Processing review {index + 1} of {total_reviews}...")
    review = row['Review']
    sentiment = get_sentiment(review, sentiment_classifier)
    sentiments.append(sentiment)

df['Sentiment'] = sentiments

df.to_csv(output_filename, index=False)

print(f"\nAnalysis complete! Results saved to '{output_filename}'.")