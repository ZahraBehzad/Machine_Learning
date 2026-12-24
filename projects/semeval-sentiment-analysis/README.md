# Sentiment Analysis on SemEval-2017 Tweets

Preprocessing, class balancing and augmentation of tweets, followed by fine-tuning a BERTweet (`vinai/bertweet-base`) classifier. Earlier RoBERTa experiments are kept at the end of the notebook for reference.

- `semeval_sentiment.ipynb` – notebook, written for Kaggle with a GPU
- `dataset/SemEval17_dataset.csv` – tweet dataset

The notebook uses `/kaggle/input/...` paths. Change them to your own file locations before running it elsewhere.
