import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def clean(self, text: str) -> str:
        text = re.sub(r"[^a-zA-Z]", " ", text)
        words = text.lower().split()

        cleaned_words = [
            self.lemmatizer.lemmatize(w) for w in words if w not in self.stop_words
        ]

        return ' '.join(cleaned_words)
