import nltk

# Download required NLTK resources (only needed once)
nltk.download('punkt')
nltk.download('punkt_tab')  # New tokenizer resource
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')  # New POS tagger resource

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import Counter

# Sample news paragraph
text = """
India's economy grew at a faster pace than expected in the last quarter,
driven by strong manufacturing output and rising consumer demand.
Experts believe this growth trend may continue in the coming months.
"""

# 1. Tokenize the text
tokens = word_tokenize(text)

# 2. Remove stopwords and punctuation
stop_words = set(stopwords.words('english'))
words = [word for word in tokens if word.isalpha() and word.lower() not in stop_words]

# 3. POS tagging
pos_tags = nltk.pos_tag(words)

# 4. Count nouns, verbs, adjectives
noun_tags = {'NN', 'NNS', 'NNP', 'NNPS'}
verb_tags = {'VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ'}
adj_tags = {'JJ', 'JJR', 'JJS'}

counts = Counter()
for word, tag in pos_tags:
    if tag in noun_tags:
        counts['Nouns'] += 1
    elif tag in verb_tags:
        counts['Verbs'] += 1
    elif tag in adj_tags:
        counts['Adjectives'] += 1

# Output results
print("Tokens after removing stopwords:", words)
print("POS Tags:", pos_tags)
print("Counts:", counts)
