import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import pickle

# ULTIMATE FIX: UCI dataset has no header + tab separator
df = pd.read_csv('sms_spam.csv', sep='\t', header=None, names=['label', 'message'], 
                 encoding='latin-1', on_bad_lines='skip')

df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df = df.dropna()
df['message'] = df['message'].astype(str)

# DEBUG - this will tell us if data loaded
print(f"Total rows loaded: {len(df)}")
print(df.head(3))

X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

cv = CountVectorizer()
X_train_cv = cv.fit_transform(X_train)
X_test_cv = cv.transform(X_test)

models = {
    'nb': MultinomialNB(),
    'lr': LogisticRegression(max_iter=1000),
    'svm': SVC(probability=True)
}

for name, model in models.items():
    model.fit(X_train_cv, y_train)
    acc = model.score(X_test_cv, y_test)
    print(f"{name.upper()}: {acc:.4f}")
    with open(f'{name}.pkl', 'wb') as f:
        pickle.dump(model, f)

with open('cv.pkl', 'wb') as f:
    pickle.dump(cv, f)

print("Models saved!")