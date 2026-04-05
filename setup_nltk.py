import nltk
import os

# Download all required NLTK packages for deployment
packages = [
    'punkt',
    'punkt_tab',
    'stopwords',
    'wordnet',
    'averaged_perceptron_tagger',
    'averaged_perceptron_tagger_eng',
    'omw-1.4'
]

for pkg in packages:
    try:
        nltk.download(pkg, quiet=True)
        print(f"✅ Downloaded: {pkg}")
    except Exception as e:
        print(f"⚠️  Failed: {pkg} — {e}")

print("✅ All NLTK packages ready!")
