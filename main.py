import os
import librosa
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import warnings

warnings.filterwarnings('ignore')

# Path to the dataset
DATASET_PATH = "genres/"  # Folder with subfolders by genre, each containing .wav or .au files

GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

# Feature extractor
def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, duration=30)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_scaled = np.mean(mfcc.T, axis=0)
        return mfcc_scaled
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# Load dataset and extract features
def prepare_dataset(dataset_path):
    features = []
    labels = []

    for genre in GENRES:
        genre_folder = os.path.join(dataset_path, genre)
        for filename in os.listdir(genre_folder):
            if filename.endswith(".wav") or filename.endswith(".au"):
                file_path = os.path.join(genre_folder, filename)
                data = extract_features(file_path)
                if data is not None:
                    features.append(data)
                    labels.append(genre)
    
    return np.array(features), np.array(labels)

# Main script
def main():
    print("Extracting features...")
    X, y = prepare_dataset(DATASET_PATH)

    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training model...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    print("Evaluating...")
    y_pred = clf.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))

if __name__ == "__main__":
    main()
