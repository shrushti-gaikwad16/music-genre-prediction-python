import os
import numpy as np
import librosa
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Path to your dataset
DATASET_PATH = "genres"

# Genre names should match folder names
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']

# Function to extract MFCC features from audio
def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, duration=30)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_scaled = np.mean(mfcc.T, axis=0)
        return mfcc_scaled
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# Prepare dataset
def prepare_dataset(dataset_path):
    features, labels = [], []

    for genre in GENRES:
        folder = os.path.join(dataset_path, genre)
        if not os.path.exists(folder):
            print(f"Folder not found: {folder}")
            continue

        for filename in os.listdir(folder):
            if filename.endswith(".wav") or filename.endswith(".au"):
                file_path = os.path.join(folder, filename)
                data = extract_features(file_path)
                if data is not None:
                    features.append(data)
                    labels.append(genre)

    return np.array(features), np.array(labels)

# Main training function
def train_model():
    print("Extracting features...")
    X, y = prepare_dataset(DATASET_PATH)

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training model...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    print("Evaluating...")
    y_pred = clf.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))

    print("Saving model...")
    joblib.dump(clf, "genre_classifier.pkl")
    print("Model saved as genre_classifier.pkl")

if __name__ == "__main__":
    train_model()
