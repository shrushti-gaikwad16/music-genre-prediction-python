import joblib
import librosa
import numpy as np
import os

# Load your saved model
model = joblib.load("genre_classifier.pkl")

# Function to extract features from a .au file
def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, duration=30)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_scaled = np.mean(mfcc.T, axis=0)
        return mfcc_scaled.reshape(1, -1)
    except Exception as e:
        print(f"Error loading audio: {e}")
        return None

# Set the path to your actual .au file
audio_file = "test_audio/test_song.au" 

# Make sure the file exists
if not os.path.isfile(audio_file):
    print(f"File not found: {audio_file}")
else:
    features = extract_features(audio_file)
    if features is not None:
        prediction = model.predict(features)
        print(f"Predicted Genre: {prediction[0]}")
