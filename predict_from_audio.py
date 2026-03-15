"""
Smart Acoustic Pest Detection — inference from audio (voice/sound).
Takes a voice/audio clip as input and runs the pest classifier (Halyomorpha halys).
Pipeline: Audio file → Signal processing (mel spectrogram / MFCC) → 1024-d features → CNN classifier.
"""

import os
import sys
import numpy as np
from run_inference import load_model, predict_from_embedding
from audio_features import audio_file_to_embedding

# Set to True if your Kaggle model was trained on MFCCs instead of mel spectrogram
USE_MFCC = False


def predict_audio_file(model, audio_path: str, use_mfcc: bool = USE_MFCC) -> float:
    """Run pest detection on one audio file. Returns pest probability in [0, 1]."""
    embedding = audio_file_to_embedding(audio_path, use_mfcc=use_mfcc)
    return predict_from_embedding(model, embedding)


def main():
    if len(sys.argv) < 2:
        print("Smart Acoustic Pest Detection — 404 Bugs Not Found")
        print("Usage: python predict_from_audio.py <path_to_audio.wav> [--mfcc]")
        print("Example: python predict_from_audio.py field_recording.wav")
        sys.exit(1)

    args = [a for a in sys.argv[1:] if a != "--mfcc"]
    use_mfcc = "--mfcc" in sys.argv
    audio_path = args[0] if args else sys.argv[1]

    if not os.path.isfile(audio_path):
        print(f"File not found: {audio_path}")
        sys.exit(1)

    print("Loading pest classifier (acoustic model)...")
    model = load_model()
    print(f"Processing audio: {audio_path}")
    prob = predict_audio_file(model, audio_path, use_mfcc=use_mfcc)
    print(f"Pest (H. halys) probability: {prob:.4f}")
    print("Pest detected" if prob >= 0.5 else "No pest detected")


if __name__ == "__main__":
    main()
