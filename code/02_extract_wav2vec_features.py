#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wav2Vec2 feature extraction for utterance-level clips in US presidential debates.

Created: 2023-07-28
Last edited: 2025-10-23
Author: Rafael Mestre
University of Southampton

Description:
    This script computes pretrained Wav2Vec2 embeddings for each utterance.
    It reads the debate dataset from:
        ../data/preprocessed_full_dataset/allDebates_withAnnotations_all_timestamps.csv
    and expects audio clips under:
        ../data/audio_sentences_wav/<Document>/aXXXXXX.wav
    The output file is saved to:
        ../results/wav2vec2_features.csv
"""

from pathlib import Path
import pandas as pd
import librosa
import torch
from tqdm import tqdm
from transformers import Wav2Vec2Model, Wav2Vec2Processor

# -----------------------
# Device setup (auto GPU/CPU)
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# -----------------------
# Load pretrained Wav2Vec2
# -----------------------
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(device)

# -----------------------
# Feature extraction
# -----------------------
def extract_features_wav2vec(file_name):
    """
    Extracts Wav2Vec2 embeddings from a single audio file.
    Returns a 768-dimensional vector (mean pooled across time).
    """
    try:
        # Load and resample audio to 16 kHz
        audio, sample_rate = librosa.load(file_name, sr=16000)

        # Preprocess the audio
        inputs = processor(audio, return_tensors="pt",
                           padding=True, sampling_rate=sample_rate)

        # Move tensors to device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Forward pass
        with torch.no_grad():
            outputs = model(inputs["input_values"])

        # Mean pool across frames and convert to numpy
        features = outputs.last_hidden_state.mean(dim=1).cpu().numpy().squeeze()

    except Exception as e:
        print("Error encountered while parsing file:", file_name)
        print("Error message:", e)
        features = [None] * 768
        
    return features



def extract_and_save_features(df, batch_size, filepath, data_root):
    """
    Iterates over all utterances, extracts Wav2Vec2 features,
    and saves results incrementally to CSV.
    """
    progress_bar = tqdm(total=len(df))
    all_batches = []

    # Construct paths for each audio file
    df["file_name"] = df.apply(
        lambda row: Path(data_root, "audio_sentences_wav",
                         row["Document"],
                         row["Timestamp_ID"].replace("f", "a") + ".wav"),
        axis=1
    )

    for i in range(0, len(df), batch_size):
        df_batch = df.iloc[i:i + batch_size].copy()

        # Extract embeddings for batch
        df_batch["features"] = df_batch["file_name"].apply(extract_features_wav2vec)

        # Expand features into separate columns
        n_feats = len(df_batch["features"].iloc[0])
        feature_cols = [f"feature_{j}" for j in range(n_feats)]
        df_features = pd.DataFrame(df_batch["features"].to_list(), columns=feature_cols)

        # Combine metadata + features
        df_final = pd.concat(
            [df_batch[["file_name", "Document", "Timestamp_ID", "Speaker"]],
             df_features],
            axis=1
        )

        # Append and write incrementally
        all_batches.append(df_final)
        df_final.to_csv(filepath, mode="a", index=False,
                        header=not Path(filepath).exists())
        progress_bar.update(len(df_batch))

    progress_bar.close()
    return pd.concat(all_batches, ignore_index=True)


# -----------------------
# Main execution
# -----------------------
ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT.parent / "data"
RESULTS_ROOT = ROOT.parent / "results"

subfilepath = Path("preprocessed_full_dataset")
filename = "allDebates_withAnnotations_all_timestamps.csv"

# Load metadata (you can use .head(100) for testing)
df = pd.read_csv(DATA_ROOT / subfilepath / filename)
# df = pd.read_csv(DATA_ROOT / subfilepath / filename).head(100)

# Output path
output_path = RESULTS_ROOT / "wav2vec2_features.csv"

# Run extraction
df_all = extract_and_save_features(df, batch_size=1000,
                                   filepath=output_path,
                                   data_root=DATA_ROOT)


