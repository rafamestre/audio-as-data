# -*- coding: utf-8 -*-
"""
Speaker classification models for US presidential debates.

Created: 2023-06-20
Last edited: 2025-10-23
Author: Rafael Mestre
University of Southampton

Description:
    This script trains deep learning models to classify speakers in 
    presidential debates using MFCC- and Wav2Vec2-based audio features.
    It implements models for:
        - individual debates (per-document speaker classification),
        - all speakers,
        - candidates only.
    The outputs reproduce the results reported in Table 3 of the paper.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F

# -----------------------
# Device setup
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")



# -----------------------
# Training utilities
# -----------------------
def train_model(model, criterion, optimizer, train_loader, val_loader, num_epochs, patience):
    """Standard training loop with early stopping."""
    epoch_results = []
    min_val_loss = np.inf
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        sum_loss = 0.0
        total = 0

        for inputs, labels in train_loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            sum_loss += loss.item() * inputs.size(0)
            total += inputs.size(0)

        val_loss, val_accuracy = validate_model(model, criterion, val_loader)
        epoch_loss = sum_loss / total

        print(f"Epoch: {epoch + 1}, Training Loss: {epoch_loss:.2f}, "
              f"Validation Loss: {val_loss:.2f}, Validation Accuracy: {val_accuracy:.2f}")

        epoch_results.append((epoch, epoch_loss, val_loss, val_accuracy))

        if val_loss < min_val_loss:
            min_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter > patience:
            print(f"Early stopping triggered after epoch {epoch + 1}")
            break
    return epoch_results



def validate_model(model, criterion, val_loader):
    """Validation loop."""
    model.eval()
    val_loss, val_total, correct = 0.0, 0, 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * inputs.size(0)
            val_total += inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
    return val_loss / val_total, correct / val_total


def test_model(model, criterion, test_loader):
    """Final test evaluation."""
    model.eval()
    test_loss, test_total, correct = 0.0, 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item() * inputs.size(0)
            test_total += inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
    return test_loss / test_total, correct / test_total



# -----------------------
# Data handling
# -----------------------
def process_data(df, mode, minimum_duration=1):
    """Filters and groups data according to the selected mode."""
    assert mode in ["individual", "all", "candidates"], \
        "Mode should be 'individual', 'candidates', or 'all'"
    df = df[df["duration"] >= minimum_duration]

    if mode == "individual":
        df = df[df["SpeakerType"] == "Candidate"]
        return df.groupby("Document")
    if mode == "candidates":
        return [["all only candidates", df[df["SpeakerType"] == "Candidate"]]]
    else:
        return [["all", df]]


# -----------------------
# Model definitions
# -----------------------
class SpeakerIDModel(nn.Module):
    """Simple linear classifier for Wav2Vec2 embeddings."""
    def __init__(self, num_speakers):
        super().__init__()
        self.fc = nn.Linear(768, num_speakers)

    def forward(self, x):
        return self.fc(x)


class CustomCNN(nn.Module):
    """CNN classifier for MFCC features."""
    def __init__(self, num_labels):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(p=0.1)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(p=0.1)
        )
        self.fc1 = None
        self.fc2 = None
        self.num_labels = num_labels

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = out.view(out.size(0), -1)
        if self.fc1 is None:
            self.fc1 = nn.Linear(out.shape[1], 256).to(out.device)
        if self.fc2 is None:
            self.fc2 = nn.Linear(256, self.num_labels).to(out.device)
        out = F.relu(self.fc1(out))
        out = self.fc2(out)
        return out


# -----------------------
# Main training wrapper
# -----------------------
def train_all(df, mode="all", feature_type="wav2vec", num_epochs=10,
              batch_size=8, patience=5, minimum_duration=1,
              save_results=False, results_path="training_results.csv"):

    assert feature_type in ["mfcc", "wav2vec"], \
        "Feature type should be 'mfcc' or 'wav2vec'"

    data_list = process_data(df, mode, minimum_duration)
    results = []

    for document, data in data_list:
        y = data["Speaker"].values
        le = LabelEncoder()
        y = le.fit_transform(y)
        num_labels = len(le.classes_)

        if feature_type == "mfcc":
            max_len = int(np.quantile(data["length_frames"], 0.95))
            X = pad_sequence([torch.tensor(x[:max_len]) for x in data["mfcc"]],
                             batch_first=True, padding_value=0)
            X = X.unsqueeze(1)
            model = CustomCNN(num_labels).to(device)

        elif feature_type == "wav2vec":
            X = data.filter(like="feature_").values
            X = torch.stack([torch.Tensor(x) for x in X])
            model = SpeakerIDModel(num_labels).to(device)

        print(f"\n\nDoing: {document}")
        print(f"Using features: {feature_type}")
        print(f"Number of labels: {num_labels}\n")

        X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.125, random_state=42)

        X_train = X_train.float().to(device)
        y_train = torch.from_numpy(y_train).long().to(device)
        X_val = X_val.float().to(device)
        y_val = torch.from_numpy(y_val).long().to(device)
        X_test = X_test.float().to(device)
        y_test = torch.from_numpy(y_test).long().to(device)

        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)

        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters())

        epoch_results = train_model(model, loss_fn, optimizer, train_loader, val_loader, num_epochs, patience)
        document_results = [(document, *res) for res in epoch_results]
        results.extend(document_results)

        test_loss, test_accuracy = test_model(model, loss_fn, test_loader)
        print(f"Test Loss: {test_loss:.2f}, Test Accuracy: {test_accuracy:.2f}")
        results.append((document, "test", "", test_loss, test_accuracy))

    if save_results:
        results_df = pd.DataFrame(results, columns=["document", "epoch", "train_loss", "val_loss", "val_accuracy"])
        results_df.to_csv(results_path, index=False)

        parameters = {
            "mode": mode,
            "feature_type": feature_type,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "patience": patience,
            "minimum_duration": minimum_duration,
        }
        parameters_df = pd.DataFrame([parameters])
        base_name, extension = os.path.splitext(results_path)
        parameters_df.to_csv(f"{base_name}_params{extension}", index=False)

    return results



# -----------------------
# Main execution
# -----------------------
ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT.parent / "data"
RESULTS_ROOT = ROOT.parent / "results"
PRECOMP_ROOT = DATA_ROOT / "results"            

subfilepath = Path("preprocessed_full_dataset")
filename = "allDebates_withAnnotations_all_timestamps.csv"
features_name = "wav2vec2_features.csv"

# -----------------------
# Load datasets
# -----------------------
# Load the main debate metadata (timings, speaker info, etc.)
df = pd.read_csv(DATA_ROOT / subfilepath / filename)

# Load Wav2Vec2 feature matrix previously generated
df_wav2vec = pd.read_csv(PRECOMP_ROOT / features_name)

# Compute utterance duration (in seconds) for filtering
df["duration"] = df["End_s"] - df["Begin_s"]

# Merge duration and speaker-type information with the Wav2Vec2 features
df_wav2vec = pd.merge(
    df_wav2vec,
    df[["Document", "Timestamp_ID", "duration", "SpeakerType"]],
    on=["Document", "Timestamp_ID"],
    how="left"
)

# Load MFCC and low-level acoustic features extracted earlier
df_features = pd.read_pickle(PRECOMP_ROOT / "audio_features.pkl")

# -----------------------
# Run training experiments
# -----------------------

# (1) Speaker identification using Wav2Vec2 features
# --------------------------------------------------
# Individual debate model: classifies speakers within each debate separately
results = train_all(df_wav2vec, feature_type="wav2vec", mode="individual",
                    num_epochs=50, batch_size=8, patience=5, minimum_duration=1,
                    save_results=True, results_path=RESULTS_ROOT / "speaker_wav2vec_individual.csv")

# Global model across all debates (all speakers, all years)
results = train_all(df_wav2vec, feature_type="wav2vec", mode="all",
                    num_epochs=50, batch_size=8, patience=5, minimum_duration=1,
                    save_results=True, results_path=RESULTS_ROOT / "speaker_wav2vec_all.csv")

# Candidate-only model (aggregating all candidates across years)
results = train_all(df_wav2vec, feature_type="wav2vec", mode="candidates",
                    num_epochs=50, batch_size=8, patience=5, minimum_duration=1,
                    save_results=True, results_path=RESULTS_ROOT / "speaker_wav2vec_candidates.csv")

# (2) Speaker identification using MFCC features
# ---------------------------------------------
# Individual debate model using low-level descriptors (MFCCs)
results = train_all(df_features, feature_type="mfcc", mode="individual",
                    num_epochs=500, batch_size=32, patience=5, minimum_duration=1,
                    save_results=True, results_path=RESULTS_ROOT / "speaker_mfcc_individual.csv")

# Global MFCC-based model across all debates
results = train_all(df_features, feature_type="mfcc", mode="all",
                    num_epochs=500, batch_size=32, patience=5, minimum_duration=1,
                    save_results=True, results_path=RESULTS_ROOT / "speaker_mfcc_all.csv")

# Candidate-only MFCC-based model
results = train_all(df_features, feature_type="mfcc", mode="candidates",
                    num_epochs=500, batch_size=32, patience=5, minimum_duration=1,
                    save_results=True, results_path=RESULTS_ROOT / "speaker_mfcc_candidates.csv")

# -----------------------
# End of script
# -----------------------
