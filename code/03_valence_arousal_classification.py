# -*- coding: utf-8 -*-
"""
Emotional feature extraction from utterance-level clips in US presidential debates.

Created: 2023-07-26
Last edited: 2025-10-23
Author: Rafael Mestre
University of Southampton

Description:
    This script computes both categorical (IEMOCAP) and dimensional
    (valence, arousal, dominance) emotion features for each utterance.
    It expects:
        ../data/preprocessed_full_dataset/allDebates_withAnnotations_all_timestamps.csv
        ../data/audio_sentences_wav/<Document>/aXXXXXX.wav
    Outputs:
        ../results/emotional_features.csv
"""

from pathlib import Path
import pandas as pd
import librosa
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import Wav2Vec2Model, Wav2Vec2Processor
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2PreTrainedModel
from speechbrain.pretrained.interfaces import foreign_class

# -----------------------
# Device setup
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# -----------------------
# File paths
# -----------------------
ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT.parent / "data"
RESULTS_ROOT = ROOT.parent / "results"          

subfilepath = Path("preprocessed_full_dataset")
filename = "allDebates_withAnnotations_all_timestamps.csv"
relative_path_audio = DATA_ROOT / "audio_sentences_wav"

# Load main dataset (you can use .head(100) for testing)
df = pd.read_csv(DATA_ROOT / subfilepath / filename)
# df = df.head(100)


# -----------------------
# Model setup: Audeering (valence/arousal/dominance)
# -----------------------
class RegressionHead(nn.Module):
    """Feed-forward regression head for dimensional emotion prediction."""
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features, **kwargs):
        x = features
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class EmotionModel(Wav2Vec2PreTrainedModel):
    """Custom wrapper around Wav2Vec2 for regression-based emotion modelling."""
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = RegressionHead(config)
        self.init_weights()

    def forward(self, input_values):
        outputs = self.wav2vec2(input_values)
        hidden_states = outputs[0]
        hidden_states = torch.mean(hidden_states, dim=1)
        logits = self.classifier(hidden_states)
        return hidden_states, logits



# Load pretrained Audeering model
model_name = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
processor = Wav2Vec2Processor.from_pretrained(model_name)
model = EmotionModel.from_pretrained(model_name).to(device)


# -----------------------
# Helper: run emotion model
# -----------------------
def process_func(x: np.ndarray, sampling_rate: int, embeddings: bool = False) -> np.ndarray:
    """Predict valence, arousal, dominance or extract embeddings from raw signal."""
    y = processor(x, sampling_rate=sampling_rate)
    y = y["input_values"][0]
    y = torch.tensor(y).unsqueeze(0).to(device)

    with torch.no_grad():
        y = model(y)[0 if embeddings else 1]

    return y.detach().cpu().numpy()



# -----------------------
# Model setup: SpeechBrain (categorical emotion classification)
# -----------------------
classifier = foreign_class(
    source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
    pymodule_file="custom_interface.py",
    classname="CustomEncoderWav2vec2Classifier",
    run_opts={"device": device.type},
)


# -----------------------
# Process all candidate utterances
# -----------------------
sampling_rate = 16000
df_onlycandidates = df[df["SpeakerType"] == "Candidate"]

features = []
for _, row in tqdm(df_onlycandidates.iterrows(), total=df_onlycandidates.shape[0]):
    audio_id = row["Timestamp_ID"].replace("f", "a")
    file_name = relative_path_audio / row["Document"] / f"{audio_id}.wav"
    file_name = file_name.as_posix()
    try:
        # SpeechBrain categorical classification
        out_prob, score, index, text_lab = classifier.classify_file(str(file_name))
        out_prob_list = (
            out_prob.cpu().numpy()[0].tolist()
            + [float(score), float(index), text_lab[0]]
        )

        # Load audio for Audeering model
        audio, sr = librosa.load(file_name, sr=sampling_rate, mono=True)
        audio_length = len(audio) / sr

        # Valence–Arousal–Dominance prediction
        audio = np.expand_dims(audio, axis=0)
        data = process_func(audio, sampling_rate)

        # Combine outputs
        out_prob_list += data.tolist()[0] + [
            row["Speaker"],
            row["Short"],
            row["Document"],
            row["SpeakerType"],
            audio_length,
        ]
        features.append([audio_id] + out_prob_list)

    except Exception as e:
        print(f"Error processing audio: {file_name}, skipping instance.")
        print(e)

# -----------------------
# Save results
# -----------------------
columns = [
    "audio_ID",
    "out_prob_neu", "out_prob_ang", "out_prob_hap", "out_prob_sad",
    "emotion_score", "emotion_index", "text_lab",
    "arousal", "dominance", "valence",
    "speaker", "full_name", "document", "speaker_type",
    "audio_length",
]

features_df = pd.DataFrame(features, columns=columns)
features_df.to_csv(RESULTS_ROOT / "emotional_features.csv", index=False)



