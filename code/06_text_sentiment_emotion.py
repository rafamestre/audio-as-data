# -*- coding: utf-8 -*-
"""
Text–Audio Emotion Alignment Analysis
Created: 2025-07-25
Last edited: 2025-10-23
Author: Rafael Mestre
University of Southampton

Description:
    This script performs emotion and sentiment classification on debate transcripts 
    using pre-trained Transformer models. It then aligns text-based predictions 
    with audio-derived emotional features to examine correspondence between 
    spoken and written affect.

    It reproduces the text–audio emotion alignment heatmaps (Figure 5 in the paper).

Input:
    ../data/preprocessed_full_dataset/allDebates_withAnnotations_all_timestamps.csv
    ../results/emotional_features.csv
Output:
    ../results/text_emotion_sentiment.csv
    ../results/figures/audio_text_cooccurrence.(png, svg)
"""


# --------------------------------------------------------------------
# Imports and setup
# --------------------------------------------------------------------
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import pipeline
from tqdm import tqdm

sns.set_context("talk")
sns.set_style("ticks")

# Paths
DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"
PRECOMP_ROOT = DATA_ROOT / "results"            
FIGURE_DIR = RESULTS_ROOT / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------
# Load textual data
# --------------------------------------------------------------------
filename = "allDebates_withAnnotations_all_timestamps.csv"
df = pd.read_csv(DATA_ROOT / "preprocessed_full_dataset" / filename)


# --------------------------------------------------------------------
# Load Transformer models for emotion and sentiment
# --------------------------------------------------------------------
emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    return_all_scores=False,
)

sentiment_classifier = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment"
)

# Sentiment label mapping for clarity
label_map = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive",
}


# --------------------------------------------------------------------
# Process text data and classify
# --------------------------------------------------------------------
emotion_labels, sentiment_labels = [], []

for text in tqdm(df["Speech"], desc="Processing speech text"):
    try:
        if not isinstance(text, str) or text.strip() == "":
            emotion_labels.append(None)
            sentiment_labels.append(None)
            continue

        emotion_result = emotion_classifier(text)[0]["label"]
        emotion_labels.append(emotion_result)

        sentiment_raw = sentiment_classifier(text)[0]["label"]
        sentiment_labels.append(label_map.get(sentiment_raw, sentiment_raw))

    except Exception as e:
        emotion_labels.append(None)
        sentiment_labels.append(None)
        print(f"Skipped due to error: {e}")

# Add classification results to dataframe
df["Emotion"] = emotion_labels
df["Sentiment"] = sentiment_labels

# Save textual emotion/sentiment output
df.to_csv(RESULTS_ROOT / "text_emotion_sentiment.csv", index=False, encoding="utf-8-sig")




# --------------------------------------------------------------------
# Align text results with audio emotion predictions
# --------------------------------------------------------------------
df_audio = pd.read_csv(PRECOMP_ROOT / "emotional_features.csv")
# Convert audio_ID from 'aXXXXXX' to 'fXXXXXX' d
df_audio["Timestamp_ID"] = df_audio["audio_ID"].str.replace("^a", "f", regex=True)

# Merge on both Document and Timestamp_ID
merged_df = pd.merge(
    df,
    df_audio,
    left_on=['Document', 'Timestamp_ID'],
    right_on=['document', 'Timestamp_ID'],
    how='inner'
)

# --------------------------------------------------------------------
# Compute co-occurrence and normalised matrices
# --------------------------------------------------------------------
conf_emotion = pd.crosstab(
    merged_df['text_lab'], merged_df['Emotion'],
    rownames=['Audio'], colnames=['Text']
)
conf_emotion_norm = conf_emotion.div(conf_emotion.sum(axis=1), axis=0).fillna(0).astype(float)

conf_emotion_sentiment = pd.crosstab(
    merged_df['text_lab'], merged_df['Sentiment'],
    rownames=['Audio'], colnames=['Text']
)
conf_emotion_sentiment_norm = conf_emotion_sentiment.div(conf_emotion_sentiment.sum(axis=1), axis=0).fillna(0).astype(float)

# --------------------------------------------------------------------
# Plot heatmaps (audio–text alignment)
# --------------------------------------------------------------------
cmap = sns.color_palette("PuRd", as_cmap=True)

# Create the figure and two axes
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), 
                               gridspec_kw={'width_ratios': [1, 1], 'wspace': 0.1},
                               constrained_layout=True)

# Plot first heatmap (Emotion)
sns.heatmap(
    conf_emotion_norm,
    annot=True,
    annot_kws = {'fontsize': 12},
    cmap=cmap,
    fmt=".0%",
    cbar=False,
    ax=ax1,
    vmin=0, vmax=1
)
ax1.set_xlabel("Text emotion", fontsize=14, labelpad=10)  # pad to align height with ax2
ax1.set_ylabel("Audio emotion", fontsize=14, labelpad=20)  # labelpad adds space from y-ticks
ax1.tick_params(labelsize=14)
ax1.set_xticklabels(ax1.get_xticklabels(), rotation=25, ha='right')

# Plot second heatmap (Sentiment) with shared colorbar
sns.heatmap(
    conf_emotion_sentiment_norm,
    annot=True,
    annot_kws = {'fontsize': 12},
    fmt=".0%",
    cmap=cmap,
    cbar=True,
    ax=ax2,
    vmin=0, vmax=1,
    cbar_kws={'shrink': 0.9, 'location': 'right'}
)
ax2.set_xlabel("Text sentiment", fontsize=14, labelpad=27)
ax2.set_ylabel("") 
ax2.set_yticks([])
ax2.tick_params(labelsize=14)
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0)

# Adjust layout
plt.show()


# Save figures in both formats
fig.savefig(FIGURE_DIR / "figure5_audio_text_cooccurrence.png", dpi=300)
fig.savefig(FIGURE_DIR / "figure5_audio_text_cooccurrence.svg", dpi=300)
