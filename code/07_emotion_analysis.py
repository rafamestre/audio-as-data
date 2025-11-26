# -*- coding: utf-8 -*-
"""
Emotion Analysis of US Presidential Debates

Created: 2023-08-08
Last edited: 2025-10-23
Author: Rafael Mestre
University of Southampton

Description:
    This script analyses emotional features and psychological dimensions
    (valence, arousal, dominance) in US presidential debates.
    It reproduces Figure 4 of the paper, including:
        (a) Distribution of categorical emotions across debates
        (b) Top and bottom speakers by emotional labels
        (c) Mean valence, arousal, and dominance by debate and by speaker.

    Input:
        ../data/results/emotional_features.csv
    Output:
        Figures (.png and .svg) saved in ../results/figures/.
"""

# --------------------------------------------------------------------
# Imports and setup
# --------------------------------------------------------------------
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_context("talk")
sns.set_style("ticks")

# Paths
DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"
PRECOMP_ROOT = DATA_ROOT / "results"            
FIGURE_DIR = RESULTS_ROOT / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------
# Load data
# --------------------------------------------------------------------
df = pd.read_csv(PRECOMP_ROOT / "emotional_features.csv")

# Correct small naming issue
df = df.rename(columns={"arosal": "arousal"})


# --------------------------------------------------------------------
# Figure 4A — Emotion distribution by debate
# --------------------------------------------------------------------
def plot_emotions(df):
    """Plot proportion of categorical emotion labels per debate."""
    emotion_counts = df.groupby(["document", "text_lab"]).size().unstack().fillna(0)
    emotion_percentages = (emotion_counts.T / emotion_counts.sum(axis=1)).T * 100

    # Order debates chronologically by prefix number
    ordered = emotion_percentages.index.to_series().str.split("_").str[0].astype(int).sort_values().index
    emotion_percentages = emotion_percentages.reindex(ordered)

    fig, ax = plt.subplots(figsize=(12, 6))
    emotion_percentages.plot(kind="bar", stacked=True, ax=ax, colormap="viridis")

    ax.set_ylabel("Percentage (%)", fontsize=18)
    ax.set_xlabel("Debate", fontsize=18)
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(title="Emotion", loc="upper left",
              bbox_to_anchor=(0.25, 1.2), ncol=4, fontsize=12,
              frameon=False)
    plt.xticks(rotation=90)
    plt.tight_layout()
    sns.despine()

    fig.savefig(FIGURE_DIR / "figure4a_emotions_debates.svg", dpi=300)
    fig.savefig(FIGURE_DIR / "figure4a_emotions_debates.png", dpi=300)

plot_emotions(df)


# --------------------------------------------------------------------
# Figure 4B — Top and bottom speakers by categorical emotion
# --------------------------------------------------------------------
# Calculate the total count of each emotion for each speaker
emotion_counts_by_speaker = df.groupby('speaker')['text_lab'].value_counts().unstack(fill_value=0)

# Calculate the total number of utterances for each speaker
total_utterances_by_speaker = df['speaker'].value_counts()

# Compute the percentage of each emotion relative to the total utterances for each speaker
emotion_percentages_by_speaker = (emotion_counts_by_speaker.T / total_utterances_by_speaker).T * 100

# Rank the speakers based on the percentage of each emotion
ranked_speakers_by_emotion = {
    emotion: emotion_percentages_by_speaker[emotion].sort_values(ascending=False)
    for emotion in ['ang', 'hap', 'sad', 'neu']
}

angry_speakers = ranked_speakers_by_emotion['ang']


def plot_candidates_emotion(ranked_speakers_by_emotion, emotion='ang', N=3):
    # Set Seaborn style
    sns.set_style("ticks")
    
    # Define Seaborn color palette to use
    palette = sns.color_palette("husl", 2)

    emotion_speakers = ranked_speakers_by_emotion[emotion]

    # Get the top N and bottom N speakers
    bottom_speakers = emotion_speakers.tail(N).sort_values()
    top_speakers = emotion_speakers.head(N).sort_values()
        
    # Create the broken axes
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(6, 8))
    
    # Plot the bottom N speakers on ax1
    ax1.barh(top_speakers.index, top_speakers.values, color=palette[0], ecolor='darkslategray', alpha=0.8, label=f'Bottom {N} Speakers')
    ax1.set_yticklabels(top_speakers.index, rotation=45)
    ax1.tick_params(bottom=False)  # Remove ticks of the top axis

    # Plot the top N speakers on ax2
    ax2.barh(bottom_speakers.index, bottom_speakers.values, color=palette[1], ecolor='darkslategray', alpha=0.8, label=f'Top {N} Speakers')
    ax2.set_yticklabels(bottom_speakers.index, rotation=45)
    
    # Set shared x-axis properties
    ax1.set_xlim(0, 100)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel(f'Percentage (%) of {emotion} labels', fontsize=18)
    
    # Hide the spines between ax1 and ax2
    ax1.spines['bottom'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    
    # Add slanted lines for the broken axis effect
    d = .5  # proportion of vertical to horizontal extent of the slanted line
    kwargs = dict(marker=[(-1, -d), (1, d)], markersize=12,
                  linestyle="none", color='k', mec='k', mew=1, clip_on=False)
    ax1.plot(0,0, transform=ax1.transAxes, **kwargs)
    ax2.plot(0,1, transform=ax2.transAxes, **kwargs)
    
    plt.tight_layout()
    fig.subplots_adjust(hspace=0.025)  # adjust space between axes
    sns.despine()
    sns.despine(ax=ax1, bottom=True)
    plt.show()
    
    fig.savefig(FIGURE_DIR / f"figure4b_{emotion}_labels.svg", dpi=300)
    fig.savefig(FIGURE_DIR / f"figure4b_{emotion}_labels.png", dpi=300)

# Running the function to visualize the results
plot_candidates_emotion(ranked_speakers_by_emotion, 'ang', N = 5)



# --------------------------------------------------------------------
# Figure 4C — Top and bottom speakers by valence, arousal, dominance
# --------------------------------------------------------------------

# Calculate the mean values for dominance, arousal, and valence for each speaker
average_values_by_speaker = df.groupby('speaker')[['dominance', 'arousal', 'valence']].mean()

# Rank speakers by dominance, arousal, and valence
dominance_ranked = average_values_by_speaker['dominance'].sort_values(ascending=False)
arousal_ranked = average_values_by_speaker['arousal'].sort_values(ascending=False)
valence_ranked = average_values_by_speaker['valence'].sort_values(ascending=False)

# Calculate the standard deviation values for dominance, arousal, and valence for each speaker
std_dev_values_by_speaker = df.groupby('speaker')[['dominance', 'arousal', 'valence']].std()

# Define Seaborn color palette to use
palette = sns.color_palette("husl", 2)


def plot_speakers_by_dimension(average_values_by_speaker, std_dev_values_by_speaker, N=3):
    # Define Seaborn color palette to use
    palette = sns.color_palette("husl", 2)
    
    # Create the axes
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(16, 5))

    for dimension, ax in zip(['dominance','arousal','valence'], axes):

        # Rank speakers by the given dimension
        ranked = average_values_by_speaker[dimension].sort_values(ascending=False)
        
        # Get the top N and bottom N speakers
        bottom_speakers = ranked.tail(N)
        top_speakers = ranked.head(N)
        
        # Get standard deviation for top and bottom speakers
        bottom_std_dev = std_dev_values_by_speaker.loc[bottom_speakers.index, dimension]
        top_std_dev = std_dev_values_by_speaker.loc[top_speakers.index, dimension]
        
        # Plot the top N speakers on the left side with error bars for standard deviation
        ax.bar(np.arange(N), top_speakers.values, yerr=top_std_dev.values,
               color=palette[0], ecolor='darkslategray', 
               alpha=0.8, label=f'Bottom {N} Speakers', capsize=5)
        
        # Plot the bottom N speakers on the right side with error bars for standard deviation
        ax.bar(np.arange(N+1, 2*N+1), bottom_speakers.values, yerr=bottom_std_dev.values,
               color=palette[1], ecolor='darkslategray', 
               alpha=0.8, label=f'Top {N} Speakers', capsize=5)
        
        # Set xticks and xticklabels
        ax.set_xticks(list(np.arange(N)) + list(np.arange(N+1, 2*N+1)))
        ax.set_xticklabels(list(top_speakers.index) + list(bottom_speakers.index), rotation=65)
        
        # # Add slanted lines for the broken axis effect
        # d = .015  # proportion of vertical to horizontal extent of the slanted line
        # kwargs = dict(marker=[(-d, -1), (d, 1)], markersize=12,
        #               linestyle="none", color='k', mec='k', mew=1, clip_on=False)
        # ax.plot([N, N], [-0.05, 1.05], transform=ax.get_xaxis_transform(), **kwargs)
        
        # Axis title
        ax.set_title(dimension.capitalize(), fontsize=16)
        ax.set_ylim(0,1)
    
    plt.tight_layout()
    sns.despine()
    
    plt.show()
    
    fig.savefig(FIGURE_DIR / "figure4c_top_bottom_dimensions.svg", dpi=300)
    fig.savefig(FIGURE_DIR / "figure4c_top_bottom_dimensions.png", dpi=300)


plot_speakers_by_dimension(average_values_by_speaker, 
                           std_dev_values_by_speaker, N=5)





