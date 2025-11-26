# -*- coding: utf-8 -*-
"""
Analysis of audio features for US presidential debates.

Created: 2023-06-20
Last edited: 2025-10-23
Author: Rafael Mestre
University of Southampton

Description:
    This script analyses audio features from presidential debate recordings.
    It produces the visualisations shown in Figure 3 of the paper, including:
    (a) Top/bottom speakers by pitch
    (b) Energy variation across debates
    (c) Temporal pitch and energy patterns in early and late debates.
    
    All input data must come from 'audio_features.pkl' created by extract_audio_features.py.
    Figures are saved automatically in ../results/figures/.
"""


# --------------------------------------------------------------------
# Imports and general setup
# --------------------------------------------------------------------
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.dates as mdates
import seaborn as sns
import matplotlib.pyplot as plt

tqdm.pandas()
sns.set_context("talk")
sns.set_style("ticks")

# --------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------
HOP_LENGTH = 512
SAMPLE_RATE = 16000
N_FFT = 2048
hop_length_seconds = HOP_LENGTH / SAMPLE_RATE  # conversion to seconds

# Paths
DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"
PRECOMP_ROOT = DATA_ROOT / "results"            
FIGURE_DIR = RESULTS_ROOT / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Input files
filename = "allDebates_withAnnotations_all_timestamps.csv"
subfolder = Path("preprocessed_full_dataset")
features_file = PRECOMP_ROOT / "audio_features.pkl"

# --------------------------------------------------------------------
# Load and prepare data
# --------------------------------------------------------------------
df = pd.read_pickle(features_file)
df["pitch_variation"] = df["pitch"].apply(np.nanvar)
df["pitch_std"] = df["pitch"].apply(np.nanstd)
df["rms_norm_maxmin"] = df.groupby("Document")["avg_rms_energy"].transform(lambda x: x / x.abs().max())
df["rms_norm_av"] = df.groupby("Document")["avg_rms_energy"].transform(lambda x: x / x.mean())

# Colour scheme for party affiliation
colors = {
    "Democratic": "#1E90FF",  # Dodger Blue
    "Republican": "#FF6347",  # Tomato
    "Independent": "green",
    "Non-Candidate": "gray",
}


# --------------------------------------------------------------------
# FIGURE 3C — Pitch comparison: first vs last debate
# --------------------------------------------------------------------
def plot_average_pitch_per_second(df, ax, window_size=1, normalize=True):
    """Plot rolling average pitch over time for each speaker within one debate."""
    speakers = df["Speaker"].unique()

    speaker_colors = {
        speaker: colors[df[df["Speaker"] == speaker]["Party"].values[0]
                if df[df["Speaker"] == speaker]["SpeakerType"].values[0] == "Candidate"
                else "Non-Candidate"]
        for speaker in speakers
    }


    speaker_lines = {}  # This will hold the speaker:line pairs
    speaker_mean_std = {}  # This will hold the mean and std for each speaker

    if normalize:
        for speaker in speakers:
            speaker_pitch = df[df['Speaker'] == speaker]['pitch']
            flat_speaker_pitch = np.hstack(speaker_pitch.values)
            speaker_mean_std[speaker] = (np.nanmean(flat_speaker_pitch), np.nanstd(flat_speaker_pitch))

    for speaker in speakers:
        speaker_df = df[df['Speaker'] == speaker]  # Filter data for the current speaker
        speaker_type = speaker_df['SpeakerType'].iloc[0]
        
        # Segment of uninterrupted speech
        for _, group in speaker_df.groupby(speaker_df.index.to_series().diff().ne(1).cumsum()):
            all_pitch = []
            all_times = []
            all_speakers = []

            for _, row in group.iterrows():
                pitch = row["pitch"]
                begin_time = row["Begin_s"]
                speaker = row["Speaker"]

                if normalize:
                    mean, std = speaker_mean_std[speaker]
                    pitch = (pitch - mean)/std

                time_in_seconds = np.arange(len(pitch)) * hop_length_seconds
                time_in_seconds += begin_time  # Adjust time to start from the beginning of the utterance

                all_pitch.extend(pitch)
                all_times.extend(time_in_seconds)
                all_speakers.extend([speaker]*len(pitch))

            # Create a time series with the pitch data, start rolling window from the beginning of the first utterance
            ts = pd.Series(all_pitch, index=pd.to_datetime(all_times, unit='s'))

            # Use a rolling window to calculate the mean pitch
            resampled_pitch = ts.rolling(window=f'{window_size}S',
                                         center=True).mean()

            # Plot the segment with color for the current speaker
            timestamp_in_seconds = resampled_pitch.index
            speaker_type = df[df["Speaker"] == speaker]["SpeakerType"].values[0]
            line, = ax.plot(timestamp_in_seconds, resampled_pitch, color=speaker_colors[speaker])
            
            # If the speaker is a candidate, label with their name. Else, label as "Moderator".
            line_label = speaker if speaker_type == 'Candidate' else 'Moderator'
            line.set_label(line_label)
            
            # Update dictionary with the line object and its corresponding label
            speaker_lines[line_label] = line
        
    # format the x-ticks
    xformatter = mdates.DateFormatter('%H:%M:%S')
    ax.xaxis.set_major_formatter(xformatter)
    
    # Rotate date labels automatically
    fig.autofmt_xdate()
    plt.legend(speaker_lines.values(), speaker_lines.keys())

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Average Pitch" + (" (Normalized)" if normalize else ""), 
                  fontsize = 15)
    ax.legend(handles=list(speaker_lines.values()), loc='center left', 
              framealpha=0.8, edgecolor='none', 
              facecolor='white', fancybox=False, shadow=False,
              bbox_to_anchor=(1, 0.5))
    ax.set_ylim(-3 if normalize else 50, 3 if normalize else 275)  
    ax.grid(axis = 'y')
    
    max_timestamp = timestamp_in_seconds[-1] if len(timestamp_in_seconds) > 0 else None
    
    return max_timestamp


fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(20, 7), sharex=True)
max_1960 = plot_average_pitch_per_second(df[df["Document"] == "1_1960"], axes[0], window_size=5, normalize=True)
axes[0].set_title("1960 Debate 1")
max_2020 = plot_average_pitch_per_second(df[df["Document"] == "45_2020"], axes[1], window_size=5, normalize=True)
axes[1].set_title("2020 Debate 45")
limit = min(ts for ts in [max_1960, max_2020] if ts is not None)
for ax in axes:
    ax.set_xlim(0, limit)
plt.tight_layout()
fig.savefig(FIGURE_DIR / "figure3c_pitch_first_last.png", dpi=300)
fig.savefig(FIGURE_DIR / "figure3c_pitch_first_last.svg", dpi=300)
plt.close(fig)





# --------------------------------------------------------------------
# AVERAGE PITCH PER SECOND FOR EACH DEBATE
# --------------------------------------------------------------------
def plot_average_pitch_per_second(df, window_size=1, normalize=True,
                                  save=False, save_dir=None, filename=None):
    """
    Plot rolling average pitch per second for each debate segment and speaker.

    Parameters
    ----------
    df : pd.DataFrame
        Debate data containing 'pitch', 'Speaker', 'Begin_s', and 'SpeakerType'.
    window_size : int, optional
        Size of the rolling window in seconds.
    normalize : bool, optional
        If True, normalises pitch per speaker (z-score).
    save : bool, optional
        If True, saves the figure as .png and .svg.
    save_dir : Path, optional
        Directory to save the figures. Defaults to FIGURE_DIR / 'pitch'.
    filename : str, optional
        Name of the file to save (without extension).
    """
    speakers = df["Speaker"].unique()

    # Map each speaker to their party colour (or non-candidate grey)
    speaker_colors = {
        speaker: colors[df[df["Speaker"] == speaker]["Party"].values[0]
                        if df[df["Speaker"] == speaker]["SpeakerType"].values[0] == "Candidate"
                        else "Non-Candidate"]
        for speaker in speakers
    }

    fig, ax = plt.subplots(figsize=(14, 6))
    speaker_lines, speaker_mean_std = {}, {}

    # Normalise pitch for each speaker (optional)
    if normalize:
        for speaker in speakers:
            speaker_pitch = df[df["Speaker"] == speaker]["pitch"]
            flat = np.hstack(speaker_pitch.values)
            speaker_mean_std[speaker] = (np.nanmean(flat), np.nanstd(flat))

    # Plot speaker trajectories over time
    for speaker in speakers:
        speaker_df = df[df["Speaker"] == speaker]
        for _, group in speaker_df.groupby(speaker_df.index.to_series().diff().ne(1).cumsum()):
            all_pitch, all_times = [], []

            for _, row in group.iterrows():
                pitch = row["pitch"]
                if normalize:
                    mean, std = speaker_mean_std[speaker]
                    pitch = (pitch - mean) / std
                times = np.arange(len(pitch)) * hop_length_seconds + row["Begin_s"]
                all_pitch.extend(pitch)
                all_times.extend(times)

            # Rolling mean pitch across time
            ts = pd.Series(all_pitch, index=pd.to_datetime(all_times, unit="s"))
            smoothed_pitch = ts.rolling(window=f"{window_size}S", center=True).mean()

            line, = ax.plot(smoothed_pitch.index, smoothed_pitch,
                            color=speaker_colors[speaker])
            label = speaker if speaker_df["SpeakerType"].iloc[0] == "Candidate" else "Moderator"
            line.set_label(label)
            speaker_lines[label] = line

    # Formatting
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    fig.autofmt_xdate()
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"Average Pitch{' (Normalised)' if normalize else ''}")
    ax.legend(handles=list(speaker_lines.values()))
    ax.set_ylim(-3 if normalize else 0, 3 if normalize else 300)
    ax.grid(True)

    # Save figures if required
    if save:
        save_dir = Path(save_dir or FIGURE_DIR / "pitch")
        save_dir.mkdir(parents=True, exist_ok=True)
        base = save_dir / filename
        fig.savefig(base.with_suffix(".png"), dpi=300)
        fig.savefig(base.with_suffix(".svg"), dpi=300)
        plt.close(fig)
    else:
        plt.show()
        

# --------------------------------------------------------------------
# Generate plots for each debate
# --------------------------------------------------------------------
plt.ioff()  # disable interactive mode for batch saving

for document in df["Document"].unique():
    df_this = df[df["Document"] == document]
    plot_average_pitch_per_second(df_this,
                                  window_size=5,
                                  normalize=True,
                                  save=True,
                                  save_dir=FIGURE_DIR / "pitch",
                                  filename=f"{document}_pitch_norm_5s")

plt.ion()  # re-enable interactive plotting




# --------------------------------------------------------------------
# FIGURE 3A — Top and Bottom Speakers by Pitch
# --------------------------------------------------------------------
def plot_top_bottom_pitch(df, N=5, save=False, save_dir=None, filename=None):
    """
    Plot top and bottom N speakers by average pitch (with std-error bars).
    Reproduces Figure 3A of the paper.

    Parameters
    ----------
    df : pd.DataFrame
        Must include ['Speaker','avg_pitch','pitch_std'].
    N : int, optional
        Number of top/bottom speakers to display.
    save : bool, optional
        If True, saves figure to disk (.png and .svg).
    save_dir : Path, optional
        Directory to save figures (defaults to FIGURE_DIR / 'pitch_summary').
    filename : str, optional
        Base filename (without extension).
    """
    sns.set_style("ticks")
    palette = sns.color_palette("husl", 2)

    # Aggregate mean pitch and std per speaker
    speaker_stats = df.groupby("Speaker")[["avg_pitch", "pitch_std"]].mean().reset_index()

    # Identify top and bottom N speakers
    top_speakers = speaker_stats.sort_values("avg_pitch", ascending=False).head(N).sort_values("avg_pitch")
    bottom_speakers = speaker_stats.sort_values("avg_pitch", ascending=True).head(N)

    # Dual-axis figure to highlight extreme ranges (broken axis)
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(6, 8))

    # --- Upper panel: top speakers ---
    ax1.barh(top_speakers["Speaker"], top_speakers["avg_pitch"],
             color=palette[0], xerr=top_speakers["pitch_std"],
             ecolor="darkslategray", alpha=0.8, label=f"Top {N} speakers")
    ax1.tick_params(bottom=False)
    ax1.spines["bottom"].set_visible(False)

    # --- Lower panel: bottom speakers ---
    ax2.barh(bottom_speakers["Speaker"], bottom_speakers["avg_pitch"],
             color=palette[1], xerr=bottom_speakers["pitch_std"],
             ecolor="darkslategray", alpha=0.8, label=f"Bottom {N} speakers")
    ax2.set_xlabel("Average Pitch", fontsize=18)
    ax2.spines["top"].set_visible(False)

    # Slanted connectors between broken axes
    d = .5
    kwargs = dict(marker=[(-1, -d), (1, d)], markersize=12,
                  linestyle="none", color="k", mec="k", mew=1, clip_on=False)
    ax1.plot(0, 0, transform=ax1.transAxes, **kwargs)
    ax2.plot(0, 1, transform=ax2.transAxes, **kwargs)

    sns.despine(ax=ax1, bottom=True)
    sns.despine(ax=ax2)
    plt.tight_layout()
    fig.subplots_adjust(hspace=0.025)

    if save:
        save_dir = Path(save_dir or FIGURE_DIR / "pitch_summary")
        save_dir.mkdir(parents=True, exist_ok=True)
        base = save_dir / (filename or "figure3a_pitch_top_bottom")
        fig.savefig(base.with_suffix(".png"), dpi=300)
        fig.savefig(base.with_suffix(".svg"), dpi=300)
        plt.close(fig)
    else:
        plt.show()


# --- Reproduce Figure 3A ---
plot_top_bottom_pitch(
    df[df["SpeakerType"] == "Candidate"],
    save=True,
    save_dir=FIGURE_DIR,
    filename="figure3a_pitch_top_bottom"
)




# --------------------------------------------------------------------
# FIGURE 3B — Energy Differences Between Candidates Across Debates
# --------------------------------------------------------------------
def plot_candidates_energy(df, mode="minmax", N=3, save=False, save_dir=None, filename=None):
    """
    Plot top and bottom N debates ranked by the energy difference between candidates.
    Reproduces Figure 3B of the paper.

    Parameters
    ----------
    df : pd.DataFrame
        Full debate dataframe including 'SpeakerType', 'Document', 'rms_norm_maxmin',
        'rms_norm_av', 'Party', and 'Speaker'.
    mode : {'minmax','average'}, optional
        Determines whether to use min–max or mean-normalised RMS energy.
    N : int, optional
        Number of debates to show in each row (top/bottom extremes).
    save : bool, optional
        If True, saves figure to disk (.png and .svg).
    save_dir : Path, optional
        Output directory (defaults to FIGURE_DIR / 'energy_difference').
    filename : str, optional
        Base name for saved file (without extension).
    """
    sns.set_style("ticks")

    # Filter only candidate utterances
    df_candidates = df[df["SpeakerType"] == "Candidate"]

    # Speaker-specific colour mapping
    speakers = df["Speaker"].unique()
    speaker_colors = {
        speaker: colors[df[df["Speaker"] == speaker]["Party"].values[0]
                        if df[df["Speaker"] == speaker]["SpeakerType"].values[0] == "Candidate"
                        else "Non-Candidate"]
        for speaker in speakers
    }

    # Compute energy difference for each debate
    debates = df_candidates["Document"].unique()
    energy_diffs = {deb: calculate_energy_diff(df_candidates, deb, mode) for deb in debates}

    # Sort debates by magnitude of difference
    sorted_debates = sorted(energy_diffs, key=energy_diffs.get)
    bottom_debates = sorted_debates[:N]
    top_debates = sorted_debates[-N:]

    # Create a 2×N grid (top row = smallest diffs, bottom row = largest)
    fig, axs = plt.subplots(2, N, figsize=(14, 8), sharey=True)
    create_subplots(df_candidates, bottom_debates, mode, axs, speaker_colors, row=0)
    create_subplots(df_candidates, top_debates, mode, axs, speaker_colors, row=1)

    plt.tight_layout()
    sns.despine()

    if save:
        save_dir = Path(save_dir or FIGURE_DIR / "energy_difference")
        save_dir.mkdir(parents=True, exist_ok=True)
        base = save_dir / (filename or f"figure3b_energy_diff_{mode}")
        fig.savefig(base.with_suffix(".png"), dpi=300)
        fig.savefig(base.with_suffix(".svg"), dpi=300)
        plt.close(fig)
    else:
        plt.show()


def calculate_energy_diff(df, debate, mode):
    """
    Compute the difference between the highest and lowest candidate RMS energy
    for a given debate.
    """
    df_debate = df[df["Document"] == debate]
    if mode == "minmax":
        speaker_stats = df_debate.groupby("Speaker")["rms_norm_maxmin"].mean().reset_index()
    else:
        speaker_stats = df_debate.groupby("Speaker")["rms_norm_av"].mean().reset_index()
    return speaker_stats["mean"].max() - speaker_stats["mean"].min() if "mean" in speaker_stats else \
           speaker_stats["rms_norm_av"].max() - speaker_stats["rms_norm_av"].min()


def create_subplots(df, debates, mode, axs, speaker_colors, row):
    """
    Create bar subplots for each debate in the top/bottom panels.
    """
    for i, debate in enumerate(debates):
        df_debate = df[df["Document"] == debate]

        if mode == "minmax":
            speaker_stats = df_debate.groupby("Speaker")["rms_norm_maxmin"].agg(["mean", "std"]).reset_index()
        else:
            speaker_stats = df_debate.groupby("Speaker")["rms_norm_av"].agg(["mean", "std"]).reset_index()

        speakers = speaker_stats["Speaker"].to_numpy()
        x = speaker_stats["mean"].to_numpy()
        e = speaker_stats["std"].to_numpy()
        colours = [speaker_colors[s] for s in speakers]

        axs[row, i].bar(speakers, x, yerr=e, color=colours,
                        ecolor="darkslategray", capsize=2, alpha=0.8)
        if i == 0:
            axs[row, i].set_ylabel("Average RMS Energy", fontsize=18)
        axs[row, i].set_title(debate, fontsize=16)
        axs[row, i].tick_params(axis="x", rotation=45)


# --------------------------------------------------------------------
# Reproduce Figure 3B
# --------------------------------------------------------------------
plot_candidates_energy(
    df,
    mode="average",
    N=4,
    save=True,
    save_dir=FIGURE_DIR,
    filename="figure3b_energy_difference_average"
)
