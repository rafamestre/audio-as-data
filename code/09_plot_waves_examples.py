# -*- coding: utf-8 -*-
"""
Waveform and spectrogram visualisation for original and synthesised speech.

Created: 2022-11-23
Last edited: 2025-11-03
Author: Rafael Mestre
University of Southampton

Description
-----------
This script visualises the acoustic characteristics 
of one speech sample from the original debate recording 

It produces waveform, Mel spectrogram, and MFCC plots for each sample.

Outputs
-------
../results/figures/waves/
    <audio>_original_waveform.(png|svg)
    <audio>_original_mel.(png|svg)
    <audio>_original_mel_alone.(png|svg)
"""

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.axes
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import matplotlib.axes._base

# ---------------------------------------------------------------------
# Paths and file setup
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "audio_sentences_wav"
RESULTS_ROOT = ROOT / "results" / "figures" / "waves"
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

# Select debate and file names
debate = "40_2012"
audio_file = "a000161.wav"
audio_file_fake = "d40y2012n0160.wav"
save_name = Path(audio_file).stem


# ---------------------------------------------------------------------
# ORIGINAL VOICE
# ---------------------------------------------------------------------
y, sr = librosa.load(DATA_ROOT / debate / audio_file)
fig = plt.figure(figsize=(10, 6))
ax = fig.gca()

librosa.display.waveshow(y, sr=sr, color="black")
plt.xlabel("Time (s)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["bottom"].set_visible(True)
ax.spines["left"].set_visible(False)
plt.tick_params(left=False, labelleft=False, labelbottom=True)
plt.xticks(fontsize=14)
plt.xlabel("Time (s)", fontsize=16)
ax.set_xlim((0, 4))

fig.savefig(RESULTS_ROOT / f"{save_name}_original_waveform.png", dpi=300, transparent=True)
fig.savefig(RESULTS_ROOT / f"{save_name}_original_waveform.svg", dpi=300, transparent=True)



# Mel spectrogram and MFCCs
mel_spect = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048)
mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

fig, ax = plt.subplots(nrows=2, sharex=True, figsize=(8, 8))
img = librosa.display.specshow(
    librosa.power_to_db(mel_spect, ref=np.max),
    x_axis="time",
    y_axis="mel",
    fmax=8000,
    ax=ax[0],
)
fig.colorbar(img, ax=[ax[0]], format="%+2.0f dB")
ax[0].set(title="Mel spectrogram")
ax[0].label_outer()

img = librosa.display.specshow(mfccs, x_axis="time", ax=ax[1])
fig.colorbar(img, ax=[ax[1]])
ax[1].set(title="MFCCs", xlabel="Time (s)")

fig.savefig(RESULTS_ROOT / f"{save_name}_original_mel.png", dpi=300, transparent=True)
fig.savefig(RESULTS_ROOT / f"{save_name}_original_mel.svg", dpi=300, transparent=True)

# Isolated Mel spectrogram
fig = plt.figure(figsize=(10, 6))
img = librosa.display.specshow(librosa.power_to_db(mel_spect, ref=np.max),
                               x_axis="time", y_axis="mel", fmax=8000)
cb = fig.colorbar(img, format="%+2.0f dB")
cb.ax.tick_params(labelsize=14)
plt.title("Mel spectrogram")
plt.xlabel("Time (s)", fontsize=16)
plt.ylabel("Frequency (Hz)", fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

fig.savefig(RESULTS_ROOT / f"{save_name}_original_mel_alone.png", dpi=300, transparent=True)
fig.savefig(RESULTS_ROOT / f"{save_name}_original_mel_alone.svg", dpi=300, transparent=True)


