#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audio feature extraction for utterance-level clips in US presidential debates.

Created: 2023-07-28
Last edited: 2025-10-23
Author: Rafael Mestre
University of Southampton

Description:
    This script extracts low-level audio features (MFCCs, pitch, RMS energy, etc.)
    from segmented debate utterances. It reads utterance metadata from
    ../data/preprocessed_full_dataset/allDebates_withAnnotations_all_timestamps.csv
    and expects audio clips under ../data/audio_sentences_wav/<Document>/aXXXXXX.wav.
    Results are saved in ../results/ as audio_features.pkl and audio_features.json.
"""

from pathlib import Path
import pandas as pd
import librosa
import numpy as np
from tqdm import tqdm
import os


tqdm.pandas()

# -------------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------------
HOP_LENGTH = 512
SAMPLE_RATE = 16000
N_FFT = 2048
hop_length_seconds = HOP_LENGTH / SAMPLE_RATE  # length of analysis hop in seconds

# -------------------------------------------------------------------------
# Feature extraction
# -------------------------------------------------------------------------


# Load audio files and extract features
def extract_features(file_name, n_mfcc=40, sample_rate=SAMPLE_RATE, n_fft=N_FFT, 
                     hop_length=HOP_LENGTH):
    """
    Extracts MFCCs, pitch, RMS energy, zero-crossing rate, and formants
    from an audio file. Returns a dictionary of feature values.
    """
    try:
        # Load the audio signal
        audio, _ = librosa.load(file_name, sr=sample_rate, res_type='kaiser_fast')

        # Core features
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc,
                                     n_fft=n_fft, hop_length=hop_length)
        pitch, *_ = librosa.pyin(audio,
                                 fmin=librosa.note_to_hz('C2'),
                                 fmax=librosa.note_to_hz('C7'),
                                 sr=sample_rate,
                                 hop_length=hop_length)
        pitch_variation = np.var(pitch)
        rms_energy = librosa.feature.rms(y=audio, hop_length=hop_length)
        zero_crossings = librosa.feature.zero_crossing_rate(
            y=audio, frame_length=n_fft, hop_length=hop_length
        )
        formants = get_formants(audio, sample_rate)

        # Duration and frame count
        duration = librosa.get_duration(y=audio, sr=sample_rate)
        length_frames = len(pitch) if pitch is not None else np.nan
    
    except Exception as e:
        # Skip file and print warning if it fails
        print("Error encountered while parsing file:", file_name)
        print(e)
        return None

    # Aggregate scalar statistics
    avg_pitch = np.nanmean(pitch)
    avg_rms_energy = np.average(rms_energy)
    avg_zero_crossings = np.average(zero_crossings)

    return {
        "mfcc": mfccs.T,
        "pitch": pitch,
        "avg_pitch": avg_pitch,
        "pitch_variation": pitch_variation,
        "avg_rms_energy": avg_rms_energy,
        "avg_zero_crossings": avg_zero_crossings,
        "formants": formants,
        "duration": duration,
        "length_frames": length_frames,
    }



def get_formants(y, sr):
    """
    Estimates formant frequencies using linear predictive coding (LPC).
    """
    A = librosa.lpc(y, order=2)
    roots = np.roots(A)
    roots = np.real(roots)
    roots = [r for r in roots if r >= 0]
    freqs = np.sort(np.arctan2(roots, 1.0) * (sr / (2 * np.pi)))
    return freqs

def process_df(df=None, save_dir=Path('.'), save_name='audio_features',
               data_filepath=Path(r'../data'), save_format='pickle', save=True):
    """
    Loops through all utterances in the metadata dataframe,
    extracts features for each, and saves the resulting dataset.
    """

    # Ensure extension consistency
    if not save_name.endswith('.pkl') and not save_name.endswith('.json'):
        save_name += '.pkl' if save_format == 'pickle' else '.json'

    df_path = save_dir / save_name

    # Construct the full path to each audio clip
    df.loc[:, 'file_name'] = df.apply(
        lambda row: str(Path(
            data_filepath, "audio_sentences_wav",
            row["Document"],
            row["Timestamp_ID"].replace('f', 'a') + ".wav"
        )),
        axis=1
    )

    # Apply extraction to each file with progress bar
    df.loc[:, ['mfcc', 'pitch', 'avg_pitch', 'pitch_variation',
               'avg_rms_energy', 'avg_zero_crossings',
               'formants', 'duration', 'length_frames']] = \
        df['file_name'].progress_apply(lambda file: pd.Series(extract_features(file)))

    # Ensure results directory exists
    os.makedirs(save_dir, exist_ok=True)

    # Save to pickle or JSON
    if save:
        if save_format == 'pickle':
            df.to_pickle(df_path)
        elif save_format == 'json':
            df.to_json(df_path, default_handler=str)
        else:
            raise ValueError('Unsupported file format.')
    return df



# -----------------------
# Main execution
# -----------------------
ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT.parent / 'data'
RESULTS_ROOT = ROOT.parent / 'results'

subfilepath = Path('preprocessed_full_dataset')
filename = 'allDebates_withAnnotations_all_timestamps.csv'

# Load metadata (use .head(100) temporarily for testing)
df = pd.read_csv(DATA_ROOT / subfilepath / filename)
# df = pd.read_csv(DATA_ROOT / subfilepath / filename).head(100)

# Extract features and save outputs
df = process_df(df,
                save_dir=RESULTS_ROOT,
                save_name='audio_features',
                data_filepath=DATA_ROOT,
                save_format='pickle')

# Save also as JSON
df.to_json(RESULTS_ROOT / 'audio_features.json', default_handler=str)






