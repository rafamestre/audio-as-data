#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Replication pipeline for the Audio-as-Data study
Author: Rafael Mestre
University of Southampton
Last updated: 2025-11-07

Description
-----------
Runs all necessary analyses to reproduce tables and figures from the paper.
Assumes pre-computed feature files are already present in /results/.
Logs progress and runtime to /results/run_log.txt.
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT
RESULTS = ROOT / "results"
LOG = RESULTS / "run_log.txt"
RESULTS.mkdir(exist_ok=True)

# Order chosen to reproduce all tables and figures
scripts = [
    "04_speaker_classification_all.py",   # Table 3
    "05_analyse_audio_features.py",        # Figure 3
    "06_text_sentiment_emotion.py",        # Figure 5
    "07_emotion_analysis.py",              # Figure 4
    "08_agreement_alignment.py",           # Figure 1
    "09_plot_waves_examples.py",           # Figure 2
]

def log(msg: str):
    ts = time.strftime("[%Y-%m-%d %H:%M:%S]")
    line = f"{ts} {msg}"
    print(line)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

if __name__ == "__main__":
    start = time.time()
    log("=== Starting replication pipeline ===")

    for script in scripts:
        path = CODE / script
        log(f"Running {script} ...")
        t0 = time.time()
        try:
            subprocess.run([sys.executable, str(path)], check=True)
            log(f"✓ Completed {script} in {time.time() - t0:.1f} seconds")
        except subprocess.CalledProcessError as e:
            log(f"✗ Error in {script}: {e}")
            log("Aborting pipeline.")

    total_time = (time.time() - start) / 60
    log(f"=== Replication completed successfully in {total_time:.1f} minutes ===")
