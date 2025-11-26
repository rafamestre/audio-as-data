# Replication Package for "Audio as Data: Analysing Voice Features in Political Speech"

**Author:** Rafael Mestre  
**Affiliation:** University of Southampton  
**Journal:** *Political Analysis* (Forthcoming 2025)  
**DOI (Code Ocean):** _to be added after upload_

---

## Overview

This package reproduces all analyses, tables, and figures reported in the paper.  
It uses precomputed feature files stored in `/results/` and runs the following scripts sequentially:

| Step | Script | Purpose | Output |
|------|---------|----------|---------|
| 1 | `04_speaker_classification_all.py` | Reproduces Table 3 (speaker classification results) | `/results/speaker_*.csv` |
| 2 | `05_analyse_audio_features.py` | Reproduces Figure 3 (audio feature analysis) | `/results/figures/figure3*` |
| 3 | `06_text_sentiment_emotion.py` | Reproduces Figure 5 (text–audio emotion alignment) | `/results/figures/figure5*` |
| 4 | `07_emotion_analysis.py` | Reproduces Figure 4 (emotion analysis) | `/results/figures/figure4*` |
| 5 | `08_agreement_alignment.py` | Reproduces Figure 1 (alignment evaluation) | `/results/figures/figure1*` |
| 6 | `09_plot_waves_examples.py` | Reproduces Figure 2 (waveform examples) | `/results/figures/waves/` |

Previous files labelled from 01 to 03 are not essential to reproduce the results, but extract the audio features necessary for the analyses, and are provided for reproducibility purposes.

Run all steps automatically with:

```bash 
run_all.py
```


## Folder Structure

```text
Replication/
├── code/                # All analysis scripts
├── data/                
├── results/             # Precomputed features and output folders
│   ├── figures/
│   ├── audio_features.pkl
│   ├── wav2vec2_features.csv
│   └── emotional_features.csv
├── run_all.py           # Main pipeline script
├── requirements.txt     # Dependency list
└── README.md            # This file
```



# Data Availability


All metadata and preprocessed datasets required for replication are included or openly accessible.

Raw debate audio files are not redistributed due to copyright restrictions, but the processed/derived audio features necessary to run the models are provided. One example of an utterance used to generate an example audio wave is also provided. Authors can be contacted for more details or a copy for research purposes.

The `data` folder constains a `results` subfolder with all the pre-computed results. These results can be reproduced into the folder `results` in the root directory in each run, but they are provided separately inside `data` to have a stable non-overwrittable copy.

Paths for local reproduction expect the following directory structure in `data`:


```text
data/preprocessed_full_dataset/
data/audio_sentences_wav/
data/In-house audio alignment evaluation/
```



# Computational Requirements


Python: tested in both 3.9 and 3.10

CPU: Standard single-core is sufficient for reproducing all tables and figures. However, GPU is recommended to accelerate and is strongly recommended in the scripts that extract and process audio features.

GPU (CUDA): Optional. The installed `torch` build includes CUDA (cu124) but the scripts automatically run on CPU if no GPU is available.  

Memory: ~8–16 GB  

Approximate runtime: ~2-4 h  

Environment: all dependencies specified in `requirements.txt`



## License

All materials in this replication package are openly available under permissive licences:

- **Code:** Released under the [MIT License](code/LICENSE).  
  This permits reuse, modification, and redistribution of the analysis scripts with attribution and warranty disclaimer.

- **Data and Documentation:** Released under the [Creative Commons Attribution 4.0 International (CC BY 4.0) License](data/LICENSE).  
  This allows sharing and adaptation of the derived datasets and accompanying materials, provided that appropriate credit is given.


