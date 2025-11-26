# -*- coding: utf-8 -*-
"""
Agreement/alignment evaluation for crowdworker labels.

Created: 2023-06-20
Last edited: 2025-11-03
Author: Rafael Mestre (University of Southampton)

Description
-----------
Checks inter-annotator agreement for synchronisation/alignment judgements
and generates the plots used in Figure 1 of the paper.

Inputs
------
../materials/In-house audio alignment evaluation/evaluation.csv

Outputs
-------
../results/figures/alignment/average_alignment_rating.(png|svg)
../results/figures/alignment/number_words_per_rating.(png|svg)
"""


from pathlib import Path
import pandas as pd
import krippendorff
import numpy as np
import seaborn as sns
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib

sns.set_context("talk")


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
MATERIALS_ROOT = ROOT / "data" / "In-house audio alignment evaluation"
RESULTS_ROOT = ROOT / "results" / "figures"
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
df = pd.read_csv(MATERIALS_ROOT / "evaluation.csv")

# Remove gold questions (purposefully selected)
df = df[df["_golden"] == False]

# Pivot: rows=task, cols=worker, values=rating
df_pivot = df.pivot_table(
    index="_unit_id",
    columns="_worker_id",
    values="rate_the_synchronisation_of_the_audio_and_text",
)



# ---------------------------------------------------------------------
# Agreement metrics
# ---------------------------------------------------------------------
alpha = krippendorff.alpha(
    reliability_data=df_pivot.values,
    level_of_measurement="interval",
)
print("Krippendorff's alpha is: ", alpha)

# Percentage agreement against per-item mode
modes = df_pivot.mode(axis=1)[0]
for worker in df_pivot.columns:
    worker_agreements = df_pivot[worker] == modes
    percentage_agreement = worker_agreements.mean() * 100
    print(f"Percentage agreement for worker {worker}: {percentage_agreement:.2f}%")

def calculate_percentage_agreement(df_):
    total_pairs = 0
    agreed_pairs = 0
    for task in df_["_unit_id"].unique():
        ratings = df_[df_["_unit_id"] == task][
            "rate_the_synchronisation_of_the_audio_and_text"
        ].values
        for i in range(len(ratings)):
            for j in range(i + 1, len(ratings)):
                total_pairs += 1
                if ratings[i] == ratings[j]:
                    agreed_pairs += 1
    return (agreed_pairs / total_pairs) * 100

percentage_agreement = calculate_percentage_agreement(df)
print(f"Overall percentage agreement: {percentage_agreement:.2f}%")



# Distance-based agreement on 1–5 scale (max distance = 4)
def calculate_distance_based_agreement(df_):
    total_distance = 0
    max_possible_distance = 0
    for task in df_["_unit_id"].unique():
        ratings = df_[df_["_unit_id"] == task][
            "rate_the_synchronisation_of_the_audio_and_text"
        ].values
        for i in range(len(ratings)):
            for j in range(i + 1, len(ratings)):
                total_distance += abs(ratings[i] - ratings[j])
                max_possible_distance += 4  # max |1-5| = 4
    return (1 - (total_distance / max_possible_distance)) * 100

distance_based_agreement = calculate_distance_based_agreement(df)
print(f"Overall distance-based agreement: {distance_based_agreement:.2f}%")




# ---------------------------------------------------------------------
# Visualisation 1: distribution of average alignment (hist + KDE)
# ---------------------------------------------------------------------
df["_unit_id"] = df["_unit_id"].astype(str)
average_annotation = df.groupby("_unit_id")[
    "rate_the_synchronisation_of_the_audio_and_text"
].mean()

bin_width = 0.5
bins = np.arange(1 - bin_width / 2, 6 + bin_width / 2, bin_width)

fig, ax1 = plt.subplots(figsize=(9, 6))
color_hist = "skyblue"
color_density = "darkblue"

sns.histplot(
    average_annotation,
    bins=bins,
    kde=False,
    color=color_hist,
    ax=ax1,
    edgecolor="gray",
)

ax2 = ax1.twinx()
x = np.linspace(1, 5, 100)
kde = stats.gaussian_kde(average_annotation)
y = kde(x)
ax2.plot(x, y, color=color_density, label="Probability density")

ax1.set_xlabel("Average alignment rating", fontsize=18)
ax1.set_ylabel("Count", fontsize=18)
ax2.set_ylabel("Probability density", fontsize=18)
plt.legend(frameon=False)
plt.tight_layout()
plt.show()

fig.savefig(RESULTS_ROOT / "figure1_average_alignment_rating.png", dpi=300)
fig.savefig(RESULTS_ROOT / "figure1_average_alignment_rating.svg", dpi=300)


# ---------------------------------------------------------------------
# Visualisation 2: sentence length vs rating (bar + SEM)
# ---------------------------------------------------------------------
df["text_length_chars"] = df["text"].apply(lambda x: len(str(x)))
df["text_length_words"] = df["text"].apply(lambda x: len(str(x).split()))

grouped_data_words = df.groupby(
    "rate_the_synchronisation_of_the_audio_and_text"
)["text_length_words"].agg(["mean", "sem"])
grouped_data_words_reset_index = grouped_data_words.reset_index()

fig = plt.figure(figsize=(9, 6))
matplotlib.rcParams.update({"errorbar.capsize": 4})

barplot = sns.barplot(
    x=grouped_data_words_reset_index.columns[0],
    y="mean",
    data=grouped_data_words_reset_index,
    yerr=grouped_data_words["sem"],
    color="skyblue",
    capsize=1,
    errcolor="gray",
    errwidth=1,
)

for bar in barplot.patches:
    bar.set_edgecolor("gray")

for i, bar in enumerate(barplot.patches):
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + grouped_data_words["sem"].iloc[i] + 0.2,
        round(grouped_data_words_reset_index["mean"][i], 2),
        ha="center",
        va="bottom",
    )

plt.xlabel("Alignment rating", fontsize=18)
plt.ylabel("Mean sentence length (# of words)", fontsize=18)
sns.despine()
plt.tight_layout()
plt.show()

fig.savefig(RESULTS_ROOT / "figure1_number_words_per_rating.png", dpi=300)
fig.savefig(RESULTS_ROOT / "figure1_number_words_per_rating.svg", dpi=300)














