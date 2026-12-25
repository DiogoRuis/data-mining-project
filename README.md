# Information Operations – Data Mining Project (A.Y. 2026/2027)

Data-mining analysis of a dataset of social-media posts published by accounts involved in **state-backed information
operations (IO)** and by **control accounts** discussing related topics in the same periods. The goal is to understand
how coordinated accounts differ from control accounts and how these differences can be captured by account-level
features, clustering, daily time series and topic modelling.

This is the **final version** of the project (branch `v3-final`): one notebook per task, using **only techniques,
algorithms, metrics and visualisations that appear in the course slides** (the only exceptions are the parts required by
the assignment that the slides do not cover, i.e. multi-view fusion and BERTopic, which are built from course blocks).
Earlier versions are kept on `main` and `v2`.

| Path | Content |
|---|---|
| `DM_GroupID_TASK1/Task1_Data_Understanding_and_Preparation.ipynb` | Task 1: data semantics, quality, distributions, correlations, user profiling. Creates the files used by the other notebooks |
| `DM_GroupID_TASK1/data/user_profiles.parquet` | account-level profiles written by Task 1 (86,525 accounts × 42 columns, ~13 MB) and read by Tasks 2 and 3 |
| `DM_GroupID_TASK2/Task2_Clustering_Analysis.ipynb` | Task 2: K-means, DBSCAN, hierarchical clustering, Gaussian mixture (optional), with neighbouring parameters and four attribute sets for every algorithm |
| `DM_GroupID_TASK3/Task3_Time_Series_and_Multiview_Analysis.ipynb` | Task 3: daily time series, temporal, tabular and multi-view clustering, BERTopic, on the UAE operation |
| `requirements.txt` | exact versions of the Python packages |
| `README.md` | this file |

> **GroupID.** Before the delivery, replace `GroupID` in the names of the three folders with the number of the group. The
> notebooks find each other's files by the pattern `DM_*_TASK1`, so no code has to be changed.

The report is not part of this repository.

## Dataset

The raw dataset (`data.csv.zip`: 1.3 GB compressed, a 5 GB CSV with ~8.7 M posts, 20 columns, 5 operations:
`ecuador`, `iran_1`, `iran_4`, `russia_1`, `uae`) is **not included** because of GitHub's file-size limits. Put
**`data.csv.zip` in the root of the repository** (or the extracted `data.csv` in `DM_GroupID_TASK1/data/`): the Task 1
notebook extracts it.

All identifiers (`postid`, `accountid`, `in_reply_to_postid`, `in_reply_to_accountid`, `reposted_postid`,
`reposted_accountid`) were anonymised with a hash computed **per country**, so the notebooks always use the composite
key **(ioCountry, id)**.

## Setup

Python 3.12. The installation has **two steps**:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps bertopic==0.17.4
```

* `bertopic` is installed with `--no-deps` because its declared dependencies (UMAP, HDBSCAN, sentence-transformers,
  PyTorch) are not used: Task 3 replaces them with PCA and K-means and runs the embedding model with `onnxruntime`. The
  packages that BERTopic really needs are already in `requirements.txt`.
* **Windows:** put the project in a folder with a short path (at most about 95 characters). Some files
  of Jupyter have very long names, and with a longer path `pip` stops with `OSError: [Errno 2] No such file or directory`
  (limit of 260 characters).

## How to run

Run the three notebooks **in this order** (Tasks 2 and 3 read the files written by Task 1), each with its own folder as
working directory, as Jupyter does by default:

```bash
jupyter nbconvert --to notebook --execute --inplace DM_GroupID_TASK1/Task1_Data_Understanding_and_Preparation.ipynb --ExecutePreprocessor.timeout=-1
jupyter nbconvert --to notebook --execute --inplace DM_GroupID_TASK2/Task2_Clustering_Analysis.ipynb --ExecutePreprocessor.timeout=-1
jupyter nbconvert --to notebook --execute --inplace DM_GroupID_TASK3/Task3_Time_Series_and_Multiview_Analysis.ipynb --ExecutePreprocessor.timeout=-1
```

or open them with `jupyter notebook` and choose *Run All*.

| Notebook | Time | Files written |
|---|---|---|
| Task 1 | ~9 min | `DM_GroupID_TASK1/data/`: `posts_compact`, `posts_clean`, `post_texts` (`.parquet`, caches of ~1.4 GB, not in the repository) and `user_profiles.parquet` |
| Task 2 | ~28 min | – (needs only `user_profiles.parquet`, so it can be run without the raw dataset) |
| Task 3 | ~12 min (+ ~1.5 h the first time) | `DM_GroupID_TASK3/data/`: cache of the text embeddings (~1.5 GB, not in the repository) |

* Approximate times, measured on a laptop with 16 GB of RAM and no GPU (Windows 11). The peak memory was 4.8, 2.4 and
  7.0 GB.
* **First run of Task 3.** The embedding model (`paraphrase-multilingual-MiniLM-L12-v2`, ONNX version, ~480 MB) is
  downloaded once from the Hugging Face hub, and about one million texts are embedded: about 1.5 hours on the CPU. The
  vectors are cached, so the following runs skip this step.
* **Reproducibility.** Every random step uses `RANDOM_STATE = 42`: repeated executions on the same computer give the same
  numbers and figures, except for the elapsed times (on a different processor the rounding may change the topic of a few
  texts). The caches are rebuilt if they are deleted.

## Course material and professors' Q&A

Every section of the notebooks starts with a table of the techniques used and the slide deck and pages where they are
introduced (data understanding, data preparation, similarity, K-means and its variants, hierarchical clustering, DBSCAN,
cluster validity, time series). The slides do not prescribe software: the standard Python stack is used only to implement
those techniques. The answers of the professors' Q&A are cited as **[Q&A Qn]** where they are applied; the
introductions of Tasks 1 and 2 map every answer to its section.

Multi-view clustering and topic modelling are required by the assignment but are not in the slides. They are built from
course blocks: z-score, Euclidean distance, K-means and SSE for early fusion; incidence matrices and group-average
hierarchical clustering for late fusion; PCA and K-means (in place of UMAP and HDBSCAN) inside BERTopic.

## Contents

* **Task 1 – Data Understanding and Preparation**
  * 0 Setup: CSV → Parquet with composite keys and text descriptors.
  * 1.1 Data semantics · 1.2 Data quality (missing values, invalid values, duplicates, partial reply identifiers, timeliness of
    `post_time`, outliers) · 1.3 Distributions · 1.4 Correlations and redundancies.
  * 1.5 User profiling: 33 indicators per account with formula and interpretation, IO vs control comparison, shared biographies.
* **Task 2 – Clustering Analysis** (all the operations together)
  * 2.1 Attributes: 13 behavioural attributes and three subsets (behaviour, account, coordination), log, IQR capping, z-score.
  * 2.2 K-means · 2.3 DBSCAN · 2.4 Hierarchical (MIN, MAX, group average, Ward) · 2.5 Comparison · 2.6 Optional: Gaussian
    mixture with EM.
  * For **every algorithm**: the values around the chosen parameter (which clusters split or merge, and why the final value was
    kept) and the same four attribute sets; 2.7 summarises both analyses.
* **Task 3 – Time Series and Multi-view Analysis** (UAE operation)
  * 3.0 Choice of the operation.
  * 3.1 Daily rhythm of every user (share of the posts of one day in every UTC hour), with the same observation rule for IO and
    control users so that the sampling of the control accounts cannot separate them.
  * 3.2 Clustering of the series (K-means; hierarchical with DTW), of the profiles (K-means, Ward), redundancy of the two views,
    early fusion and late fusion, comparison of the temporal, tabular and combined solutions.
  * 3.3 BERTopic on all the posts and inside the behavioural clusters, relation of the topics with `is_control`.

## Main results (short)

**Task 1**

* `post_time` is the real publication time, but the control accounts are observed in **windows of at most 99 posts per account
  and day, ending at 23:59 UTC** (a single day for 95% of them): volume and time features are therefore excluded from the
  clustering of Task 2.
* IO accounts are younger, less followed, publish texts copied from other accounts of their operation, amplify their own network,
  use more publishing clients and more often share an identical biography (12% vs 2% of the accounts with a biography).

**Task 2**

* The profiles form a continuum and no method reproduces the IO/control label, but K-means, Ward and DBSCAN agree on two behaviours
  in which IO accounts are strongly over-represented: **network amplifiers** and **copy-paste broadcasters**.
* **Neighbouring parameters.** Around the chosen values the division of the ordinary users changes, while these two behaviours
  remain (K-means needs at least 5 clusters to show the amplifiers).
* **Attribute sets.** The attributes matter more than the algorithm: six coordination attributes separate the classes best with
  every algorithm, while followers, following, age and biography alone never isolate the IO accounts. The full set is kept because
  it also describes the ordinary users.

**Task 3** (UAE; 1,164 IO and 5,138 control accounts with a comparable daily series)

* IO accounts publish during the day (maximum at 13–14h UTC, 17–18h in the UAE), control accounts mostly in the evening. The
  rhythm separates the groups only on average: the temporal clusters have 10–22% IO accounts.
* More than a quarter of the IO accounts with at least 8 posts have a series **identical** to that of another account (2.5% of the
  control accounts), often on the same day: a sign of scheduled and synchronised posting.
* The profile clusters separate the classes much better (three clusters with an IO majority hold 96% of the IO accounts). The two
  views are independent of each other; early and late fusion keep both, find the same groups and isolate 84–90% of the IO accounts
  in one or two clusters.
* **Topics.** Five of the 30 topics follow the foreign policy of the UAE (Yemen, Qatar, humanitarian aid, the Pope's visit and
  tolerance): 17% of the IO posts against 5% of the control posts. The others are ordinary subjects (news, prayers, football,
  quotes), but the IO accounts repeat the same texts much more: 54% of their posts have a repeated text, against 17%.
* **Two roles.** Rhythm, profile and texts describe the same two kinds of IO accounts: young accounts that **produce** content in many
  languages and accounts that **amplify** few Arabic texts (six posts per text on average).
