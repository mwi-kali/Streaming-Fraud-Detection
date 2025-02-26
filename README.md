# Streaming Fraud Detection

Each day a fraud team can review only a fixed number of transfers and cash outs. These notebooks work out which transactions should fill those reviews, scoring each one in time order from what had happened before it arrived, and measure what the reviews catch, what the reviewing costs and which honest customers it disturbs. The data is PaySim, a mobile money simulator, so every figure below describes simulated transactions.

![Python](https://img.shields.io/badge/python-3.13-blue)

## The question

A team with 20 reviews a day in the sample, about 250 at full volume, has to choose which money out transactions to check. The work asks what a scorer can know at the moment a transaction arrives, which approach fills the daily queue with the most fraud and how sure that answer is, how many reviews it takes to catch half the fraud, where an alert line should sit and what a review is worth in shillings, and whether the answer holds later in the month, against fraudsters who change behaviour and with a feature state that runs late. A later round asks whether the scikit-learn and Polars releases up to January 2025 change any of those answers.

## The data

PaySim simulates mobile money from one month of logs of an African operator. No row is a real person or payment. `data/` holds a sample of 337,161 transactions in seven compressed parts, every transaction into or out of 8% of the receiving wallets chosen at random, which keeps each sampled wallet's full history and the simulator's fraud rate. 631 transactions are fraud, all transfers or cash outs, and among the 222,170 money out transactions the fraud rate is 0.00284. [DATA_SOURCES.md](DATA_SOURCES.md) has the licence (CC BY-SA 4.0), the sampling code, the checksums, the columns and the limits of a simulator.

## The story, in order

### Where the fraud is

Fraud runs around the clock while the simulated customers sleep. 28.4% of frauds fall between 00:00 and 06:59 against 0.4% of honest money out. Frauds above 1,000,000 are 30.9% of the frauds and carry 84.1% of the stolen value. 98.3% of frauds move the sender's whole balance and no honest payment does, so the balance columns give the label away and stay out of every model. On the test days 11 to 16 between 16 and 30 frauds arrive each day, so even a perfect queue of 20 a day could hold at most 87.2% of the test fraud.

### What a scorer can know

Eleven point in time features describe the transaction and the receiving wallet's history up to that moment, and removing every later row changes no feature value. The receiver's silence is the strongest single signal (ROC AUC 0.822), and 63.4% of frauds go to a wallet never paid before against 13.9% of honest money out. A naive receiver fraud rate computed over the whole file lifts the test PR AUC from 0.426 to 0.917 in an offline report and falls to 0.009 when fed what a live scorer would know.

### An honest split

Models train on days 0 to 6, settings are chosen on days 7 and 8, days 9 and 10 wait for labels that arrive 48 hours late, and days 11 to 16 are the test. The single balance flag "the amount empties the wallet" would have lifted the PR AUC to 0.992. A random split did not flatter the model on this sample (mean 0.390 against 0.426), and only 12 of the 133 test frauds go to a wallet seen in training.

### Which approach fills the queue

All approaches are trained on days 0 to 6 and tested on days 11 to 16, with 20 reviews a day.

| Approach | PR AUC | ROC AUC | Precision at 20 a day (95% interval) | Frauds caught of 133 | Share of stolen value caught |
|---|---|---|---|---|---|
| PaySim's own flag (incumbent) | n/a | n/a | never fires on the test days | 0 | 0 |
| Rulebook of five red flags | 0.085 | 0.864 | 0.133 (0.075 to 0.200) | 16 | 0.242 |
| Logistic regression | 0.272 | 0.909 | 0.358 (0.250 to 0.450) | 43 | 0.465 |
| Gradient boosting | 0.426 | 0.943 | 0.442 (0.350 to 0.575) | 53 | 0.664 |

The intervals come from 1,000 Poisson bootstrap resamples of the test rows. On the same resamples boosting beats logistic regression on precision by 0.108 (0.017 to 0.192), in 98.7% of the resamples. Boosting holds half of the test fraud with 43 reviews a day, about 538 at full volume, while logistic regression needs 199. On day 13, a typical test day, boosting's top four transactions are all fraud and its 20 reviews find 8 of the day's 20 frauds.

### Where the line sits and what a review is worth

The raw score expects 289.1 frauds on the test days where 133 happened, and isotonic recalibration only brings that to 203.8, so the score ranks well and cannot be read as a probability. An alert line fixed on days 7 and 8 lets through between 19 and 81 alerts a test day, and a first come queue of 20 then catches 45 frauds against 53 for the end of day top 20. With illustrative costs of KES 150 a review and KES 300 of friction per honest customer held, and half of each caught fraud recovered, 20 reviews a day net about KES 11.5 million a day at sample scale, and a review breaks even at a precision of 0.00058. Freezing the receiving wallet disturbs three to four and a half times as many honest accounts as holding the payment.

### Over time, under attack and with delay

The model trained on days 0 to 6 keeps a mean daily ROC AUC of 0.905 on days 17 to 29 against 0.929 on days 7 to 16, while the PSI of its score reaches 3.391, so a drift alarm would have fired on a model that still ranks well. When fraud amounts are redrawn from honest payments, the PR AUC falls from 0.426 to 0.195 and the queue catches 30 frauds instead of 53, and only the two amount features lose separation. A feature state one hour behind costs about 0.01 of PR AUC and no fraud in the queue.

### One transaction at a time

A transfer of 1,800,000 to a new wallet scores 0.814 at 02:00 and would be 4th in the day's queue. The same transfer at 11:00 scores 0.026 and ranks 249th, so the hour carries much of the model's judgement.

### What the 2025 tools change

Rerun on Python 3.13.1 with scikit-learn 1.6.1, NumPy 2.2.2 and pandas 2.2.3, every earlier notebook prints the same numbers as before. Recalibrating the frozen model through `FrozenEstimator` repeats the isotonic result of 203.8 expected frauds, and a sigmoid map brings the sum to 189.8 with the ranking unchanged, still 1.43 times the frauds that arrived (1.25 to 1.65). `TunedThresholdClassifierCV`, asked for the highest recall within 20 alerts a day, lands on the hand set line of 0.1065. A line reset each morning from the previous day's scores catches 47 frauds against 46 for the tuned fixed line, a difference of 1 (minus 6 to 10), and both trail the 53 of the end of day ranking. The transaction type as a native category changes no score, while the hour as 24 categories loses 7 frauds (minus 13 to minus 1). Polars computes the same features to within 6.5e-11 and the same queue, in 0.408 seconds against 0.474 for the NumPy code in the median of 5 runs.

## The notebooks

Read the notebooks in this order. The point in time features notebook writes `data/processed/paysim_features.csv.gz`, which five later notebooks read, so `make notebooks` runs it first. The other notebooks rebuild everything else from the committed sample.

| Notebook | Question it answers | Run time |
|---|---|---|
| [Exploratory Data Analysis](notebooks/Streaming_Fraud_Detection_Exploratory_Data_Analysis_%28EDA%29.ipynb) | Where, when and how large is the fraud, what does an account takeover look like, and how does the daily fraud compare with 20 reviews? | under half a minute |
| [Point in Time Features](notebooks/Streaming_Fraud_Detection_Point_in_Time_Features.ipynb) | What can a scorer know at the moment of a transaction, and what does a feature that peeks ahead do? | under a minute |
| [Time Ordered Split and Leakage Checks](notebooks/Streaming_Fraud_Detection_Time_Ordered_Split_and_Leakage_Checks.ipynb) | How should the month be split around a 48 hour label delay, and which raw columns leak? | under a minute |
| [Model Comparison](notebooks/Streaming_Fraud_Detection_Model_Comparison.ipynb) | Which approach fills 20 reviews a day with the most fraud, how sure is that, and how many reviews catch half the fraud? | under two minutes |
| [Threshold Economics and Calibration](notebooks/Streaming_Fraud_Detection_Threshold_Economics_and_Calibration.ipynb) | Can the score be read as a probability, where should the alert line sit, what is a review worth and whom does each policy disturb? | under half a minute |
| [Drift, Decay and Delay](notebooks/Streaming_Fraud_Detection_Drift_Decay_and_Delay.ipynb) | Does the model decay later in the month, what does a drift alarm mean, what if fraudsters change the amounts moved, and what does a late feature state cost? | under a minute |
| [Scoring the Example Transactions](notebooks/Streaming_Fraud_Detection_Scoring_the_Example_Transactions.ipynb) | What does the model say about five example transactions, and how do the hour, the amount and the receiver's history move one score? | under half a minute |
| [What the 2025 Tools Change](notebooks/Streaming_Fraud_Detection_What_the_2025_Tools_Change.ipynb) | Do a recalibrated frozen model, a tuned alert line, native categorical inputs and Polars features change the queue of 20 reviews a day? | under two minutes |

The whole set takes about six minutes, on one thread apart from the Polars timing.

## Quickstart

```bash
make setup       # uv sync --locked with Python 3.13.1
make notebooks   # rerun all notebooks in place, the features notebook first
make check       # ruff, then execute every notebook without saving
```

`uv.lock` pins every package as resolved on January 31, 2025, the `exclude-newer` date in `pyproject.toml`, and `uv lock` regenerates it. The project does not list JupyterLab, so `uv run --with jupyterlab jupyter lab` opens the notebooks without adding it. `make help` lists every target.

## Project structure

```text
Streaming-Fraud-Detection/
├── data/
│   ├── paysim_sample_part_1.csv.gz   the PaySim sample in seven parts, 337,161 rows
│   ├── ...
│   ├── paysim_sample_part_7.csv.gz
│   └── processed/                    written by the features notebook, ignored by git
├── notebooks/
│   ├── Streaming_Fraud_Detection_Exploratory_Data_Analysis_(EDA).ipynb
│   ├── Streaming_Fraud_Detection_Point_in_Time_Features.ipynb
│   ├── Streaming_Fraud_Detection_Time_Ordered_Split_and_Leakage_Checks.ipynb
│   ├── Streaming_Fraud_Detection_Model_Comparison.ipynb
│   ├── Streaming_Fraud_Detection_Threshold_Economics_and_Calibration.ipynb
│   ├── Streaming_Fraud_Detection_Drift_Decay_and_Delay.ipynb
│   ├── Streaming_Fraud_Detection_Scoring_the_Example_Transactions.ipynb
│   └── Streaming_Fraud_Detection_What_the_2025_Tools_Change.ipynb
├── .gitattributes
├── .gitignore
├── .pre-commit-config.yaml
├── DATA_SOURCES.md
├── Makefile
├── README.md
├── pyproject.toml
└── uv.lock
```

## Tech stack

| Part | Choice |
|---|---|
| Language | Python 3.13 |
| Environment | uv, with packages pinned in `uv.lock` |
| Data | pandas, NumPy, Polars |
| Models and metrics | scikit-learn (logistic regression, histogram gradient boosting, isotonic and sigmoid calibration of a frozen model, a tuned decision threshold), threadpoolctl |
| Plots | seaborn on matplotlib |
| Notebook execution | Jupyter through nbclient and ipykernel |
| Lint and format | ruff, pre-commit |

## What to do with this

Rank the day's transfers and cash outs with gradient boosting on point in time features and review from the top. On the test days 20 reviews a day found 53 of 133 frauds and 66.4% of the stolen value, against 16 frauds for a rulebook.

Spend the first reviews carefully, since the top of the queue carries most of the value. The first 10 of each day found 48 frauds in 60 reviews. Reaching half of the fraud needed 43 reviews a day in the sample, about 538 at full volume, and every review paid for itself on the illustrative costs, so the size of the team should set the budget.

Hold the payment before freezing the receiving wallet. A freeze disturbed three to four and a half times as many honest accounts at the same precision.

Use the alert line to hold payments, and rank the held payments before any review, at the end of the day or in batches. A line fixed on two days let through between 19 and 81 alerts a day, and its first come queue lost 8 of 53 frauds against the end of day ranking. A tuned line and a line reset each morning from the previous day's scores did no better, with 46 and 47 frauds.

Plan the rota on the observed fraud counts of recent days. Even the best recalibration tested, a sigmoid map fitted on two days, expected 1.43 times the frauds that arrived.

Watch the queue's precision and the daily fraud count once labels arrive, before acting on a drift alarm. The score's PSI passed 0.25 on every test day while its ranking held.

Expect fraudsters to learn the amounts. Copying honest amounts cut the queue's catch from 53 to 30, while the receiver's history and silence kept the full signal, so features about the receiving wallet deserve the most investment.

These numbers have limits. PaySim is simulated and covers one fraud scheme, and its honest customers almost never pay at night, which makes the hour far stronger here than on a real network. The test holds 133 frauds over six days, so intervals are wide and small effects, such as an hour of feature delay, cannot be told from noise. The shilling figures rest on assumed costs and on reading simulator units as shillings. Before any use, an operator would need to refit and revalidate on its own labelled history, report results with and without the hour, and measure the alert line and the costs on its own days.
