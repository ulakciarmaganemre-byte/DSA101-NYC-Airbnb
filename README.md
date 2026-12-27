# Room Type or Location? Explaining Nightly Airbnb Prices in New York City

DSA101 Final Project, **Team Project 1.0**, Gebze Technical University (Data Science and Analytics)

Armağan Emre Ulakçı (250221021003) · Arda Ateş (250221021004) · Osman Said Oy (250221021029)

**Question.** Which explains more of the nightly price of a New York City Airbnb listing: the **borough** or the **room type**?
Our hypothesis (H1) was the borough. **The data does not support H1.**

| Result | Value |
|---|---|
| Share of variance of log price explained by room type | **0.41** |
| Share explained by borough | **0.14** |
| Difference (95% bootstrap interval) | 0.27 [0.26, 0.28] |
| Entire home vs. private room (borough held fixed) | +116% |
| Manhattan vs. Bronx (room type held fixed) | +69% |
| Best test R² (random forest / k-NN) | 0.57, typical error $26 (baseline $45) |

The paper is [`paper/Project 1.0_Final_Paper.pdf`](paper/Project%201.0_Final_Paper.pdf).

## How to reproduce

```bash
git clone https://github.com/ulakciarmaganemre-byte/dsa101-nyc-airbnb.git
cd dsa101-nyc-airbnb
pip install -r requirements.txt
python src/analysis.py          # about 1.5 minutes on a laptop
```

This one command rebuilds **every number, table and figure in the paper**:

| Output | What it is |
|---|---|
| `results/results.json` | every number in the paper |
| `results/*.csv` | the tables (descriptive, robustness, regression, models, importance) |
| `figures/*.pdf`, `figures/*.png` | Figures 1–5 |
| `paper/numbers.tex`, `paper/table_*.tex` | the numbers and tables the paper reads, so nothing is typed by hand |

To rebuild the PDF after running the script (needs a LaTeX installation):

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

All randomness uses seed 42 (train/test split, permutation test, bootstrap, random forest, importance shuffles).
The paper was produced with Python 3.13, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1 and matplotlib 3.11.2.
With other library versions the random forest and k-NN scores can differ in the third decimal place.

## Repository layout

```
data/AB_NYC_2019.csv        raw data (48,895 listings, 16 columns)
src/analysis.py             the whole analysis: cleaning, tests, models, figures, LaTeX numbers
results/                    generated numbers and tables
figures/                    generated figures
paper/main.tex              IEEE two-column conference paper (IEEEtran)
paper/refs.bib              references
notebooks/NYC_Airbnb_Final.ipynb   the Colab notebook we used in the presentations (same analysis, step by step)
```

## Method in short

1. **Cleaning:** drop 11 listings with price $0 and 239 above $1,000 (≈ 99.5th percentile) → 48,645 listings; fill missing `reviews_per_month` with 0; model `log(price)`.
2. **R² of one factor** = between-group sum of squares / total sum of squares, for room type and for borough.
3. **Permutation test** (1,000 label shuffles) and **bootstrap** (1,000 resamples) of the R² difference; within-group check; robustness to five cleaning rules.
4. **Regression** of log price on room type + borough for percentage effects.
5. **Prediction** on a 20% test set: baseline, four linear models, k-NN (k by 5-fold CV), random forest.
6. **Explainable AI:** grouped permutation importance and drop-column importance for the random forest.

## Data and licence

Kaggle, *New York City Airbnb Open Data* by dgomonov (CC0: Public Domain), originally collected by [Inside Airbnb](http://insideairbnb.com/).
The CSV is included so the repository runs offline; if it is missing, the script downloads a public copy.

## Who did what

- **Armağan Emre Ulakçı:** data cleaning, data checks, linear regression
- **Arda Ateş:** Figure of median prices, R² tests, robustness checks, k-NN
- **Osman Said Oy:** random forest, permutation and drop-column importance

## AI use

We used Claude (Anthropic) to draft most of the analysis code and a first version of the paper.
The team ran the code, checked every number against its output and is responsible for the content. Details are in our AI log.
