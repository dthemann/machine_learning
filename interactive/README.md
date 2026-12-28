# Interactive Machine Learning Course

A browser course in twenty-three units that complements the notebooks in the root of this repository.
The notebooks derive every method and implement it from scratch. This course shows the same ideas
as live charts: you move a slider and watch a decision boundary, a loss curve or a metric react.
Every chart runs on real data, and every code snippet is shown with the output of a real run.

The course is written so that it can be followed without a background in mathematics. Every unit opens with the idea in
everyday terms, every section starts with a paragraph in plain words, and every formula sits in a card that says it aloud,
explains each symbol and calculates it once with numbers. The exact, technical text follows in each case, so nothing is left out
for readers who know the subject.

| | |
|---|---|
| **23 units in 6 parts** | about 20 h 15 min of work, planned for five weeks at under 6 hours a week |
| **129 formula cards** | each formula typeset, read aloud in a sentence, explained symbol by symbol and worked through with numbers |
| **280 glossary terms** | one or two plain sentences each; words with a dotted underline in the text open them on the spot |
| **53 labs** | interactive experiments that run in the browser, without Python; 37 further charts and diagrams |
| **125 code cells** | scikit-learn, LightGBM, XGBoost, SHAP, Optuna, statsmodels and PyTorch, each with the output of a real run |
| **23 notebooks** | the code of every unit, executed, in `notebooks/` |
| **93 quiz questions** | four per unit (five in unit 16), each with an explanation |
| **14 data sets** | open benchmarks from health, life sciences, business and time series, and one simulated set for fairness |

## Open the course

The course is a folder of static files. A browser will not load it from `file://`, so start a small local web server:

```bash
python -m http.server --directory interactive/site 8000
```

Then open <http://localhost:8000>. No installation is needed for the course itself. All data and scripts are local, so it works
offline; the only outside request is for three web fonts from Google Fonts, and without a connection the page uses system fonts.
Progress and quiz answers are kept in the browser's local storage.

## The units

| # | Unit | Minutes | Data | Notebooks of this repository on the same topic |
|---|---|---|---|---|
| | **Part I · Foundations** | | | |
| 1 | The learning problem and the workflow | 40 | Palmer penguins | 00, 05 |
| 2 | Preparing data without leaking | 55 | California housing, bank marketing | 04, 05 |
| 3 | Linear regression and regression metrics | 55 | Diabetes progression | 06 |
| 4 | Regularisation and bias–variance | 50 | Bike sharing, diabetes | 05, 06 |
| 5 | Logistic regression and classification metrics | 60 | Breast-cancer diagnostics | 07 |
| 6 | Validation: how sure is the score? | 45 | ESOL solubility, bank marketing | 05, 12 |
| | **Part II · Model families** | | | |
| 7 | k-nearest neighbours | 45 | Palmer penguins | 08 |
| 8 | Naive Bayes and discriminant analysis | 45 | Palmer penguins, SMS spam | 08, 14 |
| 9 | Support vector machines | 50 | Breast-cancer diagnostics | 11 |
| 10 | Decision trees | 50 | Palmer penguins, telco churn | 09 |
| 11 | Random forests | 50 | Palmer penguins, ESOL solubility | 10 |
| 12 | Gradient boosting | 60 | Bike sharing, California housing | 10 |
| | **Part III · Tuning and trust** | | | |
| 13 | Hyperparameter tuning strategies | 55 | California housing | 12 |
| 14 | Imbalance, thresholds and calibration | 60 | Bank marketing | 07, 12 |
| 15 | Interpreting models | 50 | California housing, telco churn | 17 |
| | **Part IV · Structure and time** | | | |
| 16 | Clustering and anomaly detection | 65 | Palmer penguins, California housing, breast cancer | 13 |
| 17 | Dimensionality reduction | 50 | Handwritten digits, breast cancer | 14 |
| 18 | Time-series forecasting | 55 | Bike sharing, airline passengers | 16 |
| | **Part V · Neural networks** | | | |
| 19 | Neural networks: training and tuning | 60 | Handwritten digits, bike sharing | not covered by the notebooks |
| 20 | Fine-tuning and judging generated output | 60 | SMS spam, rated sentence pairs | 15 (text features only) |
| | **Part VI · In practice** | | | |
| 21 | Models in production | 60 | Bank marketing, in date order | 18 |
| 22 | Fairness | 50 | Loan applications (simulated) | 19 |
| 23 | Capstone: a churn campaign from question to monitoring plan | 45 | Telco churn | 20 |

Each unit has the same parts: the idea in everyday terms with the key words of the unit, the explanation with a
plain-words paragraph at the start of every section, formula cards, two to four labs, the tuning choices of the method in one
table, code cells with real output, ways to apply the method at work, a four-question quiz and further reading.

Two pages belong to all units. **How to read the formulas** (`#notation`) explains letters, Greek letters, the sum sign,
logarithms, probabilities and slopes, and lists every formula card of the course. The **glossary** (`#glossary`) holds all terms
with a search field. The minutes assume that you read the formula cards and work the labs.

## What is in this folder

```
interactive/
├── site/            the course: index.html, app.js (page framework), ml.js (models that run in the browser),
│   │                explain.js (formula cards, word hints, glossary and notation pages), glossary.js (the terms)
│   ├── units/       one HTML text and one script per unit
│   ├── pages/       the page “How to read the formulas”
│   ├── code/        the code cells of every unit with their stored output
│   ├── data/        the data behind the charts, precomputed from the real data sets; formulas.json lists the formula cards
│   └── vendor/      KaTeX, the library that typesets the formulas
├── notebooks/       one executed Jupyter notebook per unit, requirements.txt, and data/ with the data sets
├── src/             the code cells of every unit as plain Python files (the single source for page and notebook)
├── pre/             scripts that compute what the charts show and write site/data/
├── tools/           build scripts: run the cells, build the notebooks, prepare the data
└── test/            checks of ml.js against scikit-learn, of every worked example, and headless-browser checks of every unit
```

## Run the notebooks

```bash
cd interactive/notebooks
pip install -r requirements.txt
jupyter lab
```

Python 3.11 or newer. All data are read from `notebooks/data`; nothing is downloaded at run time, with one exception
described under “Data”. See [`notebooks/README.md`](notebooks/README.md) for the list of notebooks and the library versions
behind the stored output. The notebooks use newer library versions than `environment.yml` in the repository root
(scikit-learn 1.9, pandas 3, PyTorch), so a separate environment is the safe choice.

## Data

The course bundles cleaned copies of open data sets so that it runs offline. The cleaning steps are in `tools/prep_data.py`.

| File in `notebooks/data` | Content | Source | Terms stated by the source |
|---|---|---|---|
| `penguins.csv` | 344 penguins of three species | Gorman, Williams and Fraser (2014), palmerpenguins package | CC0 1.0 |
| `housing.csv` | 20,640 California census block groups, 1990 | Pace and Barry (1997), StatLib; variant with `ocean_proximity` | U.S. census data, no licence statement |
| `telco_churn.csv` | 7,043 telecom customers | IBM sample data, repository `IBM/telco-customer-churn-on-icp4d` | Apache 2.0 |
| `esol.csv` | 1,128 molecules with measured water solubility | Delaney (2004), as distributed by MoleculeNet | published with the paper, no licence statement |
| `bike_day.csv` | 731 days of bike rentals, Washington DC | Fanaee-T and Gama (2013), UCI, doi:10.24432/C5W894 | CC BY 4.0 |
| `bank_marketing.csv` | 45,211 phone contacts of a bank campaign | Moro, Cortez and Rita (2014), UCI, doi:10.24432/C5K306 | CC BY 4.0 |
| `loan_applications.csv` | 6,000 simulated loan applications in two groups, with past decisions and repayment | copy of `data/loan_applications.csv`, written by `data/make_datasets.py` of this repository | simulated, no real persons |
| `sms_spam.csv` | 5,574 text messages, spam or not | Almeida and Gómez Hidalgo (2011), UCI, doi:10.24432/C5CC84 | CC BY 4.0 |
| `airline_passengers.csv` | 144 months of airline passengers, 1949 to 1960 | Box and Jenkins (1976), series G | classic textbook series, no licence statement |
| `glove50_sms.npz`, `glove50_sts.npz` | pretrained 50-dimensional word vectors for the words of the two text data sets | Pennington, Socher and Manning (2014), GloVe | Public Domain Dedication and License 1.0 |

Three more data sets are loaded from scikit-learn: diabetes progression (Efron and others, 2004), breast-cancer diagnostics
(Street, Wolberg and Mangasarian, 1993) and handwritten digits (Alpaydin and Kaynak, 1998). The files in `site/data`
hold numbers computed from all of these data sets.

**Sentence pairs of unit 20.** The last part of unit 20 compares text metrics with ratings by people on the STS Benchmark
(Cer and others, 2017). Its ratings are published under CC BY-SA 4.0. Its sentences come from several corpora, and the text of
each corpus has terms of its own. This repository therefore stores the 1,379 test ratings and the metric values computed from
the sentences (`site/data/u20.json`), and seven short pairs that unit 20 quotes as examples, but not the sentence texts.
To get them, run once:

```bash
python interactive/tools/fetch_sts.py
```

The script downloads the English files from the [stsb_multi_mt](https://github.com/PhilipMay/stsb-multi-mt) repository and
writes `notebooks/data/sts.csv` and `site/data/u20_sts.json`. Both are listed in `.gitignore`. Without them the course works;
the last code cell of notebook 20 cannot be re-run, and the dots of the last lab of unit 20 show their numbers without the two sentences.

Check the terms of the original sources before you pass the data on.

## How it is built

The pages do not depend on a framework or on a network connection. `site/app.js` provides the page shell, the chart
functions and the lab controls. `site/ml.js` contains small implementations of the models (linear and logistic regression,
k-NN, trees, forests, boosting, SVM, k-means, DBSCAN, a small neural network, text metrics) so that the labs can refit a model
while you move a slider.

One Python file per unit in `src/` holds the code cells. Three scripts turn them into everything else:

```bash
cd interactive
python tools/run_cells.py 07        # execute the cells of unit 7, store code and output in site/code/u07.json
python pre/u07.py                   # compute the numbers behind the charts of unit 7, write site/data/u07.json
python tools/build_nb.py 07         # build and execute the notebook of unit 7, compare its output with the page
python tools/build_nb.py --check    # compare all stored notebooks with the page without running them
```

`pre/*.py` import `pre/util.py`, so run them with `pre/` as the working directory or on the Python path
(`cd pre && python u07.py`). Units 18 to 20 execute their page cells inside the precompute script, so the charts and
the printed output cannot drift apart.

### Formula cards, word hints and the glossary

Formulas are written as TeX in the unit texts and typeset in the browser by KaTeX, which is stored in `site/vendor/katex`
(fonts included, so no network is needed). A formula card is plain HTML:

```html
<div class="fx">
 <h4>Mean absolute error</h4>
 <div class="eq">\mathrm{MAE} = \T{avg}{\frac{1}{n} \sum_{i=1}^{n}} \T{err}{|y_i - \hat y_i|}</div>
 <p class="say"><b>Read it as:</b> “the average size of the errors”.</p>
 <dl>
  <dt data-t="err">|y_i - \hat y_i|</dt><dd><b>The size of one error.</b> …</dd>
  <dt data-t="avg">\frac{1}{n} \sum_{i=1}^{n}</dt><dd><b>The average over all rows.</b> …</dd>
 </dl>
 <div class="ex"><p><b>With numbers.</b> …</p></div>
</div>
```

`\T{key}{…}` marks a part of the formula, and the row with the same `data-t` explains it; `site/explain.js` gives both the
same colour and links them on hover. Inline maths is written as `\( … \)`. A paragraph with `class="plain"` is shown as
“In plain words”. Terms are defined once in `site/glossary.js`; the same file feeds the glossary page and the dotted word
hints in the text. After changing formula cards, refresh the list on the notation page:

```bash
python tools/formula_index.py       # writes site/data/formulas.json
```

To update KaTeX: `npm pack katex`, unpack the archive, then `python tools/vendor_katex.py <unpacked folder>`.

The page looks for KaTeX in `site/vendor/katex` first, so this copy makes no outside request for it. If the folder is left out,
as in a hosted copy of the course, the same KaTeX version is loaded from the jsDelivr CDN. With neither, the course still works
and shows the formulas as TeX source with a notice.

## Checks

```bash
node test/test_ml.js                              # ml.js against reference values from scikit-learn (test/ref.py writes them)
python test/examples.py                           # recalculates the worked example of every formula card
node test/explain_check.js 07 notation glossary   # headless Chrome: formulas typeset, every part explained, fits a phone screen
node test/montage.js 07 test/out/u07.png          # loads unit 7 in headless Chrome, reports console errors, saves a contact sheet
```

`test/examples.py` needs NumPy, SciPy and scikit-learn. `explain_check.js` without arguments checks all units and both pages.

The browser checks need Node with Playwright. Set `CHROME` to the path of a Chrome or Chromium binary to use an installed browser.

## Third-party notices

The course text, the scripts and the page framework were written for this repository. The data sets remain under the
terms of their sources listed above. Unit 20 quotes seven short sentence pairs from the STS Benchmark as examples.
`site/vendor/katex` contains KaTeX 0.19.1 (MIT licence, text in `site/vendor/katex/LICENSE.txt`); its style sheet embeds
the fonts that ship with the KaTeX package.
