# Milan week-ahead replication

Ferreira et al. predict the hourly aggregate CDR activity of cell 1051 for
168 hours from 55 days of history. We used the authors’ repository revision
`c78e37366721df99a7bf7cac65d0915f5437ae93`. Cell 1051 is row 60 of
matrixTS.csv. The published comparisons appear in Section VI and Table 12.
[Paper](https://doi.org/10.1109/ACCESS.2023.3236261) · [Pinned notebooks and data](https://github.com/Ferreira-O-Gabriel/Network-Traffic-Prediction/tree/c78e37366721df99a7bf7cac65d0915f5437ae93)

| Experiment | MAE | MSE | Published MAE | Published MSE |
|---|---:|---:|---:|---:|
| SARIMA, published order | 2.911 | 12.827 | 2.911 | 12.827 |
| Decomposed SARIMA, notebook boundaries | 2.733 | 11.452 | 2.733 | 11.452 |
| Decomposed SARIMA, first 55 days only | 2.834 | 12.395 | | |
| SARIMA, repository search grid | 2.900 | 12.766 | | |
| Weekly seasonal naive | 3.387 | 20.446 | | |

The two published SARIMA scores match to three decimals. The paper selects
regular SARIMA (2,0,2)(1,1,2) with a 24-hour seasonal period. Its parameters
include order 2, while the repository search tries order values of 0 and 1.
We ran that 64-candidate search separately and it selected
(1,0,1)(0,1,1) with the same seasonal period. The decomposed models fix the
paper’s selected order (2,0,1)(1,0,1). The optimizer reports nonconvergence
for both decomposed fits under the notebook's default fitting budget.
Their forecast scores describe those fitted solutions.

The notebook's classical decomposition smooths across the forecast
boundary and estimates its seasonal profile from the full 62 days.
Recomputing both steps exclusively from the first 55 days increases MAE
by 0.101. All variants are scored on the original source activity.

The neural check uses the notebook architectures, 24-hour windows,
Adam at 0.0001, batch size 32, PyTorch and seed 41. It uses 100 epochs
instead of the notebooks’ 1,000, and checks the supplied configurations
rather than recreating every architecture in Table 12. Initialization,
recurrent implementation and convolution layout also differ by framework.
The neural runs are a partial replication of the experimental procedure.
The script accepts `--epochs 1000` for a longer run.

| Neural model | Notebook-style MAE | Corrected MAE | Notebook-style MSE | Corrected MSE |
|---|---:|---:|---:|---:|
| LSTM | 2.757 | 3.091 | 11.662 | 14.764 |
| GRU | 3.331 | 3.371 | 17.857 | 17.802 |
| Simple RNN | 3.486 | 3.336 | 18.880 | 16.805 |
| 3D CNN, average pooling | 3.151 | 3.269 | 15.037 | 16.192 |

![Observed and predicted hourly activity for cell 1051](milan_week.png)

The neural notebooks split the arrays after constructing the windows.
The first 1,200 training windows consequently include 24 target hours
beyond the nominal training cutoff. The last validation window includes
23 observed hours of the test week. The first recursive forecast
corresponds to index 1343, while the notebook starts scoring at index
1320. The notebook-style outputs retain that alignment for diagnosis.
The corrected variant fits only labels before hour 1200, takes the last
24 observed hours before index 1320 as input, and recursively forecasts
all 168 hours without using future observations. Neither variant uses
validation-based early stopping.

The [replication outputs](../experiments/milan_week/) contain per-hour
forecasts, metrics and the statistical fit diagnostics. Reproduce the
statistics with `python milan_week.py sarima` and
`python milan_week.py decomposed`. Run `python milan_week.py naive` for
the weekly seasonal baseline. Run `python milan_week.py MODEL --epochs 100`
for each of `lstm`, `gru`, `rnn`, and `cnn`, followed by
`python report_milan_week.py` to verify and summarize the forecasts.
All 13 forecast files passed the target and finite-value checks.
The existing 35 Python tests passed.
