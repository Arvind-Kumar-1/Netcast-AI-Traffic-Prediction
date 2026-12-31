Phase 5 examines how the trained models use historical traffic. It combines
XGBoost lag explanations, component removal, and comparisons between traffic
levels. All analyses use the existing 14,577 validation targets. The final
test period was reserved at this stage. See the [final TreeSHAP analysis](final_shap.md)
for the subsequent frozen-model explanations.

The later [VMD audit](validation.md) found insufficient convergence in some
training windows under the legacy 25-sweep transform. The VMD ablations
below describe that implementation and require reevaluation after refitting
with revised convergence settings.

Updated frozen ablations for the revised transform are now available in
the [revised VMD report](revised_vmd.md). The tables here retain the
original checkpoint results.

Removing either Haar detail band worsened the retrained GRU in all five
seeds. This supports retaining both detail bands in the next experiments.
Removing A2 produced a smaller mean increase and one seed improved.

| Removed band | Refitted MAE Mbps | Mean increase in MAE Mbps | Seed SD of increase | Seeds worsened |
|---|---:|---:|---:|---:|
| A2 approximation | 464.23 | 1.84 | 1.77 | 4/5 |
| D2 detail | 470.12 | 7.73 | 0.70 | 5/5 |
| D1 finest detail | 471.08 | 8.69 | 3.00 | 5/5 |

For VMD's frozen networks, removal of the middle mode increased MAE by
14.33 Mbps for GRU and 19.34 Mbps for LSTM. Removing the low mode from
VMD-LSTM decreased MAE by 1.16 Mbps on average. These sensitivity results
do not demonstrate that a refitted model without that mode would improve.

![SHAP and component ablation results](explainability.png)

The XGBoost model predicts a change from the latest observed reading.
The forecast therefore equals that latest reading plus the tree bias plus
the 60 SHAP contributions. XGBoost's native exact TreeSHAP implementation
is used through pred_contribs. The local and global outputs explain the
residual model. The separate persistence term must be included when
explaining the complete forecast.
[XGBoost prediction documentation](https://xgboost.readthedocs.io/en/stable/prediction.html)
describes the contribution output and its bias term.

For the first validation target at 2023-04-13 05:48, the latest reading
was 6,533.66 Mbps and the XGBoost forecast was 7,546.68 Mbps. A bias of
4.09 Mbps and the signed lag contributions explain the predicted
1,013.02 Mbps increase. Some lags increase this prediction and others
decrease it. Global importance uses absolute values and loses that sign.

The saved SHAP values cover every validation target and reconstruct the
model output within the checked numerical tolerance. A global ranking
averages the absolute contributions. The lag numbers are minutes before
the target, so lag_15 is the newest reading available at forecast time.
Adjacent lags are strongly correlated. Contributions describe this model
under its tree attribution convention and cannot establish causal effects
or uniquely identify which correlated observations carry the information.

For each of 20 decomposition checkpoints, the frozen ablation replaces
one normalized component with zero while preserving the latest-reading
skip connection. Zero corresponds to the component's fitting mean.
This produces 60 experiments and measures sensitivity to removing the
component from an already fitted model. The altered inputs can differ
from training examples.

A further 15 experiments refit Haar-GRU after removing each of its three
bands, using five seeds and the original training budget. The hidden
width and three input slots remain fixed. Each removed channel is a
constant throughout fitting and prediction. The comparison retains the
same input scaling, examples, optimizer and initialization seed. The
latest observed traffic is still available via the skip connection.
Removing A2 consequently does not remove all information about traffic
level. Refitted and frozen results answer different questions.

The low and high thresholds are the training distribution's 25th and
75th percentiles of latest observed throughput. Applying those thresholds
at validation forecast origins yields 3,524 low, 8,047 middle and 3,006
high targets. These categories describe conditions known when a forecast
is issued. XGBoost's low-traffic MAE is 320.99 Mbps, compared with 616.52
Mbps during high traffic. The corresponding sMAPE values are 15.61% and
5.74%. A larger absolute error can accompany a smaller percentage error.
SHAP importance by traffic group is also saved for inspection.

Spectral summaries record component RMS amplitudes and spectral centroids
after subtracting each window's mean. These describe the validation
windows at one-minute resolution. The three VMD channels are ordered by
their estimated frequencies and retain the reconstruction limitations
recorded in Phase 3. Neither an RMS amplitude nor an attribution score
measures forecasting benefit by itself.

The [experiment files](../../experiments/cesnet/explainability_15min/)
contain all SHAP contributions, per-seed ablations, refitted checkpoints,
traffic groups and spectral summaries. Error changes are paired with
each seed's full model. Positive delta MAE means removal hurt accuracy.
Seed variation and the autocorrelated validation targets do not provide
independent evidence across networks. These findings motivate further
experiments and do not establish statistical significance or causality.
