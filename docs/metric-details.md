[Home](../README.md) | [Usage](usage.md) | [Metrics](metrics.md) | [Ranking](ranking.md) | [Error sources](error-sources.md) | [Intervals](intervals.md) | [Weights](weights.md) | [Groups](groups.md) | [All pages](../README.md#documentation)

# Metric details

This page has an entry for each metric, in alphabetical order. Open an entry to see the formula, the range, an example, the cases in which the metric is undefined, and the references. The [metric reference](metrics.md#complete-metric-reference) lists all metrics in one table.

In the formulas, `pred` is the predictions, `obs` is the observations, `|x|` is the absolute value of x, and `^` is a power.

`scripts/audit_metrics.py` makes this page from the docstrings in the code. In Python, `help(ErrorMetrics.mean_absolute_error)` prints the same text for one metric.

### A10

<details>
<summary>A10 Index</summary>

**A10 Index (A10).** Share of points whose observation-to-prediction ratio is within 10 percent of 1.

- **Method:** `a10_index`
- **Formula:** (1 / N) \* count(0.9 \<= obs / pred \<= 1.1)
- **Range:** 0 to 1. Best value: 1. Units: fraction.
- **Example:** obs \[10, 10, 10, 10\], pred \[10, 11, 12, 9\] gives 0.5. The ratios are 1, 0.909, 0.833 and 1.111, and the first two are inside 0.9 to 1.1.
- **Undefined (NaN with a MetricWarning) when:** never for finite data.
- **Names:** AIndex with tolerance 0.10.
- **Notes:** A pair (0, 0) is a hit. A pair with a zero on one side only is a miss. A pair with opposite signs is a miss. A ratio too large to store is a miss. Le and coauthors (2022), eq 9, attribute the index to Apostolopoulou and coauthors (2019, 2020) and to Asteris and Mokos (2019). With point\_weights the share is the sum of the weights of the hits, and the weights sum to 1 over the points used.
- **References:**
  - Getachew and coauthors (2026). Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement. Mater. Today Commun. 53:115277, eq 7. <https://doi.org/10.1016/j.mtcomm.2026.115277>
  - Le and coauthors (2022). Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks. Rock Mech. Rock Eng. 55:6805-6840, eq 9. <https://doi.org/10.1007/s00603-022-02992-8>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/A10.html> (the code uses the same obs / pred ratio band; the formula on its docs page does not).

</details>

### A20

<details>
<summary>A20 Index</summary>

**A20 Index (A20).** Share of points whose observation-to-prediction ratio is within 20 percent of 1.

- **Method:** `a20_index`
- **Formula:** (1 / N) \* count(0.8 \<= obs / pred \<= 1.2)
- **Range:** 0 to 1. Best value: 1. Units: fraction.
- **Example:** obs \[10, 10, 10, 10\], pred \[10, 11, 13, 8\] gives 0.5. The ratios are 1, 0.909, 0.769 and 1.25, and the first two are inside 0.8 to 1.2.
- **Undefined (NaN with a MetricWarning) when:** never for finite data.
- **Names:** AIndex with tolerance 0.20.
- **Notes:** A pair (0, 0) is a hit. A pair with a zero on one side only is a miss. A pair with opposite signs is a miss. A ratio too large to store is a miss. Le and coauthors (2022), eq 9, attribute the index to Apostolopoulou and coauthors (2019, 2020) and to Asteris and Mokos (2019). With point\_weights the share is the sum of the weights of the hits, and the weights sum to 1 over the points used.
- **References:**
  - Getachew and coauthors (2026). Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement. Mater. Today Commun. 53:115277, eq 7. <https://doi.org/10.1016/j.mtcomm.2026.115277>
  - Le and coauthors (2022). Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks. Rock Mech. Rock Eng. 55:6805-6840, eq 9. <https://doi.org/10.1007/s00603-022-02992-8>

</details>

### AD

<details>
<summary>Anderson-Darling Distance</summary>

**Anderson-Darling Distance (AD).** Two-sample Anderson-Darling rank statistic A2akN between the observations and the predictions. It compares the two distributions, not the pairs, so swapping the two series gives the same value.

- **Method:** `anderson_darling_distance`
- **Formula (Scholz and Stephens 1987, eq 7, midrank form, k = 2 samples):** A2 = (N - 1) / N \* sum\_i (1 / n\_i) \* sum\_j (l\_j / N) \* (N \* M\_ij - n\_i \* B\_j)^2 / (B\_j \* (N - B\_j) - N \* l\_j / 4).
- Here N is the pooled count and n\_i the size of sample i. The z\_j are the distinct pooled values and l\_j the count of pooled values equal to z\_j. B\_j is the count below z\_j plus l\_j / 2. M\_ij is the count of sample i below z\_j plus half the count equal to z\_j.
- **Range:** 0 and above. Best value: 0 (identical samples). Units: none.
- **Example:** obs \[1, 2, 3, 4\], pred \[1, 2, 3, 10\] gives 0.1532.
- **Undefined (NaN with a MetricWarning) when:** never for finite data. If all pooled values are equal, the predictions equal the observations, and the result is 0 with a MetricWarning.
- **Notes:** The result is A2, which is unstandardized. scipy.stats.anderson\_ksamp reports the standardized T = (A2 - (k - 1)) / sigma\_N, which can be negative. The computing form follows scipy.stats.anderson\_ksamp with midrank=True.
- **References:**
  - Scholz and Stephens (1987). K-Sample Anderson-Darling Tests. Journal of the American Statistical Association 82:918-924, eq 6 and eq 7. <https://doi.org/10.1080/01621459.1987.10478517>
  - SciPy developers (2026). scipy.stats.anderson\_ksamp, \_anderson\_ksamp\_midrank and \_anderson\_ksamp\_right in scipy/stats/\_morestats.py (BSD-3-Clause). <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.anderson_ksamp.html>

</details>

### AIndex

<details>
<summary>A-Index</summary>

**A-Index (AIndex).** Share of points whose observation-to-prediction ratio is within 1 +/- tolerance.

- **Method:** `a_index`
- **Formula:** (1 / N) \* count(1 - tolerance \<= obs / pred \<= 1 + tolerance)
- **Range:** 0 to 1. Best value: 1. Units: fraction.
- **Example:** obs \[10, 10, 10, 10\], pred \[10, 11, 12, 9\] gives 1.0, and 0.5 with tolerance=0.1.
- **Arguments:** tolerance, a finite real number with 0 \< tolerance \< 1 (default 0.20). Any other value raises ValueError.
- **Undefined (NaN with a MetricWarning) when:** never for finite data.
- **Names:** A10 is AIndex with tolerance 0.10. A20 is AIndex with tolerance 0.20.
- **Notes:** A pair (0, 0) is a hit. A pair with a zero on one side only is a miss. A pair with opposite signs is a miss. A ratio too large to store is a miss. Le and coauthors (2022), eq 9, attribute the index to Apostolopoulou and coauthors (2019, 2020) and to Asteris and Mokos (2019). With point\_weights the share is the sum of the weights of the hits, and the weights sum to 1 over the points used.
- **References:**
  - Getachew and coauthors (2026). Data-informed multi-scale prediction of compressive strength in concrete with ground recycled cement. Mater. Today Commun. 53:115277, eq 7. <https://doi.org/10.1016/j.mtcomm.2026.115277>
  - Le and coauthors (2022). Correlating the Unconfined Compressive Strength of Rock with the Compressional Wave Velocity Effective Porosity and Schmidt Hammer Rebound Number Using Artificial Neural Networks. Rock Mech. Rock Eng. 55:6805-6840, eq 9. <https://doi.org/10.1007/s00603-022-02992-8>

</details>

### BDSdecomposition

<details>
<summary>Bias-Distribution-Sequence Decomposition</summary>

**Bias-Distribution-Sequence Decomposition (BDSdecomposition).** Splits the mean squared error (MSE) into three additive components. Bias^2 is the squared bias. Distribution is the error in the set of values, regardless of timing. Sequence is the error in the order or timing of the values.

- **Method:** `bias_distribution_sequence_decomposition`
- **Formula:** MSE = Bias^2 + Distribution + Sequence, with e = pred - obs and Bias = mean(e).
  - Distribution = Var(w), where w = sort(pred) - sort(obs), both sorted ascending.
  - Sequence = Var(e) - Var(w).
- Var is the population variance (divides by N).
- **Returns:** the tuple (MSE, Bias^2, Distribution, Sequence).
- **Range:** each component is 0 and above. Best value: (0, 0, 0, 0). Units: squared data units.
- **Example:** obs \[1, 2, 3\], pred \[3, 1, 2\] gives (2, 0, 0, 2). Both series hold the same values, so only the order is wrong.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, BDSdecomposition is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e154, 2e154, 3e154\] and pred \[2e154, 3e154, 4e154\], BDSdecomposition is (1e308, 1e308, 1.477e276, 0). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
- **Names:** Hodson et al. (2021) also call it the bias-distribution-phase decomposition, once.
- **Notes:** Distribution is the error left when each prediction is matched to the observation of the same rank. Sequence is the extra error from the actual pairing. Sequence is never negative, because pairing the sorted series minimizes the sum of squared differences (rearrangement inequality). A tiny negative value from rounding is set to 0.
- **References:**
  - Hodson, Over and Foks (2021). Mean Squared Error, Deconstructed. Journal of Advances in Modeling Earth Systems 13(12):e2021MS002681, eq 23-31. <https://doi.org/10.1029/2021MS002681>

</details>

### BM

<details>
<summary>Berry-Mielke Index</summary>

**Berry-Mielke Index (BM).** Agreement between the predictions and the observations: one minus the mean paired absolute difference divided by the mean absolute difference over all prediction-observation pairs.

- **Method:** `berry_mielke_score`
- **Formula:** 1 - delta / mu, with delta = (1/N) \* sum\_i \|pred\_i - obs\_i\| and mu = (1/N^2) \* sum\_i sum\_j \|pred\_j - obs\_i\|.
- **Range:** -1 to 1. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.5.
- **Undefined (NaN with a MetricWarning) when:** never for finite data. If every value is the same number, pred equals obs and the result is 1.
- **Notes:** mu is computed by sorting the predictions and using prefix sums, so it takes O(N log N) time and O(N) memory. There is no constant in mu (Kyriakidis et al. 2015, eq 4-6). mu equals the average of delta over all N! ways of pairing the predictions with the observations. A value of 0 means no better than a random pairing, 1 is a perfect forecast, and a value below 0 is worse than a random pairing. Both series are divided by the largest absolute value first, because the ratio does not change under a common scale. Huge or tiny values then do not overflow or underflow.
- **References:**
  - Berry and Mielke (1988). A generalization of Cohen's kappa agreement measure to interval measurement and multiple raters. Educational and Psychological Measurement 48:921-933. <https://doi.org/10.1177/0013164488484007> (full text not read).
  - Kyriakidis, Kukkonen, Karatzas, Papadourakis and Ware (2015). New Statistical Indices for Evaluating Model Forecasting Performance. Conference paper, Skiathos Island, Greece, pp. 105-118. <https://www.researchgate.net/publication/301542011_New_Statistical_Indices_for_Evaluating_Model_Forecasting_Performance>

</details>

### BVdecomposition

<details>
<summary>Bias-Variance Decomposition</summary>

**Bias-Variance Decomposition (BVdecomposition).** Splits the mean squared error (MSE) into the squared mean error (bias) and the variance of the errors. The two components add up to the MSE.

- **Method:** `bias_variance_decomposition`
- **Formula:** MSE = Bias^2 + Var(e), with e = pred - obs, Bias = mean(e), MSE = mean(e^2) and Var(e) = mean((e - Bias)^2). Var is the population variance (divides by N). With point\_weights each mean is the weighted mean sum(w x), so the identity still holds.
- **Returns:** the tuple (MSE, Bias^2, Var(e)).
- **Range:** each component is 0 and above. Best value: (0, 0, 0). Units: squared data units.
- **Example:** obs \[1, 3\], pred \[1, 2\] gives (0.5, 0.25, 0.25).
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, BVdecomposition is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e154, 2e154, 3e154\] and pred \[2e154, 3e154, 4e154\], BVdecomposition is (1e308, 1e308, 1.477e276). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **References:**
  - Hodson, Over and Foks (2021). Mean Squared Error, Deconstructed. Journal of Advances in Modeling Earth Systems 13(12):e2021MS002681, eq 13. <https://doi.org/10.1029/2021MS002681>
  - Geman, Bienenstock and Doursat (1992). Neural Networks and the Bias/Variance Dilemma. Neural Computation 4(1):1-58. <https://doi.org/10.1162/neco.1992.4.1.1>

</details>

### CI

<details>
<summary>Confidence Index</summary>

**Confidence Index (CI).** Product of the Pearson correlation and Willmott's index of agreement.

- **Method:** `confidence_index`
- **Formula:** R \* WIA.
- **Range:** -1 to 1. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.7391.
- **Undefined (NaN with a MetricWarning) when:** R is undefined (only 1 point, either series constant). If pred equals obs exactly, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, CI is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], CI is 0.9938. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** Conceição (2004) quotes the classes of Camargo and Sentelhas (1997): above 0.85 optimal, 0.76 to 0.85 very good, 0.66 to 0.75 good, 0.51 to 0.65 fair, 0.41 to 0.50 poor, below 0.40 very poor. The source assigns no class to 0.40 to 0.41.
- **References:**
  - Camargo and Sentelhas (1997). Avaliação do desempenho de diferentes métodos de estimativa da evapotranspiração potencial no Estado de São Paulo, Brasil. Revista Brasileira de Agrometeorologia 5(1):89-97. No DOI exists; the repository record is <https://repositorio.usp.br/item/000977579> (metadata only; the full text was not read).
  - Conceição (2004). XXXIII Congresso Brasileiro de Engenharia Agrícola (CONBEA). <https://www.alice.cnptia.embrapa.br/alice/bitstream/doc/539628/1/ID5869.pdf> (quotes c = r \* d from Camargo and Sentelhas (1997)).
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/CI.html> (same formula).

</details>

### ClassScores

<details>
<summary>Classification Scores</summary>

**Binary classification scores (ClassScores).** Turns each pair into an event or a non-event and scores the same 2x2 contingency table as EventScores, with the scores that are named in the classification literature instead of the forecast verification literature. With direction="above" (default) an event is a value \>= threshold (inclusive=True) or \> threshold (inclusive=False). With direction="below" an event is a value \<= threshold (inclusive=True) or \< threshold (inclusive=False), a direct comparison and not a negation of the data. The rule applies to the observations and to the predictions.

- **Method:** `class_scores`
- **Formula:** with a = hits (event in both), b = false alarms (event in the predictions only), c = misses (event in the observations only), d = correct negatives (event in neither) and T = a + b + c + d.
  - TNR = d / (b + d)
  - NPV = d / (c + d)
  - FOR = c / (c + d)
  - LR- = \[c / (a + c)\] / \[d / (b + d)\]
  - ACC = (a + d) / T
  - F1 = 2a / (2a + b + c)
  - F2 = 5a / (5a + 4c + b), the case beta = 2 of F\_beta = (1 + beta^2) a / \[(1 + beta^2) a + beta^2 c + b\]
  - MCC = (ad - bc) / sqrt\[(a + b)(a + c)(b + d)(c + d)\]
  - MK = a / (a + b) + d / (c + d) - 1
  - BA = \[a / (a + c) + d / (b + d)\] / 2
- **Returns:** the tuple (TNR, NPV, FOR, LR-, ACC, F1, F2, MCC, MK, BA).
- **Range:** TNR, NPV, FOR, ACC, F1 and F2 are 0 to 1. LR- is 0 and above. MCC and MK are -1 to 1. BA is 0 to 1. Best value: (1, 1, 0, 0, 1, 1, 1, 1, 1, 1). Units: none.
- **Example:** obs \[5, 5, 5, 0, 0, 0\], pred \[5, 5, 0, 5, 0, 0\] and threshold 2.5 give a = 2, b = 1, c = 1, d = 2 and (0.6667, 0.6667, 0.3333, 0.5, 0.6667, 0.6667, 0.6667, 0.3333, 0.3333, 0.6667).
- **Arguments:** threshold is required, a finite real number in the units of the data. None, bool, complex, non-finite values and other types raise ValueError. inclusive is True (default) or False. direction is "above" (default) or "below", given by keyword. Any other value of inclusive or direction raises ValueError.
- **Needs:** threshold, which has no default.
- **Undefined (NaN with a MetricWarning, only the affected components) when:** a + c = 0 (no observed event) gives NaN for LR-, MCC and BA. b + d = 0 (every observation is an event) gives NaN for TNR, LR-, MCC and BA. a + b = 0 (no predicted event) gives NaN for MCC and MK. c + d = 0 (no predicted non-event) gives NaN for NPV, FOR, MCC and MK. d = 0 gives NaN for LR-, because its denominator is the specificity. a + b + c = 0 (no event in either series) gives NaN for F1 and F2. ACC is always defined. The other components are returned.
  - A perfect forecast (predictions equal to observations) returns the best tuple. A MetricWarning accompanies it only when the series hold no event or only events, because then b = c = 0 leaves a ratio empty. With events and non-events in the data no warning is given.
- **Names:** TNR is also called specificity and selectivity, and equals 1 - POFD of EventScores. NPV and FOR add to 1. ACC is also called the Rand accuracy or the fraction correct. F1 is the harmonic mean of precision (1 - FAR of EventScores) and recall (POD of EventScores). MK is also called markedness (Powers 2011), and MK = 1 - FAR - FOR. MCC is also called the phi coefficient. BA is also called balanced accuracy and equals (POD + TNR) / 2 and (PSS + 1) / 2. The average class accuracy of Bhowan et al. (2012), W \* TPR + (1 - W) \* TNR, is BA for the weight W = 0.5. Other weights are not computed here, because W is chosen by the user and is not a property of the data. Hamming loss for one binary label is the share of wrong pairs, (b + c) / T, which is 1 - ACC. EventScores already holds TPR (POD), FPR (POFD), PPV (1 - FAR), FDR (FAR), informedness (PSS, also called Youden's J and the bookmaker informedness) and Cohen's kappa (HSS).
- **Notes:** Pairs with a NaN or an infinity are dropped before counting. all\_metrics() skips ClassScores unless params has a "ClassScores" entry that supplies the threshold, for example params={"ClassScores": {"threshold": 5}}. contingency\_table(threshold, inclusive, direction="above") returns the counts (a, b, c, d). F1 and F2 are written with the counts, so they are NaN only when a + b + c = 0. The form 2 \* PPV \* TPR / (PPV + TPR) is undefined whenever PPV or TPR is, which is more often. MCC squared equals PSS \* MK of Powers (2011). LR+ and the diagnostic odds ratio have no finite best value and are in DiagRatios.
- **References:**
  - Matthews, B. W. (1975). Comparison of the predicted and observed secondary structure of T4 phage lysozyme. Biochimica et Biophysica Acta 405(2):442-451 (MCC). <https://doi.org/10.1016/0005-2795(75)90109-9>
  - van Rijsbergen, C. J. (1979). Information Retrieval, 2nd ed. Butterworths (F-measure, F\_beta). No DOI was found in a Crossref search. The author's online edition is <https://www.dcs.gla.ac.uk/Keith/Preface.html>
  - Powers, D. M. W. (2011). Evaluation: from precision, recall and F-measure to ROC, informedness, markedness and correlation. Journal of Machine Learning Technologies 2(1):37-63 (MK, informedness). No journal DOI was found. The 2020 arXiv posting is <https://doi.org/10.48550/arXiv.2010.16061>
  - Brodersen, K. H., Ong, C. S., Stephan, K. E. and Buhmann, J. M. (2010). The balanced accuracy and its posterior distribution. Proceedings of the 20th International Conference on Pattern Recognition, 3121-3124 (BA). <https://doi.org/10.1109/ICPR.2010.764>
  - Bhowan, U., Johnston, M. and Zhang, M. (2012). Developing new fitness functions in genetic programming for classification with unbalanced data. IEEE Transactions on Systems, Man, and Cybernetics, Part B 42(2):406-421, Eq. (2) (average class accuracy). <https://doi.org/10.1109/TSMCB.2011.2167144>
  - Destercke, S. (2014). Multilabel prediction with probability sets: the Hamming loss case. Communications in Computer and Information Science, 496-505 (Hamming loss). <https://doi.org/10.1007/978-3-319-08855-6_50>
  - Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 2, rows 2, 4, 7, 9, 11, 12, 13, 15, 16, 34, 37 and 39. The paper prints FOR with the label FDR and the denominator FN + TPN, MCC with TN + PN, F\_beta without brackets around 1 + beta^2, and the first term of ACA as TP / (TP + FP). This code follows the original sources, which give FN / (FN + TN), (TN + FN), (1 + beta^2) times the ratio, and TP / (TP + FN). <https://doi.org/10.1007/s44150-021-00015-8>

</details>

### CPI

<details>
<summary>Combined Performance Index</summary>

**Combined Performance Index (CPI).** One score that combines two distribution-gap measures (KSI and OVER) with twice the RMSE.

- **Method:** `cpi`
- **Formula:** (KSI + OVER + 2 \* RMSE) / 4, with KSI and OVER in their raw form (normed=False). Every term is in data units.
- **Range:** 0 and above. Best value: 0. Units: same as the data.
- **Example:** obs \[1, 2, 3, 4\], pred \[1, 2, 3, 6\] gives 0.625. The raw KSI is 0.5, the raw OVER is 0 and the RMSE is 1.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, CPI is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], CPI is 7.5e198. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
- **Notes:** This is the Solar Forecast Arbiter form. Gueymard (2014) eq 16 is the all-percent version, where every term is a percentage.
- **References:**
  - Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 16. <https://doi.org/10.1016/j.rser.2014.07.117>
  - Fernandez-Peruchena and coauthors (2020). Site-Adaptation of Modeled Solar Radiation Data: The SiteAdapt Procedure. Remote Sensing 12:2127. Uses normalized terms, (KSI + OVER + 2 relRMSD) / 4. <https://doi.org/10.3390/rs12132127>
  - Solar Forecast Arbiter core 1.0.1 (2020, MIT license), solarforecastarbiter/metrics/deterministic.py. Computes (raw KSI + raw OVER + 2 RMSE) / 4. <https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html>

</details>

### CRM

<details>
<summary>Coefficient of Residual Mass</summary>

**Coefficient of Residual Mass (CRM).** Total prediction error as a fraction of the total observations.

- **Method:** `coefficient_of_residual_mass`
- **Formula:** (sum(pred) - sum(obs)) / sum(obs)
- **Range:** -1 and above, because the prediction and observation means must have the same sign. Best value: 0. Units: fraction.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives -0.08.
- **Needs:** an observation mean that is not 0, and prediction and observation means with the same sign.
- **Undefined (NaN with a MetricWarning) when:** the observation mean is 0, or the prediction and observation means have different signs (Gustafson and Yu 2012). When the prediction sum is zero up to rounding ((n + 1) eps sum(\|pred\|) or less, the worst-case rounding error of a float sum), CRM decides the sign and the value from the exactly rounded sums (math.fsum): an exact prediction sum of 0 gives -1, and the result does not depend on the row order for unweighted data. With point\_weights it can still depend on the order, because the normalised weights are rounded in an order-dependent way. If the predictions equal the observations, the result is 0, also when every value is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, CRM is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], CRM is 3.333e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Notes:** Positive means over-prediction. Loague and Green (1991) subtract the other way (obs - pred), so their sign is opposite. MBD gives this value times 100 when the means have the same sign.
- **References:**
  - Loague, K. and Green, R. E. (1991). Statistical and graphical methods for evaluating solute transport models: Overview and application. J. Contam. Hydrol. 7:51-73. <https://doi.org/10.1016/0169-7722(91)90038-3>
  - Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34, Table I (NMB = sum(M - O)/sum(O), which CRM computes). <https://doi.org/10.1002/asl.125>
  - Gustafson and Yu (2012). Generalized approach for using unbiased symmetric metrics with negative values. Atmos. Sci. Lett. 13:262-267. <https://doi.org/10.1002/asl.393>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/CRM.html> (same formula; both have the opposite sign to Loague and Green).

</details>

### CRMSE

<details>
<summary>Centered Root Mean Square</summary>

**Centered Root Mean Square (CRMSE).** RMSE after each series has its own mean removed. A constant offset between the series has no effect.

- **Method:** `centered_root_mean_square`
- **Formula:** sqrt(mean(((pred - mean(pred)) - (obs - mean(obs)))^2))
- **Range:** 0 and above. Best value: 0. Units: same as the data.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 1.66.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, CRMSE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], CRMSE is 9.428e198. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** Any two constant series give 0, even when their levels differ. Pair it with MB, because CRMSE ignores a constant offset: RMSE^2 = CRMSE^2 + MB^2 (Taylor 2001).
- **References:**
  - Taylor (2001). Summarizing multiple aspects of model performance in a single diagram. Journal of Geophysical Research: Atmospheres 106:7183-7192 (centered RMS difference). <https://doi.org/10.1029/2000JD900719>

</details>

### CRPS

<details>
<summary>Continuous Ranked Probability Score</summary>

**Continuous Ranked Probability Score (CRPS).** Score for a probabilistic forecast. This library computes only the single-valued case, where the score equals the mean absolute error.

- **Method:** `continuous_ranked_probability_score`
- **Formula:** mean(\|pred - obs\|)
- **Range:** 0 and above. Best value: 0. Units: same as the data.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 1.5.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, CRPS is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], CRPS is 6.667e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Notes:** MAE and MAGE use the same formula and give the same value.
- **References:**
  - Gneiting and Raftery (2007). Strictly proper scoring rules, prediction, and estimation. Journal of the American Statistical Association 102:359-378. <https://doi.org/10.1198/016214506000001437>

</details>

### dCor

<details>
<summary>Distance Correlation</summary>

**Distance Correlation (dCor).** Dependence between the predictions and the observations. It detects linear and non-linear relationships, but not their direction: an inverted series scores 1.

- **Method:** `distance_correlation`
- **Formula:** dCov(obs, pred) / sqrt(dCov(obs, obs) \* dCov(pred, pred)), with dCov^2(x, y) = mean(A \* B). A and B are the double-centered matrices of pairwise distances \|x\_i - x\_j\| and \|y\_i - y\_j\|. This is the biased (V-statistic) sample estimator of Szekely, Rizzo and Bakirov (2007), not the bias-corrected U-statistic.
- **Range:** 0 to 1. Best value: 1 (perfect dependence). Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.8573.
- **Undefined (NaN with a MetricWarning) when:** there is only 1 point or either series is constant. If pred equals obs exactly, the result is 1 even for constant series. Extreme values do not give NaN: both series are rescaled by exact powers of 2 first, so any finite values work.
- **Notes:** Time is O(N log N) and memory is O(N); no N x N matrix is built. The sums of the double-centered formula are computed by sorting and prefix sums (Huo and Szekely 2016; Chaudhuri and Hu 2019): dCov^2 = mean(\|dx\|\|dy\|) - 2 mean\_i(a\_i b\_i) + mean(a) mean(b), where a\_i and b\_i are the row sums of the distance matrices, and the first term is a sum over pairs computed level by level of a merge sort with cumulative sums. Both series are shifted by their mean and scaled by a power of 2 first, because dCor does not change under shift and scale; this keeps the subtraction of large sums accurate. The float result is checked for cancellation (dCov^2 far smaller than the sums it is built from, as for unrelated or very sparse series); if the check fails and N \<= 20000, dCor is recomputed exactly with Python integers (about 14 microseconds per point). Above that size the float result can be off by about 1e-9 relative for unrelated series and up to about 1e-7 relative (4e-11 absolute) for very sparse series. The estimator is biased upward in small samples. 10 unrelated random points average about 0.5, not 0, and 2 points always give 1.
- **References:**
  - Szekely, Rizzo, and Bakirov (2007). Measuring and testing dependence by correlation of distances. Annals of Statistics 35:2769-2794. <https://doi.org/10.1214/009053607000000505>
  - Huo and Szekely (2016). Fast computing for distance covariance. Technometrics 58:435-447. <https://doi.org/10.1080/00401706.2015.1054435>
  - Chaudhuri and Hu (2019). A fast algorithm for computing distance correlation. Computational Statistics and Data Analysis 135:15-24. <https://doi.org/10.1016/j.csda.2019.01.016>. The implementation follows the method of the dcor package (MIT licence, github.com/vnmabus/dcor) without depending on it.

</details>

### DE

<details>
<summary>Diagnostic Efficiency</summary>

**Diagnostic Efficiency (DE).** Combines a constant bias, a dynamic bias and a timing error. The biases come from flow duration curves (FDC). An FDC is the values of one series sorted from largest to smallest. Here the observations and the predictions are sorted separately.

- **Method:** `diagnostic_efficiency`
- **Formula:** sqrt(B\_rel\_mean^2 + B\_area^2 + (r - 1)^2), with B\_rel = (pred\_fdc - obs\_fdc) / obs\_fdc, B\_rel\_mean = mean(B\_rel), B\_area = trapezoid integral over 0 to 1 of \|B\_rel - B\_rel\_mean\|, and r the Pearson correlation.
- **Returns:** the tuple (DE, r, B\_area, B\_rel\_mean). DE is the score, r the Pearson correlation (timing), B\_area the dynamic bias, B\_rel\_mean the constant bias.
- **Range:** 0 and above. Best value: 0 for the score, (0, 1, 0, 0) for the tuple. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives (0.1981, 0.8315, 0.0833, 0.0625).
- **Needs:** observations above 0, at least 2 pairs. A pair with obs \<= 0 is left out of the FDCs, so it does not count in either bias. It still counts in r. A MetricWarning says how many pairs were left out.
- **Undefined (NaN with a MetricWarning) when:** either series is constant or fewer than 2 pairs have obs \> 0. If pred equals obs exactly, the result is (0, 1, 0, 0) even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, DE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], DE is (0.05504, 0.9979, 0.03889, 0.03889). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits.
- **References:**
  - Schwemmle, Demand and Weiler (2021). Technical note: Diagnostic efficiency - specific evaluation of model performance. Hydrol. Earth Syst. Sci. 25:2187-2198, eq 1-6. <https://doi.org/10.5194/hess-25-2187-2021>

</details>

### DiagRatios

<details>
<summary>Diagnostic Ratios</summary>

**Positive likelihood ratio and diagnostic odds ratio (DiagRatios).** Scores the same 2x2 contingency table as EventScores and ClassScores. Both ratios grow without bound as the forecast improves and become infinite for a forecast without false alarms, so they have no finite best value and are kept apart from ClassScores, which holds every score that has one. With direction="above" (default) an event is a value \>= threshold (inclusive=True) or \> threshold (inclusive=False). With direction="below" an event is a value \<= threshold (inclusive=True) or \< threshold (inclusive=False), a direct comparison and not a negation of the data. The rule applies to the observations and to the predictions.

- **Method:** `diagnostic_ratios`
- **Formula:** with a = hits, b = false alarms, c = misses and d = correct negatives as in ClassScores.
  - LR+ = \[a / (a + c)\] / \[b / (b + d)\] = a (b + d) / \[b (a + c)\]
  - DOR = ad / (bc)
- **Returns:** the tuple (LR+, DOR).
- **Range:** 0 and above for both. Best value: none, because both are infinite for b = 0 (LR+) and for b = 0 or c = 0 (DOR). Units: none.
- **Example:** obs \[5, 5, 5, 0, 0, 0\], pred \[5, 5, 0, 5, 0, 0\] and threshold 2.5 give a = 2, b = 1, c = 1, d = 2 and (2.0, 4.0).
- **Arguments:** threshold is required, a finite real number in the units of the data. None, bool, complex, non-finite values and other types raise ValueError. inclusive is True (default) or False. direction is "above" (default) or "below", given by keyword. Any other value of inclusive or direction raises ValueError.
- **Needs:** threshold, which has no default.
- **Undefined (NaN with a MetricWarning, only the affected components) when:** a + c = 0 (no observed event) or b = 0 (no false alarm) gives NaN for LR+. b = 0 or c = 0 (no miss) gives NaN for DOR. A perfect forecast has b = c = 0, so both components are NaN with a MetricWarning, and it does not return a best tuple.
- **Names:** LR+ is also called the positive likelihood ratio, the ratio of POD to POFD of EventScores. DOR is also called the diagnostic odds ratio. DOR equals LR+ divided by LR- (LR- is in ClassScores), but it is written with the counts, so DOR is defined also when d = 0 and LR- is not. DOR is 1 when the forecast has no skill and is unchanged when predictions and observations swap.
- **Notes:** Pairs with a NaN or an infinity are dropped before counting. all\_metrics() skips DiagRatios unless params has a "DiagRatios" entry that supplies the threshold, for example params={"DiagRatios": {"threshold": 5}}. contingency\_table(threshold, inclusive, direction="above") returns the counts (a, b, c, d). The library never returns an infinity, so an infinite ratio is NaN with a MetricWarning.
- **References:**
  - Glas, A. S., Lijmer, J. G., Prins, M. H., Bonsel, G. J. and Bossuyt, P. M. M. (2003). The diagnostic odds ratio: a single indicator of test performance. Journal of Clinical Epidemiology 56(11):1129-1135 (DOR, and its relation to LR+ and LR-). <https://doi.org/10.1016/S0895-4356(03)00177-X>
  - Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 2, rows 8 and 10. <https://doi.org/10.1007/s44150-021-00015-8>

</details>

### EC

<details>
<summary>Efficiency Coefficient</summary>

**Efficiency Coefficient (EC).** Skill of the predictions compared with predicting the observation mean every time. A value of 0 means no better than the observation mean.

- **Method:** `efficiency_coefficient`
- **Formula:** 1 - sum((pred - obs)^2) / sum((obs - mean(obs))^2)
- **Range:** 1 or below, with no lower limit. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.4.
- **Undefined (NaN with a MetricWarning) when:** the observations are constant, or the observations vary so little against the errors that the score is below about -1e308 and cannot be stored as a float. If pred equals obs exactly, the result is 1 even for constant series.
- **Notes:** NSE and SS give the same value. Both series are divided by the largest absolute value first, so huge or tiny values do not overflow or underflow.
- **References:**
  - Nash, J. E. and Sutcliffe, J. V. (1970). River flow forecasting through conceptual models part I. <https://doi.org/10.1016/0022-1694(70)90255-6>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/EC.html> (same formula; it is Nash-Sutcliffe efficiency).

</details>

### Esp

<details>
<summary>Spatial Pattern Efficiency</summary>

**Spatial Pattern Efficiency (Esp).** Score for how well a predicted map matches an observed map. It combines the Spearman rank correlation, the ratio of the coefficients of variation (standard deviation divided by mean) and the root mean square difference of the standardized values.

- **Method:** `spatial_pattern_efficiency`
- **Formula:** 1 - sqrt((rs - 1)^2 + (g - 1)^2 + (a - 1)^2), with rs the Spearman rank correlation, g = (std(pred) / mean(pred)) / (std(obs) / mean(obs)) and a = 1 - sqrt(mean((zP - zO)^2)). z = (x - mean(x)) / std(x), with the population standard deviation (divides by N).
- **Returns:** the tuple (Esp, rs, g, a).
- **Range:** the score is 1 or below, with no lower limit. Best value: 1 for the score, (1, 1, 1, 1) for the tuple. Units: none.
- **Example:** obs \[2, 2, 4, 4, 6\], pred \[1, 2, 3, 5, 4\] gives (0.2584, 0.7906, 1.1339, 0.3013).
- **Needs:** maps (or any paired 1-D data) that ErrorMetrics flattens to 1-D. Cell position is not used, there is no area weighting, and pairs with a NaN or an infinity are dropped. Neither mean may be 0.
- **Undefined (NaN with a MetricWarning) when:** there are fewer than 2 points, either mean is 0, or either series is constant. All four values are NaN. If the predictions equal the observations, the result is the best value even for constant series.
- **Notes:** The paper does not say how ties are ranked. This method uses scipy.stats.spearmanr, which gives tied values their average rank.
  - The score changes when a constant is added to the predictions, because the coefficient of variation uses the mean. Multiplying either series, or both, by a positive constant does not change the result, up to rounding. Precision falls when the spread of a series is tiny next to its largest value (about 1e-12 of it or less), because digits are lost when the series is divided by its largest value.
  - The coefficient of variation term uses the signed means, as in the papers. For anomaly fields, fields whose mean is near 0, or fields where the predictions and observations have means of opposite sign, that term becomes unstable or negative. For example an observation mean of 5 and a prediction mean of -5 give a negative ratio. MSPAEF has no such term.
- **References:**
  - Dembélé, Hrachowitz, Savenije, Mariéthoz and Schaefli (2020). Improving the predictive skill of a distributed hydrological model by calibration on spatial patterns with multiple satellite data sets. Water Resources Research 56(1):e2019WR026085, Eq. 4-7. <https://doi.org/10.1029/2019WR026085>

</details>

### EV

<details>
<summary>Explained Variance</summary>

**Explained Variance (EV).** Share of the observation variance that the predictions explain. A constant offset in the predictions does not lower it.

- **Method:** `ev`
- **Formula:** 1 - var(pred - obs) / var(obs), using population variances.
- **Range:** 1 or below, with no lower limit. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.45.
- **Undefined (NaN with a MetricWarning) when:** the observations are constant. If pred equals obs exactly, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, EV is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], EV is 0.9867. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** VAF is the same value times 100. scikit-learn explained\_variance\_score returns 0 where the observations are constant and the predictions are not equal to them. EV is NaN there.
- **References:**
  - scikit-learn maintainers (undated). Metrics and scoring: Explained variance score. <https://scikit-learn.org/stable/modules/model_evaluation.html#explained-variance-score>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/EVS.html> (same formula; permetrics calls it EVS).

</details>

### EventScores

<details>
<summary>Event Scores</summary>

**Binary event scores (EventScores).** Turns each pair into an event or a non-event and scores the 2x2 contingency table, which counts hits, false alarms, misses and correct negatives. With direction="above" (default) an event is a value \>= threshold (inclusive=True) or \> threshold (inclusive=False). With direction="below" an event is a value \<= threshold (inclusive=True) or \< threshold (inclusive=False), a direct comparison and not a negation of the data. The rule applies to the observations and to the predictions.

- **Method:** `event_scores`
- **Formula:** with a = hits (event in both), b = false alarms (event in the predictions only), c = misses (event in the observations only), d = correct negatives (event in neither) and T = a + b + c + d. H = a / (a + c) is the hit rate and F = b / (b + d) is the false alarm rate.
  - FBI = (a + b) / (a + c)
  - POD = H
  - FAR = b / (a + b)
  - POFD = F
  - CSI = a / (a + b + c)
  - ETS = (a - a\_r) / (a + b + c - a\_r) with a\_r = (a + b)(a + c) / T
  - HSS = 2(ad - bc) / \[(a + c)(c + d) + (a + b)(b + d)\]
  - PSS = H - F
  - SEDI = \[ln F - ln H - ln(1 - F) + ln(1 - H)\] / \[ln F + ln H + ln(1 - F) + ln(1 - H)\]
- **Returns:** the tuple (FBI, POD, FAR, POFD, CSI, ETS, HSS, PSS, SEDI).
- **Range:** FBI is 0 and above, where 1 means as many predicted events as observed ones. POD, FAR, POFD and CSI are 0 to 1. ETS is -1/3 to 1. HSS, PSS and SEDI are -1 to 1, where 0 means no skill. Best value: (1, 1, 0, 0, 1, 1, 1, 1, 1). Units: none.
- **Example:** obs \[5, 5, 5, 0, 0, 0\], pred \[5, 5, 0, 5, 0, 0\] and threshold 2.5 give a = 2, b = 1, c = 1, d = 2 and (1.0, 0.6667, 0.3333, 0.3333, 0.5, 0.2, 0.3333, 0.3333, 0.4608).
- **Arguments:** threshold is required, a finite real number in the units of the data. None, bool, complex, non-finite values and other types raise ValueError. inclusive is True (default) or False. direction is "above" (default) or "below", given by keyword. Any other value of inclusive or direction raises ValueError.
- **Needs:** threshold, which has no default.
- **Undefined (NaN with a MetricWarning, only the affected components) when:** a + c = 0 (no observed event), which gives NaN for FBI, POD, PSS and SEDI. b + d = 0 (every observation is an event) gives NaN for POFD, PSS and SEDI. a + b = 0 (no predicted event) gives NaN for FAR. a + b + c = 0 (no event in either series) gives NaN for CSI, ETS and HSS. A zero denominator of ETS or HSS gives NaN for that score, which happens when every pair is a hit or every pair is a correct negative. SEDI is also NaN when H or F is 0 or 1, because a logarithm of 0 appears, except that SEDI is 1 when b = c = 0 with a \> 0 and d \> 0 (see Notes). The other components are returned.
  - A perfect forecast (predictions equal to observations) returns the best tuple. A MetricWarning accompanies it only when the series hold no event or only events, because then b = c = 0 leaves a ratio empty. With events and non-events in the data no warning is given.
- **Names:** CSI is also called the threat score. ETS is also called the Gilbert skill score. PSS is also called the Hanssen-Kuipers discriminant and the true skill statistic. It is not the TSS of this library, which is the Taylor Skill Score. HSS equals Cohen's kappa for a 2x2 table.
- **Notes:** Pairs with a NaN or an infinity are dropped before counting. all\_metrics() skips EventScores unless params has an "EventScores" entry that supplies the threshold, for example params={"EventScores": {"threshold": 5}}, and params={"EventScores": {"threshold": 5, "direction": "below"}} counts values at or below 5. contingency\_table(threshold, inclusive, direction="above") returns the counts (a, b, c, d). With direction="above", when both series hold only 0 and 1 and the threshold is above 0 and at most 1, CSI equals FoM / 100. This does not hold for direction="below".
  - SEDI for b = c = 0: the formula has ln F = ln 0 and ln(1 - H) = ln 0 there, so it has no value. For a table with b = c = 0, a \> 0 and d \> 0 this library returns SEDI = 1, the same value a perfect forecast returns. That is the library's convention for a table without misses or false alarms, not a value of the formula. verif and MET return NaN for this table. A table with b = 0 and c \> 0, or c = 0 and b \> 0, stays NaN.
- **References:**
  - Peirce (1884). The numerical measure of the success of predictions. Science ns-4(93):453-454 (PSS). <https://doi.org/10.1126/science.ns-4.93.453.b>
  - Gilbert (1884). Finley's tornado predictions. American Meteorological Journal 1(5):166-172 (ETS and CSI). No DOI was found.
  - Heidke (1926). Berechnung des Erfolges und der Guete der Windstaerkevorhersagen im Sturmwarnungsdienst. Geografiska Annaler 8(4):301-349 (HSS). <https://doi.org/10.1080/20014422.1926.11881138>
  - Ferro and Stephenson (2011). Extremal dependence indices: improved verification measures for deterministic forecasts of rare binary events. Weather and Forecasting 26:699-713 (SEDI). <https://doi.org/10.1175/WAF-D-10-05030.1>
  - Hogan and Mason (2012). Deterministic forecasts of binary events. In Jolliffe and Stephenson (eds), Forecast Verification: A Practitioner's Guide in Atmospheric Science, 2nd ed., Wiley (definitions). <https://doi.org/10.1002/9781119960003.ch3>

</details>

### FAC2

<details>
<summary>Factor of Observations 2</summary>

**Factor of Observations 2 (FAC2).** Share of points whose observation-to-prediction ratio lies between 0.5 and 2.

- **Method:** `factor_of_observations2`
- **Formula:** (1 / N) \* count(0.5 \<= obs / pred \<= 2)
- **Range:** 0 to 1. Best value: 1. Units: fraction.
- **Example:** obs \[1, 2, 4\], pred \[3, 1, 2\] gives 0.667.
- **Needs:** values of 0 or more. A negative value triggers a MetricWarning.
- **Undefined (NaN with a MetricWarning) when:** never for finite data.
- **Notes:** A (0, 0) pair is a hit. A pair with a zero on one side only is a miss. A pair with a negative ratio is a miss. Chang and Hanna (2004) eq 6 use pred / obs from 0.5 to 2. That band is closed under inversion, so obs / pred gives the same count. With point\_weights the share is the sum of the weights of the hits, and the weights sum to 1 over the points used.
- **References:**
  - Chang and Hanna (2004). Air quality model performance evaluation. Meteorol. Atmos. Phys. 87:167-196. <https://doi.org/10.1007/s00703-003-0070-7>
  - International Atomic Energy Agency (2014). Atmospheric Dispersion in Nuclear Power Plant Siting and Emergency Planning. <https://www-pub.iaea.org/MTCD/Publications/PDF/TE-1738_web.pdf>

</details>

### FAE

<details>
<summary>Fractional Absolute Error</summary>

**Fractional Absolute Error (FAE).** Average of the per-point absolute fractional difference.

- **Method:** `fae`
- **Formula:** 2 \* mean(\|pred - obs\| / (pred + obs)), over the pairs that are not (0, 0).
- **Range:** 0 to 2 for values of 0 or more. With negative values the result can be negative, and a MetricWarning says so. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.273.
- **Needs:** values of 0 or more.
- **Undefined (NaN with a MetricWarning) when:** a pair has pred + obs = 0 with nonzero values, or every pair is (0, 0). If every pair is (0, 0), the predictions equal the observations and the result is 0. Extreme values also give NaN: sums or differences overflow near 1e308. With point\_weights a pair's sum or difference still overflows there, but the weighted mean of the ratios does not.
- **Names:** FE, fractional gross error.
- **Notes:** MFE uses the same formula, but it counts a (0, 0) pair as 0 and rejects negative values. With point\_weights the weights of the (0, 0) pairs are left out and the others are scaled to sum to 1.
- **References:**
  - Boylan and Russell (2006). PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models. <https://doi.org/10.1016/j.atmosenv.2005.09.087>

</details>

### FB

<details>
<summary>Fractional Bias</summary>

**Fractional Bias (FB).** Average of the per-point fractional difference, scaled to lie from -2 to 2 for values of 0 or more.

- **Method:** `fb`
- **Formula:** 2 \* mean((pred - obs) / (pred + obs)), over the pairs that are not (0, 0).
- **Range:** -2 to 2 for values of 0 or more. No bound with negative values, which also trigger a MetricWarning. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives -0.103.
- **Needs:** values of 0 or more.
- **Undefined (NaN with a MetricWarning) when:** a pair has pred + obs = 0 with a nonzero difference, or every pair is (0, 0). If every pair is (0, 0), the predictions equal the observations and the result is 0. Extreme values also give NaN: sums or differences overflow near 1e308. With point\_weights a pair's sum or difference still overflows there, but the weighted mean of the ratios does not.
- **Notes:** Positive means predictions are higher than observations. Chang and Hanna (2004) eq 1 uses a ratio of means and obs - pred. This function follows Yu et al. (2006) Table I. With point\_weights the (0, 0) pairs are left out and the weights of the others are scaled to sum to 1.
- **References:**
  - Chang and Hanna (2004). Air quality model performance evaluation. Meteorol. Atmos. Phys. 87:167-196. <https://doi.org/10.1007/s00703-003-0070-7>
  - Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34. <https://doi.org/10.1002/asl.125>

</details>

### FBCH

<details>
<summary>Fractional Bias of the Means</summary>

**Fractional Bias of the Means (FBCH).** Difference of the observation mean and the prediction mean, divided by half of their sum.

- **Method:** `fractional_bias_of_means`
- **Formula:** (mean(obs) - mean(pred)) / (0.5 \* (mean(obs) + mean(pred)))
- **Range:** -2 to 2 for values of 0 or more. No bound with negative values, which also trigger a MetricWarning. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.0833 (mean(obs) 6.25, mean(pred) 5.75).
- **Needs:** values of 0 or more, and means that do not sum to 0.
- **Undefined (NaN with a MetricWarning) when:** mean(obs) + mean(pred) is 0 (up to rounding). If the predictions equal the observations, the result is 0, also in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, FBCH is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], FBCH is -2. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Notes:** Positive means the model underpredicts (mean(obs) above mean(pred)). This is the sign of Chang and Hanna (2004). MFB and FB in this library use pred - obs, so their sign is the opposite. FB is also a different formula: it averages the pointwise ratio 2 \* (pred - obs) / (pred + obs), while this metric forms one ratio from the two means. Positive and negative errors can cancel in the means.
- **References:**
  - Chang and Hanna (2004). Air quality model performance evaluation. Meteorol. Atmos. Phys. 87:167-196, Eq. 1. <https://doi.org/10.1007/s00703-003-0070-7>
  - Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 35. <https://doi.org/10.1007/s44150-021-00015-8>

</details>

### FoM

<details>
<summary>Figure of Merit</summary>

**Figure of Merit (FoM).** Overlap between the observed and predicted amounts, as a percent of their union. Each value is treated as an area.

- **Method:** `figure_of_merit`
- **Formula:** 100 \* sum(overlap) / sum(overlap + missed + false), with overlap = min(obs, pred), missed = obs - overlap and false = pred - overlap. This equals 100 \* sum(min(obs, pred)) / sum(max(obs, pred)).
- **Range:** 0 to 100 for nonnegative data. Negative data can give values outside it, and a MetricWarning says so. Best value: 100. Units: percent.
- **Example:** obs \[2, 4\], pred \[4, 2\] gives 50.0 (overlap 4 over a union of 8).
- **Needs:** nonnegative values.
- **Undefined (NaN with a MetricWarning) when:** sum(max(obs, pred)) is 0. For nonnegative data this means all values are 0, where the predictions equal the observations and the result is 100 with a MetricWarning. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, FoM is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], FoM is 2e-306. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **References:**
  - Warner and coauthors (2004). User-Oriented Two-Dimensional Measure of Effectiveness for the Evaluation of Transport and Dispersion Models. J. Appl. Meteorol. 43:58-73. <https://doi.org/10.1175/1520-0450(2004)043<0058:UTMOEF>2.0.CO;2> (intersection-over-union Figure of Merit in Space).

</details>

### Gini

<details>
<summary>Gini Coefficient</summary>

**Gini Coefficient (Gini).** Ranking score. Sort the pairs by prediction, highest first, and measure how much of the total observation falls early in that order. Pairs with equal predictions share their observations equally. Without ties it is the unnormalized form of Ben Hamner's implementation.

- **Method:** `gini_coefficient`
- **Formula:** (1 / N) \* sum\_k (L\_k - k / N), where L\_k is the cumulative share of the observations in the first k pairs of that order. Within each block of equal predictions, every observation is first replaced by the mean observation of the block.
- **Range:** not 0 to 1. For nonnegative observations it lies between -(N - 1) / (2N) and +(N - 1) / (2N). Best value: none (no fixed ideal). A higher value means the predictions rank larger observations earlier. For a given set of observations, the highest value comes when the predictions rank the observations from highest to lowest. Units: none.
- **Example:** obs \[1, 2, 3\], pred \[1, 2, 3\] gives 0.1111, and pred \[3, 2, 1\] gives -0.1111.
- **Needs:** nonnegative observations, such as losses or counts, that do not sum to 0. Negative observations are accepted when the sum is not 0. The shares L\_k are then relative to a total that can be small or negative. They can leave 0 to 1, and the bound above does not hold.
- **Undefined (NaN with a MetricWarning) when:** the observations sum to 0 (up to rounding). Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, Gini is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e308, 1e308, 1\] and pred \[1, 2, 3\], Gini is -0.1667. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
- **Notes:** The mean over a block of equal predictions is the average score over all orders of the tied pairs, so the order of the rows changes the score only by rounding. Constant predictions give exactly 0 when the observations do not sum to 0. pred \[1, 1, 0\] gives 0.1667 for obs \[1, 0, 0\] and for obs \[0, 1, 0\], and pred \[1, 1, 1\] gives 0 for obs \[1, 2, 3\] and for obs \[3, 2, 1\].
- **References:**
  - Sen (1973). On Economic Inequality. Oxford University Press. <https://doi.org/10.1093/0198281935.001.0001>
  - Hamner, Metrics repository (2012), MATLAB gini.m. <https://github.com/benhamner/Metrics/blob/master/MATLAB/metrics/gini.m>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/GINI.html> (same unnormalized form).

</details>

### GMAE

<details>
<summary>Geometric Mean Absolute Error</summary>

**Geometric Mean Absolute Error (GMAE).** N-th root of the product of the absolute errors. It averages relative sizes of errors and large errors move it less than they move MAE.

- **Method:** `geometric_mean_absolute_error`
- **Formula:** (prod(\|obs - pred\|))^(1/N), computed as exp(mean(log\|obs - pred\|)). The result is 0 when any error is exactly 0.
- **Range:** 0 and above. Best value: 0. Units: same as the data.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 1.316 (the fourth root of 1 \* 1 \* 1 \* 3).
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data.
- **Notes:** One error of exactly 0 makes the product 0, so GMAE is 0 even when the other errors are large. Errors that are close to 0 pull the value toward 0 in the same way. GRMSE gives the same value. The geometric mean never exceeds the arithmetic mean, so GMAE is at most MAE. With point\_weights the mean of the logarithms is the weighted mean, so the value is exp(sum(w \* ln\|error\|)) with the weights summing to 1.
- **References:**
  - Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 10. <https://doi.org/10.1007/s44150-021-00015-8>

</details>

### GMB

<details>
<summary>Geometric Mean Bias</summary>

**Geometric Mean Bias (GMB).** Typical multiplicative bias, as the geometric mean of the ratio of prediction to observation.

- **Method:** `geometric_mean_bias`
- **Formula:** exp(mean(ln(pred / obs))), over the pairs where both values are above 0.
- **Range:** above 0, with no upper limit. Best value: 1. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.9.
- **Needs:** pairs where both values are above 0. A pair with a value of 0 or less is skipped, and a MetricWarning says how many were skipped.
- **Undefined (NaN with a MetricWarning) when:** no pair has both values above 0, or the ratio of a pair is too large to store. If the predictions equal the observations, the result is 1, also when no pair has both values above 0.
- **Notes:** Above 1 means over-prediction. Below 1 means under-prediction. Some air-dispersion sources reverse the ratio. With point\_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
- **References:**
  - International Atomic Energy Agency (2014). Atmospheric Dispersion in Nuclear Power Plant Siting and Emergency Planning. <https://www-pub.iaea.org/MTCD/Publications/PDF/TE-1738_web.pdf>

</details>

### GRMSE

<details>
<summary>Geometric Root Mean Squared Error</summary>

**Geometric Root Mean Squared Error (GRMSE).** The 2N-th root of the product of the squared errors. It is the geometric mean of the absolute errors.

- **Method:** `geometric_root_mean_squared_error`
- **Formula:** (prod((obs - pred)^2))^(1/(2N)), computed as exp(mean(log\|obs - pred\|)). The result is 0 when any error is exactly 0.
- **Range:** 0 and above. Best value: 0. Units: same as the data.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 1.316.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data.
- **Notes:** GRMSE equals GMAE exactly, because the 2N-th root of the product of E^2 is the N-th root of the product of \|E\|. One error of exactly 0 gives 0. Hyndman and Koehler (2006) note that Fildes (1992) used the name geometric root mean square error for a different measure, the geometric mean of relative absolute errors. With point\_weights the mean of the logarithms is the weighted mean, so the value is exp(sum(w \* ln\|error\|)) with the weights summing to 1.
- **References:**
  - Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 17. <https://doi.org/10.1007/s44150-021-00015-8>
  - Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688, Sect. 1. <https://doi.org/10.1016/j.ijforecast.2006.03.001>

</details>

### GTcriteria

<details>
<summary>Golbraikh-Tropsha Criteria</summary>

**Golbraikh-Tropsha criteria (GTcriteria).** The five statistics that Golbraikh and Tropsha use to judge a model on an external test set. y is the observation and y\~ the prediction. k and k' are the slopes of the lines y = k y\~ and y\~ = k' y through the origin. R0^2 and R0'^2 are the determination coefficients of those two lines.

- **Method:** `golbraikh_tropsha_criteria`
- **Formula (the components are named in the Returns line):**
  - R^2 = the squared Pearson correlation of y and y\~ (Eq. 4 squared)
  - k = sum(y y\~) / sum(y\~^2) (Eq. 5a)
  - k' = sum(y y\~) / sum(y^2) (Eq. 5b)
  - R0^2 = 1 - sum((y - k y\~)^2) / sum((y - mean(y))^2) (Eq. 6a, as written here)
  - R0'^2 = 1 - sum((y\~ - k' y)^2) / sum((y\~ - mean(y\~))^2) (Eq. 6b, as written here)
- **Returns:** the tuple (R^2, k, k', R0^2, R0'^2). Its components are numbered 0 to 4, and a single component is named with an index such as "GTcriteria\[1\]".
- **Range:** R^2 is 0 to 1. k and k' have no limits. R0^2 and R0'^2 are 1 or below, with no lower limit. Best value: (1, 1, 1, 1, 1). Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] give (0.6713, 1.0566, 0.8889, 0.6491, 0.6386). Here sum(y y\~) = 168, sum(y\~^2) = 159 and sum(y^2) = 189.
- **Needs:** observations and predictions that are not constant.
- **Undefined (NaN with a MetricWarning, only the affected components) when:** the observations are constant (R^2 and R0^2 are NaN). The predictions are constant (R^2 and R0'^2 are NaN). Every prediction is 0 (k and R0^2 are NaN). Every observation is 0 (k' and R0'^2 are NaN). A series about 1e-160 times smaller than the other has squares that round to 0, which gives the same NaN components as a constant or all-zero series. If the predictions equal the observations, the result is the best tuple, also in those cases.
- **Thresholds:** Golbraikh and Tropsha (2002, p. 273) and Golbraikh et al. (2003, Eqs. 11 to 15) call a model predictive when all of these hold. This function returns the five statistics and does not test them.
  - R^2 \> 0.6 (2003 Eq. 12).
  - (R^2 - R0^2) / R^2 \< 0.1 and 0.85 \<= k \<= 1.15 (2003 Eq. 13), or (R^2 - R0'^2) / R^2 \< 0.1 and 0.85 \<= k' \<= 1.15 (2003 Eq. 14).
  - \|R0^2 - R0'^2\| \< 0.3 (2003 Eq. 15, a weaker condition than the R0^2 close to R0'^2 of 2002).
  - q^2 \> 0.5 (2003 Eq. 11) is a leave-one-out cross-validation value from the training set. It needs the training set, so it is not computed here.
- **Notes:** Eq. 6a and 6b in the print are not consistent with the text and with Fig. 1 of Golbraikh and Tropsha (2002). Eq. 6a prints sum((y\~ - y\_r0)^2) / sum((y\~ - mean(y\~))^2) with y\_r0 = k y\~, which compares the predictions with k times themselves and never uses the observations. Eq. 6b prints the mirror form sum((y - y\~\_r0)^2) / sum((y - mean(y))^2) with y\~\_r0 = k' y. The fit y = k y\~ of Fig. 1a (observed against predicted, R0^2 = -3.3825) needs the observations as the fitted quantity. This function therefore uses the forms above: R0^2 compares y with k y\~ and R0'^2 compares y\~ with k' y. Golbraikh et al. (2003) describe R0^2 and R0'^2 with the two directions named the other way round. R0^2 can be far below 0, and then the threshold tests fail. All five values are unchanged when both series are multiplied by one number. Both series are divided by the largest absolute value first, so huge or tiny values do not overflow or underflow. Swapping the predictions and the observations swaps k with k' and R0^2 with R0'^2.
- **References:**
  - Golbraikh and Tropsha (2002). Beware of q2! Journal of Molecular Graphics and Modelling 20:269-276, Eqs. 4, 5a, 5b, 6a, 6b, p. 273. <https://doi.org/10.1016/S1093-3263(01)00123-1>
  - Golbraikh, Shen, Xiao, Xiao, Lee and Tropsha (2003). Rational selection of training and test sets for the development of validated QSAR models. Journal of Computer-Aided Molecular Design 17:241-253, Eqs. 11-15. <https://doi.org/10.1023/A:1025386326946>

</details>

### INE

<details>
<summary>Information and Noise Error</summary>

**Information and Noise Error (INE).** Splits the error of a forecast into the component along the observed anomaly (information error, IE) and the component at right angles to it (noise error, NE). An anomaly is the departure from a climatology, a reference state such as the long-term mean. IE grows when the forecast anomaly is too small or too large. NE grows with forecast variability that is unrelated to the observed anomaly. Optional point weights give the area-weighted form of the paper.

- **Method:** `information_noise`
- **Formula:** let x\_f = pred, x\_t = obs and x\_c = climatology (0 when None). Then d\_f = x\_f - x\_c and d\_t = x\_t - x\_c, each minus its own mean when subtract\_mean=True.
  - SDAF = sqrt(mean(d\_f^2)), SDAV = sqrt(mean(d\_t^2)), p = mean(d\_f \* d\_t)
  - ACC = p / (SDAF \* SDAV)
  - FI = p / SDAV^2 = ACC \* SDAF / SDAV
  - IE = \|1 - FI\| \* SDAV
  - NE = sqrt(mean((d\_f - FI \* d\_t)^2))
  - total = STDE = sqrt(mean((e - mean(e))^2)) with e = pred - obs, or the RMSE = sqrt(mean(e^2)) when subtract\_mean=False
- All means have equal weights 1/n and no Bessel correction. With weights, every mean is sum(w\_i x\_i) with w\_i normalised to sum 1 (Eq. A1-A12), including the means removed when subtract\_mean=True. The total is then sqrt(sum w\_i (e\_i - m)^2) with m = sum(w\_i e\_i), or sqrt(sum w\_i e\_i^2). The paper's Eq. A36 prints the STDE without the square inside the sum. The squared form keeps total^2 = IE^2 + NE^2.
- **Identity:** total^2 = IE^2 + NE^2. NE comes from the rejection vector d\_f - FI \* d\_t, not from this identity.
- **Returns:** the tuple (total, IE, NE, FI, ACC, SDAF / SDAV). FI is the forecast information and ACC is the anomaly correlation. With subtract\_mean=False, ACC is the uncentred cosine (RACC in the paper) and the total is the RMSE.
- **Range:** total, IE and NE are 0 and above. ACC is -1 to 1. FI is any real number. It is negative when ACC is negative and above 1 when the forecast anomaly is too large and well aligned. SDAF / SDAV is 0 and above. Best value: (0, 0, 0, 1, 1, 1). Units: total, IE and NE have the units of the data. FI, ACC and the ratio have none.
- **Example:** obs \[2, 2, 4, 4, 6\], pred \[1, 2, 3, 5, 4\] gives (1.0198, 0.4276, 0.9258, 0.7143, 0.7559, 0.9449).
- **Arguments:** climatology is None (default), a number, or an array. The array has the shape of the inputs or the same number of values flattened. It is given for the original inputs, before non-finite pairs are dropped, and must be finite at every kept point. subtract\_mean is True (default) or False. True removes the mean of each anomaly, as in Appendix A of the paper (ECMWF practice). weights is None (default, equal weights) or an array of finite, non-negative real numbers with the shape of the inputs or the same number of values flattened. It is given for the original inputs and cut to the kept pairs. A single number, a boolean, complex or string array, a wrong size, a NaN, infinity or negative value at a kept point, and weights that sum to 0 at the kept points raise ValueError.
- **Needs:** optional climatology and weights. subtract\_mean=False needs a climatology and raises ValueError without one, because uncentred values depend on the zero point of the unit. Pairs with a NaN or an infinity are dropped.
- **Undefined (NaN with a MetricWarning) when:** the observed anomaly is 0 or negligible, which includes a single point and constant observations. All six values are NaN. Negligible means SDAV is at or below 1e-12 times max(1, C), where the data are divided by their largest absolute value and C is the largest absolute climatology on that scale (after its mean is removed when subtract\_mean=True). ACC alone is NaN when SDAF is at or below the same bound. If the predictions equal the observations, the result is the best value.
- **Names:** this is the Bonavita and Geer (2026) convention. Their forecast information (FI) is the signed square root of the FI of Feng et al. (2024). Their NE differs from the forecast noise FN of Feng et al., which is FN = r.r / a\_t^2.
- **Notes:** With point\_weights on the data and no weights argument, INE uses the point\_weights as its weights and gives the same values, up to rounding, as the weights argument with the same numbers. Passing both raises ValueError. A pair with point weight 0 is removed before climatology is cut to the kept pairs. Weights are area weights such as cos(latitude) per grid point in the paper. Only the ratios matter, because the weights are scaled to sum 1. FI is then the weighted least-squares slope. A point with weight 0 does not count. Flattening a 2-D field gives one pooled score, not the paper's average of per-forecast scores (Eq. A13-A18). These weights belong to INE per point and are unrelated to rank(weights=...), which weights metrics.
  - With equal weights, climatology=None (or a constant climatology) and subtract\_mean=True, FI equals the slope of the least-squares fit of pred on obs. IE^2 equals the 'amplitude' component of error\_sources. NE^2 equals its 'nonlinearity' plus 'scatter' components at lag 0 (error\_metrics/diagnose.py). This equivalence holds only for equal weights.
  - Adding the same constant to pred, obs and climatology leaves the six values unchanged. Multiplying all three by a positive factor multiplies total, IE and NE by it and leaves FI, ACC and the ratio unchanged.
- **References:**
  - Bonavita and Geer (2026). Forecast verification using information and noise. Quarterly Journal of the Royal Meteorological Society 152:e70109, Eq. 1-15 and Appendix A (A1-A12 for the weights). <https://doi.org/10.1002/qj.70109>
  - Feng, Toth, Zhang and Pena (2024). Ensemble forecasting: a foray of dynamics into the realm of statistics. Quarterly Journal of the Royal Meteorological Society 150(762):2537-2560. Bonavita and Geer revise its forecast information and forecast noise scores. <https://doi.org/10.1002/qj.4745>

</details>

### IQR

<details>
<summary>Interquartile Range</summary>

**Interquartile Range (IQR).** Spread of the middle half of the observations, from the 25th to the 75th percentile. It ignores the prediction values, but drops any observation whose paired prediction is NaN or infinite.

- **Method:** `IQR`
- **Formula:** percentile(obs, 75) - percentile(obs, 25), with linear interpolation between ranks.
- **Range:** 0 and above. Best value: none (descriptive statistic). Units: same as the data.
- **Example:** obs \[1, 2, 3, 4, 5\] gives 2.0 (the quartiles are 2 and 4).
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Extreme values give NaN: sums overflow near 1e308.
- **Notes:** Other interpolation methods give different values for small samples.
- **References:**
  - NumPy developers (2026). numpy.percentile documentation. <https://numpy.org/doc/stable/reference/generated/numpy.percentile.html>

</details>

### iqRMSE

<details>
<summary>Inter-Quartile RMSE</summary>

**Inter-Quartile RMSE (iqRMSE).** RMSE divided by the inter-quartile range (IQR) of the observations.

- **Method:** `interquartile_rmse`
- **Formula:** RMSE / (Q75(obs) - Q25(obs)), with linearly interpolated percentiles.
- **Range:** 0 and above. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.365.
- **Needs:** observations whose IQR is not 0.
- **Undefined (NaN with a MetricWarning) when:** the IQR of the observations is 0, which includes a single point. If the predictions equal the observations, the result is 0 even in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, iqRMSE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], iqRMSE is 0.1. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
- **References:**
  - No paper read here defines iqRMSE.
  - metrica R package vignette, which defines iqRMSE as RMSE normalized by the interquartile range length (between percentiles 25th and 75th) and cites no paper for it. <https://cran.r-project.org/web/packages/metrica/vignettes/available_metrics_regression.html>
  - Correndo, metrica R package. <https://adriancorrendo.github.io/metrica/>
  - HydroErr nrmse\_iqr, same formula RMSE / (Q3 - Q1). <https://hydroerr.readthedocs.io/en/stable/api/HydroErr.HydroErr.nrmse_iqr.html>
  - Pontius, Thontteh and Chen (2008). Components of information for multiple resolution comparison between maps that share a real variable. Environmental and Ecological Statistics 15:111-142. <https://doi.org/10.1007/s10651-007-0043-y> (cited by HydroErr; full text not read).
  - Correndo and coauthors (2021). Revisiting linear regression to test agreement in continuous predicted-observed datasets. Agricultural Systems 192:103194. <https://doi.org/10.1016/j.agsy.2021.103194> (closed access; full text not read; the metrica vignette does not cite it for iqRMSE).

</details>

### KendallTau

<details>
<summary>Kendall Tau Correlation</summary>

**Kendall Tau Correlation (KendallTau).** Agreement between the order of the predictions and the order of the observations, from pair counts.

- **Method:** `kendall_tau`
- **Formula:** tau-b = (C - D) / sqrt((C + D + Tp) \* (C + D + To)), over all pairs of points. C is the number of concordant pairs (both series order the pair the same way), D the number of discordant pairs, Tp the pairs tied only in pred, To the pairs tied only in obs. Computed with scipy.stats.kendalltau (variant "b"). With no ties this is (C - D) / (N \* (N - 1) / 2).
- **Range:** -1 to 1. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.6667 (5 concordant pairs, 1 discordant pair, 6 pairs).
- **Undefined (NaN with a MetricWarning) when:** there is only 1 point or either series is entirely tied. If pred equals obs exactly, the result is 1 even for constant series.
- **References:**
  - Kendall, M. G. (1938). A New Measure of Rank Correlation. <https://doi.org/10.1093/biomet/30.1-2.81>
  - SciPy maintainers (undated). scipy.stats.kendalltau. <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html>

</details>

### KGE

<details>
<summary>Kling-Gupta Efficiency</summary>

**Kling-Gupta Efficiency, 2009 form (KGE).** Distance from the ideal point (r, alpha, beta) = (1, 1, 1). It combines correlation, variability ratio and bias ratio.

- **Method:** `kling_gupta_efficiency`
- **Formula:** 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2), with r the Pearson correlation, alpha = std(pred) / std(obs), beta = mean(pred) / mean(obs).
- **Returns:** the tuple (KGE, r, alpha, beta). KGE is the score, r the Pearson correlation, alpha the ratio of standard deviations, beta the ratio of means.
- **Range:** the score is 1 or below, with no lower limit. Best value: 1 for the score, (1, 1, 1, 1) for the tuple. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives (0.6223, 0.8315, 1.3229, 1.1).
- **Undefined (NaN with a MetricWarning) when:** there is only 1 point, either series is constant, or the observation mean is 0. If pred equals obs exactly, the result is (1, 1, 1, 1) even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, KGE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], KGE is (0.9004, 0.9979, 0.9018, 1.017). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** RED is 1 - KGE. KGE2012 is the 2012 form.
- **References:**
  - Gupta, Kling, Yilmaz and Martinez (2009). Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. <https://doi.org/10.1016/j.jhydrol.2009.08.003>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/KGE.html> (its KGE is the 2012 form, which is KGE2012 here, not this one).

</details>

### KGE2012

<details>
<summary>Modified Kling-Gupta Efficiency</summary>

**Modified Kling-Gupta Efficiency, 2012 form (KGE2012).** Like KGE, but the variability term compares coefficients of variation (std / mean) instead of standard deviations, so it does not depend on the bias ratio.

- **Method:** `modified_kling_gupta_efficiency`
- **Formula:** 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2), with r the Pearson correlation, alpha = (std(pred) / mean(pred)) / (std(obs) / mean(obs)), beta = mean(pred) / mean(obs).
- **Returns:** the tuple (KGE2012, r, alpha, beta). KGE2012 is the score, r the Pearson correlation, alpha the ratio of coefficients of variation, beta the ratio of means.
- **Range:** the score is 1 or below, with no lower limit. Best value: 1 for the score, (1, 1, 1, 1) for the tuple. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives (0.7182, 0.8315, 1.2026, 1.1).
- **Undefined (NaN with a MetricWarning) when:** there is only 1 point, either series is constant, or either mean is 0. If pred equals obs exactly, the result is (1, 1, 1, 1) even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, KGE2012 is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], KGE2012 is (0.8858, 0.9979, 0.8871, 1.017). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** The paper calls alpha gamma.
- **References:**
  - Kling, Fuchs and Paulin (2012). Runoff conditions in the upper Danube basin under an ensemble of climate change scenarios. <https://doi.org/10.1016/j.jhydrol.2012.01.011>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/KGE.html> (same formula; permetrics calls it KGE).

</details>

### KGEdp

<details>
<summary>Kling-Gupta Efficiency Double Prime</summary>

**Kling-Gupta Efficiency Double Prime (KGEdp).** Like KGE, but the bias term is the mean difference divided by the observation standard deviation. It stays defined when the observation mean is 0.

- **Method:** `kling_gupta_efficiency_double_prime`
- **Formula:** 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + beta\_n^2), with r the Pearson correlation, alpha = std(pred) / std(obs), beta\_n = (mean(pred) - mean(obs)) / std(obs).
- **Returns:** the tuple (KGEdp, r, alpha, beta\_n). KGEdp is the score, r the Pearson correlation, alpha the ratio of standard deviations, beta\_n the normalized bias. beta\_n enters the distance as beta\_n^2 because its ideal value is 0.
- **Range:** the score is 1 or below, with no lower limit. Best value: 1 for the score, (1, 1, 1, 0) for the tuple. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives (0.5726, 0.8315, 1.3229, 0.2236).
- **Undefined (NaN with a MetricWarning) when:** there is only 1 point or either series is constant. If pred equals obs exactly, the result is (1, 1, 1, 0) even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, KGEdp is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], KGEdp is (0.8937, 0.9979, 0.9018, 0.04082). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **References:**
  - Tang, Clark and Papalexiou (2021). SC-Earth: A Station-Based Serially Complete Earth Dataset from 1950 to 2019. <https://doi.org/10.1175/JCLI-D-21-0067.1>

</details>

### KLD

<details>
<summary>Kullback-Leibler Divergence</summary>

**Kullback-Leibler Divergence (KLD).** Information lost when the predictions stand in for the observations, after both series are turned into probability distributions. P is the distribution of the observations and Q is the distribution of the predictions. The divergence is the sum of P \* ln(P / Q). It is 0 only when the two are equal.

- **Method:** `kullback_leibler_divergence`
- **Formula:** sum(P \* ln(P / Q)), with P = \|obs\| / sum(\|obs\|) and Q = \|pred\| / sum(\|pred\|).
- **Range:** 0 and above. Best value: 0. Units: none (natural logarithm, so nats).
- **Example:** obs \[1, 3\], pred \[2, 2\] gives 0.1308.
- **Undefined (NaN with a MetricWarning) when:** all observations are 0, all predictions are 0, or an observation is nonzero where the prediction is 0. If both series are all 0, the predictions equal the observations, and the result is 0 with a MetricWarning. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, KLD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], KLD is 0.001332. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
- **Notes:** It is not symmetric. Signs are discarded, and a MetricWarning says so when any value is negative. When both series are constant and nonzero, the result is 0.
- **References:**
  - Kullback and Leibler (1951). On information and sufficiency. Annals of Mathematical Statistics 22:79-86. <https://doi.org/10.1214/aoms/1177729694>
  - SciPy developers (2026). scipy.special.rel\_entr documentation (elementwise x \* log(x / y) and its boundary cases). <https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.rel_entr.html>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/KLD.html> (permetrics uses the raw arrays and log base 2; this library normalizes each series and uses the natural log).

</details>

### KSdecomposition

<details>
<summary>Kobayashi-Salam MSD Decomposition</summary>

**Kobayashi-Salam MSD Decomposition (KSdecomposition).** Splits the mean squared deviation (MSD) between predictions and observations into three additive components. The components are the squared bias (SB), the squared difference between the standard deviations (SDSD) and the lack of positive correlation weighted by the standard deviations (LCS). The tuple also gives each component's share of the MSD.

- **Method:** `kobayashi_salam_decomposition`
- **Formula:** MSD = SB + SDSD + LCS, with s = predictions, m = observations (eq 24) and
  - MSD = mean((s - m)^2)
  - SB = (mean(s) - mean(m))^2
  - SDSD = (SD\_s - SD\_m)^2
  - LCS = 2 \* SD\_s \* SD\_m \* (1 - r) = 2 \* (SD\_s \* SD\_m - cov(s, m))
- SD and cov are population values (divide by N), as the paper defines them (eq 17-19), and r = cov / (SD\_s \* SD\_m). LCS is computed from the covariance. This equals the paper's form whenever r is defined, and it stays defined when a series is constant.
- **Returns:** the tuple (MSD, SB, SDSD, LCS, SB/MSD, SDSD/MSD, LCS/MSD). The last three are each component's share of the MSD, as in Gupta et al. (2009) eq 6. The three shares add up to 1, and are all 0 when the MSD is 0.
- **Range:** MSD, SB, SDSD and LCS are 0 and above. Each share is 0 to 1. Best value: (0, 0, 0, 0, 0, 0, 0). Units: squared data units for the first four, none for the shares.
- **Example:** obs \[2, 2, 4, 4, 6\], pred \[1, 2, 3, 5, 4\] gives (1.4, 0.36, 0.0068, 1.0332, 0.2571, 0.0049, 0.738).
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Constant series and a single point are defined. Extreme values give NaN for a squared-unit component whose true value is above about 1.8e308 or below about 5e-324, which does not fit in a float.
- **Notes:** LCS is 0 whenever either standard deviation is 0, so the correlation itself is not needed. SB + SDSD equals the MLA of SMAdecomposition and LCS equals its MLP. This method gives SB and SDSD separately. Values are scaled by the largest absolute value first, so the three shares stay exact at any scale, while the four squared-unit components are NaN for extreme values.
- **References:**
  - Kobayashi and Salam (2000). Comparing simulated and measured values using mean squared deviation and its components. Agronomy Journal 92(2):345-352, eq 13, 15, 17-19, 21, 22 and 24. <https://doi.org/10.2134/agronj2000.922345x>
  - Gupta, Kling, Yilmaz and Martinez (2009). Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. <https://doi.org/10.1016/j.jhydrol.2009.08.003>, eq 5-6.

</details>

### KSI

<details>
<summary>Kolmogorov-Smirnov Test Integral</summary>

**Kolmogorov-Smirnov Test Integral (KSI).** Area between the empirical cumulative distribution functions (ECDF) of the observations and the predictions. The ECDF at x is the share of values at or below x. KSI compares the two distributions and ignores which prediction pairs with which observation.

- **Method:** `ksi`
- **Formula:** sum(D \* dx), with D(x) = \|F\_obs(x) - F\_pred(x)\| at the sorted values of both series pooled together. Each gap dx between neighbouring pooled values is weighted by D at its left end. With normed=True the result is 100 \* KSI / Ac, with Ac = 1.63 / sqrt(N) \* (x\_max - x\_min) (Gueymard 2014, eq 12-14). N is the number of pairs. With normed=False the result is the raw area.
- **Range:** 0 and above. Best value: 0. Units: percent of Ac when normed=True, data units when normed=False.
- **Example:** obs \[1, 2, 3, 4\], pred \[1, 2, 3, 10\] gives 20.45, and 1.5 with normed=False.
- **Arguments:** normed, True or False (default True). Any other value raises ValueError.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. If all values are equal, the predictions equal the observations, and the result is 0 with a MetricWarning. With normed=True, extreme values give NaN: sums overflow near 1e308.
- **Notes:** CPI uses the raw form (normed=False).
- **References:**
  - Espinar and coauthors (2009). Analysis of different comparison parameters applied to solar radiation data from satellite and German radiometric stations. Solar Energy 83:118-125. <https://doi.org/10.1016/j.solener.2008.07.009>
  - Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 12-14. <https://doi.org/10.1016/j.rser.2014.07.117>
  - Solar Forecast Arbiter (2020). Solar Forecast Arbiter core 1.0.1, solarforecastarbiter/metrics/deterministic.py, kolmogorov\_smirnov\_integral (MIT license). <https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html>

</details>

### lambda

<details>
<summary>Duveiller Agreement Coefficient</summary>

**Duveiller Agreement Coefficient (lambda).** Symmetric agreement index between the predictions and the observations. It equals Lin's concordance coefficient (LCCC) when the covariance is not negative, and is 0 when the covariance is negative.

- **Method:** `duveiller_agreement_coefficient`
- **Formula (eq 13 to 15, per-N form):** 1 - MSE / (var(obs) + var(pred) + (mean(obs) - mean(pred))^2 + kappa), with kappa = 0 if cov(obs, pred) \>= 0 and kappa = 2 \* \|cov(obs, pred)\| otherwise. MSE is mean((pred - obs)^2). Var and cov are population (divisor N) moments.
- **Range:** 0 to 1. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.7857.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Two constant series with different values give 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, lambda is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], lambda is 0.9917. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** When cov \< 0, MSE equals the denominator exactly, so lambda is 0.
- **References:**
  - Duveiller, Fasbender, and Meroni (2016). Revisiting the concept of a symmetric index of agreement for continuous datasets. Scientific Reports 6:19401. <https://doi.org/10.1038/srep19401>
  - Duveiller, Fasbender, and Meroni (2022). Author Correction: Revisiting the concept of a symmetric index of agreement for continuous datasets. Scientific Reports 12. It corrects the kappa equation: kappa is not divided by the sample size. <https://doi.org/10.1038/s41598-022-23771-z>

</details>

### LCCC

<details>
<summary>Lin's Concordance Correlation</summary>

**Lin's Concordance Correlation Coefficient (LCCC).** Agreement between the predictions and the observations along the 1:1 line. It drops when the means differ, the spreads differ, or the correlation is low.

- **Method:** `lccc`
- **Formula:** 2 \* cov(pred, obs) / (var(pred) + var(obs) + (mean(pred) - mean(obs))^2), using population (divisor N) moments.
- **Range:** -1 to 1. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.7857.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Two constant series with different values give 0, not NaN. If pred equals obs exactly, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, LCCC is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], LCCC is 0.9917. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** Lambda has the same value when the covariance is not negative. For a negative covariance, lambda is 0 and LCCC is negative.
- **References:**
  - Lin, L. I-K. (1989). A Concordance Correlation Coefficient to Evaluate Reproducibility. <https://doi.org/10.2307/2532051>

</details>

### LCE

<details>
<summary>Legates Coefficient of Efficiency</summary>

**Legates Coefficient of Efficiency (LCE).** Absolute-error version of NSE. It compares the total absolute error with that of always predicting the observation mean.

- **Method:** `legates_coefficient_of_efficiency`
- **Formula:** 1 - sum(\|pred - obs\|) / sum(\|obs - mean(obs)\|)
- **Range:** 1 or below, with no lower limit. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.25.
- **Undefined (NaN with a MetricWarning) when:** the observations are constant. If pred equals obs exactly, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, LCE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], LCE is -1e308. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Names:** E1.
- **Notes:** Equals 1 - RAE. Lee and Choi (2022) use the name LCE for a different metric, which is LCEf here.
- **References:**
  - Legates and McCabe (1999). Evaluating the use of goodness-of-fit measures in hydrologic and hydroclimatic model validation. <https://doi.org/10.1029/1998WR900018>

</details>

### LCEf

<details>
<summary>Least-squares Combined Efficiency</summary>

**Least-squares Combined Efficiency (LCEf).** Distance from the ideal point using both the forward slope r \* alpha and the reverse slope r / alpha, so over- and underestimated variability count alike.

- **Method:** `least_squares_combined_efficiency`
- **Formula:** 1 - sqrt((r \* alpha - 1)^2 + (r / alpha - 1)^2 + (beta - 1)^2), with r the Pearson correlation, alpha = std(pred) / std(obs), beta = mean(pred) / mean(obs).
- **Returns:** the tuple (LCEf, r, alpha, beta, r \* alpha, r / alpha). LCEf is the score, r the Pearson correlation, alpha the ratio of standard deviations, beta the ratio of means, r \* alpha the forward slope, r / alpha the reverse slope.
- **Range:** the score is 1 or below, with no lower limit. Best value: 1 for the score, (1, 1, 1, 1, 1, 1) for the tuple. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives (0.6026, 0.8315, 1.3229, 1.1, 1.1, 0.6286).
- **Undefined (NaN with a MetricWarning) when:** there is only 1 point, either series is constant, or the observation mean is 0. If pred equals obs exactly, the result is (1, 1, 1, 1, 1, 1) even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, LCEf is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], LCEf starts with 0.8529, 0.9979, 0.9018. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Names:** LCE in the paper. The abbreviation LCEf avoids a clash with the Legates metric LCE.
- **References:**
  - Lee and Choi (2022). A rebalanced performance criterion for hydrological model calibration. <https://doi.org/10.1016/j.jhydrol.2021.127372>

</details>

### LME

<details>
<summary>Liu Model Efficiency</summary>

**Liu Model Efficiency (LME).** Distance from the ideal point, where the correlation and the variability ratio merge into one slope term r \* alpha.

- **Method:** `liu_model_efficiency`
- **Formula:** 1 - sqrt((r \* alpha - 1)^2 + (beta - 1)^2), with r the Pearson correlation, alpha = std(pred) / std(obs), beta = mean(pred) / mean(obs).
- **Returns:** the tuple (LME, r, alpha, beta, r \* alpha). LME is the score, r the Pearson correlation, alpha the ratio of standard deviations, beta the ratio of means, r \* alpha the slope term.
- **Range:** the score is 1 or below, with no lower limit. Best value: 1 for the score, (1, 1, 1, 1, 1) for the tuple. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives (0.8586, 0.8315, 1.3229, 1.1, 1.1).
- **Undefined (NaN with a MetricWarning) when:** there is only 1 point, either series is constant, or the observation mean is 0. If pred equals obs exactly, the result is (1, 1, 1, 1, 1) even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, LME is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], LME starts with 0.8986, 0.9979, 0.9018. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **References:**
  - Liu (2020). A rational performance criterion for hydrological model. <https://doi.org/10.1016/j.jhydrol.2020.125488>

</details>

### MAAPE

<details>
<summary>Mean Arctangent Absolute Percentage Error</summary>

**Mean Arctangent Absolute Percentage Error (MAAPE).** Average of the arctangent of the absolute percentage error. The arctangent keeps each term finite when an observation is 0 or small.

- **Method:** `mean_arctangent_absolute_percentage_error`
- **Formula:** mean(arctan(\|pred - obs\| / \|obs\|)). A pair with obs = 0 and pred != 0 contributes pi / 2. A (0, 0) pair contributes 0. With point\_weights the mean is the weighted mean.
- **Range:** 0 to pi / 2 (about 1.571). Best value: 0. Units: radians.
- **Example:** obs \[0, 2, 4\], pred \[1, 2, 3\] gives 0.605, where the pair with obs = 0 contributes pi / 2.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Extreme values give NaN: differences overflow near 1e308, for example pred 1e308 with obs -1e308.
- **References:**
  - Kim and Kim (2016). A new metric of absolute percentage error for intermittent demand forecasts. <https://doi.org/10.1016/j.ijforecast.2015.12.003>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/MAAPE.html> (same formula; this library follows the permetrics code).

</details>

### MAD

<details>
<summary>Mean Absolute Difference</summary>

**Mean Absolute Difference (MAD).** Mean absolute error as a percent of the observation mean. Some papers report MAD in data units. This metric is relative.

- **Method:** `mean_absolute_difference`
- **Formula:** 100 \* mean(\|pred - obs\|) / mean(obs)
- **Range:** 0 and above when the observation mean is positive. Negative when the observation mean is negative, and a MetricWarning says so. Best value: 0. Units: percent of the observation mean.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 24.
- **Needs:** an observation mean that is not 0.
- **Undefined (NaN with a MetricWarning) when:** the observation mean is 0 (up to rounding). If the predictions equal the observations, the result is 0, also when the mean is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MAD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e308, 1e308, 1\] and pred \[1, 2, 3\], MAD is 100. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Notes:** The denominator is the signed mean, not its absolute value. MAD also abbreviates median absolute deviation, which this metric is not. Gueymard (2014) eq 3 prints no 1/N. This library uses the mean.
- **References:**
  - NIST/SEMATECH (2012). Motivation: How do we Construct a Goodness-of-fit Metric for a Model? <https://www.itl.nist.gov/div898/handbook/pri/section5/pri5992.htm>
  - Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 3. <https://doi.org/10.1016/j.rser.2014.07.117>

</details>

### MAE

<details>
<summary>Mean Absolute Error</summary>

**Mean Absolute Error (MAE).** Average size of the difference between predictions and observations, ignoring direction.

- **Method:** `mean_absolute_error`
- **Formula:** mean(\|pred - obs\|)
- **Range:** 0 and above. Best value: 0. Units: same as the data.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 1.5.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MAE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], MAE is 6.667e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Notes:** MAGE and CRPS use the same formula and give the same value.
- **References:**
  - scikit-learn maintainers (undated). Metrics and scoring: Mean absolute error. <https://scikit-learn.org/stable/modules/model_evaluation.html#mean-absolute-error>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/MAE.html> (same formula).

</details>

### MAEdecomposition

<details>
<summary>MAE Decomposition</summary>

**MAE Decomposition (MAEdecomposition).** Splits the mean absolute error (MAE) into three components: the overall bias, the proportionality error (the slope of the predictions on the observations is not 1) and the unsystematic scatter around the regression line. Each point's absolute error is shared among the three sources in proportion to the size of each source at that point. The three components add up to the MAE. It is the absolute-error counterpart of MSEsystematic.

- **Method:** `mae_decomposition`
- **Formula:** MAE = MAE\_b + MAE\_p + MAE\_u, with P\_hat = a + s \* O the least-squares fit of the predictions on the observations, MBE = mean(P) - mean(O), and per point
  - b = \|MBE\|, p\_i = \|P\_hat\_i - MBE - O\_i\|, u\_i = \|P\_i - P\_hat\_i\|
  - MAE\_x = (1 / N) \* sum\_i \[w\_i / (b + p\_i + u\_i)\] \* \|P\_i - O\_i\|, with w = b, p\_i, u\_i for x = b, p, u.
- N is the total number of pairs. A point with b + p\_i + u\_i = 0 has error 0 and is left out of the sums, as the paper states. With point\_weights every (1 / N) sum is the weighted mean sum(w\_i x\_i) over all pairs (a point left out counts as 0), the means in MBE are weighted means, and P\_hat is the weighted least-squares fit.
- **Returns:** the tuple (MAE, MAE\_b, MAE\_p, MAE\_u).
- **Range:** each component is 0 and above. Best value: (0, 0, 0, 0). Units: data units.
- **Example:** obs \[2, 2, 4, 4, 6\], pred \[1, 2, 3, 5, 4\] gives (1.0, 0.3521, 0.2172, 0.4307).
- **Undefined (NaN with a MetricWarning) when:** there are fewer than 2 points, or the observations are constant (the slope of the predictions on the observations is undefined). All four values are NaN. If the predictions equal the observations, the result is (0, 0, 0, 0) even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MAEdecomposition is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], MAEdecomposition is (1e199, 2.444e198, 4e198, 3.556e198). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** The authors' S1 File R and Matlab code does not leave out a point with b + p\_i + u\_i = 0 and returns NaN in that case.
- **References:**
  - Robeson and Willmott (2023). Decomposition of the mean absolute error (MAE) into systematic and unsystematic components. PLoS ONE 18(2):e0279774, eq 8-17. <https://doi.org/10.1371/journal.pone.0279774>
  - Robeson and Willmott (2023). S1 File, R and Matlab functions. <https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0279774.s001>

</details>

### MAGE

<details>
<summary>Mean Absolute Gross Error</summary>

**Mean Absolute Gross Error (MAGE).** Average absolute difference, in data units.

- **Method:** `mean_absolute_gross_error`
- **Formula:** mean(\|pred - obs\|)
- **Range:** 0 and above. Best value: 0. Units: same as the data.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 1.5.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MAGE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], MAGE is 6.667e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Notes:** MAE and CRPS use the same formula and give the same value. MNAE divides each error by the observation instead.
- **References:**
  - Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34, Table I. <https://doi.org/10.1002/asl.125>
  - U.S. EPA (2002). Meteorological Model Evaluation Protocol. <https://www.epa.gov/sites/default/files/2020-10/documents/tesche_2002_evaluation_protocol.pdf>

</details>

### MAPE

<details>
<summary>Mean Absolute Percentage Error</summary>

**Mean Absolute Percentage Error (MAPE).** Average size of the error as a percent of the observed value.

- **Method:** `mean_absolute_percentage_error`
- **Formula:** 100 \* mean(\|pred - obs\| / \|obs\|), over the pairs where obs is not 0.
- **Range:** 0 and above. Best value: 0. Units: percent.
- **Example:** obs \[0, 2, 4\], pred \[1, 2, 3\] gives 12.5, and the pair with obs = 0 is skipped.
- **Needs:** observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
- **Undefined (NaN with a MetricWarning) when:** every observation is 0. If the predictions are also all 0, the result is 0. Extreme values also give NaN: sums overflow near 1e308. With point\_weights the weighted mean of the ratios is used and does not overflow there.
- **Notes:** Over-prediction has no upper limit. For positive observations and predictions of 0 or more, under-prediction stops at 100 percent. RE and MNAE give the same value divided by 100. With point\_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
- **References:**
  - Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688. <https://doi.org/10.1016/j.ijforecast.2006.03.001>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/MAPE.html> (same formula; this library follows its docs page and reports percent).

</details>

### MASE

<details>
<summary>Mean Absolute Scaled Error</summary>

**Mean Absolute Scaled Error (MASE).** Mean absolute error divided by the mean absolute change of the observations over a lag of m steps.

- **Method:** `mean_absolute_scaled_error`
- **Formula:** mean(\|obs\_t - pred\_t\|) / mean(\|obs\_t - obs\_(t-m)\|), where the scale averages over t = m+1..N of the evaluated series itself, not a training series.
- **Range:** 0 and above. Best value: 0. Units: none.
- **Example:** obs \[1, 3, 3, 5\], pred \[1, 2, 3, 4\] with the default m = 1 gives 0.375.
- **Arguments:** m, the lag in steps, an integer 1 or more (default 1). Use the season length for seasonal data. Other values raise ValueError.
- **Needs:** values in time order and evenly spaced.
- **Undefined (NaN with a MetricWarning) when:** N \<= m, or every observation equals the observation m steps before. If the predictions equal the observations, the result is 0 even in those cases. Extreme values also give NaN when a pair's difference, or the change between two observations m steps apart, overflows near 1e308, for example obs 1e308 and -1e308 in consecutive steps. A large sum of absolute errors or changes alone does not: pred \[1e308, 1e308, 1\] with obs \[1, 2, 3\] gives about 6.67e307. A ratio beyond the float range gives NaN with "the result overflows".
- **Notes:** Pairs with a NaN or infinite value are removed first, and a MetricWarning says so. Inner gaps make the time steps uneven.
- **References:**
  - Hyndman and Koehler (2006). Another look at measures of forecast accuracy. Int. J. Forecast. 22:679-688. <https://doi.org/10.1016/j.ijforecast.2006.03.001>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/MASE.html> (same formula and scaling with the evaluation series).

</details>

### MB

<details>
<summary>Mean Bias</summary>

**Mean Bias (MB).** Average signed difference between the predictions and the observations.

- **Method:** `mean_bias`
- **Formula:** mean(pred - obs), which equals mean(pred) - mean(obs). MB averages the differences of the pairs, so two huge and nearly equal means do not cancel and leave their rounding error.
- **Range:** any real number. Best value: 0. Units: same as the data.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives -0.5.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a pair's difference, or the sum of the differences, overflows, MB is taken from the two means. When a sum, a sum of squares or a product of two sums overflows, MB is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], MB is 6.667e307. NaN can remain when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Notes:** Positive means predictions are higher than observations. Some fields subtract the other way (obs - pred), which flips the sign. MB divides math.fsum of the predictions and the negated observations, a sum rounded once, by n in two cases. In the first, the largest \|pred - obs\| is more than 2^20 (about 1e6) times \|mean(pred - obs)\|, so the rounding error of that difference is a large share of the mean. Predictions \[1e16, 42, -1e16\] against observations \[0, 1, 0\] give 13.666666666666666, where the float mean is 13.333333333333334. Predictions \[1.125899906842624e16, 24, -1.125899906842624e16\] against observations \[1, 1, 1\] give 7.0, where the float mean is 8.0. In the second case, \|sum(pred - obs)\| \<= (n + 1) eps sum\|pred - obs\| (eps = 2.2e-16), so the float sum of the differences can be pure rounding error. Predictions \[1e16, 1, 1, -1e16\] against observations \[1, 1, 1, 1\] give -0.5, where the float sum is 0. Both cases apply without point\_weights and with equal weights. With unequal point\_weights the products of weight and difference round, so MB stays the weighted float mean.
- **References:**
  - U.S. Environmental Protection Agency (2009). Reassessment of the Interagency Workgroup on Air Quality Modeling Phase 2 Summary Report. <https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P1004TD4.TXT>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/MBE.html> (same formula and sign; permetrics calls it MBE).

</details>

### MBD

<details>
<summary>Mean Bias Difference</summary>

**Mean Bias Difference (MBD).** Mean signed error as a percent of the observation mean. Unqualified MBD in the literature is often in data units. This metric is relative.

- **Method:** `mean_bias_difference`
- **Formula:** 100 \* mean(pred - obs) / mean(obs)
- **Range:** any real number. Best value: 0. Units: percent of the observation mean.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives -8.
- **Needs:** an observation mean that is not 0.
- **Undefined (NaN with a MetricWarning) when:** the observation mean is 0 (up to rounding). If the predictions equal the observations, the result is 0, also when the mean is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MBD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e308, 1e308, 1\] and pred \[1, 2, 3\], MBD is -100. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Notes:** Positive means predictions are higher when the observation mean is positive. A negative observation mean reverses the sign. Some sources use obs - pred. CRM gives this value divided by 100 when the means have the same sign. Gueymard (2014) eq 1 prints no 1/N. This library uses the mean. Without point\_weights, and with equal weights, the mean of pred - obs follows the rule of MB: when the float mean of the differences is poor (see MB), MBD takes the exactly rounded sum. Predictions \[1.125899906842624e16, 24, -1.125899906842624e16\] against observations \[1, 1, 1\] give 700, where the float mean gives 800. With unequal point\_weights it stays the weighted float mean.
- **References:**
  - Riihelä and coauthors (2018). Validation of the SARAH-E Satellite-Based Surface Solar Radiation Estimates over India. Remote Sensing 10:392. <https://doi.org/10.3390/rs10030392>
  - Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 1. <https://doi.org/10.1016/j.rser.2014.07.117>

</details>

### MBF

<details>
<summary>Mean Bias Factor</summary>

**Mean Bias Factor (MBF).** Ratio of the mean prediction to the mean observation.

- **Method:** `mean_bias_factor`
- **Formula:** mean(pred) / mean(obs)
- **Range:** above 0, with no upper limit. Best value: 1. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.92.
- **Needs:** prediction and observation means above 0.
- **Undefined (NaN with a MetricWarning) when:** either mean is 0 or negative. If the predictions equal the observations, the result is 1, also in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MBF is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], MBF is 3.333e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Notes:** Above 1 means predictions are higher on average. Chang and Hanna (2004) eq 10 gives the ratio of means. The precipitation paper cited below uses the reciprocal, obs / pred.
- **References:**
  - Bartuska and Beighley (2024). Assessing precipitation event characteristics throughout North Carolina derived from GPM IMERG data products. <https://doi.org/10.3389/frwa.2024.1296586>
  - Chang and Hanna (2004). Air quality model performance evaluation. Meteorol. Atmos. Phys. 87:167-196, eq 10. <https://doi.org/10.1007/s00703-003-0070-7>

</details>

### MdAPE

<details>
<summary>Median Absolute Percentage Error</summary>

**Median Absolute Percentage Error (MdAPE).** Middle value of the error sizes as a percent of the observed value. A few very large percentage errors move it less than they move MAPE.

- **Method:** `median_absolute_percentage_error`
- **Formula:** 100 \* median(\|pred - obs\| / \|obs\|), over the pairs where obs is not 0. For an even number of pairs, the median is the mean of the two middle values.
- **Range:** 0 and above. Best value: 0. Units: percent.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 27.5.
- **Needs:** observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
- **Undefined (NaN with a MetricWarning) when:** every observation is 0. If the predictions are also all 0, the result is 0. Also NaN when the result is beyond the float range. A pair whose difference overflows still counts, with the ratio \|pred / obs - 1\|.
- **Notes:** Over-prediction has no upper limit. For positive observations and predictions of 0 or more, under-prediction stops at 100 percent. MAPE is the mean of the same percentages.
- **References:**
  - Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688, section 2.2. <https://doi.org/10.1016/j.ijforecast.2006.03.001>

</details>

### ME

<details>
<summary>Max Error</summary>

**Max Error (ME).** Largest absolute difference between a prediction and its observation.

- **Method:** `max_error`
- **Formula:** max(\|pred - obs\|)
- **Range:** 0 and above. Best value: 0. Units: same as the data.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 3.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Extreme values give NaN: sums overflow near 1e308.
- **References:**
  - scikit-learn maintainers (undated). max\_error. <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.max_error.html>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/ME.html> (same formula).

</details>

### MEAN

<details>
<summary>Mean Values</summary>

**Mean Values (MEAN).** Mean of the observations and mean of the predictions.

- **Method:** `meann`
- **Formula:** (mean(obs), mean(pred)). With point\_weights each is the weighted mean sum(w x).
- **Returns:** a tuple of two numbers. The first is the mean of the observations. The second is the mean of the predictions.
- **Range:** any finite real number for each element. Best value: none (descriptive statistic). Units: same as the data.
- **Example:** obs \[1, 2, 6\], pred \[2, 2, 2\] gives (3.0, 2.0).
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MEAN is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], MEAN is (2, 6.667e307). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **References:**
  - NIST/SEMATECH (2012). e-Handbook of Statistical Methods: Measures of Location (the sample mean). <https://www.itl.nist.gov/div898/handbook/eda/section3/eda351.htm>

</details>

### MedAE

<details>
<summary>Median Absolute Error</summary>

**Median Absolute Error (MedAE).** Middle value of the absolute differences. A few large errors move it less than they move MAE.

- **Method:** `median_absolute_error`
- **Formula:** median(\|pred - obs\|). For an even number of points, the median is the mean of the two middle values.
- **Range:** 0 and above. Best value: 0. Units: same as the data.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 1.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Extreme values give NaN: sums overflow near 1e308.
- **References:**
  - scikit-learn maintainers (undated). median\_absolute\_error. <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.median_absolute_error.html>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/MedAE.html> (same formula).

</details>

### MEDIAN

<details>
<summary>Median Values</summary>

**Median Values (MEDIAN).** Median of the observations and median of the predictions. The median is the middle value of the sorted series. For an even count it is the mean of the two middle values.

- **Method:** `mediann`
- **Formula:** (median(obs), median(pred))
- **Returns:** a tuple of two numbers. The first is the median of the observations. The second is the median of the predictions.
- **Range:** any finite real number for each element. Best value: none (descriptive statistic). Units: same as the data.
- **Example:** obs \[1, 2, 6\], pred \[2, 2, 2\] gives (2.0, 2.0).
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Extreme values give NaN: sums overflow near 1e308.
- **References:**
  - NIST/SEMATECH (2012). e-Handbook of Statistical Methods: Measures of Location (the median as a robust measure of location). <https://www.itl.nist.gov/div898/handbook/eda/section3/eda351.htm>

</details>

### MFB

<details>
<summary>Mean Fractional Bias</summary>

**Mean Fractional Bias (MFB).** Average of the per-point fractional difference for values of 0 or more.

- **Method:** `mean_fractional_bias`
- **Formula:** mean(2 \* (pred - obs) / (pred + obs)). A (0, 0) pair contributes 0 and stays in the count, unlike FB, which drops it.
- **Range:** -2 to 2. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives -0.103.
- **Needs:** values of 0 or more.
- **Undefined (NaN with a MetricWarning) when:** any value is negative. If the predictions equal the observations, the result is 0 even in that case. Extreme values also give NaN when a pair's sum overflows near 1e308, for example pred 1.5e308 with obs 1e308. The factor 2 does not cause overflow.
- **Notes:** Positive means predictions are higher than observations.
- **References:**
  - Boylan and Russell (2006). PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models. <https://doi.org/10.1016/j.atmosenv.2005.09.087>

</details>

### MFE

<details>
<summary>Mean Fractional Error</summary>

**Mean Fractional Error (MFE).** Average of the per-point absolute fractional difference for values of 0 or more.

- **Method:** `mean_fractional_error`
- **Formula:** mean(2 \* \|pred - obs\| / (pred + obs)). A (0, 0) pair contributes 0 and stays in the count, unlike FAE, which drops it.
- **Range:** 0 to 2. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.273.
- **Needs:** values of 0 or more.
- **Undefined (NaN with a MetricWarning) when:** any value is negative. If the predictions equal the observations, the result is 0 even in that case. Extreme values also give NaN when a pair's sum overflows near 1e308, for example pred 1.5e308 with obs 1e308. The factor 2 does not cause overflow.
- **Names:** FE.
- **Notes:** FAE uses the same formula, but it drops a (0, 0) pair and accepts negative values.
- **References:**
  - Boylan and Russell (2006). PM and light extinction model performance metrics, goals, and criteria for three-dimensional air quality models. <https://doi.org/10.1016/j.atmosenv.2005.09.087>

</details>

### MNAE

<details>
<summary>Mean Normalized Absolute Error</summary>

**Mean Normalized Absolute Error (MNAE).** Average absolute error divided by each observation.

- **Method:** `mean_normalized_absolute_error`
- **Formula:** mean(\|pred - obs\| / \|obs\|), over the pairs where obs is not 0.
- **Range:** 0 and above. Best value: 0. Units: fraction.
- **Example:** obs \[0, 2, 4\], pred \[1, 2, 3\] gives 0.125, and the pair with obs = 0 is skipped.
- **Needs:** observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
- **Undefined (NaN with a MetricWarning) when:** every observation is 0. If the predictions are also all 0, the result is 0. Extreme values also give NaN: sums overflow near 1e308. With point\_weights the weighted mean of the ratios is used and does not overflow there.
- **Notes:** RE gives the same value, and MAPE is 100 times it. MAGE is a different metric, mean(\|pred - obs\|) in data units. Yu et al. (2006) Table I divide by the signed observation, which agrees with this formula for positive observations. This library divides by \|obs\|, so a negative observation does not give a negative term. With point\_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
- **References:**
  - scikit-learn maintainers (2026). mean\_absolute\_percentage\_error. <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html> (nearby comparison only.)
  - Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34, Table I. <https://doi.org/10.1002/asl.125>
  - Zheng, Helian, Lane, Sun and Donald (2026). Learning to count small and clustered objects with application to bacterial colonies. arXiv:2604.20030, section 4.1.1. <https://doi.org/10.48550/arXiv.2604.20030>

</details>

### MNB

<details>
<summary>Mean Normalized Bias</summary>

**Mean Normalized Bias (MNB).** Average signed error as a fraction of each observation.

- **Method:** `mean_normalized_bias`
- **Formula:** mean((pred - obs) / obs), over the pairs where obs is not 0.
- **Range:** any real number. Best value: 0. Units: fraction (multiply by 100 for percent).
- **Example:** obs \[0, 2, 4\], pred \[1, 2, 3\] gives -0.125, and the pair with obs = 0 is skipped.
- **Needs:** observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
- **Undefined (NaN with a MetricWarning) when:** every observation is 0. If the predictions are also all 0, the result is 0. Extreme values also give NaN: sums overflow near 1e308. With point\_weights the weighted mean of the ratios is used and does not overflow there.
- **Notes:** Positive means predictions are higher than observations when the observations are positive. MPE gives this value times 100. With point\_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
- **References:**
  - U.S. EPA (2009). Reassessment of the Interagency Workgroup on Air Quality Modeling Phase 2 Summary Report. <https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P1004TD4.TXT>

</details>

### MPE

<details>
<summary>Mean Percentage Error</summary>

**Mean Percentage Error (MPE).** Average signed error as a percent of the observation. It shows whether predictions run high or low.

- **Method:** `mean_percentage_error`
- **Formula:** 100 \* mean((pred - obs) / obs), over the pairs where obs is not 0.
- **Range:** any real number. Best value: 0. Units: percent.
- **Example:** obs \[0, 2, 4\], pred \[1, 2, 3\] gives -12.5, and the pair with obs = 0 is skipped.
- **Needs:** observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
- **Undefined (NaN with a MetricWarning) when:** every observation is 0. If the predictions are also all 0, the result is 0. Extreme values also give NaN: sums overflow near 1e308. With point\_weights the weighted mean of the ratios is used and does not overflow there.
- **Notes:** Positive means predictions are higher than observations when the observations are positive. Hyndman and Koehler (2006) take actual minus forecast, so their sign is opposite. permetrics also uses obs - pred. MNB gives this value divided by 100. With point\_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
- **References:**
  - Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688. <https://doi.org/10.1016/j.ijforecast.2006.03.001>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/MPE.html> (opposite sign).

</details>

### MRAE

<details>
<summary>Mean Relative Absolute Error</summary>

**Mean Relative Absolute Error (MRAE).** Average of each absolute error divided by how far that observation lies from the observation mean.

- **Method:** `mean_relative_absolute_error`
- **Formula:** mean(\|obs - pred\| / \|obs - mean(obs)\|), over the pairs where obs differs from mean(obs) by more than rounding error.
- **Range:** 0 and above. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.5309 (mean(obs) = 6.25).
- **Needs:** observations that differ from their mean. A pair with obs equal to mean(obs), up to rounding, is skipped, and a MetricWarning says how many were skipped.
- **Undefined (NaN with a MetricWarning) when:** every observation equals the observation mean up to rounding (constant observations, or one point). If the predictions equal the observations, the result is 0, also in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MRAE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e308, 1e308, 1\] and pred \[1, 2, 3\], MRAE is 2. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Notes:** This is NOT the MRAE of Armstrong and Collopy (1992), which divides each error by the error of a benchmark forecast. The formula here is the one in the review (row 9), which cites Ferreira (2001). Observations close to their mean give very large terms. The review divides the sum by n for all points. This library divides by the number of points that are not skipped, as MAPE does. With point\_weights mean(obs) is the weighted mean and the weights of the skipped pairs are left out, and the others are scaled to sum to 1. A pair is skipped only when its observation lies within rounding of that weighted mean; an observation just outside gives a term of order 1/\|obs - mean(obs)\|, so a small change in the weights can change MRAE by a large amount.
- **References:**
  - Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 9. <https://doi.org/10.1007/s44150-021-00015-8>
  - Ferreira, C. (2001). Gene expression programming: a new adaptive algorithm for solving problems. Complex Systems 13(2):87-129. As cited in the review as its reference 50. <https://arxiv.org/abs/cs/0102027>
  - Armstrong, J. S. and Collopy, F. (1992). Error measures for generalizing about forecasting methods: empirical comparisons. International Journal of Forecasting 8:69-80 (a different MRAE). <https://doi.org/10.1016/0169-2070(92)90008-W>

</details>

### MSA

<details>
<summary>Median Symmetric Accuracy</summary>

**Median Symmetric Accuracy (MSA).** Typical error as a percent, where too high by a factor and too low by the same factor count the same. A prediction twice the observation and a prediction half the observation both give 100.

- **Method:** `median_symmetric_accuracy`
- **Formula:** 100 \* (exp(median(\|ln(pred / obs)\|)) - 1), over the pairs where both values are above 0. For an even number of pairs, the median is the mean of the two middle values. Morley et al. (2018) call it zeta.
- **Range:** 0 and above. Best value: 0. Units: percent.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 33.6.
- **Needs:** pairs where both values are above 0. A pair with a value of 0 or less is skipped, and a MetricWarning says how many were skipped.
- **Undefined (NaN with a MetricWarning) when:** no pair has both values above 0. If the predictions equal the observations, the result is 0, also when no pair has both values above 0. Also NaN when the result is beyond the float range, that is when the median of \|ln(pred / obs)\| is above about 705. A pair whose ratio pred / obs overflows or underflows still counts, with ln(pred) - ln(obs).
- **Notes:** Swapping the predictions and the observations does not change MSA. SSPB gives the sign of the typical error on the same scale. MSA is eq 11 in section 4.1 of the accepted manuscript LA-UR-17-24737; the published version may number it differently.
- **References:**
  - Morley, Brito and Welling (2018). Measures of model performance based on the log accuracy ratio. Space Weather 16:69-88. <https://doi.org/10.1002/2017SW001669>
  - Accepted manuscript LA-UR-17-24737. <https://www.osti.gov/servlets/purl/1416283>

</details>

### MSDdecomposition

<details>
<summary>MSD Decomposition</summary>

**MSD Decomposition (MSDdecomposition).** Splits the mean square deviation (MSD) between predictions and observations into three additive components, the Gauch et al. (2003) split. The components are the squared bias, the non-unity slope and the lack of correlation.

- **Method:** `msd_decomposition`
- **Formula:** MSD = SB + NU + LC, with
  - MSD = mean((pred - obs)^2)
  - SB = mean(pred - obs)^2, the squared bias
  - NU = (1 - b)^2 \* Var(pred), where b is the slope of the least-squares regression of obs on pred
  - LC = (1 - r2) \* Var(obs), where r2 is the R-squared of that regression
- Var is the population variance (divides by N). With point\_weights every mean, variance and the regression are weighted: each mean(x) is sum(w x), each Var is sum(w (x - mean)^2), and the regression is weighted least squares.
- **Returns:** the tuple (MSD, SB, NU, LC).
- **Range:** each component is 0 and above. Best value: (0, 0, 0, 0). Units: squared data units.
- **Example:** obs \[2, 2, 4, 4, 6\], pred \[1, 2, 3, 5, 4\] gives (1.4, 0.36, 0.08, 0.96).
- **Undefined (NaN with a MetricWarning) when:** there are fewer than 2 points (NU and LC are NaN), the predictions are constant (NU and LC are NaN), or the observations are constant (LC is NaN). MSD and SB stay defined. If the predictions equal the observations, the result is (0, 0, 0, 0) even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MSDdecomposition is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e154, 2e154, 3e154\] and pred \[2e154, 3e154, 4e154\], MSDdecomposition is (1e308, 1e308, 0, 0). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** MSEsystematic regresses the predictions on the observations instead, and gives a different split.
- **References:**
  - Gauch, Hwang, and Fick (2003). Model evaluation by comparison of model-based predictions and measured values. Agronomy Journal 95(6):1442-1446. <https://doi.org/10.2134/agronj2003.1442>

</details>

### MSE

<details>
<summary>Mean Squared Error</summary>

**Mean Squared Error (MSE).** Average of the squared differences between predictions and observations. Large errors count more than in MAE.

- **Method:** `mean_squared_error`
- **Formula:** mean((obs - pred)^2)
- **Range:** 0 and above. Best value: 0. Units: squared data units.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 3 (errors 1, -1, -1, 3).
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MSE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e154, 2e154, 3e154\] and pred \[2e154, 3e154, 4e154\], MSE is 1e308. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** RMSE is the square root of this value. The squares make the sign of the error irrelevant, so obs - pred and pred - obs give the same value.
- **References:**
  - Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 12. <https://doi.org/10.1007/s44150-021-00015-8>
  - Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688. <https://doi.org/10.1016/j.ijforecast.2006.03.001>

</details>

### MSEsystematic

<details>
<summary>Systematic and Unsystematic MSE</summary>

**Systematic and Unsystematic MSE (MSEsystematic).** Splits the mean squared error (MSE) into a systematic component, the error of the regression line against the observations, and an unsystematic component, the scatter of the predictions around that line. The two components add up to the MSE.

- **Method:** `mse_systematic_unsystematic`
- **Formula:** MSE = MSE\_s + MSE\_u, with P\_hat = a + s \* O the least-squares fit of the predictions on the observations, MSE = mean((P - O)^2), MSE\_s = mean((P\_hat - O)^2) and MSE\_u = mean((P - P\_hat)^2). The sum rule holds exactly because the fit residuals are uncorrelated with O and P\_hat. With point\_weights every mean is the weighted mean sum(w x) and P\_hat is the weighted least-squares fit, so the sum rule still holds.
- **Returns:** the tuple (MSE, MSE\_s, MSE\_u).
- **Range:** each component is 0 and above. Best value: (0, 0, 0). Units: squared data units.
- **Example:** obs \[2, 2, 4, 4, 6\], pred \[1, 2, 3, 5, 4\] gives (1.4, 0.5429, 0.8571).
- **Undefined (NaN with a MetricWarning) when:** there are fewer than 2 points, or the observations are constant (the slope of the predictions on the observations is undefined). All three values are NaN. If the predictions equal the observations, the result is (0, 0, 0) even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MSEsystematic is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e154, 2e154, 3e154\] and pred \[2e154, 3e154, 4e154\], MSEsystematic is (1e308, 1e308, 2.954e276). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** MSDdecomposition (Gauch et al. 2003) regresses the observations on the predictions and splits into bias, non-unity slope and lack of correlation. It gives a different split.
- **References:**
  - Willmott (1981). On the validation of models. Physical Geography 2(2):184-194. <https://doi.org/10.1080/02723646.1981.10642213>
  - Robeson and Willmott (2023). Decomposition of the mean absolute error (MAE) into systematic and unsystematic components. PLoS ONE 18(2):e0279774, eq 4-6. <https://doi.org/10.1371/journal.pone.0279774>

</details>

### MSLE

<details>
<summary>Mean Squared Logarithmic Error</summary>

**Mean Squared Logarithmic Error (MSLE).** Mean squared difference of the log(1 + x) values. A prediction that is too low costs more than one that is too high by the same amount.

- **Method:** `mean_squared_logarithmic_error`
- **Formula:** mean((ln(1 + pred) - ln(1 + obs))^2)
- **Range:** 0 and above. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.0571.
- **Needs:** values of 0 or more.
- **Undefined (NaN with a MetricWarning) when:** any value is negative. If the predictions equal the observations, the result is 0, also with negative values.
- **Notes:** For obs = 100, pred = 50 gives 0.467 and pred = 150 gives 0.162.
- **References:**
  - scikit-learn developers (2026). mean\_squared\_log\_error (the log(1 + x) squared-error definition; it rejects negative values). <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_log_error.html>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/MSLE.html> (same formula; permetrics drops zero rows by default).

</details>

### MSPAEF

<details>
<summary>Modified Spatial Efficiency</summary>

**Modified Spatial Efficiency (MSPAEF).** Score for how well a predicted map matches an observed map. It combines correlation, root mean square error, mean bias and a standard deviation ratio. The errors are scaled by the interquartile range (IQR) of the observations, which is the 75th minus the 25th percentile.

- **Method:** `modified_spatial_efficiency`
- **Formula:** 1 - sqrt((r - 1)^2 + NRMSE^2 + G^2 + D^2) / sqrt(4), with r the Pearson correlation, NRMSE = sqrt(mean((pred - obs)^2)) / IQR\_obs, G = \|mean(pred) - mean(obs)\| / IQR\_obs, D = sqrt((s^2 - 1)^2 + (1 / s^2 - 1)^2) and s = std(pred) / std(obs). std is the population standard deviation (divides by N). IQR\_obs uses numpy.percentile with linear interpolation.
- **Returns:** the tuple (MSPAEF, r, NRMSE, G, D).
- **Range:** the score is 1 or below, with no lower limit. Best value: 1 for the score, (1, 1, 0, 0, 0) for the tuple. Units: none.
- **Example:** obs \[2, 2, 4, 4, 6\], pred \[1, 2, 3, 5, 4\] gives (0.6376, 0.7559, 0.5916, 0.3, 0.1609).
- **Needs:** maps (or any paired 1-D data) that ErrorMetrics flattens to 1-D. Cell position is not used, there is no area weighting, and pairs with a NaN or an infinity are dropped.
- **Undefined (NaN with a MetricWarning) when:** there are fewer than 2 points, the observation IQR is 0, either series is constant, or the spread of a series is too small next to the largest absolute value of the two series (for example one series near 1e300 and the other near 1). In these cases all five values are NaN. A second case is a score that cannot be stored as a float, for example one series near 1e160 and the other near 1, or an observation IQR that is tiny next to the errors. Then the score is NaN, and so is each of NRMSE, G and D that cannot be stored. r keeps its value. If the predictions equal the observations, the result is the best value even for constant series.
- **Names:** the paper writes the same quantity as a distance from 0 (best value 0). This library uses the 1-minus form of Eq. 7, so 1 is best.
- **Notes:** D is the same for s and 1 / s, so it does not say which series has the larger spread. The score does not change when both series are multiplied by the same positive constant or shifted by the same constant. The authors' code (Zenodo 10.5281/zenodo.15094921, CC BY 4.0, Metric\_counterexample.py) divides the observations by the predictions for the standard deviation ratio, which gives the same D.
- **References:**
  - Karpasitis, Hadjinicolaou and Zittis (2026). Geoscientific Model Development 19:345-367, Eq. 7-9. <https://doi.org/10.5194/gmd-19-345-2026>
  - Authors' code (CC BY 4.0): Metric\_counterexample.py in <https://doi.org/10.5281/zenodo.15094921>

</details>

### MSPE

<details>
<summary>Mean Square Percentage Error</summary>

**Mean Square Percentage Error (MSPE).** Average of the squared percentage errors. It is the square of RMSPE.

- **Method:** `mean_square_percentage_error`
- **Formula:** mean(p^2), with p = 100 \* (obs - pred) / obs, over the pairs where obs is not 0.
- **Range:** 0 and above. Best value: 0. Units: squared percent.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 698.09 (percentage errors 33.33, -25, -12.5, 30).
- **Needs:** observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
- **Undefined (NaN with a MetricWarning) when:** every observation is 0. If the predictions are also all 0, the result is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, MSPE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e308, 1e308, 1\] and pred \[1, 2, 3\], MSPE is 2e4. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** Hyndman and Koehler (2006) define p\_t and RMSPE but not MSPE. This metric is mean(p\_t^2), the square of their RMSPE. The review (row 18) prints sum((\|E\|/\|A\|)^2) / (n/100). That is 100 \* mean((E/A)^2), which is 100 times smaller than mean(p^2) and is not squared percent. This library follows Hyndman and Koehler. With point\_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
- **References:**
  - Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688, Sect. 2.2. <https://doi.org/10.1016/j.ijforecast.2006.03.001>
  - Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 18. <https://doi.org/10.1007/s44150-021-00015-8>

</details>

### NMAEF

<details>
<summary>Normalized Mean Absolute Error Factor</summary>

**Normalized Mean Absolute Error Factor (NMAEF).** Mean absolute error divided by the smaller of the two means in magnitude. The value is the error as a multiple of that mean.

- **Method:** `nmaef`
- **Formula:** With M = mean(pred), O = mean(obs) and MAGE = mean(\|pred - obs\|), NMAEF = MAGE / \|O\| if \|M\| \>= \|O\|, and MAGE / \|M\| if \|M\| \< \|O\| (Gustafson and Yu 2012, eq 5). For positive means this is the NMAEF of Yu et al. (2006).
- **Range:** 0 and above. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.261 (MAGE 1.5, divided by mean(pred) 5.75).
- **Needs:** prediction and observation means that are not 0 and have the same sign.
- **Undefined (NaN with a MetricWarning) when:** either mean is 0 or the two means have different signs, the same cases as NMBF. If the predictions equal the observations, the result is 0 even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, NMAEF is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], NMAEF is 3.333e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Notes:** NMAEF pairs with NMBF, which uses the same means and the same undefined cases. NMAEF of 4 means the mean absolute error is 4 times the smaller mean. A mean of 5 against a mean of 1 gives 4, and so does a mean of 1 against a mean of 5.
- **References:**
  - Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34, eq 4 (positive means). <https://doi.org/10.1002/asl.125>
  - Gustafson and Yu (2012). Generalized approach for using unbiased symmetric metrics with negative values. Atmos. Sci. Lett. 13:262-267, eq 5. <https://doi.org/10.1002/asl.393>

</details>

### NMAEp

<details>
<summary>Normalized Mean Absolute p-Error</summary>

**Normalized Mean Absolute p-Error (NMAEp).** The p-norm average of the absolute errors, divided by the absolute mean of the observations. With p = 1 it is MAE / \|mean(obs)\|.

- **Method:** `nmaep`
- **Formula:** mean(\|pred - obs\|^p)^(1 / p) / \|mean(obs)\|
- **Range:** 0 and above. Best value: 0. Units: fraction.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] with the default p = 1 gives 0.24.
- **Arguments:** p, the order of the norm, a finite number above 0 (default 1.0). Other values raise ValueError.
- **Needs:** an observation mean that is not 0.
- **Undefined (NaN with a MetricWarning) when:** the observation mean is 0 (up to rounding). If the predictions equal the observations, the result is 0 even in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, NMAEp is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], NMAEp is 3.333e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow. An error raised to the power p that is beyond about 1.8e308 still gives NaN, with or without weights, for example p = 3 and errors of 1e120.
- **Notes:** Wu et al. (2026) eq 4 define it this way.
- **References:**
  - Wu, Wei, Lu, Wei, Li, Zhang, Yuan, Liu and Dai (2026). Introducing the Model Fidelity Metric (MFM) for robust and diagnostic land surface model evaluation. Hydrology and Earth System Sciences 30:2651-2666, eq 4. <https://doi.org/10.5194/hess-30-2651-2026>
  - NumPy developers (2026). numpy.linalg.norm (vector p-norm convention behind the p-th root). <https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html>

</details>

### NMBF

<details>
<summary>Normalized Mean Bias Factor</summary>

**Normalized Mean Bias Factor (NMBF).** Bias factor made symmetric. An over-prediction by a factor of 2 and an under-prediction by a factor of 2 give values of equal size and opposite sign.

- **Method:** `nmbf`
- **Formula:** With M = mean(pred) and O = mean(obs), NMBF = \|M\| / \|O\| - 1 if \|M\| \>= \|O\|, and 1 - \|O\| / \|M\| if \|M\| \< \|O\| (Gustafson and Yu 2012, eq 4). For positive means this is Yu et al. (2006) eq 3. For positive means, NMBF = MBF - 1 when MBF \>= 1, and 1 - 1 / MBF otherwise, with MBF = M / O.
- **Range:** any real number. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives -0.087.
- **Needs:** prediction and observation means that are not 0 and have the same sign.
- **Undefined (NaN with a MetricWarning) when:** either mean is 0 or the two means have different signs. If the predictions equal the observations, the result is 0 even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, NMBF is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], NMBF is 3.333e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Notes:** Positive means the mean prediction is larger in magnitude than the mean observation.
- **References:**
  - Yu and coauthors (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7:26-34. <https://doi.org/10.1002/asl.125>
  - Gustafson and Yu (2012). Generalized approach for using unbiased symmetric metrics with negative values. Atmos. Sci. Lett. 13:262-267. <https://doi.org/10.1002/asl.393>

</details>

### NMSE

<details>
<summary>Normalized Mean Square Error</summary>

**Normalized Mean Square Error (NMSE).** Mean squared error divided by the product of the prediction mean and the observation mean. This is the air-quality form. Other fields normalize by variance, energy, or range.

- **Method:** `nmse`
- **Formula:** mean((pred - obs)^2) / (mean(pred) \* mean(obs))
- **Range:** 0 and above when the two means have the same sign. Negative when the signs differ, and a MetricWarning says so. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.0835.
- **Needs:** prediction and observation means that are not 0.
- **Undefined (NaN with a MetricWarning) when:** the prediction mean or the observation mean is 0. If the predictions equal the observations, the result is 0 even in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, NMSE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], NMSE is 0.002459. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **References:**
  - Poli, A. A. and Cirillo, M. C. (1993). On the use of the normalized mean square error in evaluating dispersion model performance. <https://doi.org/10.1016/0960-1686(93)90410-Z>
  - Chang, J. C. and Hanna, S. R. (2004). Air quality model performance evaluation. <https://doi.org/10.1007/s00703-003-0070-7>

</details>

### NNSE

<details>
<summary>Normalized NSE</summary>

**Normalized Nash-Sutcliffe Efficiency (NNSE).** NSE mapped onto the range 0 to 1. An NSE of 0 gives 0.5, and an NSE of 1 gives 1.

- **Method:** `normalized_nse`
- **Formula:** 1 / (2 - NSE)
- **Range:** above 0 and up to 1. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.625 (NSE 0.4).
- **Undefined (NaN with a MetricWarning) when:** NSE is undefined, which means the observations are constant or the score is below about -1e308. If pred equals obs exactly, the result is 1 even for constant series.
- **Notes:** Both series are divided by the largest absolute value first, so huge or tiny values do not overflow or underflow.
- **References:**
  - Smith and coauthors (2020). Hyper Resolution Modeling of Urban Flood Inundation. NOAA Technical Report NWS 56, section 8.2, which defines NNSE. <https://doi.org/10.25923/9t55-tn77>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/NNSE.html> (same formula).

</details>

### NSE

<details>
<summary>Nash-Sutcliffe Efficiency</summary>

**Nash-Sutcliffe Efficiency (NSE).** Squared error of the predictions compared with the squared error of always predicting the observation mean. A value of 0 means no better than the observation mean.

- **Method:** `nash_sutcliffe_efficiency`
- **Formula:** 1 - sum((pred - obs)^2) / sum((obs - mean(obs))^2)
- **Range:** 1 or below, with no lower limit. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.4.
- **Undefined (NaN with a MetricWarning) when:** the observations are constant, or the observations vary so little against the errors that the score is below about -1e308 and cannot be stored as a float. If pred equals obs exactly, the result is 1 even for constant series.
- **Notes:** EC and SS give the same value. Both series are divided by the largest absolute value first, so huge or tiny values do not overflow or underflow.
- **References:**
  - Nash and Sutcliffe (1970). River flow forecasting through conceptual models part I. <https://doi.org/10.1016/0022-1694(70)90255-6>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/NSE.html> (same formula).

</details>

### NSEdecomposition

<details>
<summary>Murphy NSE Decomposition</summary>

**Murphy NSE Decomposition (NSEdecomposition).** Writes the skill score of the predictions against the observation mean as a correlation term minus two bias terms. In this library that skill score is the Nash-Sutcliffe efficiency (NSE).

- **Method:** `nse_decomposition`
- **Formula:** SS = A - B - C (Murphy 1988, eq 12), with s\_f, s\_x the population standard deviations of the predictions and observations, r their Pearson correlation and
  - SS = 1 - MSE / s\_x^2, MSE = mean((pred - obs)^2)
  - A = r^2, the correlation strength
  - B = (r - s\_f / s\_x)^2, the conditional bias (the reliability of the predictions)
  - C = ((mean(pred) - mean(obs)) / s\_x)^2, the unconditional bias
- With point\_weights every mean, s\_f, s\_x and r are the weighted forms: means sum(w x), s = sqrt(sum(w (x - mean)^2)) and r = sum(w (f - mean(f)) (x - mean(x))) / (s\_f \* s\_x).
- Murphy eq 11 and Gupta et al. (2009) eq 4 write the same sum as 2 \* alpha \* r - alpha^2 - beta\_n^2, with alpha = s\_f / s\_x and beta\_n = (mean(pred) - mean(obs)) / s\_x.
- **Returns:** the tuple (SS, A, B, C). SS equals the NSE metric.
- **Range:** SS is 1 or below, with no lower limit. A is 0 to 1. B and C are 0 and above. Best value: (1, 1, 0, 0). Units: none.
- **Example:** obs \[2, 2, 4, 4, 6\], pred \[1, 2, 3, 5, 4\] gives (0.375, 0.5714, 0.0357, 0.1607).
- **Undefined (NaN with a MetricWarning) when:** the observations are constant (all four values are NaN), or there are fewer than 2 points (all four values are NaN). When only the predictions are constant, r is undefined, so A and B are NaN while SS and C stay defined. When the observations vary far less than the errors, SS is below about -1e308 and cannot be stored, so SS is NaN while A, B and C are kept where they can be stored. If the predictions equal the observations, the result is (1, 1, 0, 0).
- **Notes:** Values are scaled by the largest absolute value first, so huge or tiny values do not overflow or underflow.
- **References:**
  - Murphy (1988). Skill scores based on the mean square error and their relationships to the correlation coefficient. Monthly Weather Review 116:2417-2424, eq 11-12. <https://doi.org/10.1175/1520-0493(1988)116<2417:SSBOTM>2.0.CO;2>
  - Gupta, Kling, Yilmaz and Martinez (2009). Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. <https://doi.org/10.1016/j.jhydrol.2009.08.003>, eq 3-4.

</details>

### OVER

<details>
<summary>OVER Statistic</summary>

**OVER Statistic (OVER).** Area where the gap between the ECDF of the observations and the ECDF of the predictions exceeds the Kolmogorov-Smirnov critical value. The ECDF at x is the share of values at or below x. OVER does not measure over-estimation, because the gap counts in either direction. It ignores which prediction pairs with which observation.

- **Method:** `over_metric`
- **Formula:** sum(max(D - Vc, 0) \* dx), with D(x) = \|F\_obs(x) - F\_pred(x)\| at the sorted values of both series pooled together and Vc = 1.63 / sqrt(N). Each gap dx between neighbouring pooled values is weighted at its left end. With normed=True the result is 100 \* OVER / Ac, with Ac = Vc \* (x\_max - x\_min) (Gueymard 2014, eq 15). N is the number of pairs. With normed=False the result is the raw area.
- **Range:** 0 and above. Best value: 0. Units: percent of Ac when normed=True, data units when normed=False.
- **Example:** obs \[1, 2, 3\], pred \[10, 11, 12\] gives 3.984, and 0.4124 with normed=False.
- **Arguments:** normed, True or False (default True). Any other value raises ValueError.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. If all values are equal, the predictions equal the observations, and the result is 0 with a MetricWarning. With normed=True, extreme values give NaN: sums overflow near 1e308.
- **Notes:** CPI uses the raw form (normed=False).
- **References:**
  - Espinar and coauthors (2009). Analysis of different comparison parameters applied to solar radiation data from satellite and German radiometric stations. Solar Energy 83:118-125. <https://doi.org/10.1016/j.solener.2008.07.009>
  - Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 15. <https://doi.org/10.1016/j.rser.2014.07.117>
  - Solar Forecast Arbiter core 1.0.1 (2020, MIT license), solarforecastarbiter/metrics/deterministic.py. <https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html>

</details>

### PCD

<details>
<summary>Prediction of Change in Direction</summary>

**Prediction of Change in Direction (PCD).** Share of steps where the prediction moves in the same direction as the observation.

- **Method:** `prediction_of_change_in_direction`
- **Formula:** (1 / (N - 1)) \* count((pred\_i - pred\_(i-1)) \* (obs\_i - obs\_(i-1)) \> 0)
- **Range:** 0 to 1. Best value: 1. Units: fraction.
- **Example:** obs \[1, 2, 3, 2\], pred \[1, 3, 2, 1\] gives 0.6667. The first and last steps match and the middle step does not.
- **Needs:** values in time order. Points with NaN or infinite values are removed first, which can make distant points neighbors. A MetricWarning reports the removal.
- **Undefined (NaN with a MetricWarning) when:** fewer than 2 points remain. If the predictions equal the observations, the result is 1 with a MetricWarning when the formula alone gives less.
- **Notes:** A step where either series is flat does not count as correct.
- **References:**
  - Pesaran and Timmermann (1992). A Simple Nonparametric Test of Predictive Performance. J. Bus. Econ. Stat. 10:461-465. <https://doi.org/10.1080/07350015.1992.10509922>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/PCD.html> (this library follows the docs, strict \> 0; the permetrics code counts a flat step in both series as correct).

</details>

### PeakTiming

<details>
<summary>Peak Timing Error</summary>

**Peak Timing Error (PeakTiming).** For each peak of the observations, the number of time steps between that peak and the highest prediction near it. The score exists only at observed peaks, so it says nothing about timing elsewhere in the series.

- **Method:** `peak_timing`
- **Formula:** the observed peaks are scipy.signal.find\_peaks(obs, distance=distance, prominence=prominence), with prominence = std(obs) (population form) when it is None. Peaks with fewer than window points before or after them are dropped. For each remaining peak at index i, the predicted peak is index i when pred\[i\] is larger than both of its neighbours. Otherwise it is the index of the highest prediction in pred\[i - window : i + window + 1\], the first one when values tie. The offset is the predicted peak index minus i.
- **Returns:** the tuple (mean \|offset\|, number of peaks used).
- **Range:** mean \|offset\| from 0 to window, and the count is an integer of 1 or more when the result is defined (0 when it is not). Best value: 0 for the first element; the count has no best value. Units: time steps.
- **Example:** obs \[0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0\], pred \[0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0\], distance=1 gives (1.0, 1). The predicted peak is one step off.
- **Arguments:** window, the half width of the search window in time steps, an integer of 1 or more (default 3). distance, the smallest distance in time steps between two kept observed peaks, an integer of 1 or more (default 100). prominence, the smallest prominence of an observed peak, a finite number of 0 or more, or None (default) for the standard deviation of the observations. NumPy integers are accepted. Any other value raises ValueError.
- **Needs:** values in time order, at least 2 \* window + 1 points, and window and distance set for the time step of the data. Points with NaN or infinite values are removed first, which can make distant points neighbors. A MetricWarning reports the removal.
- **Undefined (NaN with a MetricWarning, count 0) when:** no observed peak passes the filters. That happens when the series has fewer than 2 \* window + 1 points, the observations are constant, or no peak meets the distance, prominence and end rules. If the predictions equal the observations, the result is (0, number of peaks), or (0, 0) when no peak is found. With prominence=None, extreme values also give NaN: squares overflow beyond about 1e154.
- **Notes:** Only predictions inside the window are searched, so no offset is larger than window. A prediction peak outside the window counts as an offset equal to the window size, because the predictions inside the window then rise, fall or stay flat, and the highest of them is at a window edge or, when all are equal, the first point. The offset comes from the highest prediction inside the window, even when a higher prediction lies outside it. When pred\[i\] is a local maximum and a higher value lies elsewhere in the window, the offset is 0. NeuralHydrology uses the same rule, and the paper text takes the highest value in the window instead. The defaults window=3 and distance=100 come from daily streamflow (Kratzert et al. 2021, Appendix B). The paper and NeuralHydrology report only the mean absolute offset, as this metric does. NeuralHydrology skips peaks next to date gaps. This library has no dates and does not skip them, and a MetricWarning reports removed points instead. With a flat-topped observed peak, the first point of a plateau of equal predictions wins the tie: for obs \[0.25, 0.25, 0.5, 0.5, 0.5, 0.25, 0.25\] (observed peak at index 3), pred \[0.125, 0.25, 0.5, 0.5, 0.5, 0.25, 0.25\] has the same plateau but gets offset 1 (predicted peak at index 2), where pred equal to obs gets 0.
- **References:**
  - Kratzert, Klotz, Hochreiter and Nearing (2021). A note on leveraging synergy in multiple meteorological data sets with deep learning for rainfall-runoff modeling. Hydrology and Earth System Sciences 25:2685-2703, Appendix B. <https://doi.org/10.5194/hess-25-2685-2021>
  - NeuralHydrology (BSD-3-Clause). neuralhydrology/evaluation/metrics.py, mean\_peak\_timing. <https://github.com/neuralhydrology/neuralhydrology>

</details>

### PHI

<details>
<summary>Percentage of Histogram Intersection</summary>

**Percentage of Histogram Intersection (PHI).** Overlap of the histograms of the predictions and the observations. A histogram splits the value range into equal-width bins and counts the points in each bin. PHI compares the two distributions and ignores which prediction pairs with which observation.

- **Method:** `phi`
- **Formula:** sum over bins of min(p\_pred, p\_obs), where p is the share of a series' points in each of n\_bins equal-width bins that span the values of both series.
- **Range:** 0 to 1. Best value: 1. Units: fraction (not multiplied by 100, despite the name).
- **Example:** obs \[1, 2, 3, 4\], pred \[1, 2, 3, 10\], n\_bins=2 gives 0.75. The bins are 1 to 5.5 and 5.5 to 10. The shares are (1, 0) for the observations and (0.75, 0.25) for the predictions, so the overlap is 0.75.
- **Arguments:** n\_bins, an integer of 1 or more (default 10). NumPy integers are accepted. Any other value, including True, raises ValueError.
- **Needs:** the same n\_bins for every PHI value you compare, because the value depends on n\_bins. At least as many points as bins. With fewer points some bins must be empty, and a MetricWarning says how many.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Extreme values give NaN: sums overflow near 1e308.
- **References:**
  - Swain and Ballard (1991). Color indexing. <https://doi.org/10.1007/BF00130487>
  - Wu, Wei, Lu, Wei, Li, Zhang, Yuan, Liu and Dai (2026). Introducing the Model Fidelity Metric (MFM) for robust and diagnostic land surface model evaluation. Hydrology and Earth System Sciences 30:2651-2666, eq 11. <https://doi.org/10.5194/hess-30-2651-2026>

</details>

### PinballLoss

<details>
<summary>Pinball Loss</summary>

**Mean pinball loss (PinballLoss).** Average cost of a forecast of the alpha-quantile. An under-prediction costs alpha per unit and an over-prediction costs 1 - alpha per unit.

- **Method:** `pinball_loss`
- **Formula:** mean(alpha \* max(o - p, 0) + (1 - alpha) \* max(p - o, 0)), with o the observation and p the prediction. With point\_weights the mean is the weighted mean sum(w x). Under-prediction (p \< o) costs alpha per unit and over-prediction (p \> o) costs 1 - alpha per unit.
- **Returns:** one float.
- **Range:** 0 and above. Best value: 0. Units: same as the data.
- **Example:** obs \[2, 2, 5\], pred \[1, 2, 3\] and alpha = 0.9 give 0.9.
- **Arguments:** alpha, the quantile level, is required and must be a finite real number strictly between 0 and 1. None, bool, complex, non-finite values, values at or outside 0 and 1, and other types raise ValueError.
- **Needs:** alpha, which has no default.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, PinballLoss is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e308, 1e308, 1\] and pred \[1, 2, 3\], PinballLoss is 6e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Names:** also called quantile loss, check loss and tick loss.
- **Notes:** all\_metrics() skips PinballLoss unless params has a "PinballLoss" entry that supplies alpha, for example params={"PinballLoss": {"alpha": 0.9}}. alpha = 0.5 gives MAE / 2. PinballLoss(alpha) + PinballLoss(1 - alpha) = MAE. Swapping predictions and observations gives PinballLoss(1 - alpha). The constant prediction that minimises it is an alpha-quantile of the observations.
- **References:**
  - Koenker, R. and Bassett, G. (1978). Regression quantiles. Econometrica 46(1):33-50 (origin of the check loss). <https://doi.org/10.2307/1913643>
  - Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. JASA 102(477):359-378, Sect. 6.1, Eq. (41), Theorem 6 (alpha in (0, 1)). <https://doi.org/10.1198/016214506000001437>
  - Gneiting, T. (2011). Making and evaluating point forecasts. JASA 106(494):746-762, Theorem 9. <https://doi.org/10.1198/jasa.2011.r10138>
  - Cross-check implementation: scikit-learn sklearn.metrics.mean\_pinball\_loss (BSD-3-Clause). <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_pinball_loss.html>

</details>

### QuantileDecomposition

<details>
<summary>Quantile Decomposition</summary>

**Quantile Decomposition (QuantileDecomposition).** Splits the mean squared error (MSE) by the size of the observation. The pairs are sorted by observation and cut into n\_bins groups of nearly equal size, from the lowest observations to the highest. Equal observations always fall in the same group. Each share is the component of the MSE that comes from one group.

- **Method:** `quantile_decomposition`
- **Formula:** MSE = share\_1 + ... + share\_k, with k = n\_bins, e = pred - obs, MSE = mean(e^2) and share\_j = sum of e^2 over group j / N. Every share divides by the total N, so the shares add up to the MSE.
- **Returns:** the tuple (MSE, share\_1, ..., share\_k), of length n\_bins + 1.
- **Range:** each component is 0 and above. Best value: all zeros, (0, ..., 0) with n\_bins + 1 entries. Units: squared data units.
- **Example:** obs \[2, 2, 4, 4, 6\], pred \[1, 2, 3, 5, 4\] gives (1.4, 0.2, 0.4, 0.0, 0.8) and a MetricWarning, because both observations equal to 4 fall in group 2 and group 3 is empty.
- **Arguments:** n\_bins is the number of groups, an integer \>= 1 (default 4). NumPy integers are accepted. Other values raise ValueError.
- **Needs:** a choice of n\_bins. The value depends on n\_bins, so compare values only when they use the same n\_bins.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, QuantileDecomposition is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e154, 2e154, 3e154, 4e154\] and pred \[2e154, 3e154, 4e154, 5e154\], QuantileDecomposition starts with 1e308, 2.5e307, 2.5e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
- **Notes:** The sort and numpy.array\_split give the group sizes, so the first groups get one more pair when N is not a multiple of n\_bins. The upper edge of a group is its largest observation. Each pair goes to the lowest group whose upper edge is at or above its observation, as in Hodson et al. (2021), eq 34, where a pair belongs to a group by its observed value. Equal observations therefore share one group, so a group can hold more pairs than its size, or none. The order of the rows changes the shares only by rounding. Hodson et al. (2021) use 4 groups (quartiles). A MetricWarning is raised when a group is empty, either because there are fewer points than bins or because equal observations fill the groups before it. The shares of empty groups are 0.
- **References:**
  - Hodson, Over and Foks (2021). Mean Squared Error, Deconstructed. Journal of Advances in Modeling Earth Systems 13(12):e2021MS002681, eq 32-35. <https://doi.org/10.1029/2021MS002681>

</details>

### R

<details>
<summary>Correlation Coefficient</summary>

**Pearson Correlation Coefficient (R).** Strength of the linear relationship between the predictions and the observations.

- **Method:** `correlation_coefficient`
- **Formula:** cov(pred, obs) / (std(pred) \* std(obs)), computed with numpy.corrcoef(pred, obs)\[0, 1\]. With point\_weights the covariance and the standard deviations are the weighted population forms.
- **Range:** -1 to 1. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.8315.
- **Undefined (NaN with a MetricWarning) when:** there is only 1 point or either series is constant. If pred equals obs exactly, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, R is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], R is 0.9979. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** R ignores bias and scale, so pred = 2 \* obs + 5 also gives 1. R is -1 for an inverted series.
- **References:**
  - NumPy maintainers (undated). numpy.corrcoef. <https://numpy.org/doc/stable/reference/generated/numpy.corrcoef.html>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/R.html> (same formula).

</details>

### R2

<details>
<summary>Coefficient of Determination</summary>

**Coefficient of Determination (R2).** Squared Pearson correlation between the predictions and the observations.

- **Method:** `coefficient_of_determination`
- **Formula:** r^2, where r is the Pearson correlation of pred and obs.
- **Range:** 0 to 1. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.6914.
- **Undefined (NaN with a MetricWarning) when:** there is only 1 point or either series is constant. If pred equals obs exactly, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, R2 is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], R2 is 0.9959. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** R2 ignores the sign of the correlation, so an inverted series (obs \[1, 2, 3, 4\], pred \[4, 3, 2, 1\]) scores 1. It also ignores bias and scale. scikit-learn r2\_score computes 1 - SSE/SST, which is NSE here, not this metric.
- **References:**
  - Moriasi and coauthors (2007). Model evaluation guidelines for systematic quantification of accuracy in watershed simulations. Trans. ASABE 50(3):885-900. <https://doi.org/10.13031/2013.23153>
  - Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 5. <https://doi.org/10.1016/j.rser.2014.07.117>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/R2.html> (differs: permetrics computes 1 - SSE/SST; this library uses the squared Pearson r since 0.2.0).

</details>

### RAE

<details>
<summary>Relative Absolute Error</summary>

**Relative Absolute Error (RAE).** Total absolute error divided by the total absolute error of always predicting the observation mean. A value of 1 means no better than the observation mean.

- **Method:** `relative_absolute_error`
- **Formula:** sum(\|pred - obs\|) / sum(\|obs - mean(obs)\|)
- **Range:** 0 and above. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.545.
- **Needs:** observations that are not all equal.
- **Undefined (NaN with a MetricWarning) when:** the observations are constant, which includes a single point. If the predictions equal the observations, the result is 0 even in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RAE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], RAE is 1e308. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **Notes:** RAE equals 1 - LCE.
- **References:**
  - mlr3measures maintainers (2026). Relative Absolute Error. <https://mlr3measures.mlr-org.com/reference/rae.html>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/RAE.html> (differs: permetrics uses sqrt(sum(d^2)) / sqrt(sum(obs^2)), and this library did too before 0.2.0).

</details>

### RD

<details>
<summary>Relative Index of Agreement</summary>

**Relative Index of Agreement (RD).** Willmott's index of agreement with every deviation divided by an observation or by the observation mean. Errors at low values count as much as errors at high values.

- **Method:** `relative_index_of_agreement`
- **Formula:** 1 - sum(((obs - pred) / obs)^2) / sum(((\|pred - mean(obs)\| + \|obs - mean(obs)\|) / mean(obs))^2)
- **Range:** 1 or below, with no lower limit. Best value: 1. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.8999 (mean(obs) = 6.25).
- **Needs:** observations that are not 0, and an observation mean that is not 0.
- **Undefined (NaN with a MetricWarning) when:** any observation is 0, the observation mean is 0 (up to rounding), or the denominator is 0. If pred equals obs exactly, the result is 1 even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e308, 1e308, 1\] and pred \[1, 2, 3\], RD is 0.2941. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Names:** d\_rel in Krause et al. (2005).
- **Notes:** The review (row 36) prints the formula wrongly and cites Willmott (1981). The formula here is Eq. 8 of Krause et al. (2005). The numerator is divided by each observation and the denominator by the observation mean, so the two sums have different scales. The value is therefore not limited to 0 to 1, unlike WIA. An observation close to 0 gives a very large numerator term, so the value can be far below 0.
- **References:**
  - Krause, P., Boyle, D. P. and Bäse, F. (2005). Comparison of different efficiency criteria for hydrological model assessment. Advances in Geosciences 5:89-97, Eq. 8. <https://doi.org/10.5194/adgeo-5-89-2005>
  - Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 36. <https://doi.org/10.1007/s44150-021-00015-8>
  - Willmott (1981). On the validation of models. <https://doi.org/10.1080/02723646.1981.10642213>

</details>

### RE

<details>
<summary>Relative Error</summary>

**Relative Error (RE).** Average absolute error as a fraction of the observation.

- **Method:** `relative_error`
- **Formula:** mean(\|pred - obs\| / \|obs\|), over the pairs where obs is not 0.
- **Range:** 0 and above. Best value: 0. Units: fraction.
- **Example:** obs \[0, 2, 4\], pred \[1, 2, 3\] gives 0.125, and the pair with obs = 0 is skipped.
- **Needs:** observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
- **Undefined (NaN with a MetricWarning) when:** every observation is 0. If the predictions are also all 0, the result is 0. Extreme values also give NaN: sums overflow near 1e308. With point\_weights the weighted mean of the ratios is used and does not overflow there.
- **Notes:** MAPE is 100 times this value. MNAE gives the same value. With point\_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
- **References:**
  - scikit-learn maintainers (undated). mean\_absolute\_percentage\_error. <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/MRE.html> (same formula; permetrics calls it MRE).

</details>

### RED

<details>
<summary>Relative Euclidean Distance</summary>

**Relative Euclidean Distance (RED).** Distance from a perfect match in relative mean, relative spread and correlation.

- **Method:** `red`
- **Formula:** sqrt(((mean(pred) - mean(obs)) / mean(obs))^2 + ((std(pred) - std(obs)) / std(obs))^2 + (r - 1)^2), with r the Pearson correlation and std the population standard deviation.
- **Range:** 0 and above. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.22.
- **Needs:** at least 2 points, predictions and observations that are not constant, and an observation mean that is not 0.
- **Undefined (NaN with a MetricWarning) when:** there are fewer than 2 points, either series is constant, or the observation mean is 0. If the predictions equal the observations, the result is 0 even in those cases. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RED is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], RED is 0.09958. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** RED equals 1 - KGE. Solar Forecast Arbiter sets the mean term to 0 when both means are 0. This library gives NaN in that case, because 0 / 0 is undefined.
- **References:**
  - Wu, Liu and Betts (2012). Observationally based evaluation of NWP reanalyses in modeling cloud properties over the Southern Great Plains. J. Geophys. Res. Atmos. 117, D12202. <https://doi.org/10.1029/2011JD016971>
  - Liu, Liu and Endo (2013). Evaluation of Surface Flux Parameterizations with Long-Term ARM Observations. Mon. Wea. Rev. 141:773-797. <https://doi.org/10.1175/MWR-D-12-00095.1>
  - Electric Power Research Institute (2026). Solar Forecast Arbiter metric documentation. <https://forecastarbiter.epri.com/metrics/>
  - Solar Forecast Arbiter core 1.0.1 (2020, MIT license), solarforecastarbiter/metrics/deterministic.py, relative\_euclidean\_distance. <https://solarforecastarbiter-core.readthedocs.io/en/1.0.1/_modules/solarforecastarbiter/metrics/deterministic.html>

</details>

### RelSE

<details>
<summary>Relative Squared Error</summary>

**Relative Squared Error (RelSE).** Squared error of the predictions divided by the squared error of always predicting the observation mean. A value of 1 means no better than the observation mean.

- **Method:** `relative_squared_error`
- **Formula:** sum((obs - pred)^2) / sum((obs - mean(obs))^2)
- **Range:** 0 and above. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.3664 (12 / 32.75).
- **Undefined (NaN with a MetricWarning) when:** the observations are constant, or the observations vary so little against the errors that the ratio is above about 1e308 and cannot be stored as a float. If pred equals obs exactly, the result is 0 even for constant series.
- **Names:** RSE in the review. This library uses RSE for the Residual Standard Error, so this metric is RelSE.
- **Notes:** RelSE = 1 - NSE. The review (row 15) writes the sum in the wrong place. The formula here is the ratio of two sums. Both series are divided by the largest absolute value first, so huge or tiny values do not overflow or underflow.
- **References:**
  - Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 15. <https://doi.org/10.1007/s44150-021-00015-8>

</details>

### Rm

<details>
<summary>Modified Squared Correlation</summary>

**Modified squared correlation (Rm).** The squared correlation of the observations and the predictions, lowered by how far it is from the determination coefficient of the line through the origin.

- **Method:** `modified_squared_correlation`
- **Formula:** r\_m^2 = r^2 \* (1 - sqrt(\|r^2 - r0^2\|)), with r^2 the squared Pearson correlation of the observations and the predictions, and r0^2 the R0^2 of GTcriteria: 1 - sum((obs - k pred)^2) / sum((obs - mean(obs))^2), with k = sum(obs pred) / sum(pred^2). With point\_weights every sum is the weighted sum and every mean the weighted mean.
- How r^2 - r0^2 is computed: not by subtracting the two values. With W the number of pairs (1 with point\_weights), a the mean of obs, b the mean of pred, sxy = sum(obs pred), stt = sum(pred^2), s\_y and s\_t the sums of squared deviations of obs and pred, the difference is W (b sxy - a stt)^2 / (s\_y s\_t stt), which is never negative and is exactly 0 when pred is proportional to obs. Subtracting two rounded values leaves noise of about 1e-16 where the true difference is 0, and the square root turns that into about 1e-8.
- **Range:** 1 or below, with no lower limit. Best value: 1. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] give 0.5714 (r^2 = 0.6713, r0^2 = 0.6491).
- **Needs:** observations and predictions that are not constant, and predictions that are not all 0.
- **Undefined (NaN with a MetricWarning) when:** r^2 or r0^2 is undefined. That happens when the observations are constant, the predictions are constant, or every prediction is 0. If the predictions equal the observations, the result is 1, also in those cases.
- **Notes:** Roy and Roy (2008) write r0^2 as the r^2 with the intercept set to zero and give no formula for it. This library takes r0^2 as the R0^2 of GTcriteria, which is the Golbraikh and Tropsha determination coefficient of the line obs = k pred through the origin (the observations are the fitted quantity). The direction is an assumption. The two directions give different r\_m^2 (pred = k' obs gives the R0'^2 of GTcriteria). Roy and Roy state r\_m^2 in 0 to r^2, but \|r^2 - r0^2\| can exceed 1 when r0^2 is far below 0, and then r\_m^2 is negative. Roy and Roy take r\_m^2 \> 0.5 as a sign of good external predictability. The square root enlarges small differences between r^2 and r0^2. Both series are divided by one power of 2 near the largest absolute value first (an exact division), so values up to 1e308 do not overflow. Values below about 1e-160 times the largest value, in either series, lose digits or give NaN because their squares underflow. The sums are formed with a compensated sum, so the value differs from the exact value by at most a few units in the last digit (4 in the tests) for data whose r^2 is well conditioned. When r^2 is near 0 or obs is nearly constant, r^2 itself loses digits to cancellation, and so does r\_m^2.
- **References:**
  - Roy and Roy (2008). On some aspects of variable selection for partial least squares regression models. QSAR and Combinatorial Science 27(3):302-313, p. 312. <https://doi.org/10.1002/qsar.200710043>
  - Golbraikh and Tropsha (2002). Beware of q2! Journal of Molecular Graphics and Modelling 20:269-276. <https://doi.org/10.1016/S1093-3263(01)00123-1>

</details>

### RMSD

<details>
<summary>Root Mean Square Difference</summary>

**Root Mean Square Difference (RMSD).** Root mean squared error as a percent of the observation mean. Some papers report RMSD in data units. This metric is relative.

- **Method:** `root_mean_square_difference`
- **Formula:** 100 \* sqrt(mean((pred - obs)^2)) / mean(obs)
- **Range:** 0 and above when the observation mean is positive. Negative when the observation mean is negative, and a MetricWarning says so. Best value: 0. Units: percent of the observation mean.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 27.7.
- **Needs:** an observation mean that is not 0.
- **Undefined (NaN with a MetricWarning) when:** the observation mean is 0 (up to rounding). If the predictions equal the observations, the result is 0, also when the mean is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RMSD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], RMSD is 5. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** The denominator is the signed mean, not its absolute value.
- **References:**
  - Riihelä and coauthors (2018). Validation of the SARAH-E Satellite-Based Surface Solar Radiation Estimates over India. Remote Sensing 10:392. <https://doi.org/10.3390/rs10030392>
  - Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 2. <https://doi.org/10.1016/j.rser.2014.07.117>

</details>

### RMSE

<details>
<summary>Root Mean Squared Error</summary>

**Root Mean Squared Error (RMSE).** Square root of the average squared difference. Large errors count more than in MAE.

- **Method:** `root_mean_squared_error`
- **Formula:** sqrt(mean((pred - obs)^2))
- **Range:** 0 and above. Best value: 0. Units: same as the data.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 1.73.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RMSE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], RMSE is 1e199. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **References:**
  - scikit-learn maintainers (undated). root\_mean\_squared\_error. <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_error.html>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/RMSE.html> (same formula).

</details>

### RMSPE

<details>
<summary>Root Mean Square Percentage Error</summary>

**Root Mean Square Percentage Error (RMSPE).** Square root of the average squared percentage error. Large percentage errors count more than in MAPE.

- **Method:** `root_mean_square_percentage_error`
- **Formula:** sqrt(mean(p^2)), with p = 100 \* (obs - pred) / obs, over the pairs where obs is not 0.
- **Range:** 0 and above. Best value: 0. Units: percent.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 26.42.
- **Needs:** observations that are not 0. A pair with obs = 0 is skipped, and a MetricWarning says how many were skipped.
- **Undefined (NaN with a MetricWarning) when:** every observation is 0. If the predictions are also all 0, the result is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RMSPE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e308, 1e308, 1\] and pred \[1, 2, 3\], RMSPE is 141.4. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** The review (row 19) prints sqrt(sum((\|E\|/\|A\|)^2) / (n/100)). That is 10 \* sqrt(mean((E/A)^2)), which is 10 times smaller than the Hyndman and Koehler (2006) value 100 \* sqrt(mean((E/A)^2)). This library follows Hyndman and Koehler. With point\_weights the weights of the skipped pairs are left out and the others are scaled to sum to 1.
- **References:**
  - Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22:679-688, Sect. 2.2. <https://doi.org/10.1016/j.ijforecast.2006.03.001>
  - Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 19. <https://doi.org/10.1007/s44150-021-00015-8>

</details>

### RNP

<details>
<summary>Non-parametric KGE</summary>

**Non-parametric Kling-Gupta Efficiency (RNP).** Distance from a perfect fit, built from a rank correlation, a flow duration curve (FDC) match and a mean ratio. An FDC is the values of one series sorted in order.

- **Method:** `rnp`
- **Formula:** 1 - sqrt((alpha - 1)^2 + (beta - 1)^2 + (r - 1)^2), with
  - r = Spearman rank correlation of pred and obs
  - alpha = 1 - 0.5 \* sum(\|FDC\_pred - FDC\_obs\|), FDC(x) = sorted(x / (mean(x) \* N))
  - beta = mean(pred) / mean(obs)
- **Returns:** the tuple (RNP, r, alpha, beta). RNP is the score, r the rank correlation, alpha the FDC match, beta the ratio of means.
- **Range:** the score is 1 or below, with no lower limit. Best value: 1 for the score, (1, 1, 1, 1) for the tuple. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives (0.7698, 0.8, 0.9455, 1.1).
- **Undefined (NaN with a MetricWarning) when:** there is only 1 point, either series is constant (r is NaN), the observation mean is 0 (alpha and beta are NaN), or the prediction mean is 0 (alpha is NaN). If pred equals obs exactly, the result is (1, 1, 1, 1) even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RNP is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e308, 1e308, 1\] and pred \[1, 2, 3\], RNP is (-1.124, -0.866, 0.8333, 3e-308). NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
- **References:**
  - Pool, Vis, Knight, and Seibert (2018). Evaluating model performance: towards a non-parametric variant of the Kling-Gupta efficiency. Hydrological Sciences Journal 63:1941-1953. <https://doi.org/10.1080/02626667.2018.1552002>

</details>

### RRSE

<details>
<summary>Root Relative Squared Error</summary>

**Root Relative Squared Error (RRSE).** Square root of RelSE. A value of 1 means no better than always predicting the observation mean.

- **Method:** `root_relative_squared_error`
- **Formula:** sqrt(sum((obs - pred)^2) / sum((obs - mean(obs))^2))
- **Range:** 0 and above. Best value: 0. Units: none.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 0.6053 (the square root of 12 / 32.75).
- **Undefined (NaN with a MetricWarning) when:** the observations are constant, or the observations vary so little against the errors that the ratio is above about 1e308 and cannot be stored as a float. If pred equals obs exactly, the result is 0 even for constant series.
- **Notes:** RRSE = sqrt(1 - NSE). Both series are divided by the largest absolute value first, so huge or tiny values do not overflow or underflow.
- **References:**
  - Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 16. <https://doi.org/10.1007/s44150-021-00015-8>

</details>

### RSE

<details>
<summary>Residual Standard Error</summary>

**Residual Standard Error (RSE).** Typical size of an error after correcting for the number of fitted predictors.

- **Method:** `residual_standard_error`
- **Formula:** sqrt(sum((pred - obs)^2) / (N - p - 1))
- **Range:** 0 and above. Best value: 0. Units: same as the data.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] with the default p = 1 gives 2.45.
- **Arguments:** p, the number of predictors in the fitted model, an integer 0 or more (default 1). The intercept is not counted, because the formula already subtracts 1 for it. Other values raise ValueError.
- **Needs:** predictions from a fitted model with p predictors, and more than p + 1 points.
- **Undefined (NaN with a MetricWarning) when:** N - p - 1 is 0 or less. If the predictions equal the observations, the result is 0 even in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, RSE is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], RSE is 1.732e199. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits.
- **References:**
  - NIST/SEMATECH (2012). Residual standard deviation. <https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd431.htm>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/RSE.html> (differs: the permetrics default is p = N / 2, here p = 1).

</details>

### SBF

<details>
<summary>Slope of Best-Fit Line</summary>

**Slope of Best-Fit Line (SBF).** Slope b of the least-squares line that regresses the predictions on the observations (pred = a + b \* obs). A value of 1 means the predictions change one for one with the observations.

- **Method:** `slope_of_best_fit_line`
- **Formula:** sum((pred - mean(pred)) \* (obs - mean(obs))) / sum((obs - mean(obs))^2)
- **Range:** any real number. Best value: 1. Units: none.
- **Example:** obs \[1, 2, 3\], pred \[2, 4, 6\] gives 2.0.
- **Needs:** observations that are not all equal. A single point has no slope.
- **Undefined (NaN with a MetricWarning) when:** all observations are equal. If the predictions equal the observations, the result is 1 even in that case. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, SBF is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], SBF is 0.9. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** Regressing the observations on the predictions gives a different slope, and this metric does not. A slope of 1 does not show agreement, because the intercept a can be nonzero. pred = obs + 10 gives a slope of 1.
- **References:**
  - NIST/SEMATECH (2012). Linear Least Squares Regression. <https://www.itl.nist.gov/div898/handbook/pmd/section1/pmd141.htm>
  - Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 6. <https://doi.org/10.1016/j.rser.2014.07.117>

</details>

### SD

<details>
<summary>Standard Deviation of Residual</summary>

**Standard Deviation of Residual (SD).** Spread of the errors (pred - obs) around their own mean, as a percent of the observation mean. A constant offset in the predictions does not change it.

- **Method:** `standard_deviation_of_residual`
- **Formula:** 100 \* std(pred - obs) / mean(obs), with the population standard deviation (divisor N).
- **Range:** 0 and above when the observation mean is positive. Negative when the observation mean is negative and the errors vary, and a MetricWarning says so. Best value: 0. Units: percent of the observation mean.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 26.5.
- **Needs:** an observation mean that is not 0.
- **Undefined (NaN with a MetricWarning) when:** the observation mean is 0 (up to rounding). If the predictions equal the observations, the result is 0, also when the mean is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, SD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], SD is 4.714. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** The regression residual standard deviation in the NIST handbook divides by the degrees of freedom. This metric divides by N.
- **References:**
  - NumPy maintainers (2026). numpy.std. <https://numpy.org/doc/stable/reference/generated/numpy.std.html>
  - NIST/SEMATECH (2012). Cumulative residual standard deviation plot. <https://www.itl.nist.gov/div898/handbook/pri/section5/pri599.htm>
  - Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 4. <https://doi.org/10.1016/j.rser.2014.07.117>

</details>

### SMAdecomposition

<details>
<summary>SMA Decomposition</summary>

**SMA Decomposition (SMAdecomposition).** Fits a standardized major axis (SMA) line of the predictions on the observations. It also splits the mean square error (MSE) into a lack of accuracy (MLA) and a lack of precision (MLP).

- **Method:** `sma_decomposition`
- **Formula:** with population standard deviations s and the Pearson correlation r (with point\_weights, the weighted forms: means sum(w x), variances sum(w (x - mean)^2), and every mean below is a weighted mean),
  - slope = sign(r) \* s\_pred / s\_obs
  - intercept = mean(pred) - slope \* mean(obs)
  - MSE = mean((pred - obs)^2)
  - MLA = (mean(pred) - mean(obs))^2 + (s\_pred - s\_obs)^2
  - MLP = 2 \* s\_pred \* s\_obs \* (1 - r)
  - PLA = 100 \* MLA / MSE and PLP = 100 \* MLP / MSE (both 0 when MSE is 0)
- **Returns:** the tuple (slope, intercept, MSE, MLA, MLP, PLA, PLP).
- **Range:** slope and intercept are any real number. MSE, MLA and MLP are 0 and above. PLA and PLP are 0 to 100. Best value: (1, 0, 0, 0, 0, 0, 0).
- **Example:** obs \[2, 2, 4, 4, 6\], pred \[1, 2, 3, 5, 4\] gives (0.9449, -0.4017, 1.4, 0.3668, 1.0332, 26.2, 73.8).
- **Units:** slope is unitless, intercept is in data units, MSE, MLA and MLP are in squared data units, PLA and PLP are percent.
- **Undefined (NaN with a MetricWarning) when:** there are fewer than 2 points, or either series is constant. Slope, intercept, MLP and PLP are NaN, and MSE, MLA and PLA stay defined. If the predictions equal the observations, the result is the best value even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, SMAdecomposition is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e154, 2e154, 3e154\] and pred \[2e154, 3e154, 4e154\], SMAdecomposition starts with 1, 1e154, 1e308. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** MSE = MLA + MLP, so PLA + PLP = 100.
- **References:**
  - Correndo and coauthors (2021). Revisiting linear regression to test agreement in continuous predicted-observed datasets. Agricultural Systems 192:103194. <https://doi.org/10.1016/j.agsy.2021.103194>

</details>

### sMAPE

<details>
<summary>Symmetric Mean Absolute Percentage Error</summary>

**Symmetric Mean Absolute Percentage Error (sMAPE).** Average size of the error as a percent of the mean magnitude of the observation and the prediction.

- **Method:** `symmetric_mean_absolute_percentage_error`
- **Formula:** 100 \* mean(\|pred - obs\| / ((\|obs\| + \|pred\|) / 2)), over the pairs where obs and pred are not both 0. With point\_weights the weights of the pairs that are left out are dropped and the others are scaled to sum to 1.
- **Range:** 0 to 200. Best value: 0. Units: percent.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 27.3.
- **Undefined (NaN with a MetricWarning) when:** every pair is (0, 0), but the predictions then equal the observations, so the result is 0 with a MetricWarning. Extreme values also give NaN: sums or differences overflow near 1e308. With point\_weights a pair's sum or difference still overflows there, but the weighted mean of the ratios does not.
- **References:**
  - Makridakis and Hibon (2000). The M3-Competition: results, conclusions and implications. International Journal of Forecasting 16:451-476. <https://doi.org/10.1016/S0169-2070(00)00057-1>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/SMAPE.html> (same formula; this library follows its docs page and reports percent).

</details>

### SPAEF

<details>
<summary>Spatial Efficiency</summary>

**Spatial Efficiency (SPAEF).** Score for how well a predicted map matches an observed map. It combines the Pearson correlation, the ratio of the coefficients of variation (standard deviation divided by mean) and the overlap of the histograms of the standardized values.

- **Method:** `spatial_efficiency`
- **Formula:** 1 - sqrt((a - 1)^2 + (b - 1)^2 + (g - 1)^2), with a the Pearson correlation, b = (std(pred) / mean(pred)) / (std(obs) / mean(obs)) and g = sum(min(K, L)) / sum(K). K and L are the histogram counts of the z-scores of the observations and of the predictions. z = (x - mean(x)) / std(x), with the population standard deviation (divides by N).
- **Returns:** the tuple (SPAEF, a, b, g).
- **Range:** the score is 1 or below, with no lower limit. Best value: 1 for the score, (1, 1, 1, 1) for the tuple. Units: none.
- **Example:** obs \[2, 2, 4, 4, 6\], pred \[1, 2, 3, 5, 4\] gives (0.6572, 0.7559, 1.1339, 0.8).
- **Arguments:** n\_bins is the number of histogram bins, an integer \>= 1, or None (default) for int(round(sqrt(N))), and at least 1. NumPy integers are accepted. Other values raise ValueError.
- **Needs:** maps (or any paired 1-D data) that ErrorMetrics flattens to 1-D. Cell position is not used, there is no area weighting, and pairs with a NaN or an infinity are dropped. Neither mean may be 0. The value depends on n\_bins, so compare SPAEF values only when they use the same n\_bins.
- **Undefined (NaN with a MetricWarning) when:** there are fewer than 2 points, either mean is 0, or either series is constant. All four values are NaN. If the predictions equal the observations, the result is the best value even for constant series.
- **Notes:** Both histograms use the same n\_bins equal-width bins that span the minimum to the maximum of both z-score sets together (the papers say "n common bins"). The authors' Python reference code bins each map over its own range, which this method does not copy. The code of Karpasitis et al. (2026) uses fixed z-score bin edges from -4 to 4 in steps of 0.1, which differs from both this default and the cuneyd code. The default n\_bins is the one in the authors' reference code.
  - The score changes when a constant is added to the predictions, because the coefficient of variation uses the mean. Multiplying either series, or both, by a positive constant does not change the result, up to rounding. Precision falls when the spread of a series is tiny next to its largest value (about 1e-12 of it or less), because digits are lost when the series is divided by its largest value.
  - The coefficient of variation term uses the signed means, as in the papers. For anomaly fields, fields whose mean is near 0, or fields where the predictions and observations have means of opposite sign, that term becomes unstable or negative. For example an observation mean of 5 and a prediction mean of -5 give a negative ratio. MSPAEF has no such term.
- **References:**
  - Demirel, Mai, Mendiguren, Koch, Samaniego and Stisen (2018). Combining satellite data and appropriate objective functions for improved spatial pattern performance of a distributed hydrologic model. Hydrology and Earth System Sciences 22:1299-1315, Sect. 4.1, Eq. 7. <https://doi.org/10.5194/hess-22-1299-2018>
  - Koch, Demirel and Stisen (2018). The SPAtial EFficiency metric (SPAEF): multiple-component evaluation of spatial patterns for optimization of hydrological models. Geoscientific Model Development 11:1873-1886. <https://doi.org/10.5194/gmd-11-1873-2018>
  - Authors' code (MIT): <https://github.com/cuneyd/spaef>

</details>

### SpearmanR

<details>
<summary>Spearman Rank Correlation</summary>

**Spearman Rank Correlation (SpearmanR).** Strength of the monotonic relationship between the predictions and the observations, computed on their ranks.

- **Method:** `spearman_r`
- **Formula:** Pearson correlation of rank(pred) and rank(obs). Tied values get the average of their ranks (scipy.stats.spearmanr).
- **Range:** -1 to 1. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.8.
- **Undefined (NaN with a MetricWarning) when:** there is only 1 point or either series is constant. If pred equals obs exactly, the result is 1 even for constant series.
- **Notes:** Only the order of the values matters, so a monotonic curve such as pred = exp(obs) gives 1.
- **References:**
  - Spearman, C. (1904). The Proof and Measurement of Association between Two Things. <https://doi.org/10.2307/1412159>
  - SciPy maintainers (undated). scipy.stats.spearmanr. <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html>

</details>

### SS

<details>
<summary>Skill Score vs Climatology</summary>

**Skill Score vs Climatology (SS).** Gain over a reference forecast that always predicts the climatology. The climatology here is the mean of the observations.

- **Method:** `skill_score_against_climatology`
- **Formula:** 1 - sum((pred - obs)^2) / sum((obs - mean(obs))^2)
- **Range:** 1 or below, with no lower limit. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.4.
- **Undefined (NaN with a MetricWarning) when:** the observations are constant, or the observations vary so little against the errors that the score is below about -1e308 and cannot be stored as a float. If pred equals obs exactly, the result is 1 even for constant series.
- **Notes:** A score of 0 matches the climatology. A score below 0 is worse. The method takes no other climatology. NSE and EC give the same value. Both series are divided by the largest absolute value first, so huge or tiny values do not overflow or underflow.
- **References:**
  - Nash and Sutcliffe (1970). River flow forecasting through conceptual models part I: A discussion of principles. Journal of Hydrology 10:282-290. <https://doi.org/10.1016/0022-1694(70)90255-6>

</details>

### SSE

<details>
<summary>Sum of Squared Errors</summary>

**Sum of Squared Errors (SSE).** Total of the squared differences between predictions and observations. It grows with the number of points.

- **Method:** `sum_of_squared_errors`
- **Formula:** sum((obs - pred)^2)
- **Range:** 0 and above. Best value: 0. Units: squared data units.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives 12 (errors 1, -1, -1, 3).
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Extreme values give NaN: squares overflow beyond about 1e154, and the sum overflows near 1e308.
- **Notes:** The review (row 14) defines SSE in words as the squared differences between each observation and its mean. That text is wrong for this formula, which uses the squared differences between each observation and its prediction. SSE equals N \* MSE. The observation version is the total sum of squares used in NSE.
- **References:**
  - Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 1, row 14. <https://doi.org/10.1007/s44150-021-00015-8>

</details>

### SSPB

<details>
<summary>Symmetric Signed Percentage Bias</summary>

**Symmetric Signed Percentage Bias (SSPB).** Typical bias as a percent, where too high by a factor and too low by the same factor give values of equal size and opposite sign.

- **Method:** `symmetric_signed_percentage_bias`
- **Formula:** With M = median(ln(pred / obs)) over the pairs where both values are above 0, SSPB = 100 \* sign(M) \* (exp(\|M\|) - 1). For an even number of pairs, the median is the mean of the two middle values.
- **Range:** any real number. Best value: 0. Units: percent.
- **Example:** obs \[3, 4, 8, 10\], pred \[2, 5, 9, 7\] gives -12.7.
- **Needs:** pairs where both values are above 0. A pair with a value of 0 or less is skipped, and a MetricWarning says how many were skipped.
- **Undefined (NaN with a MetricWarning) when:** no pair has both values above 0. If the predictions equal the observations, the result is 0, also when no pair has both values above 0. Also NaN when the result is beyond the float range, that is when \|M\| is above about 705. A pair whose ratio pred / obs overflows or underflows still counts, with ln(pred) - ln(obs).
- **Notes:** Positive means predictions are higher than observations. A prediction twice the observation gives 100, and a prediction half the observation gives -100. Swapping the predictions and the observations changes only the sign. MSA gives the size of the typical error on the same scale. SSPB is eq 14 in section 4.2 of the accepted manuscript LA-UR-17-24737; the published version may number it differently.
- **References:**
  - Morley, Brito and Welling (2018). Measures of model performance based on the log accuracy ratio. Space Weather 16:69-88. <https://doi.org/10.1002/2017SW001669>
  - Accepted manuscript LA-UR-17-24737. <https://www.osti.gov/servlets/purl/1416283>

</details>

### STD

<details>
<summary>Standard Deviation</summary>

**Standard Deviation (STD).** Spread of the observations around their mean. It ignores the prediction values, but drops any observation whose paired prediction is NaN or infinite.

- **Method:** `STD`
- **Formula:** sqrt(mean((obs - mean(obs))^2)), the population form with divisor N. With point\_weights both means are weighted means, sqrt(sum(w (obs - m)^2)) with m = sum(w obs).
- **Range:** 0 and above. Best value: none (descriptive statistic). Units: same as the data.
- **Example:** obs \[2, 4, 4, 4, 5, 5, 7, 9\] gives 2.0.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, STD is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], STD is 8.165e199. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** The sample form with divisor N - 1 gives a larger value.
- **References:**
  - NumPy developers (2026). numpy.std documentation. <https://numpy.org/doc/stable/reference/generated/numpy.std.html>

</details>

### SUSE

<details>
<summary>Scaled and Unscaled Shannon Entropy Difference</summary>

**Scaled and Unscaled Shannon Entropy Difference (SUSE).** Difference between the Shannon entropy of the predictions and of the observations, computed on histograms. The entropy is H = -sum(p \* ln(p)) over the histogram bins, where p is the share of points in a bin. H is 0 when all points sit in one bin and is largest when they spread evenly over the bins. A large SUSE means the two series spread over the bins differently.

- **Method:** `suse`
- **Formula:** max(scaled, unscaled). scaled = \|H(pred) - H(obs)\| with both series on the same n\_bins equal-width bins that span the values of both. unscaled = \|H(pred) - H(obs)\| with each series on n\_bins bins that span its own range.
- **Range:** 0 to ln(n\_bins). Best value: 0. Units: nats (natural log). It is not divided by ln(n\_bins).
- **Example:** obs \[1, 2, 3, 4\], pred \[1, 2, 3, 10\], n\_bins=2 gives 0.5623.
- **Arguments:** n\_bins, an integer of 1 or more (default 10). NumPy integers are accepted. Any other value, including True, raises ValueError.
- **Needs:** the same n\_bins for every SUSE value you compare, because the value depends on n\_bins. At least as many points as bins. With fewer points some bins must be empty, and a MetricWarning says how many.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Extreme values give NaN: sums overflow near 1e308.
- **Notes:** Wu et al. (2026) eq 7-10 write log without a base. The authors' code (mfm.py in github.com/wuzezhen5577/Model-Fidelity-Metric) uses np.log, the natural log, and so does this library. Two different constant series both have entropy 0, so SUSE is 0 for them.
- **References:**
  - Pechlivanidis and coauthors (2014). Use of an entropy-based metric in multiobjective calibration to improve model performance. <https://doi.org/10.1002/2013WR014537>
  - Pechlivanidis and coauthors (2016). Robust informational entropy-based descriptors of flow in catchment hydrology. <https://doi.org/10.1080/02626667.2014.983516>
  - Shannon (1948). A Mathematical Theory of Communication. <https://doi.org/10.1002/j.1538-7305.1948.tb01338.x>
  - Wu, Wei, Lu, Wei, Li, Zhang, Yuan, Liu and Dai (2026). Introducing the Model Fidelity Metric (MFM) for robust and diagnostic land surface model evaluation. Hydrology and Earth System Sciences 30:2651-2666, eq 7-10. <https://doi.org/10.5194/hess-30-2651-2026>

</details>

### TS

<details>
<summary>t-Statistic</summary>

**t-Statistic (TS).** Size of the mean error relative to the spread of the errors, scaled by the number of points. A large value means the bias is large compared with its scatter.

- **Method:** `t_statistic`
- **Formula:** sqrt(N - 1) \* \|mean(pred - obs)\| / std(pred - obs), with the population standard deviation (divisor N). This equals sqrt((N - 1) \* MBE^2 / (RMSE^2 - MBE^2)).
- **Range:** 0 and above. Best value: 0. Units: none.
- **Example:** obs \[10, 20, 30, 40\], pred \[11, 19, 32, 43\] gives 1.464. The errors are 1, -1, 2 and 3.
- **Needs:** an observation mean that is not 0, at least 2 points, and errors that are not all equal.
- **Undefined (NaN with a MetricWarning) when:** the observation mean is 0 (up to rounding), there is one point, or every error is the same nonzero value. If the predictions equal the observations, the result is 0 with a MetricWarning. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, TS is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], TS is 0.5. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits.
- **Notes:** The absolute value discards the direction of the bias. It is a score, not a significance test. No p-value or critical value is computed.
- **References:**
  - Jacovides and Kontoyiannis (1995). Statistical procedures for the evaluation of evapotranspiration computing models. <https://doi.org/10.1016/0378-3774(95)01152-9>
  - Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 8. <https://doi.org/10.1016/j.rser.2014.07.117>

</details>

### TSS

<details>
<summary>Taylor Skill Score</summary>

**Taylor Skill Score (TSS).** Skill from the correlation and the ratio of standard deviations, as used with the Taylor diagram.

- **Method:** `taylor_skill_score`
- **Formula:** 4 \* (1 + r)^4 / ((s + 1 / s)^2 \* (1 + R0)^4), with r the Pearson correlation, s = std(pred) / std(obs) and R0 = 1 (the largest attainable correlation).
- **Range:** 0 to 1. Best value: 1 (r = 1 and s = 1). Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.651.
- **Undefined (NaN with a MetricWarning) when:** there is only 1 point or either series is constant. If pred equals obs exactly, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, TSS is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], TSS is 0.9854. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** The value is 0 when r = -1. s is a ratio of two standard deviations over the same points, so the divisor (N or N - 1) does not matter.
- **References:**
  - Taylor (2001). Summarizing multiple aspects of model performance in a single diagram. Journal of Geophysical Research: Atmospheres 106:7183-7192. <https://doi.org/10.1029/2000JD900719>

</details>

### U2

<details>
<summary>Theil's Inequality Coefficient</summary>

**Theil's Inequality Coefficient (U2).** Forecast error divided by the error of a no-change forecast, which predicts each point as the previous observation.

- **Method:** `theils_u2`
- **Formula:** sqrt(sum((pred\_t - obs\_t)^2)) / sqrt(sum((obs\_t - obs\_(t-1))^2)), for t = 2 to N. This is Theil's ratio on predicted and observed changes. The predicted change is pred\_t - obs\_(t-1), the observed change is obs\_t - obs\_(t-1), and their difference is pred\_t - obs\_t. The first point has no previous observation, so it is not used.
- **Range:** 0 and above. Best value: 0. Units: none.
- **Example:** obs \[10, 11, 12\], pred \[10, 10, 11\] gives 1, a no-change forecast.
- **Needs:** values in time order and evenly spaced.
- **Undefined (NaN with a MetricWarning) when:** fewer than 2 points remain or every observed change is 0. If the predictions equal the observations, the result is 0 even in those cases. Extreme values also give NaN: sums overflow near 1e308.
- **Notes:** A forecast that repeats the previous observation scores 1. Below 1 beats that forecast. Above 1 is worse. Points with a NaN or infinite value are removed first, which can make distant points neighbors, and a MetricWarning reports the removal. Kyriakidis et al. (2015, eq. 3) apply the same ratio to raw values, so a no-change forecast does not score 1 there. Obs 10, 11, 12 with pred 10, 10, 11 gives 0.074 there and 1 here.
- **References:**
  - Theil (1966). Applied Economic Forecasting. <https://archive.org/details/appliedeconomicf0000thei>
  - DescTools, TheilU help page. <https://search.r-project.org/CRAN/refmans/DescTools/html/TheilU.html>
  - Bliemel (1973). Theil's Forecast Accuracy Coefficient: A Clarification. Journal of Marketing Research 10(4):444-446. <https://doi.org/10.1177/002224377301000413> (paywalled; not read).
  - Kyriakidis, Kukkonen, Karatzas, Papadourakis and Ware (2015). New Statistical Indices for Evaluating Model Forecasting Performance. Conference paper, Skiathos Island, Greece, pp. 105-118. <https://www.researchgate.net/publication/301542011_New_Statistical_Indices_for_Evaluating_Model_Forecasting_Performance>

</details>

### U95

<details>
<summary>Uncertainty at 95%</summary>

**Uncertainty at 95% (U95).** Uncertainty score named for the 95 percent level. It combines the SD and RMSD metrics with the normal-distribution factor 1.96.

- **Method:** `uncertainty_95`
- **Formula:** 1.96 \* sqrt(SD^2 + RMSD^2), where SD = 100 \* std(pred - obs) / mean(obs) and RMSD = 100 \* sqrt(mean((pred - obs)^2)) / mean(obs).
- **Range:** 0 and above. Best value: 0. Units: percent of the observation mean.
- **Example:** obs \[10, 10\], pred \[11, 9\] gives 27.72. SD and RMSD are both 10 percent.
- **Needs:** an observation mean that is not 0.
- **Undefined (NaN with a MetricWarning) when:** the observation mean is 0 (up to rounding). If the predictions equal the observations, the result is 0, also when the mean is 0. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, U95 is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], U95 is 13.47. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** SD and RMSD are signed. Squaring removes the sign, so a negative observation mean still gives a nonnegative result. RMSD^2 = SD^2 + MBD^2, so the spread is counted twice. For unbiased normal errors, U95 is about 2.77 standard deviations of the errors, which covers about 99.4 percent of them. It is a summary score for comparing models, not a 95 percent interval.
- **References:**
  - Haque and coauthors (2025). Machine learning models for mechanical properties prediction of basalt fiber-reinforced concrete incorporating graphical user interface. Scientific Reports 15:37029. <https://doi.org/10.1038/s41598-025-20304-2>
  - Gueymard (2014). A review of validation methodologies and statistical performance indicators for modeled solar radiation data: Towards a better bankability of solar projects. Renewable and Sustainable Energy Reviews 39:1024-1034, eq 7. <https://doi.org/10.1016/j.rser.2014.07.117>

</details>

### VAF

<details>
<summary>Variance Accounted For</summary>

**Variance Accounted For (VAF).** Percentage of the observation variance that the predictions account for. A constant offset in the predictions does not lower it.

- **Method:** `variance_accounted_for`
- **Formula:** 100 \* (1 - var(obs - pred) / var(obs)), using population variances.
- **Range:** 100 or below, with no lower limit. Best value: 100. Units: percent.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 45.
- **Undefined (NaN with a MetricWarning) when:** the observations are constant. If pred equals obs exactly, the result is 100 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, VAF is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], VAF is 98.67. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **Notes:** EV is the same value divided by 100.
- **References:**
  - permetrics maintainers (2025). permetrics v1.4.3 regression.py (VAF), the code this formula follows. <https://github.com/thieu1995/permetrics>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/VAF.html> (the code matches; the formula on that page does not).

</details>

### WASPAEF

<details>
<summary>Wasserstein Spatial Efficiency</summary>

**Wasserstein Spatial Efficiency (WASPAEF).** Distance between a predicted map and an observed map. It combines the Pearson correlation, the ratio of standard deviations and a Wasserstein distance between the two sets of values, plus the gap between the means. The Wasserstein distance of order 2 between two sets of equal size is the square root of the mean squared gap between their sorted values. Here each set is first centred and scaled to standard deviation 1.

- **Method:** `wasserstein_spatial_efficiency`
- **Formula:** sqrt((r - 1)^2 + (c - 1)^2 + phi^2), with r the Pearson correlation, c = std(pred) / std(obs) (model over reference) and phi = sqrt(mean((sort(zp) + g - sort(zo))^2)) = sqrt(g^2 + mean((sort(zp) - sort(zo))^2)). zo = (obs - mean(obs)) / std(obs), zp = (pred - mean(pred)) / std(pred) and g = (mean(pred) - mean(obs)) / std(obs). std is the population standard deviation (divides by N).
- **Returns:** the tuple (WASPAEF, r, c, phi).
- **Range:** the score is 0 and above. Best value: 0 for the score, (0, 1, 1, 0) for the tuple. Lower is better, unlike MSPAEF, SPAEF and Esp. Units: none.
- **Example:** obs \[2, 2, 4, 4, 6\], pred \[1, 2, 3, 5, 4\] gives (0.5775, 0.7559, 0.9449, 0.5205).
- **Needs:** maps (or any paired 1-D data) that ErrorMetrics flattens to 1-D. Cell position is not used, there is no area weighting, and pairs with a NaN or an infinity are dropped.
- **Undefined (NaN with a MetricWarning) when:** there are fewer than 2 points, or either series is constant. All four values are NaN. If the predictions equal the observations, the result is the best value even for constant series. If the ratio of the standard deviations or the score is too large to store (for example one series near 1e300 and the other near 1e-300), the score, c and phi are NaN and r keeps its value.
- **Names:** Karpasitis, Hadjinicolaou and Zittis (2026) call this score WSPAEF.
- **Notes:** r does not change when either series is multiplied by a positive constant or shifted by a constant. phi does not change when the same constant is added to both series or when both are multiplied by the same positive constant. It does change when only one series is shifted or rescaled, because the mean gap then changes. c does not change when both series are multiplied by the same factor or when a constant is added to either series, up to rounding. Precision falls when the spread of a series is tiny next to its largest value (about 1e-12 of it or less), because digits are lost when the series is divided by its largest value.
  - Gomez et al. (2024), Sect. 2.1.3-2.1.4, print phi as the Wasserstein distance of order 2, (sum \|x\_i - y\_i\|^2)^(1/2), "applied over the scaled vectors with variance equal to 1". They define the distance generally as the infimum of (E\|X - Y\|^p)^(1/p). This library reads that as follows. (1) Each series is sorted before pairing, because the distance between two empirical distributions pairs order statistics, and the paper says the distance does not consider the position of the values. (2) The sum is averaged (the 1/n of the expectation form), so the score does not grow with the number of grid cells. The printed sum omits 1/n. (3) Each series is centred and scaled to standard deviation 1, and the mean gap enters phi in units of the observation standard deviation, so the score has no units. This reproduces Gomez et al. Fig. 4 (see docs/spatial-behaviour.md). The text of the paper does not state the centring.
  - Karpasitis et al. (2026) differ in three ways. Their text computes phi on the original (unscaled) values. Their code uses 1 - 1/std\_ratio (the ratio inverted) and a scipy order-1 Wasserstein distance between 100-bin histograms of the raw values.
- **References:**
  - Gomez, Barboza, Hidalgo and Alfaro (2024). Comparison of indicators to evaluate the performance of climate models. International Journal of Climatology 44(13):4907-4924, Sect. 2.1.3-2.1.4. <https://doi.org/10.1002/joc.8619>
  - Karpasitis, Hadjinicolaou and Zittis (2026). Geoscientific Model Development 19:345-367. <https://doi.org/10.5194/gmd-19-345-2026>

</details>

### WIA

<details>
<summary>Willmott's Index of Agreement</summary>

**Willmott's Index of Agreement (WIA).** Squared error divided by the largest squared error that deviations from the observation mean can produce. 1 is a perfect match.

- **Method:** `willmotts_index_of_agreement`
- **Formula:** 1 - sum((pred - obs)^2) / sum((\|pred - mean(obs)\| + \|obs - mean(obs)\|)^2)
- **Range:** 0 to 1. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.8889.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Constant observations do not give NaN (the value is 0 unless pred equals obs, which gives 1). Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, WIA is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1e200, 2e200, 3e200\] and pred \[1.1e200, 2.1e200, 2.9e200\], WIA is 0.9959. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. Data whose largest value is below 2^-200 (about 6e-61) are multiplied by a power of two first and the value is scaled back, so tiny data keep their digits. A result below about 2.2e-308 (the smallest normal float) keeps fewer digits. With point\_weights the sums are weighted means and do not overflow; a square or product of two values still can, and the retry above covers it.
- **References:**
  - Willmott (1981). On the validation of models. <https://doi.org/10.1080/02723646.1981.10642213>
  - Also in permetrics v1.4.3: <https://permetrics.readthedocs.io/v1.4.3/pages/regression/WI.html> (same formula).

</details>

### WIAr

<details>
<summary>Refined Index of Agreement</summary>

**Refined Index of Agreement (WIAr).** Willmott's refined index. It uses absolute errors, so large errors weigh less than in WIA.

- **Method:** `refined_index_of_agreement`
- **Formula:** with A = sum(\|pred - obs\|) and B = 2 \* sum(\|obs - mean(obs)\|), the value is 1 - A / B if A \<= B, and B / A - 1 if A \> B (eq 5).
- **Range:** -1 to 1. Best value: 1. Units: none.
- **Example:** obs \[1, 3, 2, 4\], pred \[1, 2, 3, 5\] gives 0.625.
- **Undefined (NaN with a MetricWarning) when:** never for ordinary data. Constant observations with a nonzero error give -1. If pred equals obs exactly, the result is 1 even for constant series. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, WIAr is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs \[1, 2, 3\] and pred \[1e308, 1e308, 1\], WIAr is -1. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point\_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
- **References:**
  - Willmott, Robeson and Matsuura (2012). A refined index of model performance. Int. J. Climatol. 32(13):2088-2094. <https://doi.org/10.1002/joc.2419>

</details>
