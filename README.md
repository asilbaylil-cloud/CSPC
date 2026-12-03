## PW1 lab A CSPC for physcs and chemistrycspc my cource work repository

- loop 2.0220 s
- numpy 0.0004 s
- speedup 5708.25x
- all 3 tests passed
- at the end the numpy much faster
- create the environment
- branch work started

## PW1 lab B : data,plotting and automation

-what was built :

- observed decay data and compared it with the analytical decay law.
- the observed data follows the same decreasing trend as the analytical decay law
- the Snakefile creates figure.png from decay_observed.csv using plot.py  

## PW2 lab A : motion from tracking data

-what was done :

- c alculated velocity and acceleration from noisy data
- integrated acceleration to recover velocity and position
- mean acceleration: -8.58 m/s2 standard deviation: 28.72 m/s2
- saved the three plots as a motion.png

## PW3 : 

- 1. are they normally distributed

- the Shapiro-Wilk test was used to check the normality of the four continuous variables. the significance level was set to 0.05.
- all four variables had p-values below 0.05. Therefore, the null hypothesis of normality was rejected for all variables.
- Age: p = 0.00607
- Chol: p = 5.91 × 10⁻⁹
- Trestbps: p = 1.80 × 10⁻⁶
- Thalach: p = 6.996 × 10⁻⁵
- none of the four variables can be considered normally distributed according to the Shapiro-Wilk test.


- 2. load the data

- loaded heart.csv using pandas.
- dataset shape: 303 rows and 14 columns.
- selected four continuous variables: age, chol, trestbps and thalach.
- used df.describe() to calculate summary statistics.

- 3. the shape of each variable

- Age: The distribution is unimodal, with most values between 50 and 65 years.
- Chol: The distribution is right-skewed, with a long tail towards higher values.
- Trestbps: The distribution is slightly right-skewed, with most values around 110-140.
- Thalach: The distribution is slightly left-skewed, with most values around 145-175.
- the four distributions were visualised using histograms saved in distributions.png.

- 4. is the effect real?

- the Mann-Whitney U test was used to compare maximum heart rate (thalach) between healthy patients and patients with heart disease.
- disease group mean: 139.26
- healthy group mean: 158.38
- U statistic: 5806.5
- p-value: 1.861 × 10⁻¹³
- since the p-value is below 0.05, there is a statistically significant difference between the two groups. Patients with heart disease have a lower mean maximum heart rate   than  healthy patients.
- disease group SEM: 1.9163
- healthy group SEM: 1.4992
- a bar chart with error bars was created to compare the two group means. The error bars represent the standard error of the mean (SEM).
- the graph agrees with the statistical test: the healthy group has a higher mean maximum heart rate than the disease group.

- 5. do age and maximum heart rate move together?

- spearman correlation was used to investigate the relationship between age and maximum heart rate (thalach).
- spearman correlation coefficient: -0.3916
- p-value: 1.51 × 10⁻¹²
- the results show a moderate negative correlation between age and maximum heart rate. Since the p-value is below 0.05, the correlation is statistically significant.
- this suggests that maximum heart rate tends to decrease as age increases. However, correlation does not imply causation.
- a scatter plot was created and saved as age_thalach.png.


- 6. naive chemical analysis

- benzene correlation with malignancy: 0.3765
- benzene p-value: 4.956 × 10^-35
- cadmium correlation with malignancy: 0.8849
- cadmium p-value: approximately 0
- initially, cadmium showed a much stronger positive correlation with malignancy than benzene.

- 7. controlling for pollution

- the dataset was restricted to patients with pollution_index between 40 and 60.
- number of patients after filtering: 199
- benzene correlation: 0.7093
- benzene p-value: 9.726 × 10^-32
- cadmium correlation: 0.2972
- cadmium p-value: 2.016 × 10^-5
- after controlling for pollution index, the correlation between cadmium and malignancy decreased considerably.
- benzene showed a stronger positive correlation.
- this suggests that pollution index may be a confounding variable in the initial analysis.

## PW4 : 

- A7 — Classification Metrics

- the Decision Tree performed better than KNN across all evaluated metrics.
- it achieved an accuracy of 88.06%, compared to 83.58% for KNN. Its precision was 82.43%, recall was 84.72%, and F1-score was 83.56%.
- for a construction site, False Negatives are particularly dangerous because concrete that does not meet the required strength may be incorrectly classified. Therefore, Recall is an important metric.
- the Decision Tree produced 11 False Negatives, compared to 18 for KNN, making it the better-performing model in this experiment.

- A7 - Threshold Analysis

- Four thresholds (0.3, 0.5, 0.7 and 0.9) were tested using the Decision Tree model.
- All four thresholds produced identical results:
  - Precision: 0.8243
  - Recall: 0.8472
  - F1-score: 0.8356
- Changing the threshold did not affect the classification results.
- This is likely because the Decision Tree produced probabilities sufficiently far from the tested thresholds.
#### Feature Importance Comparison

The following figure compares standardized coefficients,
decision tree importance and permutation importance.
![Feature Importance Comparison](PW4/Figure_5.png)

**Analysis:**

- Cement and age were among the most important predictors of concrete strength.
- Water showed a negative coefficient in the linear regression model.
- Superplasticizer was also important according to the Decision Tree model.
- The three methods produced different rankings because they measure feature importance differently.
- Feature importance shows predictive relationships, not necessarily causal relationships.

# pw4 – data analysis and workflow

## project overview

this project includes two data analysis sessions using python and snakemake.

## session a – concrete data

. downloaded the concrete dataset from uc irvine machine learning repository.
. analysed the data using machine learning methods.
. compared knn and decision tree models.
. calculated accuracy, precision, recall and f1-score.
. analysed feature importance using different methods.
. saved the results and plots.

## session b – wine data

. loaded and scaled the wine dataset.
. applied principal component analysis (pca).
. analysed explained variance and feature loadings.
. visualised wine samples using the first two principal components.
. applied k-means clustering.
. used the elbow method to choose the number of clusters.
. compared clustering results and calculated agreement scores.

## workflow

-snakemake is used to automate both sessions and manage dependencies between files.
- to run the complete workflow:
- bash
snakemake --cores 1
## outputs

. `results/a_metrics.csv`
. `results/b_agreement.csv`
. figures showing the analysis results.

## tools used

. python
. pandas
. numpy
. matplotlib
. scikit-learn
. snakemake

## PW5 how far away was the earthquake

- the p wave arrived at 108.42 s and the s wave at 144.08 s
- using the p wave velocity of 6.2 km/s and the s wave velocity of 3.6 km/s:
- distance to the earthquake: approximately 306.3 km
- uncertainty: approximately ±8.6 km
- estimated origin time: 59.0 s
- using the arrival times instead of the maximum shaking gives a better estimate of the earthquake distance
- in step 7 the spectrogram shows how the frequency content changes over time
- before 108 s, the signal is mostly background noise
- the P-wave appears at approximately 108 s
- the stronger S-wave arrives at approximately 144 s and produces more intense energy
- later surface waves continue for a longer time and are mainly associated with lower frequencies
- the spectrogram shows when different frequencies appear in the seismic record
- in step 8 the magnitude part the max horizontal ground velocity i mean pgv was calculated using the raw N and E channels
- PGV = 1.5105 cm/s
- distance R = 306.3 km
- estimated magnitude M = 6.664
- the distance correction is important because ground motion becomes weaker as the distance from the earthquake increases. Ignoring distance would underestimate the magnitude.
- so an increase of one magnitude unit to a PGV increase by a factor of approximately 3.55 at the same distance