# RadaVis — Phase II: Explaining Radar-Based Velocity Predictions

## 1. Research Objective

In Phase I, we investigated the prediction errors of the Radarize Translation ResNet18 model. We observed that the model sometimes produced different velocity errors for radar inputs with similar ground-truth velocities.

In Phase II, we investigate the model's internal sensitivity to radar input features.

Our main research question is:

**Do low-error and high-error predictions rely on different regions of the radar input, and do different explainable AI (XAI) methods agree about which regions are important?**

## 2. Model and Dataset

We analyze the Radarize Translation ResNet18 model using the `main_0` checkpoint.

The model receives two radar heatmaps:

- `radar_d`: Doppler–Azimuth input
- `radar_de`: second radar input channel

Each channel has a spatial resolution of 60 × 181 input bins. The model predicts two velocity components, \(v_x\) and \(v_y\).

Our analysis uses the held-out sequence `bot_beckman_5thfloor_1`, containing 1,798 frames over approximately 59.9 seconds.

We focus the XAI analysis on the predicted \(v_x\) component.

## 3. Experimental Design

To avoid comparing samples with very different motion conditions, we selected 12 pairs of frames with similar ground-truth velocities but different prediction errors.

Frames were classified using the 25th and 75th percentiles of the two-dimensional velocity error.

We selected candidates with ground-truth speed between 0.2 and 0.3 m/s. Within each pair, the difference between the two-dimensional ground-truth velocity vectors was at most 0.02 m/s.

We also applied temporal separation constraints to reduce the selection of immediately adjacent frames.

The final dataset contains 24 frames: 12 high-error and 12 low-error samples.

| Metric | High-error group | Low-error group |
|---|---:|---:|
| Number of frames | 12 | 12 |
| Mean ground-truth speed | 0.24514 m/s | 0.24605 m/s |
| Mean 2D prediction error | 0.08709 m/s | 0.02322 m/s |

This matching procedure reduces differences in ground-truth motion between the groups, although it does not eliminate all potential confounding factors.

## 4. XAI Methods

### 4.1 Integrated Gradients

We applied Integrated Gradients (IG) to explain the predicted \(v_x\) value.

We used a zero-valued input baseline and 256 numerical integration steps.

IG produces signed pixel-level attributions, indicating how different input regions contribute to the change in prediction relative to the baseline.

We checked the numerical completeness of the attributions. The maximum relative completeness residual across all 24 selected frames was 0.589%.

### 4.2 Occlusion Sensitivity

We independently applied Occlusion Sensitivity to the same 24 frames.

We replaced one local radar input region at a time with zeros and measured the resulting change in predicted \(v_x\).

Each occlusion window covered 6 × 16 input bins. We evaluated 240 windows per frame across the two input channels.

Unlike IG, Occlusion measures the effect of replacing input regions rather than integrating gradients along a baseline-to-input path.

## 5. Results

### 5.1 Channel Attribution

For Integrated Gradients, the average share of absolute attribution belonging to `radar_d` was:

- High-error: 68.99%
- Low-error: 69.15%

For Occlusion Sensitivity, the corresponding values were:

- High-error: 65.62%
- Low-error: 64.54%

Both methods assigned a larger share of their respective sensitivity measures to `radar_d`.

However, the difference between high-error and low-error samples was small in both methods. We did not observe a clear separation between the two groups based on overall channel importance.

Because IG and Occlusion define importance differently, their absolute attribution shares should not be treated as directly interchangeable measurements.

### 5.2 Spatial Attribution Patterns

The mean IG visualizations showed that much of the attribution was concentrated near the central radar band, especially around input rows 20–34.

Both error groups exhibited broadly similar spatial patterns.

This suggests that the overall concentration of attribution in the central band does not, by itself, explain why some matched frames have larger prediction errors.

### 5.3 Comparing IG and Occlusion

To compare the two XAI techniques, we aggregated signed IG attributions over the same spatial windows used for Occlusion.

We then measured spatial agreement using three metrics.

| Agreement metric | `radar_d` | `radar_de` |
|---|---:|---:|
| Mean signed Pearson correlation | 0.2243 | 0.6013 |
| Mean signed Spearman correlation | 0.4274 | 0.4859 |
| Mean top-20% region overlap | 57.29% | 52.08% |

Signed Pearson agreement was higher in `radar_de` for all 24 frames.

However, this result was less consistent for Spearman correlation: `radar_de` had higher agreement in 16 of 24 frames.

The top-20% overlap produced a different pattern. The most influential regions selected by the two methods overlapped more in `radar_d` on average.

This demonstrates that agreement between XAI techniques depends on the evaluation metric.

## 6. Discussion

Our experiments produced three main findings.

**First, overall attribution strength does not clearly distinguish low-error from high-error predictions in our matched sample.** Despite substantial differences in prediction error, the two groups showed similar average channel shares and central-band attribution patterns.

**Second, IG and Occlusion provide complementary but not identical explanations.** Both methods highlight parts of the central radar band, but their signed spatial patterns can differ.

**Third, method agreement is metric-dependent.** Linear signed correlation, rank-based correlation, and overlap of highly influential regions emphasize different properties of the explanations.

Therefore, a single attribution map or agreement statistic is insufficient to characterize the internal behavior of the model.

## 7. Limitations

Our investigation has several limitations.

- The analysis covers only 24 selected frames from one held-out sequence and one model checkpoint.
- Temporal separation reduces immediate repetition but does not guarantee independent observations.
- Both techniques use zero references, and sensitivity to alternative reference values has not yet been established.
- Occlusion can create radar inputs that differ from naturally observed inputs.
- The two methods have different mathematical definitions of importance.
- The spatial windows used in the comparison overlap slightly, so their correlation values should be treated as descriptive rather than independent statistical tests.
- The results focus on \(v_x\); the \(v_y\) output has not been investigated with the same experimental procedure.

The findings should not be generalized to other trajectories, environments, or models without additional experiments.

## 8. Conclusion

In Phase II, we successfully applied and compared Integrated Gradients and Occlusion Sensitivity to the Radarize Translation ResNet18 model.

For velocity-matched low-error and high-error samples, we found similar overall attribution patterns but substantial differences in how the two XAI techniques characterize spatial importance.

Our central conclusion is:

**The explanation of radar-based velocity predictions depends on both the XAI technique and the metric used to compare explanations.**

The next step toward broader validation would be to repeat the analysis on additional sequences and test sensitivity to alternative baselines and occlusion settings.

## 9. Reproducibility

The analysis scripts are stored under:

`notebooks/phase2/human_only/`

The corresponding outputs are stored under:

`results/phase2/human_only/`

The principal visualization files are:

- `04_ig_group_comparison.png`
- `06_occlusion_pilot.png`
- `08_ig_vs_occlusion.png`
- `10_xai_group_comparison.png`
- `12_xai_robustness_labeled.png`

The selected frame indices, numerical attributions, and per-frame comparison metrics are also preserved in the associated NPZ and CSV files.