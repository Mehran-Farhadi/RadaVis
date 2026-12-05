# RadaVis Phase II final verification report

**Verdict: READY FOR SUBMISSION** for the AI-assisted Phase II investigation using the corrected notebook and interaction log. The changes are confined to Markdown. The original experimental code, execution counts, tables, and embedded figures were preserved, and the revised notebook passes Jupyter format and Python syntax validation. No further Colab run or experiment is needed.

## Scope and provenance

The executed notebook contains 34 cells, including 18 code cells with consecutive execution counts and no saved execution errors. I checked every cell, matched all 13 displayed tables to the exports at their displayed precision, and compared the five embedded plots with their 180 dpi counterparts. The ZIP passes its integrity check and contains 29 files: 18 CSVs, nine PNGs, one NPZ, and one JSON file. I checked the ZIP and notebook against the group repository snapshot, the three executed AI-assisted Phase I analysis notebooks, the Phase I Colab handoff, the Phase I documentation, and the Phase II brief quoted in the original request.

| Run item | Finding |
| --- | --- |
| Identifier | `20261126T114205_502084Z` matches the final notebook output and the ZIP directory and metadata. |
| Sequence | `bot_beckman_5thfloor_1`, 1,798 frames numbered 0 to 1797 over 59.90074 s. Relative timestamps and both reference components match the Phase I HTML exactly. |
| Architecture | Radarize Translation `transnet18`, configuration `main_0`. The upstream wrapper passes its input directly to torchvision ResNet18, with a two-channel 7×7 first convolution, stride 2, padding 3, and a 512-to-2 linear head. The notebook checks checkpoint metadata, strips the wrapper prefix, loads all parameters strictly, and uses evaluation mode. The sequence is in the official `main_0` test split. |
| Pipeline | The Phase I script calls Radarize's three-message-buffer preprocessing and nearest-time synchronization. Both maps are 60 Doppler bins × 181 azimuth bins. The notebook uses the saved maps in `radar_d`, `radar_de` order and casts to float32, matching upstream evaluation and the Phase I inference script. Raw model output indices 0 and 1 are forward `vx` and lateral `vy`, in m/s. |
| Colab environment | CUDA, Tesla T4, batch size 32. Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, and Matplotlib 3.10.0. The saved runtimes and figure metadata agree with the recorded versions where they overlap. |
| File identity | `run_info.json` records three SHA-256 digests for the checkpoint, processed radar data, and saved Drive predictions. Their format, file paths, and the code that computes them check out. Confirming the digests against the source bytes and verifying the exact checkpoint loaded require the original files. |
| Verification limits | The Drive prediction array, original radar pixels, checkpoint weights, per-pixel gradient arrays and pre-pooling activations were outside the audit inputs. I checked the code and recorded comparisons for those steps. The derived results below were rebuilt from the files supplied. |

The architecture, test split, component order and preprocessing were checked directly against the original source at commit `cbcb6439b89c068d86a424215ee61edc925191ae` as well as the group code. [Radarize source](https://github.com/ConnectedSystemsLab/radarize_ae/tree/cbcb6439b89c068d86a424215ee61edc925191ae) · [Official dataset and evaluation release](https://zenodo.org/records/11093859)

## Independent numerical checks

### Predictions, errors and groups

I recalculated signed errors as prediction minus reference, 2D error as the Euclidean norm of the two component errors, and reference speed as the norm of the two reference velocity components. These match all frame rows. The speed-bin counts and medians also match. Forward correlation is 0.727476 in the Colab data and 0.727480 in the archive. Predicted forward velocity has smaller RMS step-to-step changes in all 29 complete 60-frame blocks in both versions. The recorded Phase I cases agree within the stated 0.0001 m/s tolerance.

| Component | Recomputed MAE | Recomputed RMSE | Recomputed mean signed error | Recorded max difference from saved Drive predictions |
| --- | ---: | ---: | ---: | ---: |
| Forward | 0.04838080 | 0.066661 | −0.002182 | 2.38418579 × 10⁻⁷ |
| Lateral | 0.02497834 | 0.034616 | +0.005940 | 2.01165676 × 10⁻⁷ |

All values in this table are in m/s. The final column matches the saved execution output and the CSV. Computing it again requires the Drive prediction NPZ. The HTML is a separate prediction trace, with maximum forward and lateral gaps from Colab of 3.5644 × 10⁻⁵ and 2.9571 × 10⁻⁵ m/s.

The independent matcher recovered every threshold and pair in both variants. It uses 0.05 m/s speed bins, at least 20 frames per bin, and the 25th and 75th percentiles of 2D error. It selects one-to-one pairs within the same bin and 60-frame block, with speed and lateral gaps no larger than 0.01 and 0.025 m/s, respectively, and a minimum separation of three frame indices. Selection prioritizes the sum of the two scaled motion gaps, followed by frame indices. There are 32 distinct pairs, 64 distinct matched frames and 20 blocks. Median speed, lateral, time and 2D error gaps are 0.004793 m/s, 0.014323 m/s, 0.491434 s and 0.049641 m/s. The two middle matching bins from 0.20 to 0.30 m/s supply 19 pairs. Three pairs straddle zero in reference forward velocity, so the matches control the stated motion quantities while allowing some differences in direction.

### Why the HTML gives 31 pairs

Applying the same selection code to the values embedded in the HTML gives 31 pairs across 19 blocks. Those pairs are all present in Colab, which adds frames 379 and 394 in block 6. Frame 379's 2D error and its bin's lower quartile change by different small amounts. The frame falls below the cutoff in Colab and above it in the HTML.

| Prediction trace | Frame 379 error, m/s | Low quartile, m/s | Error minus cutoff, m/s |
| --- | ---: | ---: | ---: |
| Colab | 0.021758813 | 0.021760257 | −0.000001444 |
| Archived HTML | 0.021757923 | 0.021755508 | +0.000002416 |

The frame IDs, timestamps and reference components agree. Swapping in just the archived predictions reproduces the 31 pairs. I used the full values stored in the HTML, so the plotted rounding cannot account for the change. The notebook and archive apply the same speed bins and matching calipers in this check. The repository describes Jetson inference for Phase I and the executed notebook records a T4. The files establish the threshold crossing and leave the cause of the original prediction differences unresolved. Dropping the extra pair from the exported Colab summaries changes the paired forward channel-share median from −0.252 to −0.261 percentage points and the final-layer local error offset difference from +0.02250 to +0.02202 m/s. The main interpretation holds.

### Saliency

The notebook takes separate absolute input gradients for each regression output in evaluation mode. The forward pass is framewise, so a sum over batch outputs yields the corresponding per-frame gradients. Group maps normalize each frame across both channels for each output, then weight the contributing blocks equally. The two statistics quantify the fraction of gradient mass on `radar_de` and the fraction of each channel's mass in its 1,086 strongest pixels. Undefined shares are excluded per metric. The 146 exported rows consist of both outputs for 73 unique frames. I independently recomputed the paired block statistics for all variants from them. Pixel-level values, total gradient magnitude, and the exact pixel values in the group maps require the original gradient arrays or a fresh model run.

| Output | Measure | Median high minus low, pp | Middle 50%, pp |
| --- | --- | ---: | --- |
| Forward | `radar_de` share | −0.252 | −0.851 to +0.132 |
| Forward | `radar_d` top 10% | −0.544 | −2.198 to +1.199 |
| Forward | `radar_de` top 10% | −1.065 | −2.003 to +1.637 |
| Lateral | `radar_de` share | −0.471 | −1.047 to +0.154 |
| Lateral | `radar_d` top 10% | −0.693 | −2.150 to +0.894 |
| Lateral | `radar_de` top 10% | −0.373 | −1.251 to +0.916 |

### PCA, full-space neighbors and joint comparison

The NPZ contains an aligned frame ID array and finite float32 feature matrices of shapes 1798×64, 1798×256 and 1798×512. The code collects activations during inference, pools each early or middle feature channel spatially, and removes the hooks after the pass. The final matrix is the output of the model's adaptive average pool. An independently fitted affine map from part of the final matrix recovered both saved outputs on the other rows to within 2.8 × 10⁻⁷ m/s, providing a cross-check on alignment and the linear head structure. The fitted coefficients are unnecessary for the investigation and do not authenticate the original weights.

Independent centered SVD reproduced PC1, PC2, and all 5,394 projected points to numerical tolerance after sign alignment. The final feature space has a dominant variance direction in this sequence. This does not establish how much a PC contributes to the predicted velocities, or whether it explains the errors. Each layer has its own PCA axes. The plot compares organization visually, while the original feature vectors support the numerical comparison.

| Layer | PC1 | PC2 | Combined | Speed-gap advantage, m/s | Motion-matched 2D error-gap advantage, m/s | Motion-matched sign advantage, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `layer1` | 67.54% | 21.04% | 88.59% | 0.01936 | 0.00252 | 4.52 |
| `layer3` | 64.55% | 13.53% | 78.08% | 0.02453 | 0.00585 | 8.18 |
| `avgpool` | 97.17% | 1.50% | 98.67% | 0.02472 | 0.00849 | 11.39 |

I rebuilt all 15,261 layer-by-metric query rows, all 270 block rows, and the depth and sensitivity summaries from the NPZ and frame CSV. Each query uses five cosine neighbors, excluding candidates fewer than 60 frames away. For error and sign, candidates must be in the same speed bin and within 0.025 m/s of the query's reference `vx`. For sign, both query and candidate must have absolute forward error above 0.01 m/s. The baseline is the mean over the same eligible pool, which is the expected score for a uniform sample of five candidates. It answers a conditional descriptive question. Within-bin speed and lateral motion can still differ, and predictions and errors are linked by construction. There were 1,798 speed, 1,773 error-magnitude and 1,516 sign queries per layer. A float64 cross-check gave the same interpretation, with the main medians changing by at most about 0.00013 m/s for the gap metrics and no change for sign.

Within the same 30 blocks, the median final-minus-early advantage was +0.004497 m/s for speed, +0.006205 m/s for error and +8.570649 percentage points for sign. Gains were positive in 22, 29 and 27 blocks, respectively. The middle 50% for the speed change included zero. Since the linear head reads the final representation directly, matching reference motion can make similar predictions lead to similar errors. The result describes an association with reference-measured error. It supplies no independent test of error detection by the model.

| Joint comparison on the same 32 pairs | Low block median | High block median | Median paired difference |
| --- | ---: | ---: | ---: |
| Own 2D error, m/s | 0.020370 | 0.068635 | +0.047852 |
| Forward `radar_de` share, % | 40.273988 | 39.946820 | −0.251975 pp |
| Final-layer local error offset, m/s | −0.012405 | +0.010100 | +0.022503 |

The local error offset compares the neighbors' mean error level with the mean level of the same query's eligible candidates. The joint result shows that similar normalized local gradient shares can coexist with different error levels around those frames in feature space. It compares two complementary views of the same cases. It cannot establish equal absolute sensitivity or identify a cause of the errors.

### Temporal sensitivity

- Omitting frames 546–559 removes 14 reference values repeated at a speed of 0.186819 m/s. The reference speed bin shrinks from 216 to 202 frames and each outer-quartile pool drops from 451 to 448 overall. That bin contributes zero pairs in both runs. All 32 pair identities and all six main saliency summaries agree exactly. The omitted frames have zero eligible motion-matched candidates in either direction under the 60-frame rule. The error and sign query results are identical. Speed queries fall to 1,784 and the largest median change is about 0.00031 m/s. The main PCA is fitted once on all frames.
- The wider saliency check keeps the same 32 pairs and uses 13 contributing 120-frame blocks. It changes aggregation only. Median effects range from −0.63 to −0.22 pp. Both channel-share middle-50% intervals fall below zero under this coarser grouping, consistent with a small negative tendency and inconclusive evidence for a stable difference.
- The wider neighbor check raises the minimum separation from 60 to 120 frames as well as using 15 larger query blocks. It reproduces the depth pattern for error and sign and shows that the middle layer slightly exceeds the final layer for speed (0.02859 versus 0.02809 m/s). The final-layer error and sign advantages are 0.00856 m/s and 12.05808 pp.
- The minimum observed three-frame pair gap is about 0.10 s. The minimum 60- and 120-frame neighbor gaps are about 1.98 s and 3.98 s. These choices reduce short-range overlap and dependence. Nearby blocks and reused neighbors can still share motion and scene context. All reported intervals are descriptive quartiles of block means. There are no independence-based confidence intervals or significance tests.

## Figures and grading read

I visually inspected all nine exports. The case figures show pairs 192/386, 1681/667, 656/1050, 1676/1378 and 188/62 with the correct input channels, frame labels, speeds and 2D errors. The case gradient scales use a common cap per output across all five pairs and label m/s per stored input unit. The maps use Doppler and azimuth bin indices. This is consistent with the stored array coordinates. In the aggregate figure, group colors and scales are consistent, and the independent difference scale marks percentage points per bin. The saliency and neighbor block comparisons are readable and distinguish observed block means from interquartile summaries. The PCA plot labels each layer and component variance, uses consistent variables and color scales down columns, and shows overlapping and gradually changing regions. Five figures are embedded in the notebook at a different resolution. The other four Phase I case views are present in the ZIP as the notebook describes. The figures require no corrections.

The notebook follows a clear sequence from Phase I observations to hypotheses, data checks, group construction, two techniques, sensitivity and a joint discussion. The code is readable and the exploratory choices are documented. The main use of the final representation and the limits of normalized saliency are explained. The original model and saliency references are appropriate. The final code output contains a historical message to download a notebook for interpretation. The executed notebook includes the revised discussion and the completed conclusion. [Radarize paper](https://arxiv.org/abs/2311.11260) · [Input-gradient saliency reference](https://arxiv.org/abs/1312.6034)

## Hypotheses as written

| Hypothesis | Exact notebook wording for expected pattern and check | Assessment |
| --- | --- | --- |
| H1. Saliency and error | At similar reference speeds and lateral velocities, low- and high-error frames differ in how gradient mass is distributed across channels or concentrated in each channel. We look at the size and direction of differences across time blocks. | Inconclusive. The main medians tilt negative, but every observed middle-50% interval crosses zero. Similar gradient mass summaries can coexist with local spatial shifts. |
| H2. Representation neighborhoods | In pooled feature space, nearby frames have more similar reference speeds and, among frames with comparable reference motion, more similar 2D errors than the eligible candidate set. We assess speed and error separately. | Supported for this sequence and eligibility design. The magnitude and speed advantages are positive at all three layers and persist in the wider check. Other sequences and tighter motion restrictions could behave differently. |
| H3. Change with depth | Deeper representations show stronger neighbor similarity for speed or prediction error. We compare early and final stages within the same time blocks and examine both 2D error and forward-error sign at comparable reference motion. | Strongest for error magnitude and sign. Speed similarity improves from early to later layers overall, with limited evidence for a steady increase through every layer. |

## Submission requirements and remaining items

The official Phase II scientific brief asks for a continuation from Phase I where possible, investigation of model outputs using internal evidence, at least two compared or combined techniques, and a meaningful representation-space analysis. The notebook satisfies each. The two techniques are input-gradient saliency and intermediate representation analysis using PCA and full-dimensional nearest neighbors. The joint table compares them directly. The group repository also specifies completed code and analysis, AI interaction records for both phases, slides and a recorded presentation of up to ten minutes for the overall final submission.

- **Essential corrections, completed.** The revised notebook identifies why the archived and Colab match counts differ, states the error-sign restriction accurately and clarifies the temporal sensitivity results. The updated first-person log records the user's execution and ChatGPT's design, implementation, verification and writing contribution. There are no outstanding scientific corrections for the pair.
- **Recommended.** Keep the existing run export available alongside the notebook if the repository or portal permits it. The CSVs, features, figures and metadata support auditability. The brief available here establishes no separate requirement to upload each type. Keep the Drive inputs or their documented acquisition paths available for end-to-end reproduction.
- **Optional.** A README link to the finished Phase II notebook and the run export can help readers find them. A third explanation technique, further model training and additional experiments are unnecessary.
- **Pair handoff.** Use `RadaVis_Phase2_AI_Assisted_Submission.ipynb` and `RadaVis_Phase2_AI_Interaction_Log.md`. The companion submission ZIP contains those two files. In the repository, `notebooks/phase2/` and `reports/phase2/ai_logs/` follow the existing organization.
- **Group handoff.** Keep both pairs' independent work and applicable Phase I and Phase II AI records in the group submission. Include the slides and video described in the README. The available official Phase II brief and repository do not establish the final portal's exact URL or ZIP rules, required folder names, or deadline. Original radar data and the checkpoint are already referenced and are excluded from the pair ZIP.
