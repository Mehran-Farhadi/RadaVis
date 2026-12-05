# RadaVis | Phase II AI interaction log

**Course** AI and Visualization, Johannes Kepler University Linz  
**Pair** AI-assisted  
**AI tool** ChatGPT  
**Model and recording** Radarize Translation ResNet18 (`transnet18`, `main_0`), `bot_beckman_5thfloor_1`

## 1. Purpose

This is our record of how we used ChatGPT to support our Phase II investigation. The entries summarize our recorded exchanges. The Phase I AI interaction record is separate and is available in the group repository.

## 2. Interaction overview

| Entry | What we asked for or did | Outcome |
| --- | --- | --- |
| AI-II-01 | Read the brief, review Phase I and choose methods | Gradient saliency and pooled representations with PCA and nearest neighbors |
| AI-II-02 | Request a Colab notebook and check which files it needed | ChatGPT built the notebook. One of us confirmed the three inputs were in Drive. |
| AI-II-03 | Run the notebook, upload the executed results and ask for a review | The run produced the figures and tables. ChatGPT reviewed them and helped write the interpretation. |
| AI-II-04 | Export the results and request a fresh audit before submission | ChatGPT traced the extra matched pair and revised the notebook text. |

## 3. AI-II-01 · Assignment and Phase I findings

We asked ChatGPT to help us understand what Phase II needed to add to our group's Phase I work. The course asked each pair to use at least two explanation techniques and compare what they showed. We shared our repository and asked ChatGPT to review the executed Phase I notebooks, figures, scripts and AI log before suggesting what to investigate.

We pointed to Phase I frames 656 and 1050. They had similar reference speeds but quite different prediction errors. We also asked ChatGPT to carry forward the speed-dependent forward error and check whether the repeated reference values in frames 546–559 mattered. We kept the same recording and pretrained model to connect Phase II to the earlier investigation.

We asked for separate input-gradient maps for the forward and lateral predictions and proposed PCA of intermediate activations. We chose these approaches because they address different questions. The gradients show which radar bins the output is locally sensitive to, while the activations show how the network groups inputs. ChatGPT suggested comparing low- and high-error frames at similar reference motion and adding nearest-neighbor comparisons in the full feature vectors so we could check the patterns seen in PCA.

## 4. AI-II-02 · Notebook and Drive files

We asked ChatGPT to build a complete Colab notebook and gave it the Phase I repository and the Colab handoff. ChatGPT wrote the code for loading and checking the inputs, reproducing predictions, matching frames, computing gradients, extracting features and exporting the results. It also wrote the plots and the checks for different choices of time blocks and for omitting frames 546–559.

One of us checked that the three Phase I files were already in Google Drive before running the notebook. They were the pretrained `transnet18_main_0.pth` checkpoint, the processed radar NPZ and the saved Phase I predictions NPZ. ChatGPT reported doing a local software check with synthetic radar inputs and weights before the Colab run.

## 5. AI-II-03 · Colab execution and interpretation

One of us ran the notebook in Google Colab on a Tesla T4 and uploaded it so ChatGPT could check the figures, tables, method and interpretation. The run used 1,798 frames and produced 32 low- and high-error pairs across 20 time blocks. The run reported how closely the new predictions matched the saved Phase I predictions.

We asked ChatGPT to help us complete the discussion, limitations and conclusion based on the results. It checked the outputs and drafted the interpretation. The saliency summaries left H1 inconclusive. Feature neighbors tended to have more similar speeds and errors in this recording. The results across depth were clearer for error magnitude and forward-error sign than for speed. We used that interpretation in the final notebook and kept the original Colab output.

## 6. AI-II-04 · Export and final verification

One of us exported the Colab results and uploaded the ZIP with the final executed notebook. We asked ChatGPT to check the figures, tables, feature vectors and run details against the notebook and to recompute whatever the exports made possible. We also asked it to explain why the archived Phase I HTML gave 31 pairs while the Colab run gave 32.

ChatGPT rebuilt the matched groups and found that frame 379's error fell on different sides of the low-error cutoff in the two versions. It checked that removing the extra pair had little effect on the main comparisons. It also recomputed PCA and the neighbor results from the pooled activations and checked the block summaries from the saliency metrics. The raw radar inputs, checkpoint and saved prediction NPZ were in Drive, so this audit used the files we supplied and the recorded Colab checks for those parts of the run.

We asked ChatGPT to make any necessary corrections before submission. It updated the notebook text to explain the extra pair, clarify the sign comparison and describe the sensitivity results more precisely. It preserved the executed code, figures and numerical outputs. ChatGPT also helped write and revise this log from the recorded exchanges.

## 7. Phase II files

- `RadaVis_Phase2_AI_Assisted_Submission.ipynb` contains the executed investigation and the revised discussion.
- `RadaVis_Phase2_AI_Interaction_Log.md` records how we used ChatGPT and how one of us worked in Colab.
- The exports from run `20261126T114205_502084Z` contain the figures, numerical results, pooled activations and run information.
