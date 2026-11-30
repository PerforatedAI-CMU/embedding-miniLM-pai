# Dendrites for Bi-Encoder Fine-Tuning on FEVER: A Negative Result

CMU INI 14-798 practicum research results with Perforated AI.

## Abstract

We test whether dendrites added by the PerforatedAI library improve the fine-tuning of all-MiniLM-L6-v2 (22.7M parameters) as a bi-encoder retriever on FEVER. The experimental result is defined as a dendrites-on run (`DOING_HISTORY`) minus a dendrites-off control (`DOING_NO_SWITCH`) that uses the same code, data, and hyperparameters. In the final configuration, Perforated Backpropagation (PB) dendrites on the query encoder with a frozen passage encoder, the dendrites-on arm reaches 53.52 ± 0.12 nDCG@10 on the FEVER test set and the control reaches 53.55 ± 0.04 (mean ± std over 6 seeds). The paired difference is −0.02 ± 0.13 points, and PAI kept a dendrite in 1 of 6 runs. Earlier single-seed configurations with gradient-descent (GD) dendrites on a fully fine-tuned model also show no difference (0.00 points). We observe no detectable benefit from dendrites in these settings. Relative to the pre-dendrite peak, the dendrite phases change the dev score by −0.03 to +0.14 points, which is below PAI's 0.25% acceptance threshold in most runs and comparable to the seed-to-seed spread.

## 1. Introduction

Perforated Backpropagation (PB) [1] adds dendrite nodes to selected layers of a trained network and keeps them only if the validation score improves. Its authors report accuracy gains and model compression from dendrites on PyTorch networks in several domains [1], [11]. It has not been tested on dense retrieval with a small sentence encoder, where fine-tuning gains are a few nDCG points and the validation signal is noisy.

The question for this track is narrow. Given a fixed fine-tuning recipe for all-MiniLM-L6-v2 [2] on FEVER [3], does enabling dendrites raise test nDCG@10 relative to an otherwise identical control? A positive answer was the prerequisite for the sponsor's longer-term goal, a data-efficiency claim of equal accuracy from less training data.

This document contributes three things. (1) A controlled protocol in which the dendrites-off arm is a PAI run in `DOING_NO_SWITCH` mode, so the two arms differ only in PAI's switch mode. (2) A query-encoder-only training setup with cached passage embeddings, which makes PB's dendrite-training phase runnable on a bi-encoder and cuts per-epoch time by about 15×. (3) A 6-seed comparison in which dendrites show no detectable effect, together with an account of why PAI rejected most dendrite attempts.

## 2. Related Work

Sentence-BERT [4] established the bi-encoder setup used here, in which queries and passages are embedded independently and ranked by cosine similarity. all-MiniLM-L6-v2 is a 6-layer distilled MiniLM [2] trained in that framework. We evaluate on FEVER through its BEIR [5] and MTEB [6] packaging, and use MTEB's published zero-shot score for this model as the reference for our evaluation code. We train with the multiple-negatives ranking loss (MNRL) [7] with in-batch negatives, the standard recipe for this model family. Our experiments differ from these works in that the training recipe is held fixed and the only manipulated variable is whether PAI may add dendrites.

## 3. Method

### 3.1 Arms

The design has three numbered arms. **#1** is the zero-shot model, all-MiniLM-L6-v2 without fine-tuning. **#2** is the dendrites-off control, a fine-tuning run in which the model is converted by the PerforatedAI library but PAI runs in `DOING_NO_SWITCH` mode and never adds dendrites. **#3** is the dendrites-on run, the same code in `DOING_HISTORY` mode. The reported effect of dendrites is #3 − #2. Arm #1 only verifies the evaluation code and shows the size of the fine-tuning gain. It is never used to measure the dendrite effect.

Using a PAI-converted model for #2, instead of a plain sentence-transformers model, keeps model conversion, checkpoint selection, and early stopping identical across arms. A 50-step probe showed that a `DOING_NO_SWITCH` model gives training losses identical to the unconverted model (maximum difference 1e-6). The parameters added at conversion receive no gradient.

### 3.2 Dendrite insertion and PAI control flow

Dendrites are allowed on the two MLP projections of the last encoder layer, `layer.5.intermediate.dense` and `layer.5.output.dense`. All other linear layers, LayerNorms, and embeddings are tracked by PAI but not perforated. We restrict insertion to one layer to keep each dendrite cycle cheap and the effect attributable.

PAI receives a validation score through `add_validation_score` every 547 training steps (about one quarter of an epoch). A fed score counts as an improvement only if it exceeds the best score so far by more than the relative `improvement_threshold` of 0.25%. When `n_epochs_to_switch` consecutive feeds bring no improvement, PAI reloads the best checkpoint and adds dendrites. If a dendrite cycle ends without an improvement, PAI discards it and retries from the same checkpoint, up to `max_dendrite_tries` = 2 times, and then ends training. Model selection uses only the dev score. The reported model is PAI's `best_model.pt`, loaded with `UPA.load_system`.

We use two dendrite variants. **GD dendrites** are trained by gradient descent together with the rest of the network, as in the open-source PerforatedAI library. **PB mode** uses the licensed `perforatedbp` backend, which adds a separate dendrite-training phase before the dendrites join the network. During that phase the fed dev score stays constant (Figure 3, cycles 1 and 3), which is consistent with the existing weights being held fixed while the dendrite candidates train.

### 3.3 Frozen passage encoder

The final configuration trains only the query encoder. Passages are encoded by a frozen copy of the original all-MiniLM-L6-v2, and all 5,416,568 corpus embeddings are computed once and cached. There are two reasons for this design. First, PB's dendrite-training phase failed when the perforated model was called twice per training step (once for queries, once for passages), which is unavoidable with a shared encoder. With a frozen passage encoder the perforated model is called once per step. Second, dev and test evaluation only need to encode queries, so a quarter-epoch of training plus a dev evaluation takes a median of 31 s instead of 497 s. This makes 6-seed sweeps feasible on one T4.

This design costs accuracy. The single-seed symmetric control (both towers trained, GD setup) reaches 54.13 test nDCG@10, while the query-encoder control reaches 53.55 ± 0.04. Both arms #2 and #3 share this setup, so the cost does not affect #3 − #2.

### 3.4 Learning rate after a restructure

When PAI restructures the model, the optimizer must be rebuilt and the learning rate must return to a value at which new dendrites can train. Our first PB run used a linear schedule that had already decayed to 0 when dendrites were added, so every dendrite cycle trained at lr 0 (run Q3 in Table 2). In the final configuration the optimizer (AdamW) and a `ReduceLROnPlateau` scheduler are created through PAI's `setup_optimizer`. PAI steps the scheduler inside `add_validation_score` and rebuilds both after every restructure, so lr restarts at 3e-7. We verified this in all 6 dendrites-on runs. The logged lr equals 3e-7 at every restructure and never falls below 1.5e-7.

## 4. Experimental Setup

**Data.** FEVER from the `mteb/fever` HuggingFace package. Training uses 140,085 positive query-passage pairs from the train qrels. Batches are built with `NoDuplicatesBatchSampler`, because one passage is the positive for up to 216 queries and a plain shuffle puts a duplicate positive (a false negative for MNRL) into 47% of batches.

**Dev evaluation.** nDCG@10 for the 6,666 dev queries over a fixed 200,000-passage subset of the corpus. The subset contains all dev positives, 20 hard distractors per dev query mined once with the original model, and a random fill (seed 42, held fixed across training seeds). Scoring the full corpus every 547 steps is too slow on a T4. Dev scores are comparable only with other dev scores on this subset. The zero-shot model scores 52.03 on it.

**Test evaluation.** nDCG@10 for the 6,666 test queries over the full 5,416,568-passage corpus, computed once per run on PAI's best checkpoint. Our implementation reproduces MTEB's published zero-shot score for all-MiniLM-L6-v2 (51.93 published, 51.93 ours) in all 12 seed-sweep runs.

**Hardware.** One NVIDIA Tesla T4 (16 GB, fp32 training) on AWS. Numbers from other hardware are not comparable and are not mixed in this document.

**Hyperparameters.** Table 1 lists the configurations. All runs use seed 42 unless stated, batch size 64, AdamW with weight decay 0, mean pooling, MNRL, and dendrites on `layer.5.intermediate.dense` and `layer.5.output.dense`.

*Table 1. Training configurations. "Feed" is the interval at which dev nDCG@10 is passed to PAI. Linear schedules warm up over the first 10% of the scheduled steps, so a 50-epoch schedule is still warming up for the first 5 epochs*

| Setting | Encoders trained | Dendrites | lr | Schedule | Feed | `n_epochs_to_switch` | Max epochs (#3 / #2) |
|---|---|---|---|---|---|---|---|
| S-A | both (shared) | GD | 5e-6 | linear, 50 epochs, 10% warmup | epoch end | default | 50 / none |
| S-B | both (shared) | GD | 1e-6 | linear, 50 epochs, 10% warmup | epoch end | default | 50 / 5 |
| S-C | both (shared) | GD | 1e-6 | linear, 50 epochs, 10% warmup | 547 steps | 2 | 50 / 5 |
| S-D | both (shared) | none (control only) | 3e-7 | linear, 5 epochs, 10% warmup | 547 steps | 2 | none / 5 |
| Q1, Q2 | query only | none (control only) | 3e-7, 1e-6 | linear, 5 epochs, 10% warmup | 547 steps | 2 | none / 5 |
| Q3 | query only | PB | 3e-7 | linear, 5 epochs, 10% warmup | 547 steps | 2 | 50 / (Q1) |
| Q4 (final) | query only | PB | 3e-7 | `ReduceLROnPlateau` (factor 0.5, patience 1 feed), no warmup | 547 steps | 4 | 50 / epochs run by #3 |

All PAI runs use `improvement_threshold` 0.0025 and `max_dendrite_tries` 2. Q4 also sets `cap_at_n` True. In Q4 the control (#2) runs for the same number of epochs as the dendrites-on run (#3) with the same seed, because a `DOING_NO_SWITCH` run never stops on its own. Q4 is run with seeds 42 to 47, chosen before any results were seen. Every run records its full configuration and git commit in `outputs/{RUN_NAME}.json` (Appendix A).

## 5. Results

### 5.1 Fully fine-tuned model with GD dendrites

Table 2 lists the single-seed results. In S-B and S-C, PAI rejected both dendrite tries and returned the pre-dendrite checkpoint, so #3 and #2 select the same model and the difference is 0.00 points. S-A was stopped after epoch 4 without a test evaluation. Its dev score fell from 54.39 after epoch 1 to 49.53 after epoch 4. In all symmetric runs dev nDCG@10 peaked between epochs 1 and 2.5 while training loss kept falling (Figure 1).

*Table 2. Single-seed results, seed 42. nDCG@10 (↑) on the FEVER dev subset and the full FEVER test set, scale 0 to 100*

| Setting | Arm | Best checkpoint (epoch) | Dev | Test | Dendrites kept | #3 − #2 (test) |
|---|---|---|---|---|---|---|
| #1 zero-shot | none | none | 52.03 | 51.93 | none | none |
| S-B | #3 | 2.00 | 54.85 | 54.21 | 0 | 0.00 |
| S-B | #2 | 2.00 | 54.85 | 54.21 | none | |
| S-C | #3 | 2.25 | 54.99 | 54.13 | 0 | 0.00 |
| S-C | #2 | 2.25 | 54.99 | 54.13 | none | |
| S-D | #2 | 2.25 | 55.03 | 54.12 | none | |
| Q1 | #2 | 1.75 | 53.29 | 53.49 | none | |
| Q2 | #2 | 0.50 | 53.26 | 53.47 | none | |
| Q3 | #3 | 0.75 | 53.12 | 53.19 | 0 | −0.30 (vs. Q1) |

![FEVER symmetric fine-tuning, dev nDCG@10 and training loss per epoch for lr 5e-6 (dendrites on) and lr 1e-6 (dendrites off)](outputs/fever_lr_compare_dev_vs_loss.png)

*Figure 1. Fully fine-tuned all-MiniLM-L6-v2 on FEVER, seed 42, batch 64, T4. Top, dev nDCG@10 on the 200k-passage dev subset (scale 0 to 1) after each epoch, with the zero-shot score as a dashed line. Bottom, mean MNRL training loss per epoch. Blue is S-A (lr 5e-6, GD dendrites on, one dendrite added after epoch 3). Orange is the S-B control (lr 1e-6, dendrites off)*

![Dev nDCG@10 per quarter epoch for run S-C dendrites-on, colored by dendrite cycle](outputs/fever_history_seed42_lr1e-6_bs64_t4_stepfeed_dev_ndcg_cycles.png)

*Figure 2. Run S-C, dendrites on (GD dendrites, lr 1e-6, seed 42, T4). Dev nDCG@10 on the 200k-passage dev subset (scale 0 to 1) at every feed to PAI (every 547 steps), colored by dendrite cycle. Dashed lines mark restructures. The circled point is the checkpoint PAI returned (epoch 2.25, no dendrites)*

### 5.2 Query-encoder-only training with PB dendrites, 6 seeds

Table 3 gives the per-seed results of configuration Q4 and Table 4 the summary. PAI kept a dendrite only for seed 42. For seeds 43, 45, 46, and 47 the two arms select the same checkpoint and have identical dev and test scores. For seed 44 the arms select different dendrite-free checkpoints.

*Table 3. Configuration Q4 per seed. nDCG@10 (↑), scale 0 to 100, FEVER dev subset and full test set. "Epochs" is the number of epochs #3 ran before PAI stopped it, which is also the length of the #2 run*

| Seed | #3 test | #2 test | #3 − #2 (test) | #3 dev | #2 dev | Dendrites kept (#3) | Epochs |
|---|---|---|---|---|---|---|---|
| 42 | 53.65 | 53.52 | +0.13 | 53.46 | 53.26 | 1 | 8 |
| 43 | 53.54 | 53.54 | 0.00 | 53.37 | 53.37 | 0 | 6 |
| 44 | 53.29 | 53.57 | −0.27 | 53.19 | 53.34 | 0 | 5 |
| 45 | 53.50 | 53.50 | 0.00 | 53.34 | 53.34 | 0 | 6 |
| 46 | 53.61 | 53.61 | 0.00 | 53.41 | 53.41 | 0 | 6 |
| 47 | 53.55 | 53.55 | 0.00 | 53.33 | 53.33 | 0 | 6 |

*Table 4. Configuration Q4 summary. nDCG@10 (↑), scale 0 to 100, mean ± sample std over 6 seeds (42 to 47) except #1, which is deterministic. No difference is bolded because none was tested for significance*

| Arm | FEVER test | FEVER dev subset |
|---|---|---|
| #1 zero-shot all-MiniLM-L6-v2 | 51.93 | 52.03 |
| #2 dendrites off (`DOING_NO_SWITCH`) | 53.55 ± 0.04 | 53.34 ± 0.05 |
| #3 dendrites on (`DOING_HISTORY`, PB) | 53.52 ± 0.12 | 53.35 ± 0.09 |
| #3 − #2, paired per seed | −0.02 ± 0.13 | 0.01 ± 0.11 |

The paired test difference of −0.02 points is a relative change of −0.04%. It is smaller than the seed-to-seed std of either arm.

## 6. Analysis

### 6.1 Dendrite cycles do not clear the acceptance threshold

The dendrite phases change the dev score by less than PAI's acceptance threshold in 5 of 6 seeds. Table 5 compares the highest dev score reached with dendrites against the pre-dendrite scores. Relative to the highest pre-dendrite score, the dendrite phases changed dev nDCG@10 by −0.03 to +0.14 points. The 0.25% threshold corresponds to about +0.13 points at this score level. These changes are of the same size as the seed-to-seed std of the control's dev score (0.05 points) and of the dendrites-on arm (0.09 points). They are also maxima over several evaluations per run, so they are biased upward relative to a single evaluation.

*Table 5. Configuration Q4, dendrites-on runs. Dev nDCG@10 (↑) on the 200k-passage dev subset, scale 0 to 100, one row per seed. "Saved best" is the checkpoint PAI held when it first added dendrites. "Threshold" is saved best × 1.0025*

| Seed | Saved best | Highest pre-dendrite dev | Highest dev with dendrites | Threshold | Kept |
|---|---|---|---|---|---|
| 42 | 53.26 | 53.32 | 53.46 | 53.39 | yes |
| 43 | 53.37 | 53.37 | 53.37 | 53.51 | no |
| 44 | 53.19 | 53.31 | 53.37 | 53.32 | no |
| 45 | 53.34 | 53.34 | 53.39 | 53.47 | no |
| 46 | 53.41 | 53.43 | 53.40 | 53.55 | no |
| 47 | 53.33 | 53.40 | 53.37 | 53.46 | no |

Seed 42 cleared the threshold because its saved best (53.26) sat 0.06 points below its actual pre-dendrite peak (53.32). That peak, at epoch 1.25, was not saved because it did not exceed the previous best by 0.25%. Measured against the actual peak, the seed-42 dendrite gain is +0.14 points on dev and +0.13 points on test, the same size as the seed-to-seed std of the dendrites-on arm. In seed 42 the two dendrite tries started from the same checkpoint and reached dev peaks 0.21 points apart (53.25 and 53.46, Figure 4), which is larger than the gain itself. Together with the 1-of-6 rate, this indicates that the seed-42 gain is consistent with selection noise.

Figure 3 shows the pattern of a typical rejected run. After each dendrite insertion the first dev score is close to the pre-dendrite best (+0.05 and −0.01 points for the two tries) and then declines within about one epoch, so PAI discards the dendrites.

![Dev nDCG@10 per quarter epoch for seed 45 dendrites-on run, colored by dendrite cycle](outputs/fever_qtower_history_pb_seed45_lr3e-7_plateau_bs64_t4_dev_ndcg_cycles.png)

*Figure 3. Configuration Q4, dendrites-on run, seed 45 (query encoder only, PB dendrites, lr 3e-7, T4). Dev nDCG@10 on the 200k-passage dev subset (scale 0 to 1) at every feed to PAI (every 547 steps), colored by cycle. Cycles 1 and 3 are PB dendrite-training phases, during which the fed score is constant. Cycles 2 and 4 are the two dendrite tries. Both were rejected and PAI returned the epoch-1 checkpoint without dendrites*

![Dev nDCG@10 per quarter epoch for seed 42 dendrites-on run, colored by dendrite cycle](outputs/fever_qtower_history_pb_seed42_lr3e-7_plateau_bs64_t4_dev_ndcg_cycles.png)

*Figure 4. Configuration Q4, dendrites-on run, seed 42, the only run in which PAI kept a dendrite. Axes and colors as in Figure 3. The circled point (epoch 5.0) is the returned checkpoint with one dendrite. Cycle 2 (try 1) and cycle 4 (try 2) start from the same checkpoint*

### 6.2 The seed-44 difference arises before any dendrite is added

The −0.27-point difference for seed 44 does not come from dendrites. The #3 run saved its best at epoch 0.5 (53.19). Its epoch-1.25 score (53.31) missed the threshold by 0.01 points, so PAI entered the dendrite phase at epoch 1.5 and froze the checkpoint. The control continued training and saved a better dendrite-free checkpoint at epoch 1.75 (53.34). The final #3 model therefore comes from earlier in training than the control. One observation remains unexplained. The seed-44 dendrite cycle reached 53.37 at epoch 3.75, above the threshold of 53.32, but PAI did not keep it. We have not determined which reference score PAI compares against at that point.

### 6.3 Fully fine-tuned model

In the symmetric runs dendrites were added after the dev peak. Dev nDCG@10 peaked between epochs 1 and 2.5 and then declined while training loss kept falling (Figure 1). By the time PAI's patience ran out, the model was past its best dev score, and each dendrite cycle continued from a checkpoint that further training would not improve (Figure 2). The lr was also still in warmup during these runs (4.5e-7 at epoch 2.25 for lr 1e-6), because the warmup covered 10% of a 50-epoch schedule. A shorter 5-epoch schedule (S-D) produced a dev plateau instead of a decline but the same peak (55.03 at epoch 2.25) and test score (54.12).

### 6.4 Learning rate differs between arms after the first restructure

The final configuration does not hold lr equal across arms. In #3 every restructure resets lr to 3e-7. In #2 lr keeps halving on plateaus and reaches 1.875e-8 (3e-7 halved four times) by the end of every control run. Arms #2 and #3 are identical up to the first restructure, so this difference affects only checkpoints that #3 trains after dendrites are added. A dendrite gain could therefore come in part from the higher lr. Since no consistent gain appeared, this confound does not change the conclusion, but a positive result in this setup would need a control with matched lr.

## 7. Limitations

- **Seeds.** Q4 uses 6 seeds. With a paired std of 0.13 test points, differences much smaller than about 0.1 to 0.2 points cannot be resolved. All other settings are single-seed, and we draw no conclusion from any single-seed difference.
- **No significance test.** We report mean ± std only.
- **Hardware.** All runs use one T4 in fp32. The A100 environment was not used for this track, and T4 numbers are not compared with A100 numbers.
- **PB on a bi-encoder.** PB's dendrite-training phase did not run with a shared encoder that is called twice per step. We therefore tested PB only with a frozen passage encoder, which lowers the control by about 0.6 test points relative to the single-seed symmetric control. Whether PB dendrites help when both encoders are trained is untested.
- **Untested settings.** Dendrites were inserted only in the last encoder layer's MLP. Other insertion points, other values of `improvement_threshold` and `n_epochs_to_switch`, hard-negative training, a cross-encoder reranker, other datasets in BEIR, other model sizes up to the sponsor's 125M cap, and the data-efficiency (reduced training data) setting were not tested.
- **Dev subset.** Model selection uses a 200k-passage subset. Its scores are not comparable to published dev numbers, and the subset was mined with the zero-shot model.
- **PAI behavior.** The rejection of the seed-44 dendrite cycle (Section 6.2) is not explained.
- **NFCorpus.** An earlier NFCorpus [8] run showed training loss falling while dev nDCG@10 stayed flat, which motivated the move to FEVER. Its numbers are not reported here.

## 8. Conclusion

In the settings tested, dendrites added by the PerforatedAI library produce no detectable change in FEVER test nDCG@10 for all-MiniLM-L6-v2. With PB dendrites on the query encoder, the paired difference is −0.02 ± 0.13 points over 6 seeds, and PAI kept a dendrite in 1 of 6 runs. With GD dendrites on the fully fine-tuned model, PAI kept no dendrites in two single-seed configurations. The dendrite phases move the dev score by amounts comparable to seed-to-seed variation, which is below PAI's 0.25% acceptance threshold in most runs. Further seeds in this configuration would narrow the error bars but would not address the lr mismatch in Section 6.4. Work on this track is paused, and effort moves to the Segment Anything (SAM) [9] segmentation track on AMOS22 [10].

## References

[1] R. Brenner and L. Itti, "Perforated Backpropagation: A neuroscience inspired extension to artificial neural networks," arXiv:2501.18018, 2025.

[2] W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, and M. Zhou, "MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers," in *Proc. NeurIPS*, 2020.

[3] J. Thorne, A. Vlachos, C. Christodoulopoulos, and A. Mittal, "FEVER: A large-scale dataset for fact extraction and VERification," in *Proc. NAACL-HLT*, 2018.

[4] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. EMNLP-IJCNLP*, 2019.

[5] N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, and I. Gurevych, "BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2021.

[6] N. Muennighoff, N. Tazi, L. Magne, and N. Reimers, "MTEB: Massive text embedding benchmark," in *Proc. EACL*, 2023. Results repository revision `8b3219a92973c328a8e22fadcfa821b5dc75636a`.

[7] M. Henderson et al., "Efficient natural language response suggestion for Smart Reply," arXiv:1705.00652, 2017.

[8] V. Boteva, D. Gholipour, A. Sokolov, and S. Riezler, "A full-text learning to rank dataset for medical information retrieval," in *Proc. ECIR*, 2016.

[9] A. Kirillov et al., "Segment anything," in *Proc. ICCV*, 2023.

[10] Y. Ji et al., "AMOS: A large-scale abdominal multi-organ benchmark for versatile medical image segmentation," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2022.

[11] R. Brenner et al., "Exploring the performance of Perforated Backpropagation through further experiments," arXiv:2506.00356, 2025.

## Appendix A. Run index

All runs on one Tesla T4. Commit is the `git_commit` recorded in each run's `outputs/{RUN_NAME}.json`. PAI artifacts for each run are in `pai_runs/{RUN_NAME}/`.

| Setting | Arm | Seed | `RUN_NAME` | Commit |
|---|---|---|---|---|
| S-A | #3 | 42 | `fever_history_seed42_lr5e-6_bs64_t4` | `b2546a7` |
| S-B | #3 | 42 | `fever_history_seed42_lr1e-6_bs64_t4_qtr` | `026155b` |
| S-B | #2 | 42 | `fever_noswitch_seed42_lr1e-6_bs64_t4_diag` | `0d0e89e` |
| S-C | #3 | 42 | `fever_history_seed42_lr1e-6_bs64_t4_stepfeed` | `5f13160` |
| S-C | #2 | 42 | `fever_noswitch_seed42_lr1e-6_bs64_t4_stepfeed` | `7041e4f` |
| S-D | #2 | 42 | `fever_noswitch_seed42_lr3e-7_sched5_bs64_t4_stepfeed` | `2ac9650` |
| Q1 | #2 | 42 | `fever_qtower_noswitch_pb_seed42_lr3e-7_sched5_bs64_t4` | `f6f930b` |
| Q2 | #2 | 42 | `fever_qtower_noswitch_pb_seed42_lr1e-6_sched5_bs64_t4` | `ea444e3` |
| Q3 | #3 | 42 | `fever_qtower_history_pb_seed42_lr3e-7_sched5_bs64_t4` | `6048002` |
| Q4 | #3 | 42 | `fever_qtower_history_pb_seed42_lr3e-7_plateau_bs64_t4` | `2c0a55f` |
| Q4 | #2 | 42 | `fever_qtower_noswitch_pb_seed42_lr3e-7_plateau_bs64_t4` | `9e445f4` |
| Q4 | #3, #2 | 43 to 47 | `fever_qtower_{history,noswitch}_pb_seed{43..47}_lr3e-7_plateau_bs64_t4` | `7f256c3` |

Seed-sweep driver: `run_seed_sweep.py`. Summary statistics: `diagnostics/summarize_seed_sweep.py`, output `outputs/seed_sweep_summary.json`.
