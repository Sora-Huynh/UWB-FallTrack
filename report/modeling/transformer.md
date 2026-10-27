# Compact Transformer: methodology and OOF results

Author: Tai Nguyen Thanh
Experiment: 13-fold development evaluation on training streams
Status: verified aggregate results and GRU comparison; event-level error examples and controlled cost comparison pending

## Main finding

The compact Transformer achieved a pooled out-of-fold (OOF) ranking score of **0.844797**,
defined as the mean event F1 at temporal IoU thresholds 0.1, 0.3 and 0.5.
At tIoU 0.3, it detected 164 of 186 evaluable falls, with 28 false positives and
22 false negatives over approximately 6.182 hours. These are development results
on the published training streams, not official held-out test results.

The newly supplied GRU baseline achieved 0.820799 under the same shared evaluation
protocol. Transformer improves the pooled ranking score by 0.023999 (2.40
percentage points), with ten more true positives but nine more false positives
at tIoU 0.3. This is a detection-versus-false-alarm trade-off, not a uniform win.

## Assignment coverage

| Requirement from section 03 of the model development plan | Evidence in this report | Status |
|---|---|---|
| Compare event F1, false alarms and missed falls with GRU | Q1: pooled metrics, per-stream comparisons and training differences | Answered descriptively |
| Locate short-fall and start/end errors with eight-frame tokens | Boundary summaries and stream counts; no event-level duration analysis yet | Partly answered |
| Assess the gain against time and memory | Q3: parameters and Transformer cost; hardware mismatch stated | Qualified conclusion; matched resource benchmark missing |
| Explain positional information, Q/K/V and per-frame outputs | Methodology, including an illustrative weighted-value example | Covered |
| Check whether patching causes boundary/short-fall failures | No controlled patch-size comparison supplied | Not established |

## 1. Verification of submitted outputs

The supplied files comprise one pooled OOF report and 13 manifest/report pairs.
Fold IDs cover 0 through 12 exactly. Every manifest contains 10 fit streams,
two tuning streams and one held-out scoring stream, with disjoint roles and
the expected cyclic tuning split. All 13 manifests report completion.

Architecture, training configuration, shared protocol and recorded source hashes
are identical across folds. Each manifest's held-out ranking score agrees with
its paired report. For all four reported tIoU thresholds, summing per-fold TP,
FP, FN, ignored ground-truth events and ignored predictions reproduces the
pooled report's counts. Recomputing F1 from pooled counts and averaging the
0.1/0.3/0.5 F1 values reproduces 0.8447971781.

This is a consistency audit of the submitted JSON outputs. Predictions were not
re-scored here because the predictions CSV and official evaluator package were
not provided with this batch. Normalization provenance and checkpoints were
not independently inspected. Identical source hashes identify the code used;
the Git revision alone does not prove that all model files were committed.

## 2. Methodology

### Data and evaluation split

The model uses six preprocessed log-amplitude channels: frame differences and
EMA background residuals for three radars, with 88 pooled range bins at 50 Hz.
Each input window has shape `(6, 1280, 88)`, covering 25.6 seconds, with a
640-frame sliding stride. The cache is unscaled. The supplied implementation
fits normalization separately from the ten fit streams of each fold.

For fold i, train_i is held out for scoring, the next two train streams
cyclically are used for tuning, and the remaining ten streams fit model weights.
Seed 42 is used in each fresh fold. Neither validation nor official test streams
are used by the training script. Checkpoint and score threshold are chosen by
pooled official event F1 on the two tune streams. No refitting on the tune
streams occurs before held-out prediction.

Frame labels are 1 for valid falls, 0 for background, and -1 for ignored falls.
The weighted binary cross-entropy loss excludes -1 labels. Positive class
weight is calculated from fit labels and capped at 20; the manifests record
20 in every fold. All fit windows are retained and shuffled during training.
The tuning and scoring streams retain their natural time distribution.

### Architecture and attention

Eight consecutive frames are concatenated into a 4,224-value patch and linearly
projected to 64 dimensions. A 1,280-frame window therefore becomes 160 tokens.
Learned positional embeddings encode token order. Two Transformer encoder
layers use four attention heads each, feedforward width 128, GELU, pre-layer
normalization and dropout 0.1. The model has **348,232 trainable parameters**.

For an illustrative token i, representing 0.16 seconds of input, learned
projections produce query q_i, key k_i and value v_i. Attention compares q_i
with the keys of all valid tokens in the window:

`a_ij = softmax_j(q_i dot k_j / sqrt(d_head))`, with `d_head = 16`.

The resulting vector is `z_i = sum_j(a_ij * v_j)`. Multiple heads learn different
relationships, and encoder residual/feedforward layers further transform the
vectors. This combines information from motion before, during and after a
possible fall. It is a learned representation, not yet a fall probability.

For a simple numerical illustration (not a measured attention map), suppose one
head assigns weights `[0.15, 0.70, 0.15]` to three tokens representing motion
before, during and after a fall. Its value output is
`0.15*v_before + 0.70*v_during + 0.15*v_after`.
If two displayed coordinates of the value vectors are `[1,0]`, `[0,2]` and
`[1,1]`, these coordinates become `[0.30,1.55]`. Real heads here have sixteen
coordinates and attend across all 160 valid tokens, not just these three.
The output is still a feature vector; the later prediction head produces frame
logits. Attention weights alone do not prove that a token caused a fall.

A final linear head maps each token to eight frame logits, restoring 1,280
frame outputs in the original order. Sigmoid is applied once to obtain scores.
Although each token spans eight frames, the model outputs eight separate
scores per token: predicted boundaries are **not restricted to a 0.16-second
grid**. Padding masks use actual stream length; ignored annotations do not
remove real signal from the attention context.

### Training and event generation

AdamW uses learning rate 0.0003 and weight decay 0.01; batch size is 8 and
gradient clipping is 1. CUDA mixed precision is used during training.
The budget is at most 20 epochs, with early stopping after five epochs without
an improvement in tuning event F1. Each epoch's threshold search considers
0.05 through 0.95 in steps of 0.05. Equal scores select the higher threshold;
equal checkpoint scores retain the earlier epoch.

Window predictions are stitched with the shared centre-ownership rule,
covering stream edges. Event extraction smooths 25 frames, uses a low threshold
at half the selected high threshold, merges gaps shorter than 0.8 seconds, and
keeps events at least 0.6 seconds long. All such settings remain fixed across
folds. Only the high threshold is tuned per fold.

Evaluation uses the official event evaluator with flagged falls ignored.
Pooled OOF metrics are obtained by pooling predictions/counts across the 13
held-out streams, not by averaging stream F1 values.

## 3. Aggregate results

| tIoU | TP | FP | FN | Precision | Recall | Event F1 | FP/hour |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 172 | 20 | 14 | 0.8958 | 0.9247 | 0.9101 | 3.235 |
| 0.3 | 164 | 28 | 22 | 0.8542 | 0.8817 | 0.8677 | 4.529 |
| 0.5 | 143 | 49 | 43 | 0.7448 | 0.7688 | 0.7566 | 7.926 |
| 0.7 | 77 | 115 | 109 | 0.4010 | 0.4140 | 0.4074 | 18.603 |

**Ranking score: (0.910053 + 0.867725 + 0.756614) / 3 = 0.844797.**
This is not accuracy and should not be described as 84.48% of all frames or
falls being correct. The arithmetic mean of the 13 stream ranking scores is
0.840824; it is a separate descriptive statistic, not the official pooled score.

At tIoU 0.3, 173 flagged ground-truth events and 68 predictions overlapping
ignore zones are excluded according to the official rule. The evaluation
therefore covers 186 evaluable falls out of 359 annotated training falls.
Performance on ignored low-quality/review cases is not established by these
scores. Precision is 85.42% and recall is 88.17% on the evaluable events.

### Boundary quality

| Measure, matched events at tIoU 0.3 | Value |
|---|---:|
| Mean absolute start error | 0.470 s |
| Median absolute start error | 0.300 s |
| Mean absolute end error | 0.436 s |
| Median absolute end error | 0.320 s |
| Mean tIoU | 0.6763 |
| Start error within 0.5 s | 68.29% |
| End error within 0.5 s | 70.73% |
| Start error within 1.0 s | 87.20% |
| End error within 1.0 s | 92.07% |

F1 drops by 0.1534 from tIoU 0.1 to 0.5, and reaches only 0.4074 at 0.7.
This indicates that accurate temporal localization remains more difficult than
loose-overlap detection. Stricter matching can turn a roughly localized
prediction into both an FP and an FN; the rising FP count across tIoU thresholds
does not mean that the detector generated more intervals.

Smaller reported boundary errors at stricter tIoU thresholds describe a more
selective subset of successfully matched events, not improved predictions.
The annotations themselves also have timing uncertainty, as documented by the
organizers, so fine boundary differences should be interpreted cautiously.

The reported negative mean latency (-0.206 s at tIoU 0.3) is not evidence of
anticipatory or real-time fall detection. This pipeline is offline, uses future
context, and the CSV alarm time defaults to predicted interval start.

## 4. Per-stream results

All TP/FP/FN columns below use tIoU 0.3. F1 mean averages 0.1/0.3/0.5 within
the individual held-out stream. The epoch and threshold come only from tune.

| Stream | F1 mean | TP | FP | FN | Best epoch | Threshold | Fit+tune (s) | Inference (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train_00 | 0.7619 | 14 | 6 | 1 | 17 | 0.20 | 192.76 | 0.625 |
| train_01 | 0.8571 | 15 | 3 | 2 | 9 | 0.95 | 135.40 | 0.663 |
| train_02 | 0.9091 | 15 | 1 | 2 | 7 | 0.90 | 114.07 | 0.596 |
| train_03 | 0.8485 | 14 | 2 | 3 | 16 | 0.90 | 187.66 | 0.603 |
| train_04 | 0.9495 | 16 | 1 | 0 | 9 | 0.95 | 145.53 | 0.754 |
| train_05 | 0.8333 | 10 | 1 | 3 | 20 | 0.95 | 222.64 | 0.792 |
| train_06 | 0.9630 | 13 | 0 | 1 | 12 | 0.95 | 188.04 | 0.773 |
| train_07 | 0.8000 | 10 | 3 | 2 | 10 | 0.90 | 229.12 | 0.607 |
| train_08 | 0.7356 | 11 | 3 | 4 | 12 | 0.95 | 169.95 | 0.596 |
| train_09 | 0.8750 | 14 | 3 | 1 | 9 | 0.65 | 156.29 | 0.606 |
| train_10 | 0.8889 | 7 | 0 | 1 | 5 | 0.95 | 94.80 | 0.645 |
| train_11 | 0.8421 | 18 | 1 | 1 | 14 | 0.95 | 190.50 | 0.620 |
| train_12 | 0.6667 | 7 | 4 | 1 | 12 | 0.85 | 169.89 | 0.394 |

The highest stream score is train_06 (0.9630), and the lowest is train_12
(0.6667), followed by train_08 (0.7356). Train_00 and train_12 contribute
10 of the 28 false positives combined. Train_08 has four false negatives,
the largest count for one stream. These observations identify streams to
inspect; the JSON reports alone cannot identify their activities or causes.

Selected thresholds range from 0.20 to 0.95. This shows that different tuning
pairs selected different operating points; it does not justify replacing all
thresholds with a new value fitted to OOF. Best epochs range from 5 to 20.
No learning-curve conclusion is drawn because epoch histories were not supplied.

## 5. Compute cost

Environment: Python 3.12.10, PyTorch 2.7.1+cu128, NVIDIA GeForce RTX 5070 Laptop
GPU, Windows 11; batch size 8. Model size is 348,232 parameters.

| Measure | Observed value |
|---|---:|
| Total fit+tune time across 13 folds | 2,196.66 s = 36.61 min |
| Mean fit+tune time per fold | 168.97 s |
| Fit+tune time range | 94.80–229.12 s |
| Total held-out inference time | 8.273 s |
| Mean held-out inference time per stream | 0.636 s |
| Peak CUDA allocated memory, per-fold range | 100.96–115.16 MiB |
| Process RSS at run end, per-fold range | 2,372.71–4,366.52 MiB |

The fields named `*_mb` use division by 2^20 in the code, hence MiB above.
Fit+tune time includes fold normalization, data preparation within the trainer,
training and tuning; initial generation of the radar feature cache is excluded.
Held-out inference time measures prediction from an already loaded feature
stream, including window preparation/stitching; raw HDF5 loading and initial
radar preprocessing are excluded. These timings must not be presented as full
raw-signal deployment latency.

CUDA peak allocated memory is PyTorch tensor allocation, not total GPU memory
reported by nvidia-smi, and excludes CUDA context, reservations and other apps.
End-of-run process RSS is not peak RAM, and variation between folds can reflect
process/cache behavior; do not interpret it as a clean model-only memory figure.

## 6. Answers to the assigned questions

### Q1. With the same six channels, windows and scoring as GRU, how do event scores, false alarms and misses differ?

The GRU package now includes code, documentation and a results bundle covering
four completed 13-fold exploratory runs. Its retained baseline is
`gru_h32_10e_lr001`: Linear 528-to-64, ReLU, one unidirectional GRU layer with
32 hidden units, and a frame-level linear head. Its reported parameter count
is 43,297. Its retained pooled OOF ranking score is 0.8207985144.

The selected GRU fold records cover exactly train_00 through train_12, with
the same cyclic ten-fit/two-tune/one-score assignments as Transformer. Their
shared protocol objects match: six channels, 88 bins, 50 Hz, 1,280-frame
windows, 640-frame stride, common stitching, flagged-event handling and base
post-processing. The GRU selected-fold TP/FP/FN and ignored-prediction counts
sum to its pooled report. The following is therefore a comparison of the
supplied whole-detector development results under a shared evaluation protocol.
It is not an independent re-execution of either experiment.

| Metric | GRU, retained 10E H32 | Transformer | Interpretation |
|---|---:|---:|---|
| Ranking F1 mean | 0.8208 | 0.8448 | Transformer +0.0240 |
| F1 at tIoU 0.1 | 0.8802 | 0.9101 | Transformer higher |
| F1 at tIoU 0.3 | 0.8579 | 0.8677 | Transformer higher |
| F1 at tIoU 0.5 | 0.7242 | 0.7566 | Transformer higher |
| F1 at tIoU 0.7 | 0.3900 | 0.4074 | Transformer higher; outside ranking mean |
| Precision at 0.3 | 0.8902 | 0.8542 | GRU higher |
| Recall at 0.3 | 0.8280 | 0.8817 | Transformer higher |
| False alarms/hour at 0.3 | 3.0735 | 4.5294 | GRU lower |
| Mean absolute start error (s) | 0.5395 | 0.4695 | Different matched-event subsets |
| Median absolute start error (s) | 0.3200 | 0.3000 | Different matched-event subsets |
| Mean absolute end error (s) | 0.4449 | 0.4365 | Different matched-event subsets |
| Median absolute end error (s) | 0.3000 | 0.3200 | GRU lower on its matched subset |
| TP at 0.3 | 154 | 164 | Net +10 with Transformer |
| FP at 0.3 | 19 | 28 | Net +9 with Transformer |
| FN at 0.3 | 32 | 22 | Net -10 with Transformer |

The Transformer gains 2.40 percentage points in the ranking score. At tIoU
0.3, recall rises by 5.38 percentage points while precision falls by 3.60
percentage points. The net difference is ten more detected falls and nine
more false alarms. False alarms increase by approximately 1.456/hour.
These are differences in totals: without paired event matches, they do not
prove that the Transformer recovered exactly ten of the GRU's missed events
without losing any events detected by GRU.

Both reports evaluate 186 valid falls and ignore 173 flagged ground-truth
falls, over the same approximately 6.182-hour training-stream collection.
Boundary errors are conditional on each model's own matched true positives;
they are not paired errors on an identical set of events. Transformer does
not have uniformly better boundary summaries: its median end error is slightly
higher (0.32 versus 0.30 s).

#### Consistency across streams

| Held-out stream | GRU F1 mean | Transformer F1 mean | Difference (Transformer - GRU) |
|---|---:|---:|---:|
| train_00 | 0.8506 | 0.7619 | -0.0887 |
| train_01 | 0.7879 | 0.8571 | +0.0693 |
| train_02 | 0.9608 | 0.9091 | -0.0517 |
| train_03 | 0.7071 | 0.8485 | +0.1414 |
| train_04 | 0.8602 | 0.9495 | +0.0893 |
| train_05 | 0.8116 | 0.8333 | +0.0217 |
| train_06 | 0.7857 | 0.9630 | +0.1772 |
| train_07 | 0.7576 | 0.8000 | +0.0424 |
| train_08 | 0.7312 | 0.7356 | +0.0044 |
| train_09 | 0.8667 | 0.8750 | +0.0083 |
| train_10 | 0.9333 | 0.8889 | -0.0444 |
| train_11 | 0.8081 | 0.8421 | +0.0340 |
| train_12 | 0.8627 | 0.6667 | -0.1961 |

Transformer has higher stream ranking F1 in 9 of 13 folds. Its largest gain
is on train_06; its largest loss is on train_12. These are descriptive paired
stream results, not a significance test. Reused ADL sources and overlapping
fit/tune sets limit independence between fold estimates.

#### What this comparison does not isolate

| Training/model choice | GRU retained baseline | Transformer |
|---|---|---|
| Trainable parameters | 43,297 | 348,232 |
| Temporal context in network | Past within each window | Both directions within each window |
| Input representation inside model | Per-frame 528-to-64 projection | Eight-frame 4,224-to-64 projection |
| Epoch budget | 10, best tune checkpoint retained | Up to 20, early stopping patience 5 |
| Optimizer | Adam, lr 0.001 | AdamW, lr 0.0003, weight decay 0.01 |
| Batch size | 4 | 8 |
| Positive class weight | Uncapped fit negative/positive ratio | Fit ratio capped at 20 |
| Training precision in supplied code | Float32 | CUDA mixed precision |
| Tuning ties | Fewer FP at 0.3, then higher threshold; checkpoint ties favor earlier epoch | Higher threshold; checkpoint ties favor earlier epoch |

For example, GRU's fold-0 fit ratio is approximately 62.21, whereas Transformer
uses 20. These differences can affect precision, recall and optimization.
The comparison therefore cannot attribute the score gain specifically to
attention, patching, larger parameter count or any single training choice.

GRU was selected as the highest observed OOF score among four exploratory
runs. The supplied 20-epoch H32 run scores 0.820370, lower-LR H32 scores
0.793824 and H64 scores 0.807306. Comparing Transformer with the existing
20-epoch GRU also leaves a score gap of about 0.02443, so the observed ranking
difference is not removed simply by selecting that longer-budget GRU run.
However, the other training differences remain. Both families use one seed;
OOF-informed configuration selection makes these development comparisons,
not an unbiased estimate of a newly selected detector's final performance.

### Q2. Where do short-fall and start/end errors remain with eight-frame patches?

The submitted Transformer outputs establish remaining localization error:
F1 falls from 0.9101 at tIoU 0.1 to 0.7566 at 0.5 and 0.4074 at 0.7.
Matched-event median absolute start/end errors at tIoU 0.3 are 0.30/0.32 s.
The per-stream records identify train_08 as having the most misses (four),
train_03 and train_05 as having three each, and train_00/train_12 as contributing
ten of the 28 false positives together. These identify streams for inspection,
not the duration, activity or physical cause of each failure.

The current Transformer summaries do not provide ground-truth event durations,
paired event identities, source-group metadata or frame score arrays. Therefore
short-fall recall, exact error intervals and ADL-versus-join FP categories cannot
be established from this batch. GRU's report includes its own error examples,
but those examples must not be presented as observed Transformer errors.

The model outputs eight separate frame scores per token. Thus 0.16 s is the
input token span, not a compulsory boundary grid. Compressing eight frames into
a 64-dimensional token could still discard useful timing information; the
current results neither prove nor rule out such an effect. A boundary error
larger than 0.16 s is not by itself evidence that patching caused it.

To complete this question, use the saved Transformer OOF event CSV and per-frame
scores, together with training event/composition annotations, without retraining
or changing thresholds. The analysis must:

1. Use the official evaluator's event matches to identify TP, FP and FN.
2. Tabulate recall by declared ground-truth duration bands, keeping ignored
   events excluded; treat this as descriptive OOF error analysis.
3. Show actual time-series examples of a short fall, a boundary mismatch, a
   correct detection, an ADL FP, a join FP and an FN where those cases exist.
4. Assign FP source groups at the peak of the same smoothed score used for
   event extraction, and compare join FP exposure against time near joins.
5. Distinguish low model scores, post-processing removal, and insufficient
   temporal overlap where the score/event evidence permits it.

Those diagnostics describe the eight-frame model's remaining errors. To claim
that changing patch size fixes or causes them requires a separate controlled
patch-size comparison using the declared tune-only selection rules and an
explicit additional experiment budget. It is not required to rerun the current
model merely to produce the missing descriptive examples.

### Q3. Is the observed gain worth the training time and memory?

For the competition's stated ranking objective, the current Transformer has
a favorable observed F1 trade-off: 0.8448 versus 0.8208, on the same scoring
streams and shared evaluation protocol. It runs on the available RTX 5070
Laptop GPU with 348,232 parameters, 36.61 minutes total fit+tune time over
13 folds, and reported peak CUDA tensor allocations of 100.96–115.16 MiB.
This makes it a feasible candidate to retain for the next evaluation stage.
It is not an unconditional deployment recommendation: false alarms increase
from 3.07 to 4.53/hour, which matters when alarm burden is the priority.

Transformer has approximately **8.04 times** the parameter count of the retained
GRU. Parameter count is a valid architecture-size comparison, but does not
measure peak runtime memory: activations, sequence length, batch size, precision
and backend execution also contribute.

The GRU documentation reports about 108.3 minutes for the retained 10-epoch
run on an **RTX 4050 Laptop 6 GB**. Transformer timings came from an **RTX 5070
Laptop 8 GB**, with a different optimizer, batch size, precision and stopping
policy. The GRU author explicitly notes uncontrolled run-time conditions.
Therefore, dividing the reported times does not establish an architectural
speed advantage. Equivalent GRU peak-memory and cached-inference measurements
are not provided in the results bundle, so a matched extra-memory/inference-cost
claim is also unavailable.

The supported conclusion is: **Transformer improves the observed ranking score
and reduces misses at an affordable measured cost on this laptop, while GRU
uses far fewer parameters and produces fewer false alarms.** Whether the gain
justifies an increase in measured time or memory relative to GRU remains
unresolved until both are benchmarked on the same hardware with explicitly
matched timing boundaries, batch/precision conventions and memory definitions.
No test-set generalization or statistical significance is established here.

## 7. Remaining evidence and scope

The score is an internal training-stream OOF development score. Reused ADL
source recordings limit independence between streams. It is not a guarantee
of performance on unseen subjects, the official test set or real-world falls.
Validation streams were previously examined by the team and should not be
called a completely untouched holdout. No official test inference is claimed.

To complete the assigned error-analysis evidence, the report still needs actual
examples of a correct detection, an ADL false positive, a join false positive
if one exists, and a false negative if one exists. Such categories must be
assigned using event predictions, annotations/composition and score peaks after
the same smoothing used for event extraction. Join FP counts should be
normalized against time spent near joins. None of these example categories is
inferred from the summary reports.

The current handover supports methodology, aggregate/per-stream results, a
descriptive comparison with the retained GRU, and measured Transformer compute
cost. Remaining gaps are short-fall recall and actual Transformer error examples,
controlled patch-size attribution, a matched GRU time/memory benchmark, and
any claims about real-time alarm latency.

## Source files

- `official_report_oof.json`: authoritative pooled metric summary.
- The 13 `manifest*.json` files: fold identities, configuration, source hashes,
  selected checkpoints/thresholds and resource records.
- Their 13 paired `official_report*.json` files: held-out event metrics.
- `docs/model_development_plan.md`, section 03, from the supplied develop ZIP:
  the three assigned questions and Transformer handover requirements.
- `report/modeling/gru_results.json` and `docs/models/gru.md` from
  `UWB-FallTrack-develop(2).zip`: retained GRU, four exploratory runs,
  fold-level results, model size and the author-reported hardware/timing context.
- The supplied Transformer implementation and the project modeling protocol:
  interpretation of architecture, training and timing fields.

The file suffixes added during upload are not treated as fold IDs. Fold
identity is taken from each manifest's `fold.fold_id` and `test_stream_id`.
