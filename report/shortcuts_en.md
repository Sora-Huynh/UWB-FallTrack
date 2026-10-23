# Motion position and dataset shortcuts

Formulas, numerical checks and sample support are detailed in
Appendix <a href="#app:shortcuts" data-reference-type="ref"
data-reference="app:shortcuts">[app:shortcuts]</a>.

## Overview

#### Question after steps 02 and 03.

Join analysis and visual comparison suggest retaining movement structure
over time and range. However, range can also reveal where an activity
takes place: if falls are usually recorded in a different region from
activities of daily living (ADL), a model may use location to separate
them. Step 04 tests how much such information is available and whether
it is already present before the annotated fall interval. A “shortcut”
here means an exploitable correlate that can aid classification without
requiring a complete description of fall dynamics.

#### Scope.

Only the 13 training streams, `train_00` through `train_12`, are used;
the five validation streams remain reserved for final evaluation.
Step-00 frame groups and source-recording metadata supply targets,
exclusion masks and descriptive counts. They are not model predictors.
This is a sampled-frame classification experiment with simple diagnostic
models, rather than a complete event detector.

#### Principal finding.

Three range centroids, one per radar, already achieve mean AUC 0.9371
for falls versus ADL. Adding them to total energy raises AUC from 0.9479
to 0.9661, improving 12/13 streams. Position alone also achieves 0.8551
on pre-fall frames versus ADL. These findings show that location-related
information is exploitable within the training streams; they do not
establish mat recognition or identify the cause of differences between
source datasets.

## Features and comparison design

### From frame differences to motion position

The input is the unnormalised log-amplitude cache of shape
$6\times T\times88$. Only the three frame-difference channels are used;
the three EMA-residual channels are excluded. Reading the cache directly
allows correct amplitude reconstruction and avoids using pooled
normalisation statistics that include the held-out stream.

For each radar, squared amplitudes are summed across the 88 pooled range
bins and smoothed over 25 frames (0.5 seconds at 50 Hz) to obtain
energy. The range centroid is the correspondingly smoothed bin-weighted
sum divided by energy. It describes where motion is concentrated along
the radar range axis. The three radars yield a three-centroid vector.
Values use pooled-bin coordinates 0–87, not metres or floor coordinates;
pooled bin $b$ corresponds to original-bin centre $4.5+2b$.

#### Worked example.

If energy is 1 at bin 10 and 3 at bin 30, total energy is 4 and the
centroid is $(10\times1+30\times3)/4=25$. Doubling every amplitude
multiplies energy by four while leaving the centroid at 25. The centroid
therefore separates some location information from overall motion
strength. Noise and multiple simultaneous motion sources can still
change it.

<div class="tabularx">

L3.5cmY Model & Predictors and interpretation  
Position & Three centroids: a direct diagnostic of position
information.  
Total energy & One value summed over all radars: the primary control
after aggregating range and radar identity.  
Per-radar energy & Three values: a supplementary control; relative radar
strengths may still encode position.  
Position + total energy & Four values: the incremental information
supplied by position beyond total energy.  

</div>

### Sampling and cross-validation

One sample is taken every five frames, giving a 10 Hz grid.
Classification retains a sample only when its entire 25-frame smoothing
window remains within the same frame group. Thus the smoothing window of
an eligible pre-fall sample does not directly contain annotated fall
frames. Nevertheless, centred smoothing and repeated-frame interpolation
use temporal context; this preprocessing is offline.

Of 3 592 fall samples on the grid before window filtering, 2 711 remain;
881 (24.5%) are removed. Across all groups, 19 179 grid samples are
removed because their windows cross group boundaries. The results
therefore describe eligible group interiors, rather than every frame,
especially event boundaries and short events.

All four models use logistic regression with fixed $C=1$, balanced class
weights, at most 2 000 iterations and seed 42. No hyperparameter search
is performed. Each Leave-One-Stream-Out (LOSO) fold trains on 12 streams
and evaluates on the remaining stream. Median imputation and
standardisation are fitted using only that fold’s training rows.

Three tasks are considered separately: (1) valid fall versus the 15 ADL
activities; (2) fall versus selected background, adding pre-fall,
post-fall, `Autre` and `Empty` to the negative class; (3) pre-fall
versus ADL. Every task excludes flagged-fall and join groups. The
pre-fall task also excludes the entire source segment of each flagged
fall, including its pre-fall and post-fall portions. “Selected
background” does not mean the entire remainder of the stream.

The primary metric is the unweighted mean of the 13 held-out-stream
AUCs. AUC measures whether a positive sample receives a higher score
than a negative sample; AUC 0.9371 does not mean 93.71% accuracy.
Standard deviation (SD) describes between-stream variation, rather than
a confidence interval. All 12 task–model combinations have 13 valid
folds.

## Results

### Which activities are close to fall positions?

For each frame group within a source segment, the median of each
centroid is taken. The nearest fall segment in the other 12 streams is
found by Euclidean distance between centroid vectors. Distances are then
summarised by the median within each stream and group, followed by the
mean and SD across streams. This segment-level description uses
group-eligible frames before the classification experiment’s pure-window
filter.

Among ADL activities, putting on shoes is closest to the fall reference
distribution (4.08 bins, SD 2.18), followed by housekeeping (5.03, SD
2.44). Reading has distance 7.70 (SD 1.65), while walking has 9.63 (SD
4.46). Comparing falls with falls in other streams gives distance 1.80
(SD 0.53), showing that the reference group is itself heterogeneous.

<figure id="fig:shortcuts-proximity">
<img src="figures/shortcuts_en/01_centroid_proximity.png" />
<figcaption>Smaller distances indicate greater proximity to the fall
distribution in three-centroid space. Bars are between-stream means;
whiskers show one SD; n is the number of contributing streams.
Source-segment support and stream counts vary by group. This is neither
physical distance to a mat nor false-alarm probability.</figcaption>
</figure>

### Position adds information beyond energy

For falls versus ADL, position alone achieves AUC 0.9371, close to total
energy at 0.9479; combining them gives 0.9661. With the broader selected
background, position AUC decreases to 0.8943, while total energy and the
combined model achieve 0.9386 and 0.9532. Adding pre-fall and post-fall
negatives makes position less separable; their origin in fall recordings
is a plausible explanation, but this comparison does not isolate that
mechanism.

<figure id="fig:shortcuts-auc">
<img src="figures/shortcuts_en/02_loso_auc.png" />
<figcaption>Each point is the mean AUC over 13 LOSO folds; horizontal
whiskers show one between-stream SD. Compare models within the same row.
The complete table, including minimum and maximum values, is provided in
the appendix.</figcaption>
</figure>

The paired comparison subtracts total-energy AUC from combined-model AUC
on the same stream and samples. Mean gains are 0.0182 (SD 0.0169) for
ADL, 0.0146 (SD 0.0157) for selected background, and 0.0739 (SD 0.0326)
for pre-fall. The numbers of improving streams are 12/13, 10/13 and
13/13, respectively. These are absolute AUC changes, not percentage
increases in accuracy. Improvement counts alone are not a significance
test based on independent observations.

<figure id="fig:shortcuts-gain">
<img src="figures/shortcuts_en/03_paired_gain.png" />
<figcaption>A point to the right of zero indicates a mean advantage of
the combined model over total energy. Whiskers show the SD of paired
differences, rather than the SD of each model. Parentheses give the
number of streams whose AUC improves.</figcaption>
</figure>

### Pre-fall information and difficult activities

After removing source segments of flagged falls and applying the window
filter, the pre-fall task retains 3 071 samples, approximately 307.1
seconds on the sampling grid, from 167 represented fall segments. Nearby
samples are temporally dependent; these are not 3 071 independent
observations.

Position distinguishes pre-fall from ADL at AUC 0.8551, exceeding total
energy at 0.7877; their combination achieves 0.8616. Position alone
ranges from 0.6807 to 0.9485 across streams. Differences may reflect
movement preparation, recording location, radar geometry or recording
conditions. The experiment does not distinguish these explanations and
does not establish early-warning performance.

<figure id="fig:shortcuts-streams">
<img src="figures/shortcuts_en/04_position_by_stream.png" />
<figcaption>Position-only AUC by held-out stream and task. Horizontal
labels 00–12 denote train_00–train_12. The pre-fall curve varies more
strongly, showing that the mean does not describe all streams equally
well.</figcaption>
</figure>

Evaluating the global fall-versus-ADL models on individual activity
subsets also shows that the value of position depends on the activity.
For walking, total-energy/position AUCs are 0.6724/0.9053; for
housekeeping, 0.7589/0.8847. For putting on shoes, energy is better than
position (0.9374/0.8158), consistent with proximity in centroid space.
These are subsets of globally trained models, rather than separately
trained activity-specific classifiers. After filtering, drinking and
putting on a jacket have 12 valid folds, washing hands has 11, and the
remaining activities have 13.

## Implications and limitations

Preserving movement structure over range remains useful, while
dependence on absolute location needs evaluation. Future training-only
experiments could test range-shift augmentation or aggregation that is
less sensitive to translations while retaining local motion shape. These
are proposals, rather than interventions tested in step 04. Excluding
EMA alone also does not eliminate location information: all results here
use frame differences.

High position AUC demonstrates an exploitable spatial correlate, rather
than proving that all predictive information is spurious or identifying
a fall mat. Total energy may still correlate with location through
propagation and sensor geometry. A linear diagnostic also cannot measure
every nonlinear shortcut. No intervention changes location while holding
the action fixed, so the experiment does not establish causality or
separately identify bias between source datasets.

Stream-based LOSO does not guarantee independence by participant,
session or original recording. Non-repeated segment IDs across streams
cannot rule out reuse under different identifiers. Small groups such as
`Empty` and `Autre` contain only 6 and 12 source pieces, so results
require sample and segment support. Finally, these are selected-frame
AUCs with offline preprocessing, rather than event F1, detection latency
or generalisation to new people and rooms. The final detector still
needs the official event-level evaluation on validation after
training-only design choices are fixed.
