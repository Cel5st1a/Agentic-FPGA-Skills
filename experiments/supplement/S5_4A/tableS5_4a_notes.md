# Table S5. Candidate screening and measured Pareto frontiers

Experiment 4A · [Screening counts](tableS5_4a_funnel.csv) · [Measured implementations](tableS5_4a_candidates.csv)

## S5a. Which records enter the counts?

We used the three archived screening tables for Experiment 4A. The 19 rows cover three AMD models, 15 Intel models and one aggregate for 15 Gowin models. Each row partitions the configured candidates into early exits, candidates screened without a build, capacity failures, post-route signoff failures and candidates qualified for a board test. The verified count is a subset of the last category.

| Board | Configured | Early exit | Screened only | Capacity | Signoff | Qualified | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|
| AMD | 8 | 2 | 0 | 0 | 0 | 6 | 6 |
| Intel | 58 | 16 | 10 | 2 | 0 | 30 | 30 |
| Gowin | 47 | 14 | 0 | 0 | 2 | 31 | 31 |
| Recorded total | 113 | 32 | 10 | 2 | 2 | 67 | 67 |

**AMD.** The screening table contains the two residual encoder batches used in Experiment 2 and the skills-enabled 64-sample CNN encoder run used in Experiments 1 and 3. The selection follows the three entries in the AMD Experiment 4A export. Section 4.3 instead summarizes the complete 15-model deployment comparison. We did not fill gaps in the screening table with counts from that comparison. A separate jet-tagging CNN run contributes two measured images to S5b only. The 11 remaining models in the deployment comparison fall outside both AMD tables here.

- The 4-output residual encoder came from an authorized continuation after human-assisted repairs. Its two formal candidates follow an exploratory synthesis that estimated 966 DSP blocks and 198,604 LUTs, above device capacity. The preliminary estimate is outside the batch. It is distinct from a failed physical fit. The two board results do not establish autonomous completion of the original run.
- The 8-output residual encoder came from an earlier deployment batch. One candidate (c3-p30) produced 175 out-of-tolerance values among 59,960 at G2. C simulation also recorded 175 violations. We count this candidate once at G2, the earliest affected stage, although the workflow proceeded through C simulation.
- The 64-sample CNN encoder batch counts three configurations. Synthesis of rf24 encountered a path-length error. The retry of the same configuration contributes no additional entry. The independent reference template for rf48 required a reuse factor no greater than 24. The compilation failed before any G2 numerical result was available. We follow the deployment report in assigning this exit to G2.

**Intel.** All 15 selected images match the skills-enabled runs in Experiment 1. They differ from the images in the three-board study in Experiment 2. The 58 entries include recovered candidates. A candidate carried forward without a configuration change is counted once. Ten candidates passed G2 without proceeding to a build. In each of those groups, two other candidates reached the board. Two attempts to fit the jet-tagging CNN required 5,753 and 4,888 LABs. The device has 4,680 LABs (46,800 ALMs). The original reports include these two fit failures in their count of wasted builds. We preserve this source count separately from synthesis after failed numerical screening.

**Gowin.** The 15 model runs are shared by Experiments 1 and 2. The 47 entries include routing retries. The 32 × 32 image autoencoder contributes five configurations. Candidates 03 and 04 failed post-route signoff before programming. Candidate 04 retried 03 with a different routing setting. The archived reports classify these as timing failures, but the individual timing reports are unavailable. The 15 deployment reports confirm that 33 candidates passed the early stages and 31 qualified after signoff.

Consequently, 67/67 describes the board results conditional on qualification. The fraction 67/113 (59.3%) summarizes the listed records. Different retry rules, model sets and levels of assistance prevent interpreting this fraction as a success probability for a new deployment.

## Interpreting the 32 early exits

| Stage | Count | Evidence |
|---|---:|---|
| Fixed-point reference (G2) | 20 | One AMD reference failed to compile. One AMD and four Intel candidates have explicit numerical violation counts. The 14 Gowin entries carry a G2 rejection label without individual violation counts. |
| Interface generation | 7 | Seven Intel candidates stopped during wrapper generation. The archive does not include all original wrapper error logs. |
| Simulation (G3) | 5 | One Intel MLP failed the G2–G3 integer-code comparison on 169 of 256 values. Two 8 × 8 CNN simulations exceeded the simulator edition's limit of 5,000 non-OEM instances with 7,331 instances each. The agent stopped two image autoencoder simulations because the projected time for eight images exceeded the 60-minute command limit. These last two runs had incomplete tests. |

Intel and Gowin reported no synthesis after a failed numerical check. The AMD per-model reports lack that field, so the electronic table retains NA. The two AMD early-exit logs show that neither proceeded to high-level synthesis. In particular, the C simulation for c3-p30 stopped before synthesis. The records do not quantify time saved by screening.

## S5b. Interpreting the measured frontiers

Each row identifies a single implementation by board, model, candidate and reported image digest. The set comprises the 67 board passes from S5a and the two final AMD jet-tagging CNN images from attempt d of a separate skills-enabled run. These two images appear in the deployment records for Experiments 1 and 2. The 69 entries span 34 model–board pairs.

| Board | Board passes in S5a | In S5b | Shown in Fig. 4b–d | Non-dominated | Dominated | Selected |
|---|---:|---:|---:|---:|---:|---:|
| AMD | 6 | 8 | 6 | 8 | 0 | 4 |
| Intel | 30 | 30 | 10 | 20 | 10 | 15 |
| Gowin | 31 | 31 | 10 | 29 | 2 | 15 |
| Total | 67 | 69 | 26 | 57 | 12 | 34 |

Within each model and board, an implementation dominates another if it uses no more DSP resources and takes no longer, with at least one strict improvement. We compared every implementation with the others in its group. The selected flag comes from the original deployment record. All 34 selections were non-dominated under these two objectives. Two distinct Intel jet-tagging CNN images share the same coordinates (99.34 µs and 33 DSP blocks). Neither dominates the other. The 57 non-dominated implementations therefore represent 56 distinct model-specific coordinates.

Figure 4b–d displays all measured points for 13 illustrative model–board pairs, including the 64-sample CNN encoder on all three boards. The panels show both trade-offs and examples of dominance. The plotted subset overrepresents two-point trade-offs. For example, the Gowin panel omits the MNIST quantized CNN and the image autoencoder, which account for its two dominated implementations. All counts above the plots use the complete groups. The frontier is limited to the recorded implementations.

The clock was 100 MHz. AMD and Intel report the maximum adapter count across the test frames. Gowin reports the median engine count after frame validation. Host serial transfer is excluded. The DSP units are DSP48E1 blocks on AMD, native DSP blocks on Intel and 18 × 18 equivalents on Gowin. Both latency and resource comparisons are restricted to one board.

### Effect of adapter timing on the AMD frontier

A streaming adapter can wait for a launch window. The following ranges are observed frame counts. They do not give confidence intervals. Only the sample maxima enter the plotted AMD frontier.

| Model | Candidate | DSP blocks | Frames | Minimum cycles | Median cycles | Maximum cycles |
|---|---|---:|---:|---:|---:|---:|
| 64-sample CNN encoder | rf24 | 102 | 256 | 7,223 | 7,780 | 8,341 |
| 64-sample CNN encoder | rf12 | 168 | 256 | 7,217 | 7,719.5 | 8,330 |
| 4-output residual encoder | sr40d128 | 184 | 7,495 | 78,107 | 81,507 | 84,926 |
| 4-output residual encoder | sr40d64 | 200 | 7,495 | 78,044 | 81,492 | 84,865 |
| 8-output residual encoder | c1-rf40 | 254 | 7,495 | 76,503 | 79,817 | 83,192 |
| 8-output residual encoder | c2-rf20 | 414 | 7,495 | 28,196 | 30,383 | 32,584 |

The maxima for the 64-sample encoder differ by 11 cycles (0.11 µs), compared with within-implementation spans of 1,118 and 1,113 cycles. The HLS reports give the same worst-case kernel latency estimate of 1,330 cycles. For the 4-output encoder, the difference of 61 cycles is small compared with spans of 6,819 and 6,821 cycles. The launch phase was unrecorded. Neither comparison resolves a hardware speed advantage. For the 8-output encoder the observed ranges are disjoint. Its maximum adapter latency differs by a factor of 2.55, with higher DSP use for the lower-latency design.

### The Intel 64-sample CNN encoder

The two maximum adapter counts were 3,081 and 2,884 cycles over 256 frames. Both candidates used a global reuse factor of 1 and layer reuse factors of 5, 24 and 128 for the two convolutional layers and the latent layer, respectively. The recorded precision changed from `ap_fixed<20,5>` to `ap_fixed<25,9>`. The full deployment contracts were unavailable. These observations alone cannot establish a causal effect of precision on the fitted hardware. The selected implementation used 24 fewer DSP blocks, 1,158 more ALMs and ten more M20K blocks. Its dominance is specific to latency and DSP use.

## Overlap with other experiments

The board measurements in this section come from deployment records used to study candidate selection. The same measurements can contribute to more than one analysis. Matching recorded SHA-256 digests identifies 18 selected images shared with Experiment 2 (three AMD and 15 Gowin). Four selected images also appear as Codex comparators in Experiment 3. One Gowin image occurs in both sets, so the two counts overlap.

For the 64-sample CNN encoder, the following prefixes identify the specific records. Parentheses give board latency in µs.

| Board | Experiment 2 | Experiment 4A alternative | Experiment 4A selection |
|---|---|---|---|
| AMD | e9390970 (83.44) | ebd4cc9d (83.41) | e26cdb17 (83.30) |
| Intel | ff45ee29 (30.81) | ee1536b3 (30.81) | eab07a5f (28.84) |
| Gowin | 69037e3c (64.53) | b907ace5 (177.51) | 69037e3c (64.53) |

The two Intel images with 30.81 µs share the recorded latency and resource counts but differ in digest. The AMD comparison in this section uses 83.41 and 83.30 µs. The image with 83.44 µs belongs to Experiment 2. The AMD and Intel selections used here are the Codex encoder comparators in Table S8.

## What could be checked independently

- **AMD.** For all eight implementations, the image digests were recomputed and matched to the reports and board summaries. The validated responses yielded the reported maximum cycle counts. The archived board and floating-point output arrays contained 184,488 scalar comparisons, with zero tolerance violations.
- **Intel.** For 30 implementations the archived board and floating-point arrays gave 494,936 scalar comparisons, with zero violations. The floating-point arrays matched the supplied original outputs. For 26 implementations the reference file also matched the digest recorded by the board audit. Four MNIST audits refer to a separate reference file absent from the archive. The board audits provide cycle summaries. The archive lacks the complete per-frame UART logs, programming records and .sof binaries.
- **Gowin.** The 31 cycle arrays give 7,156 frame transactions in total. The 3,528 transactions reported for the 15 selected implementations cover only that subset. We recomputed each median from the cycle array. The reports summarize 503,736 scalar comparisons with zero violations. The raw output arrays and .fs binaries were unavailable for independent recalculation.

Frame and output counts add observations across implementations. Multiple implementations can process the same inputs.

## Source index

The columns `native_source` and `supplementary_source` locate the records in the project archive. The exclamation mark introduces an archive member. The fields `in_screening_counts` and `shown_in_figure_4` identify the subsets. NA denotes an unavailable or inapplicable field.

The source tables are `rdtm-three-vendor-bundle/tables/exp4a_funnel_3vendors.json` and `rdtm-three-vendor-bundle/tables/exp4a_pareto_candidates_3vendors.json`. The export in `paper/scripts/build_tableS5_4a.py` checks the vendor records and the model selection in the source of Figure 4. The measurements come from existing archives. No board tests were repeated.
