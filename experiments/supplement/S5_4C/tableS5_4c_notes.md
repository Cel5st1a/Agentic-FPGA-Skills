# Table S5. Implementation changes and fixed-point replay on Intel Agilex 5

Experiment 4C · [S5c. Implementation records](tableS5_4c_implementation.csv) · [S5d. Controlled replays](tableS5_4c_replay.csv)

## S5c. Which measurements can be compared?

Each of the 19 rows retains one metric from the Intel ablation report. A model can occur in more than one comparison. Match the model, change, metric and source run. The stage and units on each side specify what was measured. The reported ratio is the historical baseline value divided by the modified value when supplied. In both CSV files NA marks fields that were unavailable or inapplicable. Only the four unmodified rows in S5d have blank cells. In these rows full_violations, full_max_abs_error and full_mean_abs_error are undefined because at least one waveform contains an invalid table access. The defined-output fields retain the measurable subset. A numerical zero is an observed value.

| Model | What the two columns measure |
|---|---|
| 5 × 100 MLP | The HLS estimates cover the full IP, including pipes. The comparison combines a change to the reduction in wide dense layers, ReLU fusion and 1-bit ROM weight packing. These changes were evaluated together and their individual effects cannot be separated. The original build stopped before RTL simulation at 11,545 instances (Questa Starter Edition, vopt-14408). Quartus did not run for that build. The modified build passed RTL verification and Quartus compilation. |
| Jet-tagging CNN | With the revised Conv2D shift buffer, HLS estimated fewer ALUTs (58,554 to 17,850) and more RAM blocks (79 to 87). Quartus compilation and signoff failed for the original comparison build and passed for the revised one. |
| 32 × 32 image autoencoder | The failed fit required 7,184 logic array blocks (LABs) on a device with 4,680. The design with the UART buffer in M20K memory used 1,445 LABs after fitting. The 4.97 ratio compares required capacity with actual use. The baseline diagnostic reports clock fanout of 154,389. Its ratio to 17,497 fitted registers has no interpretation as a change in register use. The measured baseline register count is unavailable. |
| Residual encoders | The historical numerical comparison changed activation approximations and configuration together. S5d separates these factors in software. |

The Intel HLS pre-fit estimate counts adaptive look-up tables (ALUTs). The device contains 46,800 adaptive logic modules (ALMs) in 4,680 LABs. Pre-fit ALUT estimates have no direct conversion to measured ALM occupancy.

The observed Questa windows of 2,229 s and 1,062 s covered 256 samples each. The first build ran one job and failed RTL verification (G3). The second ran four concurrent jobs and passed. A different four-job run took 2,316 s and passed with the same input file as the 1,062 s run. The report does not separately document how many samples that earlier four-job run processed. The 127.066 s probe covered four overlapping processes with two sample evaluations each. No serial run matches the four-job build and workload. The effect of concurrency on elapsed time therefore remains unmeasured.

## S5d. What changed in the controlled replays?

Each of the 21 software runs uses 256 waveforms and compares fixed-point reference outputs (G2) with floating-point outputs (G1). A violation is an individual output with |G2 − G1| > 0.001 + 0.001|G1|. The denominator is 1,024 scalar outputs for the 4-output residual encoder and 2,048 for the 8-output residual encoder when every waveform has defined outputs. These results concern the software reference. They do not establish board performance or reconstruction quality.

The eight factorial rows cross two configurations with two activation-table designs for each encoder. Both designs check signed indices before table access. The earlier design uses a uniform bin-centred exponential linear unit (ELU) table and four Softsign segments. The revised design uses four ELU segments and five Softsign segments. The archived activation labels and configuration keys appear only in the source columns.

| Encoder | Configuration | Latent reuse factor | Softsign entries | Earlier tables | Revised tables |
|---|---|---:|---:|---:|---:|
| 4-output | Baseline | 64 | 4,096 | 7 | 0 |
| 4-output | Tuned | 512 | 4,096 | 7 | 0 |
| 8-output | Baseline | 128 | 4,096 | 13 | 1 |
| 8-output | Tuned | 512 | 8,192 | 13 | 0 |

The 8-output baseline follows the archived configuration file, which specifies a reuse factor of 128. The work order listed 64. The model-level interaction equals the change in violations from earlier to revised tables at the tuned configuration minus that change at baseline. The contrast is 0 for four outputs and −1 for eight. The same contrast appears on all four factorial rows for its model.

Nine component controls vary the ELU table alone, the Softsign segmentation alone or the reuse factor alone. Holding the baseline configuration fixed, changing only the ELU table removed 7 of 7 and 12 of 13 violations, respectively. Changing only Softsign segmentation left the counts at 7 and 13. Reuse-factor changes alone preserved all earlier integer output codes. For four outputs this comparison already exists in the factorial rows. For eight outputs the separate reuse-only row keeps the Softsign table at 4,096 entries. The latent-layer reuse factor sets hardware scheduling and does not enter the arithmetic of our reconstructed software reference. Only the Softsign table size changes the arithmetic between the two configurations for eight outputs. At 8,192 entries, both the revised ELU alone and the two revised segmentations together yielded 0 violations out of 2,048 and a maximum ratio of 0.788. The archived reuse-only run for eight outputs uses the initial tables. No separate hardware or additional archived reuse-only comparison with the revised tables is implied.

### Undefined accesses and archived integer outputs

The four unmodified hls4ml 1.3.1 oneAPI controls used left-edge ELU samples and a Softsign magnitude range of 0 to 8. The first invalid access on each affected waveform was a negative signed 16-bit ELU index without a lower bound check. Frame numbers start at zero. The replay excluded every output of an affected waveform. For the 4-output encoder, waveform 189 was affected in both configurations. For eight outputs the affected waveforms were 188, 189 and 190. The full-set error statistics and violation counts are blank in these four rows. The defined subsets give 898/1,020 violations in both 4-output configurations and 1,945/2,024 and 1,947/2,024 in the baseline and tuned 8-output configurations.

The code digest covers the defined outputs in frame and channel order, stored as signed little-endian 64-bit integers. The digest of the archived JSON file covers a different serialization. The original report records direct comparisons with G2 arrays at four endpoints, the baseline configuration with earlier tables and the tuned configuration with revised tables for each encoder. These compared 6,144 codes in total, all equal. The remaining rows have no archived endpoint comparison.

The source columns point to the Intel ablation report and the Intel I3 replay report in the frozen three-vendor bundle. Archive paths in the evidence lists follow the original Intel project. The table builder checks these reports against the normalized tables and the I3 report in the supplemental Intel archive. It does not invoke a simulator or repeat the neural network evaluation.

## Paired coordinates and independent checks

The additional [coordinate comparisons](tableS5_4c_transitions.csv) give 18 contrasts derived from the same 21 runs. Comparing one pair in two ways does not add a trial. Each coordinate is a zero-based pair (waveform, output). The table lists outputs that returned within tolerance, newly exceeded it or remained outside it. Only runs with bounds checks enter these comparisons.

For the 8-output encoder, tuning with the initial tables restored (28, 6) and (242, 4) and introduced violations at (3, 6) and (17, 6). The total remained 13, with 11 persistent violations. With the revised tables, the sole violation at baseline occurred at (188, 2). The original Python value there was 0.0187780783. Its allowed error was 0.0010187781. Tuning lowered the absolute error from 0.0010473654 to 0.0008032247. The error-to-tolerance ratio therefore fell from 1.028 to 0.788. The ELU-only control gave the same two codes (1,162 and 1,178). This waveform has defined outputs in both guarded runs. Its invalid index in the unmodified control has no bearing on those two comparisons.

The original Intel report records 6,144 matching codes at four endpoints. In this audit we reconstructed the fixed-point operations independently using the delivered inputs, model weights and software references. The delivery omits the original Wave 2 fixed-point evaluator, all four original endpoint files and the build directories. The recorded 6,144-code comparison cannot be repeated directly from those files. All 21 output-array digests, error statistics on defined outputs and first invalid accesses matched the report. The two tuned endpoints also had independently accessible arrays in the Experiment 1 delivery with matching digests. Direct comparison confirmed 3,072 integer codes. The verification covers these outputs and inputs only.

For the 15 implementation, resource and simulation timing rows, we checked the export against the archived tables and extraction code. The 30 source references include paths and digests. The delivery omits the underlying tool reports, so the original resource estimates and failed-fit diagnostics could not be extracted again from those reports.

### Two checks beyond the original 21 runs

For a separate software diagnostic we held the index arithmetic and the Softsign table fixed at their unmodified definitions. We changed only the sampling point of each of the 4,096 ELU bins from its left edge to its centre. The invalid frame sets remained identical. At baseline, the number of violations fell from 898 to 7 among 1,020 defined values for four outputs, and from 1,945 to 18 among 2,024 for eight. With tuned settings the corresponding changes were 898 to 7 and 1,947 to 12. This diagnostic measures sensitivity to the ELU table values on the common defined subset. It leaves the invalid accesses unresolved. Its four paired comparisons do not enter Fig. 6d or the 21-row table.

In an independent comparison, we decoded the Experiment 2 board records for the two tuned encoders. For each of the 512 transactions, the decoded request reproduced all 256 fixed-point input codes. The recorded responses yielded 1,024 and 2,048 output codes, respectively, all equal to the tuned G2 outputs with revised tables. The comparison applies to these captures alone. It supplies no board result for the alternative table designs or for the full 7,495-waveform set.

The electronic supplement includes the independent arithmetic results in `replay.json`, the two additional checks in `midpoint_control.json` and `verify_g4.json`, and the archived resource references in `reported_sources.csv`.
