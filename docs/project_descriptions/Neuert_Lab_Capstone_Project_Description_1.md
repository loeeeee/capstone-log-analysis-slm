# Single-Cell Time-Series Image Analysis: Automated Segmentation, Tracking, and Feature Extraction

**Team size:** Individual project, or a 2-person team for students who
want to split segmentation/tracking work from feature-extraction and
usability work.

## Overview

You will build and validate an automated pipeline for segmenting,
tracking, and extracting quantitative features from single cells imaged
by time-lapse bright-field and fluorescence microscopy. The project
focuses on applying and extending modern deep-learning segmentation
tools (e.g., Cellpose 2.0) and cell-tracking algorithms to substantially
improve tracking efficiency over the lab's current pipeline. Extracted
single-cell trajectories and single cell features such ascell division,
cell-cycle stage, morphology, organelle features, which will feed
downstream signaling and modeling analyses used elsewhere in the lab.
The pipeline should include a lightweight GUI for setting analysis
parameters and manual review, and should run efficiently both on a local
desktop (Mac/Windows) and on Vanderbilt's ACCRE Unix compute cluster.

## Audience

Designed for undergraduate or graduate data science students with
interest in computer vision, deep learning, and quantitative cell
biology. No prior wet-lab experience is required.

## Motivation and background

- The lab studies signal transduction using time-lapse microscopy of
  live yeast cells subjected to time-varying (fine-grained, precisely
  controlled) chemical stimulations of the stress-sensing (HOG)
  signaling pathway.

- A representative dataset consists of bright-field images sampled every
  10 seconds and fluorescence images sampled every 1 minute, for 50
  minutes, across 31 stimulation conditions with 2–4 biological
  replicates and \>100 single cells per replicate — yielding roughly
  9,300 single-cell traces, ~465,000 fluorescent time points, and ~2.79
  million bright-field time points.

- The current 2D segmentation and tracking pipeline (built around
  Cellpose 2.0 for segmentation and in-house tracking tools) achieves
  only ~30–50% segmentation/tracking efficiency, discarding a large
  fraction of usable cells and introducing potential bias into
  downstream analyses.

- Feature extraction and 3D segmentation of cells and nuclei directly
  from epifluorescence and bright-field z-stacks are not currently
  possible with the lab's pipeline, limiting the features that can be
  extracted (e.g., organelle morphology in 3D) from cell images and time
  traces and limiting the usability of the imaging datasets already
  collected.

## Core goals

1\) Conduct and document an AI-assisted literature review of current
cell-segmentation and cell-tracking methods (e.g., Cellpose and
successors, other deep-learning segmenters, and leading tracking
algorithms) to inform tool selection and benchmarking targets.

2\) Benchmark and improve the existing 2D segmentation and tracking
pipeline to raise efficiency meaningfully above the current 30–50%
baseline.

3\) Build a feature-extraction module that computes cell division,
cell-cycle stage, morphology, and organelle features from cell images
and tracked single-cell trajectories.

4\) Validate the pipeline's outputs against manually curated
ground-truth annotations and allow for human in the look segmentation,
feature selection, and tracking improvements.

## Learning objectives

By the end, you will be able to:

- Conduct and critically evaluate an AI-assisted literature review of
  segmentation and tracking methods relevant to the project.

- Apply and fine-tune deep-learning image segmentation models (e.g.,
  Cellpose) to biological microscopy data.

- Research, implement, and adapt, if possible, existing cell-tracking
  algorithms and evaluate tracking accuracy on noisy, high-throughput
  time-lapse data.

- Work with large, multi-dimensional imaging datasets (millions of time
  points across many conditions).

- Extract and validate quantitative single-cell features (cell cycle
  stage, organelle features) from tracked trajectories.

- Evaluate pipeline performance rigorously against ground truth and
  report efficiency/accuracy metrics.

- Use agentic AI coding assistants effectively and responsibly to
  accelerate pipeline development, debugging, and performance
  optimization.

## Datasets and scope

- Lab-generated time-lapse microscopy datasets of yeast cells
  (bright-field and fluorescence) under more than 50 time-varying
  stimulation conditions of the HOG stress-signaling pathway (Jashnsaz
  et al., iScience, 2025).

- Existing partially-processed segmentation/tracking outputs (~30–50%
  efficiency) usable as a baseline for comparison.

- Publicly available pretrained segmentation models (e.g., Cellpose
  2.0/Cellpose-SAM) and tracking frameworks identified during the
  literature review, as starting points.

## Pipeline components

***1) Data ingestion and QC***

- Load and organize raw bright-field/fluorescence time-lapse image
  stacks and associated experimental metadata (condition, replicate,
  time point).

- Establish a configuration-driven structure so new imaging datasets can
  be added without pipeline changes.

***2) 2D segmentation***

- Apply and fine-tune Cellpose 2.0/Cellpose-SAM (or comparable models
  identified in the literature review) for 2D cell and nuclear
  segmentation.

***3) Cell tracking***

- Apply/adapt cell-tracking algorithms (selected from the literature
  review) to connect segmented cells across time points.

- Use human in the loop feedback that adds to the ground truth to
  improve performance

- Diagnose and address sources of tracking failure to raise the current
  30–50% efficiency.

***4) Feature extraction***

- Compute per-cell, per-time-point features: morphology, cell division,
  cell-cycle stage, organelle characteristics.

- Aggregate into single-cell trajectory tables suitable for downstream
  signaling/modeling analyses.

***5) Validation***

- Compare pipeline segmentation/tracking/feature outputs against
  manually curated ground truth on a held-out subset.

- Report efficiency, precision/recall, and trajectory-level accuracy
  metrics.

## Deliverables

***Segmentation and tracking pipeline***

- Modular, documented codebase (Python or MATLAB) for 2D segmentation
  and tracking, configuration-driven for new datasets.

- Quantified efficiency improvement over the current 30–50% baseline.

- Improved speed of segmentation and tracking using parallelization and
  GPU support where available.

- Code that runs on both a local desktop (Mac/Windows) and Vanderbilt's
  ACCRE Unix compute cluster.

***Feature extraction module***

- Code producing single-cell trajectory tables (cell division,
  cell-cycle stage, morphology, organelle features).

- Validation report comparing outputs to ground truth.

***Usability***

- A GUI for setting up image-analysis parameters and for manual
  inspection of segmentation/tracking results.

***Figures and report***

- QC and validation figures (segmentation overlays, tracking accuracy,
  feature distributions).

- Short report (4–6 pages): literature review summary, methods,
  benchmarking results, limitations, and recommendations for further
  improvement.

## Prerequisites

- Programming: Python or MATLAB; familiarity with image processing.

- Machine learning: basic convolutional neural network concepts;
  experience with (or willingness to learn) Cellpose or similar
  segmentation tools.

- Familiarity with, or willingness to use, agentic AI coding assistants
  (e.g., Claude Code, GitHub Copilot) for pipeline development,
  debugging, and optimization.

- Helpful but not required: prior exposure to cell biology, microscopy,
  or bioimage analysis.

## Milestones (6–9 weeks)

- Week 1: Literature/tool research and review (segmentation and tracking
  methods); acquire and organize sample datasets; set up environment.

- Week 2: Implement/fine-tune 2D segmentation; establish baseline
  efficiency metrics.

- Week 3: Implement/evaluate cell tracking; diagnose failure modes
  limiting efficiency.

- Week 4: Iterate on segmentation/tracking to improve efficiency;
  benchmark against the current pipeline.

- Week 5: Build feature-extraction module (cell division, cell-cycle
  stage, organelle features) from tracked trajectories.

- Week 6: Validate pipeline against manually curated ground truth;
  quantify overall improvement.

- Week 7–9 (optional): Build GUI; optimize for GPU/ACCRE-cluster
  performance; extend to additional conditions/datasets; explore
  alternative segmentation/tracking architectures; sensitivity analyses.

## Assessment criteria

- Quality and thoroughness of the AI-assisted literature review and its
  influence on tool/method selection.

- Measurable improvement in segmentation/tracking efficiency over the
  current baseline.

- Quality and biological plausibility of extracted single-cell features.

- Rigor of validation against ground truth and clarity of reporting.

- Code quality, documentation, GUI, and reusability of the pipeline for
  new datasets.

## Notes on ethics, reproducibility, and disclosures

- Underlying imaging datasets are partially unpublished lab data
  associated with Jashnsaz et al. (iScience, 2025) and follow-on work;
  students should treat unpublished data and preliminary results as
  confidential and may be asked to sign a data use agreement.

- Record software versions, model checkpoints, and parameters used for
  reproducibility.

- Clearly distinguish automated/AI-assisted outputs from validated,
  ground-truth-checked results.

## References

Stringer C, Wang T, Michaelos M, Pachitariu M. Cellpose: a generalist
algorithm for cellular segmentation. Nat Methods. 2021;18:100–106.

Pachitariu M, Rariden M, Stringer C. Cellpose-SAM: superhuman
generalization for cellular segmentation. bioRxiv 2025.04.28.651001.
doi:10.1101/2025.04.28.651001.

Ulman V, Maška M, Magnusson K, et al. An objective comparison of
cell-tracking algorithms. Nat Methods. 2017;14:1141–1152.
doi:10.1038/nmeth.4473.

Dietler N, Minder M, Gligorovski V, Economou AM, Joly DAHL, Sadeghi A,
Chan CHM, Koziński M, Weigert M, Bitbol AF, Rahi SJ. A convolutional
neural network segments yeast microscopy images with high accuracy. Nat
Commun. 2020;11:5723. doi:10.1038/s41467-020-19557-4. PMID: 33184262;
PMCID: PMC7665014.

Nagarajan S, Naganathan SR. Pushing the limits of automated cell
tracking. Nat Methods. 2025;22:2236–2238.
doi:10.1038/s41592-025-02761-9.

Betjes MA, Kok RNU, Tans SJ, et al. Cell tracking with accurate error
prediction. Nat Methods. 2025;22:2400–2410.
doi:10.1038/s41592-025-02845-6.

Bragantini J, Theodoro I, Zhao X, et al. Ultrack: pushing the limits of
cell tracking across biological scales. Nat Methods. 2025;22:2423–2436.
doi:10.1038/s41592-025-02778-0.

Jashnsaz H, et al. iScience. 2025.
