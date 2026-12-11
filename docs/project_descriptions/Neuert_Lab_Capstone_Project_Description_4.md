# TimeFlowAnalysis — Automated, Extensible, AI-Assisted Analysis of Multiplexed Time-Course Cytometry

**Team size:** 1-person

## Overview

You will implement TimeFlowAnalysis, a fully automated pipeline for
multiplexed, time-course flow and mass cytometry, which is partially
developed in R but needs to run in MATLAB or Python. The project
emphasizes reproducibility, scalability, and AI-assisted decision
support. After building the pipeline (automated gating, debarcoding,
replicate alignment, and temporal quantification), you will integrate AI
modules to suggest pipeline improvements and alternative analyses, adapt
the workflow when new datasets are added, and propose new experiments
based on observed dynamics. The pipeline includes automated statistical
testing for biological replicates and for comparisons across time-course
data, mutants, or drug exposures.

## Audience

Designed for senior undergraduates and junior graduate students in
quantitative biology, bioengineering, computational biology, applied
math/statistics, or related fields.

## Motivation and background

- TimeFlowAnalysis is a novel, automated analysis pipeline currently
  partially implemented in R for multiplexed flow cytometry time
  courses. It minimizes operator bias by defining analysis via
  algorithms, enabling efficient visualization and rigorous,
  reproducible outputs across platforms (flow cytometry, CyTOF).

- Prior work demonstrates robustness across Jurkat cell time courses,
  PBMCs stimulated with IFN-α, and EGF-stimulated mammary epithelial
  cells. The pipeline processes FCS files in parallel, consistent with
  multiplexed batch designs.

- FCBapp (R/Shiny) provides automated debarcoding and thresholding for
  two-dye fluorescent cell barcoding (FCB), with web and local
  deployment options.

- References and tooling drawn from R/Bioconductor (flowCore), MASS,
  ggridges; datasets from FlowRepository.

- The underlying dataset used to develop and validate this pipeline
  includes barcoded time-series flow cytometry with 12 time points, 3
  replicates, 2 conditions, and 20–100 markers (Thiemicke et al.,
  Science Advances, 2021).

## Core goals

1\) Conduct and document an AI-assisted literature review of automated
cytometry gating/debarcoding/analysis methods and existing tooling
(e.g., flowCore, CATALYST, and other automated gating packages) to
inform implementation choices.

2\) Implement the pipeline in MATLAB or Python (baseline), informed by a
review of the lab's existing partial R implementation.

3\) Integrate AI to: suggest preprocessing improvements and alternative
quantitative analyses; re-analyze automatically when new data are added;
propose new experiments based on comparative outcomes.

4\) Provide automated statistical testing for biological replicates and
for comparisons across time-course data, mutants, or drug treatments.

## Learning objectives

By the end, you will be able to:

- Conduct and critically evaluate an AI-assisted literature review of
  automated cytometry analysis methods.

- Build a reproducible, modular pipeline for automated gating,
  debarcoding, replicate alignment, and temporal quantification
  (ON-fraction, median trajectories).

- Review and reuse relevant components of the existing partial R
  implementation while building a robust MATLAB or Python
  implementation, selecting appropriate libraries for feature parity
  with established methods.

- Apply replicate-aware statistical tests (mixed models, permutation
  tests, multiple testing correction).

- Use AI to recommend pipeline improvements, alternative metrics, and
  visualizations; generate hypotheses and propose new experiments when
  new datasets are ingested.

- Interpret signaling dynamics across conditions, markers, and platforms
  (flow cytometry and CyTOF).

- Use agentic AI coding assistants to accelerate implementation,
  debugging, and performance optimization.

## Datasets and scope

- FCB time-course PBMCs from healthy donors vs. Primary Sjögren’s
  Syndrome upon IFN-α stimulation (e.g., pSTAT1).

- Jurkat suspension cells with FCB (stress/apoptosis markers).

- CyTOF time course of EGF-stimulated human mammary epithelial cell
  lines (e.g., pERK, pAKT).

- Barcoded time-series flow cytometry with 12 time points, 3 replicates,
  2 conditions, and 20–100 markers (Thiemicke et al., Science Advances,
  2021).

## Pipeline components

***1) Data ingestion and configuration***

- Existing partial implementation (R): flowCore for FCS I/O; metadata
  schemas (YAML/JSON) specifying barcode channels, time-point maps,
  replicates, marker panels; parallel batch processing.

- Target implementation (MATLAB or Python): FCS I/O via MATLAB's
  Bioinformatics Toolbox / FCS readers, or Python (e.g., FlowCal,
  fcsparser); adopt a similar config-driven approach to enable “drop-in”
  new datasets.

***2) Automated gating***

- Singlets: FSC-H vs. FSC-A with robust linear modeling (MATLAB:
  robustfit; Python: statsmodels RLM) to exclude doublets.

- Debris: density-based or elliptical gates on FSC/SSC (MATLAB:
  ksdensity or fitgmdist for Gaussian mixtures; Python: scikit-learn
  GaussianMixture/KDE; morphological filtering).

***3) Debarcoding and demultiplexing***

- Sequential 1-D clustering on barcode channels (e.g., Pacific Orange
  then Pacific Blue) using k-means (MATLAB: kmeans; Python: scikit-learn
  KMeans).

- Combine cluster indices to define unique barcoded populations; assign
  time points via provided maps or inferred density peaks.

- FCBapp (R/Shiny) inspiration: automated gating for main population,
  two-dye debarcoding, simultaneous thresholding across time points.

***4) Histogram processing and replicate alignment***

- Generate per-time-point marker histograms; ridgelines/small multiples.

- Align replicates by shifting all time points by differences in control
  medians; extend to CyTOF (median metal intensity alignment).

- Provide normalization to compare markers across panels
  (unstained/control-based scaling).

***5) Temporal quantification***

- Automated ON-threshold from the 95% cumulative fraction of the control
  distribution; compute ON-fraction and median intensity at each time
  point.

- Aggregate replicates (mean ± SD; confidence intervals).

***6) Automated statistical testing***

- Within-condition time-course effects: repeated-measures or linear
  mixed-effects models (MATLAB: fitlme; Python: statsmodels MixedLM).

- Between conditions (mutants/drugs): pointwise tests (t-tests/Wilcoxon
  with BH correction), permutation tests, and trajectory-level contrasts
  (functional data analysis or summary metrics like area-under-curve,
  time-to-peak).

- Report effect sizes, confidence intervals, adjusted p-values; produce
  clear comparative plots.

***7) AI-assisted analysis and experiment design***

- AI advisor consumes pipeline outputs and metadata to suggest
  preprocessing improvements (compensation/transform choices, automatic
  k selection, gate refinement).

- Recommend alternative quantification (mixture-model ON calls, dynamic
  thresholds, AUC/time-to-peak/response latency).

- Propose visualization variants (ridgelines, small multiples, bivariate
  quadrant dynamics).

- Generate hypotheses and propose new experiments (e.g., add markers,
  adjust sampling density near activation phases, test additional
  ligands/doses, perturb inferred pathway nodes, expand mutant panel).

- When new data are added via config, the pipeline re-runs automatically
  and the AI updates recommendations and experiment proposals.

- Implementation options: language-agnostic AI via REST APIs callable
  from MATLAB or Python; or a shared notebook that ingests standardized
  outputs.

## Deliverables

***Existing R implementation review***

- Brief documentation summarizing the functions and current limitations
  of the existing partial R implementation, used to inform the
  MATLAB/Python build.

***MATLAB or Python implementation***

- A GUI that runs modular scripts, or a Quarto/Jupyter-style report;
  configuration files for dataset addition.

- Automated gating, debarcoding, replicate alignment, temporal
  quantification, and statistical testing.

- Validation against any existing R outputs where available (numerical
  tolerances, plots, summary statistics).

***AI advisor***

- Scripts/notebooks or API-connected modules that generate improvement
  suggestions, alternative analyses, and proposed experiments.

- Automated re-analysis and updated suggestions when new datasets are
  ingested.

***Figures and reports***

- QC plots (FSC-A vs FSC-H; FSC vs SSC), barcode clustering and
  time-point assignment.

- Per-time-point histograms; replicate-aligned ridgelines.

- Temporal ON-fraction and median trajectories with uncertainty ribbons.

- Comparative plots across time-course data, mutants, or drugs with
  statistical summaries.

- Short report (4–6 pages): literature review summary, methods
  (algorithms, parameters, implementation decisions, AI/stats
  frameworks), results, AI suggestions and their impact, discussion of
  robustness/limitations and proposed next experiments.

## Prerequisites

- Programming: MATLAB (Statistics and Machine Learning Toolbox;
  Bioinformatics Toolbox or FCS readers) or Python (pandas,
  scikit-learn, statsmodels); ability to read existing R code (dplyr,
  flowCore, MASS) well enough to review it.

- Statistics: linear models, robust regression, mixed-effects models,
  permutation tests, multiple testing correction.

- Cytometry: FSC/SSC, compensation/transforms, gating, FCB concepts;
  CyTOF basics.

- Familiarity with, or willingness to use, agentic AI coding assistants
  (e.g., Claude Code, GitHub Copilot) for implementation, debugging, and
  optimization.

## Milestones (6–9 weeks)

- Week 1: AI-assisted literature/tool review; review existing R
  implementation; acquire datasets from FlowRepository; define metadata
  schema; set up MATLAB or Python environment.

- Week 2: Implement automated gating (MATLAB or Python); validate QC;
  document parameters.

- Week 3: Implement debarcoding; assign time points; batch processing;
  export demultiplexed subsets.

- Week 4: Histograms, replicate alignment, temporal quantification;
  preliminary stats; initial results.

- Week 5: Build GUI for parameter setup and results review.

- Week 6: Automated statistical testing (mixed models, permutation
  tests, multiple-testing correction); validate against existing R
  outputs where available; performance tuning.

- Week 7: Integrate AI advisor; generate pipeline improvement
  suggestions, alternative analyses, and experiment proposals; enable
  automatic re-runs on new data.

- Week 8–9 (optional): Advanced statistics (functional data analysis),
  sensitivity analyses (threshold percentiles, clustering k), CyTOF
  generalization, ACCRE-cluster performance tuning.

## Assessment criteria

- Quality and thoroughness of the AI-assisted literature review and its
  influence on implementation choices.

- Correctness, robustness, and reproducibility of automated gating and
  debarcoding.

- Quality and completeness of the MATLAB/Python implementation, informed
  by sound review of the existing R code (feature coverage, validated
  outputs, maintainable code).

- Appropriate statistical testing with clear uncertainty reporting and
  multiple testing control.

- Usefulness and clarity of AI-generated recommendations and
  experimental proposals.

- Code quality, documentation, GUI, and depth of biological
  interpretation; feasibility of proposed follow-up experiments.

## Notes on ethics, reproducibility, and disclosures

- Use de-identified, publicly available datasets; record software
  versions, seeds, and configurations; share code and parameters.

- Clearly distinguish AI suggestions from confirmatory results; validate
  key findings with appropriate statistics.

- Disclosure: the code described in the source manuscript is part of a
  provisional patent application; ensure proper attribution and abide by
  licensing terms when reusing code and datasets.

## Selected references and tools

- flowCore: Basic structures for flow cytometry data (Bioconductor).

- MASS: Support functions for robust regression and statistics.

- ggridges: Ridgeline plots in ggplot2.

- R/Shiny: Web application framework (FCBapp for automated debarcoding
  and thresholding).

- FlowRepository: Annotated cytometry datasets.

- Mixed-effects modeling: lme4/nlme (R), fitlme (MATLAB).

## References

Thiemicke A, Neuert G. Kinetics of osmotic stress regulate a cell fate
switch of cell survival. Sci Adv. 2021 Feb 19;7(8):eabe1122. doi:
10.1126/sciadv.abe1122. PMID: 33608274; PMCID: PMC7895434.
