# [Project Title]

**Team size:** [Individual project, or an N-person team — describe how the work splits across team members.]

## Overview

[Describe what the student(s) will research, build, and/or evaluate. State the main technical approach, the existing lab assets being extended (pipelines, models, instruments), and the downstream use of the outputs.]

## Audience

[Describe the intended student profile: degree level, field(s) of interest, and which background skills are required vs. helpful. State explicitly if no prior wet-lab experience is required.]

## Motivation and background

- [Why this problem matters: biological or technical context, e.g., the pathway, instrument, or dataset the lab studies.]
- [Current state of the art or the lab's existing capabilities and the specific gap/limitation this project addresses, including any quantitative baseline (e.g., current ~30–50% efficiency).]
- [Key prior results, datasets scale, publications, or tooling that make the project feasible now.]
- [Optional: findings from prior work that directly motivate this project's design choices.]

## Core goals

1) Conduct and document an AI-assisted literature review of [topic] to inform [tool/method selection, benchmarking targets, model design].

2) [Primary technical goal: build, extend, or implement the core pipeline/model/software.]

3) [Secondary technical goal: benchmarking, scaling, or extending to a new domain/context.]

4) [Validation goal: compare outputs against ground truth, published results, or mechanistic baselines.]

5) [Optional/usability goal: GUI, dashboard, or interface deliverable.]

## Learning objectives

By the end, you will be able to:

- Conduct and critically evaluate an AI-assisted literature review of [methods relevant to the project].
- [Apply/develop a core technical skill: modeling, segmentation, pipeline engineering, statistics, etc.]
- [Evaluate performance rigorously: benchmarking against baselines/ground truth with quantitative metrics.]
- [Work with the project's characteristic data type: large imaging datasets, time-series, sequence data, instrument outputs.]
- [Domain-specific objective: translate technical results into biological or application-relevant interpretation.]
- Use agentic AI coding assistants effectively and responsibly to accelerate [development, debugging, and optimization].

## Datasets and scope

- [Lab-generated or experimental dataset, with scale details: conditions, replicates, time points, cell counts.]
- [Existing partially-processed outputs, model checkpoints, or codebases usable as a baseline.]
- [Public/reference data, pretrained models, or benchmark sets (with citations).]
- [Scope limits: what is in or out of scope; any proprietary/IP-sensitive data constraints.]

## Pipeline components

***1) [Component name]***

- [Responsibilities of this stage: inputs, processing, outputs.]
- [Configuration/extensibility notes (e.g., config-driven addition of new datasets).]

***2) [Component name]***

- [What is implemented or fine-tuned here, and with which tools/algorithms.]

***3) [Component name]***

- [What is implemented here; note failure modes to diagnose or human-in-the-loop elements.]

***4) [Validation component]***

- [How outputs are compared against ground truth, baselines, or published results.]
- [Metrics reported: efficiency, precision/recall, MSE, effect sizes, etc.]

*(Alternatively, for projects centered on methodology rather than a staged pipeline, use a "Methodology / approach" section with bullets for language/framework/tooling choices.)*

## Deliverables

***[Deliverable group 1 — e.g., Core pipeline/codebase]***

- [Modular, documented codebase (Python/MATLAB/R) with specified capabilities.]
- [Quantified improvement or performance target relative to baseline.]
- [Runtime requirements: local desktop and/or ACCRE cluster, GPU support.]

***[Deliverable group 2 — e.g., Analysis/benchmarking report]***

- [Comparison results against existing tools or baselines, with example outputs.]
- [Statistical support and biological interpretation.]

***Usability***

- [GUI, dashboard, CLI, or web interface for configuring parameters and reviewing results.]

***Figures and report***

- [QC/validation figures: overlays, accuracy plots, distributions, trajectories.]
- [Short report (4–6 pages): literature review summary, methods, results, limitations, and recommendations/follow-up.]

## Prerequisites

- Programming: [languages and relevant libraries/toolboxes].
- [Domain knowledge: ML concepts, statistics, biology/cytometry/sequence background — required vs. helpful.]
- [Statistics/methods background as applicable.]
- Familiarity with, or willingness to use, agentic AI coding assistants (e.g., Claude Code, GitHub Copilot) for [implementation, debugging, and optimization].

## Milestones (6–9 weeks)

- Week 1: AI-assisted literature/tool review; acquire and organize datasets; set up environment; review existing codebases/checkpoints.
- Week 2: [Reproduce baseline / implement first core component; establish baseline metrics.]
- Week 3: [Implement second component or first extension; begin iteration.]
- Week 4: [Iterate/improve against baseline; preliminary benchmarking.]
- Week 5: [Build analysis/feature/statistics module.]
- Week 6: [Validate against ground truth/published results; quantify improvement.]
- Week 7: [Build GUI/dashboard; integrate outputs; finalize benchmarking.]
- Week 8–9 (optional): [Advanced extensions: alternative architectures, sensitivity analyses, performance tuning, additional datasets.]

## Assessment criteria

- Quality and thoroughness of the AI-assisted literature review and its influence on [tool/method/design choices].
- [Measurable technical improvement over baseline, or correctness of reproduction.]
- [Rigor of validation/benchmarking and clarity of quantitative reporting.]
- [Quality and plausibility of domain-relevant interpretation of results.]
- Code quality, documentation, [GUI/usability], and reproducibility of the [pipeline/software].

## Notes on ethics, reproducibility, and disclosures

- [Confidentiality: unpublished lab data, manuscripts in preparation, NDAs, or data use agreements.]
- [IP/licensing: patent applications, institutional IP, code licensing, attribution requirements.]
- [Reproducibility: record software versions, model checkpoints/seeds, hyperparameters, and analysis parameters.]
- [Clear separation of automated/AI-assisted suggestions from validated, ground-truth-checked or statistically confirmed results.]

## References

- [Author A, et al. Title. Journal. Year;volume(pages). doi:...]
- [Author B, et al. Title. Journal. Year;volume(pages). doi:...]
- [Background reading to be located and reviewed by the student as part of the literature-review deliverable.]
