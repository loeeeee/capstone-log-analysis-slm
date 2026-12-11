# Deep Learning of Biological Signaling Networks from Time-Series Data to Predict Mutant Protein Behavior

**Team size:** Individual project, or a 2-person team splitting model
development/benchmarking from the mutant-prediction and GUI/retraining
work.

## Overview

You will research, build, and evaluate deep-learning models — informed
by known signaling-network topology — that predict the dynamic
activation of an intracellular signaling protein (Hog1 kinase in the
yeast stress-response pathway) in response to arbitrary time-varying
stimuli. Building on the lab's existing pruned recurrent neural network
(RNN) models and mechanistic ODE models, you will extend and benchmark
alternative architectures and apply the resulting models to predict
signaling dynamics for pathway mutants not present in the training data.

## Audience

Designed for students with interest in deep learning for dynamical
systems, computational biology, and systems modeling. Familiarity with
neural networks and some exposure to differential equations is helpful.

## Motivation and background

- Using the known network topology of the yeast HOG (high-osmolarity
  glycerol) signaling pathway — drawing on work from the Saito, Thorner,
  Hohmann, Dohlman, and Levin labs — the lab has built ordinary
  differential equation (ODE) models of increasing complexity, in which
  proteins regulate one another as a dynamic system.

- In parallel, fine-grained, precisely controlled time-varying
  stimulations were delivered to single cells (multiple biological
  replicates, 100+ single cells each) to measure signaling dynamics:
  stimuli propagate through signaling to affect cell growth.

- The lab has also developed pruned recurrent neural network (RNN)
  models that combine the known topology (“discovered regulations”) with
  additional pairwise interactions among all nodes added at low (5%)
  strength to capture unknown regulations, tested with ReLU, sigmoid,
  and tanh activation functions.

- A key finding: neural networks trained only on step-function stimulus
  profiles fail to learn generalizable Hog1 activation dynamics for
  novel temporal input shapes, whereas networks trained on diverse
  stimulus profiles perform substantially better and generalize to
  unseen temporal inputs (training/validation/testing performance
  quantified by mean-squared error).

## Core goals

1\) Conduct and document an AI-assisted literature review of (a)
deep-learning approaches for dynamical/biological time-series prediction
(RNNs and alternative architectures) and (b) the background pathway
literature on the High Osmolarity Glycerol (HOG) signal-transduction
pathway in budding yeast (e.g., work from the Saito, Thorner, Hohmann,
Dohlman, and Levin labs), to inform model design and mutant-encoding
choices.

2\) Extend and refine pruned RNN (and/or alternative conventional,
convolutional, recurrent, or other) architectures for modeling Hog1
activation dynamics.

3\) Systematically compare architectures, activation functions, and
training-data diversity for generalization performance on held-out
temporal stimulus profiles.

4\) Apply trained models to predict signaling dynamics for pathway
mutants not seen during training, using network topology to inform how
mutations are encoded (e.g., removed or altered edges/nodes).

5\) Benchmark deep-learning predictions against the mechanistic ODE
model and against experimental single-cell data.

## Learning objectives

By the end, you will be able to:

- Conduct and critically evaluate an AI-assisted literature review
  spanning both deep-learning methods and the relevant signaling-pathway
  biology.

- Design, train, and evaluate RNN and other deep-learning architectures
  for time-series/dynamical-systems prediction.

- Encode biological network topology as structural priors in a neural
  network (pruning, informed connectivity).

- Evaluate model generalization on out-of-distribution stimulus data
  using rigorous train/validation/test splits.

- Compare deep-learning and mechanistic (ODE) modeling approaches for
  the same biological system.

- Translate model predictions into testable hypotheses about mutant
  protein behavior.

- Use agentic AI coding assistants effectively for model implementation,
  debugging, and experiment automation.

## Datasets and scope

- Existing lab single-cell time-course fluorescence data (nuclear Hog1
  reporter dynamics) collected under diverse, fine-grained time-varying
  stimuli (multiple biological replicates, 100+ cells per condition).

- Simulated data from the lab's ODE models of the HOG pathway, including
  simulated mutant perturbations.

- Existing trained pruned-RNN model checkpoints and
  training/validation/testing splits as a starting point.

## Pipeline components

***1) Data preparation***

- Organize experimental single-cell time-series data and simulated ODE
  trajectories into training/validation/testing sets.

- Encode diverse stimulus profiles (step, ramps, oscillatory, etc.) to
  support generalization.

***2) Model architecture and training***

- Implement/extend pruned RNN or alternative models with
  topology-informed connectivity plus low-strength (~5%) added pairwise
  interactions for unknown regulations.

- Evaluate alternative architectures (conventional feed-forward,
  convolutional, recurrent) and activation functions (ReLU, sigmoid,
  tanh).

- Train and evaluate models on both a local workstation and Vanderbilt's
  ACCRE compute cluster, using GPU acceleration where available.

***3) Generalization benchmarking***

- Quantify performance (e.g., mean-squared error) across training,
  validation, and testing sets for step-only vs. diverse-stimulus
  training regimes.

- Characterize failure modes for models trained on limited stimulus
  diversity.

***4) Mutant prediction module***

- Define an approach for encoding mutant perturbations (topology edits)
  consistent with the ODE model structure.

- Generate and interpret model predictions for mutant Hog1 activation
  dynamics.

***5) Comparison to mechanistic model***

- Compare deep-learning mutant predictions to ODE-model predictions and,
  where available, experimental data.

- Summarize agreement/disagreement and biological interpretation.

## Deliverables

***Modeling codebase***

- Trained deep-learning model(s) with documented architecture, training
  procedure, and performance metrics.

- Mutant-prediction module and comparison framework against the ODE
  model.

***Benchmarking report***

- Systematic comparison of architectures/activation functions/training
  regimes on generalization performance.

- Analysis of predicted mutant signaling dynamics with biological
  interpretation.

***Usability***

- A GUI that displays the model topology and supports running
  simulations, as well as importing new mutant data to continuously
  retrain and improve the model.

***Figures and report***

- Training/validation/testing fit plots (model predictions vs. measured
  data) for representative stimulus profiles.

- Short report (4–6 pages): literature review summary, methods, results,
  comparison to mechanistic model, limitations, and proposed follow-up
  experiments.

## Prerequisites

- Programming: agentic AI-assisted coding in Python (PyTorch or
  TensorFlow) and MATLAB; solid grounding in neural network
  fundamentals.

- Helpful: exposure to ordinary differential equations / dynamical
  systems, and to biological signaling networks.

- Statistics: train/validation/test methodology, error metrics, basic
  model comparison.

## Milestones (6–9 weeks)

- Week 1: Literature review of the HOG pathway and existing lab models;
  set up environment; review existing RNN checkpoints and data.

- Week 2: Reproduce baseline pruned-RNN training and evaluation on
  existing data splits.

- Week 3: Implement/compare alternative architectures and activation
  functions.

- Week 4: Systematic generalization benchmarking (step-only vs.
  diverse-stimulus training).

- Week 5: Design mutant-encoding approach consistent with ODE topology;
  generate mutant predictions.

- Week 6: Compare deep-learning mutant predictions to ODE model outputs
  and available experimental data.

- Week 7: Refine models based on comparison results; build GUI for
  topology visualization, simulation, and retraining; finalize
  benchmarking report.

- Week 8–9 (optional): Explore additional architectures
  (transformer/attention-based models), sensitivity analyses on
  interaction strength, extended mutant panels.

## Assessment criteria

- Quality and thoroughness of the AI-assisted literature review (deep
  learning and pathway biology) and its influence on modeling choices.

- Rigor of the generalization benchmarking across architectures and
  training regimes.

- Soundness of the mutant-encoding approach and biological plausibility
  of predictions.

- Quality of comparison between deep-learning and mechanistic (ODE)
  predictions.

- Depth of biological interpretation and feasibility of proposed
  follow-up experiments.

- Code quality, documentation, GUI, and reproducibility.

## Notes on ethics, reproducibility, and disclosures

- Underlying experimental and modeling data are associated with an
  unpublished manuscript (Jashnsaz et al., in preparation); treat data,
  model architectures, and results as confidential until publication.

- Clearly distinguish confirmed experimental findings from model
  predictions/extrapolations, especially for mutant predictions that
  have not been experimentally validated.

- Record model versions, random seeds, and hyperparameters for
  reproducibility.

## References

Jashnsaz H, et al. (in preparation).

Popinga AN, Forman J, Svetlov D, Vo H, Munsky B. The Stochastic System
Identification Toolkit (SSIT) to model, fit, predict, and design
experiments. bioRxiv 2026.02.20.707039.

Background reading (to be located and reviewed by the student as part of
the literature-review deliverable): the High Osmolarity Glycerol (HOG)
signal-transduction pathway in budding yeast, including work from the
Saito, Thorner, Hohmann, Dohlman, and Levin labs.
