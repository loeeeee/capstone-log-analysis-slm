# Nucleic Acid Probe Design for RNA Molecules, RNA Therapeutics, and CRISPR Genome Editing

**Team size:** 2–3 person team (the expanded scope —
gene-regulation-aware design plus genome-wide/multiplexed scaling plus a
new design context — is sized for a small team; strong individual
students may take a reduced-scope version by agreement with the lab).

## Overview

You will work with TrueProbes, the lab's computational pipeline for
designing optimized nucleic-acid hybridization probes (Hughes et al.,
eLife 2025), which models hybridization thermodynamics and
transcriptome-wide off-target binding to minimize off-target effects.
This project extends and benchmarks TrueProbes genome-wide and for new
applications — RNA-FISH imaging probes, RNA-targeting therapeutic
oligonucleotides, and/or CRISPR guide RNA design — and compares its
performance against existing probe-design tools.

## Audience

Designed for students interested in bioinformatics, sequence analysis,
and computational tool development, with an interest in molecular
biology applications (RNA imaging, RNA therapeutics, genome editing).

## Motivation and background

- TrueProbes is a novel pipeline that models nucleic-acid hybridization
  thermodynamics together with transcriptome-wide off-target scoring to
  design RNA/DNA hybridization probes.

- Using transcript-level expression data, per-probe and total-probe
  off-target benchmarking shows that TrueProbes outperforms traditional
  probe-design software (Hughes et al., eLife 2025).

- The same core design principles — accurate thermodynamic modeling and
  transcriptome-wide off-target minimization — are directly relevant
  beyond RNA-FISH imaging: to RNA-targeting therapeutics (antisense
  oligonucleotides, siRNA), where off-target binding drives toxicity; to
  CRISPR/Cas guide RNA design, where off-target editing is a major
  safety concern; and to RNA pull-down assays (e.g.,
  ChIRP/ChIRP-MS-style approaches) used to identify RNA–protein
  interactions, where probe specificity determines pulldown purity.

## Core goals

1\) Conduct and document an AI-assisted literature review of current
probe/guide design tools and off-target scoring methods (RNA-FISH,
ASO/siRNA, CRISPR guide design) to benchmark TrueProbes against.

2\) Understand, reproduce, and optimize the TrueProbes design and
scoring pipeline (thermodynamic modeling plus transcriptome-wide
off-target scoring).

3\) Expand the pipeline to address specific gene-regulation-aware probe
design principles: isoform detection, intron/exon-specific probe design,
sense–antisense discrimination, strain- or cell-type-agnostic probe
design, allelic RNA detection, and intensity-based multiplexing of probe
signals.

4\) Expand the pipeline to generate probes genome-wide and for
multiplexed RNA detection through code optimization, parallel computing,
use of GPUs, or other acceleration methods.

5\) Extend the pipeline to at least one new nucleic-acid design context:
antisense oligonucleotide/siRNA design and/or CRISPR guide RNA design.

6\) Benchmark the extended pipeline against existing tools in that
domain using on-target efficiency and off-target metrics.

7\) (Optional) Improve usability via a streamlined workflow, GUI, or web
interface for generating probe/guide sets from user-supplied targets.

## Learning objectives

By the end, you will be able to:

- Conduct and critically evaluate an AI-assisted literature review of
  probe/guide design methods relevant to the project.

- Apply nucleic-acid hybridization thermodynamics in a computational
  design pipeline.

- Perform transcriptome-scale sequence search/alignment for off-target
  scoring, including at genome-wide scale.

- Design and execute rigorous benchmarking of bioinformatics tools
  against established alternatives.

- Gain working knowledge of RNA-FISH probe design, RNA therapeutic
  oligonucleotide design, and/or CRISPR guide RNA design principles,
  including gene-regulation-aware design (isoforms, introns/exons,
  allelic detection).

- Build and document a maintainable computational biology
  pipeline/codebase.

- Use agentic AI coding assistants to accelerate implementation,
  debugging, and performance optimization (parallelization, GPU
  acceleration).

## Datasets and scope

- Public reference transcriptome/genome data (e.g., RefSeq/Ensembl) and
  transcript-level expression datasets used for off-target scoring.

- The existing TrueProbes codebase and benchmark datasets described in
  Hughes et al., eLife 2025.

- Public benchmark sets from existing probe/guide-design tools for
  comparison (RNA-FISH probe designers and/or CRISPR guide-design
  tools).

## Pipeline components

***1) Pipeline reproduction***

- Set up and run the existing TrueProbes pipeline; reproduce published
  RNA-FISH probe benchmarking results.

***2) Gene-regulation-aware design***

- Extend scoring/design logic to support isoform detection,
  intron/exon-specific probes, sense–antisense discrimination, strain-
  or cell-type-agnostic design, allelic RNA detection, and
  intensity-based multiplexing.

***3) Genome-wide and multiplexed scaling***

- Optimize the codebase (algorithmic improvements, parallelization, GPU
  acceleration) to support genome-wide probe generation and multiplexed
  RNA detection.

***4) Extension to new design context***

- Adapt the thermodynamic/off-target scoring framework to antisense
  oligonucleotide/siRNA design and/or CRISPR guide RNA scoring.

- Implement any domain-specific scoring adjustments (e.g., seed-region
  weighting for CRISPR guides, chemistry-specific thermodynamics for
  ASOs).

***5) Transcriptome-wide off-target search***

- Implement or optimize efficient transcriptome-scale search for
  candidate off-target sites.

***6) Benchmarking***

- Compare designed probes/guides against outputs from existing tools
  using on-target and off-target metrics.

- Summarize performance differences with statistical support.

## Deliverables

***Extended pipeline***

- Documented codebase extending TrueProbes to gene-regulation-aware
  design, genome-wide/multiplexed scale, and the new design context,
  with reproducible benchmark scripts.

- Pipeline runs efficiently on both a local workstation and Vanderbilt's
  ACCRE compute cluster, leveraging parallelization/GPU acceleration for
  genome-wide and multiplexed work.

***Benchmarking report***

- Comparison of designed probes/guides vs. existing tools on off-target
  and on-target metrics, with example probe/guide sets.

***Usability***

- A command-line, GUI, or web interface for submitting target sequences
  and retrieving ranked probe/guide designs.

***Figures and report***

- Off-target distribution plots and performance comparison figures.

- Short report (4–6 pages): literature review summary, methods,
  benchmarking results, discussion of applicability to RNA-FISH, RNA
  therapeutics, and/or CRISPR editing.

## Prerequisites

- Programming: Python or R; comfort with sequence data and
  bioinformatics file formats (FASTA, GTF, etc.).

- Helpful: coursework or background in molecular biology (nucleic acid
  hybridization, RNA-FISH, CRISPR/Cas systems).

- Basic thermodynamics/statistics for scoring and benchmarking.

- Familiarity with, or willingness to use, agentic AI coding assistants
  (e.g., Claude Code, GitHub Copilot) for implementation, debugging, and
  optimization.

## Milestones (6–9 weeks)

- Week 1: AI-assisted literature review (TrueProbes and relevant
  probe/guide design tools); set up environment; obtain reference
  datasets.

- Week 2: Reproduce TrueProbes RNA-FISH benchmarking results as a
  baseline.

- Week 3: Expand TrueProbes to gene-regulation-aware probe designs
  (isoforms, intron/exon, allelic detection, multiplexing).

- Week 4: Expand TrueProbes to genome-wide and multiplexed probe design
  (optimization, parallelization, GPU acceleration).

- Week 5: Design and begin implementing extension to the chosen new
  design context (ASO/siRNA or CRISPR guides).

- Week 6: Complete extension implementation; validate
  thermodynamic/off-target scoring on test sequences.

- Week 7: Optimize transcriptome-wide off-target search for performance
  at scale.

- Week 8: Run systematic benchmarking against existing tools; collect
  comparison metrics.

- Week 9: Analyze results; refine scoring/ranking as needed; finalize
  documentation and usability layer.

## Assessment criteria

- Quality and completeness of the AI-assisted literature review used to
  benchmark and motivate pipeline extensions.

- Correctness of the reproduced TrueProbes baseline and the
  gene-regulation-aware, genome-wide, and new-context extensions.

- Rigor and fairness of benchmarking methodology against existing tools.

- Demonstrated improvement (or well-characterized trade-offs) in
  off-target/on-target performance and in genome-wide/multiplexed
  scaling.

- Code quality, documentation, usability (CLI/GUI/web interface), and
  reproducibility of the pipeline.

- Clarity of biological interpretation and discussion of real-world
  applicability.

## Notes on ethics, reproducibility, and disclosures

- TrueProbes and related methods may be subject to institutional IP
  considerations; students should confirm licensing/attribution
  requirements with the lab before external distribution of code or
  results.

- Use only publicly available reference sequence and expression datasets
  unless otherwise arranged with the lab.

- Cite the source publication and follow any usage terms associated with
  the TrueProbes codebase.

## References

Hughes ARC, et al. TrueProbes: \[RNA-FISH probe design pipeline\].
eLife. 2025.

Hughes ARC. PhD thesis (Vanderbilt University).

Students will conduct and append an AI-assisted literature review on RNA
probe design, RNA-FISH, and related topics relevant to this project as
part of the final report.
