# MBD-PIA

## Margin-Based Diagnostics and Predictive Intervention Analysis

### Research objective

MBD-PIA investigates when complementary representation
components improve, preserve, or deteriorate predictive
decisions under distribution shifts.

The framework applies to classifiers admitting an
additive logit decomposition.

### Scientific contributions

- Multiclass margin-based intervention diagnostics.
- Exact critical intervention thresholds.
- Predictive intervention decomposition.
- Net Predictive Utility (NPU).
- Intervention Yield (IY).
- Utility transferability across evaluation conditions.
- Stability-utility analysis.
- Architectural generality beyond prototype-residual models.

### Experimental testbeds

- RODA prototype-residual architectures.
- Independent Linear + MLP additive architectures.

### Evaluation benchmarks

- MaleVis
- Malimg
- Digit-Five

### Frozen vision-language encoders

- InternVL3-2B
- Qwen2.5-VL-3B

### Independent baselines

- Linear classifier
- MLP
- Nearest Class Prototype
- SoftTriple adaptation
- Mahalanobis
- KNN-OOD
- Controlled ViM

### Experimental inventory

- 148 historical RODA checkpoints.
- 12 independent additive checkpoints.
- 1,092 independent intervention conditions.
- 792 RODA corruption conditions.
- 132 independent additive corruption conditions.
- Paired class-stratified bootstrap inference.
- Multiplicity-adjusted confidence intervals.

### Repository structure

- code/: implementations and experimental scripts.
- diagnostics/: numerical and intervention diagnostics.
- reports/: experimental and statistical results.
- manifests/: experimental provenance.
- logs/: execution records.
- figures/: publication figures.
- tables/: publication tables.
- paper/: manuscript.

### Reproducibility

The repository contains the experimental code,
documented results, statistical analyses, and provenance.

Original embeddings and model checkpoints are maintained
separately and are required for full computational reproduction.

### Research status

Main experimental campaign completed on December 1, 2026.

Manuscript in preparation.

Private research repository.
