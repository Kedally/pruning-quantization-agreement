# When Do Pruning and Quantization Importance Criteria Agree?

A DSC3001 research project investigating when pruning and quantization importance rankings agree, and when transferring scores between them fails.

**Read the [final report](report.md) and [supplementary appendices](appendices.md).** The root-level `report.md` is the authoritative report.

## Research question

Both pruning and quantization perturb model parameters, but they apply different displacements. This project studies three factors that determine agreement:

1. **Perturbation type:** zeroing versus symmetric round-to-nearest quantization across bit widths.
2. **Granularity:** tensor-wide versus per-output-channel quantization on identical parameter supports.
3. **Normalization:** global rankings, within-layer rankings, and function-preserving rescaling.

The report combines theoretical propositions and counterexamples with measured rank correlations, uncertainty intervals, and equal-budget allocation experiments. The results support intervention-specific scoring rather than a universally interchangeable importance metric.

## Experiments

- **Synthetic quadratics:** 4,800 settings testing perturbation geometry and curvature.
- **Small CNNs:** 20 checkpoints across MNIST and Fashion-MNIST, two architectures, and five seeds.
- **CIFAR-10 ResNet-18:** five seeds with 96 scalar coordinates and 96 coupled channels per seed. All seeds pass the >92% floating-point test-accuracy gate. The CIFAR-adapted architecture is a proxy because ImageNet was unavailable locally.
- **OPT-125M on WikiText-2:** 132 coupled MLP channels; 24 MLP matrices for sensitivity analysis and mixed-precision allocation; 72 attention and MLP matrices for reverse pruning at 30% and 50% sparsity.

## Repository contents

| Path | Contents |
|---|---|
| [report.md](report.md) | Final research report |
| [appendices.md](appendices.md) | Proofs, extended results, controls, and reproducibility details |
| [figures/](figures/) | Four report figures in PNG and PDF formats |
| [evidence/](evidence/) | Saved experimental results, statistical summaries, and validation records |
| [work/](work/) | Experiment, analysis, validation, plotting, and report-generation source code |

## Reading the evidence

Most evidence files are JSON. `evidence/cifar.json.gz` contains the compressed CIFAR results, including per-image measurements:

```python
import gzip
import json

with gzip.open("evidence/cifar.json.gz", "rt", encoding="utf-8") as handle:
    results = json.load(handle)
```

See [evidence/provenance.json](evidence/provenance.json) for the mapping of experimental inputs to packaged evidence. Definitions of confidence intervals, allocation objectives, and experimental populations are given in the report and appendices.

## Reproduction scope

This repository provides the final report, measured evidence, and source code for inspection. Full experiment reruns additionally require datasets, model checkpoints, and intermediate caches that are not bundled here. Model evaluation uses PyTorch, torchvision, transformers, and PyArrow; analysis and plotting also use NumPy, SciPy, and Matplotlib. Scripts retain the original research workflow, and some require local path configuration and original output directories.

Earlier Markdown report drafts have been removed. Report-generation scripts are retained as workflow source; scripts that read those drafts cannot be run unchanged. Use the root-level `report.md` and `appendices.md` to read the final submission, rather than regenerating them with an earlier report builder.

No license is assigned to this repository.
