# Superpixel fusion

> **Status: exploratory experiment.** Region fusion is evaluated on its own and is **not** part of
> the final SLIC and Watershed pipelines compared in the thesis. Parameters were chosen by visual
> inspection of 4 images, with no reference crowns.

SLIC over-segments every crown into several superpixels. The fusion step merges adjacent
superpixels that belong to the same crown. It runs on the NDVI-masked RGB produced by
`segmentation/slic.py`, and the background (label 0) is never merged.

## Layout

```
tree_detection_cv/
├── config.py                     FUSION_METHOD, FUSION_PARAMS, AREA_PROTOCOLS, REFERENCE_PROTOCOL
├── types/fusion.py               FusionMethod, one pydantic params model per method, FusionResult
├── segmentation/
│   ├── run_fusion.py             CLI: batch run over the dataset + comparison table
│   └── fusion/
│       ├── __init__.py           merge_segments(), default_params()
│       ├── _regions.py           shared helpers (CIELAB features, running sums, adjacency)
│       ├── rag_threshold.py      RAG + colour threshold (baseline)
│       ├── constrained.py        hierarchical merge with vetoes
│       ├── boundary.py           shadow-valley merge (main method)
│       ├── maxcov.py             Yang et al. (2024), set maximum coverage
│       └── diagnostics.py        pair_table(), pass_rates()
├── evaluation/
│   ├── segments.py               per-segment table, area protocols, shape solidity, indicators
│   └── reference.py              metrics against reference crown masks
└── visualization/fusion.py       figures (return a Figure, never show/save)
notebooks/fusion_analysis.ipynb   visual analysis of one image
tests/test_fusion.py              unit tests (synthetic images)
```

## API

```python
from tree_detection_cv.segmentation.fusion import merge_segments
from tree_detection_cv.segmentation.slic import segment_slic
from tree_detection_cv.types.fusion import FusionMethod

slic = segment_slic(rgb, ndvi)
result = merge_segments(slic.masked_rgb, slic.labels, FusionMethod.BOUNDARY)
result = merge_segments(slic.masked_rgb, slic.labels, "boundary", {"valley_sigma": 6})
result.labels, result.n_output, result.n_merges, result.elapsed_s, result.info
```

`params` can be `None` (the values in `config.FUSION_PARAMS`), a params model, or a dict of
overrides. Unknown keys or invalid values raise a pydantic `ValidationError`, and passing the
params model of another method raises `TypeError`. The output always has the background at 0
and labels 1..n. Each output segment is a union of input superpixels, so the output is a
coarsening of the input.

## Methods

| Method | Criterion | Main parameters | Status |
|---|---|---|---|
| `none` | no fusion | — | baseline |
| `rag_threshold` | connected components of edges with CIELAB distance < threshold | `color_threshold` | baseline; transitive, chains across crowns |
| `constrained` | most similar pair first; vetoes on area, std increase, solidity drop | `color_threshold`, `lightness_weight`, `max_std_increase`, `max_area` | color-only |
| `boundary` | merge only if no darker strip (valley in smoothed L\*) separates the regions | `valley_threshold`, `valley_sigma`, `color_threshold` | **main** |
| `maxcov` | bottom-up virtual merging and up-bottom set-maximum-coverage selection, ε = 1…`eps_max` | `eps_max`, `max_layer_size` | literature reference |

`lightness_weight` < 1 scales L\* down before computing colour distances. This reduces the split
between the sunlit and shaded sides of one crown.

**Known limitation.** Every method decides from colour and brightness alone. Two touching crowns
with the same colour and no shadow between them cannot be separated. This is the usual case in
dense canopy (*mata densa*). Without height data (DSM or point cloud), no parameter setting
fixes it.

**MaxCov differences from the paper.** The background is excluded. Disjointness is checked
against every region already selected. Layers are capped at `max_layer_size`. The Eq. 10
preprocessing is not applied. Details are in the module docstring.

## Batch run (CLI)

```bash
python -m tree_detection_cv.segmentation.run_fusion run --method none
python -m tree_detection_cv.segmentation.run_fusion run --method boundary --panels
python -m tree_detection_cv.segmentation.run_fusion run --method boundary --tag boundary_s6 \
    --param valley_sigma=6 --param valley_threshold=0
python -m tree_detection_cv.segmentation.run_fusion run --method maxcov --scene mata_densa --limit 5
python -m tree_detection_cv.segmentation.run_fusion compare
```

Each run writes to `reports/fusion/<tag>/` (the tag defaults to the method name):

| File | Content |
|---|---|
| `<image>_labels.png` | uint16 label image, 0 = background |
| `<image>_segments.csv` | one row per segment: area, solidity, eccentricity, mean CIELAB, P1–P4 flags |
| `<image>_panel.png` | inspection figure (only with `--panels`) |
| `summary.csv` | one row per image: indicators |
| `params.json` | method, parameters and SLIC settings of the run |

`reports/fusion/summary_all.csv` collects every tag; re-running a tag replaces that tag's rows.
`compare` averages the main indicators per tag and scene into `reports/fusion/comparison.csv`.
Use a new `--tag` for each parameter variant, because reusing a tag overwrites its folder.

The same steps are available as functions, which is what the notebook uses:

```python
from tree_detection_cv.segmentation.run_fusion import (
    comparison_table, load_labels, load_records, prepare, run_fusion,
)

records = load_records(scene="mata_densa")             # manifest records (RGB)
summary, results = run_fusion(records, "boundary", {"valley_sigma": 6}, tag="boundary_s6")
comparison_table(by_scene=True)                        # same table as `compare`
```

## Evaluation

- **Indicators** (no reference needed): number of segments, median and maximum area, segments
  stopped by `max_area`, area-weighted shape solidity, % of area in irregular segments
  (solidity < 0.8), and candidates per area protocol. Shape solidity fills holes first, so a
  shadow inside a crown does not lower it. It is about 0.9 for one round crown and lower for
  merged crowns. These indicators describe the segmentation; they do not say whether a segment
  is a crown.
- **Instance masks**: `evaluate_against_masks` gives the same scores at pixel level, for when
  delineated crowns become available.

## Tests

```bash
pytest tests/test_fusion.py -q
```

The tests run on synthetic images. They check the output invariants (background at 0,
sequential labels, coarsening, independence from label numbering). They also check the
behaviour of each method: `constrained` merging a chain of similar regions in one pass, shadows
not absorbed by the background, crowns separated by a dark strip staying split with `boundary`,
the `max_area` veto, and parameter validation. Finally, they
check the metrics against hand-computed cases.
