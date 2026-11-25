# Submitted manuscript figures

These PDFs are byte-for-byte copies of the figures in the final submitted
Overleaf export. They are tracked in Git because they are small enough to view
directly and are part of the paper record.

All seven figures have drawing code in the parent `paper/` folder. The method
illustrations use `overview.py`, `architecture.py`, and `passage.py`. The small
trajectory panels used by the overview are included in `paper/assets/`.

The other PDFs show paper results. Their underlying measurements can be
regenerated with the fixed checkpoints, generated samples, compact recorded
references, and frozen metric spaces from the 4TU paper-artifacts archive:

- `occupancy.py` draws the unconditional occupancy comparison.
- `holding.py` draws the Zurich holding sweep using the evaluated probabilities.
- `runway.py` draws the Amsterdam runway-passage sweep.
- `motion.py` draws the combined Zurich/Amsterdam motion distributions.

Use `uv run bash run.sh local reproduce` after installing the paper-artifacts
archive. That command rebuilds the reported analyses, tables, stage result
figures, all seven manuscript figures, and the revision figure described below. The latter go to
`runs/NAME/paper_figures/` with the filenames expected by the manuscript.
Their layout, colours, and sample selection follow the original drawing code.
PDF metadata and rendering can vary across library versions, so file hashes
need not match the submitted snapshots kept in this folder.

Local verification on 13 October 2026 rendered each regenerated PDF and its
submitted counterpart at a maximum dimension of 1400 pixels. All seven pairs
had identical dimensions and pixel content. The complete reproduction command
and the figure path for an existing new-run smoke experiment both passed.

`uv run bash run.sh local reproduce --run RUN_NAME` draws the results from
that new run with its own clean evaluator threshold. The method illustrations
keep the fixed examples; they describe the method rather than a new result.

The original combined motion script measures validation after the float32
scale/unscale round trip and test directly from the prepared array. That
convention is retained here, alongside the original 1 Hz processing, shading,
axis windows, and full-population KDE normalisation.

## Figure added in revision

`altitude.py` draws `unconditional_altitude_paper`, the altitude distributions
and vertical profiles of unconditional traffic at EHAM and LSZH. It uses only
the fixed paper samples and the compact references in the paper-artifacts
archive, so it needs no new data, training or sampling.

The right-hand panels are the histograms behind the altitude rows of the
unconditional table. They use every stored altitude sample of the generated,
validation and test populations, on the frozen training-derived 80-bin ruler.
`scripts/make_paper_figures.py` recomputes their JS/TV distances and refuses
to draw the figure unless they match the evaluation report. The left-hand
panels align each flight on its final stored point. They show the median and
the 10--90% range of altitude against time remaining, drawn while each
population keeps at least 10% of its flights. The companion
`unconditional_altitude_paper.json` records these settings and the distances.

This figure is not part of the submitted Overleaf export, so no snapshot of it
is kept in this folder yet.
