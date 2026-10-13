# Submitted manuscript figures

These PDFs are byte-for-byte copies of the figures in the final submitted
Overleaf export. They are tracked in Git because they are small enough to view
directly and are part of the paper record.

The following figures are static method illustrations: `methodology_overview`,
`tcn_unet_architecture`, and `runway-passage-diagram`.

The other PDFs show paper results. Their underlying measurements can be
regenerated with the fixed checkpoints, generated samples, compact recorded
references, and frozen metric spaces from the 4TU paper-artifacts archive:

- Stage 1 creates the unconditional occupancy comparison and motion outputs.
- Stage 2 creates the Zurich holding sweep and its motion outputs.
- Stage 3 creates the Amsterdam runway-passage sweep and its motion outputs.

Use `uv run bash run.sh local reproduce` after installing the paper-artifacts
archive. That command rebuilds the reported analyses, tables, and stage result
figures. It does not promise a byte-identical PDF rendering: plotting-library
versions and final manuscript assembly can change labels, spacing, or how the
separate stage figures are combined. The PDFs in this folder remain the exact
submitted presentation snapshots.
