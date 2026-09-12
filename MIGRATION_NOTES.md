# Migration notes

This repository was created locally on apeach from the original UHM baseline
and promoted to `/disk2/intern26_gp_mdj/repos/safe-uhm`.
It contains no datasets, checkpoints, W&B runs, caches, or generated results.
The canonical UHM and Stage-Wise-CMORL working trees were not modified.

The authoritative experiment implementation remains the frozen source at
`repro/dsrl_safeuhm_overnight_0905/uhm_snapshot`. This review repository keeps
the active UHM-native mathematics and removes historical experimental
branches; see `DIFF_FROM_UHM.md` for the compatibility boundary.

Use the manifests in `/disk2/intern26_gp_mdj/migration/` before copying to a
new server. The conda directories are reinstallable and should not be copied
as the primary reproduction mechanism.

No togepi connection, server copy, GitHub push, or upload is part of this
repository preparation.
