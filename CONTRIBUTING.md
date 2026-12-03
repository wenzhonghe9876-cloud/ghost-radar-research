# Contributing / experiment change rules

- Keep raw data and private checkpoints out of Git.
- Every experiment must record commit SHA, manifest SHA256, checkpoint SHA256, seed, environment, exact command, and wall-clock measurements.
- Never overwrite a prior run directory; use a new run name.
- Separate observed results, hypotheses, and planned experiments in reports.
- Validation may select thresholds/checkpoints; test is run once after the protocol is frozen.
- Changes to data split, label semantics, masks, coordinate transforms, or evaluation definitions require an explicit protocol version update.
