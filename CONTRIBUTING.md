# Adding working examples

Keep notebooks focused on one question and preserve their numbered paths after publication. Put reusable model/data code in `src/multimodal_lab`, not repeated notebook cells.

Before committing:

```bash
python -m pytest
python scripts/execute_notebooks.py
```

On hosts that prohibit local kernel sockets, `--in-process` runs this repository's plain-Python notebook cells; document that mode instead of claiming a Jupyter-kernel test.

Include motivation, mathematical definitions, code, interpretation, an exercise/solution, and primary references. Use explicit statuses: explanation, mechanism check, upstream-procedure extraction, adapted experiment, or reproduced benchmark. Do not label a data-dependent experiment completed if it only executes a missing-data branch.

Reference implementations must have a source URL, immutable commit or release, license, and a map of copied/adapted procedure stages. Read the objective implementation before assuming it matches the paper's notation. Keep upstream source licenses alongside any vendored files, and distinguish copied source from original teaching code.

Never commit TCGA matrices, real sample identifiers, downloaded datasets, credentials, model checkpoints, or patient-level outputs. Shared figures and aggregates should be intentionally selected and documented, not automatically added from `outputs/`.
