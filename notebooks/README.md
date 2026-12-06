# Notebooks

For looking at things, not for producing results: notebooks explore, scripts
produce. A number in the README or on the poster comes from `scripts/`, not
from a notebook.

Read them in their numbered order (02–09). Notebook 02 is the one exception
that writes data: it produces the cleaned pairs and the split
(`data/processed/pairs_clean.parquet`, `pairs_split.parquet`), so run it once
after `make data`.

The notebooks are committed **with their outputs** (since 2026-12-05, see
`docs/decisions.md`), so tables and plots can be read on GitHub without
downloading the data. After re-running a notebook, commit it with its outputs
again; check that no local paths or error messages are left in the output cells.

Start a new notebook with:

```python
import sys; sys.path.insert(0, "../src")
import pandas as pd
from screening import config as C

df = pd.read_parquet(C.PAIRS_SPLIT)
df.head()
```
