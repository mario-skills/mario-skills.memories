# Output data

- `made_up/`: a small memory of made-up episodes, written by `run-made-up` to exercise the
  library. Not tracked, and never a result. It has the layout described in
  `episodic/memory.py`.
- `PROVENANCE.json`: the commit, environment and checksums of the last `invoke run`.

The memories of the real agent are not here. They are written by `mario-skills.experiments`
in the dataset of an experiment, and are never public: their frames come from restricted data.
