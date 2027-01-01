# Working on contilab

Rules that hold for any change to this repository. The current state of the work is in [HANDOFF.md](HANDOFF.md);
the release process is in [RELEASING.md](RELEASING.md).

## Git and pull requests

- Commit as `JonPark0 <yeochoony@gmail.com>` (`git config user.name JonPark0`,
  `git config user.email yeochoony@gmail.com`). Check it in every new environment: a fresh container may come with a
  different identity.
- No co-author trailers, generated-by footers or session links in commits, PR descriptions or files, and no mention of
  the assistant or tool that wrote the change. (`.github/workflows/pr-footer.yml` strips such footers from PR
  descriptions, but do not rely on it.)
- Never push to `main`. Work on a branch (`feat/…`, `fix/…`, `exp/…`, `docs/…`, `release/X.Y.Z`, `chore/…`), push it
  and open a pull request; the maintainer reviews and merges. Tags (`vX.Y.Z`) are pushed or released by the
  maintainer.
- If `gh` GraphQL commands are blocked, open pull requests with the REST API:
  `gh api -X POST repos/JonPark0/contilab/pulls --input pr.json` (`title`, `head`, `base`, `body`).
- Commit messages: a short imperative subject, then what changed and why, with the numbers that back it.

## Environment

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'     # torch comes from PyPI
# CI also tests Python 3.11:
uv venv -p python3.11 .venv311 && VIRTUAL_ENV=.venv311 uv pip install -e '.[dev]'
```

- `download.pytorch.org` may be unreachable behind a proxy; the PyPI wheel works on CPU.
- Datasets download on first use into `~/.cache/contilab` (`CONTILAB_CACHE` overrides it): MNIST from
  storage.googleapis.com, CIFAR from s3.amazonaws.com, text5 and language models from huggingface.co.

## Checks before a pull request

Run what CI runs (`.github/workflows/tests.yml`, `docs.yml`), locally when GitHub Actions is not available:

| CI job | Local command |
|---|---|
| tests, Python 3.11 and 3.13 | `CONTILAB_SMOKE_BUDGET_S=300 .venv/bin/pytest tests -q` (and with `.venv311`) |
| docs: generated files | `python3 scripts/sync_docs.py --check` (rewrite with `python3 scripts/sync_docs.py`) |
| docs: site build | `python3 scripts/check_site.py` (Ruby + Bundler; builds with the GitHub Pages gem, checks links and JSON-LD) |
| release | `.venv/bin/python -m build` and `python3 scripts/release_notes.py X.Y.Z` |
| Hugging Face dataset | `python3 scripts/hf_dataset.py --out /tmp/hf` (builds the card; uploading needs `HF_TOKEN`) |

- `tests.yml` ignores changes under `docs/` and to `*.md`, so CI does not run the tests for a change to the results
  CSVs or the Results page. Run `pytest tests/test_results_tables.py` for those: it checks that the page's tables
  match the CSVs.
- `CONTILAB_SMOKE_BUDGET_S` loosens the 60 s budget of the smoke test on a loaded or shared machine.
- Network tests are skipped unless `--run-network` is given.

## Code and configuration

- Every fix comes with a test that fails without it; run it before and after the fix.
- Run ids hash the full resolved configuration (`contilab/runner/config.py`). Changing a default changes the ids of
  every run that uses it, and `contilab run` then re-runs them. To keep published run ids, pin the old value in the
  experiment config (as `cpu_tuned.yaml` does) or add runs with a matrix override, e.g.
  `contilab run configs/experiments/cpu_main.yaml "matrix.method.name=[gem]"`.
- `engine.compile` takes `auto`, `on` or `off` (unquoted `off` is accepted since 0.4.1).
- New strategies register with `@register_strategy` and join `METHOD_ORDER` (`contilab/report/tables.py`), the
  display names in `scripts/sync_docs.py`, `scripts/hf_dataset.py`, `scripts/results_tables.py` and
  `scripts/paired_tests.py`, and the smoke matrix `configs/experiments/smoke_all.yaml` (update the run count in
  `tests/test_smoke_e2e.py` and `tests/runner/test_config.py`).

## Experiments and results

- Long runs: start them detached (`setsid nohup … &`) and log to a file; `contilab run` resumes from checkpoints and
  skips finished runs, so after a restart run the same command again. Text runs use all cores one at a time; vision
  runs use 2 workers × 2 threads (set in the experiment configs).
- `runs/` is not kept in the repository. Published per-run results are the CSVs in `docs/assets/results/data/` (one
  per experiment config) and the Hugging Face dataset `jonpark0/contilab-cpu-study`, republished by
  `hf-dataset.yml` when the CSVs change on `main`.
- When runs are added to a published experiment, copy its `results.csv` over the data file and check with
  `git diff --numstat` that existing rows are unchanged (only additions). Do not rewrite the CSV with pandas.
- The Results page (`docs/wiki/Results.md`) is written by hand around generated tables:
  - `python scripts/results_tables.py docs/assets/results/data/cpu_main.csv` — overview, per-benchmark tables, ranks
  - `python scripts/paired_tests.py docs/assets/results/data/cpu_main.csv [preset,a,b …]` — paired Wilcoxon rows
  - `python scripts/results_figures.py runs/cpu_main docs/assets/results` — CD diagram and Split MNIST figures
    (needs the run directories)
  - `python3 scripts/sync_docs.py` — home-page chart and changelog page

  Check every number in the prose against the CSVs. Update the README results table, the home pages
  (`docs/index.md`, `docs/ko/index.md`), `docs/llms.txt`, the FAQ and `CHANGELOG.md` when the headline results change.
- `docs/wiki/` is the wiki's source; `wiki-sync.yml` copies it to the GitHub wiki when it changes on `main`. Do not edit
  the GitHub wiki directly.

## Writing

- Docs, PR descriptions and changelog entries: plain, factual English with the numbers behind each claim; Korean
  sections stay in Korean (README, `docs/ko/index.md`).
- Every user-visible change gets a line under `## Unreleased` in `CHANGELOG.md`.
