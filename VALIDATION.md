# Validation

## 2026-11-26 · Course infrastructure and Week 1

- **MkDocs:** Strict build passed in the existing Python 3.11 Conda environment. Inspected 35 generated HTML pages and checked 1,708 internal links and fragments. Verified search indexing, math and diagram markup, map hooks, and the original 25 PDF assets. JavaScript syntax checks passed for the maps and MathJax setup.
- **Notebooks:** All four passed schema validation and code execution in fresh Python processes. The Week 1 notebook also ran in a fresh in-process Jupyter kernel, and its two plots rendered with a headless backend. Both standalone lesson code samples ran.
- **Unit tests:** `python -m pytest -q -p no:cacheprovider` passed (one test).
- **Downloads:** All four downloads match their source bytes. A temporary fixture confirmed the sync script rejects missing copies in check mode and creates the expected copy in sync mode.
- **Browser and hosting:** The in-app browser was unavailable. The checks above cover generated HTML and assets. Interactive rendering and live Pages deployment remain unverified. The build-only pull-request workflow has yet to run on GitHub.

## 2026-11-27 · Foundations reading guide and Week 2

- **MkDocs:** Strict local build passed. Checked 39 rendered HTML pages and 2,080 internal links and fragments, the reading guide’s search entry, math markup, and the rendered notebook download.
- **Notebooks:** All five notebook schemas and download copies matched their sources. The Week 2 notebook ran in a fresh in-process Jupyter kernel, and its two-panel figure rendered with a headless backend. Both standalone lesson code samples and the independent assessment reference cases passed.
- **Experiment:** NumPy manual gradients matched centered differences with maximum absolute error approximately `9.27e-12`. The [experiment record](docs/experiments/week-02.md) gives measured training and validation results.
- **Optional library comparison:** The CPU PyTorch path was skipped because the existing environment lacks PyTorch. The fallback ran successfully.
- **Unit tests:** `python -m pytest -q -p no:cacheprovider` passed (one test).

## 2026-12-12 · Week 1 study handouts and repository housekeeping

- **MkDocs:** Strict local build passed. Both new Week 1 handout PDFs appear in the built `downloads/` folder and are linked from the Week 1 reading section.
- **Unit tests:** `python -m pytest -q -p no:cacheprovider` passed (one test).
- **Downloads:** `scripts/sync_notebook_downloads.py --check` passed.
- **Solutions:** Handout solutions remain in `instructions/handouts/` and are not published to the site.

## 2026-12-12 · Week 3 tokenization and text representations

- **MkDocs:** Strict local build passed. All internal links and fragments on the Week 3 lesson, experiment, and assessment pages resolved, as did those on the syllabus, lab index, reading guide, and Week 2 lesson. Escaped dollar amounts render as text, not math.
- **Notebook:** The Week 3 notebook ran top to bottom in a fresh Jupyter kernel via `nbconvert --execute`. Both figures rendered. The optional `tiktoken` cell took its fallback path because `tiktoken` is not installed. The download copy matches its source (`--check` passed).
- **Experiment:** Deterministic run with Python 3.11.18, NumPy 2.4.6, and Matplotlib 3.11.2. The [experiment record](docs/experiments/week-03.md) gives the measured values. Every held-out sentence round-tripped at every merge count.
- **Unit tests:** `python -m pytest -q -p no:cacheprovider` passed (14 tests, including 13 new tokenization tests).
- **Answer key:** The M1–M3 hand calculations and the C1–C2 reference values were reproduced with `src/ai_research/tokenization.py`.

## 2026-12-18 · Week 4 attention from first principles

- **MkDocs:** Strict local build passed. All internal links and fragments resolved on the Week 4 lesson, experiment, assessment, and lab-notes pages, and on the syllabus, lab index, reading guide, home page, and Week 3 lesson.
- **Notebook:** The rebuilt Week 4 notebook ran top to bottom in a fresh Jupyter kernel via `nbconvert --execute`, and its three-panel figure rendered. The optional PyTorch cell took its fallback path because PyTorch is not installed. Both download copies, `week-04_attention_from_scratch.ipynb` and the legacy `02_attention_from_scratch.ipynb`, match the source.
- **Experiment:** Deterministic run with Python 3.11.18, NumPy 2.4.6, and Matplotlib 3.11.2. The [experiment record](docs/experiments/week-04.md) gives the measured values.
- **Unit tests:** `python -m pytest -q -p no:cacheprovider` passed (23 tests, including 9 new attention tests). The original `test_attention.py` still passes against the rewritten module.
- **Answer key:** The M1–M3 calculations and the C1 padding acceptance check were reproduced with `src/ai_research/attention.py`.
