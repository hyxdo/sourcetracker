# SourceTracker

[![CI](https://github.com/hyxdo/sourcetracker/actions/workflows/ci.yml/badge.svg)](https://github.com/hyxdo/sourcetracker/actions/workflows/ci.yml)

An article can cite a source that doesn't say what the article claims, or repeat a source it never cites. A conclusion can look well supported when every citation under it traces back to one report. SourceTracker links each claim to the passage it relies on, keeps real citations separate from repetition that only looks related, and shows which conclusions lose their support when a source is removed.

Built with Python, NumPy, sentence embeddings, graph algorithms, and SQLite.

> Early development. Two small, constructed evaluations and a published SciFact known-document evaluation are available under [benchmarks](benchmarks/). Results do not establish accuracy on natural articles.

## Try it

Python 3.10 or newer.

```bash
git clone https://github.com/hyxdo/sourcetracker.git
cd sourcetracker
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
sourcetracker check examples/corpus
```

Open `sourcetracker-report.html` in your browser. The report groups citations needing review, sources outside the corpus, candidate matches, source dependencies, and possible uncited repetition. It includes document passages and needs no server or persistent database.

### Use SourceTracker in a Python project

Install the offline checker with NumPy as its only required dependency.

```bash
python -m pip install git+https://github.com/hyxdo/sourcetracker.git
```

Pass filenames and UTF-8 bytes directly from your app. The filename stem becomes the default citation ID. The index stays in memory and closes when the block ends.

```python
from sourcetracker.documents import index_documents
from sourcetracker.review import review_citations

files = [
    ("survey.md", b"Fish populations rose by 10 percent."),
    ("brief.md", b"Fish populations rose by 30 percent [@survey]."),
]
with index_documents(files) as index:
    review = review_citations(index, top_k=1)

for item in review["citations"]:
    print(item["stored_status"], item["claim"], item["target"])
```

The example flags the claim as `unmatched`. By default, the review queue returns up to 50 unmatched or external citations. Check `review["total"]` for the full count, adjust `limit` for larger queues, or pass `status="all"` to include candidate matches and self-citations. For a standalone HTML string, call `check_documents(files)` from `sourcetracker.documents`. Both helpers use the browser limits below and never follow links in your documents.

### Browser interface (optional)

```bash
pip install -e ".[app]"
sourcetracker app
```

Choose Markdown or saved HTML documents, or paste public HTTPS URLs (one per line). Click **Check citations**, then review or download the report. Only the URLs you enter are fetched; include cited sources as additional URLs or files. The app runs on localhost and builds its index in memory. It accepts up to 30 documents, 3 MB total, 2,000 parsed sentences, and at most 10 URLs per check (1.5 MB per web response). It does not execute JavaScript, sign into sites, or bypass paywalls. If a page is unavailable, save a local copy and upload it. Relative web links are resolved against the page URL; redirects and canonical URLs can still cause unresolved source links.

### Command line

To check your own documents, put Markdown or saved HTML articles and their cited sources in a folder. Link to the source URL or document ID using Markdown links or `[@id]` markers.

```bash
sourcetracker check my-articles -o report.html
```

The report must be outside the input folder so it is not indexed on subsequent runs. The default hashing embedder runs offline and compares shared words; it can miss paraphrases. For semantic matching:

```bash
pip install -e ".[embeddings]"
sourcetracker check my-articles --embedder minilm -o report.html --force
```

The first MiniLM run downloads the [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) model. Review before sharing the report because it contains document excerpts. To replace any existing report, use `--force`.

For the full terminal workflow, use `sourcetracker build examples/corpus --embedder hashing`, then `sourcetracker audit` or `sourcetracker remove harbor-survey`.

`examples/corpus` is a fictional town's reef, invented to contain one of each problem SourceTracker looks for.

## What happens when a source goes away

```text
$ sourcetracker remove harbor-survey
Without: harbor-survey

Lost all cited support (1):
  policy-brief: The northern reef needs urchin removal before its kelp canopy disappears.
    supports: 2 -> 0
    relied on policy-brief: Urchin density on the northern reef nearly tripled between 2019 and 2022.
    relied on tribune-report: Urchin density on the northern reef nearly tripled between 2019 and 2022, according to...
    which relied on harbor-survey

Weakened (1):
  policy-brief: Fewer urchins on the northern reef, whether from otters or from removal, would let the kelp canopy recover.
    supports: 2 -> 1
    relied on policy-brief: The kelp canopy above the northern reef shrank by sixty percent.
    relied on tribune-report: The kelp canopy above the northern reef shrank by sixty percent over those four years.
    which relied on harbor-survey

Claims no longer supported: 5
```

The policy brief never cites the survey. It cites a newspaper, and the newspaper cites the survey, so the dependency only shows up by following the chain. The brief's third conclusion, about otters, rests on a different study and isn't affected.

## Citations versus repetition

These are stored in separate tables, so text similarity can never be counted as support.

| Relationship | Meaning | Counts as support? |
|---|---|---|
| Matched citation | A cited passage passes similarity and numerical consistency checks | Yes (heuristic) |
| Unmatched citation | The best cited passage fails a check and needs review | No, and it gets flagged |
| Outside the corpus | The cited page isn't indexed, so it can't be checked | Assumed, and reported separately |
| Repetition | Similar text with no citation path connecting the two | Never |

Repetition is only reported when citations don't explain it. SourceTracker skips a pair if either side's citations lead to the other or both trace to a common source, if the claim already cites a source that backs it, or if the supposed original was published later.

```text
$ sourcetracker search "how much did the urchin population grow"
1. [0.631] harbor-survey: Divers counted purple urchins on forty fixed transects between 2019 and 2022. Urchin density on the northern reef rose from four to eleven animals...
     cited by   tribune-report: Urchin density on the northern reef nearly tripled between 2019 and 2022, according to a survey by the mari...
     resembles  coastal-blog: Urchin density on the northern reef rose from four to eleven animals per square meter over the survey perio... (no citation)
```

## How support is decided

A claim holds if at least one of its supports holds. A support is either a passage in a source or an earlier claim that must itself hold, which is how a chain of citations gets followed. If the matched sentence in a source has citations of its own, the claim depends on those too. If it has none, the chain stops there and that source counts as the origin.

Support spreads outward from those origins with a breadth-first search, in time linear in the size of the graph. Starting from the origins is what makes circular citation fail: two newsletters that only cite each other never receive support, however many citations they contain. `sourcetracker audit` names those loops using Tarjan's strongly connected components algorithm, and it ranks sources by how much would fall without each one.

A conclusion is a sentence opening with a phrase like "therefore" or "these findings suggest", or any sentence under a heading like "Conclusion". Its premises are the earlier cited claims in the same article that are similar enough to it.

## Commands

| Command | |
|---|---|
| `app` | Open the local browser interface |
| `check CORPUS` | Generate a standalone HTML report with one command |
| `build CORPUS` | Index a folder of Markdown and HTML articles |
| `search QUERY` | Find passages and show who cites or repeats them |
| `remove SOURCE...` | Show what depends on an article or URL, without changing the index |
| `audit` | Report unmatched citations, loops, unsupported conclusions, and the riskiest sources |
| `review` | Inspect ranked source passages for questionable citations |
| `trace ARTICLE` | Map an article's citations in both directions |
| `label-template ARTICLE...` | Create a blank label file to fill in by hand |
| `evaluate LABELS [--json]` | Score the index against labeled articles |

Markdown files can start with `id`, `title`, `url`, and `published` frontmatter. Citations are links, `[anchor](target)`, or bare markers, `[@id]` and `[@a; @b]`. A target is a URL or another article's id. HTML files are read from their `<article>` or `<main>` element when they have one.

## Reviewing citations

Use the read-only review command to inspect unmatched and external citations, including rejected candidate passages rather than only accepted matches:

```bash
sourcetracker review
sourcetracker review --article policy-brief --status all --top-k 3 --json
```

Results show the stored citation status, candidate passage text, similarity, and any numerical disagreement heuristic. A high score is not proof that a passage supports the claim. External citations are listed without candidate passages because their source is not indexed. The JSON response includes total and returned counts; use `--limit` to expand the queue.

Use `--bundle-size 3 --bundle-method hybrid` to select three evidence sentences in source order using lexical and semantic rank fusion. The `semantic` and `contiguous` alternatives are available too. This optional read-only view does not change build-time citation decisions. See the [evidence bundle benchmark](benchmarks/scifact/bundles.md).

## Measuring accuracy

`evaluate` compares the index with labels written by someone who read the articles:

| Metric | Question it answers |
|---|---|
| Citation links | Were the right claim-to-source pairs extracted? |
| Passage matches (top-1, MRR) | Was the backing passage ranked first? |
| Unsupported-citation flags | Are flagged citations really unsupported, and are any missed? |
| Uncited repetition | Is reported repetition real, and is any missed? |

```bash
sourcetracker label-template some-article another-article -o labels.json
# Fill in labels.json by hand
sourcetracker evaluate labels.json
sourcetracker evaluate labels.json --json > evaluation.json
```

The JSON report includes raw counts, metrics and disagreements. Undefined metrics are `null`; F1 is zero when there are errors but no true positives.

The template leaves out scores and suggested passages so the tool's answers can't steer the labels.

`examples/labels.json` only demonstrates the format. The sample corpus was written alongside the code, so scores on it show that the pipeline runs and say nothing about accuracy.

See the [numeric pilot](benchmarks/numeric_pilot/README.md) for a before/after evaluation of a conservative numerical disagreement check. Rebuild the index after updating to apply the check.

The [SciFact evaluation](benchmarks/scifact/README.md) measures retrieval and unsupported-citation flags on 339 cited claim/abstract pairs. A MiniLM + experimental NLI model caught 194/201 unsupported pairs but incorrectly flagged 100/138 supported pairs. NLI is not enabled in the production pipeline.

## Known limits

- **Similarity isn't entailment.** Embeddings measure whether two sentences are about the same thing. A source saying the opposite of a claim can still score as a match. The numerical check catches some same-unit discrepancies; it cannot establish entailment or reliably distinguish different quantities with similar wording.
- **Premise selection is a heuristic.** It relies on similarity alone, so a conclusion can be tied to a claim it doesn't logically use, or miss one it does.
- **The thresholds aren't validated.** The current values for `minilm` were chosen by inspecting scores on the small sample corpus. They should be tuned on labeled real articles, and all three can be set on `build`.
- **Some citation styles aren't read yet.** Numbered footnotes that link to a reference list within the same page are ignored.

## License

MIT
