# Examples

Scripts that use the installed library (`pip install -e .` from the repository
root). None of them is imported by `lappato_mcb`; deleting this folder changes
nothing in the library. Some tests of `tests/` load the benchmark scripts by
file path (recall, reranker, gold sets), and CI runs
`benchmarks/scoring/validate_score.py`; those would fail without it.

The demos and the baseline comparison treat the repository root as the host
project, so their files go to `<repo>/checkpoints/`.

## demos/ — host pipelines with LAPPATO_MCB running alongside

| Script | Extra dependencies | What it writes |
|---|---|---|
| `demos/demo_wdbc.py` | scikit-learn, lightgbm | `wdbc_per_fold.csv`, `wdbc_calibration.csv`, `wdbc_feature_importance.csv` |
| `demos/demo_nlp.py` | scikit-learn (downloads 20 Newsgroups once) | `nlp_per_class.csv`, `nlp_confusion_top.csv`, `nlp_token_importance.csv` |
| `demos/demo_timeseries.py` | numpy | `timeseries_per_horizon.csv`, `timeseries_residual_acf.csv`, `timeseries_residual_var.csv` |
| `demos/demo_audit_model.py` | scikit-learn, pandas | the pipeline_health, tabular_generic and fairness files computed by `audit_model` from a random forest on WDBC with two planted defects; offline |

Each demo except `demo_audit_model.py` starts the background auditor before
training and stops it at the end; `demo_audit_model.py` runs detection once,
offline, after `audit_model` has written the files. The demos construct `LAPPATO_MCB` without `offline=True`, so they query
the sources each weakness of their manifest names (arXiv, OpenAlex and
Crossref, and JOSS for some weaknesses). Besides the evidence CSVs above, a
demo writes its context file (`<tag>_lappato_context.json`), the audit files
(log, cards, papers, meta-log) and appends the kept papers to
`checkpoints/corpus.jsonl`. Stopping the daemon at the end of training can
interrupt a harvest (see README, section 11, "Short runs").

## benchmarks/ — measurements reported in the documentation

| Script | Network | Measures |
|---|---|---|
| `benchmarks/scoring/validate_score.py` | no | Spearman correlation of the relevance score with the bundled human ratings; exits 1 below `--min-spearman` (CI uses 0.70). |
| `benchmarks/recall/measure_recall_synthetic.py` | no | Recall floor of the topic-matching logic on a synthetic harvest (one paper per gold topic). |
| `benchmarks/recall/measure_recall.py` | no (reads a past harvest) | Recall of a real harvest against `docs/gold_sets/<domain>_gold.json`. |
| `benchmarks/reranking/benchmark_reranker_stdlib.py` | no | Recall@5/10 with and without the trigram reranker on seeded synthetic fixtures. |
| `benchmarks/baseline/compare_targeted_vs_naive.py` | optional (`--use-corpus` = offline) | Overlap between the papers found by weakness-targeted queries and by one generic query. |
| `benchmarks/performance/measure_overheads.py` | no | Wall time of the per-host lane scheduler against a single lane (simulated latency), cost of a tracing span, offline corpus search on a synthetic corpus. |
| `benchmarks/performance/measure_online_cycle.py` | **yes** (arXiv, OpenAlex, Crossref, JOSS) | Wall time, requests, connections and transferred bytes of one online audit cycle on the evidence written by `demos/demo_timeseries.py` (run it first), current transport vs the 2.0 transport re-implemented in the script, alternated. |
| `benchmarks/retrieval/evaluate_corpus_ranking.py` | downloads BEIR SciFact once (2.8 MB) | nDCG@10, Recall@100 and latency of the offline corpus ranking (BM25 vs token overlap) on 300 judged queries; title-deduplication time on 5,183 real titles, indexed vs the 2.0 linear scan, with a check that both give the same answers. |
| `benchmarks/expansion/measure_expansion.py` | **yes** (about 200 OpenAlex credits) | One online cycle on six weaknesses of the reviewed manifests, forced active; samples the kept papers per method (keyword, semantic, citation) for judgement by hand; `summarise` gives the share on topic with a Wilson interval. The judgements of 2026-12-24 are in `docs/evaluation/`. |
| `benchmarks/semantic/compare_model2vec.py` | no (needs `pip install model2vec numpy` and a model from `lappato-mcb download-model`) | Token ids, largest embedding difference and time per text of the standard-library reader against Model2Vec on the corpus abstracts and 13 edge cases; exits 1 on a mismatch. |

The synthetic benchmarks measure the matching and ranking code on fixtures built
from the gold sets themselves. They are regression checks, not estimates of
recall on real literature.
