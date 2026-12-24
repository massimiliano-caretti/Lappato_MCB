# Changelog

All notable changes to LAPPATO_MCB are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.4.0] — 2026-12-24

Finding papers that share no words with the queries. After the keyword
search, every online cycle expands each weakness detected from evidence
with one OpenAlex semantic query and with citation chasing from seed papers
(curated method references, else the best keyword hits). Credits charged by
the services are counted and reported. Small static embedding models can be
downloaded on request and read with the standard library, to gate, rerank
or search the corpus by meaning; nothing uses them by default. The
expansion was measured online and judged by the author before its defaults
were set (README, section 9). Behaviour changes to know before upgrading are
listed under "Upgrading".

### Added

- **Expansion pass** (`engine/expansion.py`, `[expansion]`). For each
  detected or composite weakness (`weaknesses = "all"` adds the reminders):
  one request to the new source `OpenAlexSemantic` (OpenAlex
  `search.semantic`) with the weakness title, its `why_it_matters` and, as
  "Topics:", its keyword queries; and requests to the new source
  `OpenAlexCitations` for the works that cite each seed (`forward`), that it
  cites (`backward`) and that OpenAlex lists as related. Seeds: the curated
  method references with a DOI or arXiv id, up to `max_seeds` = 3; a
  weakness without one uses the `seeds_from_papers` = 2 best keyword papers
  (`papers_as_seeds = "without_references"`, or `"always"`). The seeds are
  stored in the card and reused, and under `repeat = "once"` a request
  answered without error is not sent again under the run tag. Expansion hits
  are compared with every query of the weakness and go through the same
  retraction screening, deduplication, gate and score as keyword hits.
- **Provenance of every paper**: `found_by` (`keyword`, `semantic`,
  `citation`) on paper rows and top papers; citation papers add `relation`
  and `seed`, semantic ones `source_score`. Cards gain an `expansion` block
  (requests, answered, failed, skipped, seeds, completed requests, papers
  kept per `found_by`, `semantic_papers`) and a `relevance_gate` block. The
  log and the GUI list semantic papers below the top papers under "Found by
  meaning", because the local score counts shared words.
- **Operation `find_related_literature`** (CLI, MCP tool, GUI tab "Related
  papers"): citation chasing from one seed given as DOI, arXiv id or
  OpenAlex id, optionally ranked and gated by a query; offline it returns the
  works earlier audits recorded for the same seed and direction.
- **Credits.** The HTTP client reads `x-ratelimit-*` headers and counts the
  credits charged per host (cached answers cost nothing). Operation
  `source_usage`; meta-log columns `n_expansion_requests`,
  `n_expansion_kept`, `n_credits_used`, `credits_remaining`;
  `stats.credits_used` in `search_literature`; a warning in the log when less
  than a tenth of a day's credits is left; a GUI panel. One OpenAlex API key
  serves the three OpenAlex sources.
- **Optional embedding models** (`lappato_mcb/semantic/`, `[semantic]`):
  potion-base-8M, potion-retrieval-32M and potion-base-2M (MinishLab, MIT),
  1.9 to 32.3 million parameters. Operations `list_models`,
  `download_model`, `verify_model`, `remove_model` and
  `semantic_similarity`, also in the GUI. Downloads come from huggingface.co
  at a pinned revision, only when asked; every file is checked against its
  SHA-256 and size before any is moved into place, so a failed download
  changes nothing. The WordPiece tokenizer and the mean pooling are
  re-implemented with the standard library: on 145 texts the token ids equal
  Model2Vec 0.13.0's and the embeddings differ by at most 6.1e-7
  (`examples/benchmarks/semantic/compare_model2vec.py`).
- **Uses of a model**, each only where configured: `[screening] gate =
  "semantic"` or `"both"` (cosine similarity with the weakness's queries at
  least `[semantic] min_similarity` = 0.35); `[semantic] rerank = true`
  (embedding reranker, reciprocal rank fusion with the local score);
  `[corpus] ranking = "hybrid"` (BM25 and similarity fused by reciprocal rank
  fusion); `rank="semantic"` or `"hybrid"` and `gate=...` in
  `search_literature`; `reranker="semantic"` in `score_papers`. Cards record
  the model name, revision and SHA-256.
- **Per-source settings** `min_query_coverage` (lexical floor; -1 uses
  `[screening]`; `OpenAlexSemantic` has 0) and `replay` (`search` ranks the
  corpus rows of the source offline; `exact`, used by the two expansion
  sources, returns the rows that source returned for the same request).
- `examples/benchmarks/expansion/measure_expansion.py` and every judgement
  of the measurement in `docs/evaluation/expansion_2026-12-24.json`.
- The catalogue has 26 operations.

### Changed

- The semantic query includes the keyword queries as topics: without them,
  26 of 48 top-5 hits were on topic on 10 weaknesses; with them, 48 of 50
  (on 4 held-out weaknesses 14 of 20 vs 19 of 20).
- Ties in reciprocal rank fusion share the best rank instead of being
  broken by input order.
- GUI: integers are formatted with English digit grouping, as the decimals
  already were (with an Italian browser, 33155 was shown as "33.155" next to
  decimals such as "0.25"); a long corpus path wraps inside its panel; the
  overview describes the expansion step.

### Found and fixed before release

- Citation seeds taken from keyword papers were lost from the second cycle
  on, because those papers were no longer kept (already seen); they are now
  stored in the card.
- A forced download that failed deleted the model already installed.

### Upgrading

- Online cycles send more requests: on six weaknesses, 30 more, costing 84
  of the cycle's 204 OpenAlex credits. `[expansion] enabled = false`
  restores the requests of 2.3.0.
- The new sources `OpenAlexSemantic` and `OpenAlexCitations` are enabled
  (not general), so the meta-log gains their `n_<source>_hits_raw` and
  `n_<source>_errors` columns besides the four new ones; an existing meta-log
  is widened on the next append.
- `search_literature` stats gain `credits_used` and `gate` (and `model` when
  a model is used). It refuses `OpenAlexCitations` as a source, whose
  queries are seeds: use `find_related_literature`.
- New configuration keys (`[expansion]`, `[semantic]`, `[screening] gate`,
  `[sources.<name>] min_query_coverage` and `replay`). Configurations of
  2.3.0 stay valid. `gate = "semantic"` or `"both"`, and `ranking =
  "hybrid"` with no model installed, behave as documented: the gate raises
  `configuration_error`, the hybrid ranking falls back to BM25.

## [2.3.0] — 2026-12-24

Depth over breadth: three manifests (pipeline_health, tabular_generic,
fairness) are labelled `reviewed` after control cases for each of their 28
detectors that read a CSV, which changed the rule of 7 of them and the
threshold of 2 more; the other 32 are labelled `experimental`. The
literature kept is filtered by query coverage, measured weaknesses are
served before structural reminders, every paper row records why it was
searched, and the reviewed weaknesses list curated method references with
checked identifiers. Evidence capture from in-memory results
(`capture_evidence`, `audit_model`) and threshold provenance are part of
this release. Behaviour changes to know before upgrading are listed under
"Upgrading".

### Added

- **Evidence capture** (`lappato_mcb.capture`). `capture_evidence(checkpoints,
  y_true=..., y_score=..., split=..., X=..., groups=..., ...)` computes and
  writes the evidence files of pipeline_health, tabular_generic and fairness
  (21 files, 28 detectors) from labels, probabilities, splits, item ids,
  groups, cluster ids, features, cross-validation and search results,
  importances, training history and annotations. Lists, NumPy arrays,
  pandas objects and scikit-learn estimators are read by duck typing;
  nothing outside the standard library is imported. Every file is written
  atomically and validated against its schema; `CaptureReport.skipped` says,
  for every file not written, what is missing. Metrics are computed in pure
  Python and compared with scikit-learn and SciPy in the tests (ROC AUC,
  accuracy, balanced accuracy, F1, recall, Brier score, two-sample KS).
- **`audit_model(estimator, X_train, y_train, X_test, y_test, ...)`**
  (`[sklearn]` extra): probabilities on every split, 3 repetitions of
  stratified 5-fold cross-validation on the training split, permutation
  importance for models without `feature_importances_` or `coef_`, then
  `capture_evidence` and detection on every domain that received a file.
  An unfitted estimator is cloned and fitted; the caller's object is not
  modified.
- **Operation `capture_evidence_files`** (CLI `capture-evidence-files`, MCP
  tool, GUI form): the same capture from a predictions CSV and an optional
  features CSV. The catalogue now has 19 operations.
- `examples/demos/demo_audit_model.py`: a random forest on WDBC with 15 test
  rows copied into train and a constant feature; the copied rows are found,
  the constant feature (1 of 31) stays below `dead_feature_share_warning`.
- CI job running the capture tests with scikit-learn and SciPy.
- Evidence files are written through a temporary file created with the
  process umask, so they get the same permissions as any other file the
  pipeline writes (the first commit of the capture used `tempfile.mkstemp`,
  which creates files readable only by their owner; never released).
- **Maturity of each manifest.** `manifests.REVIEWED` = pipeline_health,
  tabular_generic, fairness; `manifests.maturity(domain)` gives `reviewed`
  or `experimental`. Every entry, card (`maturity`), `list_manifests` and
  `describe_manifest` row carries it; the log marks a detection of an
  experimental manifest "verify by hand"; the GUI shows a badge.
- **Control cases** (`tests/unit/manifests/test_controls.py`): 69 cases for
  the 28 detectors of the reviewed manifests that read a CSV, each a file,
  the outcome it must give (`detected`, `passed`, `insufficient`) and why.
  Negative cases include the inputs that fired by mistake before 2.2.0 and
  2.3.0. A test fails when a detector of a reviewed manifest lacks a
  positive or a negative case.
- **Curated method references** (`manifests/method_references.py`): 26
  publications on the 30 weaknesses of the reviewed manifests, in the entry
  field `method_references`, on cards, in the log (under their own heading,
  apart from harvested papers), in `describe_manifest` and in the GUI. Each
  DOI was resolved through Crossref and each arXiv id through arXiv on
  2026-12-24, and the title, year and the authors listed before "et al."
  compared; `supports` says in one line what the work is about, not that it
  justifies a threshold.
- **Relevance gate.** `retrieval.query_coverage(query, hit)`: share of the
  query's informative tokens found in title or abstract. Audits drop hits
  below `[screening] min_query_coverage` (0.25; 0 disables) before
  deduplication, so an off-query hit does not use up the paper for another
  weakness; they are counted in the new meta-log column
  `n_off_query_blocked`. `search_literature` applies the same gate (argument
  `min_query_coverage`, `stats.n_off_query_removed`); `search_web` does not.
  On the three stored demo harvests the cut-off removed 20 of 132 papers,
  most of them off-topic on inspection, and no gold topic.
- **Reminder search policy** `[engine] reminder_search`: `once` (default)
  searches a structural reminder until one complete search for it under the
  run tag returns a hit, `always` every cycle, `never` not at all. A reminder
  left unsearched still gets a card (`searched: false`,
  `literature_from_cycle`, the papers of that cycle) that is not written to
  the card history.
- Paper rows carry `origin` (`detected`, `composite`, `reminder`) and
  `query_coverage`; cards carry `status`, `composite`, `maturity`,
  `searched` and `method_references`.
- `capture`: `n_positive` in `fairness_equal_opportunity.csv`;
  `search_held_out_score` writes `held_out_score` on the selected trial of
  `pipeline_hyperparameter_search.csv`, and `audit_model` computes it for a
  fitted search (`search.score(X_test, y_test)`, single-metric searches).
- **Provenance of every threshold.** `ThresholdTable` takes a
  `THRESHOLD_SOURCES` mapping; each default is a `citation`, `convention`,
  `definition` (threshold 0: any occurrence), `demo`, `setting` or
  `unsourced` (`foundation.thresholds.SOURCE_KINDS`). Besides the 9
  citations already in manifest comments (transcribed as written, not
  checked against the cited texts), sources were added for the first-stage
  F < 10 (Staiger and Stock 1997), the standardized mean difference 0.1
  (Austin 2009), the CFL condition and `min_minority_n` (see Changed for the
  final counts). `foundation.thresholds.record_reads()` records the
  thresholds read inside a block; `Detection.thresholds` (and the card field
  `thresholds`) lists, for each detector, the thresholds it compared with,
  their value, default, whether they were overridden, and their provenance.
  The cycle log prints them under each detected weakness, unsourced values
  marked "no stated source"; the GUI shows them in the detection tables and
  on the cards; `get_thresholds` returns `kind`, `source` and counts per
  kind.

### Changed

- Weaknesses detected from evidence (composite rules included) are planned
  and searched before structural reminders; cards keep manifest order.
- `pipeline_health` detectors whose control cases showed a wrong rule:
  - `prediction_confidence_collapsed` fired when 90 % of the predictions
    were in the outermost bins (what a confident, accurate model produces)
    and when the histogram was nearly uniform (not hedging). It now fires
    when one bin, or the band 0.5 ± 0.1, holds 90 % of the predictions of
    p(positive). `capture` no longer writes the histogram for multiclass
    models: a top-label histogram cannot tell confident from collapsed.
  - `hyperparameter_overfit_to_validation` compared the best trial with the
    mean of all trials, which is large whenever hyper-parameters matter. It
    now compares the selected trial's validation score with its
    `held_out_score`, and is `insufficient` without one.
  - `decision_threshold_suboptimal` fired on any gain in Youden's J, one
    item included. The gain must now also pass Fisher's exact test on the
    items whose decision changes between the two thresholds
    (`decision_threshold_p_warning` = 0.05).
  - `external_test_calibration_drop` is `insufficient` (was `passed`) when
    the internal and external rows share no metric.
  - `cross_cycle_drift` is `insufficient` (was `passed`) below 5 cycles.
  - `min_minority_n` (used by `small_minority_class` and
    `underpowered_cohort`) is 100 instead of 1000, with its source: at
    least 100 events to validate a prognostic model (Collins, Ogundimu and
    Altman 2016, Statistics in Medicine, doi:10.1002/sim.6787, checked
    against the abstract). 1000 had no source and fired on most academic
    datasets (WDBC: 212 minority cases).
- `fairness`: `subgroup_performance_gap` (accuracy) and
  `equal_opportunity_gap` also require a test of homogeneity over all
  groups when the file gives `n` or `n_positive` (`subgroup_p_warning` =
  0.05): Fisher's exact test for two groups, where expected counts are often
  small (few false negatives), the chi-square test for more. With 30
  positives per group a TPR gap of 0.13 has p = 0.36. AUC and F1 gaps, and
  files without counts, are judged as before.
- `foundation.stats.chi2_p_value` calls SciPy with `correction=False`: SciPy
  applied the Yates correction to 2x2 tables, the pure-Python fallback did
  not, so the p-value depended on whether SciPy was installed.
- Threshold provenance: 173 thresholds, 13 citations, 10 conventions, 10
  definitions, 1 demo, 1 setting, 138 unsourced.

### Upgrading

- Renamed thresholds (a configured override with an old name is refused as
  unknown): `prediction_extreme_share_warning` and
  `prediction_uniform_kl_warning` → `prediction_collapse_share_warning` and
  `prediction_central_band_halfwidth`; `hp_top_vs_mean_gap_warning` →
  `hp_validation_held_out_gap_warning`.
- Summary keys: `prediction_confidence_collapsed` reports
  `largest_bin_share`, `central_band_share`, `outer_bins_share` (was
  `extreme_mass`, `uniformity_kl`); `hyperparameter_overfit_to_validation`
  reports `validation_minus_held_out` and keeps `top_minus_mean_score` as a
  description.
- Fewer papers are kept: hits below the coverage gate are dropped. Set
  `[screening] min_query_coverage = 0` and `[engine] reminder_search =
  "always"` for the 2.2.0 behaviour (the detected-first order stays).

## [2.2.0] — 2026-12-24

Correctness release: items 1–13 of the work list in `docs/TODO.md`, drawn
from the competitive analysis of 2026-12-24. Each fix comes with a
regression test on the observed case. The public API only gains names and
fields; the behaviour changes to know before upgrading are listed under
"Upgrading".

### Upgrading

- `cross_cycle_drift` reads `pipeline_metric_history.csv` (one row per
  cycle with the headline metric), no longer the meta-log.
- `underpowered_cohort` needs a `split` column in `pipeline_class_counts.csv`;
  without it its status is `insufficient`.
- Evidence files are validated before detection; a file that fails its
  schema gives `invalid_input` for its detectors instead of a reading.
- `probability_calibration` (tabular_generic) and
  `subgroup_calibration_gap` (fairness) judge ECE only: a tabular file with a
  Brier score and no ECE gives `insufficient`, a fairness file without `ece`
  fails its schema (`invalid_input`).
- The cycle log heading reads `detected: … · reminders: n`, and
  `[thresholds.<domain>]` values apply only to the audit that carries them.

### Fixed

- **Configured thresholds leaked into later audits.** `manifests.get()` wrote
  `[thresholds.<domain>]` values into the module table and never removed them,
  so an audit without the table still used the previous values (ECE 0.08 with
  `ece_warning` 0.05 → 0.10 → 0.05 gave active, inactive, inactive), and
  concurrent audits in one process shared them. Threshold tables are now
  `foundation.thresholds.ThresholdTable` objects. Configured values apply only
  inside the detection call that receives them, through a context variable.
  `override_thresholds()` still sets process-wide values; the new
  `THRESHOLDS.reset()` removes them. `manifests.thresholds(domain, settings)` and
  the `get_thresholds` operation report the values an audit with those settings
  uses.
- **Evidence files are validated before detection.** A file that fails its
  schema is no longer read by any detector: the weakness stays inactive,
  `Detection.input_problems` says why, and the cycle log names the file. With
  a two-column numeric CSV in place of every evidence file, 0 of the 155
  evidence-gated detectors fire (6 did with two rows, 7 with one row). The
  validator now reads every row instead of five, rejects text in number
  columns, infinite values and values outside a column's range, and treats
  `nan`/`NA`/`null` as missing (the `_common.f` helper skips `nan` too). The
  16 file specs that required nothing now declare `required_any` groups
  (for example `brier` or `ece`); proportions (accuracy, AUC, F1, ECE, shares,
  rates, p-values) are bounded to [0, 1], counts and errors to ≥ 0; the
  neuroscience artifact flags are `boolean`. The `validate_evidence` result
  adds `ok`, `rows` and `invalid_values` per file; `type_warnings` is kept as
  the same list. `detection` may now import `validation`.
- **`traffic_drift` (cybersecurity) could not fire on a file matching its
  schema.** The schema required a `threshold` column; the detector reads
  `alert_rate`/`event_rate`. The schema now declares what the detector reads.
- **`parallel_trends_violation` (econometrics) measured the post-treatment
  rows.** The condition was inverted, so a treatment effect read as a
  violation of parallel pre-trends. It now measures the pre-period rows.
- A static test checks that every column a detector reads is declared in the
  schema of its file; it found the two defects above.
- **Class counts with a `split` column (pipeline_health).** Every row was read
  as a separate class: train 900/900 with test 100/100 gave an imbalance ratio
  of 9, a minority class of 100 and "900 more samples needed". Counts are now
  summed per class (ratio 1, minority 1000); the summary adds the ratio within
  each split.
- **Statistics mixed metrics.** The shared helpers took, row by row, the
  first available of the names they were given, so a file with `auc` on some
  rows and `f1` on others gave one spread over both (fairness, geospatial,
  medical imaging, speech, clustering, vision and others). `values()` and the
  aggregates now read one column: the first name present in the file
  (`column_used()`).
- **External drop compared different metrics (pipeline_health).** Internal
  AUC 0.93 against external accuracy 0.68 read as a drop of 0.25. The drop
  now uses the first metric both sides report; without one the summary says
  `comparable: false` and the detector does not fire.
- **Aliases the detectors ignored.** `timeseries_per_horizon.csv` accepted
  `rmse` but the detector read only `mape`, so an RMSE file never fired; it
  now reads `mape`, else `rmse`, and skips `nan`. `nlp_confusion_top.csv` used
  the first row's share instead of the largest. A test now requires every
  declared alias of a read column, and every required numeric column, to be
  read by a detector.
- **Train/test overlap (pipeline_health)** is the share of test ids that are
  also in train; it was divided by every id listed, so it fell as train ids
  were added. The summary reports the counts and both shares.
- **Brier score read as calibration.** `probability_calibration`
  (tabular_generic) fired on Brier > 0.10 even with ECE 0 (Brier 0.25, ECE 0
  fired). It now fires on ECE only; a file with a Brier score and no ECE gives
  the status `insufficient`, because the Brier score mixes calibration with
  discrimination and the base rate (Murphy 1973). `subgroup_calibration_gap`
  (fairness) compares ECE only; the schema had declared `brier` as an alias of
  `ece`, now a separate optional column. The WDBC Brier rule keeps its
  threshold but no longer calls itself a calibration finding ("Probabilistic
  predictions are inaccurate (mean Brier > 0.10)"). An evidence check may
  return None to report `insufficient`.
- **Reliability curve.** The `calibration_bin_gap` summary (pipeline_health)
  adds the bins with a 95% Wilson interval on the observed accuracy, the
  number of bins, the count-weighted ECE and the binned Murphy decomposition
  (reliability, resolution, uncertainty). New helpers
  `foundation.stats.wilson_interval` and `reliability_decomposition`.
- **Decision threshold (pipeline_health).** Among thresholds with the maximal
  Youden's J the first one won, so a perfect classifier (J = 1 from 0.15 to
  0.95) was told to move its threshold to 0.15. The sweep now compares with
  the current threshold (new `decision_threshold_current`, default 0.5),
  takes the maximum closest to it, fires only when J improves, and reports
  the gain and a note that the optimum is estimated on the evaluated rows.
  `y_true` and `p_positive` are bounded to [0, 1].
- **Drift read from the audit's own output.** `cross_cycle_drift`
  (pipeline_health) read LAPPATO_MCB's meta-log and regressed the harvested-paper
  or active-weakness count on the cycle index, so the growth of the audit was
  reported as model drift. It now reads `pipeline_metric_history.csv`, written
  by the pipeline (`cycle` or `step`/`epoch`/`period`, and `primary_metric` or
  `metric_value`/`score`/`metric`). A file LAPPATO_MCB writes itself (log,
  cards, papers, meta-log, corpus) is refused as evidence for every detector,
  with the status `invalid_input` (`detection.own_output`). Data drift
  (`drift_detected`, input distributions), model drift (`cross_cycle_drift`,
  the headline metric over cycles) and changes in the bibliographic sources
  (meta-log, never evidence) are therefore separate.
- **KS drift without sample sizes (tabular_generic).** The KS statistic alone
  decided, so KS = 0.15 fired with 100 rows as with 100 000. With
  `n_reference` and `n_current` the rule also requires the asymptotic
  two-sample p-value to be below `ks_p_warning` (new, 0.05); without them the
  statistic decides as before and the summary says the significance was not
  assessed. The summary reports the rows with a p-value and the smallest one.
  New helper `foundation.stats.ks_two_sample_p` (Kolmogorov distribution with
  Stephens' small-sample correction). Against SciPy's exact two-sample test
  it is slightly smaller, so slightly anti-conservative: 0.508 against 0.549
  for D = 0.16 with 50 and 50 rows, 0.0104 against 0.0118 with 200 and 200,
  0.0295 against 0.0310 with 100 and 400.
- **Subgroup disparity (pipeline_health).** The rows of every subgroup key
  were summed into one total, so two keys over the same 200 items (sex, site)
  counted 400, and each subgroup was tested at α = 0.05 without correction.
  Each subgroup is now compared with the rest of its own key (Fisher's exact
  test, two-sided), and the p-values of all subgroups with at least
  `subgroup_min_size` items are adjusted by Holm (1979); the rule fires on a
  ratio ≥ `subgroup_disparity_ratio_warning` with a Holm-adjusted p below α.
  One subgroup at p = 0.004 among 20 (Holm-adjusted 0.076) no longer fires.
  The summary reports the items per key, whether the keys cover the same
  number of items, the number of tests, the method, the worst subgroup with
  its 95% Wilson interval, raw and adjusted p, and the flagged subgroups. The
  declared aliases `key`, `stratum`, `value`, `group` and `level` are now read
  (also `group`, `patient_id` for `group_id` in `failure_clustering`, and
  `name` for the class in the prevalence shift).
- **Multiple tests in one file.** `proportional_hazards_violation` (survival)
  compared the smallest per-covariate p-value with α: with 10 covariates and
  no violation it fired with probability up to 0.40. It now applies Holm to
  the covariate rows and compares a row named `GLOBAL` (new optional column
  `covariate`, aliases `term`, `variable`) with α unadjusted. The KS rule of
  `feature_drift` (tabular_generic) applies Holm over the features that have
  sample sizes. New helper `foundation.stats.holm_adjust` (matches
  statsmodels' `multipletests(method="holm")` on 200 random families).
- **`underpowered_cohort` (pipeline_health)** repeated `small_minority_class`
  (smallest count below `min_minority_n`) and promised "the additional events
  required for the standard 80 %-power" test, which counts alone cannot give.
  It now judges each split of `pipeline_class_counts.csv` (status
  `insufficient` without a `split` column), fires when a split's minority
  class is below `min_minority_n`, and reports per split the minority count,
  the shortfall and the widest 95% Wilson half-width of a proportion
  estimated on that class (±0.096 with 100 items). Its text makes no power
  statement. The syndrome text cited "Riley et al., BMJ 2019"; the papers are
  Stat Med 2019 and BMJ 2020. `min_minority_n` (1000) still has no cited
  source (TODO item 18).
- **Uncertainty in the summaries (pipeline_health).** Where the evidence
  holds counts or repeated values, the summary now gives an interval and the
  method: `high_cross_seed_variance` reports the metric used, its mean, and a
  95% chi-square interval of the SD across seeds (assumes normal scores; SD
  0.04 from 3 seeds gives 0.021–0.251); `label_noise` reports the disagreeing
  and flagged items with a 95% Wilson interval (a supplied rate is marked as
  having no interval); `train_eval_prevalence_shift` reports the class and
  pair of splits with the largest prevalence difference, its Newcombe hybrid
  score interval and Cohen's h; `cross_cycle_drift` reports the 95% interval
  of the slope. The firing rules are unchanged. Proportions over a complete
  list (overlapping ids, studies without a correction) get no interval: they
  are counts, not estimates. New helpers in `foundation.stats`:
  `t_quantile`, `chi2_quantile`, `stdev_interval`, `slope_interval`,
  `newcombe_difference`, `cohens_h`, checked against SciPy 1.17 and
  statsmodels with and without SciPy installed.

### Changed

- **One outcome per detector.** `Detection.status` is `detected`, `passed`,
  `absent`, `invalid_input`, `insufficient` (valid file with no data row, or
  no value in the schema's columns), `error` or `reminder` (structural);
  `detection.STATUSES` describes each. Only `detected` rests on a
  measurement. A missing evidence file no longer calls the check.
  `CycleReport` adds `detected`, `reminders` and `status_counts` (also in
  `to_dict()`, `run_audit` and `detect_weaknesses`); `active_weaknesses` keeps
  its meaning (detected plus reminders). Cards carry `status`. The cycle log
  counts the outcomes, lists detected weaknesses under "Detected from
  evidence" and structural ones under "Structural reminders (not measured)",
  and its heading reads `detected: … · reminders: n` instead of `active: …`.
  The GUI shows the outcome of every detector; the PDF caption no longer
  calls every card a measured weakness and the cover counts detected and
  reminder cards. The meta-log keeps its columns (`n_active_weaknesses` still
  counts both).
- **Composite rules run after the elementary ones.** A manifest entry with
  `"composite": fn` and no evidence file is evaluated by `detect()` after the
  other rules, on the ids they detected from evidence in the same call
  (structural reminders do not count); `Detection.composite` marks it.
  `syndrome_composition` (pipeline_health) is now such a rule. Before, it read
  `THRESHOLDS["__active_card_ids__"]`, which no production code filled, so it
  never fired; and it named the library's own meta-log as its evidence file.
  `list_manifests` adds `n_composite`; `get_manifest` adds `composite` per
  weakness. Counts: 155 evidence-gated detectors as before, of which 154 read
  a CSV and 1 is composite.

### Documentation

- The README said that pipeline_health explains each threshold value; it
  comments the thresholds of its later detectors and gives its first 16 of
  26 values, among them `min_minority_n` = 1000, without a source. The text
  now says so. New README rows: what the statistics state (Holm within a
  file, intervals where counts exist, no power claim from counts) and the
  limit that detectors of one cycle are not adjusted against each other.

## [2.1.1] — 2026-12-08

Verification release. The README and the other documents were checked
statement by statement against the code and against new runs; the defects
found are fixed here, and the statements that were wrong are corrected.
Detectors, manifests, thresholds, queries and the score formula are unchanged.

### Fixed

- **Boolean environment variables.** `LAPPATO_MCB_MCP_ONLINE=1` (and `0`) raised
  `ConfigurationError` in 2.0.0 and 2.1.0, because `1` and `0` were read as
  integers. A value is now converted to the type of the key it replaces.
- **Crossref text kept inline tags.** Titles kept tags such as
  `<jats:italic>`, and abstracts were cleaned only when they started with a
  tag. Both are now plain text.
- **Credentials followed redirects.** A redirect to another host received the
  request's headers, including `x-api-key` and `X-Subscription-Token`. Only
  `Accept` now crosses to another host; on the proxy path, `urllib` no longer
  follows redirects on its own.
- **arXiv spacing.** The 3 s between arXiv requests held only inside one lane
  of one cycle; two operations, or a retry, could start requests closer
  together. The HTTP client now spaces requests per host (each source's
  `delay_s`, or the interval a host advertises if longer) across operations
  and retries of a process.
- **Copies of retracted works.** A retracted work returned without a flag by
  another source (same identifier, or a similar title) passed the screening.
  Searches and audits now drop or flag such copies as well; a flagged copy has
  `retraction_source = "copy:<reason>"`. Limits: see README, section 11.
- **Cycle numbers restarted at 1** in every new process, so the cards and the
  meta-log of one project held several cycles with the same number. The
  numbering now continues from the highest recorded cycle.
- **Meta-log of an older version.** A meta-log written by 2.0 kept its header,
  and the columns added in 2.1.0 were silently dropped from new rows. The
  file is now rewritten once with the missing columns (empty in old rows).
- **Offline index rebuilt on every search.** Each offline search of the
  operations and the GUI built the BM25 index again. One index per corpus
  file and ranking is now shared within a process; it reads only rows
  appended since the last search, also by another process, and is rebuilt
  when the file is replaced.
- **`deduplicate_titles`** ignored `[dedup] jaccard_tau` when `tau` was unset
  and accepted values outside (0, 1].
- **GUI:** a page that was still loading when the user navigated away
  appended its content into the next page; request bodies above
  `max_body_bytes` are refused while reading instead of after; the hits field
  of the Literature view no longer offers values above 25, the library's cap.

### Changed

- **Contact e-mail.** `[http] mailto` is sent only to OpenAlex and Crossref
  (JOSS included), as their `mailto` parameter. It is no longer part of the
  User-Agent, which every host received.
- **Configuration checks.** An enabled Brave source without `api_key`, and an
  `[mcp] transport` other than `stdio`, are configuration errors. The value
  was accepted and ignored before; the server has no authentication and
  speaks only stdio.
- GUI texts that described the corpus, the project folder and the evidence
  check inaccurately were corrected.

### Documentation

- Corrected in the README: JOSS is named by 15 detectors and Europe PMC and
  Semantic Scholar by none (they serve searches and custom manifests);
  "fail-closed" does not cover a CSV with the wrong columns (6 of 155
  detectors fired on such files); only 4 manifests state the source of their
  thresholds; the MCP server has 8 resources (`lappato://schemas/{domain}` was
  missing); `source_error` and `cancelled` are defined but never raised;
  `--help` does not print defaults; offline determinism also needs the same
  papers file; only audit cycles write the corpus; the recall figures come
  from the frozen complete cycles; the retried status codes; the screenshots
  were retaken with this version.
- New README table "What is deterministic, and what is not", with the
  conditions of each part and a check of offline determinism on two copies
  of the same folder. The repository description on GitHub no longer calls
  the whole tool deterministic.
- Git tags and GitHub releases added for 1.7.0, 2.0.0, 2.1.0 and 2.1.1; the
  last release before them was 1.6.1.
- The figures take their numbers from the code and from the frozen run
  (sources of the demo card, 8 MCP resources).
- `evaluate_corpus_ranking.py` now times the 2.0 linear-scan deduplication
  next to the indexed one: 46.5 s and 8.3 s on 5,183 titles, same answers.
  `measure_online_cycle.py` stops with a message when the demo evidence is
  missing.

### Corrections to the 2.1.0 entry below

Statements of that entry that were wrong are marked *[corrected in 2.1.1]*
in place.

## [2.1.0] — 2026-12-07

Retrieval and transport release. Detectors, manifests, thresholds, queries
and the score formula are unchanged. Techniques were taken from established
tools and literature and measured here before being adopted: Okapi BM25 for
the offline corpus (the BM25 baseline of the BEIR benchmark), Retry-After
handling as in habanero, cross-source identifiers as used by literature
managers, retraction data from Crossref (Retraction Watch) and OpenAlex.
*[corrected in 2.1.1: only BM25, the indexed deduplication and the transport
were measured; the other techniques are covered by tests.]*

### Added

- **New scholarly sources.** `EuropePMC` (Europe PMC REST search, life
  sciences, preprints included; no key) and `SemanticScholar` (Academic Graph
  `/paper/search`; optional `api_key` sent as `x-api-key`). Both are enabled
  but not general: they are queried when a weakness or a search names them.
  Without a key, Semantic Scholar often answers HTTP 429 (shared pool).
- **Web search.** Adapters for a self-hosted **SearXNG** instance (JSON API)
  and the **Brave Search API** (`X-Subscription-Token`), sources of
  `kind = "web"`, disabled by default. New operation **`search_web`** (CLI
  `lappato-mcb search-web`, MCP tool, GUI tab "Web"); it is refused with a
  configuration hint while no web source is enabled. Web hits carry
  `kind = "web"`, the snippet as `abstract`, the site as `venue` and the
  `engine`. *[corrected in 2.1.1: `venue` is the site only for Brave; SearXNG
  hits carry the source's configured `venue`.]* These two adapters are tested against the response fields of the
  official documentation (fixtures), not against a live instance.
- **Retraction screening.** Crossref hits read `updated-by` (publisher and
  Retraction Watch notices) and `update-to` (the record is itself a
  retraction notice); OpenAlex hits read `is_retracted`. New section
  `[screening] retracted = "drop" | "flag" | "keep"` (default `drop`), applied
  by audits and searches; new meta-log column `n_retracted_blocked`.
  Checked live: the retracted 1998 Lancet article
  10.1016/s0140-6736(97)11096-0 is flagged with source `retraction-watch`
  *[corrected in 2.1.1: the stored value is `crossref:retraction-watch`]*.
  *[2.1.1: the meta-log gained 9 columns in 2.1.0, `n_retracted_blocked` and
  the hit and error columns of the four new sources.]*
- **Cross-source identity.** `sources/identity.py`: normalised DOI, arXiv id
  without version (also from `10.48550/arXiv.*` DOIs), normalised URL.
  Every adapter now fills `doi` *[corrected in 2.1.1: web hits have one only
  when the URL is a doi.org link]*.
- **Merged search results.** `search_literature` merges the same work found
  by several sources (same arXiv id or DOI, or similar titles from different
  sources) into one hit listing `also_in`, fills its empty fields from the
  copies and keeps the largest citation count; hits carry `lappato_score` and
  are sorted by it (`rank="source"` keeps the previous order, `merge=false`
  turns merging off); the result has a new `stats` block.
- **HTTP transport** (`sources/http.py`, standard library): persistent
  keep-alive connections per host, gzip/deflate bodies, typed
  `HttpStatusError` with `Retry-After`, redirects, an in-memory LRU response
  cache with time-to-live, one shared client per process, proxy environment
  variables honoured (requests then go through `urllib`), credentials
  redacted from error messages. New `[http]` keys: `keep_alive`,
  `compression`, `cache_ttl_s` (900), `cache_max_entries` (512),
  `max_redirects`, `max_retry_after_s` (60), `respect_rate_limit_headers`.
- **Advertised rate limits.** The delay of a lane is raised to the interval a
  host advertises in `X-Rate-Limit-Limit` / `X-Rate-Limit-Interval`
  (Crossref advertised 1 request per second to anonymous clients on
  2026-12-07).
- **`[source_defaults]`** template: a `[sources.*]` table lists only the keys
  that differ; every key stays settable by a user file or an environment
  variable. Sources gain `kind` (`scholarly` or `web`); an enabled source
  without an endpoint is a configuration error; an empty `lane` means the
  source name.
- **`[corpus] ranking`** (`bm25` or `overlap`), `bm25_k1` (1.2), `bm25_b` (0.75).
- **`OnlineGateway(retry_policy=...)`** to replace the retry rule.
- Benchmarks: `examples/benchmarks/retrieval/evaluate_corpus_ranking.py`
  (BEIR SciFact) and `examples/benchmarks/performance/measure_online_cycle.py`.
- GUI: Literature view with "Literature" and "Web" tabs, badges for
  retracted works, retraction notices, web pages and `also_in`, a `kind`
  column in the sources table.

### Changed

- **Offline corpus ranking is Okapi BM25** instead of the count of distinct
  query tokens. On BEIR SciFact (5,183 abstracts, 300 judged queries):
  nDCG@10 0.486 → 0.663, Recall@100 0.777 → 0.876 (the published BEIR BM25
  baseline is 0.665); median search time 3.8 → 5.2 ms in one run, 5.7 → 8.3 ms
  in another. `[corpus] ranking = "overlap"` restores 2.0.
- **Offline replay searches each source separately**: a (source, query)
  request gets up to `min(search_k, max_results)` rows of that source; in 2.0
  the top `search_k` rows of all sources were filtered afterwards, so a source
  could receive none.
- **Retries follow the error.** 429, 5xx and network errors are retried
  (waiting at least `Retry-After`); other 4xx answers and malformed bodies
  fail at once. *[corrected in 2.1.1: the retried statuses are 408, 425, 429,
  500, 502, 503 and 504.]* A `Retry-After` above `max_retry_after_s` ends the retries.
- **Title deduplication is indexed** (trigram -> titles, candidates visited
  by decreasing overlap with the bound Jaccard <= overlap/|query|); decisions
  are identical to the linear scan. On the 5,183 SciFact titles, two paired
  runs: 45.2 s → 9.2 s and 47.0 s → 9.0 s.
- OpenAlex requests only the fields used (`select`); Crossref also selects
  `updated-by` and `update-to`.
- `HarvestState` compares canonical identifiers, so an OpenAlex record and the
  Crossref record of the same DOI are one paper (2.0 compared the OpenAlex
  work id); paper rows gain `doi` and, when set, the retraction keys,
  `kind` and `engine`.
- Line-oriented files (corpus, JSONL, Markdown log) are appended through
  `foundation/files.py`, which terminates an unterminated last line first;
  2.0 glued the next row onto it, losing both.
- `list_sources` reports `kind` and `has_api_key`.

### Fixed

- Web and Europe PMC text kept inline HTML (`<strong>`, `<i>`) because tags
  were stripped only when the text started with one. *[2.1.1: these adapters
  were new in 2.1.0, so no released version had this defect; Crossref, which
  had it, is fixed in 2.1.1.]*

### Measured (2026-12-07, Intel Core i7-12700H, Python 3.13)

| | 2.0 transport | 2.1 transport |
| --- | --- | --- |
| One online time-series cycle, 4 rounds alternated | 34.55, 34.20, 34.13, 34.06 s | 33.52, 33.58, 33.41, 33.49 s |
| HTTP requests for the same plan (36 planned) | 41, 37, 40, 37 | 36, 36, 36, 36 |
| TCP/TLS connections | one per request | 3 (one per host) |

*[corrected in 2.1.1: the 36 requests are 32 planned and 4 arXiv repeats with
one keyword fewer after an empty answer. The "2.0 transport" is a
re-implementation inside the benchmark script, and its connection count is
inferred from `urllib`, which opens one connection per request; it was not
counted.]*
| Bytes received (last round; body bytes, headers excluded) | 299,551 | 156,360 for 299,551 bytes of bodies |
| Raw hits, papers kept | 153, 122 | 153, 122 |

The 2.0 transport retried some requests (it retried every error), hence the
extra requests. The arXiv lane (3 s between requests) bounds the cycle, so the
wall-time gain is small. Three OpenAlex requests of 25 results: 222,733 bytes
transferred for 1,422,639 bytes of JSON, on one connection.

## [2.0.0] — 2026-12-07

Restructuring release and a **clean break**: modules were moved into layered
packages with one responsibility each, and several 1.x names were removed.
The checks themselves are unchanged. Manifests, detectors, thresholds,
queries, the score formula and the output files (card fields, meta-log
columns, file names) are the same as in 1.7.0. The core still has no runtime
dependencies. See the migration table at the end of this section.

### Added

- **Layered package.** `foundation/` (configuration, errors, structured
  logging, tracing, async helpers), `sources/` (adapters, gateway, per-host
  scheduler), `retrieval/`, `detection/`, `validation/`, `engine/`,
  `reporting/`, `operations/`, `cli/`, `mcp_server/`. The dependency direction
  is enforced by `tests/architecture/test_layout.py`.
- **Operation catalogue** (`lappato_mcb.operations`): 17 documented async
  operations. Their JSON schemas, descriptions and examples are generated from
  Google docstrings. `invoke(name, ctx, args)` validates the arguments.
  `OperationContext.sandboxed(root)` confines every path and defaults to offline.
- **Command line** `lappato-mcb`: one subcommand per operation, JSON on stdout.
  Exit codes: 0 success, 1 the check failed (`"ok": false`), 2 error.
- **Centralised configuration**: `foundation/defaults.toml`, a user TOML file
  (`$LAPPATO_MCB_CONFIG` or `./lappato_mcb.toml`) and environment variables
  `LAPPATO_MCB__<SECTION>__<KEY>`, with strict validation. Sources, delays,
  filters, score weights, dedup threshold, reranker blend, output stages,
  logging and detector thresholds (`[thresholds.<domain>]`) are all
  configurable. A source with an existing adapter can be added by
  configuration alone.
- **Structured errors**: `LappatoError` subclasses with a stable `code`, a
  `hint` and `details`; `describe_error()` turns any exception into `ErrorInfo`.
- **Structured logging**: JSON records through a queue listener; `span()` and
  `@traced` record `duration_ms` and `status`. Handlers can have their own level.
- **Async throughout**: `arun_once()`, `adetect()`, `asearch_literature()`.
  The synchronous wrappers also work inside a running event loop.
- **Concurrent fetching** across hosts (one lane per host, polite delay
  inside a lane, results in plan order); `[engine] concurrent_sources`.
- **Inverted index** for offline corpus search.
- **OpenAlex API key** (`[sources.OpenAlex] api_key`), masked in every output.
- **MCP server**: 17 tools generated from the catalogue, 7 resources and 4
  prompts. A failing tool returns `{"error": {...}}` as a tool error and never
  stops the server.
- **Optional web GUI** in the separate package `gui/` (`lappato_mcb_gui`,
  command `lappato-mcb-gui`): every operation reachable from a browser, local
  only, sandboxed. The library does not import it.
- `examples/benchmarks/performance/measure_overheads.py` (scheduling, span
  cost, corpus search) and `examples/README.md`.
- Test suite reorganised into `tests/unit`, `tests/integration` and
  `tests/architecture` (1005 tests), plus `gui/tests` (35 tests). A CI job runs
  without optional extras, and another runs the GUI tests.

### Changed

- **Python ≥ 3.11** (was 3.9; the MCP extra needed 3.10).
- The arXiv endpoint uses HTTPS.
- `LAPPATO_MCB(...)` keyword arguments left at `None` take their value from
  the configuration; the defaults are the same values as in 1.7.0.
- `manifests.get()` raises `UnknownDomainError` and `load_schema()` raises
  `SchemaNotFoundError`. They subclass `KeyError` and `FileNotFoundError`, so
  existing `except` clauses keep working.
- `search_literature(sources=[])` now raises `InvalidArgumentError` instead of
  silently using the general sources.
- `reporting/pdf.py` writes and closes one page at a time; previously all
  pages were open together.
- `examples/` split into `demos/` and `benchmarks/`; no `sys.path` changes.
- Every source file starts with a header naming its path and function, and
  logical blocks are separated by `*` frames.

### Fixed

- `manifests/pipeline_health.py` imported a module path that no longer
  existed after the move of the statistics helpers.

### Removed

- `lappato_mcb/core.py` and the module-level constants `SOURCES`,
  `GENERAL_SOURCES`, `DEFAULT_SCORE_WEIGHTS`, `CHECKPOINTS_DIRNAME`,
  `CORPUS_FILENAME` (now configuration).
- The Tk viewer `examples/gui.py` (replaced by the web GUI) and
  `examples/validate_evidence_csv.py` (replaced by `lappato-mcb validate-evidence`).
- MCP resource `lappato://schemas/{domain}`: the schema is in
  `describe_manifest` (`evidence_schema`) and in `lappato://manifests/{domain}`.

### Migration from 1.x

| 1.x | 2.0 |
| --- | --- |
| `from lappato_mcb.core import LAPPATO_MCB, RunArtefacts, ScoreWeights` | `from lappato_mcb import LAPPATO_MCB, RunArtefacts, ScoreWeights` (unchanged at top level) |
| `lappato_mcb.DEFAULT_SCORE_WEIGHTS` | `ScoreWeights.from_settings()` or `[scoring]` |
| `lappato_mcb.SOURCES`, `GENERAL_SOURCES` | `get_settings().enabled_sources()`, `lappato_mcb.sources.registry.general_source_names()` |
| `core.CHECKPOINTS_DIRNAME`, `core.CORPUS_FILENAME` | `[paths] checkpoints_dirname`, `corpus_filename` |
| `lappato_mcb.literature.search_literature` | `lappato_mcb.search_literature` (async: `asearch_literature`) |
| `lappato_mcb.cache` (`CorpusCache`, `merge_jsonl_into_corpus`) | `lappato_mcb.retrieval.corpus` |
| `lappato_mcb.fingerprint` | `lappato_mcb.retrieval.fingerprint` |
| `lappato_mcb.meta_log` | `lappato_mcb.engine.metrics` |
| `lappato_mcb.analysis`, `plots`, `pdf_builder`, `reports` | `lappato_mcb.reporting.analysis`, `.plots`, `.pdf`, `.packs` |
| `lappato_mcb._stats` | `lappato_mcb.foundation.stats` |
| `LAPPATO_MCB_MAILTO`, `LAPPATO_MCB_MCP_ROOT`, `LAPPATO_MCB_MCP_ONLINE` | still read; preferred: `[http] mailto`, `[mcp] root`, `[mcp] online` |
| `python examples/validate_evidence_csv.py --domain D --checkpoints DIR` | `lappato-mcb validate-evidence --domain D --project-root ROOT` |
| `python examples/demo_<tag>.py` | `python examples/demos/demo_<tag>.py` |
| `python examples/validate_score.py`, `measure_recall*.py`, `benchmark_reranker_stdlib.py`, `compare_targeted_vs_naive.py` | `python examples/benchmarks/<area>/<same name>.py` |
| `python examples/gui.py` (Tk) | `pip install -e gui && lappato-mcb-gui` |
| MCP: 6 tools | 17 tools; the six 1.x tools keep their names and arguments (`run_audit` gains `search` and `write_outputs`) |

## [1.7.0] — 2026-10-22

Adds an optional **Model Context Protocol server**, so MCP clients
(Claude Code, Claude Desktop, IDE assistants) can use LAPPATO_MCB
directly. The library API is unchanged and backward-compatible; the
core still has zero runtime dependencies and never imports the
server.

### Added

- **`lappato_mcb.mcp_server`** — MCP server behind the new `[mcp]`
  extra (`mcp>=2.3,<3`, Python >= 3.10), started with the
  `lappato-mcb-mcp` command or `python -m lappato_mcb.mcp_server`.
  Six tools (`list_manifests`, `describe_manifest`,
  `validate_evidence`, `run_audit`, `get_weakness_cards`,
  `search_literature`) with typed output schemas, plus
  `lappato://manifests/{domain}` and `lappato://schemas/{domain}`
  resources. Offline by default, every path confined to `--root`.
  See [`docs/mcp_server.md`](docs/mcp_server.md).
- **`lappato_mcb.literature.search_literature`** — public ad-hoc search
  across arXiv / OpenAlex / Crossref / JOSS (or the offline corpus),
  independent of any manifest. A failing source is reported, not raised.
- **`lappato_mcb.validation`** — the evidence-CSV validator is now an
  importable, stdlib-only module. `load_schema` raises
  `FileNotFoundError` on an unknown domain.
- **`lappato_mcb.RunArtefacts`** and the read-only
  `LAPPATO_MCB.artefacts` property — single source of truth for the
  run output file names. New `CHECKPOINTS_DIRNAME` and
  `CORPUS_FILENAME` constants in `lappato_mcb.core`.

### Changed

- `examples/validate_evidence_csv.py` is now a thin CLI over
  `lappato_mcb.validation`; its command line, output and exit codes are
  unchanged.
- Evidence schemas are declared as package data, so they ship in wheels.
- CI installs the `[mcp]` extra; the Python 3.9 leg runs without it.

### Documentation

- README rewritten as a structured presentation and manual: scope table,
  figures for anatomy, cycle, detector gating and weakness cards
  (light/dark), real screenshots and report pages, verification table
  linking claims to code and tests, measured results with their scope,
  limitations, list of features not yet implemented, disclaimers, and
  third-party licence/trademark notices.
- `docs/figures/build_figures.py` regenerates every figure from the
  library and from frozen real-run data in `docs/figures/data/`.
- Corrected counts: 193 detectors (155 evidence-gated, 38 structural);
  `pipeline_health` has 23. Earlier documents said 186 and 16.
- `docs/sample_outputs/`: abstracts obtained through OpenAlex and
  Crossref removed (possible publisher copyright); arXiv abstracts
  (CC0) kept.

## [1.6.1] — 2026-05-10

Software-engineering polish release. **Zero functional changes**:
no manifest added, no detector logic altered, no test expectation
relaxed. The public API, the wire format of weakness cards, the
schema layout, and the bundled gold-set numbers are bit-identical
to v1.6.0.

### Added

- **`CITATION.cff`** at the repo root. GitHub renders it as a
  "Cite this repository" widget in the sidebar; the file also
  makes the metadata consumable by Zenodo, Software Heritage, and
  other archival services. The `identifiers:` block is parked for
  the first Zenodo DOI.
- **README badges**: tests CI, supported Python range, ruff,
  license, GitHub release. All point at live endpoints.
- **`.pre-commit-config.yaml`** with file-hygiene hooks
  (trailing-whitespace, end-of-file-fixer, check-yaml, check-toml,
  check-added-large-files, check-merge-conflict, mixed-line-ending)
  plus the same ruff version pinned in CI. Opt-in per
  CONTRIBUTING; not required for clone-and-go.
- **`UP` rule family** in `[tool.ruff.lint]` — pyupgrade-style
  modernisation enforced on every CI run going forward.

### Changed

- **CI workflow `tests.yml`**: adds `concurrency` (cancels stale
  runs on the same ref to save minutes) and `cache: "pip"` on
  every job.
- **Internal helper `_crossref_query_works`** factored out of
  `_crossref_search` and `_joss_search` in `core.py`. The two
  public functions now wrap it in five lines each. **~100 LOC of
  copy-paste duplication eliminated** — a future bugfix in the
  Crossref response handling now applies to both channels.
- **JATS-tag stripper** in `core.py` lifted into a named helper
  (`_strip_jats_tags`) instead of being inlined twice.
- **`_load_context`** now writes a one-time warning to the
  markdown log when a `lappato_context.json` file exists but
  fails to parse. Previously the malformed file was silently
  ignored and the user had to find on their own why
  `{model_family}` placeholders were rendering as literal text.
- **Typing imports modernised** across the package (76 sites):
  `from typing import Mapping` → `from collections.abc import
  Mapping`, same for `Iterable`, `Sequence`; `Tuple[...]` →
  `tuple[...]`. Behaviour identical.
- **Variable shadowing fixed**: a single-letter `l` in
  `_split_metric` and in the benchmark blend renamed to `label` /
  `lex_s` for readability and ruff `E741` compliance.

### Removed

- **Dead code**: `LAPPATO_MCB._safe` static method (defined, never
  called anywhere in the codebase — verified across
  `lappato_mcb/`, `tests/`, `examples/`).
- **Dead local variable** `fn` in
  `pipeline_health._youden_threshold_sweep`.

### Internal

- Ruff lint is now **clean across the full repo**
  (`lappato_mcb/`, `examples/`, `tests/`): 0 errors at the
  configured rule set (`E`, `F`, `W`, `I`, `UP`).
- 209/209 tests pass in ~1.4s. Test count is unchanged from
  v1.6.0 — this release does not add or relax any test.

### Backwards compatibility

- The public API (`LAPPATO_MCB`, `Reranker`, manifest registry,
  weakness card schema, meta-log columns) is **byte-identical**
  for any caller. The `_safe` removal touches a private helper
  with zero call-sites and never appeared in `__all__`.
- The `_load_context` log line is additive: it only appears when
  a malformed context file is present, which previously produced
  no output. No card field changed.

## [1.6.0] — 2026-05-10

**Insight detectors.**  Seven new entries in the
``pipeline_health`` manifest move LAPPATO_MCB from "compliance
auditor" toward "insight engine" while preserving the
*stdlib-only-by-default* core (statistical helpers fall back to
pure-Python implementations whenever SciPy is not importable —
"Strategy 3" hybrid path).

The seven detectors target weakness patterns that the v1.5 detectors
did not surface — most notably **subgroup disparity** (failures
concentrated in a stratum of items, surfaced via Fisher's exact),
**non-monotone calibration miscalibration** (the bin-level pattern
that defeats temperature scaling per Guo et al. 2017) and
**sub-optimal binary decision thresholds** (where shifting the cut-off
trades false negatives for false positives without retraining).

### Added

- **New module `lappato_mcb/_stats.py`** with hybrid stdlib + SciPy
  statistical helpers (`chi2_p_value`, `fisher_exact_2x2`,
  `t_test_p_value`, `linear_regression_slope_p`,
  `required_sample_size_for_proportion`).  Auto-detects SciPy at
  module import and uses it when available; falls back to pure-Python
  implementations (Numerical Recipes §6.2 incomplete gamma, §6.4
  incomplete beta, Beasley-Springer 1977 inverse-normal CDF) so the
  ``dependencies = []`` core promise still holds.
- **Seven new ``pipeline_health`` manifest entries** (manifest grew
  from 16 → 23):
  - `subgroup_disparity` (high) — Fisher's exact + ratio threshold.
  - `calibration_bin_gap` (high) — flags non-monotone miscalibration.
  - `decision_threshold_suboptimal` (high) — sweeps Youden's J on
    held-out predictions.
  - `failure_clustering` (high) — chi-square on group × correct/
    incorrect tables.
  - `cross_cycle_drift` (info) — linear regression on the daemon
    meta-log.
  - `underpowered_cohort` (info) — quantifies events shy of the
    Riley 2019 minimum.
  - `syndrome_composition` (info) — meta-detector firing when ≥ 66 %
    of a named syndrome's trigger cards are active.
- **Five new evidence files** documented in the schema (all optional
  — fail-closed when absent):
  - `pipeline_subgroup_metrics.csv`
  - `pipeline_reliability_diagram.csv`
  - `pipeline_predictions_with_probs.csv`
  - `pipeline_per_item_predictions.csv`
  - `pipeline_health_lappato_mcb_meta.csv` (the daemon's own meta-log,
    elevated to a first-class evidence source).
- **Six new threshold knobs** in `DEFAULT_THRESHOLDS`
  (`subgroup_disparity_ratio_warning`, `calibration_bin_gap_warning`,
  `decision_threshold_distance_warning`, `failure_clustering_p_warning`,
  `drift_total_change_warning`, `drift_p_warning`), all documented
  with literature citations and overridable through the existing
  `override_thresholds()` API.
- **`SYNDROME_DEFINITIONS` registry** in `pipeline_health.py` —
  declarative mapping of syndrome names to their trigger sets and
  interpretation blocks.  Two syndromes seeded
  (`underpowered_imbalanced_clinical_cohort`,
  `miscalibrated_modern_NN`); users can extend the registry without
  touching detector code.
- **26 new tests** in `tests/test_insight_detectors.py` covering the
  stdlib stat helpers (incl. SciPy roundtrip), every new detector
  (positive + negative + missing-file fail-closed) and a manifest-
  count regression test.

### Changed

- `tests/test_new_manifests.py::test_pipeline_health_has_*` was
  renamed and updated from `_sixteen_` to `_twenty_three_` to match
  the new manifest size.
- `pipeline_health.schema.json` description rewritten to enumerate
  the v1.6 evidence files; `schema_version` intentionally kept at 1
  because the column-shape contract for existing files is fully
  backward-compatible (additive change only).

### Compatibility

- **MIT license unchanged.**  All new code is original and
  MIT-compatible with any optional dependency.
- **`dependencies = []` unchanged.**  SciPy remains a runtime
  detection (no install required); the new optional dependency
  group `[insights]` is reserved for future SciPy-only features.
- **Backward compatibility**: every v1.5 detector, threshold, schema
  field and CSV column name is preserved.  All 209 v1.5 tests pass
  unchanged; the 26 new tests are additive.

## [1.5.0] — 2026-05-07

Phase 0.6 — closes the negative finding from Phase 0.5. The Phase 0
additive blend (`lex + w · max(rerank − floor, 0)`) was demonstrated
to produce **+0.0000** uplift on the synthetic hard scenario across
35 domains: the integer-scale lexical baseline simply dominates the
fractional reranker contribution. Phase 0.5 measured that the
reranker signal is in fact strong in isolation but is suppressed by
the additive blend (full numbers and methodology in
`docs/reranker_benchmark_phase05.md`).

This release adds **Reciprocal Rank Fusion** (Cormack, Clarke &
Buettcher, SIGIR 2009) as an opt-in blend mode in the core. RRF is
scale-invariant — it operates on ranks, not raw scores — and on
the same Phase 0.5 benchmark delivers a measurable Recall@5 lift
without degrading the easy scenario. Still zero new dependencies,
still stdlib-only.

### Added

- **`blend_mode` argument** on `LAPPATO_MCB.__init__`, accepting
  `"additive"` (default — back-compat with v1.4) or `"rrf"`. Invalid
  values raise `ValueError` with a pointer to the benchmark report.
- **RRF blend implementation** in `LAPPATO_MCB._apply_rrf_blend`,
  with stable tie-breaking by original index for full determinism.
  Uses `_RRF_K_CONST = 60` (Cormack default).
- **`_rrf_ranks` static method** on `LAPPATO_MCB` — small stdlib
  helper that returns 1-based ranks with deterministic tie-breaks.
- **`blend_mode` field** in the weakness-card audit trail. Lets
  downstream consumers interpret `lappato_score` scale (≈ 0..10 for
  additive vs. ≈ 0..0.04 for RRF). The `floor` field is `null`
  in RRF mode (semantically inapplicable to rank fusion).
- **11 new tests** in `tests/test_reranker_protocol.py` covering:
  blend-mode validation (typo → `ValueError`, default = additive),
  `_rrf_ranks` determinism (descending by score, stable ties, empty
  input), RRF mode reorders correctly when reranker signals, card
  records `blend_mode`, RRF + no reranker collapses to lex,
  determinism across runs, easy case unchanged.

### Changed

- `_apply_reranker` is now a small dispatcher: branches on
  `self._blend_mode` to either `_apply_additive_blend` (the v1.4
  semantics, factored out) or `_apply_rrf_blend` (the new path).
  Both honour the same graceful-degrade contract on crash / NaN /
  malformed reranker output.
- The `additive` path still respects `reranker_floor` exactly as
  v1.4 did; behaviour for users who don't pass `blend_mode` is
  bit-identical.

### Honest scope

- Phase 0.6 makes the existing `Reranker` Protocol **actually
  useful** — the additive blend in v1.4 was empirically a no-op for
  realistic reranker signals.
- Phase 1/2 (extras `[embed]` with ONNX MiniLM) remains
  **deferred**. The Phase 0.5 benchmark suggests a stdlib-only
  trigram reranker + RRF already recovers ~80% of the available
  signal on the synthetic hard fixtures. Real-world online
  benchmarks are still the gate that would justify the 120 MB
  dependency footprint of `[embed]`.

### Backwards compatibility

- Constructor signature is additive: `blend_mode` defaults to
  `"additive"`. Code that doesn't pass it gets v1.4 behaviour.
- All v1.4 cards, manifests, gold sets, schemas, and meta-log
  columns are unchanged.
- `lappato_score` scale changes only when the user explicitly
  opts into `blend_mode="rrf"`. The card's `reranker.blend_mode`
  field documents which scale is in effect.
- 209/209 tests pass (was 198/198 in v1.4).

## [1.4.0] — 2026-05-07

Closing-the-loop release. Three concrete weaknesses called out in
the v1.3 self-audit are addressed in code, with honest scoping for
the parts that cannot be fully fixed without real-world datasets.
Framework code, public API and existing manifests are unchanged.

### Added

- **Validator → suggester** (`examples/validate_evidence_csv.py`).
  When a required column is missing on a present file *or* an
  evidence file is absent, the validator now emits a
  copy-pasteable `csv.DictWriter` snippet that uses the canonical
  column names from the schema, lists every alias as a comment,
  and parses out of the box (placeholders are `None`). Closes the
  loop with the README's three-line AI prompt: paste the validator
  output into a chat panel and the assistant has everything it needs
  to wire the emitter in. A `--no-suggest` flag preserves the v1.3
  terse output.
- **Boundary-case tests for v1.2 detectors**
  (`tests/test_detector_thresholds.py`). 32 new tests covering 32
  numeric detectors across `pipeline_health`, `physics`,
  `chemistry`, `materials_science`, `neuroscience` and
  `epidemiology`. Each test generates a CSV at the detector's
  documented threshold ± ε and asserts fire / no-fire behaviour.
  Threshold values come from each manifest's `THRESHOLDS` dict, so
  a default-value change automatically updates the boundary
  fixture. Honest scope: this is a *threshold-contract test*, not
  validation against real-world labelled data. A detector can pass
  every boundary test and still be measuring the wrong thing — but
  it cannot lie about *where* it fires.
- **Synthetic-corpus recall runner**
  (`examples/measure_recall_synthetic.py`). Builds a per-domain
  corpus where every gold-set topic is verbatim embedded in a
  synthetic paper title + abstract, then runs the full
  `evaluate_domain` machinery. Result: macro recall = 1.000 on
  every one of the 35 domains across all 505 topics. Honest scope:
  this is a *gold-set self-consistency floor* and an *end-to-end
  plumbing check across all 35 domains*, not a measure of real
  arXiv / OpenAlex / Crossref retrieval — for that, run
  `examples/measure_recall.py` against a real harvest.
- **`tests/test_synthetic_recall_floor.py`** — 3 tests assert the
  100% synthetic-recall contract holds on every domain. A malformed
  gold-set topic (empty keywords, typo, accidental stopword
  collision) immediately surfaces in the failure message with the
  topic name.

### Changed

- `examples/validate_evidence_csv.py::validate_checkpoints` now
  retains `file_spec` + `filename` on each result so
  `render_report` can emit suggestions without re-loading the
  schema. Behaviour is additive — existing callers that ignored
  these fields are unaffected.
- `tests/test_gold_sets.py` gains a `ValidatorSuggesterTests` class
  (5 tests).

### Honest scope of v1.4

This release improves *infrastructure for measurement*; it does not
add real-world measurement. Specifically:

- Detectors are now boundary-tested but **still not validated
  against real datasets per domain**. Replacing this with empirical
  validation requires per-domain ground truth that no one has
  produced for LAPPATO_MCB yet.
- Recall is now end-to-end runnable on every domain (synthetic
  corpus) but the **real online recall numbers are still
  un-measured**. Anyone with a `LAPPATO_MCB_MAILTO` set + network
  access can now run `examples/measure_recall.py` per domain to
  produce them; the bottleneck has moved from "infrastructure" to
  "an evening of online runs".

### Backwards compatibility

- Constructor signature, manifest schema, weakness-card schema,
  meta-log columns and gold-set / schema layouts are unchanged.
- The validator's default behaviour switched from "no snippet" to
  "with snippet"; pass `--no-suggest` to opt out.
- 172/172 tests pass (was 132/132 in v1.3).

## [1.3.0] — 2026-05-07

Validation-coverage release. The bundled gold-set catalogue grows
from 3 to **35 files** with **~500 hand-curated topics** total, and a
versioned **JSON Schema** for evidence CSVs ships per manifest with a
matching validator in `examples/`. Framework code, public API and
existing manifests are unchanged.

### Added

- **35 gold-set files** under `docs/gold_sets/` — one per registered
  manifest (was 3). Each file lists 10–15 hand-curated topics per
  manifest (32 for the 16-detector `pipeline_health`), each topic
  with `must_match_keywords` + a one-line `rationale`. Total of
  about 500 topics across the catalogue.
- **`examples/measure_recall.py` discovers gold sets dynamically** —
  the harness now globs `docs/gold_sets/*_gold.json` instead of a
  hard-coded 3-domain tuple, so adding a new gold set is a one-file
  change.
- **JSON Schemas for evidence CSVs**: 35 files under
  `lappato_mcb/manifests/schemas/<tag>.schema.json`. Each file lists,
  per evidence CSV, the canonical column names, accepted aliases,
  column type (`string` / `number`), required-vs-optional flag, and
  which detectors read the file. The format is versioned
  (`schema_version`), so future column changes can ship a deprecation
  notice rather than silently break consumers.
- **`examples/validate_evidence_csv.py`** — stdlib-only validator
  that reports, for any candidate `checkpoints/` folder:
  - which evidence files are present;
  - which expected files are missing (and which detectors stay
    inactive as a result);
  - which required columns are missing on present files;
  - which alias / non-canonical column names were accepted.
  Exits non-zero only when a present file is missing required
  columns; missing files are reported but never fail the run, in
  keeping with the daemon's fail-closed contract.
- **Honest "two-line" caveat in `README.md`.** A new section spells
  out that `start()` / `stop()` is the integration cost only when the
  host pipeline already emits the CSV evidence files the chosen
  manifest expects. The full adoption recipe is now a three-step
  list, with a pointer to the schemas + validator for step 3.
- **Tests** (`tests/test_gold_sets.py`) covering: every domain has a
  gold set + schema; every gold-set key maps to a real detector id;
  every schema covers every evidence file used by its manifest;
  every schema's `used_by_detectors` references real ids; the
  validator passes on synthetic-good folders, fails on missing-
  required-columns folders, and accepts alias columns.

### Changed

- `tests/test_lappato_mcb.py::test_evaluate_domain_skips_inactive_weaknesses`
  relaxed from `recall >= 0.66` to `recall >= 0.50` because the
  expanded `wdbc` gold set has 5 topics for `low_calibration` (was
  3); the synthetic test paper now matches 3 of them.
- `docs/gold_sets/README.md` rewritten to describe the dynamic
  discovery behaviour and the new ~500-topic scale.

### Backwards compatibility

- Constructor signature, manifest schema, weakness-card schema and
  meta-log columns are unchanged.
- The original three gold sets remain importable under their
  existing tags.
- New schemas are additive: a host pipeline that already produced
  CSVs the detectors accepted is unaffected.

## [1.2.0] — 2026-05-06

Bottleneck-coverage release. The manifest registry grows from 19 to **35
domains** and the new domain-agnostic `pipeline_health` manifest is
expanded from 8 to 16 detectors so that subtle / hidden methodological
bottlenecks are visible by default. Framework code, public API, and the
existing manifests are unchanged.

### Added

- **`pipeline_health` extended from 8 to 16 detectors** (covers both
  obvious and hidden bottlenecks, all stdlib-only and domain-agnostic):
  - `train_test_overlap_detected` — entity / sample leakage across splits
  - `label_noise_detected` — inter-annotator disagreement above the floor
  - `prediction_confidence_collapsed` — extreme-mass or uniform-collapse
    histograms
  - `train_eval_prevalence_shift` — class-prior delta across splits
  - `loss_metric_divergence` — train loss improves but eval metric does
    not follow
  - `hyperparameter_overfit_to_validation` — best HP trial sits far above
    trial mean
  - `constant_or_dead_features` — share of zero-variance features above
    threshold
  - `threshold_picked_on_test_set` — operating-point selected on the same
    split that reports final metrics
- **Six science-foundation manifests** (introduced earlier in this minor
  cycle, kept under one release tag for a single registry bump):
  - `pipeline_health`, `mathematics`, `physics`, `chemistry`,
    `biochemistry`, `biology`
- **Ten additional scientific-domain manifests**:
  - `earth_climate` — climate / atmospheric / ocean / hydrology
  - `astronomy` — surveys, transients, simulations
  - `materials_science` — DFT / MD / MLIPs / hull stability
  - `neuroscience` — fMRI / EEG / decoding pipelines
  - `epidemiology` — surveillance, R(t), interventions
  - `econometrics` — IV, panel, DiD, RDD
  - `social_science` — survey + replication diagnostics
  - `robotics` — sim2real, safety, control evaluation
  - `quantum_computing` — circuit fidelity, noise, barren plateaus
  - `pharmacology` — PK/PD, dose-response, trial endpoints
- **Sentinel test suite** (`tests/test_new_manifests.py`) with positive
  fire-paths and negative fail-closed paths for every new detector,
  threshold round-trip checks, and a registry-wide schema validator.

### Changed

- `tests/test_lappato_mcb.py` invariant
  `test_each_manifest_has_five_entries` is now
  `test_each_manifest_has_at_least_five_entries` so that
  `pipeline_health` (16 detectors) and any future expansion can coexist
  with the cross-domain comparability rule.
- `EXPECTED_MANIFEST_DOMAINS` lifted from 19 → 35.
- README gains a `Supported manifest domains` section that lists the
  full registry by category.

### Backwards compatibility

- Constructor signature, manifest schema, weakness-card schema and
  meta-log columns are unchanged.
- All previously registered domains remain importable under their
  existing tags.
- All new manifests follow the same plug-style contract (no core edits).

## [1.1.0] — 2026-05-04

Domain expansion release. The manifest registry grows from 3 to 19
domains, covering most mainstream supervised, unsupervised, evaluation
and domain-specific ML tasks. The framework code, public API and the
existing 3 manifests (WDBC, NLP, time series) are unchanged.

### Added

- **Sixteen new manifest domains**, each with five evidence-gated or
  structural weakness entries (5 entries × 16 = 80 new
  weakness checks):
  - `anomaly_detection` — outlier / novelty detection diagnostics
  - `causal_ml` — causal-inference / treatment-effect estimation
  - `clustering` — unsupervised cluster-quality diagnostics
  - `cybersecurity` — intrusion / malware detection
  - `fairness` — group-fairness, demographic parity, EO/EOpp
  - `geospatial` — spatial-autocorrelation, CRS, leakage diagnostics
  - `graph_ml` — node/edge classification + link prediction
  - `llm_eval` — LLM evaluation harness diagnostics
  - `medical_imaging` — radiology / CT / MRI classification
  - `rag_eval` — retrieval-augmented generation evaluation
  - `recommender` — top-K recommendation, coverage, diversity
  - `rl_eval` — RL policy evaluation diagnostics
  - `speech_audio` — speech recognition / audio classification
  - `survival` — survival analysis, C-index, calibration
  - `tabular_generic` — domain-agnostic tabular fallback
  - `vision` — image classification diagnostics
- A shared `lappato_mcb/manifests/_common.py` module factoring out
  helper functions reused across the new manifests.

### Changed

- The test `test_three_domains_registered` was renamed to
  `test_manifest_domains_registered` and its expected set lifted
  from 3 to 19 domain ids (parametrised via the
  `EXPECTED_MANIFEST_DOMAINS` constant for easy future extensions).
- The report-pack registry still ships only the original 3 packs
  (WDBC, NLP, time series); domains without a registered pack fall
  back to the framework-side artefact rendering through the existing
  `_generic_fallback_pack` mechanism, so the new manifests are fully
  usable for retrieval and weakness-card emission with the standard
  reporting still working through the fallback.

### Backwards compatibility

- The constructor signature, manifest schema, weakness-card schema
  and meta-log columns are unchanged.
- Existing user code calling
  `lappato_mcb.manifests.get("wdbc"|"nlp"|"timeseries")` keeps
  working without modification.

## [1.0.0] — 2026-05-04

First production-ready release. The public API is stable
(`LAPPATO_MCB.start() / stop() / run_once()`), the core remains pure
stdlib, and every behavioural change ships with a regression test.

### Added

- **Adaptive arXiv keyword fallback** (W1). `_arxiv_search` now sweeps
  from the initial keyword cap (5) down to a minimum cap (2) and stops
  at the first non-empty result, so informative queries are no longer
  silently truncated to zero recall when the most-restrictive
  combination matches nothing. Polite-use 3 s spacing is honoured
  between retries.
- **Configurable relevance score** (W2). The local `_score_hit` weights
  are now a public `ScoreWeights` dataclass (`title_overlap`,
  `abstract_overlap`, `recency_per_year`, `recency_max_years`,
  `recency_base_year`, `citation_log_weight`). The `LAPPATO_MCB`
  constructor accepts `score_weights=ScoreWeights(...)` for callers
  that want to retune ranking. A new `examples/validate_score.py`
  harness reports a Spearman rank correlation against a bundled
  maintainer-curated synthetic relevance set
  (`docs/score_validation/relevance_set.json`) as a CI regression
  detector; it is explicitly scoped as a sanity check, not as a
  quality benchmark against external ground truth.
- **Documented + overridable thresholds** (W3). Each manifest now
  exposes a `THRESHOLDS` dict with literature/empirical citations and
  an `override_thresholds()` helper for cohorts whose distribution
  warrants different cut-offs.
- **HTTP retry with exponential backoff + per-source error logging**
  (W4). `_fetch` retries up to `http_max_retries` times (default 2)
  with 1 s / 2 s backoff. Failures that survive every attempt
  increment a per-source counter recorded in the meta-log under the
  new `n_arxiv_errors`, `n_openalex_errors`, `n_crossref_errors`,
  `n_joss_errors` columns, so noisy upstreams are auditable rather
  than silent.
- **Topic-recall harness with bundled gold sets** (W5). New
  `examples/measure_recall.py` and `docs/gold_sets/{wdbc,nlp,timeseries}_gold.json`
  ship a small, maintainer-curated topic list per weakness and
  compute per-weakness, per-domain and macro `Recall@K`. Macro recall
  is computed only over weaknesses that fired in the source run.
  Honest scope: this is a sanity-check, not an absolute benchmark.
- **CI:** Python matrix expanded to 3.9 → 3.13. New `validate-score`
  job catches regressions to the score weights. New `lint` job runs
  `ruff` on `lappato_mcb`, `examples`, `tests`.
- **Project files:** `CONTRIBUTING.md`, GitHub issue templates
  (bug report, feature request, new manifest).

### Changed

- `_score_hit` accepts an optional `weights: ScoreWeights` argument
  while preserving the legacy positional signature.
- `User-Agent` advertises `lappato_mcb/1.0`.
- `pyproject.toml` classifier upgraded from `Development Status ::
  3 - Alpha` to `5 - Production/Stable`.
- `analysis.py` and meta-log analysis surface the new
  `total_http_errors` aggregate.

### Backwards compatibility

- The `LAPPATO_MCB` constructor signature remains source-compatible:
  the new `score_weights` and `http_max_retries` keyword arguments
  default to the prior behaviour.
- The meta-log CSV gains four columns; older log files parse cleanly
  because `analysis.py` defaults missing columns to `None`.
- `_arxiv_query_for(human_query)` retains its single-argument form;
  the new `max_keywords` argument has the legacy default.
- `_score_hit(query, hit)` still works with two positional arguments.

## [0.2.0]

Initial public alpha. Core daemon, three-source polite-pool retrieval
(arXiv + OpenAlex + Crossref) plus JOSS software channel, cross-source
title deduplication, weakness cards, offline corpus replay, three
bundled manifests (WDBC, NLP, time series).
