# LAPPATO_MCB — lista di lavoro unica

Unisce l'analisi competitiva del 24-12-2026 e l'analisi esterna in
`docs/analisi_competitiva/`. Tutti i casi controllati dell'analisi esterna sono
stati riprodotti con `docs/analisi_competitiva/replica.py` sul commit 4bc3624.
PyPI e DOI Zenodo sono rinviati per decisione.

Le voci sono in ordine propedeutico: ciascuna presuppone quelle prima.
Le voci 1–36 sono bloccanti. Le voci 37–40 sono studi che non bloccano lo
sviluppo. Ogni correzione di un detector richiede un test di regressione sul
caso osservato e un controllo di segno opposto.

## A. Fondamenta della correttezza

1. [x] **Soglie isolate per esecuzione.** Le soglie configurate valgono solo per
   l'audit che le riceve, senza stato globale condiviso.
   *Fatto quando:* ECE 0,08 con soglie 0,05 → 0,10 → 0,05 dà sì → no → sì, e due
   audit concorrenti con soglie diverse non si influenzano.
2. [x] **Validazione degli input prima del rilevamento.** Le colonne obbligatorie
   sono dichiarate per ogni file (oggi 16 specifiche su 148 non ne hanno). Si
   controllano i tipi su tutte le righe, i valori finiti e gli intervalli (per
   esempio probabilità in [0, 1]). Un file non valido non arriva ai detector.
   *Fatto quando:* il CSV `x,y` attiva 0 detector su 155 (oggi 6–7), anche nel
   daemon.
3. [x] **Esiti separati.** Gli esiti possibili sono: rilevato, superato, non
   applicabile (evidenza assente), input non valido, evidenza insufficiente,
   errore del detector, promemoria strutturale. Compaiono in report, card, CLI,
   MCP e GUI. I 38 promemoria strutturali stanno in una sezione propria.
4. [x] **Regole composite valutate dopo le elementari**, sugli esiti del ciclo
   corrente. Oggi `syndrome_composition` legge un insieme che nessun codice di
   produzione popola, quindi non scatta mai.

## B. Correzione dei detector

5. [x] **Squilibrio di classe per split.** Train 900/900 e test 100/100 oggi danno
   un rapporto 9:1, perché le righe di split diversi vengono sommate.
6. [x] **Confronti solo tra metriche omogenee.** L'AUC interna confrontata con
   l'accuracy esterna oggi produce un "calo" di 0,25. Metriche diverse devono
   dare l'esito "non confrontabile".
7. [x] **Alias di schema rispettati dai lettori.** In `timeseries per_horizon`
   l'alias RMSE è accettato dallo schema ma ignorato dal detector. Serve un test
   generale: ogni alias dichiarato viene letto.
8. [x] **Sovrapposizione train/test con entrambi i denominatori**, ID distinti e
   righe di test, con i conteggi.
9. [x] **Calibrazione.** Brier separato da ECE, decomposizione di Murphy
   (affidabilità, risoluzione, incertezza), curva di affidabilità con conteggi
   per bin, numero di bin dichiarato. Oggi Brier 0,25 con ECE 0 viene segnalato
   come problema di calibrazione.
10. [x] **Soglia decisionale.** Si misura il guadagno rispetto alla soglia corrente
    e si gestiscono i pareggi. Il classificatore perfetto non deve più essere
    segnalato. Avviso se la soglia è scelta sullo stesso insieme di test.
11. [x] **Drift.**
    - I file scritti dalla libreria sono rifiutati come evidenza da ogni
      detector; `cross_cycle_drift` legge `pipeline_metric_history.csv`,
      scritto dalla pipeline, invece del meta-log di LAPPATO.
    - Il test KS usa `n_reference` e `n_current` per un p-value asintotico;
      senza, il riepilogo dichiara che la significatività non è valutata.
    - Drift dei dati (`drift_detected`), drift del modello
      (`cross_cycle_drift`) e variazioni delle fonti bibliografiche (meta-log,
      mai evidenza) sono separati.
12. [x] **Sottogruppi e potenza.**
    - Denominatori per chiave: ogni sottogruppo è confrontato con il resto
      della propria chiave.
    - Correzione di Holm in `subgroup_disparity`, nei test PH per covariata
      (survival) e nel KS per feature (tabular_generic).
    - `underpowered_cohort` calcolato per split.
    - Nessuna affermazione sulla potenza ricavata dai soli conteggi.
13. [x] **Incertezza nei riepiloghi.** Intervalli di Wilson per le proporzioni,
    effect size dove sono calcolabili, metodo dichiarato. Fatto dove l'evidenza
    ha conteggi o valori ripetuti (seed, disaccordo, prevalenza, pendenza del
    drift, sottogruppi, bin di calibrazione, minoritaria per split). Le
    proporzioni su elenchi completi restano senza intervallo; le metriche
    fornite senza n (AUC esterna, gap accuracy/BAC) non ne possono avere.
14. [~] **Casi di controllo per ogni detector.** Ognuno dei 154 detector che leggono
    un CSV, e la regola composita, ha un caso positivo e uno negativo costruiti, eseguiti in CI.
    *Stato (2.3.0):* fatto per i 28 detector dei tre manifest `reviewed`
    (pipeline_health, tabular_generic, fairness), 69 casi in
    `tests/unit/manifests/test_controls.py`; scrivendoli sono state corrette le
    regole di 7 detector e la soglia di altri 2. Restano 126 detector nei 32
    manifest `experimental`, marcati come tali in card, log, operazioni e GUI.

## C. Letteratura e benchmark

15. [~] **Paper collegati a più debolezze.** Ogni paper è memorizzato una volta e
    collegato a tutte le debolezze pertinenti, indipendentemente dall'ordine.
    Le ritrattazioni sono riconciliate sull'intero ciclo. `harvest_complete`
    vale false se una ricerca fallisce.
    *Stato (2.3.0):* le debolezze rilevate sono servite prima dei promemoria,
    quindi un paper conteso va alla debolezza misurata; un hit sotto la soglia
    di copertura non consuma il paper per le altre debolezze. Il collegamento
    a più debolezze e `harvest_complete` su ricerca fallita non sono fatti.
16. **Benchmark di recall corretto.**
    - Le debolezze attive si leggono dal log del ciclo.
    - Ricerche vuote e fallite entrano nel denominatore.
    - Recall@K usa un vero taglio a K, con macro e micro media.
17. [x] **Corpus delle demo separato per origine**: record dai promemoria strutturali
    (oggi 288 su 319) e record dai detector, riportati in modo distinto.
    *Fatto (2.3.0):* campo `origin` in papers.jsonl e nel corpus; i promemoria
    sono cercati una volta per run tag (`[engine] reminder_search`); filtro di
    pertinenza `[screening] min_query_coverage`. I file demo del 2026-10-22 non
    hanno il campo.

## D. Competitività

18. [x] **Provenienza di ogni soglia nei 35 manifest** (oggi 4). La provenienza può
    essere una citazione, una convenzione dichiarata o una scelta empirica
    dichiarata. Una soglia senza fonte è marcata come tale nel report.
19. [x] **Input diretto da pandas e scikit-learn.** Gli evidence CSV si generano da
    `y_true`, `y_score`, split ed estimatore in memoria. Le librerie sono un
    extra opzionale, il nucleo resta solo libreria standard.
20. **Leakage secondo Kapoor e Narayanan (8 tipi), mappato sui detector:**
    - duplicati esatti e quasi duplicati tra split;
    - contaminazione temporale;
    - preprocessing applicato prima dello split.
21. **Analisi statica del codice per il leakage** con `ast`, su script e
    notebook, sui pattern di Yang et al. (ASE 2022).
22. **Problemi per singolo campione** con il confident learning, a partire dalle
    probabilità out-of-fold.
23. **Bundle di audit riproducibile.** Contiene versione della libreria, regole,
    soglie effettive, hash dei CSV, query e risposte di rete in cache. Un
    comando di replay verifica gli hash.
24. [~] **Raccomandazioni con fonti verificabili.** Nella card sono separate la fonte
    della soglia, la fonte del metodo e gli articoli suggeriti. Per ogni
    articolo c'è l'estratto dell'abstract con i termini che hanno prodotto la
    corrispondenza.
    *Stato (2.3.0):* la card separa le soglie con la loro provenienza
    (`thresholds`), i riferimenti di metodo curati e verificati
    (`method_references`, 26 pubblicazioni sui tre manifest `reviewed`) e gli
    articoli raccolti (`top_papers`, con `query_coverage` nelle righe dei
    paper). L'estratto dell'abstract con i termini corrispondenti manca.
25. **Protocollo sperimentale dalla card.** Comprende ipotesi, baseline,
    metrica e criterio di successo. Il confronto prima/dopo è appaiato su due
    run: McNemar, DeLong o Wilcoxon secondo la metrica.
26. **Mappatura su REFORMS (32 voci) e TRIPOD+AI (27 voci).** Il report di
    copertura elenca anche le voci non coperte.
27. **Esportazione BibTeX e RIS**, importabile in Zotero e Mendeley.
28. **Adattatore MLflow** in lettura di `mlruns/`, senza dipendenza
    obbligatoria. W&B è supportato tramite i suoi export CSV.
29. **Integrazione CI**: codice d'uscita legato a una soglia di severità, output
    SARIF e JUnit.
30. **Benchmark di retrieval esterno** su LitSearch (597 query): Recall@5,
    Recall@20, nDCG@10 e Precision@5 del BM25 attuale.
31. **Reranker semantico opzionale**, adottato solo se migliora la voce 30 in un
    test appaiato.
    *Stato (2.4.0):* implementato con modelli statici scaricabili a richiesta
    (`[semantic] rerank`, gate semantico, ranking ibrido del corpus), spento
    di default: la voce 30 non è stata fatta, quindi l'effetto sul ranking
    non è misurato.
32. [x] **Espansione tramite grafo delle citazioni** (riferimenti e citanti
    OpenAlex), con deduplicazione.
    *Fatto (2.4.0):* passata di espansione dopo la ricerca per parole chiave,
    con ricerca semantica OpenAlex e citation chasing (forward, backward,
    related) dai riferimenti curati; operazione `find_related_literature`;
    conteggio dei crediti. Misurata online su sei debolezze e giudicata
    dall'autore (README, sezione 9): pertinenti 26 su 27 articoli semantici,
    13 su 48 articoli da citazioni campionati. Manca un giudizio
    indipendente (voce 38).
33. **Fonti per l'apprendimento automatico**: DBLP e OpenReview.
34. **Manifest esterni come plugin** (entry point), con test di conformità allo
    schema.
35. **Tutorial di 10 minuti** su un progetto scikit-learn, con notebook eseguiti
    in CI.
36. **Documentazione dei limiti aggiornata** per ogni voce completata: README,
    CHANGELOG, tabella del determinismo.

## E. Studi non bloccanti

37. **Validazione esterna dei detector** su progetti reali con difetti
    annotati: precisione, sensibilità e falsi positivi per detector, con
    intervalli di confidenza.
38. **Studio di pertinenza in cieco** delle letture suggerite: due valutatori,
    kappa di Cohen.
39. **Studio controllato in più laboratori**: lavoro tradizionale, LAPPATO
    diagnostico, LAPPATO con letteratura.
40. **Misura dell'adozione senza telemetria**: riuso su nuovi progetti,
    permanenza a 30 e 90 giorni con sondaggio volontario, contributi esterni,
    motivi di abbandono.

## Non adottato

- **Telemetria d'uso.** È incompatibile con uno strumento offline e con la
  riservatezza dei dati di ricerca. Si usano solo sondaggi volontari (voce 40).
- **Sintesi testuale con LLM nel nucleo**, come fanno PaperQA2 e Asta. Romperebbe
  il determinismo e il vincolo della sola libreria standard. Un LLM esterno può
  fare la sintesi tramite il server MCP.
- **Integrazione diretta con le API di W&B e Zotero.** Sono servizi legati a un
  account. I formati file (CSV, BibTeX, RIS) coprono l'uso.
- **Eliminazione dei 38 promemoria strutturali.** Restano, ma separati dai
  rilevamenti (voce 3).
- **Le priorità "Altissima/Alta" assegnate ai concorrenti.** Non sono basate su
  una misura. L'ordine qui è dato dalle dipendenze tra le voci.

## Già presente

- Fail-closed su file assente ed eccezione del detector.
- Schemi per file con alias. La validazione è parziale: da completare con la
  voce 2.
- Card con `next_checks` e `success_criteria`. È una base per la voce 25, ma
  manca il confronto prima/dopo.
- Screening delle ritrattazioni, deduplicazione e corpus BM25.
- Replay offline deterministico, documentato e verificato.
- CLI, server MCP e GUI generati dallo stesso catalogo di operazioni.
- Documentazione in inglese.
