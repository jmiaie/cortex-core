# Bench results

Recorded 2026-11-22 on Python 3.13.18 with `locus-rag` 1.2.0 and `ompa` 1.1.1. Reproduce with:

```bash
python -m pip install -r requirements-local-brains.txt      # Locus + OMPA
python -m cortex.bench --engines both                       # synthetic corpus
python -m cortex.bench --corpus stdlib --engines real       # real-text corpus
```

Accuracy is deterministic for a given Python version. Latency is wall-clock on one machine; on the synthetic corpus it is around 1 ms per query and differences between rows are noise.

## The two corpora

| | synthetic | stdlib |
|---|---|---|
| What it is | 58 one-line templated items (`bench.synthetic`) | The Python standard library's docstrings, one document per module (`bench.stdlib_docs`): 125 documents, about 550,000 characters |
| Queries | 34, in four templates | 519: up to four per module, plus 30 off-topic queries that have no right answer |
| Right answers per query | Up to ten | One (the module the query was drawn from), or none |
| Good for | Checking that adapters and routing work end to end | Measuring whether the gate's signal means anything |
| Not good for | Anything about scores: most of its results are exact ties | Multi-answer queries; the text changes with the Python version |

Neither is the owner's data. Do not quote any number here as Locus, OMPA or cortex accuracy.

## Synthetic corpus

### Stub engines

Three in-memory `CorpusBrain`s (vault / kg / docs) doing substring term counts. **These are not retrieval engines.** The table shows that routing changes outcomes when brains hold different slices of the corpus.

| config | P@5 | R@5 | MRR | escalation rate |
|---|---|---|---|---|
| gate_auto | 0.618 | 0.803 | 1.000 | 1.0 |
| gate_off (fan out to all) | 0.618 | 0.803 | 1.000 | 0.0 |
| gate_off_single (vault only) | 0.682 | 0.704 | 0.771 | 0.0 |
| always_escalate | 0.618 | 0.803 | 1.000 | 1.0 |
| never_escalate | 0.529 | 0.347 | 0.765 | 0.0 |

The three cross-referenced rows were 0.565 / 0.763 / 0.873 before consensus ranked origins by how the brains scored them; see "Confidence and ranking after escalation".

### Real engines

`LocusEngineBrain` (default BM25 mode) and `OmpaEngineBrain` (keyword search: `sentence-transformers` is not installed, so OMPA's semantic index is off). The corpus is written out as a markdown vault, one file per item; both engines read that same vault.

| config | P@5 | R@5 | MRR | escalation rate |
|---|---|---|---|---|
| gate_auto | 0.706 | 0.798 | 0.788 | 1.0 |
| gate_off (fan out to both) | 0.706 | 0.798 | 0.788 | 0.0 |
| single_locus | 0.706 | 0.798 | 0.788 | 0.0 |
| single_ompa | 0.706 | 0.798 | 0.788 | 0.0 |
| always_escalate | 0.706 | 0.798 | 0.788 | 1.0 |
| never_escalate | 0.706 | 0.798 | 0.788 | 0.0 |

Per intent (identical for every config):

| intent | n | P@5 | R@5 | MRR |
|---|---|---|---|---|
| factual | 10 | 0.8 | 1.0 | 1.0 |
| relational | 8 | 0.9 | 0.917 | 1.0 |
| synthesis | 8 | 1.0 | 0.726 | 1.0 |
| conceptual | 8 | 0.1 | 0.5 | 0.1 |

### What the synthetic tables show

1. **The adapters work end to end against the real packages.** Both engines index and search the vault, report the same origin for the same file, corroborate each other in consensus, and resolve through the trust policy.
2. **Every real-engine config scores the same, because the two engines find the same relevant files.** In this setup both are lexical rankers over one vault. For 28 of the 34 queries every config returns the same top-5 set; for the other 6 they differ only in which of several tied, equally relevant files makes the cut. On every query the number of relevant hits and the rank of the first one are the same across configs. Routing therefore cannot change accuracy here.
3. **`gate_auto` escalates on every query, on both stacks.** Almost every first tier on this corpus is an exact tie or a near-tie, so there is never a clear winner to stop on. On this corpus the default gate is indistinguishable from `always_escalate`.
4. **Conceptual queries are weak (MRR 0.1).** "tell me about companyNNN" should return `docs/companyNNN.md`; both engines rank the shorter `kg/` and `people/` files that mention the company above it. That is BM25 length normalization meeting a templated corpus, and it is a corpus artifact as much as an engine result.

## Real-text corpus (stdlib), real engines

489 answerable queries. Query sets: `name` (the module's name), `synopsis` (the first line of its docstring), `words2` (two words from that line), `body3` (three words from the body).

| config | P@5 | R@5 | MRR | escalation rate |
|---|---|---|---|---|
| gate_auto | 0.304 | 0.965 | 0.889 | 0.853 |
| gate_off (fan out to both) | 0.301 | 0.965 | 0.889 | 0.0 |
| single_locus | 0.362 | 0.945 | 0.886 | 0.0 |
| single_ompa | 0.301 | 0.965 | 0.894 | 0.0 |
| always_escalate | 0.301 | 0.965 | 0.889 | 1.0 |
| never_escalate | 0.362 | 0.945 | 0.886 | 0.0 |

With one right document per query, R@5 is the share of queries whose right document is in the top five. Here the engines differ a little: calling both finds the right document for 2 more queries in 100 than Locus alone. It also takes two to four times as long as one engine (a few milliseconds against one or two; the absolute figures vary from run to run). This is the first table in this file where routing has anything to trade.

## The gate's escalate-or-stop decision

> The tables in this section and the next were measured before match strength existed (see "Match strength" below for what changed). To reproduce them, add `--no-match-strength` to `cortex bench`.

After the first tier of brains answers, the gate either stops or escalates (calls the remaining brains and cross-references). It decides from one number in [0, 1], `Response.gate_signal`.

### What was wrong

The signal was a margin over fused RRF scores. Those depend only on rank, so the signal was 0.0164 for any first tier with two or more results and 1.0 for one, whatever the engines returned. The gate escalated on result count, and `tau_low` / `tau_high` did nothing between those two values.

### What it is now

From `cortex.router.evidence`:

1. Each brain's scores are rescaled so its best hit is 1.
2. A hit's support is that rescaled score times the brain's declared competence for the query's intent.
3. Brains that share a lineage (views of one corpus) are merged: a file keeps the best support any of them gives it.
4. The signal is the margin between the best-supported file and its runner-up. If there is no second file, the runner-up is the most an unreturned file could score: nothing if the brain had no more matches, the lowest score it returned if its list was cut off at the limit.
5. Across lineages, the largest margin counts. A second brain over different content never lowers the first one's signal.
6. The signal is set to zero, whatever the margin, when the first tier must not be accepted on its own:
   - a first-tier brain's best result is not first-party content (a trust tier less trusted than `internal`);
   - a first-tier brain failed;
   - the first tier's results contradict each other across sources.

   Escalation is what brings in corroboration and conflict detection, so none of these may skip it. They hold at any threshold above zero.

### Does the signal tell a right first-tier answer from a wrong one?

Real-text corpus, real engines, all 519 queries. The first tier's top result is correct on 413. AUC is the chance that a correct answer gets a higher signal than a wrong one (0.5 is chance).

| | before (rank-only) | now |
|---|---|---|
| AUC | 0.57 | 0.83 |
| Distinct values the signal takes | 3 | 448 |

What each threshold does now. A stop is a query answered from the first tier alone.

| `tau_low` | stops | of those, top result wrong | escalations | escalations missed | escalations wasted |
|---|---|---|---|---|---|
| 0.30 | 270 (52%) | 15 | 226 | 1 | 215 |
| 0.40 | 195 (38%) | 7 | 300 | 0 | 288 |
| 0.50 | 118 (23%) | 4 | 375 | 0 | 363 |
| **0.60 (default)** | 75 (14%) | 3 | 417 | 0 | 405 |
| 0.70 | 60 (12%) | 3 | 432 | 0 | 420 |
| 0.80 | 55 (11%) | 3 | 437 | 0 | 425 |

The stop columns cover all 519 queries and come from the signal alone. The escalation columns come from the escalation audit (`cortex.bench.audit`) over the 489 answerable ones: *missed* means escalating would have given a better answer and the gate stopped; *wasted* means the gate escalated and the answer did not improve. Escalating improves the answer on 12 of the 489 and makes it worse on 3.

The old signal had one operating point: 62 stops, 3 of them wrong, 430 escalations, 0 missed, 418 wasted.

### What this establishes

- **The mechanism is fixed.** The signal follows what the engines return, and the thresholds move the decision.
- **At the default threshold the gate stops a little more often than before on real text:** 75 of 519 queries against 62, and 53 of them are the same queries. Of the 75, 53 are a brain's only match and 22 are a clear winner among several. The default is deliberately conservative.
- **The thresholds now buy something.** At `tau_low = 0.4` the gate skips 117 more escalations than at 0.6 and misses none. The old signal offered no such choice.
- **Stops are much more reliable than first-tier answers in general.** At the default, 3 of 75 stops have a wrong top result, against 106 of 519 overall.
- **All 3 wrong stops at the default are off-topic queries.** A document that happens to share a word with the query is the brain's only match (2 of them) or far outscores the rest (1).
- **On the synthetic stub bench the 10 missed escalations are gone** (24 of 34 escalated before, 34 of 34 now). Those were sole hits from a brain with competence 0.5 for the intent, which the old signal scored 1.0.

### What it does not establish

- **That 0.6 is the right default.** It is the gate's existing bar for trusting one brain alone, not a fitted value. On this corpus 0.4 is cheaper and loses nothing, but that rests on 12 queries where escalation helps, one engine pairing, and single-answer queries.
- **How it behaves when several files are equally right.** Two near-equal top hits read as a near-tie and escalate, even when both are correct. Every factual query on the synthetic corpus is like this.
- **Anything about dense engines.** Scores in a narrow band (cosine similarity around 0.8) give small margins and escalate almost always. OMPA's semantic index was not installed for any run here.

### Known limits of the signal

- **Rescaling cannot see how strong a match is** (addressed by match strength, below, for brains that match words). Rescaling to a brain's own best score is what makes engines comparable, and it hides the difference between a strong match and a weak one that merely beats the rest. That was the cause of the 3 wrong stops.
- **It depends on `limit`.** A brain that fills its limit may have had more, so a list of one from `limit=1` is never a confident answer and always escalates.
- **Content outside the trust policy is never trusted alone.** A vault whose paths match no trust rule is `untrusted`, so every answer from it is cross-referenced. Add trust rules for first-party folders to let the gate stop on them.
- **Thresholds set for the old signal mean something else now.** A config that pinned `tau_low = 0.10` used to escalate on every multi-result answer. It now escalates only when the margin is under 0.10: 112 of 489 on the real-text bench, missing 3 of the 12 that needed it. Revisit any explicit thresholds.
- **The conflict rule acts on less than the detector reports.** It counts only a relation that holds one value at a time, stated differently by two sources. The regex detector also lists differences on many-valued relations ("is a", "founded", "invested in") and inside a single document; those are reported and not acted on. On the real-text bench the rule fires on no answer. An earlier version that acted on every reported difference zeroed the confidence of 25 of 519 answers, 17 of them correct.

## Confidence and ranking after escalation

When the gate escalates, `consensus` merges every brain's results into one ranking and reports a confidence with it.

### What was wrong

Consensus scored an origin only by *which* brains found it. Origins found by the same brains tied, kept the first brain's order, and reported a confidence of exactly 0.5. How highly a brain scored a hit did not count.

### What it is now

An origin's score is its support, the same quantity the gate reads: each brain's score for it rescaled to that brain's best hit, times the brain's competence for the intent. Brains of one lineage contribute their best; independent lineages add a damped bonus, as before. Origins are ranked by that, and the confidence is the margin between the best-supported origin and its runner-up, with two rules:

- If a brain's list was cut off at the result limit, an origin it did not return could score as high as the lowest one it did, and the runner-up is at least that.
- If another source contradicts the top result, the confidence is zero. Only a fact that holds one value at a time can be contradicted (who someone works for); "X is a library" and "X is a wrapper" are both fine.

This is the same kind of number as the gate signal, not the same number. The gate takes the largest margin within any one lineage, because brains over different content are complementary. Consensus has to put every origin in one ranking, so two brains over different content that each have a clear winner give a high gate signal and a consensus confidence near zero: their winners tie for first.

**The tokenizer was tried three ways** (stdlib natural-and-noisy set, seed 0, strength on; each row changes only the term extraction):

| term extraction | top result right after escalation | answers made worse by escalation |
|---|---|---|
| the first suffix list | 223 | 45 |
| plural, `-ied` and doubled-consonant rules (the second stemmer) | 221 | 47 |
| plus `-ated`/`-ating` (shipped) | 222 | 47 |
| plus identifiers split into words (`parse_json`, `parseJson`; **not shipped**) | 214 | 57 |

Splitting identifiers looked right (a query for "parse json" scored 0 against `parse_json`) and was worse: 8 fewer right answers after escalation and 10 more answers made worse. Differences of one or two between the first three rows are noise on one corpus; the last is not, but it was measured once and its cause was not investigated. It stays out, a test records the decision, and a query that names an identifier whole still matches it whole.

### Measured

Every query escalated (`always_escalate`), real engines unless noted.

| | before | now |
|---|---|---|
| Real text: AUC of the confidence for a correct top result | 0.57 | 0.84 |
| Real text: distinct confidence values over 519 queries | 4 | 439 |
| Real text: top result correct (489 answerable) | 413 | 412 |
| Real text: MRR over the full merged list | 0.891 | 0.890 |
| Synthetic, stub engines: MRR | 0.873 | 1.000 |
| Synthetic, stub engines: R@5 | 0.763 | 0.803 |

- **The confidence now carries information.** Before, it was one of four values and close to chance. Of the 75 real-text answers reported at 0.6 or above, 2 have a wrong top result. Three answers report exactly zero (exact ties), none of them correct.
- **With `limit=1` every escalated answer reports zero confidence.** One result from a list that was cut off has nothing to compare with. The same holds for the gate signal.
- **Ranking on real text is a wash, and structurally so.** Within one lineage the top result is always the top hit of whichever brain declares the higher competence for the intent. Escalating now improves 12 answers and worsens 3, where it improved 10 and worsened none. The 3 are "ambiguous" queries, where OMPA's declared 0.75 outranks Locus's 0.70 with a wrong document.
- **The synthetic MRR of 1.000 is fragile.** All of the gain is 7 conceptual queries: the `docs` stub's only hit now gets that brain's full declared competence (0.9) and outranks a `kg/` file that two brains returned. With that competence at 0.75 the figure is 0.885. The R@5 gain does not depend on it.
- **Plain rank fusion (RRF) ranks slightly better on real text**: MRR 0.897 against 0.890; the difference in top results (417 against 412) is within noise. Two engines over one vault agreeing on a rank is evidence about retrieval even though it is not independent corroboration, and taking the best support within a lineage discards it. Not addressed here; `docs/NEXT.md` has the candidate fix.

### Known limits

- **A brain's only hit gets its full competence, however weak the match** (for the gate's decision, addressed by match strength, below, for brains that match words; the ranking is not). Rescaling to the brain's own best score hides how strong that best is, so a highly rated brain with one marginal hit outranks another brain's clear answer.
- **Hits with scores of zero or below carry no support.** They are kept, at the bottom. A brain that reports unscored or negative-scored hits is ranked after every scored hit.
- **A brain that failed does not lower the confidence.** `brain_outcomes` records it.

## Agreement within a lineage

Brains that share a lineage (two engines over one vault) are not independent, so consensus never added their supports up: an origin kept the *best* support any of them gave it. That made the top result after escalation always the more competent engine's own top hit, and a second engine ranking the same document highly counted for nothing (the "ranking on real text is a wash" finding above; the tables above this section were measured before this change). Now the origin gets the best support plus half the mean of what the lineage's other brains give it, a brain that did not return it counting as zero (`consensus.LINEAGE_AGREEMENT`). A lineage with one brain, and brains in different lineages or none, are unchanged.

### What was tried

Seven query sets, real engines, every query escalated; top result right:

| Rule within a lineage | stdlib seed 0 / 1 / 2 (of 519) | stdlib natural seed 0 / 1 (of 395) | third-party (of 945) | third-party natural (of 722) |
|---|---|---|---|---|
| best only (before) | 412 / 394 / 385 | 221 / 229 | 661 | 224 |
| plain rank fusion (RRF) | 417 / 392 / 386 | 230 / 230 | 659 | 270 |
| mean of those that returned it | 405 / 388 / 381 | 212 / 208 | 662 | 178 |
| mean over the lineage (missing = 0) | 416 / 398 / 390 | 229 / 226 | 670 | 258 |
| **best + half the mean of the others (shipped)** | 414 / 400 / 389 | 228 / 228 | 669 | 259 |

The mean over the lineage scored the same here in total (2,587 right over the seven sets for both; higher on four sets, lower on three) and looked much better on the confidence (AUC 0.64 → 0.81 on one set). It was not shipped: an independent hold-out review (8,565 queries: 7,862 generated over man pages, Debian descriptions, PyPI READMEs, other packages' docstrings and the stdlib, 508 from our own generated set, and 195 hand-written ones with labels of the reviewer's own) did **not** reproduce the confidence gain (+0.007 on generated sets, interval −0.003 to +0.018; −0.04 on the hand-written ones) and found the mean reports zero confidence for 21% of answerable queries against 9% before.

### What the hold-out showed for the shipped rule

- **Top result right: about 2 more per 100 queries** (+162 of 8,565, interval +1.5 to +2.3 per 100; 249 answers better, 87 worse). On the 195 hand-written queries: +5, 7 better and 2 worse (interval 0.0 to +5.7, so not established on its own).
- **Where the gain is:** when one engine ranks the right document first and the other ranks it lower (771 queries: 326 → 502 right), and when both return it but neither first.
- **Where it costs:** when one engine ranks the right document first and the other does not return it at all (273 queries: 81 → 45 right). A document only one engine finds now ranks lower against one both found. The balance is positive because engines over one vault more often disagree on the order than on whether a document is there; engines with less overlapping coverage would shift it, and that was not tested.
- **Escalation now changes more answers, both ways.** On the stdlib bench's own queries it improves more first-tier answers than before (12 → 20, 9 → 22, 13 → 25 on seeds 0 to 2) and worsens a few more (3 → 8, 3 → 5, 3 → 4).
- **The confidence is not claimed to be better.** It is still a margin in [0, 1], zero on an exact tie and on a contested top.

### What a post-build review found

- **The floor for cut-off lists was unsound with agreement** (fixed). When a list is cut at the result limit, the runner-up is at least what an origin that list did not return could score. That bound ignored the agreement bonus: two cut-off engines of one lineage can both hide the same origin. Example (competence 0.5 each): reported confidence 0.35, with the full lists 0.15. The bound now includes the bonus, and also covers a returned origin that a cut-off engine left out; tests check the cut-off confidence never exceeds the full-list one (the old bound failed 3,025 of 20,000 random cases, the new one none). On the stdlib bench the ranking is unchanged and the confidence separates right from wrong as before (AUC 0.84 → 0.85 on generated queries, 0.77 → 0.78 on natural ones, seed 0).
- **A weak engine in a lineage has a say, and consensus does not check trust.** An engine over the same content can lift an origin by up to half its own support, and one that answers with unrelated hits halves the bonus the others earn (it counts among "the others" and gives zero). Not capped: declare a shared lineage only for engines you would want heard.
- **The gate and consensus now differ within a lineage.** The gate (`router.evidence`) still reads the best support among a lineage's brains; consensus adds the agreement bonus. So the gate can stop on a first-tier winner that consensus, had it run, would have ranked second. Left as is: the gate's thresholds were measured with its current signal, and changing it is a separate measured change.
- The implementation gives the same ranking and confidence as the measured prototype on every router-shaped input tried (16,152 cases, 0 differences).

### What it does not establish

Two engines (Locus and OMPA in keyword mode), one kind of overlap. Not tested: engines that match meaning, more than two engines in a lineage (the rule is defined for them: the bonus is the mean of the others), and query sets labelled by someone outside this project. Telemetry events are schema version 4 from this change: after escalation the ranking and `raw_confidence` differ from version 3 wherever two brains of one lineage answered, so a calibrator fitted on earlier events is stale.

## Match strength

The gate reads a hit's score only relative to its brain's best hit, which hides how strong that best hit is: a document that shares one word with an off-topic query, when it is the brain's only match, has a rescaled score of 1 and gets the brain's full competence. A hit's *strength* (`Result.strength`, in [0, 1]) is the share of the query's terms its text contains (`cortex.fusion.strength`). A brain can report it; the real engines (`LocusEngineBrain`, `OmpaEngineBrain`) declare `match_strength = "lexical"` and the router measures it for them. The gate scales the margin between its winner and runner-up by the *winner's* strength. That is all it does: **consensus ranking and the confidence after escalation do not use it**, so what escalation returns is exactly what it returned before. It is on by default, off with `[gate] match_strength = false` (or `--no-match-strength` here), or per brain with `match_strength = "none"`. Off, nothing is measured.

### What was tried, and what was kept

Three designs, and one thing that was built, measured, and removed.

| Third-party corpus, natural and noisy queries (722 queries; not shipped, see below) | AUC of the gate signal | stops at `tau_low = 0.4` | wrong stops among them |
|---|---|---|---|
| no strength | 0.752 | 90 | 12 |
| strength in every hit's support | **0.646** | 75 | **29** |
| winner's strength scales the margin (shipped) | 0.740 | 26 | 2 |

- **Strength in every hit's support** looked best on the bench's own queries and is worse than doing nothing on natural-language ones: weighting the runner-up made a winner look clearer than it was whenever the right document contained fewer of the query's words than a wrong one. Not shipped.
- **The gate: scale the margin by the winner's strength.** Strength is at most 1, so the decision can only move one way: no query that escalated without it stops with it (a test pins this on real engines). The number reported can differ the other way in one case: when the first tier contradicts itself the signal is zeroed only if the gate would otherwise stop, which strength can prevent; both escalate.
- **Consensus ranking by strength was built, measured, and removed.** On queries drawn from the documents' words it helped (the top result after escalation was right 412 → 422 times of 519 on the stdlib bench, 661 → 691 of 945 on the third-party one). An independent review then measured it on about 12,500 queries over six corpora (stdlib, other packages' docstrings, PyPI READMEs, man pages, Debian package descriptions, translated catalogues) and found three things. It lowered the ranking after escalation on queries with one rare word and two generic ones, in all 9 corpus-and-seed runs (7.9 to 15.7 fewer right per 100; pooled interval 9.4 to 13.4), because a text holding the generic words counts as a good match however little it says. On 85 hand-written stdlib queries it made 6 answers worse and none better. And its gain changed sign with the unit of text strength is measured on: measured on full documents rather than the short excerpt OMPA returns, or with OMPA left unscaled, the natural-query result was 9 to 39 fewer right. It also let a page stuffed with the query's words rank itself first. With the gate's use alone, the review found escalated answers identical to not using strength on every set tried.
- **The terms.** A word is a run of letters and digits (an underscore does not end one, so `parse_json` is one term), reduced by a stemmer that joins the common English inflections and a short stop list; compatibility forms (full-width letters, ligatures) are folded first. Splitting identifiers into words was tried and was worse (stdlib natural set, seed 0: the top result after escalation, which was then still ranked by strength, 222 → 214 of 395, answers made worse by escalation 47 → 57); the cause was not investigated, and it is not done.

### Measured

Real engines, default `tau_low = 0.6`, strength off then on. The gate only: the top result after escalation is the same either way.

| Query set | stops | wrong stops | signal AUC |
|---|---|---|---|
| stdlib, the bench's own queries, seed 0 (519) | 75 → 70 | 3 → **0** | 0.83 → 0.88 |
| stdlib, seed 1 | 91 → 87 | 3 → **0** | 0.84 → 0.89 |
| stdlib, seed 2 | 75 → 71 | 3 → **0** | 0.85 → 0.90 |
| third-party docstrings, seed 0 (945; 242 modules) | 40 → 35 | 4 → **0** | 0.83 → 0.86 |
| third-party docstrings, seed 1 | 38 → 32 | 4 → **0** | 0.82 → 0.86 |
| stdlib, **natural and noisy queries** (`--queries natural`, 395) | 37 → 21 | 3 → **0** | 0.80 → 0.83 |
| stdlib, natural and noisy, seed 1 | 34 → 20 | 3 → **0** | 0.78 → 0.81 |
| third-party docstrings, natural and noisy queries (722; not shipped) | 10 → 1 | 4 → **0** | 0.75 → 0.74 |

Other thresholds on the bench's own queries (seed 0): `tau_low = 0.5` stops 118 with 4 wrong before, 109 with **0** wrong after; `0.4` stops 195 with 7 wrong before, 181 with 2 after.

**Read the wrong-stop column for what it is.** On the stdlib sets the wrong stops are the same three off-topic queries every time ("how to prune tomato plants", "wedding guest list seating", "board meeting minutes september"): a document that shares one word with them is the only hit. No answerable query ever stopped wrongly, so "3 → 0" is three events, and most of the AUC gain is those 30 off-topic queries (on answerable queries alone, seed 0 moves 0.861 → 0.874). The independent review's pool shows the same shape on a larger scale: at 0.6, wrong stops fall 182 → 3, of which 164 are off-topic queries (162 of them its construction of one shared rare word); on answerable queries they fall 18 → 3. Raising `tau_low` instead would not do it: at the same stop count the unscaled signal still stops wrongly about 140 times. About half of what the bench labels a wrong first-tier answer (53% on seed 0) contains every word of the query, so it is arguably not wrong; the labels come from the documents' own words, which leans towards anything that counts shared words.

### What it costs

- **Right stops are lost, and calls go up.** The review counted 516, 321 and 155 right answers no longer stopped on at `tau_low` 0.4, 0.5 and 0.6, concentrated in natural-language, typo, long and generic-word queries. On the stdlib natural set the gate stops on 21 queries at the default instead of 37 (36 instead of 71 at 0.5): a right first-tier answer that contains only half of what was asked for is no longer trusted alone. Escalation itself makes the answer worse than the first tier's alone on about a tenth of natural queries, with or without strength (42 of 395 on the stdlib natural set, 35 on seed 1, the same either way: the extra queries the gate now escalates were not among them). That is a separate finding.
- **For queries with one rare word and two generic ones the signal orders worse** (AUC 0.804 → 0.761 in the review): the generic words are found in many texts, so strength says little. Weighting terms by how rare they are fixed the ranking in the one corpus where the review tried it (141 right against 122 without strength and 102 as shipped); it was not tried for the gate, and the router has no corpus statistics to do it with. An engine that reports its own term coverage (BM25) would be the way; a brain can already set `Result.strength` itself.
- **A caller can force escalation.** Appending two off-topic words to 400 answerable stdlib queries took the stops from 46 to 1 (to 0 at four words); with strength off, 42 still stopped at four. Whoever controls the query text controls this cost, and the authorisation on `force_fanout` does not cover it. It costs calls.
- **It costs a tokenisation per result**, bounded (a query is cut at 2,000 characters, a hit's text at 20,000). Measured on the real engines: about 0.75 to 0.9 ms on top of a 0.64 to 1.8 ms Locus first-tier recall and 0.26 ms on top of 4.1 ms for OMPA; at `limit=100` about 15 ms on top of 2 ms for Locus. The worst case, 100 hits of 20,000 characters and a 2,000-character query, was about 0.3 s of CPU for one brain's call. Nothing is measured when `[gate] match_strength = false` or the brain's `match_strength` is `"none"`.

### What it does not establish

- **That the shipped default suits your queries.** Every query set here is drawn from the documents' own words, the natural set included (it is built from module names and synopsis words), and labelled by which document it came from, which flatters anything that counts shared words. The review's one independent check, 85 hand-written queries, was neutral for the gate (4 stops either way) and is the reason ranking was taken out. A deployment whose queries look like the escalation costs above can switch the gate's use off with `[gate] match_strength = false`.
- **The third-party corpus is not shipped.** It was the docstrings of 242 modules from packages installed where it was measured (`anyio`, `click`, `jsonschema`, `httpx2`, `mcp`, `pydantic`, `starlette`, `cryptography`, ...), built with the same generator as the stdlib one; it depends on what is installed, so the numbers cannot be reproduced exactly elsewhere. It exists to check that the choices (the stop-word list, the stemmer, scaling the winner only) were not fitted to the stdlib corpus alone; those were chosen on stdlib seed 0.
- **Two corpora and two engines are not many.** The three stdlib seeds differ only in which words are drawn; they are one corpus. Nothing here is a confidence interval.
- **The noisy queries' extra words are drawn from every document**, the right one included, so about one in twelve asks for words the right document does contain.
- **Anything about engines that match meaning.** Embedding-based hits may share no word with the query and are not measured (`match_strength` is off for them); a brain can still report its own strength.
- **Anything beyond English-like text.** Text written without spaces scores near zero and escalates; there are no synonyms; a word's inflections are joined only for common English endings.
- **One text unit per engine.** Strength is the share of the query's terms in the text the engine returns: a chunk of about 2,500 characters from Locus, a short excerpt of about 300 from OMPA. The same document can score differently through the two.
- **The strength of a result is read from its text,** which whoever can write into a store controls. For the gate it can only lower the signal, so stuffing a page with the query's words cannot buy a stop the score would not have. Consensus does not read it.

## How to read the metrics

- **"P@5" divides by the number of results returned, not by 5** (`bench/metrics.py`). A config that returns two results, both relevant, scores 1.0. Compare P@5 only between rows that return the same number of results. This is why `single_locus` shows a higher P@5 than fan-out on the real-text corpus while finding fewer right documents.
- **On the synthetic corpus R@5 is near its ceiling.** Expected sets hold up to ten files and only five are returned, so the best possible R@5 is 0.916 overall. The real engines are at that ceiling for every intent except conceptual.
- **On the synthetic corpus top-5 membership is often a tie-break.** Many files have exactly equal scores across the rank 5/6 boundary (21 of 34 queries for Locus, 12 of 34 for OMPA).
- **The escalation audit only has power where escalating sometimes helps.** On the synthetic real-engine bench it never does (needed 0 of 34), so any gate that escalates is "wasting" and one that never escalates looks perfect. On the real-text corpus it helps 12 times in 489.

## What none of this shows

- **Retrieval quality on real data.** See "The two corpora".
- **Whether routing is worth its cost for the owner's vault.** That needs engines that disagree more than these do: OMPA with its semantic index, Locus hybrid mode over a vault with links and KG triples.
- **Stub vs real as a quality comparison.** The stub stack splits the corpus across three brains with different slices; the real stack gives two engines the whole vault. The rows share queries and metrics, not architecture.
