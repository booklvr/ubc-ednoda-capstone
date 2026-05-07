# Grammar Tagging

This document covers the grammar template system used to tag sentences with structural grammar labels — a prerequisite for the grammar-filtered sentence retrieval path in the ESL recommendation pipeline.

## Overview

`scripts/modeling/grammar_template.py` defines **29 structural grammar patterns** using spaCy's `DependencyMatcher`. Each pattern matches a sentence's dependency parse tree rather than surface keywords, so it captures syntactic structure regardless of the specific vocabulary used.

`scripts/modeling/check_grammar_coverage.py` evaluates how many sentences in a parquet file are matched by the current template set and reports per-template and per-CEFR-level breakdowns.

## Setup

```bash
python -m pip install spacy
python -m spacy download en_core_web_sm
```

spaCy is already listed in `requirements.txt` under the `[nlp]` optional group. If you installed with `pip install '.[nlp]'` it is already available.

## Running the coverage check

```bash
# Default: data/interim/ednoda_sentences.parquet
python scripts/modeling/check_grammar_coverage.py

# Any parquet file with a 'text' column
python scripts/modeling/check_grammar_coverage.py \
    --parquet data/interim/cefr_sp_sentences.parquet

# Save all unmatched rows to CSV alongside the source parquet
python scripts/modeling/check_grammar_coverage.py --save-unmatched
python scripts/modeling/check_grammar_coverage.py \
    --parquet data/interim/cefr_sp_sentences.parquet --save-unmatched
```

Output files (only written with `--save-unmatched`):

- `data/interim/ednoda_sentences_unmatched.csv`
- `data/interim/cefr_sp_sentences_unmatched.csv`

## Coverage benchmarks

Measured with `en_core_web_sm`, May 2026.

### Ednoda sentences

Vocabulary items (`node_type == 'vocab'`) are excluded — they are single words or short phrases, not full sentences, and cannot match any syntactic pattern.

| Category | Matched | Total | Coverage |
|----------|---------|-------|----------|
| expression + question | 1058 | 1609 | **65.8%** |
| vocab (excluded) | — | 839 | — |

### CEFR-SP sentences

| CEFR level | Matched | Total | Coverage |
|------------|---------|-------|----------|
| A1 | 66 | 124 | 53.2% |
| A2 | 736 | 1271 | 57.9% |
| B1 | 1865 | 3305 | 56.4% |
| B2 | 1711 | 3330 | 51.4% |
| C1 | 920 | 1744 | 52.8% |
| C2 | 121 | 230 | 52.6% |
| **All** | **5419** | **10004** | **54.2%** |

Coverage is consistent across difficulty levels (51–58%), which indicates the templates are not biased toward any particular CEFR tier.

### What is not matched (~35–46%)

| Reason | Dataset | Notes |
|--------|---------|-------|
| Passive constructions | CEFR-SP (primary) | "Sucre was killed on June 4." |
| Relative clauses | CEFR-SP (primary) | "The car that he bought …" |
| Complex multi-clause sentences | Both | Subordinate conjunctions, embedded clauses |
| Frequency adverbials | Ednoda | "Once a day", "Twice a week" — not full sentences |
| Simple interjections | Ednoda | "Welcome.", "Hello!", "Goodbye." |
| Missing apostrophes in source | Ednoda | "Im going to…", "Theyre books." — data quality issue |

## Template reference

| # | Template name | Sentence structure | Example |
|---|---------------|--------------------|---------|
| 1 | `present_simple_question` | do/does + ROOT + ? | "Do you like pizza?" |
| 2 | `there_is_are` | be + there(expl) | "There is a dog." |
| 3 | `comparative` | JJR + than | "A lion is bigger than a dog." |
| 4 | `present_continuous` | VBG + be(aux) | "She is listening to music." |
| 5 | `be_attr_statement` | be(ROOT) + nsubj + attr | "My name is Tom." |
| 6 | `be_adjective` | be(ROOT) + nsubj + acomp | "The bus is big." |
| 7 | `can_question` | VERB(ROOT) + can(aux) + ? | "Can I take pictures?" |
| 8 | `like_statement` | like(ROOT) + nsubj + dobj | "I like milk." |
| 9 | `be_from_place` | be(ROOT) + nsubj + from(prep) | "I'm from Canada." |
| 10 | `have_statement` | have(ROOT) + nsubj + dobj | "I have scissors." |
| 11 | `wh_question_be` | be(ROOT) + WRB/WP(advmod) + ? | "How are you?" |
| 12 | `can_ability` | VERB(ROOT) + can(aux) + nsubj | "I can swim." |
| 13 | `want_statement` | want(ROOT) + nsubj + dobj | "I want a comic book." |
| 14 | `lets_suggestion` | let(ROOT) + ccomp | "Let's go shopping." |
| 15 | `going_to_future` | go(ROOT) + be(aux) + xcomp | "I'm going to visit my grandparents." |
| 16 | `be_prepositional` | be(ROOT) + nsubj + prep | "It's on the table." |
| 17 | `should_will_modal` | VERB(ROOT) + MD(aux) + nsubj | "You should eat vegetables." |
| 18 | `cant_negative` | VERB(ROOT) + can(aux) + neg + nsubj | "I can't swim." |
| 19 | `imperative` | VB(ROOT) + dobj | "Try this." / "Catch the ball." |
| 20 | `like_gerund` | like(ROOT) + nsubj + VBG(xcomp) | "I like playing basketball." |
| 21 | `want_to_inf` | want(ROOT) + nsubj + xcomp | "I want to be a scientist." |
| 22 | `how_about` | about(ROOT) + how(advmod) | "How about playing tennis?" |
| 23 | `simple_svo` | VBD/VBP/VBZ(ROOT) + nsubj + dobj | "I cleaned the street." |
| 24 | `looks_sounds_adj` | look/sound/seem(ROOT) + nsubj + acomp | "That looks fun." |
| 25 | `go_to_place` | go(ROOT) + nsubj + to(prep) | "I went to a festival." |
| 26 | `whose_question` | be(ROOT) + NOUN(attr,poss=whose) + ? | "Whose pen is this?" |
| 27 | `dont_imperative` | VB(ROOT) + neg | "Don't run." |
| 28 | `short_answer_do` | do(ROOT) + nsubj + yes/no(intj) | "Yes, I did." |
| 29 | `no_cant_response` | can(ROOT) + neg + nsubj | "No, you can't." |

**Structural notation:** `X(ROOT)` = token X is the sentence root; `X(dep)` = token X attached with dependency label `dep`; `MD` = modal auxiliary tag; `VBD/VBP/VBZ` = past / present non-3rd / 3rd-person-singular verb tags.

## Text normalisation

Many source sentences contain curly apostrophes (U+2018 `'` and U+2019 `'`) instead of the ASCII apostrophe (U+0027 `'`). When spaCy encounters a curly apostrophe it cannot split contractions such as `I'm` into `I` + `'m`, so the `'m` token is assigned `lemma='m` instead of `lemma=be`. This breaks any pattern that uses `LEMMA: "be"`.

`check_grammar_coverage.py` applies the following substitution automatically before passing text to spaCy:

```python
_QUOTE_MAP = str.maketrans({
    "‘": "'",   # left single quotation mark  →  ASCII apostrophe
    "’": "'",   # right single quotation mark →  ASCII apostrophe
    "“": '"',   # left double quotation mark  →  ASCII double quote
    "”": '"',   # right double quotation mark →  ASCII double quote
})
text = text.translate(_QUOTE_MAP)
```

Any script that calls `grammar_template.nlp` directly must apply the same normalisation, or pattern matching for contraction-based sentence types (`be_attr_statement`, `be_adjective`, `be_from_place`, `going_to_future`, etc.) will produce incorrect results.

## Extending the template set

To add a new pattern:

1. Parse a representative example sentence to inspect the dependency tree:

   ```python
   from grammar_template import nlp
   doc = nlp("Your example sentence here.")
   for token in doc:
       print(token.i, token.text, token.dep_, token.head.text, token.head.i, token.pos_, token.tag_)
   ```

2. Define the pattern as a list of anchor dicts in `grammar_template.py` following the existing style.

3. Register it with `matcher.add("your_template_name", [your_pattern])`.

4. Re-run the coverage check to confirm the new template fires as expected and does not over-match:

   ```bash
   python scripts/modeling/check_grammar_coverage.py
   python scripts/modeling/check_grammar_coverage.py \
       --parquet data/interim/cefr_sp_sentences.parquet
   ```

See the [spaCy DependencyMatcher documentation](https://spacy.io/api/dependencymatcher) for the full list of supported `REL_OP` operators and token attribute keys.
