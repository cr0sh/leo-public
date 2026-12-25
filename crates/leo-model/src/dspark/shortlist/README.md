# The token order (`order.bin`)

52,627 entries of 8 bytes, little endian: a token id (u32) and its weight (f32). `dspark::shortlist` reads it.

- **The list:** the ids of the first 49,152 entries, in this order. The draft of a sampled request that runs alone scores
  only these.
- **The weights:** how often the token occurs in the texts below (their sum is 1). The mean Markov bias is their weighted
  mean, over all entries: the 3,475 entries behind the list are the other tokens that occur.

It holds no text. The ids are those of the DeepSeek-V4.1-Flash tokenizer (vocabulary of 129,280).

## Order

| Entries | Ids | What |
|---|---:|---|
| 0 to 59 | 60 | the tokenizer's control tokens, by id (weight 0) |
| 60 to 49,151 | 49,092 | the most frequent tokens of code and English text, by weight, ties by id. The order was made on f64 weights: 7342 before 3816 and 31444 before 21668 tie only as f32 |
| 49,152 to 52,626 | 3,475 | the other tokens with a weight |

## Sources

Token counts of public texts, tokenized without control tokens, 2026-12-24. No output of a model and no prompt of a
measurement is among them.

| Text | Kind | Texts | Tokens |
|---|---|---:|---:|
| Rust sources of published crates | code | 867 | 3,666,635 |
| Python sources of published packages (numpy, scipy, numba and others) | code | 455 | 2,269,150 |
| C, header, JavaScript, TypeScript and shell files in published crates | code | 423 | 2,214,855 |
| README files, change logs and docs of published crates | English | 835 | 1,847,634 |
| MMLU, test questions | English | 11,595 | 1,079,047 |
| HellaSwag, validation questions | English | 5,720 | 1,178,956 |
| MathQA, test questions | English | 2,985 | 226,187 |

- **Files:** taken in a seeded random order up to a size limit per row, at most 200,000 characters of each.
- **Weights:** each row's counts are normalized to 1. Code is the sum of its three rows; English is the sum of its four, with
  MathQA at one half. Both are normalized, and the weights are their mean.

The order was fixed before the list was measured (docs/dspark.md) and has not been tuned since.

## At a model change

**This file belongs to the tokenizer, not to the weights.** The other two tables, each token's successors and the mean
Markov bias, are computed from the checkpoint at every load and need no step here (the mean bias uses the weights above).

- **New weights, same tokenizer:** nothing to rebuild. How many drafts are accepted may still change, so measure again.
- **Another tokenizer:** rebuild the order as below.

**If it is forgotten,** a draft is slower but the text is never wrong: the verify accepts and resamples with the distribution
that each draft was drawn from, whatever the list holds.

- **Another vocabulary size:** `Shortlist::fits` says no, so both ranks draft from the whole vocabulary, as fast as without
  the shortlist.
- **The same size with another tokenizer:** nothing notices. The old ids stand for other tokens, so fewer drafts are
  accepted, or the head scores the whole vocabulary more often.

**To rebuild:**

1. **Texts:** code and English of the kinds and about the amounts of the table above. Use no output of a model and no prompt
   that a measurement will use.
2. **Count** with the new tokenizer, without its control tokens, and weigh the counts as above.
3. **Order:** the control tokens by id with weight 0, then the other ids by falling weight, ties by id. The first 49,152
   entries are the list; every further id with a weight follows.
4. **Write** `order.bin`: per entry the id as u32 and the weight as f32, little endian.
5. **Constants** in `shortlist.rs`: `VOCAB`, the vocabulary, and `SIZE`, the list's length, which the number of ranks must
   divide. Another `SIZE` is another trade of speed against accepted drafts.
6. **Test** `the_order_is_the_documented_one`: the file's sha256, the count of further entries, the number of control tokens
   and the ids that tie only as f32.
7. **This file:** the tables above.
8. **Measure again** (docs/dspark.md section 14 has the method), scripts other than Latin too: they must fall back to the
   whole vocabulary.

A new order changes sampled text at the same seed.

**The present file cannot be reproduced bit for bit.** Which files of the packages were taken is not published, nor is the
program that counted them. A rebuild from the same kinds of text gives a similar order, not this one.
