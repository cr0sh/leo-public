# Provenance of kernels/leo/draft_list

The kernels of a draft block drawn from a short list of entries (`crates/leo-model/src/dspark/shortlist.rs`), loaded by
`crates/leo-model/src/kernels/draft_list.rs`, outside the recorded census. All are Leo's own; two keep the arithmetic of
other kernels:

| file | keeps | sha256 of what it follows |
|---|---|---|
| `head.metal` | a row's 16 lanes of `float4` dots and their shuffled sum, of `kernels/omlx/v41_bf16_head_fp32_output.metal`, for the weight row that an id names | `af186735e3b791b27de3093021affe4a1fc338583b7a6edbe0bf02325b7fecab` |
| `draw.metal`, step 2 | the same sum, as `kernels/leo/draft_stage/markov.metal` computes it for a row of the Markov head | the same file |

`v41_bf16_head_fp32_output.metal` is oMLX's; its provenance and licence are in `kernels/omlx/PROVENANCE.md` and
`kernels/omlx/LICENSE`.

## Kernels

| file | one dispatch for | layout |
|---|---|---|
| `head.metal` | the head on N rows named by id | 16 lanes per output |
| `keep.metal` | the 16 best positions of each of 64 chunks of a row's logits plus the mean Markov bias | a simdgroup per chunk |
| `pick.metal` | the 256 best of those, in order | 1,024 threads per row, one per entry |
| `draw.metal` | every row's entries, exact logits, top log-probability, nucleus and draw, row after row | 1,024 threads for all rows |
| `successors.metal` | the 64 largest of a row of scores, at load | 1,024 threads per row |

`draft_list.h` has the order of entries that the last four share: score descending, position ascending.

## Exactness

- **Logits.** The head's values and the biases have the bits of the kernels they follow, so an entry's logit is bit for bit
  the one that the sampling loop on the whole vocabulary gives that token.
- **Sums** of a row run over its 320 entries in one fixed order: no float atomics, the same code on both ranks. They round
  otherwise than the sampler's sums over the vocabulary.
- **Rows that are not finite** give NaN everywhere in q and top log-probability, and the accept rule refuses their draft.

`kernels::draft_list::tests` compares each kernel with its rule, computed in f64 on the same inputs: on random logits, on
equal scores, at a uniform of 1 and at bad rows. `head.metal` is compared with the kernel it follows bit for bit. The biases
of `draw.metal` are not visible outside the kernel: they are checked through the top log-probability and q, to 3e-5, against
logits with the bias that `leo_draft_markov` gives.
