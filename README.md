# PrivateRetrieval

[![PrivateRetrieval CI](https://github.com/WeiqiNs/PrivateRetrieval/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/WeiqiNs/PrivateRetrieval/actions/workflows/ci.yml)

Private embedding search: an untrusted server ranks an encrypted document corpus against encrypted queries and
learns the similarity scores and [what follows from them](#what-the-server-learns). Documents are encrypted and each
query becomes a functional key under the function-hiding inner-product scheme of Acharya et al. (`pfe.ipfe.opt` from
[RustPFE](https://github.com/WeiqiNs/RustPFE), BLS12-381, secure in the generic group model), so the server computes
⟨document, query⟩ for every pair, ranks and returns the top-k in one non-interactive pass. The encrypted ranking is
byte-identical to a plaintext integer search over the same vectors, and `privret run` checks it.

On [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact) with
[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) truncated to 128 dimensions, encrypted search
keeps the int8 baseline's nDCG@10 of 0.625 on the first 30 test queries, at about 10 s per query on 16 threads (2 ms per
document).

## Quick start

Needs Python 3.12+ and a Rust toolchain ([rustup](https://rustup.rs)), since `pfe` builds from source.

```sh
pip install -e ".[embed]"
privret embed --out data/scifact --dims 64
privret run --data data/scifact/d64 --out runs/d64-q30 --top-k 100 --max-queries 30
privret evaluate --qrels data/scifact/qrels.tsv \
    data/scifact/d64/float.run runs/d64-q30/plain.run runs/d64-q30/encrypted.run
```

`privret run` does the steps below from `setup` to `plain` and prints `runs match` once the encrypted and plaintext runs
agree. Only `privret embed` needs the `embed` extra (torch, sentence-transformers, datasets).

## How it works

| Step | Who | Command |
| --- | --- | --- |
| Embed, truncate to the target dimension, quantize to int8 | client | `privret embed` |
| Master key, encrypted corpus, query keys | client | `privret setup`, `encrypt`, `keygen` |
| Score and rank | server | `privret search --threads N` |
| Plaintext reference, quality | anyone with the vectors | `privret plain`, `evaluate` |

Qwen3-Embedding is trained for Matryoshka truncation, so a renormalized 64–256 dimension slice still ranks well. The
file headers carry the largest squared document and query norms, so the server bounds every score by Cauchy–Schwarz to
size its discrete-log table.

## What the server learns

- **Every score**, so each query's full ranking of the corpus, not only the top-k.
- **Sizes and ids**: document and query counts, the dimension, the ids and the largest document and query norms.
- **Repeats**: keys for the same query look unrelated but produce identical scores; likewise for duplicate documents.
- **Linear leakage**: knowing or planting `dim` linearly independent documents reveals any query from its scores, and
  vice versa. Even with none known, enough queries fix all vectors up to one invertible `dim`×`dim` matrix.

A server that returns a wrong ranking goes undetected.

Homomorphic encryption would hide the scores too, but server-side top-k then needs extra rounds or encrypted
comparisons; a TEE is fast but trusts the hardware vendor.

## Results

AMD Ryzen 7 9800X3D (8 cores, 16 threads), 5,183 documents × the first 30 test queries, top-k 100, `--threads 16`:

| dim | int8 / encrypted nDCG@10 | encrypted R@100 | ms per pair | encrypt ms/doc | ciphertext bytes/doc |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.5668 | 0.7833 | 1.09 | 0.18 | 3268 |
| 128 | 0.6246 | 0.9000 | 1.98 | 0.27 | 6340 |
| 256 | 0.6724 | 0.9333 | 3.74 | 0.43 | 12484 |

Encrypted search takes 1.5×10⁴ to 2.5×10⁴ times as long as the plaintext numpy search. Int8 quantization costs
at most 0.001 nDCG@10 against the float embeddings over all 300 test queries.

## Reproduce and test

```sh
privret embed --out data/scifact --dims 64 128 256
for d in 64 128 256; do
    privret run --data data/scifact/d$d --out runs/d$d-q30 --top-k 100 --max-queries 30 --threads 16
    privret plain --docs data/scifact/d$d/docs.i8v --queries data/scifact/d$d/queries.i8v --top-k 100 \
        --out runs/d$d/plain.run
    privret evaluate --qrels data/scifact/qrels.tsv runs/d$d-q30/plain.run runs/d$d-q30/encrypted.run
    privret evaluate --qrels data/scifact/qrels.tsv data/scifact/d$d/float.run runs/d$d/plain.run
done
pip install -e . --group dev
ruff check && ruff format --check && mypy && python -m pytest -q
```

The first `evaluate` gives the table above, the second the quantization comparison over all 300 test queries.
`--group dev` needs pip 25.1 or newer. Each subcommand lists its options under `--help`.
