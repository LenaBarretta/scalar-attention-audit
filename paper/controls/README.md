# Controls for the scalar attention experiments

This directory accompanies the arXiv source. The other 40 files under
`anc/` reproduce the `paper/` directory of [Scalar Attention Audit
v0.1.0](https://doi.org/10.5281/zenodo.25605792). That release predates
these controls. Its checksum manifest and this directory's manifest cover
their respective files separately.

## Check the results offline

Run all commands from `anc/` with assertions enabled. The first check needs
only the Python 3.10+ standard library. No books or encoder weights are
needed to read the results or verify the finite example.

```sh
python3 -IBS controls/verify.py
shasum -a 256 -c SHA256SUMS.txt
(cd controls && shasum -a 256 -c SHA256SUMS.txt)
```

The verifier reads the original `results/native.csv` and `results/fitted.csv`
and the new `controls/results/windows.csv`. It reports the exclusion counts
for each of the 20 heads, then scores all 13 replacements on each of 72
windows. Strict thresholds of 5% for mean row total variation (TV) and
10% for relative output error give 865 and 867 routing exclusions (maxima
and harmonic tests) and 273 and 217 output exclusions (other heads fixed
and allowed to change). Five heads account for all 273 fixed-head exclusions.

The final check constructs both eight-position targets with rational
arithmetic. With `s_h = e_(2h-1) - e_(2h)` and `Z_h = log(17) s_h s_h^T`,
`T` normalizes the sum of the four score matrices and `M` averages their
four row softmaxes. For fixed projected values `H = I - 11^T/8` and zero
bias, the script checks the norms, trace, seven centered log eigenvector
identities and the squared lower bounds. The paper proves why these imply
relative errors above 35.28% for scalar mixtures targeting `T` and above
20.56% for a single width-four head targeting `M`.

## Read the BERT Mini comparison

Each row of `controls/results/windows.csv` identifies the layer-2 head,
replacement, Gutenberg book ID, one-based window, relative output error
and mean row TV. Both metrics are fractions. The output error divides the
Frobenius norm of the change by the Frobenius norm of the full attention
output including its bias, before the residual connection. Only one head's
attention table changes. The values, output projection and other heads
stay fixed. TV compares the two attention tables directly.

| Head 4 replacement | Mean output error | Maximum | Over 20% | Mean TV |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 28.01% | 34.01% | 72 | 36.86% |
| Four scalar heads, equal weights | 14.69% | 20.27% | 1 | 22.51% |
| One width-four head, paired start | 13.13% | 19.39% | 0 | 19.59% |
| One width-four head, SVD start | 13.24% | 18.91% | 0 | 19.96% |

On these windows the ordinary width-four head has lower mean output error
with either initialization. The paired fit improves on the scalar mixture
on 69 windows. The mixture's largest output error and TV occur together
on Alice window 98. The same 72 dependent windows were used in the original
study. These follow-up comparisons are descriptive.

The fits use windows 1–32 from each of books 11, 1342 and 1661 (96 windows)
and evaluate on windows 81–104 (72 windows). A window contains 62 text
tokens plus the two special tokens. We minimize the sum of squared relative
output errors using L-BFGS-B with up to 150 iterations and eight correction
pairs. Each archived control reached the iteration limit. The fitted errors
are achieved values without an optimality guarantee.

Both width-four designs learn two 4 × 64 maps of the teacher's queries and
keys, for 512 coefficients. Folding them into the original projections
gives 2,056 affine parameters including biases. The mixture averages four
softmaxes. The ordinary head uses one softmax with scores `Q K^T / 2`.
The paired start divides each initial query and key map in `fitted.init`
by the square root of two. This makes the initial ordinary scores equal to
the mean of the initial scalar scores, before normalization. The SVD start
uses the leading directions of a whitened teacher score approximation.

`controls/results/train.json` records optimization diagnostics. The eight
`h{head}_d{width}_{start}.npz` files contain the folded maps for heads 1 and
4 at widths 1, 2 and 4 with the SVD start and at width 4 with the paired
start. The original `results/fitted.npz` supplies the `mixture4` weights.

## Recompute the 936 pairs of metrics

Use Python 3.12 with the versions in `requirements.txt`. Put the six files
`mini.safetensors`, `mini.json`, `vocab.txt`, `11.txt`, `1342.txt` and
`1661.txt` in `test/` or change `--inputs` to their directory. The parent
`fetch.py` lists URLs and required SHA-256 hashes. Its optional download
command `python3 fetch.py` obtains inputs for both encoders. If a source
has changed, use a matching snapshot. The following commands work offline.

```sh
python3 -IB controls/compare_heads.py --inputs test
```

The script verifies the six hashes, applies the archived projections,
reconstructs the full output by concatenating heads and checks both
metrics against every saved row to absolute tolerance `1e-9`.

To refit, use two new output directories. The first command trains the
eight ordinary heads and evaluates them alongside the archived mixture
and four uniform replacements. The last command retrains the original
mixture separately. The scripts leave the archived files unchanged.

```sh
python3 -IB controls/compare_heads.py --inputs test --refit ../refit-controls
python3 -IBS controls/verify.py --weights ../refit-controls
python3 -B fitted.py --inputs test --refit --out ../refit-mixture
```

Refits can vary with numerical libraries and hardware. The frozen-weight
check above isolates evaluation from optimization.

## Independent implementation

In a separate Python 3.12 environment with PyTorch 2.9.1, Transformers
4.57.3, NumPy 2.3.5 and safetensors 0.8.0, run the following offline check
with the same six input files.

```sh
python3 -IB controls/check_transformers.py --inputs test
```

It tokenizes the texts with BertTokenizer and runs BertModel in CPU double
precision. It replaces one context slice before the original dense layer
and checks every output and TV error to absolute tolerance `1e-10`.
