<p align="center">
  <img src="https://raw.githubusercontent.com/LenaBarretta/scalar-attention-audit/main/assets/logo.png" width="156" height="156" alt="Indigo ribbon in the shape of a stepped S">
</p>

<h1 align="center">Scalar Attention Audit</h1>

Can a mixture of scalar softmax heads replace one attention head within a given error budget? Test a fixed input before fitting a replacement. The tool checks routing probabilities and, when projected values are available, the output of the entire attention sublayer.

## One layer, two different outcomes

We evaluated 72 dependent windows from three books in BERT Mini layer 2. Each window has 64 tokens. We kept the input, values and output projection fixed and asked whether the **mean relative error of the entire attention output** could stay within 20%.

For **head 1**, every scalar mixture has at least **22.06%** mean error, even if all other heads can change their routing. The [lower bound](https://github.com/LenaBarretta/scalar-attention-audit/blob/v0.1.1/paper/results/native.csv) exceeds 20% on 66 windows.

For **head 4**, we measured the following replacements with the other heads fixed. The trained projections were fitted on earlier windows and frozen for evaluation.

| Replacement for head 4 | Mean output error | Maximum | Windows within 20% | Mean row TV |
| --- | ---: | ---: | ---: | ---: |
| Uniform attention | 28.01% | 34.01% | 0/72 | 36.86% |
| One scalar head | 18.91% | 24.60% | 53/72 | 26.60% |
| Four scalar heads, equal weights | 14.69% | 20.27% | 71/72 | 22.51% |
| One width-four head, paired start | 13.13% | 19.39% | 72/72 | 19.59% |

Uniform replacement gave the smallest error on head 4 among the four heads in this layer. The four-component fit roughly halved that error. Its attention probabilities still differed from the original by 22.51% in mean row total variation (TV).

In a follow-up comparison using the same query and key parameter count, one ordinary width-four head gave lower output error on 69 of 72 windows and used one softmax instead of four. These are achieved errors on a frozen layer. We did not measure speed or downstream accuracy. See the [per-window data](https://github.com/LenaBarretta/scalar-attention-audit/blob/v0.1.1/paper/controls/results/windows.csv) and [comparison protocol](https://github.com/LenaBarretta/scalar-attention-audit/tree/v0.1.1/paper/controls).

This repository accompanies Elena Raikova's manuscript *The Convex Hull of Scalar Softmax Attention*. The paper characterizes the closed convex hull of scalar attention tables on a fixed input. Propositions 16 and 18 and Theorem 17 give the tests and the copy-count example discussed below. Appendix A gives two eight-position targets showing that neither design can always replace the other with fixed projected values.

## Try it in Python

Install the [Python package](https://pypi.org/project/scalar-attention-audit/) with Python 3.10 or later.

```sh
python3 -m pip install scalar-attention-audit
```

For the experiments, you can instead install from the versioned checkout.

```sh
git clone --branch v0.1.1 https://github.com/LenaBarretta/scalar-attention-audit.git
cd scalar-attention-audit
python3 -m pip install .
```

This example needs no model or repository data. Each row copies a different key.

```python
import numpy as np
from scalar_attention_audit import audit

P = np.roll(np.eye(64), 1, axis=1)
result = audit(P, tv=0.05)[0]["mean_tv"]
print(result["status"], format(result["lower"], ".2%"))
# ruled_out 87.32%
```

The lower bound concerns mean row total variation (TV). To ask about output error instead, pass the projected values as well.

## Try a real layer

The following commands use files from the **repository root**. The installed package contains the library and CLI. The paper data, tests and examples stay in the checkout. This first example uses BERT Mini layer 2 on Alice window 81, with no model download.

```sh
python3 -m scalar_attention_audit paper/results/native.npz --all-heads --relative 0.20
```

| Head | Error lower bound with other heads fixed | Bound allowing compensation | Decision at 20% output error |
| --- | ---: | ---: | --- |
| 1 | 29.03% | 21.89% | Ruled out in both settings |
| 2 | 3.98% | 0.00% | Unresolved |
| 3 | 0.69% | 0.00% | Unresolved |
| 4 | 0.00% | 0.00% | Unresolved |

Each candidate is tested separately on **one input**. For head 4, the lower bound is zero and the uniform candidate gives 28.11% error. Those two checks leave the 20% decision open. On this same input the separately trained fit achieves 15.08%.

```sh
scalar-attention-audit paper/results/native.npz --head 1 --relative 0.20 --json
```

## Check your own layer

Select **one input** before calling the tool. The first dimension is the number of heads, never the batch size. Use the same keys in every row with no masking in the proposed scalar replacement. Export pre-dropout probabilities in FP32 or FP64. Row sums within 1e-6 of one are renormalized.

```python
import numpy as np
from scalar_attention_audit import audit, project_values

# P [heads, queries, keys], values [heads, keys, value_width]
# weight [output_width, heads * value_width], bias [output_width]
V = project_values(values, weight)
D = (P @ V).sum(axis=0) + bias
for result in audit(P, V, D, relative=0.20):
    print(result["head"], result["single"]["status"])

np.savez("case.npz", P=P, V=V, D=D)
```

See [a complete synthetic example](https://github.com/LenaBarretta/scalar-attention-audit/blob/main/examples/from_arrays.py). Use `python3 -m examples.from_arrays` from the checkout to generate a copying head and an averaging head. Then run `python3 -m scalar_attention_audit scratch/example.npz`.

- **Routing only** — pass a .npy probability matrix or call `audit(P, tv=0.05)`. Use `routing_bound(P)` for batched mean row TV lower bounds.
- **Output** — supply V after the fixed output projection and D before residual addition and normalization. If D is absent, the tool uses the sum of the supplied head outputs with zero bias. A zero reference norm makes relative error undefined.
- **All heads** — pass all original heads together to test compensation. For multiple heads, D must agree with the projected sum up to a shared bias. A single supplied head can instead use the original full output as a denominator, treating any other heads as fixed.
- **Units** — use fractions such as 0.20 for 20%. Both the CLI and the Python API number heads from one.

## Read the decisions

`mean_tv` measures mean row total variation of the candidate's routing. `single` and `compensated` measure Frobenius error relative to the whole reference output. The latter lets every other head change its routing to any row-stochastic matrix. Values and output projection stay fixed. Since allowing compensation includes leaving the other heads fixed, the single-head test uses the stronger of the two valid lower bounds. The paper snapshot retains the original, separately evaluated witnesses.

| Status | Interpretation |
| --- | --- |
| `ruled_out` | The numerical lower bound exceeds the specified tolerance for this objective. |
| `uniform_fits` | The uniform scalar head, with all queries zero, achieves the tolerance. |
| `unresolved` | Neither test decides. This includes borderline comparisons within a 1e-9 buffer. |

### Masks and assumptions

Every proposed scalar component uses scores of the form `q_i * k_j` without additive score biases. All rows see the same keys, and the convex mixture weights are shared across rows. The target can be masked. A `ruled_out` result applies only to replacements with full visibility. A causal scalar head can fail that test even though it represents itself exactly with the mask retained.

The CLI reports the scope. Each API or JSON record includes `replacement_scope` and a `warnings` list. Exact zeros above the diagonal in a square table can indicate a causal mask or copying. The warning leaves the numerical result unchanged. Its absence does not establish full visibility.

Proposition 16 gives the exact TV distance to a relaxation. Theorem 17 bounds output error with compensation. Check numerical margins before relying on a borderline result.

## How many positions do fixed queries cost?

[Proposition 18](https://github.com/LenaBarretta/scalar-attention-audit/blob/main/paper/README.md#reproduce-proposition-18-in-section-85) uses a four-symbol distillation target from BERT Mini. A single scalar head may use multiple positions per symbol, each with its own key. All rows see the same keys. There are no score biases. Sum the probabilities by symbol and require mean row TV at most 0.0114.

| Queries | Positions per symbol with equal counts |
| --- | --- |
| Any permutation of 1, 2, 3, 4 | At least **151,552,772,968** required |
| Freely chosen | **52** suffice |

The bounds concern aggregated routing on this block. They do not measure model speed or give either optimum. Check the printed matrix against the archived target and reproduce both bounds with the Python standard library.

```sh
python3 -IBS paper/copy_bound.py --boxes paper/results/mini_blocks.csv
```

Omit `--boxes` for the shorter proof. The optional subdivision independently checks the 151.5 billion threshold for the limiting order.

## Verify the paper

The [versioned research files](https://github.com/LenaBarretta/scalar-attention-audit/tree/v0.1.1/paper) match the 55 ancillary files of the prepared TeX submission byte for byte. The original 40 files retain their [v0.1.0 archive](https://doi.org/10.5281/zenodo.25605792) checksums. The 15 additional files in `paper/controls/` have a separate manifest. Where the comparison guide says `anc/`, use `paper/` in this checkout.

Run these commands from the repository root. The first three need only the Python 3.10+ standard library. The unit tests also require NumPy.

```sh
python3 -BS paper/native_check.py
python3 -BS paper/verify_all.py
python3 -IBS paper/controls/verify.py
python3 -m unittest discover -s tests -v
```

The first checks a single BERT Mini window using integer arithmetic. The second checks the original certificates, including all 21,600 local targets. The third verifies the comparison data and the rational constants in Appendix A. The unit tests also verify the checksums of the new files.

For training and deployment, see the [original protocol](https://github.com/LenaBarretta/scalar-attention-audit/blob/v0.1.1/paper/README.md) and [comparison guide](https://github.com/LenaBarretta/scalar-attention-audit/tree/v0.1.1/paper/controls). The [pinned numerical environment](https://github.com/LenaBarretta/scalar-attention-audit/blob/v0.1.1/paper/requirements.txt) requires Python 3.12 or later. The original runs used Python 3.12. See [CITATION.cff](https://github.com/LenaBarretta/scalar-attention-audit/blob/v0.1.1/CITATION.cff) for citation metadata.

### Regenerate the inputs

To recalculate the remaining native inputs, use a separate checkout. The optional [download helper](https://github.com/LenaBarretta/scalar-attention-audit/blob/main/tools/fetch_pinned.py) selects exact Hugging Face commits for both models and validates all eight inputs against the original SHA-256 digests. Run it from the repository root before following the regeneration steps.

```sh
python3 -IBS tools/fetch_pinned.py
```

The downloaded models and books go in `paper/test/`, which Git ignores. Project Gutenberg can update the texts at the same URLs. A changed input fails verification. Restore a matching original before regenerating the tables. The offline certificate checks above require neither the books nor the model weights.

## License

The code is available under the [MIT License](https://github.com/LenaBarretta/scalar-attention-audit/blob/main/LICENSE). The pretrained models and book texts are downloaded separately and retain their respective terms.
