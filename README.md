<p align="center">
  <img src="https://raw.githubusercontent.com/LenaBarretta/scalar-attention-audit/main/assets/logo.png" width="156" height="156" alt="Indigo ribbon in the shape of a stepped S">
</p>

<h1 align="center">Scalar Attention Audit</h1>

Can a mixture of scalar softmax heads replace one attention head within a given error budget? Test a fixed input before fitting a replacement. The tool checks routing probabilities and, when projected values are available, the output of the entire attention sublayer.

## One layer, two different outcomes

In BERT Mini layer 2 we evaluated 72 windows of 64 tokens each. The target was **at most 20% mean relative output error** over the windows. The input, values and output projection stayed fixed.

| Candidate | Result over 72 windows | What happens on individual windows |
| --- | --- | --- |
| Head 1 | **At least 22.06%** mean error, even if every other head can reroute | The lower bound exceeds 20% on 66 windows |
| Head 4 | **14.69%** measured mean error with one shared four-component fit | 71 windows meet 20%. The maximum is 20.27% on Alice window 98 |

Head 1 fails the mean budget for any number of scalar components in this model. The fit for head 4 meets the mean budget but misses a per-window requirement. These are local output comparisons. We did not measure end-to-end accuracy or speed. See the [lower bounds](https://github.com/LenaBarretta/scalar-attention-audit/blob/main/paper/results/native.csv) and [fitted errors](https://github.com/LenaBarretta/scalar-attention-audit/blob/main/paper/results/fitted.csv).

This repository accompanies Elena Raikova's manuscript *The Convex Hull of Scalar Softmax Attention*. The paper characterizes the closed convex hull of scalar attention tables on a fixed input. Propositions 16 and 18 and Theorem 17 give the tests and the copy-count example discussed below. The [paper snapshot](https://github.com/LenaBarretta/scalar-attention-audit/blob/main/paper/README.md) contains the experiments and certificates.

## Try it in Python

Use Python 3.10 or later with a compatible NumPy. To install from a checkout, run the following commands.

```sh
git clone https://github.com/LenaBarretta/scalar-attention-audit.git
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

The files in [paper/](https://github.com/LenaBarretta/scalar-attention-audit/tree/main/paper) match the ancillary files of the prepared TeX submission byte for byte. The first two commands use the Python 3.10+ standard library. The third needs NumPy. The pinned numerical environment in [paper/requirements.txt](https://github.com/LenaBarretta/scalar-attention-audit/blob/main/paper/requirements.txt) requires Python 3.12 or later. The original runs used Python 3.12.

```sh
python3 -BS paper/native_check.py
python3 -BS paper/verify_all.py
python3 -m unittest discover -s tests -v
```

The first checks one archived native example with integer arithmetic. The second also checks all 21,600 local targets. For sources, training and deployment, see the [full protocol](https://github.com/LenaBarretta/scalar-attention-audit/blob/main/paper/README.md). Citation metadata is in [CITATION.cff](https://github.com/LenaBarretta/scalar-attention-audit/blob/main/CITATION.cff).

### Regenerate the inputs

To recalculate the remaining native inputs, use a separate checkout. The optional [download helper](https://github.com/LenaBarretta/scalar-attention-audit/blob/main/tools/fetch_pinned.py) selects exact Hugging Face commits for both models and validates all eight inputs against the original SHA-256 digests. Run it from the repository root before following the regeneration steps.

```sh
python3 -IBS tools/fetch_pinned.py
```

The downloaded models and books go in `paper/test/`, which Git ignores. Project Gutenberg can update the texts at the same URLs. A changed input fails verification. Restore a matching original before regenerating the tables. The offline certificate checks above require neither the books nor the model weights.

## License

The code is available under the [MIT License](https://github.com/LenaBarretta/scalar-attention-audit/blob/main/LICENSE). The pretrained models and book texts are downloaded separately and retain their respective terms.
