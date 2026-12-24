# The Convex Hull of Scalar Softmax Attention

## Start with the 64-token decision in Figure 1

Run commands from this directory. Python 3.10 or later suffices for the two offline commands below. Keep assertions enabled.

    python3 -BS native_check.py
    python3 -BS compare.py

The first command checks the integer certificates for Mini layer 2 head 1, Alice window 81. The certified lower bounds in millionths are 751157 for mean row TV, 290339 for relative output error with other heads frozen and 218886 with compensation. The second command summarizes the saved scores and prints the three sets of figure coordinates. It reads the score files without running the encoder.

To try a proposed replacement, install NumPy and run the example below.

    python3 screen.py results/native.npz --head 1 --relative 0.20 --tv 0.05

The TV and output budgets refer to different objectives. Select the metric your application needs. A lower bound above budget excludes every allowed replacement. A uniform fit within budget supplies one explicit solution with zero scalar queries. Otherwise the result is unresolved. Numerical comparisons close to a threshold need an independent high-precision check. The CLI uses a 1e-9 buffer. The equal-weight four-component fit used in Figure 1 is tested separately in fitted.py.

### Your own arrays

Use a .npy file for probabilities alone, or save arrays with numpy.savez("case.npz", P=P, V=V, D=D). Input arrays use these conventions.

- P holds pre-dropout probabilities, shape [n,m] or [heads,n,m]. Rows within 1e-6 of unit sum are renormalized. The replacement uses fully visible keys, no pairwise score biases, and nonnegative weights summing to one, shared across rows within the head being replaced.
- V holds fixed value vectors, shape [m,d] or [heads,m,d]. For a full-layer comparison, multiply each head's values by its block of the fixed output projection first. All projected values then have the same output dimension d.
- D is the original [n,d] output for relative Frobenius normalization before residual addition and layer normalization. Supply the full projected output, including the bias. If omitted, the default sums P_h V_h without bias. A zero D makes relative error undefined.
- The CLI numbers heads from one. Python screen.probe(P,V,D,head=0) uses zero-based indices. The chosen head may use arbitrarily many scalar components. single_lower holds all other routing fixed. joint_lower allows independent stochastic rerouting in every other supplied head. It requires all their P and V arrays. The two tests use different witnesses, so their numerical bounds need not be ordered. Both are valid for a single-head change.
- The TV quantity layered_tv is exact for the harmonic relaxation. At zero, a true scalar mixture can still be impossible. For small matrices use hull.py. For a batch of routing tables use screen.distance(P).

### Reproduce the comparison with pretrained weights

Download inputs with fetch.py as described below. These commands use NumPy and SciPy. The archived numerical results are in results/native.csv and results/fitted.csv. The archives native.npz and fitted.npz contain one complete input with two witnesses and the shared head 4 projections, respectively.

    python3 native.py --summary
    python3 native.py --exact --out regenerated
    python3 fitted.py
    python3 deploy.py
    python3 fitted.py --refit --out refit
    python3 screen_tests.py

The generation commands require new output directories. Use --inputs /path/to/data to point to local copies. The first command only reads the CSV. The second runs both encoders, calculates all six metrics, and verifies exclusions above .05 TV and .10 relative output error, including the stronger head 1 comparisons, on the generated arrays. Integer arithmetic normalizes each binary probability row exactly. Projected values and reference output are treated as supplied. This does not bound errors in computing those arrays. One input is archived in full to keep the package small. The remaining inputs require regeneration for independent verification.

Windows 1–32 per book supplied the 96 training inputs. Earlier work through window 80 informed the choice of heads, regularization, fit and reporting criteria. Windows 81–104 supplied 72 separate examples per head. These consecutive windows do not represent independent draws from a population. Layer 2 of Mini was evaluated at its original inputs. All other layers are unchanged. The application measures a local error, without measuring language task accuracy or execution time.

The saved replacement averages four separately normalized rank-one score matrices. Use fitted.replace(X,weights) for the head 4 routing on [batch,positions,256] hidden states. To remove its original query and key parameters, use deploy.compile_dense(bundle,weights) and deploy.dense(X,params). The latter needs only the packed parameters and layer input. It returns the full dense attention output. The CLI loads the teacher for a comparison. The four projections including biases have 232328 stored parameters, down from 263168 in this attention sublayer.

The refit uses 150 L-BFGS-B steps. In fitted.init, covariance square roots C and D come from stacked queries and within-window centered keys. The leading singular vectors of C D are mapped back by their inverse square roots on the retained eigenspaces and scaled by sqrt(sigma_1/8). Four copies receive independent perturbations of standard deviation .015 with seed 129. The fit minimizes the sum of squared relative output errors. SVD signs and optimization paths can differ across platforms. The frozen projection file defines the measured replacement.

The independent tests in screen_tests.py cover 80 LP comparisons with every subset constraint, the strict three-row gap, repeated labels, exact cancellation, the fit gradient and the reported counts.

## Reproduce Proposition 18 in Section 8.5

For the four-symbol Holmes target, each row uses the same keys and the softmax runs over all positions without score biases. Sum probabilities by symbol. The tolerance is 0.0114 mean row TV. Each of the four symbols gets N positions.

    python3 -IBS copy_bound.py results/mini_blocks.csv
    python3 -IBS copy_bound.py --boxes results/mini_blocks.csv

The first command finds Mini layer 2, head 2, book 1661, window 15, block 2 and checks the 16 rounded entries after exact row normalization. The proof allows a full millionth of error in each printed entry. To use the printed matrix alone, omit the CSV path. Python 3.10+ suffices, with no external dependencies.

A single shared error budget covers all four rows. For 23 query orders the lower bound exceeds 312,783,659,069. For order 2431 the weighted average over three columns gives **N ≥ 151,552,772,968** using a rational tangent bound. This is the resulting lower bound over all 24 orders of 1, 2, 3, 4. With unequal counts it applies to the symbol paired with query value 1. With free queries the explicit construction needs only 52 positions per symbol and attains mean TV below 0.010709. Neither bound claims optimality.

The second command also checks the rounded threshold H > 151,500,000,000 for order 2431 by subdividing the continuous budget region. It certifies 489,346 terminal boxes with integer arithmetic. The extra check bypasses the tangent argument. The default check proves the stronger integer bound.

## Check the saved certificates offline

Use Python 3.10 or newer with assertions enabled. Only the standard library is needed.

    python3 -S verify_all.py

The verifier rebuilds the four-by-four dictionary in two independent ways, counts its vertices, and checks the following items.

- The polynomial certificate in Lemma 6 and the exact 42/41 witness in Theorem 7.
- The six-position example, private-symbol support patterns for three rows and up to three copies, and the alternating examples for the prescribed-query formula. Run python3 -BS splitting.py to check these together with Proposition 18 and its 52-copy construction.
- All 21,600 decimal targets after exact row normalization. Rational coefficients are checked on all 9,165 generators or by a complete convex decomposition. For the 78 interior points the verifier also checks all column orders up to reversal.
- The six selected positive simplices, the common refinement and a nonzero minor of the stored input vectors.
- The rational four-token example, including the four normalized triples, a converse counterexample and the subdivision certificate for the separating inequality.
- The exact best common-order distance and the explicit three-head approximation to the selected Mini block, using rational bounds for the exponentials.

The final line should read “PASS: every certificate accepted.” The exact checks concern saved targets, not the rounding errors of the encoder. Other native inputs require regeneration.

## Numerical solver for other targets

The numerical scripts use NumPy and SciPy. The original environment was Python 3.12.0 with NumPy 2.5.3 and SciPy 1.18.1 on arm64. Versions are recorded in requirements.txt.

    python3 -m pip install -r requirements.txt
    python3 hull.py example.npy
    python3 hull.py example.npy --ordered
    python3 sanity.py

The input is a single n by m NumPy probability matrix. The linear program minimizes mean row total variation over the closed free-order hull. With --ordered it uses the displayed order, not a best permutation, and requires at most seven keys. The two answers for the supplied example are approximately 0 and 0.169221. The fixed-order value is distinct from minimizing over all possible common orders. To save a closest matrix, add --save closest.npy. The order-enumeration formulation has factorial dependence on the key count. The command line has a guard for more than six keys. The direct Python function has no such guard.

For a prescribed order with m at most seven, ordered.violations(rows,order) gives two signed residuals. Both must be nonpositive. Use fractions for a mathematical decision. With m larger than seven this is a test for the smaller cut-based polytope only. Full visibility, no pairwise additive biases and convex weights shared across rows are assumed. A positive numerical distance close to solver tolerance should be verified separately.

The sanity script tests 900 ordered mixtures, the strict eight-key violation, and 22 comparisons between the numerical LP and an independently enumerated dictionary formulation. The files figure.py and log_curve.py generate the numerical data in Figures 3 and 4.

## Regenerate the empirical tables

Use a fresh working copy since this procedure overwrites the results. The original weights and book texts are omitted. The public sources and the exact input hashes are specified in fetch.py. The original experiment used locally downloaded files validated by fetch.py. If the published files change, obtain the matching snapshots to regenerate the same tables.

    python3 fetch.py
    python3 blocks.py
    python3 complete.py
    python3 local_hull.py
    python3 shared.py --extract
    python3 -S verify_all.py

The NumPy encoder in bert_data.py is tailored to the two named checkpoints. It loads FP32 tensors from safetensors without executing model code and computes in FP64. A second CPU implementation (see below) reproduced all 21,600 probability tables to within 6e-15 per entry in the original environment. Different hardware or numerical libraries can affect the last digits and the selected LP bases. The certificate generation scripts check the recorded cases and are specific to these targets. For exact replication of the paper's claims run the verifier on the supplied files.

## Data format

- results/tiny_blocks.csv and results/mini_blocks.csv store one four-token target per row. The matrix column contains 16 decimal strings in row-major order. Layer, head, window, block and token labels are one-based. The order column is the simultaneous relabeling selected by the tied inequality, independent of the search for a common key order.
- results/classification.json contains exactly the 359 targets left over after harmonic screening. The key is model, layer, head, book number, window and block. A normal and upper give a separating inequality. A list of heads and weights gives an exact decomposition. Head indices are zero-based in the lexicographically sorted list of distinct flattened matrices multiplied by 12.
- results/local_hull.json records a second, explicit representation of the six selected interior points. It includes one common key order per component, gap exponents and row choices.
- results/features.json contains the exact binary minor used at the end of Section 8.4, as integers with a common denominator. It also records the order of blocks and selected feature coordinates.
- example.npy is the selected Mini block for numerical use. Its decimal entries in the CSV are the source for exact verification.

For the two almost block-diagonal targets whose smallest probabilities are below the LP tolerance, complete.py uses an explicit decomposition. It removes a positive uniform component and cross entries using deterministic maps, then represents each of the two remaining blocks by a mixture of prefix rows.

The standard-library verifier checks the stored rational targets and one archived native input offline.

## Optional cross-check via Hugging Face Transformers
After obtaining the inputs with fetch.py, create a separate Python environment. The
reference run used Python 3.12, NumPy 2.3.5, PyTorch 2.9.1, Transformers 4.57.3
and safetensors 0.8.0 on CPU. This step is independent of the rational verification.

    python3 -m pip install torch==2.9.1 transformers==4.57.3 numpy==2.3.5 safetensors==0.8.0
    python3 reference_bert.py

This script loads only local safetensors, runs BertTokenizer and BertModel,
and checks the value tensors through the induced probability matrices and the
selected 24 by 24 minor. It also checks the native routing and output metrics on 1440 pairs and the packed head 4 fit on all 72 windows. Its numerical tolerance permits floating-point
differences between platforms. The maximum errors reported in the manuscript
are observations on the original setup, not portable error guarantees.
