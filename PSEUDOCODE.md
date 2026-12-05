# Pseudocode

Algorithmic specification of RP-UCB (Relative Parametric Upper Confidence
Bound) and of the experimental protocol used to evaluate it. Every block below
names the source file that implements it, so a reviewer can check the
pseudocode against the code without reading the whole repository.

Notation used throughout:

| Symbol | Meaning |
|---|---|
| `U`, `I` | user set, item set |
| `d` | representation width (64 in all runs) |
| `K` | number of interest/condition slots (7 for the multi-interest families) |
| `N_u`, `N_i` | train-split interaction count of user `u` / item `i` |
| `n̄` | mean interaction count over the entities on that side, train split only |
| `w_u ∈ R^d` | per-entity learnable mask logits |
| `γ ∈ R^d` | global learnable confidence vector (one per mask, shared by all entities) |
| `β` | exploration scale, the only tuned hyperparameter |
| `m_u ∈ [0,1]^d` | the resulting mask |
| `⊙` | element-wise product |

---

## 1. The RP-UCB mask

`src/models/rpucb_mask.py`

The mask gates a learned representation before it reaches the scoring
function. Its exploration term is driven by how much interaction evidence the
entity has *relative to the dataset average*, so under-observed entities keep
dimensions open while well-observed ones are free to close them.

```
ALGORITHM RPUCBMask

CONSTRUCT(num_entities, d, counts N[·], n_slots, gamma_init, beta, mask_init):
    # counts come from the TRAIN split only; deriving n̄ from a split that
    # includes val or test would leak held-out membership into the model.
    N      <- counts                                 # non-persistent buffer
    n̄      <- max(1, mean(N))                         # scalar, fixed at construction
    W      <- Embedding(num_entities * n_slots, d)
    gamma  <- Parameter(fill(d, gamma_init))          # gamma_init = 2.0
    beta   <- beta
    # mask_init is the value sigmoid(w) takes at step 0, set by inverting it:
    w0     <- logit(clip(mask_init, 1e-4, 1 - 1e-4))
    W.weight ~ Normal(mean = w0, std = 0.01)

EXPLORATION(ids):                                    # -> [B]
    n <- max(N[ids], 1)
    return max(0, ln(n̄ / n))                          # 0 for entities at or above n̄

FORWARD(ids):                                        # -> [B, n_slots, d]
    if n_slots == 1:
        w <- W[ids]                 reshaped [B, 1, d]
    else:
        # per-slot masks: entity e's slot k lives at row e*n_slots + k
        w <- W[ids * n_slots + (0..n_slots-1)]        # [B, n_slots, d]

    e <- EXPLORATION(ids)                reshaped [B, 1, 1]
    g <- sigmoid(gamma)                  reshaped [1, 1, d]

    return clamp( sigmoid(w) + beta * e * g,  0,  1 )
```

So for a shared (`n_slots = 1`) user mask the formula is exactly

```
    m_u = clamp( sigmoid(w_u) + β · sigmoid(γ) · max(0, ln(n̄ / N_u)),  0,  1 )
```

and identically for an item mask with `N_i` and the item-side `n̄`.

**Three mask granularities**, all from the same module:

| Granularity | Construction | Used by |
|---|---|---|
| shared `d`-dim | `n_slots = 1`, width `d` | DeepCF both sides, MIND user side, every item side, `dcm_rpucb_d` |
| per-slot | `n_slots = K`, width `d`, indexed `(entity, k)` | `dcm_rpucb_multi` |
| one wide mask | `n_slots = 1`, width `K·d` | `dcm_rpucb_kd` (concatenated head) |

**Two properties that matter for interpreting results**, both of which the code
instruments rather than hides:

```
SATURATION(ids):                 # diagnostic, logged every epoch
    m <- FORWARD(ids)
    return fraction of entries of m that are >= 1 - 1e-6
```

The exploration term saturates the upper clamp for the sparsest entities (with
`n̄ ≈ 30` and `N = 1`, the bonus alone exceeds 1), and `clamp` passes zero
gradient outside its range. The learnable parts therefore receive *no* signal
from the sparsest entities, which is precisely the regime the method targets.
`mask_diagnostics` in `src/train.py` records this per epoch so a null result on
a sparse dataset can be attributed to the clamp rather than to the method.

With `mask_init = 0.5`, an entity at or above `n̄` gets no bonus, so its mask is
exactly `0.5`; because both sides are masked, a dense (user, item) pair is
scored from representations at `0.25×` the unmasked control's magnitude. The
masked model therefore *starts behind its own baseline*. `mask_init` near `1.0`
makes it start as a functional identity of the baseline instead; both are
available and `0.5` is the default.

```
L1_PENALTY(ids):                 # sparsity regulariser, dense entities only
    m     <- FORWARD(ids)
    dense <- { ids : N[ids] >= n̄ }
    if dense is empty: return 0
    return mean( |m[dense]| )
```

Entities below `n̄` are exempted deliberately: driving their mask toward zero
would fight the exploration bonus meant to keep them open.

---

## 2. Where the mask is applied

### 2.1 DeepCF backbone — the three-rung ladder

`src/models/deepcf.py`, `deepcf_rpucb.py`, `deepcf_rpucb_attn.py`

The input to this backbone is the interaction profile: user `u` is the row
`r_u ∈ {0,1}^{|I|}` of the train interaction matrix, item `i` the column
`c_i ∈ {0,1}^{|U|}`.

```
ALGORITHM DeepCF  (model 1, unmasked control)

SCORE(r_u, c_i):
    # CFNet-rl: representation-learning branch
    p_rl <- MLP_user(r_u)                  # [d]
    q_rl <- MLP_item(c_i)                  # [d]
    z_rl <- p_rl ⊙ q_rl

    # CFNet-ml: matching-function-learning branch
    p_ml <- Linear_user(r_u)               # [d], no bias
    q_ml <- Linear_item(c_i)               # [d], no bias
    z_ml <- MLP_ml( concat(p_ml, q_ml) )

    return Linear_fusion( concat(z_rl, z_ml) )     # scalar logit
```

```
ALGORITHM DeepCF + RP-UCB  (model 2, the PURE MASK test)

SCORE(r_u, c_i, u, i):
    m_u <- UserMask.FORWARD(u)             # [d]
    m_i <- ItemMask.FORWARD(i)             # [d]

    z_rl <- (MLP_user(r_u) ⊙ m_u) ⊙ (MLP_item(c_i) ⊙ m_i)
    z_ml <- MLP_ml( concat( Linear_user(r_u) ⊙ m_u,
                            Linear_item(c_i) ⊙ m_i ) )

    return Linear_fusion( concat(z_rl, z_ml) )
```

Architecture and parameter count are otherwise identical to model 1, so the
`1 → 2` comparison isolates the mask. The `d`-dim user mask is applied both to
the `d`-dim ML embedding and to the RL branch output (width `rl_layers[-1]`);
these are different representation spaces that share a width, and the
constructor asserts `rl_layers[-1] == embed_dim` so the coincidence is explicit
rather than silent.

```
ALGORITHM DeepCF + RP-UCB + Attention  (model 3)

# Identical to model 2 except for the ML fusion.
SCORE(r_u, c_i, u, i):
    ... as model 2 for m_u, m_i, z_rl ...
    z_ml <- MLP_ml( SelfAttentionInteraction( Linear_user(r_u) ⊙ m_u,
                                              Linear_item(c_i) ⊙ m_i ) )
    return Linear_fusion( concat(z_rl, z_ml) )

ALGORITHM SelfAttentionInteraction(a, b):              # src/models/attention.py
    T    <- stack([a, b])                              # [2, d] token sequence
    H    <- MultiHeadAttention(T, T, T)                # each token attends to both
    H    <- LayerNorm(H + T)                           # residual
    return flatten(H)                                  # [2d]
```

The three rungs are what decompose the headline effect:

```
    deepcf        -> deepcf_rpucb        pure mask effect
    deepcf_rpucb  -> deepcf_rpucb_attn   pure attention effect
    deepcf        -> deepcf_rpucb_attn   combined
```

The hypothesis this structure tests: if the mask only pays off when the fusion
is expressive enough to exploit it, it should help where the tower already has
attention (MIND, DCM) and not on bare DeepCF.

### 2.2 MIND backbone — multi-interest, soft routing

`src/models/mind.py`, `mind_model.py`

```
ALGORITHM AdaptiveInterestCount(n_valid, K_max):
    return clamp( floor(log2(max(n_valid, 1))), 1, K_max )

ALGORITHM MINDRouting(E, valid)            # E: [L, d] history bag, valid: [L]
    # B2I dynamic routing (Li et al., CIKM'19), Sec 3.3
    K_u        <- AdaptiveInterestCount(sum(valid), K_max)
    slot_valid <- first K_u slots of K_max are True
    SE         <- E · S                    # ONE shared bilinear map S, not W_ij per pair
    b          <- b_init[1..L]             # logits drawn ONCE at construction, seeded;
                                           # with a shared S, zero init never breaks symmetry
    repeat routing_iters times:
        b     <- b masked to NEG_SCORE wherever (history slot invalid) or (slot >= K_u)
        c     <- softmax(b over interests)         # SOFT assignment
        I_k   <- squash( sum_l c[l,k] * SE[l] )
        b     <- b + <I_k, SE[l]>                  # agreement update
    return interests I [K_max, d], slot_valid

ALGORITHM MIND.SCORE_MULTI(u, c_i, i):
    I, slot_valid <- MINDRouting(history_embeds(u), history_mask(u))
    I             <- MASK_INTERESTS(I, u)          # identity in the control
    q             <- ITEM_EMBEDDING(c_i, i)        # unmasked in the control
    s[k]          <- <I[k], q>   for each k
    return s with invalid slots set to NEG_SCORE

ALGORITHM MIND.SCORE(u, c_i, i):                   # evaluation
    return max over k of SCORE_MULTI(u, c_i, i)

ALGORITHM MIND.POOL_INTERESTS(I, slot_valid, q):   # training only, Sec 3.4
    return LabelAwareAttention(I, target = q, slot_valid)   # [K,d] -> [d]
```

The two masked variants override exactly two hooks, so everything else —
routing, pooling, full-catalog scoring — is shared verbatim with the control:

```
MINDRPUCBMulti (model 5):            # pure mask test for this backbone
    MASK_INTERESTS(I, u)  = I ⊙ UserMask.FORWARD(u)     # [1,d] broadcast over all K
    ITEM_EMBEDDING(c_i,i) = ItemTower(c_i) ⊙ ItemMask.FORWARD(i)

MINDRPUCB (model 6):                 # the K = 1 collapse
    as MINDRPUCBMulti with k_max = 1, adaptive_k = False
    # routing degenerates to weighted pooling + squash: a single adaptively
    # masked user embedding, not a multi-interest model
```

### 2.3 DCM backbone — multi-interest, hard routing

`src/models/dcm.py`, `pinterest_dcm.py`, `pinterest_dcm_rpucb.py`

DCM replaces MIND's soft routing with farthest-point initialisation and hard
single assignment. `mind → dcm` is therefore a routing-rule comparison.

```
ALGORITHM DCM(E, valid)                   # E: [L, d] history bag
    e          <- L2normalize(E)
    slot_valid <- first min(n_valid, K) slots are True
    C          <- VA_FPI_INIT(e, valid)
    repeat routing_iters times:
        C, w <- SINGLE_ASSIGNMENT_ROUTING(E, e, valid, C)
    return C [K, d], w, slot_valid

ALGORITHM VA_FPI_INIT(e, valid)           # Validity-Aware Farthest-Point Init
    penalty  <- 0 where valid, NEG_SCORE elsewhere
    C[1]     <- e[ argmax(penalty) ]      # first VALID item; deterministic, not a random draw
    for j = 2..K:
        sim      <- max over chosen centroids of <e[l], C[·]>
        C[j]     <- e[ argmax(-sim + penalty) ]   # valid item least similar to all chosen
    return C

ALGORITHM SINGLE_ASSIGNMENT_ROUTING(E, e, valid, C)
    sim    <- <e[l], L2normalize(C[k])>            # cosine, for numerical stability
    sim    <- sim masked to NEG_SCORE where not valid
    assign <- argmax_k sim[l, ·]                   # HARD: each item to ONE centroid
    hard   <- onehot(assign) AND valid
    w      <- softmax(sim over items, within each centroid's assigned set) * hard
    w      <- w / max(rowsum(w), 1e-8)
    return squash( sum_l w[l,k] * E[l] ), w
```

Deliberate deviations, both for correctness rather than convenience: cosine
similarity in place of raw dot products, and a deterministic first centroid
instead of a random draw — positives and negatives are scored in *separate*
forward passes within one loss term, and a fresh draw per call would hand one
user two incompatible condition sets inside a single comparison. No `-inf`
appears anywhere: a fully-masked row would softmax to NaN, and `where` would
propagate NaN gradients through the unselected branch, so a finite
`NEG_SCORE` sentinel is used throughout. `slot_valid` is returned because
VA-FPI always emits `K` centroids, re-picking items when a user has fewer than
`K`, which yields duplicate centroids that a later max-over-`K` would otherwise
treat as distinct interests.

```
ALGORITHM PinterestDCM.SCORE_MULTI(u, c_i)        # model 7, unmasked control
    # 1. gather up to max_hist_len train items as an unordered bag (seeded
    #    uniform sample -- no usable timestamps in these datasets)
    # 2. embed each through the item tower's summarization sub-layer
    E, valid       <- history_embeds(u), history_mask(u)
    C, _, sv       <- DCM(E, valid)                       # 3. route into K centroids
    conditions     <- LiteDHEN(C)                         # 4. cross each centroid
    q              <- ItemTower(c_i)                      #    item tower stays single-embedding
    s[k]           <- Linear_fusion( SelfAttentionInteraction(conditions[k], q) )
    return s with invalid slots at NEG_SCORE

SCORE(u, c_i) = max over k of SCORE_MULTI(u, c_i)         # 5. max over K
```

The masked variants are **one class, three configurations** — a config flag
rather than three more model classes:

| key | K | head_mode | mask granularity | user mask shape | user capacity |
|---|---|---|---|---|---|
| `dcm_rpucb_multi` | 7 | `per_slot` | `per_slot` | `K × d` | 448 |
| `dcm_rpucb_kd` | 7 | `concat` | (single wide) | `K·d` | 448 |
| `dcm_rpucb_d` | 1 | `per_slot` | `shared` | `d` | 64 |
| `dcm_rpucb_shared` | 7 | `per_slot` | `shared` | `d` | 448 |

```
ALGORITHM PinterestDCMRPUCB.SCORE_MULTI(u, c_i, i)
    C, sv <- conditions and slot validity, as in model 7
    q     <- ItemTower(c_i) ⊙ ItemMask.FORWARD(i)      # one shared d-dim item mask

    if head_mode == "concat":
        wide <- flatten(C)                             # [K·d]
        wide <- wide ⊙ UserMask.FORWARD(u)             # ONE K·d-dim mask
        U    <- Linear_proj(wide)                      # K·d -> d, meets the d-dim item tower
        return [ Linear_fusion(SelfAttentionInteraction(U, q)) ]   # K = 1, always valid

    else:                                              # per_slot head
        C <- C ⊙ UserMask.FORWARD(u)                   # [K,d] per-slot, or [1,d] broadcast if shared
        s[k] <- Linear_fusion( SelfAttentionInteraction(C[k], q) )
        return s with invalid slots at NEG_SCORE
```

Both `head_mode` settings hold user-side capacity at `K·d = 448` and leave the
item tower at `d`, so `dcm → dcm_rpucb_multi` isolates the mask and
`dcm_rpucb_multi → dcm_rpucb_kd` isolates the head architecture with mask and
capacity fixed. `N_u` is the user's *overall* train count, shared across slots:
no per-condition interaction count exists to base a per-slot bonus on, so
exploration *strength* reflects total history while only *where* each slot
stays open is learned independently.

---

## 3. Training

`src/train.py`, `src/losses.py`, `src/early_stopping.py`

### 3.1 Loss families

Each backbone is trained with the loss its own paper uses — three independent
pairwise wrapper tests, each internally matched on backbone *and* loss, rather
than one loss imposed on architectures whose authors chose otherwise.

| Family | Models | Loss |
|---|---|---|
| `bce` | `deepcf`, `deepcf_rpucb`, `deepcf_rpucb_attn` | BCE with negative sampling |
| `sampled_softmax` | `mind`, `mind_rpucb_multi`, `mind_rpucb` | sampled softmax |
| `sampled_softmax_logq` | `dcm`, `dcm_rpucb_*` | sampled softmax + logQ correction |

```
BCE(s_pos, S_neg):
    return BCEWithLogits(s_pos, 1) + BCEWithLogits(S_neg, 0)

SAMPLED_SOFTMAX(s_pos, S_neg, logq_pos = None, logq_neg = None):
    if logq given: subtract it from the corresponding logits
    logits <- concat(s_pos, S_neg)
    return CrossEntropy(logits, target = 0)

BPR(s_pos, S_neg):                     # robustness check, via loss_override: bpr
    return -mean( log sigmoid(s_pos - S_neg) )

UNIFORM_LOG_Q(|I|) = log(1 / |I|)
```

Note on the logQ term: under exactly-uniform sampling over the full catalog,
`log Q(i)` is a single global constant, and subtracting a constant from every
softmax logit leaves the loss bit-for-bit unchanged. It is wired through the
DCM path anyway so the correction lives where it is specified and becomes
load-bearing the moment sampling stops being uniform.

### 3.2 One training step

```
ALGORITHM COMPUTE_LOSS(model, batch, config)

    # Negatives are block-tiled, NOT interleaved: flat index r = k*B + b is
    # negative slot k of batch element b. Every family relies on this exact
    # layout being identical across the tiled user rows, negative columns,
    # tiled user ids, flat negative ids, and (multi-interest) j*/user vectors.
    B, n_neg <- batch size, num_negatives
    r_tiled  <- repeat(user_rows, n_neg)
    c_neg    <- concat(negative item columns)

    IF family == bce:
        s_pos <- model.SCORE(user_rows, pos_cols, u, i_pos)
        S_neg <- model.SCORE(r_tiled, c_neg, u_tiled, i_neg) reshaped [B, n_neg]
        loss  <- BCE(s_pos, S_neg)

    ELSE IF family == sampled_softmax_logq:          # DCM
        s_k    <- model.SCORE_MULTI(user_rows, pos_cols, u, i_pos)    # [B, K]
        j_star <- argmax_k s_k                       # the POSITIVE selects the condition
        s_pos  <- s_k[b, j_star[b]]
        S_k    <- model.SCORE_MULTI(r_tiled, c_neg, u_tiled, i_neg)
        S_neg  <- S_k[r, j_star_tiled[r]]            # negatives REUSE the positive's j*
        loss   <- SAMPLED_SOFTMAX(s_pos, S_neg,
                                  UNIFORM_LOG_Q(|I|), UNIFORM_LOG_Q(|I|))
        record histogram of j_star                   # diagnostic, see below

    ELSE IF family == sampled_softmax:               # MIND
        I, sv    <- model.GET_USER_INTERESTS(u)
        I        <- model.MASK_INTERESTS(I, u)
        q_pos    <- model.ITEM_EMBEDDING(pos_cols, i_pos)
        user_vec <- model.POOL_INTERESTS(I, sv, q_pos)   # label-aware, ONE vector
        s_pos    <- <user_vec, q_pos>
        S_neg    <- <repeat(user_vec, n_neg), model.ITEM_EMBEDDING(c_neg, i_neg)>
        loss     <- SAMPLED_SOFTMAX(s_pos, S_neg)        # no logQ for MIND

    if loss_override == "bpr":  loss <- BPR(s_pos, S_neg)

    if lambda_l1 > 0:
        loss <- loss + lambda_l1 * ( UserMask.L1_PENALTY(u) if present
                                   + ItemMask.L1_PENALTY(i_pos) if present )
    return loss
```

Both multi-interest families reuse the positive's selection for its negatives
(`j*` for DCM, the pooled vector for MIND). The `j*` histogram is accumulated
per epoch because it diagnoses a specific failure: if one slot wins almost
always, the other conditions never learn to reject negatives, yet evaluation
still takes the max over all `K`.

### 3.3 The run

```
ALGORITHM TRAIN_MODEL(model, dataset, config, seed)

    optimizer <- Adam(lr = 1e-3)
    scheduler <- CosineAnnealing(T_max = max_epochs, eta_min = 1e-5)
    stopper   <- EarlyStopping(patience = 10, min_delta = 1e-4, mode = max)
    monitor   <- config.early_stopping_metric            # HR@100

    for epoch in 1..max_epochs:                          # max_epochs = 100
        train_loss <- one pass of COMPUTE_LOSS over the train loader
        val        <- EVALUATE_SPLIT(model, "val", full catalog, all users)

        if stopper.STEP(val[monitor], epoch) is an improvement:
            SAVE_CHECKPOINT(model, epoch, val, resolved_config, seed)

        log( train_loss, per-epoch timings, mask saturation, j* histogram, val metrics )
        scheduler.STEP()
        if stopper.should_stop: break

    LOAD_CHECKPOINT(best)                                # restore best epoch
    test <- EVALUATE_SPLIT(model, "test", full catalog, ALL users)   # ONCE
    pop  <- EVALUATE_POPULARITY("test", same exclusions, same tie policy)
    return test, pop, diagnostics

ALGORITHM EarlyStopping.STEP(score, epoch)
    improved <- (best is None) or (score > best + min_delta)    # mode = max
    if improved: best, best_epoch, waited <- score, epoch, 0
    else:        waited <- waited + 1
    should_stop <- (waited >= patience)
    return improved
```

Model selection reads the **validation** split only; the test split is touched
exactly once, by the restored best checkpoint, and every reported metric comes
from that single evaluation. (`min_delta` guards against declaring victory on
floating-point noise, which with patience alone lets a plateaued run drift for
the full `max_epochs`.)

---

## 4. Data, splits and negative sampling

`src/data/dataset.py`

```
ALGORITHM LOAD(data_path, seed, num_negatives)
    train_pairs      <- read train.rating
    test_item[u]     <- read test.rating                 # upstream leave-one-out, untouched
    user_train_items <- {u: set of items}

    val_item, n_skipped <- CARVE_VAL_SPLIT(user_train_items, seed)

    # The dense matrices that back BOTH model inputs and the RP-UCB counts are
    # rebuilt from the REDUCED train split. Leaving the val item in them would
    # leak its membership straight into every model's input features, since the
    # rows/columns literally encode "has this user interacted with this item".
    interaction_rows[u]  <- indicator over items, reduced train split
    interaction_cols[i]  <- indicator over users, reduced train split
    user_interaction_counts[u] <- |reduced train items of u|      # N_u for the mask
    item_interaction_counts[i] <- |reduced train users of i|      # N_i for the mask

ALGORITHM CARVE_VAL_SPLIT(user_train_items, seed)
    # No usable timestamps in these datasets, so the val item is a seeded
    # uniform random pick, not a "most recent" pick.
    rng <- Random(seed)
    for u in sorted(users):
        if |items of u| <= min_train_remaining:
            skip u                        # cannot donate without emptying train;
                                          # u is absent from val, and the count is reported
        else:
            val_item[u] <- rng.choice(items of u); remove it from train
    return val_item, n_skipped

ALGORITHM RecTrainDataset.GET_ITEM(idx)   # runs inside DataLoader workers
    (u, i) <- train_pairs[idx]
    neg    <- []
    while |neg| < num_negatives:
        draw a block of candidates uniformly from 0..|I|-1
        append each candidate not in user_train_items[u]
    return {user: u, pos_item: i, neg_items: neg}
```

Worker seeding is explicit (`seed_worker` + an explicit `generator`): PyTorch
reseeds its own RNG per worker but not NumPy's, so under the fork start method
every worker would inherit identical NumPy state and draw *the same* negatives
— an 8× collapse in negative diversity, silent.

`test.negative` from the upstream release is deliberately **not** read; see Section 5.

### 4.1 Datasets, and the preprocessing gate

`src/data/preprocess/common.py`, `configs/datasets/*.yaml`

Five datasets, spanning two and a half orders of magnitude of sparsity — which
is the axis the central hypothesis is about.

| Dataset | Users | Items | Interactions | Sparsity |
|---|---:|---:|---:|---:|
| ml-1m | 6,040 | 3,706 | 1,000,209 | 95.53% |
| lastfm | 1,741 | 2,665 | 69,149 | 98.51% |
| citeulike-a | 5,551 | 16,980 | 204,986 | 99.78% |
| AMusic | 1,776 | 12,929 | 46,087 | 99.80% |
| AToy | 3,137 | 33,953 | 84,642 | 99.92% |

Four are taken from the DeepCF benchmark release (upstream leave-one-out test
split, untouched); citeulike-a is built from the raw `users.dat`. The splits
are **not** uniformly k-core filtered: ml-1m and lastfm have at least 20
interactions per user, while AMusic and AToy go down to one per user and one
per item. Each dataset's `manifest.json` records the per-dataset minimums.

Preprocessing is gated: a dataset is accepted only if its recomputed
statistics match the table above exactly (sparsity to two decimals), and only
if every integrity field is zero.

```
ALGORITHM VERIFY_DATASET(name, train.rating, test.rating)
    stats <- recompute users, items, interactions, sparsity
    mismatches <- [ field for field in stats if stats[field] != EXPECTED[name][field] ]

    INTEGRITY FIELDS, all of which must be 0:
        duplicate_train_rows            duplicate_test_rows
        test_item_in_own_train          users_without_test_row
        users_with_multiple_test_rows   unused_user_ids
        unused_item_ids

    also record, per dataset: sha256 of each rating file, interactions-per-user
    and -per-item minimum/median, count below 5, and the number of test users
    with no train interactions at all (the cold-positive fraction that
    Section 5.1's tie policy exists to handle)

    write all of it to data/<name>/manifest.json      # tracked; rating files are not
```

The two item counts differ from an earlier planning estimate (AMusic 12,926,
AToy 33,951); the upstream files contain 12,929 and 33,953 distinct items, both
with contiguous ids and no gaps, matching the DeepCF paper. The table above is
the corrected one. Sparsity is unchanged at two decimals.

---

## 5. Evaluation

`src/evaluate.py`, `src/metrics.py`

Primary protocol: **full-catalog** ranking. Metrics computed against a sampled
negative set do not preserve model ordering even in expectation (Krichene &
Rendle, KDD'20), and two of the five reported metrics are not measurable under
a 100-candidate pool at all — HR@100 is identically 1.0, and Coverage@10
describes sampled pools rather than the catalog.

```
ALGORITHM EVALUATE_SPLIT(model, split, max_users, seed)
    ratings  <- held-out (user, item) pairs for split, optionally a seeded subsample
    item_enc <- model.ENCODE_ITEMS(all item columns, all item ids)   # ONCE per evaluation
    acc      <- FullCatalogMetrics(|I|, item_vectors = interaction_cols)

    for each batch of users:
        user_enc <- model.ENCODE_USERS(rows[u], u)
        scores   <- model.SCORE_ENCODED(user_enc, item_enc)          # [B, |I|]
        APPLY_EXCLUSIONS(scores, split)        # train items, plus val at test time, -> -inf
        warm     <- (N_i[positive] > 0) AND (N_u[user] > 0)
        acc.UPDATE(scores, positives, warm_mask = warm)

    return acc.COMPUTE()
```

Scoring goes through the `encode / score_encoded` contract rather than the
pairwise forward pass: the pairwise path consumes raw interaction profiles
(`|I| + |U|` floats per pair), so tiling it across a catalog materialises tens
of gigabytes per chunk. Encoding each side once at `d = 64` removes that and
lets the item encoding be reused across every user batch. Each family supplies
its own `score_encoded`, including the max-over-`K` reduction, so there is no
per-model branching in the evaluator.

### 5.1 Ranking, and why ties are not a detail

```
ALGORITHM RANKS_OF_POSITIVES(scores, positives, tie_policy, tie_atol)
    s_pos     <- scores[b, positives[b]]
    n_greater <- |{ j : scores[b,j] - s_pos >  tie_atol }|
    n_tied    <- |{ j : |scores[b,j] - s_pos| <= tie_atol }| - 1   # -1 drops the positive

    optimistic:  rank = 1 + n_greater
    pessimistic: rank = 1 + n_greater + n_tied
    mid:         rank = 1 + n_greater + n_tied / 2      # DEFAULT
```

An item with no training interactions has an all-zero column, so every model's
item tower maps all such items to one shared embedding and they all take the
same score; a user with no training history is worse still — for the MIND
family the interest vectors come out exactly zero, so every item scores exactly
`0.0`. Under the optimistic convention both are rank 1. The default `mid` is
the expected rank under random tie-breaking: unbiased, and it makes both cold
cases misses for every model equally rather than free hits for whichever
model's constant happens to sit high. Tie detection uses a tolerance rather
than `==` because identical inputs can differ in the last ulp across chunks of
a batched matmul.

This matters because cold fractions **rise with sparsity**, which is the exact
axis the central hypothesis is about: an optimistic-convention artifact would
grow along the same axis as the effect being tested and be indistinguishable
from it. The gap between `optimistic` and `mid` on a run *is* the size of that
artifact, so `optimistic` remains available as a sensitivity check.

### 5.2 Reported metrics

```
HR@k(rank)   = 1 if rank <= k else 0
NDCG@k(rank) = 1 / log2(rank + 1) if rank <= k else 0     # one relevant item => IDCG = 1
Coverage@k   = |distinct items in any user's top-k| / |I|  # a run property, not a mean
ILD@k        = mean over users of mean pairwise cosine DISTANCE within their top-k,
               using the co-interaction columns as item vectors
```

Reported: `HR@10`, `HR@100`, `NDCG@10`, `Coverage@10`, `ILD@10`, each over all
evaluated users **and** over the warm subset (`_warm` suffix), plus the tie
diagnostics `mean_ties_at_positive` and `frac_positives_with_ties`. Cold
positives are unrankable by construction rather than by model quality, so both
the headline number and the number that isolates what models can actually rank
are on the record.

### 5.3 Non-personalised reference

```
ALGORITHM EVALUATE_POPULARITY(split)
    # Same split, same exclusions, same tie policy; model-free, one broadcast.
    scores <- item_interaction_counts broadcast over the user batch
    ... identical ranking and metric path ...
```

Every result has to survive the question "is this beating *recommend the most
popular items*?". Cold items have count zero, land at the bottom, and tie with
each other — the same treatment the tie policy gives them for every real model.

### 5.4 Secondary protocol: sampled negatives

`src/sampled_eval.py`, `experiments/make_negatives.py`

Reported alongside the primary metrics so the numbers can also be read on the
scale the original DeepCF evaluation used.

```
ALGORITHM BUILD_NEGATIVES(dataset)        # run once, frozen, sha256 in a manifest
    for each user u:
        pool    <- items u never interacted with in the ORIGINAL train or test rating
        neg[u]  <- 999 items sampled uniformly WITHOUT replacement, in random order
    # The first 99 of a uniformly random ordered sample are themselves a uniform
    # 99-subset, so ONE stored file serves both protocols with one hash.
    # Identical negatives for every model and seed => comparisons stay paired.

ALGORITHM EVALUATE_WITH_NEGATIVES(model, dataset)
    for each batch of users:
        scores <- the SAME full-catalog score matrix as the primary evaluation
        APPLY_EXCLUSIONS(scores)
        for n in {99, 999}:
            cand <- columns { positive } ∪ first n of neg[u]
            rank <- RANKS_OF_POSITIVES(cand scores, positive, same tie policy)
            accumulate HR@{1,5,10}, NDCG@10      for n = 99
            accumulate HR@100, NDCG@100          for n = 999
```

`HR@100` cannot be reported on the 99-negative set: with 100 candidates the
positive is always in the top 100. The 999-negative set gives it the meaning
`HR@10` has on the 99-negative set.

Two checks run on every checkpoint:

```
REPRODUCTION CHECK:   recompute the full-catalog test metrics in the same pass
                      and compare with the ones stored at training time. A
                      checkpoint that does not reproduce its own numbers was
                      reloaded into the wrong model or the wrong data.

ANALYTIC EXPECTATION: given the positive's full-catalog standing, the number of
                      sampled negatives outranking it is HYPERGEOMETRIC, so the
                      expected sampled hit rate is computable with no sampling
                      noise. A large empirical gap means a bug in the sampling
                      or the gathering. (Approximate when ties are common, so a
                      check rather than a reported metric.)
```

---

## 6. Hyperparameter protocol

`configs/base.yaml`, `src/config.py`, `src/tuning.py`, `select_beta.py`

All hyperparameters are **shared and fixed** across datasets and models; `β` is
the only tuned one, and it is tuned on validation only. The config loader
*rejects* a dataset or model file that tries to override a shared key, which
structurally prevents a silent per-dataset override.

```
d = 64            K = 7             max_hist_len = 50      routing_iters = 3
rl_layers = ml_layers = [512, 256, 128, 64]                attn_heads = 2
gamma_init = 2.0  mask_init = 0.5   lambda_l1 = 1e-4
lr = 1e-3         lr_min = 1e-5     Adam + cosine          dropout = 0.0
num_negatives = 8 max_epochs = 100  patience = 10          min_delta = 1e-4
early_stopping_metric = HR@100      val_subsample_size = null (full val set)
tie_policy = mid  tie_atol = 1e-6   base_seed = 42, 3 seeds (42, 43, 44)

Merge order: base.yaml -> datasets/<name>.yaml -> models/<key>.yaml -> CLI.
The fully resolved config is written into every checkpoint and every results
JSON, so what actually ran is auditable without re-deriving the merge.
```

### 6.1 Selecting β

```
ALGORITHM SELECT_BETA(grid = [0.0, 0.25, 0.5, 1.0, 2.0])

    # One representative masked model per family is swept, not all seven:
    # beta is a single per-family value, so sweeping the others would
    # multiply cost without adding a degree of freedom.
    sweep <- { deepcf: deepcf_rpucb, mind: mind_rpucb_multi, dcm: dcm_rpucb_multi }

    for each (dataset, model, beta) in the sweep:
        # NOT max(val_metrics_at_best): that is a max over epochs of a possibly
        # subsampled estimate, so it is biased upward, and biased MORE for the
        # noisiest settings. Each grid point's best checkpoint is re-scored once
        # on the FULL validation set, and selection runs on that.
        record[dataset, model, beta] <- re-score best checkpoint on full val

    for each family:
        rows <- (dataset, model) pairs in this family
        drop a row if any grid point is missing              # an absence, not a loss
        drop a row if the metric is 0 at every grid point    # carries no signal
        # HR@10 on ml-1m and on AToy differ by more than an order of magnitude,
        # so a plain mean across datasets is just the densest dataset voting.
        for each row: ranks <- average_ranks(scores); normalised <- scores / max
        beta*  <- argmin over grid of mean rank across rows
                  (tie-break: mean normalised score; both printed)
        report per-row scores and ranks, dropped rows and why, and how often the
        cheap per-epoch subsampled signal would have chosen differently
        also report the selection under HR@10, HR@100 and NDCG@10 side by side,
        so a beta that wins only under the selection metric is visible as such

    write beta* to every masked model in the family (not just the swept one)
```

---

## 7. Model matrix

`src/models/__init__.py`, `src/models/registry.py`

| # | Key | Backbone | Mask | Role |
|---|---|---|---|---|
| 1 | `deepcf` | DeepCF | — | unmasked control |
| 2 | `deepcf_rpucb` | DeepCF | user + item, shared `d` | pure mask effect |
| 3 | `deepcf_rpucb_attn` | DeepCF + self-attn fusion | user + item, shared `d` | mask + attention |
| 4 | `mind` | MIND (soft routing, adaptive `K_u`) | — | unmasked control |
| 5 | `mind_rpucb_multi` | MIND | user + item, shared `d` | pure mask effect |
| 6 | `mind_rpucb` | MIND, `K = 1` | user + item, shared `d` | single-embedding collapse |
| 7 | `dcm` | DCM (VA-FPI + SAR, `K = 7`) | — | unmasked control |
| 8 | `dcm_rpucb_multi` | DCM | user `K × d` per-slot, item `d` | pure mask effect |
| 9 | `dcm_rpucb_kd` | DCM, concat head | user `K·d` wide, item `d` | head architecture |
| 10 | `dcm_rpucb_d` | DCM, `K = 1` | user `d` shared, item `d` | capacity control |
| — | `dcm_rpucb_shared` | DCM, `K = 7`, shared mask | user `d` shared, item `d` | symmetric comparison vs #5, outside the main matrix |

Models are built by signature-filtered keyword injection from two distinct
sources, with the per-model fixed kwargs applied last so a stray config value
cannot turn (say) `dcm_rpucb_d` back into a seven-condition model:

```
ALGORITHM BUILD_MODEL(model_name, dataset, config)
    cls, fixed <- MATRIX_MODELS[model_name]

    candidates <- CONFIG_KWARGS(config)      # scalars/lists from the merged YAML;
                                             # reproducible from the config alone
    candidates <- candidates + DATASET_KWARGS(dataset)
                                             # tensors from the TRAIN split:
                                             # interaction counts, dense item matrix,
                                             # per-user history. Never serialised into
                                             # a results file; change with the seed,
                                             # because val is carved per seed.
    candidates <- candidates + fixed         # the model matrix (Section 7) wins

    accepted <- ACCEPTED_KWARGS(cls)
    return cls( accepted subset of candidates, num_users, num_items )

ALGORITHM ACCEPTED_KWARGS(cls)
    # Walk the MRO. inspect.signature reports **kwargs as a SINGLE parameter
    # named "kwargs"; it does not expand into the names reachable through it.
    # A naive membership test therefore drops every argument a forwarding
    # subclass does not name explicitly -- which, for the MIND variants, meant
    # training on all-zero history bags with counts = None, making n̄ = 1 and
    # the exploration term ln(1/1) = 0 for every user: RP-UCB entirely inert,
    # with plausible-looking metrics and no error anywhere.
    names <- {}
    for klass in MRO(cls):
        names <- names + explicit parameter names of klass.__init__
        if klass.__init__ does NOT declare **kwargs: break
    return names
```

---

## 8. Reproducibility

`src/reproducibility.py`, `src/checkpoint.py`, `src/utils.py`, `main.py`

```
ALGORITHM RUN_EXPERIMENT(model_name, dataset_name, seeds, config)
    for seed in seeds:                                  # 42, 43, 44
        SET_GLOBAL_SEED(seed)                           # torch, numpy, random, cuda;
                                                        # once, BEFORE any dataset or
                                                        # model object exists
        dataset <- RecDataset(data_path, num_negatives, seed)   # val carved per seed
        model   <- BUILD_MODEL(model_name, dataset, config)
        result  <- TRAIN_MODEL(model, dataset, config, seed)

        SAVE_RUN_RESULT(result + provenance)            # atomic temp-write + rename

PROVENANCE recorded with every run:
    git_sha, seed, torch version, backend (cuda/rocm), cuda/hip version,
    gpu name and memory, duration, determinism settings, the fully RESOLVED
    config, the model spec (class + fixed kwargs), and the dataset manifest
    (row/column counts and the sha256 of each rating file)

--skip-existing resumes at RUN granularity, and only after confirming the
stored run used the same settings, so a config change cannot be silently
inherited from a previous run's results file.
```

Each dataset directory carries a tracked `manifest.json` with interaction
counts, per-user/per-item minimums and the sha256 of each rating file; the
rating files themselves are not tracked. `experiments/verify_data.py` checks a
copy of the data against the committed manifest, so the data a run used is
provable rather than assumed. The frozen sampled-evaluation negatives are
hashed the same way, and record the hashes of the rating files they were drawn
from, so negatives can never be paired with a different version of the data.

---

## 9. Aggregation and significance testing

`src/utils.py`, `aggregate.py`

Each run writes one JSON per (dataset, model, seed). Aggregation is mean ± std
across whichever seed files exist, and every comparison is **paired by seed**.

```
ALGORITHM AGGREGATE(dataset, model)
    runs <- every seed file under results/<dataset>/<model_slug>/
    if none: return None                          # a missing cell prints as '---'
    for each metric: report mean and std across runs

ALGORITHM PAIRED_TTEST(dataset, model_a, model_b, metric)
    a, b   <- metric per seed for each model
    common <- seeds present for BOTH models       # pair on seed, not on position
    if |common| < 2: return None                  # not an estimate, an absence
    t, p   <- paired t-test over the common seeds
    return n, seeds, mean_a, mean_b, delta = mean_b - mean_a, t, p
```

The comparison structure is encoded directly rather than assembled per report,
so every run of the aggregator tests the same eleven contrasts:

| Baseline | Variant | What it isolates |
|---|---|---|
| `deepcf` | `deepcf_rpucb` | pure mask effect (DeepCF) |
| `deepcf_rpucb` | `deepcf_rpucb_attn` | pure attention effect (DeepCF) |
| `deepcf` | `deepcf_rpucb_attn` | combined mask + attention (DeepCF) |
| `mind` | `mind_rpucb_multi` | pure mask effect (MIND) |
| `mind_rpucb_multi` | `mind_rpucb` | architecture + capacity effect (MIND) |
| `mind` | `mind_rpucb` | headline efficiency (MIND) |
| `dcm` | `dcm_rpucb_multi` | pure mask effect (DCM) |
| `dcm_rpucb_multi` | `dcm_rpucb_kd` | pure architecture effect (DCM) |
| `dcm_rpucb_kd` | `dcm_rpucb_d` | capacity effect (DCM) |
| `dcm` | `dcm_rpucb_kd` | headline: K heads vs 1 gated embedding (DCM) |
| `dcm` | `dcm_rpucb_d` | RP-UCB vs multi-interest at 1/7 capacity (DCM) |

**Three seeds gives very little power.** The p-values are reported as
suggestive, not confirmatory, and the table header says so wherever they are
printed — a table of p-values with no such line beside it is exactly how a
suggestive result becomes a claimed one.

Two coverage questions are reported alongside the tables, because both are much
cheaper to learn early than at write-up time: which cells are missing or
failed, and how many runs hit the `max_epochs` ceiling instead of stopping
early. A high count of the latter means 100 epochs was too low.

A `tag` namespaces non-default runs — the β sweep, the `mask_init` parity-start
check, the BPR robustness pass, the optimistic-tie sensitivity check — into
their own results and checkpoint trees. Without it every variant would write to
the main-matrix path and either overwrite a real result or be skipped as though
it were one.
