# Application demo: symbolic cleanup on softmax/log-likelihood-style expressions.

This is a practical demonstration, not additional theorem proof.

## 1) Setup

- **Expression family:** synthetic nested softmax/log-likelihood-style exp-log expressions
- **Comparison:** baseline simplification vs baseline + broad-law compression
- **Sample size:** 10

## 2) Baseline rules

- `log(exp(x)/y) -> x - log(y)`
- `exp(log p - log q) -> p/q`

## 3) Broad-law rule

- `P[a, P[(exp(u) - log(v)), w]] -> P[a, ((exp(exp(u))/w) - log(v))]`

## 4) Aggregate metrics

- **Avg broad minus baseline product-head count:** -1.000
- **Avg broad minus baseline depth:** 0.900
- **Log-count preservation rate (broad vs before):** 0.700
- **Avg canonical endpoint similarity (baseline):** 0.7489
- **Avg canonical endpoint similarity (broad):** 1.0000
- **Avg human readability (baseline):** 81.220
- **Avg human readability (broad):** 81.810

## 5) 10 before/after examples

### Example 1
- **Before:** `P[alpha, P[(exp(score_i) - log(Z)), w]]`
- **Baseline:** `P[alpha, P[(exp(score_i) - log(Z)), w]]`
- **Broad-law compression:** `P[alpha, ((exp(exp(score_i)) / w) - log(Z))]`
- **Product-head count (before/baseline/broad):** 2 / 2 / 1
- **Log counts (before/baseline/broad total):** 1 / 1 / 1
- **Depth (before/baseline/broad):** 5 / 5 / 6
- **Canonical endpoint similarity (baseline/broad):** 0.7952 / 1.0000
- **Human readability (baseline/broad):** 84.450 / 84.900

### Example 2
- **Before:** `P[beta, P[(exp((score_j - log(temp))) - log(norm_j)), m]]`
- **Baseline:** `P[beta, P[(exp((score_j - log(temp))) - log(norm_j)), m]]`
- **Broad-law compression:** `P[beta, ((exp(exp((score_j - log(temp)))) / m) - log(norm_j))]`
- **Product-head count (before/baseline/broad):** 2 / 2 / 1
- **Log counts (before/baseline/broad total):** 2 / 2 / 2
- **Depth (before/baseline/broad):** 7 / 7 / 8
- **Canonical endpoint similarity (baseline/broad):** 0.8571 / 1.0000
- **Human readability (baseline/broad):** 79.600 / 80.050

### Example 3
- **Before:** `P[gamma, P[(exp(logit_k) - log(P[Zk, scale])), r]]`
- **Baseline:** `P[gamma, P[(exp(logit_k) - log(P[Zk, scale])), r]]`
- **Broad-law compression:** `P[gamma, ((exp(exp(logit_k)) / r) - log(P[Zk, scale]))]`
- **Product-head count (before/baseline/broad):** 3 / 3 / 2
- **Log counts (before/baseline/broad total):** 1 / 1 / 1
- **Depth (before/baseline/broad):** 6 / 6 / 6
- **Canonical endpoint similarity (baseline/broad):** 0.8381 / 1.0000
- **Human readability (baseline/broad):** 80.150 / 82.000

### Example 4
- **Before:** `P[theta, P[(exp(score_a) - log(normalizer_a)), exp((log(p_a) - log(q_a)))]]`
- **Baseline:** `P[theta, P[(exp(score_a) - log(normalizer_a)), (p_a / q_a)]]`
- **Broad-law compression:** `P[theta, ((exp(exp(score_a)) / (p_a / q_a)) - log(normalizer_a))]`
- **Product-head count (before/baseline/broad):** 2 / 2 / 1
- **Log counts (before/baseline/broad total):** 3 / 1 / 1
- **Depth (before/baseline/broad):** 6 / 5 / 6
- **Canonical endpoint similarity (baseline/broad):** 0.7040 / 1.0000
- **Human readability (baseline/broad):** 83.750 / 84.200

### Example 5
- **Before:** `P[eta, P[(exp((score_b - log(tau_b))) - log(normalizer_b)), exp((log(p_b) - log(q_b)))]]`
- **Baseline:** `P[eta, P[(exp((score_b - log(tau_b))) - log(normalizer_b)), (p_b / q_b)]]`
- **Broad-law compression:** `P[eta, ((exp(exp((score_b - log(tau_b)))) / (p_b / q_b)) - log(normalizer_b))]`
- **Product-head count (before/baseline/broad):** 2 / 2 / 1
- **Log counts (before/baseline/broad total):** 4 / 2 / 2
- **Depth (before/baseline/broad):** 7 / 7 / 8
- **Canonical endpoint similarity (baseline/broad):** 0.7550 / 1.0000
- **Human readability (baseline/broad):** 78.900 / 79.350

### Example 6
- **Before:** `P[phi, P[(exp(score_c) - log(normalizer_c)), P[kappa, rho]]]`
- **Baseline:** `P[phi, P[(exp(score_c) - log(normalizer_c)), P[kappa, rho]]]`
- **Broad-law compression:** `P[phi, ((exp(exp(score_c)) / P[kappa, rho]) - log(normalizer_c))]`
- **Product-head count (before/baseline/broad):** 3 / 3 / 2
- **Log counts (before/baseline/broad total):** 1 / 1 / 1
- **Depth (before/baseline/broad):** 5 / 5 / 6
- **Canonical endpoint similarity (baseline/broad):** 0.6720 / 1.0000
- **Human readability (baseline/broad):** 81.550 / 82.000

### Example 7
- **Before:** `P[mu, P[(exp((s_d - log(tau_d))) - log(Z_d)), P[g1, g2]]]`
- **Baseline:** `P[mu, P[(exp((s_d - log(tau_d))) - log(Z_d)), P[g1, g2]]]`
- **Broad-law compression:** `P[mu, ((exp(exp((s_d - log(tau_d)))) / P[g1, g2]) - log(Z_d))]`
- **Product-head count (before/baseline/broad):** 3 / 3 / 2
- **Log counts (before/baseline/broad total):** 2 / 2 / 2
- **Depth (before/baseline/broad):** 7 / 7 / 8
- **Canonical endpoint similarity (baseline/broad):** 0.7227 / 1.0000
- **Human readability (baseline/broad):** 76.700 / 77.150

### Example 8
- **Before:** `P[nu, P[(exp(score_e) - log(Z_e)), (extra_e / den_e)]]`
- **Baseline:** `P[nu, P[(exp(score_e) - log(Z_e)), (extra_e / den_e)]]`
- **Broad-law compression:** `P[nu, ((exp(exp(score_e)) / (extra_e / den_e)) - log(Z_e))]`
- **Product-head count (before/baseline/broad):** 2 / 2 / 1
- **Log counts (before/baseline/broad total):** 1 / 1 / 1
- **Depth (before/baseline/broad):** 5 / 5 / 6
- **Canonical endpoint similarity (baseline/broad):** 0.6903 / 1.0000
- **Human readability (baseline/broad):** 83.750 / 84.200

### Example 9
- **Before:** `P[xi, P[(exp(score_f) - log(norm_f)), exp((log(p_f) - log(q_f)))]]`
- **Baseline:** `P[xi, P[(exp(score_f) - log(norm_f)), (p_f / q_f)]]`
- **Broad-law compression:** `P[xi, ((exp(exp(score_f)) / (p_f / q_f)) - log(norm_f))]`
- **Product-head count (before/baseline/broad):** 2 / 2 / 1
- **Log counts (before/baseline/broad total):** 3 / 1 / 1
- **Depth (before/baseline/broad):** 6 / 5 / 6
- **Canonical endpoint similarity (baseline/broad):** 0.6542 / 1.0000
- **Human readability (baseline/broad):** 83.750 / 84.200

### Example 10
- **Before:** `P[omega, P[(exp((score_g - log(temp_g))) - log(norm_g)), tail_g]]`
- **Baseline:** `P[omega, P[(exp((score_g - log(temp_g))) - log(norm_g)), tail_g]]`
- **Broad-law compression:** `P[omega, ((exp(exp((score_g - log(temp_g)))) / tail_g) - log(norm_g))]`
- **Product-head count (before/baseline/broad):** 2 / 2 / 1
- **Log counts (before/baseline/broad total):** 2 / 2 / 2
- **Depth (before/baseline/broad):** 7 / 7 / 8
- **Canonical endpoint similarity (baseline/broad):** 0.8000 / 1.0000
- **Human readability (baseline/broad):** 79.600 / 80.050

## 6) Caveat

- This is a synthetic symbolic stress demo and not yet a real ML benchmark.