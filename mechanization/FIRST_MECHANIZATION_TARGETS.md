# First Mechanization Targets

Target order (easiest -> hardest), for immediate Lean proving workflow:

1. `deltaSum_append`
   - Why first: purely list-fold algebra over `Delta`; no path-level predicates.
   - Dependencies: `zeroDelta`, `HAdd Delta`, `add_assoc_delta`.

2. `pathDelta_append`
   - Why second: direct corollary of `deltaSum_append` plus `List.map_append`.
   - Dependencies: `deltaSum_append`.

3. `broadClosedComposition`
   - Why third: combines several structural induction lemmas over broad paths.
   - Dependencies:
     - `broadPath_head_sum`
     - `broadPath_dlt_zero`
     - `broadPath_dlp_zero`
     - `broadPath_dln_zero`.

4. `weakenedMixedComposition`
   - Why hardest in this first pass: introduces mixed decomposition (`anchors + blocks`) and requires joining:
     - broad-anchor composition facts,
     - block-neutral accumulation lemmas,
     - final mixed-delta combination argument.
   - Dependencies:
     - `broadClosedComposition`
     - `blocksDelta_dhp_zero`
     - `blocksDelta_dlt_zero`
     - `blocksDelta_dlp_zero`
     - `blocksDelta_dln_zero`.

## Suggested proving sequence

Work in this order:

1) complete `deltaSum_append`  
2) derive `pathDelta_append`  
3) prove each broad-path component lemma  
4) package into `broadClosedComposition`  
5) prove each block-neutral component lemma  
6) finish `weakenedMixedComposition`.
