# Exact comparator audit

The historical exact shared kernel searched [0,m] at each local table. A node's
ancestor ownership often rules out rank m, or many other ranks, so a shared stage
could execute an unnecessary correction round. That is especially material for
three/four-record learned leaves. The prior 4K learned gate savings are therefore
historical observations against a weaker exact kernel, not a conclusion against
the repaired baseline.

The final exact competitor computes both owned endpoint ranks before catalog
construction. Guarded variants restrict the actual active domain, including the
rightmost leaf, while paying their coherent predicates and all inverses. Generic
binary and constant/single-pivot specializations compete by complete costs.
Local rank widths are shared fairly with learned kernels. No duplicate key,
missing threshold, wide gap or absent-query threshold is excluded for convenience.

The following is a controlled, legitimate real-data eight-record Books sample,
identical topology F4/leaf2 and unchanged public output/epsilon. These first P1
measurements intentionally use the wide local representation to isolate the exact
window/guard/pivot change. J includes one complete point and one complete range.

| Kernel | Combined native gates J | Maximum circuit logical width |
|---|---:|---:|
| Original legacy exact | 470,615 | 280 |
| Owned exact, no guard, binary | 470,831 | 288 |
| Owned exact, extreme guard, binary | 416,957 | 290 |
| Owned exact, extreme guard, pivot | 394,061 | 283 |

Source: [p1_same_topology.json](evidence/p1_same_topology.json). The unguarded
version is slightly worse, illustrating why a theoretical window reduction must
be evaluated with all descriptor/arithmetic overhead. Guard/pivot saves gates
but does not lower width in this example. Wide/narrow parity and a separate
complete-resource narrow-rank improvement are tested in `test_final_kernel.py`.

E0/E+ are independently tuned exact searches, not the balanced A1 control.
The optimizer can prefer a deeper exact tree of tiny pivot/constant domains.
Such a result is legitimate under direct explicit QROM and must not be hidden
to promote learned shallowness. Joint structural/model proposals are considered
without forcing their selection. The flat single-table binary control uses the
same explicit record/payload lookup and point/range interface; its measured
results are recorded separately in `results.md`.

A selected learned topology is attributed only after removing all its models
and selecting the best supported exact guard/binary/pivot alternative on that
frozen topology. This diagnostic is distinct from an independently tuned exact
layout. If the same topology has a cheaper exact representation, any end-to-end
saving cannot be credited specifically to learning. A conditional or negative
learned outcome is acceptable.

The external Quantum B+ Tree was not reconstructed under this native gate and
coherent endpoint contract. Its abstract QRAM I/O counts are not substituted for
an implemented baseline. See `positioning.md` for the primary-source comparison.

## Completed controlled follow-up

The best evaluated local 4K candidate is also compared with an optimized exact
representation on its frozen topology and with an algebraically equivalent
absolute predictor. Model removal evaluates all four guard/kernel alternatives;
the equivalent predictor uses B_absolute=B_local-A*base with unchanged precision,
predictions and error certificate. Both are separate post-selection diagnostics,
not extra search donated to L+.

| Dataset | Strong E+ J / Q | Optimized exact on learned topology J / Q | Local learned J / Q | Equivalent absolute J / Q |
|---|---:|---:|---:|---:|
| Books | 13,358,109 / 329 | 21,255,267 / 339 | 15,722,799 / 509 | 16,209,471 / 473 |
| Facebook | 14,519,046 / 521 | 22,855,332 / 531 | 16,212,708 / 695 | 17,824,128 / 711 |

There is a real local gate effect within the frozen learned topology, and a
separate representation effect with identical predictions. Neither establishes
an end-to-end win against the independently tuned exact layout. Books shows that
reducing arithmetic width can still cost extra qubits after base/coordinate
workspace is counted. Facebook improves both metrics relative to equivalent
absolute execution, while remaining dominated by E+. The exact fixed-topology
insertion diagnostic finds only constant/pivot owned domains on E0 and retains
it without forcing a model. Original positive-slope regression also retains E0
under its separate matched post-parent budget.
