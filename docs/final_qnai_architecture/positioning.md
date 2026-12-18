# Research positioning

Metadata and relevant claims were checked against the primary sources on
17 December 2026. These sources position the work; they are not reproduced
external implementations under the QNAI circuit cost model.

Ferragina and Vinciguerra's [PGM-index paper](https://www.vldb.org/pvldb/vol13/p1162-ferragina.pdf),
*The PGM-index: a fully-dynamic compressed learned index with provable worst-case
bounds*, PVLDB 13(8), 1162–1175 (2020), DOI
[10.14778/3389133.3389135](https://doi.org/10.14778/3389133.3389135), already combines
bounded rank approximation and exact correction. It also supports updates and
resource tuning. Affine prediction with error bounds is not a new QNAI invention.
QNAI instead asks what the complete coherent implementation costs.

Liu, You and Wong's [Quantum B+ Tree](https://arxiv.org/html/2405.20416v1),
*First Tree-like Quantum Data Structure: Quantum B+ Tree*, arXiv:2405.20416 (2024),
studies range results as quantum states. Its static algorithm combines a global
classical search with a local quantum search. It also develops dynamic and
multidimensional extensions. Its memory-access model and query interface differ
from this work's fully coherent endpoint/path execution and explicit decomposed
frontier QROM circuits. We did not reproduce an identical-contract implementation,
so no head-to-head superiority is established. Memory-access complexity cannot
be compared numerically with QNAI native gate totals. QNAI currently supports
static one-dimensional snapshots, a narrower database scope.

Babbush et al., [*Encoding Electronic Spectra in Quantum Circuits with Linear T
Complexity*](https://journals.aps.org/prx/abstract/10.1103/PhysRevX.8.041015),
Physical Review X 8, 041015 (2018), DOI 10.1103/PhysRevX.8.041015, provides known
explicit coherent data-access constructions. Low, Kliuchnikov and Schaeffer's
[*Trading T gates for dirty qubits in state preparation and unitary synthesis*](https://arxiv.org/abs/1812.00954)
was first posted in 2018 and published in Quantum 8, 1375 (2024), DOI
[10.22331/q-2024-06-17-1375](https://doi.org/10.22331/q-2024-06-17-1375).
It develops SelectSwap and explicit gate/ancilla trade-offs. QROM itself and
memory trade-offs therefore cannot be claimed as novel here. The final policy
uses the existing direct explicit sparse decoder, not an assumed free QRAM,
unary-iteration improvement or unimplemented memory redesign. Legacy SelectSwap
remains a separate validated earlier interface, outside the new certificate.

The defensible candidate contribution is compiler-bound joint optimization of
coherent hierarchical ownership bounds, certified predictor arithmetic and
complete-frontier correction schedules under a logical-qubit cap. Whether that
contribution merits publication depends on meaningful evidence against strong
exact alternatives and external assessment. Elementary ownership/modular proofs,
a classical fitter, a shallower tree or one favorable count do not independently
establish field-first novelty or quantum advantage. There is no hardware speed,
quantum training, update support or conference acceptance claim.

The inspected Quantum B+ Tree version defines classical-write quantum-read QRAM,
counts each QRAM load/store as one I/O, and uses post-selection in its reporting
procedure. These assumptions are explicit in its Sections 4 and 6. QNAI's compact
range preparation has a different coherent error/cleanup contract and pays native
lookup gates. This distinction explains why an I/O comparison would not be an
apples-to-apples native gate experiment; it is not evidence against the paper's
results under its own model.
