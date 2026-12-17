import json
from qnai.adaptive_build import select_snapshot
from qnai.crossover import make_workload
from qnli_v3.model import Records

records = Records((0, 1, 1, 2, 5, 7, 8, 13, 18, 21, 21, 31), key_width=5, payload_width=4)
workload = make_workload(records, 64, 43)
rows = {}
for policy in ('diverse', 'legacy'):
    snapshot, report = select_snapshot(records, fanout=3, leaf_capacity=2, precision=0,
        epsilon=1e-6, candidate_limit=8, model_fit_limit=1000000, refinement_steps=1,
        max_qubits=100000, max_native_gates=0, workload=workload, search_policy=policy)
    rows[policy] = dict(selected=report['selected_layout'],
        workload_fingerprint=workload['fingerprint'], height=snapshot.height,
        candidates=[{key: row[key] for key in ('canonical_layout_identifier',
            'objective_native_gates', 'peak_qubits', 'tree_height', 'learned_nodes', 'status')}
            for row in report['candidates']])
print(json.dumps(rows, sort_keys=True))
