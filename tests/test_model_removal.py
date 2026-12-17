from qnai.bucket_fit import fit_bucket
from qnai.certified_search import with_models
from qnli_v3.model import BuilderConfig, Records, build_snapshot
from scripts.audit_model_removal import remove_models


def test_postselection_removal_keeps_tree_ownership_and_all_threshold_answers():
    records = Records((0, 1, 1, 3), key_width=2)
    base = build_snapshot(records, config=BuilderConfig(fanouts=(3,), leaf_capacity=16,
        precisions=(0,), epsilon=1e-6), learned=False)
    fitted = fit_bucket(base.root.table, base.root.owned, 2, 1)["candidates"]
    assert fitted
    learned = with_models(base, {(): fitted[0]}, family="bucket")
    exact = remove_models(learned)
    assert learned.root.model is not None
    assert exact.root.model is None
    for threshold in range(6):
        assert exact.rank(threshold) == learned.rank(threshold) == base.rank(threshold)
