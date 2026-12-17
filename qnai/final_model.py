from bisect import bisect_left
from dataclasses import dataclass, field
import hashlib
import json

from qnli_v3.model import Snapshot, Predictor, plateau_points


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def owned_bounds(node, records, guard="none"):
    if guard not in ("none", "extreme"):
        raise ValueError("Unknown extreme guard")
    lo, hi = node.owned
    if guard == "extreme" and records.n:
        lo, hi = max(lo, records.keys[0] + 1), min(hi, records.keys[-1])
    active = lo <= hi
    a, b = (bisect_left(node.table, lo), bisect_left(node.table, hi)) if active else (0, 0)
    return dict(active=active, domain=[lo, hi], rank_low=a, rank_high=b, width=b-a,
                old_width=node.m, guard=guard)


@dataclass(frozen=True)
class FinalPredictor:
    coordinate: str
    base: int
    predictor: Predictor

    def __post_init__(self):
        if self.coordinate not in ("absolute", "local") or type(self.base) is not int or self.base < 0:
            raise ValueError("Invalid coordinate semantics")
        if self.coordinate == "absolute" and self.base:
            raise ValueError("Absolute model has no base")

    def predict(self, threshold):
        return self.predictor.predict(threshold-self.base)

    def certify(self, table, domain):
        p = self.predictor
        if self.base != (domain[0] if self.coordinate == "local" else 0):
            return False
        if p.owned != tuple(t-self.base for t in domain) or p.m != len(table) or p.A <= 0:
            return False
        points = plateau_points(table, domain)
        if not points or self.predict(points[0]) == self.predict(points[-1]):
            return False
        errors = [bisect_left(table, t)-self.predict(t) for t in points]
        return (min(errors), max(errors)) == (p.e_low, p.e_high)

    def to_dict(self):
        return dict(format="qnai.final_predictor.v1", coordinate=self.coordinate, base=self.base,
                    predictor=self.predictor.to_dict())

    @classmethod
    def from_dict(cls, raw):
        if set(raw) != {"format", "coordinate", "base", "predictor"} or raw["format"] != "qnai.final_predictor.v1":
            raise ValueError("Unsupported final predictor schema")
        return cls(raw["coordinate"], raw["base"], Predictor(**raw["predictor"]))


@dataclass(frozen=True)
class FinalSnapshot:
    tree: Snapshot
    guard: str = "none"
    specialization: str = "auto"
    narrow: bool = True
    models: tuple = field(default_factory=tuple)

    def __post_init__(self):
        if self.guard not in ("none", "extreme") or self.specialization not in ("auto", "binary") or type(self.narrow) is not bool:
            raise ValueError("Invalid final kernel mode")
        if any(node.model is not None for node in self.tree.nodes):
            raise ValueError("Final tree topology must have explicit exact legacy nodes")
        rows = tuple((tuple(prefix), model) for prefix, model in self.models)
        if len({p for p, _ in rows}) != len(rows):
            raise ValueError("Duplicate final model prefix")
        nodes = {node.prefix: node for node in self.tree.nodes}
        for prefix, model in rows:
            if prefix not in nodes:
                raise ValueError("Unknown final model prefix")
            bound = owned_bounds(nodes[prefix], self.tree.records, self.guard)
            if not bound["active"] or not model.certify(nodes[prefix].table, bound["domain"]):
                raise ValueError("Invalid frozen final predictor certificate")
        object.__setattr__(self, "models", tuple(sorted(rows)))

    @property
    def circuit_id(self):
        return digest(dict(kernel="qnai.owned_local_rank.v1", records=self.records.fingerprint,
            root=self.tree.root.to_dict(), path_widths=self.path_widths, epsilon=self.config.epsilon,
            guard=self.guard, specialization=self.specialization, narrow=self.narrow,
            models=[dict(prefix=prefix,model=model.to_dict()) for prefix,model in self.models]))

    def model(self, node):
        return dict(self.models).get(node.prefix)

    def __getattr__(self, name):
        return getattr(self.tree, name)

    def to_dict(self):
        payload = dict(format="qnai.final_snapshot.v1", tree=self.tree.to_dict(), guard=self.guard,
                       specialization=self.specialization, narrow=self.narrow,
                       models=[dict(prefix=list(prefix), model=model.to_dict()) for prefix, model in self.models])
        return dict(payload, snapshot_hash=digest(payload))

    @property
    def snapshot_hash(self):
        return self.to_dict()["snapshot_hash"]

    @classmethod
    def from_dict(cls, raw):
        fields = {"format", "tree", "guard", "specialization", "narrow", "models", "snapshot_hash"}
        if set(raw) != fields or raw["format"] != "qnai.final_snapshot.v1" or digest({k:v for k,v in raw.items() if k != "snapshot_hash"}) != raw["snapshot_hash"]:
            raise ValueError("Invalid final snapshot schema or hash")
        model_rows = raw["models"]
        if any(set(row) != {"prefix", "model"} for row in model_rows):
            raise ValueError("Invalid final model row")
        return cls(Snapshot.from_dict(raw["tree"]), raw["guard"], raw["specialization"], raw["narrow"],
                   tuple((tuple(row["prefix"]), FinalPredictor.from_dict(row["model"])) for row in model_rows))
