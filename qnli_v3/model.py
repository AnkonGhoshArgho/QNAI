from __future__ import annotations

import bisect
import hashlib
import json
import math
import operator
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


def _integer(value, name, minimum=None):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error
    result = int(result)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def round_ties_even(value):
    value = Fraction(value)
    lower, remainder = divmod(value.numerator, value.denominator)
    twice = 2 * remainder
    return lower + int(twice > value.denominator or (twice == value.denominator and lower % 2))


@dataclass(frozen=True)
class Records:
    keys: tuple
    payloads: tuple = ()
    key_width: int | None = None
    payload_width: int | None = None

    def __post_init__(self):
        keys = tuple(_integer(value, "key", 0) for value in self.keys)
        payloads = tuple(_integer(value, "payload", 0) for value in self.payloads)
        if not payloads:
            payloads = (0,) * len(keys)
        if len(payloads) != len(keys):
            raise ValueError("Each key must have one payload")
        if any(left > right for left, right in zip(keys, keys[1:])):
            raise ValueError("Keys must already be sorted in stable record order")
        key_width = max(1, max(keys, default=0).bit_length()) if self.key_width is None else _integer(self.key_width, "key_width", 1)
        payload_width = max(payloads, default=0).bit_length() if self.payload_width is None else _integer(self.payload_width, "payload_width", 0)
        if any(value >= 1 << key_width for value in keys):
            raise ValueError("A key does not fit key_width")
        if any(value >= 1 << payload_width for value in payloads):
            raise ValueError("A payload does not fit payload_width")
        object.__setattr__(self, "keys", keys)
        object.__setattr__(self, "payloads", payloads)
        object.__setattr__(self, "key_width", key_width)
        object.__setattr__(self, "payload_width", payload_width)

    @property
    def n(self):
        return len(self.keys)

    @property
    def q(self):
        return max(1, self.n.bit_length())

    @property
    def rank_width(self):
        return self.q

    @property
    def fingerprint(self):
        return hashlib.sha256(_canonical(self.to_dict())).hexdigest()

    def to_dict(self):
        return dict(keys=list(self.keys), payloads=list(self.payloads), key_width=self.key_width, payload_width=self.payload_width)

    @classmethod
    def from_dict(cls, value):
        if set(value) != {"keys", "payloads", "key_width", "payload_width"}:
            raise ValueError("Invalid records fields")
        return cls(**value)


@dataclass(frozen=True)
class BuilderConfig:
    fanouts: tuple = (4,)
    leaf_capacity: int = 16
    precisions: tuple = (8,)
    tile_sizes: tuple = (1, 2, 4, 8, 16)
    epsilon: float = 1e-10
    max_qubits: int | None = None
    max_native_gates: int | None = None
    max_depth: int | None = None
    max_window: int | None = None
    candidate_limit: int = 128
    adaptive_policy: str | dict | None = None
    precision_policy: str = "auto"

    def __post_init__(self):
        if self.precision_policy not in ("auto", "fixed"):
            raise ValueError("precision_policy must be auto or fixed")
        for name, minimum in (("fanouts", 2), ("precisions", 0), ("tile_sizes", 1)):
            values = tuple(_integer(value, name, minimum) for value in getattr(self, name))
            if not values:
                raise ValueError(f"{name} cannot be empty")
            object.__setattr__(self, name, values)
        object.__setattr__(self, "leaf_capacity", _integer(self.leaf_capacity, "leaf_capacity", 1))
        object.__setattr__(self, "candidate_limit", _integer(self.candidate_limit, "candidate_limit", 1))
        for name, minimum in (("max_qubits", 1), ("max_native_gates", 1), ("max_depth", 0), ("max_window", 1)):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _integer(value, name, minimum))
        if isinstance(self.epsilon, bool):
            raise ValueError("epsilon must lie strictly between zero and one")
        epsilon = float(self.epsilon)
        if not math.isfinite(epsilon) or not 0 < epsilon < 1:
            raise ValueError("epsilon must lie strictly between zero and one")
        object.__setattr__(self, "epsilon", epsilon)
        if self.adaptive_policy is not None:
            policy = json.loads(self.adaptive_policy) if isinstance(self.adaptive_policy, str) else self.adaptive_policy
            if not isinstance(policy, dict):
                raise ValueError("adaptive_policy must contain a JSON object")
            object.__setattr__(self, "adaptive_policy", _canonical(policy).decode())

    def to_dict(self):
        result = dict(fanouts=list(self.fanouts), leaf_capacity=self.leaf_capacity, precisions=list(self.precisions), tile_sizes=list(self.tile_sizes), epsilon=self.epsilon, max_qubits=self.max_qubits, max_native_gates=self.max_native_gates, max_depth=self.max_depth, max_window=self.max_window, candidate_limit=self.candidate_limit)
        if self.adaptive_policy is not None:
            result["adaptive_policy"] = json.loads(self.adaptive_policy)
        if self.precision_policy != "fixed":
            result["precision_policy"] = self.precision_policy
        return result

    @classmethod
    def from_dict(cls, value):
        optional = {"adaptive_policy", "precision_policy"}
        if set(value) - optional != set(cls().to_dict()) - optional:
            raise ValueError("Invalid builder configuration fields")
        parameters = dict(value)
        parameters.setdefault("precision_policy", "fixed")
        return cls(**parameters)


def plateau_points(table, owned):
    lower, upper = owned
    if lower > upper:
        return ()
    points = {lower, upper}
    for value in table:
        if lower <= value <= upper:
            points.add(value)
        if lower <= value + 1 <= upper:
            points.add(value + 1)
    return tuple(sorted(points))


@dataclass(frozen=True)
class Predictor:
    A: int
    B: int
    f: int
    e_low: int
    e_high: int
    m: int
    owned: tuple

    def __post_init__(self):
        for name, minimum in (("A", 0), ("B", None), ("f", 0), ("e_low", None), ("e_high", None), ("m", 0)):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum))
        owned = tuple(_integer(value, "owned endpoint", 0) for value in self.owned)
        if len(owned) != 2:
            raise ValueError("owned must contain two inclusive endpoints")
        if self.e_low > self.e_high:
            raise ValueError("Certificate lower error exceeds upper error")
        object.__setattr__(self, "owned", owned)

    def predict(self, threshold):
        threshold = _integer(threshold, "threshold", 0)
        return min(self.m, max(0, (self.A * threshold + self.B) // (1 << self.f)))

    def bounds(self, threshold):
        prediction = self.predict(threshold)
        return min(self.m, max(0, prediction + self.e_low)), min(self.m, max(0, prediction + self.e_high))

    def numerator_width(self, key_width):
        key_width = _integer(key_width, "key_width", 1)
        maximum = self.A * ((1 << key_width) - 1) + abs(self.B)
        return 1 + maximum.bit_length()

    def certify(self, table):
        table = tuple(table)
        if len(table) != self.m or any(a > b for a, b in zip(table, table[1:])):
            return False
        errors = tuple(bisect.bisect_left(table, threshold) - self.predict(threshold) for threshold in plateau_points(table, self.owned))
        expected = (min(errors), max(errors)) if errors else (0, 0)
        return expected == (self.e_low, self.e_high)

    def correct(self, table, threshold):
        if not self.owned[0] <= threshold <= self.owned[1]:
            raise ValueError("Threshold lies outside this node's owned interval")
        lower, upper = self.bounds(threshold)
        return bisect.bisect_left(table, threshold, lower, upper)

    def to_dict(self):
        return dict(A=self.A, B=self.B, f=self.f, e_low=self.e_low, e_high=self.e_high, m=self.m, owned=list(self.owned))


def _exact_line(table, owned):
    points = plateau_points(table, owned)
    if not points:
        return points, (), Fraction(0), Fraction(0)
    ranks = tuple(bisect.bisect_left(table, threshold) for threshold in points)
    count = len(points)
    sum_x, sum_y = sum(points), sum(ranks)
    denominator = count * sum(value * value for value in points) - sum_x * sum_x
    numerator = count * sum(x * y for x, y in zip(points, ranks)) - sum_x * sum_y
    slope = max(Fraction(0), Fraction(numerator, denominator)) if denominator else Fraction(0)
    intercept = Fraction(sum_y, count) - slope * Fraction(sum_x, count)
    return points, ranks, slope, intercept


def resolve_precision(table, owned, requested, policy="auto", slope=None):
    requested = _integer(requested, "precision", 0)
    if policy not in ("auto", "fixed"):
        raise ValueError("precision_policy must be auto or fixed")
    if policy == "fixed" or owned[0] > owned[1]:
        return requested
    precision = max(requested, owned[1].bit_length() + 1)
    if slope is None:
        _, _, slope, _ = _exact_line(table, owned)
    if slope > 0:
        precision = max(precision, slope.denominator.bit_length() - slope.numerator.bit_length() - 1)
        while round_ties_even(slope * (1 << precision)) == 0:
            precision += 1
    return precision


def fit_predictor(table, owned, precision, timing_sink=None, precision_policy="fixed"):
    started = time.perf_counter()
    precision = _integer(precision, "precision", 0)
    table = tuple(_integer(value, "table key", 0) for value in table)
    owned = tuple(_integer(value, "owned endpoint", 0) for value in owned)
    if len(owned) != 2:
        raise ValueError("owned must contain two inclusive endpoints")
    if any(left > right for left, right in zip(table, table[1:])):
        raise ValueError("Predictor table must be sorted")
    points, ranks, slope, intercept = _exact_line(table, owned)
    precision = resolve_precision(table, owned, precision, precision_policy, slope)
    if not points:
        if timing_sink is not None:
            timing_sink["fitting_seconds"] = timing_sink.get("fitting_seconds", 0.0) + time.perf_counter() - started
        return Predictor(0, 0, precision, 0, 0, len(table), owned)
    scale = 1 << precision
    a, b = round_ties_even(slope * scale), round_ties_even(intercept * scale)
    proposed = Predictor(a, b, precision, 0, 0, len(table), owned)
    fitted = time.perf_counter()
    errors = tuple(rank - proposed.predict(threshold) for threshold, rank in zip(points, ranks))
    result = Predictor(a, b, precision, min(errors), max(errors), len(table), owned)
    if timing_sink is not None:
        timing_sink["fitting_seconds"] = timing_sink.get("fitting_seconds", 0.0) + fitted - started
        timing_sink["certification_seconds"] = timing_sink.get("certification_seconds", 0.0) + time.perf_counter() - fitted
    return result


def predictor_diagnostics(snapshot):
    rows = []
    for node in snapshot.nodes:
        model = node.model
        if model is None:
            continue
        points, _, slope, intercept = _exact_line(node.table, node.owned)
        predictions = tuple(model.predict(point) for point in points)
        coefficient_error = max((abs((Fraction(model.A, 1 << model.f) - slope) * point
                                     + Fraction(model.B, 1 << model.f) - intercept)
                                 for point in (node.owned if points else ())), default=Fraction(0))
        rows.append({"prefix": list(node.prefix), "span": [node.start, node.end], "leaf": node.is_leaf,
                     "fractional_bits": model.f, "A": model.A, "B": model.B,
                     "exact_slope": str(slope), "positive_exact_slope": slope > 0,
                     "slope_underflow": slope > 0 and model.A == 0,
                     "constant_exact_fit": bool(points) and slope == 0,
                     "prediction_span": max(predictions) - min(predictions) if predictions else 0,
                     "linear_quantization_error_bound": str(coefficient_error),
                     "certified_rank_window": node.max_window, "full_rank_choices": node.m + 1})
    return {"precision_policy": snapshot.config.precision_policy, "model_count": len(rows),
            "positive_exact_slopes": sum(row["positive_exact_slope"] for row in rows),
            "nonzero_quantized_slopes": sum(row["A"] != 0 for row in rows),
            "slope_underflows": sum(row["slope_underflow"] for row in rows), "nodes": rows}


@dataclass(frozen=True)
class TreeSpec:
    start: int
    end: int
    children: tuple = ()
    learned: bool | None = None
    precision: int | None = None
    max_window: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "start", _integer(self.start, "span start", 0))
        object.__setattr__(self, "end", _integer(self.end, "span end", 0))
        children = tuple(self.children)
        object.__setattr__(self, "children", children)
        if self.end < self.start:
            raise ValueError("A span end cannot precede its start")
        if self.learned is not None and type(self.learned) is not bool:
            raise ValueError("Per-node learned mode must be Boolean or None")
        for name, minimum in (("precision", 0), ("max_window", 1)):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _integer(value, name, minimum))
        if children:
            if len(children) < 2 or any(not isinstance(child, TreeSpec) or child.end <= child.start for child in children):
                raise ValueError("An internal node needs at least two nonempty child spans")
            if children[0].start != self.start or children[-1].end != self.end or any(left.end != right.start for left, right in zip(children, children[1:])):
                raise ValueError("Children must cover their parent contiguously without overlap")

    @property
    def span(self):
        return self.start, self.end

    def to_dict(self):
        return dict(start=self.start, end=self.end, children=[child.to_dict() for child in self.children], learned=self.learned, precision=self.precision, max_window=self.max_window)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != {"start", "end", "children", "learned", "precision", "max_window"} or not isinstance(value["children"], list):
            raise ValueError("Invalid tree specification fields")
        return cls(value["start"], value["end"], tuple(cls.from_dict(child) for child in value["children"]), value["learned"], value["precision"], value["max_window"])

    @classmethod
    def from_node(cls, node, template=None):
        return cls(node.start, node.end, tuple(cls.from_node(child, None if template is None else template.children[digit]) for digit, child in enumerate(node.children)), node.model is not None, None if node.model is None else node.model.f, None if template is None else template.max_window)


@dataclass(frozen=True, init=False)
class LayoutSpec:
    root: TreeSpec
    name: str
    _policy_json: str

    def __init__(self, root, policy=None, name="caller"):
        if not isinstance(root, TreeSpec):
            raise ValueError("A layout needs a TreeSpec root")
        if not isinstance(name, str) or not name:
            raise ValueError("A layout name must be a nonempty string")
        policy = {} if policy is None else policy
        if not isinstance(policy, dict):
            raise ValueError("Layout policy must contain a JSON object")
        object.__setattr__(self, "root", root)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "_policy_json", _canonical(policy).decode())

    @property
    def policy(self):
        return json.loads(self._policy_json)

    @property
    def fingerprint(self):
        return hashlib.sha256(_canonical(self.to_dict())).hexdigest()

    def to_dict(self):
        return dict(format="qnli_v3.layout.v1", name=self.name, policy=self.policy, root=self.root.to_dict())

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != {"format", "name", "policy", "root"} or value["format"] != "qnli_v3.layout.v1":
            raise ValueError("Invalid layout specification")
        return cls(TreeSpec.from_dict(value["root"]), policy=value["policy"], name=value["name"])

    @classmethod
    def from_snapshot(cls, snapshot, policy=None, name="frozen"):
        return cls(TreeSpec.from_node(snapshot.root, None if snapshot.layout is None else snapshot.layout.root), policy=policy, name=name)


@dataclass(frozen=True)
class Node:
    start: int
    end: int
    table: tuple
    owned: tuple
    prefix: tuple
    children: tuple
    model: Predictor | None

    @property
    def span(self):
        return self.start, self.end

    @property
    def m(self):
        return len(self.table)

    @property
    def is_leaf(self):
        return not self.children

    @property
    def size(self):
        return self.end - self.start

    @property
    def max_window(self):
        if self.owned[0] > self.owned[1]:
            return 0
        return self.m + 1 if self.model is None else min(self.m + 1, self.model.e_high - self.model.e_low + 1)

    def local_rank(self, threshold):
        if not self.owned[0] <= threshold <= self.owned[1]:
            raise ValueError("Threshold lies outside this node's owned interval")
        return self.model.correct(self.table, threshold) if self.model is not None else bisect.bisect_left(self.table, threshold)

    def to_dict(self):
        return dict(start=self.start, end=self.end, table=list(self.table), owned=list(self.owned), prefix=list(self.prefix), children=[child.to_dict() for child in self.children], model=None if self.model is None else self.model.to_dict())


@dataclass(frozen=True)
class Snapshot:
    records: Records
    root: Node
    nodes: tuple
    height: int
    path_widths: tuple
    config: BuilderConfig
    learned: bool
    layout: LayoutSpec | None = None

    @property
    def fanout(self):
        return self.config.fanouts[0]

    @property
    def leaf_capacity(self):
        return self.config.leaf_capacity

    @property
    def precision(self):
        return self.config.precisions[0]

    @property
    def path_bits(self):
        return sum(self.path_widths)

    def frontier(self, depth):
        depth = _integer(depth, "depth", 0)
        if depth > self.height:
            raise ValueError("Depth exceeds hierarchy height")
        frontier = [((), self.root)]
        for _ in range(depth):
            frontier = [(prefix + (digit,), child) for prefix, node in frontier for digit, child in (enumerate(node.children) if node.children else ((0, node),))]
        return tuple(frontier)

    def rank_with_path(self, threshold):
        threshold = _integer(threshold, "threshold", 0)
        if threshold >= 1 << (self.records.key_width + 1):
            raise ValueError("Threshold does not fit the widened rank input")
        limit = 1 << self.records.key_width
        if threshold >= limit:
            return (self.records.n if threshold == limit else 0), (0,) * self.height
        node, path = self.root, []
        for _ in range(self.height):
            digit = node.local_rank(threshold) if node.children else 0
            path.append(digit)
            if node.children:
                node = node.children[digit]
        return node.start + node.local_rank(threshold), tuple(path)

    def rank(self, threshold):
        return self.rank_with_path(threshold)[0]

    def _payload(self):
        result = dict(format="qnli_v3.snapshot.v1" if self.layout is None else "qnli_v3.snapshot.v2", records=self.records.to_dict(), config=self.config.to_dict(), learned=self.learned, root=self.root.to_dict(), height=self.height, path_widths=list(self.path_widths))
        if self.layout is not None:
            result["layout"] = self.layout.to_dict()
        return result

    @property
    def snapshot_hash(self):
        return hashlib.sha256(_canonical(self._payload())).hexdigest()

    def to_dict(self):
        return dict(self._payload(), snapshot_hash=self.snapshot_hash)

    @classmethod
    def from_dict(cls, value):
        base_fields = {"format", "records", "config", "learned", "root", "height", "path_widths", "snapshot_hash"}
        if not isinstance(value, dict) or value.get("format") not in ("qnli_v3.snapshot.v1", "qnli_v3.snapshot.v2"):
            raise ValueError("Unsupported snapshot format")
        expected_fields = base_fields | ({"layout"} if value["format"].endswith("v2") else set())
        if set(value) != expected_fields:
            raise ValueError("Invalid snapshot fields")
        if type(value["learned"]) is not bool:
            raise ValueError("Unsupported snapshot format")
        payload = {key: item for key, item in value.items() if key != "snapshot_hash"}
        if hashlib.sha256(_canonical(payload)).hexdigest() != value["snapshot_hash"]:
            raise ValueError("Snapshot integrity hash mismatch")
        records = Records.from_dict(value["records"])
        config = BuilderConfig.from_dict(value["config"])
        layout = LayoutSpec.from_dict(value["layout"]) if "layout" in value else None
        rebuilt = _load_frozen_snapshot(records, config, value["learned"], value["root"], layout)
        if rebuilt.height != _integer(value["height"], "height", 0) or rebuilt.path_widths != tuple(_integer(width, "path width", 1) for width in value["path_widths"]):
            raise ValueError("Snapshot path-width validation failed")
        if _canonical(rebuilt.to_dict()) != _canonical(value):
            raise ValueError("Snapshot topology, arithmetic, or certificate validation failed")
        return rebuilt

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), sort_keys=True, indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


def _window_budget(config, spec, model):
    if spec is not None and spec.max_window is not None:
        return spec.max_window
    return config.max_window if model is not None or spec is None else None


def _finish_snapshot(records, config, learned, root, nodes, layout):
    nodes.sort(key=lambda node: (len(node.prefix), node.prefix))
    height = max((len(node.prefix) for node in nodes), default=0)
    if config.max_depth is not None and height > config.max_depth:
        raise ValueError("No certified feasible topology within max_depth for this candidate")
    path_widths = tuple((max(len(node.children) for node in nodes if len(node.prefix) == depth) - 1).bit_length() for depth in range(height))
    return Snapshot(records, root, tuple(nodes), height, path_widths, config, learned, layout)


def _load_frozen_snapshot(records, config, learned, raw_root, layout):
    nodes = []

    def load(value, start, end, owned, prefix, spec):
        fields = {"start", "end", "table", "owned", "prefix", "children", "model"}
        if not isinstance(value, dict) or set(value) != fields:
            raise ValueError("Frozen node field validation failed")
        if (_integer(value["start"], "node start", 0), _integer(value["end"], "node end", 0)) != (start, end) or tuple(value["owned"]) != owned or tuple(value["prefix"]) != prefix:
            raise ValueError("Frozen node span, ownership, or prefix validation failed")
        children_raw = value["children"]
        if not isinstance(children_raw, list):
            raise ValueError("Frozen child table validation failed")
        if spec is not None and ((spec.start, spec.end) != (start, end) or len(spec.children) != len(children_raw)):
            raise ValueError("Frozen layout and tree topology validation failed")
        children = []
        if children_raw:
            if len(children_raw) < 2 or len(children_raw) > end - start:
                raise ValueError("Frozen fanout validation failed")
            cursor = start
            spans = []
            for child in children_raw:
                if not isinstance(child, dict):
                    raise ValueError("Frozen child validation failed")
                child_start = _integer(child.get("start"), "child start", 0)
                child_end = _integer(child.get("end"), "child end", 0)
                if child_start != cursor or not cursor < child_end <= end:
                    raise ValueError("Frozen contiguous child coverage validation failed")
                spans.append((child_start, child_end))
                cursor = child_end
            if cursor != end:
                raise ValueError("Frozen child coverage validation failed")
            table = tuple(records.keys[child_end - 1] for _, child_end in spans[:-1])
            for digit, (child_start, child_end) in enumerate(spans):
                lower = max(owned[0], table[digit - 1] + 1) if digit else owned[0]
                upper = min(owned[1], table[digit]) if digit < len(spans) - 1 else owned[1]
                children.append(load(children_raw[digit], child_start, child_end, (lower, upper), prefix + (digit,), None if spec is None else spec.children[digit]))
        else:
            table = records.keys[start:end]
        if tuple(value["table"]) != table:
            raise ValueError("Frozen separator/key table validation failed")
        expected_mode = learned if spec is None or spec.learned is None else spec.learned
        raw_model = value["model"]
        if (raw_model is not None) != expected_mode:
            raise ValueError("Frozen per-node method validation failed")
        model = None
        if raw_model is not None:
            if not isinstance(raw_model, dict) or set(raw_model) != {"A", "B", "f", "e_low", "e_high", "m", "owned"}:
                raise ValueError("Frozen model field validation failed")
            model = Predictor(**raw_model)
            requested = (spec.precision,) if spec is not None and spec.precision is not None else config.precisions
            permitted = tuple(resolve_precision(table, owned, precision, config.precision_policy) for precision in requested)
            if model.owned != owned or model.m != len(table) or model.f not in permitted or not model.certify(table):
                raise ValueError("Frozen predictor certificate validation failed")
            if config.precision_policy == "auto" and model.A == 0 and _exact_line(table, owned)[2] > 0:
                raise ValueError("Frozen automatic precision lost a positive fitted slope")
        node = Node(start, end, table, owned, prefix, tuple(children), model)
        budget = _window_budget(config, spec, model)
        if budget is not None and node.max_window > budget:
            raise ValueError("Frozen correction-window validation failed")
        nodes.append(node)
        return node

    if layout is not None and layout.root.span != (0, records.n):
        raise ValueError("Layout root must cover every record")
    root = load(raw_root, 0, records.n, (0, (1 << records.key_width) - 1), (), None if layout is None else layout.root)
    return _finish_snapshot(records, config, learned, root, nodes, layout)


def build_snapshot(records, fanout=4, leaf_capacity=16, precision=8, learned=True, config=None, layout=None, timing_sink=None, precision_policy="auto"):
    started = time.perf_counter()
    profile = {"fitting_seconds": 0.0, "certification_seconds": 0.0}
    if not isinstance(records, Records):
        raise ValueError("records must be an immutable Records instance")
    if type(learned) is not bool:
        raise ValueError("learned must be a Boolean")
    if config is None:
        fanouts = (fanout,) if isinstance(fanout, int) else tuple(fanout)
        config = BuilderConfig(fanouts=fanouts, leaf_capacity=leaf_capacity, precisions=(precision,), precision_policy=precision_policy)
    elif not isinstance(config, BuilderConfig):
        raise ValueError("config must be BuilderConfig")
    if layout is not None and (not isinstance(layout, LayoutSpec) or layout.root.span != (0, records.n)):
        raise ValueError("A supplied layout must cover every record")
    nodes = []

    def build(start, end, owned, prefix, spec=None):
        size = end - start
        children = ()
        split = bool(spec.children) if spec is not None else size > config.leaf_capacity
        if split:
            if config.max_depth is not None and len(prefix) >= config.max_depth:
                raise ValueError("No certified feasible topology within max_depth for this candidate")
            fanout_value = len(spec.children) if spec is not None else min(size, config.fanouts[len(prefix) % len(config.fanouts)])
            boundaries = [child.start for child in spec.children] + [end] if spec is not None else [start + size * index // fanout_value for index in range(fanout_value + 1)]
            table = tuple(records.keys[boundary - 1] for boundary in boundaries[1:-1])
            descendants = []
            for digit in range(fanout_value):
                lower = max(owned[0], table[digit - 1] + 1) if digit else owned[0]
                upper = min(owned[1], table[digit]) if digit < fanout_value - 1 else owned[1]
                descendants.append(build(boundaries[digit], boundaries[digit + 1], (lower, upper), prefix + (digit,), None if spec is None else spec.children[digit]))
            children = tuple(descendants)
        else:
            table = records.keys[start:end]
        model = None
        node_learned = learned if spec is None or spec.learned is None else spec.learned
        if node_learned:
            precisions = (spec.precision,) if spec is not None and spec.precision is not None else config.precisions
            candidates = [fit_predictor(table, owned, fractional, timing_sink=profile,
                                        precision_policy=config.precision_policy) for fractional in precisions]
            model = min(candidates, key=lambda item: (item.e_high - item.e_low, item.numerator_width(records.key_width), item.f))
            certification_start = time.perf_counter()
            certified = model.certify(table)
            profile["certification_seconds"] += time.perf_counter() - certification_start
            if not certified:
                raise ValueError("Internal predictor certificate failed")
        node = Node(start, end, tuple(table), tuple(owned), prefix, children, model)
        budget = _window_budget(config, spec, model)
        if budget is not None and node.max_window > budget:
            raise ValueError("No certified window within max_window for this candidate; correction was not truncated")
        nodes.append(node)
        return node

    try:
        root = build(0, records.n, (0, (1 << records.key_width) - 1), (), None if layout is None else layout.root)
        return _finish_snapshot(records, config, learned, root, nodes, layout)
    finally:
        if timing_sink is not None:
            total = time.perf_counter() - started
            timing_sink.update(profile, topology_seconds=max(0.0, total - sum(profile.values())), total_seconds=total)


def layout_from_snapshot(snapshot, policy=None, name="frozen"):
    return LayoutSpec.from_snapshot(snapshot, policy=policy, name=name)


def layout_has_models(layout, default=True):
    def visit(spec):
        return (default if spec.learned is None else spec.learned) or any(visit(child) for child in spec.children)
    return visit(layout.root)
