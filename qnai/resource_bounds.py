from collections import Counter, OrderedDict
from contextlib import contextmanager
import inspect
import time
from unittest.mock import patch

from qnli_v3 import shared
from qnli_v3.circuits import build_point, build_range
from qnli_v3.memory import prepare_qrom
from qnli_v3.model import LayoutSpec, TreeSpec, build_snapshot
from qnli_v3.primitives import Emitter
from qnli_v3.resources import NATIVE_BASIS, _ccx_template

from .counting import counting_backend, count_resources
from .profile_cache import circuit_runtime, circuit_sources
from .resource_refinement import digest, stage_plan, stage_plans
from .allocation_bounds import allocation_events, interface_trace, replay_allocations


PROVED_KERNEL_SOURCES = {'qnai/counting.py': 'b2d7852c982021cb7548bf459d7a7759319b6499acf513ce776e0f66adf3fb69',
 'qnli_v3/circuits.py': 'c64b80ca05d87442103d16fb9997a7344f3aaebd31a7f2561f894f1cb2d7a88b',
 'qnli_v3/compact_qsvt.py': 'ff2baf816a5394970fddd27a2d4adf1f46df446b649c3346d1d6f339151895bd',
 'qnli_v3/memory.py': 'b1aeb672da514bf318f4a59eb86bf999f70298f1f887e0130ca4c18ad8068e4e',
 'qnli_v3/primitives.py': '2946650d3924a861f652718f6e259a1dc23b1e4560ac63f213fdc13364945e78',
 'qnli_v3/qsvt.py': '07da13fcd258934876a6afd0944d5eb0271aab7ec6ff45b143f1b3dffbbf1f86',
 'qnli_v3/resources.py': '001884f4d6e0f975c7e731a01c93d1387a19abffb32655e4ce0163666a5f8093',
 'qnli_v3/shared.py': '4df96e38b11cfdebf92d4af24007633ce75670c82f101b6f38cdaa1c7e21b46c',
 'qnli_v3/traversal.py': 'b8b7aa91e998448119ad99cd735c1ca0ef369b3607d178764138638c460a01d8'}


class UnsupportedResourceModel(ValueError):
    pass


def interval(lower=0, upper=None):
    if isinstance(lower, bool) or not isinstance(lower, int) or lower < 0:
        raise ValueError("Resource lower bound must be a nonnegative integer")
    if upper is not None and (isinstance(upper, bool) or not isinstance(upper, int) or upper < lower):
        raise ValueError("Resource upper bound must be an integer at least the lower bound")
    return dict(lower=lower, upper=upper)


def native_integer_counts(counts):
    template = Counter(_ccx_template().count_ops())
    result = Counter()
    for name, count in counts.items():
        if name == "ccx":
            result.update({key: value * count for key, value in template.items()})
        elif name in NATIVE_BASIS:
            result[name] += count
        else:
            raise UnsupportedResourceModel("Non-integer stage primitive: " + name)
    return +result


def qrom_cost(rows, address_width, word_width):
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (address_width, word_width)):
        raise ValueError("QROM widths must be nonnegative integers")
    rows = prepare_qrom(rows)
    rows.validate(address_width, word_width)
    decoder = rows.decoder(address_width)
    logical = Counter({"cx" if address_width else "x": rows.one_bits})
    logical["x"] += 4 * decoder["zeros"]
    logical["cx"] += 2 * decoder["roots"]
    logical["ccx"] += 2 * (decoder["edges"] - decoder["roots"])
    native = native_integer_counts(logical)
    tau = sum(_ccx_template().count_ops().values())
    expression = rows.one_bits + 4 * decoder["zeros"] + 2 * decoder["roots"]
    expression += 2 * (decoder["edges"] - decoder["roots"]) * tau
    assert native.total() == expression
    return dict(native_gates=expression, logical_gates=logical.total(),
        native_operations=dict(native), logical_operations=dict(+logical),
        t_count=native["t"] + native["tdg"], one_bits=rows.one_bits,
        **dict(decoder), toffoli_native_instructions=tau,
        no_address_word_gate="x" if not address_width else "cx")


def supported(memory, preparation):
    expected = dict(access="direct", compression="raw", correction="binary", traversal="path",
                    lookup="direct", backend="shared", tile_core=1, swap_size=2)
    return preparation == "compact" and all(key in expected and expected[key] == value
                                            for key, value in memory.items())


@contextmanager
def _probe_trace(events):
    original = shared._inverse

    def traced(emitter, start, stop):
        frame = inspect.currentframe().f_back
        local = frame.f_locals
        is_probe = (frame.f_code.co_name == "shared_frontier_rank" and "level" in local
                    and start == local.get("probe_start") and stop == local.get("copied"))
        level = local.get("level")
        original(emitter, start, stop)
        if is_probe:
            events.append(dict(level=level, start=start, stop=emitter.mark()))

    with patch.object(shared, "_inverse", traced):
        yield


def stage_fragment(snapshot, depth, _plan=None):
    plan = stage_plan(snapshot, depth) if _plan is None else _plan
    probes = []
    with counting_backend():
        emitter = Emitter("resource_stage_fragment")
        threshold = emitter.alloc(snapshot.records.key_width)
        prefix = emitter.alloc(plan["prefix_width"])
        result = emitter.alloc(plan["result_width"])
        control = emitter.alloc(1)
        allocations = []
        with _probe_trace(probes), allocation_events(allocations, emitter):
            metadata = shared.shared_frontier_rank(emitter, snapshot, depth, threshold, prefix,
                                                  result, controls=control)
    logical = emitter.qc.count_ops()
    native = native_integer_counts(logical)
    if plan["frontier"]:
        for key, expected in (("maximum_correction_keys", plan["maximum_correction_keys"]),
                              ("common_fractional_precision", plan["common_fractional_precision"]),
                              ("coefficient_width", plan["widths"]["coefficient"]),
                              ("signed_numerator_width", plan["widths"]["numerator"]),
                              ("signed_error_width", plan["widths"]["error"]),
                              ("descriptor_width", plan["widths"]["descriptor"])):
            if metadata[key] != expected:
                raise AssertionError("Stage-plan/emitter mismatch: " + key)
    if len(probes) != plan["binary_probe_rounds"]:
        raise AssertionError("Actual emitted probe schedule differs from certified bucket")
    probe_rows = []
    for row in probes:
        costs = native_integer_counts(emitter.qc.data.counts(row["start"], row["stop"]))
        probe_rows.append(dict(level=row["level"], local_native_gates=costs.total(),
                              complete_stage_native_gates=2 * costs.total()))
    categories = Counter()
    qrom_intervals = []
    for event in getattr(emitter, "memory_events", []):
        expected_catalog = plan["catalogs"][event["category"]]
        if any(event[key] != expected_catalog[key] for key in ("table_id", "address_bits", "word_bits")):
            raise AssertionError("Compiled catalog identity differs from emitter: " + event["category"])
        costs = native_integer_counts(emitter.qc.data.counts(event["start"], event["end"]))
        categories["descriptor_qrom" if event["category"] == "descriptors" else "key_qrom"] += costs.total()
        qrom_intervals.append((event["start"], event["end"]))
    ordered = sorted(qrom_intervals)
    if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
        raise AssertionError("Overlapping memory events would double-count a stage")
    non_qrom = Counter()
    inverse = 0
    for block in emitter.qc.data.blocks:
        cost = native_integer_counts(block.counts).total()
        if block.phase != "qrom":
            non_qrom[block.phase] += cost
        if block.adjoint:
            inverse += cost
    categories.update(non_qrom)
    if sum(categories.values()) != native.total():
        raise AssertionError("Stage ledger is incomplete or double-counted")
    nonprobe = native.total() - sum(row["complete_stage_native_gates"] for row in probe_rows)
    if nonprobe < 0:
        raise AssertionError("Probe partition exceeds complete stage")
    return dict(stage_id=plan["stage_id"], plan=plan, native_gates=native.total(),
        native_operations=dict(native), logical_gates=logical.total(), logical_operations=dict(logical),
        t_count=native["t"] + native["tdg"], components=dict(categories),
        nonprobe_native_gates=nonprobe, probes=probe_rows,
        adjoint_native_gates_diagnostic=inverse,
        fragment_physical_qubits=emitter.qc.num_qubits,
        allocation_events=allocations,
        qubit_scope="Isolated fragment allocation, not a full-operation peak certificate",
        accounting_method="Actual integer stage templates and closed direct-QROM decoder statistics")


class ResourceModel:
    def __init__(self, records, *, epsilon, memory=None, preparation="compact", max_fragments=None,
                 max_fragment_rows=None):
        from .crossover import MEMORY, source_hashes
        self.records, self.epsilon = records, epsilon
        self.memory = dict(MEMORY if memory is None else memory)
        self.preparation = preparation
        hashes = source_hashes()
        self.context = dict(format="qnai.resource_fragment_model.v3",
            records=records.fingerprint, epsilon=epsilon, memory=self.memory, preparation=preparation,
            circuit_sources=circuit_sources(hashes), runtime=circuit_runtime(),
            bound_sources={name: hashes[name] for name in ("qnai/resource_bounds.py",
                "qnai/resource_refinement.py", "qnai/allocation_bounds.py") if name in hashes})
        self.context["toffoli_native_operations"] = dict(_ccx_template().count_ops())
        self.context["proved_kernel_sources"] = dict(PROVED_KERNEL_SOURCES)
        self.context_id = digest(self.context)
        self.shells = None
        if any(value is not None and value < 1 for value in (max_fragments, max_fragment_rows)):
            raise ValueError("Fragment cache limits must be positive")
        self.fragments = OrderedDict()
        self.max_fragments, self.max_fragment_rows = max_fragments, max_fragment_rows
        self.fragment_rows = self.evictions = 0
        self.hits = self.misses = self.analyses = 0
        self.shell_seconds = self.fragment_seconds = self.analysis_seconds = 0.0
        self.allocation_traces = {}
        self.allocation_seconds = 0.0
        self.source_identity_seconds = self.catalog_plan_seconds = 0.0

    def _shells(self, snapshot):
        if self.shells is not None:
            return self.shells
        started = time.perf_counter()
        leaf = build_snapshot(self.records, config=snapshot.config, learned=False,
            layout=LayoutSpec(TreeSpec(0, self.records.n, learned=False), name="nonexecuting_cost_shell"))
        shells = {}
        with counting_backend():
            with patch.object(shared, "shared_frontier_rank", lambda *a, **k: {"stages_removed": True}):
                for name, build in (("point", build_point), ("range", build_range)):
                    query = (build(leaf, epsilon=self.epsilon, **self.memory)
                             if name == "range" else build(leaf, **self.memory))
                    allowance = query.metadata.get("preparation", {}).get("native_synthesis_error_allowance",
                                                                          self.epsilon)
                    metrics = count_resources(query, epsilon=allowance, depth_work_limit=0)
                    logical_error = query.metadata.get("preparation", {}).get("logical_state_error_bound", 0)
                    if logical_error + metrics["synthesis_operator_error_bound"] > self.epsilon:
                        raise ValueError("Resource shell exceeds application range error")
                    shells[name] = dict(metrics=metrics, logical_error=logical_error,
                        public_qubits=sum(len(bits) for bits in query.registers.values()),
                        accounting_scope="Nonexecuting gate fragment with all shared rank stages omitted")
        self.shell_seconds += time.perf_counter() - started
        self.shells = shells
        return shells

    def analyze(self, snapshot):
        from .crossover import source_hashes
        started = time.perf_counter()
        hashes = source_hashes()
        if (circuit_sources(hashes) != self.context["circuit_sources"]
                or circuit_runtime() != self.context["runtime"]
                or any(hashes.get(name) != value for name, value in self.context["bound_sources"].items())
                or dict(_ccx_template().count_ops()) != self.context["toffoli_native_operations"]):
            raise ValueError("Resource model source or compiler identity changed")
        self.source_identity_seconds += time.perf_counter() - started
        if snapshot.records.fingerprint != self.records.fingerprint:
            raise ValueError("Resource model records do not match frozen snapshot")
        if snapshot.config.epsilon != self.epsilon:
            raise ValueError("Resource model accuracy does not match frozen query contract")
        self.analyses += 1
        if (not supported(self.memory, self.preparation)
                or any(hashes.get(name) != value for name, value in PROVED_KERNEL_SOURCES.items())):
            return dict(format="qnai.resource_bounds.v2", status="UNSUPPORTED",
                reason="No proof for this kernel configuration or changed frozen compiler source contract",
                context=self.context, snapshot_hash=snapshot.snapshot_hash,
                objective=interval(), operations={}, stages=[], pre_full_evaluation=True)
        shells = self._shells(snapshot)
        ledgers = []
        planned = time.perf_counter()
        plans = stage_plans(snapshot)
        self.catalog_plan_seconds += time.perf_counter() - planned
        for plan in plans:
            identity = plan["stage_id"]
            if identity in self.fragments:
                cached = self.fragments[identity]
                if (cached["plan"].get("format") != "qnai.compiled_stage_plan.v2" or
                        cached["plan"]["compiled_identity"] != plan["compiled_identity"]):
                    raise ValueError("Stage-cache compiled identity mismatch; refusing fragment reuse")
                self.hits += 1
                self.fragments.move_to_end(identity)
            else:
                self.misses += 1
                fragment_start = time.perf_counter()
                self.fragments[identity] = stage_fragment(snapshot, plan["depth"], _plan=plan)
                self.fragment_rows += len(plan["frontier"])
                self.fragment_seconds += time.perf_counter() - fragment_start
            ledgers.append(dict(self.fragments[identity], plan=plan))
            while self.fragments and ((self.max_fragments is not None and len(self.fragments) > self.max_fragments)
                    or (self.max_fragment_rows is not None and self.fragment_rows > self.max_fragment_rows)):
                _, evicted = self.fragments.popitem(last=False)
                self.fragment_rows -= len(evicted["plan"]["frontier"])
                self.evictions += 1
        operations = {}
        for name, multiplicity in (("point", 2), ("range", 4)):
            allocation_start = time.perf_counter()
            shape = name, snapshot.height, tuple(snapshot.path_widths)
            if shape not in self.allocation_traces:
                self.allocation_traces[shape] = interface_trace(snapshot, name, self.memory, self.epsilon)
            allocation = replay_allocations(self.allocation_traces[shape],
                                           {row["plan"]["depth"]: row for row in ledgers})
            self.allocation_seconds += time.perf_counter() - allocation_start
            shell = shells[name]
            native = Counter(shell["metrics"]["native_operations"])
            logical = Counter(shell["metrics"]["logical_operations"])
            components = Counter(shell["metrics"]["component_native_gates"])
            for row in ledgers:
                native.update({key: multiplicity * value for key, value in row["native_operations"].items()})
                logical.update({key: multiplicity * value for key, value in row["logical_operations"].items()})
                components.update({key: multiplicity * value for key, value in row["components"].items()})
            operations[name] = dict(native_gates=interval(native.total(), native.total()),
                logical_gates=interval(logical.total(), logical.total()),
                t_count=interval(native["t"] + native["tdg"], native["t"] + native["tdg"]),
                peak_qubits=interval(allocation["circuit_logical_width"], allocation["circuit_logical_width"]),
                peak_live_qubits=interval(allocation["peak_live_qubits"], allocation["peak_live_qubits"]),
                allocation=allocation, native_operations=dict(native),
                components=dict(components), circuit_depth=None, t_depth=None,
                stage_multiplicity=multiplicity, nonstage_native_gates=shell["metrics"]["native_gates"],
                range_synthesis_bound=shell["metrics"]["synthesis_operator_error_bound"],
                logical_range_error_bound=shell["logical_error"])
        objective = sum(row["native_gates"]["lower"] for row in operations.values())
        elapsed = time.perf_counter() - started
        self.analysis_seconds += elapsed
        report = dict(format="qnai.resource_bounds.v2", status="CERTIFIED_EXACT_GATE_LEDGER",
            context=self.context, context_id=self.context_id, snapshot_hash=snapshot.snapshot_hash,
            objective=interval(objective, objective), operations=operations, stages=ledgers,
            pre_full_evaluation=True, analysis_seconds=elapsed,
            fragment_cache_hits=self.hits, fragment_cache_misses=self.misses,
            peak_qubit_scope="Exact circuit logical width by allocator replay; distinct from simultaneous live/physical qubits",
            proof="G_point=I_point+2*sum(stage); G_range=I_range+4*sum(stage)",
            shell_scope="Dataset/width/epsilon invariant; not a candidate query execution")
        report["certificate_id"] = digest({k: v for k, v in report.items()
                                           if k not in ("analysis_seconds", "fragment_cache_hits", "fragment_cache_misses")})
        return report

    def report(self):
        return dict(context_id=self.context_id, analyses=self.analyses, fragment_cache_hits=self.hits,
            fragment_cache_misses=self.misses, fragment_seconds=self.fragment_seconds,
            shell_seconds=self.shell_seconds, analysis_seconds=self.analysis_seconds,
            allocation_seconds=self.allocation_seconds, allocation_interface_skeletons=len(self.allocation_traces),
            fragment_cache_evictions=self.evictions, retained_fragment_rows=self.fragment_rows,
            maximum_cached_fragments=self.max_fragments, maximum_cached_frontier_rows=self.max_fragment_rows,
            source_identity_seconds=self.source_identity_seconds, catalog_plan_seconds=self.catalog_plan_seconds,
            full_candidate_circuits_constructed_for_prediction=0,
            fixed_nonexecuting_operation_shells=0 if self.shells is None else 2)


def resource_certificate(bounds, reference, *, reference_id, max_qubits=None, max_native_gates=0):
    if bounds.get("format", "qnai.resource_bounds.v2") != "qnai.resource_bounds.v2":
        raise ValueError("Incompatible resource-bound schema; recompute a v2 compiled identity")
    if reference is not None and reference.get("format", "qnai.resource_bounds.v2").startswith("qnai.resource_bounds.") and reference.get("format", "qnai.resource_bounds.v2") != "qnai.resource_bounds.v2":
        raise ValueError("Incompatible reference-bound schema; recompute a v2 compiled identity")
    if reference is None:
        parent = None
    elif "objective" in reference:
        parent = reference["objective"]
    else:
        gates = reference["objective_native_gates"]
        parent = interval(gates, gates)
    candidate = bounds["objective"]
    savings = dict(lower=None if parent is None or candidate["upper"] is None else parent["lower"] - candidate["upper"],
                   upper=None if parent is None or parent["upper"] is None else parent["upper"] - candidate["lower"])
    if bounds["status"] == "UNSUPPORTED":
        status, reason = "UNSUPPORTED", bounds["reason"]
    elif parent is None:
        status, reason = "UNDECIDED", "No certified or exact reference objective"
    elif savings["lower"] is not None and savings["lower"] > 0:
        status, reason = "PROVEN_GATE_IMPROVEMENT", "Candidate upper bound is below reference lower bound"
    elif savings["upper"] is not None and savings["upper"] <= 0:
        status, reason = "PROVEN_NON_IMPROVEMENT", "No strictly lower gate objective; qubit/canonical ties remain eligible"
    else:
        status, reason = "UNDECIDED", "Intervals overlap or a changed contribution is unbounded"
    infeasible = []
    proved_feasible = bool(bounds["operations"])
    for name, row in bounds["operations"].items():
        if max_native_gates and row["native_gates"]["lower"] > max_native_gates:
            infeasible.append(name + ": native-gate cap")
        if max_qubits is not None and row["peak_qubits"]["lower"] > max_qubits:
            infeasible.append(name + ": circuit logical qubits exceed cap")
        if max_qubits is not None and (row["peak_qubits"]["upper"] is None or row["peak_qubits"]["upper"] > max_qubits):
            proved_feasible = False
        if max_native_gates and (row["native_gates"]["upper"] is None or row["native_gates"]["upper"] > max_native_gates):
            proved_feasible = False
    return dict(format="qnai.resource_savings_certificate.v2", status=status, reason=reason,
        reference_id=reference_id, reference_objective=parent, candidate_objective=candidate,
        savings=savings, feasibility="PROVEN_INFEASIBLE" if infeasible else "PROVEN_FEASIBLE" if proved_feasible else "UNKNOWN_PEAK_QUBITS",
        infeasibility_reasons=infeasible, bounds_certificate=bounds.get("certificate_id"),
        pre_full_evaluation=True,
        scope="Gate saving and separate resource-cap feasibility. No Pareto, latency or global pruning claim.")


def validate_actual(bounds, actual):
    if bounds.get("format", "qnai.resource_bounds.v2") != "qnai.resource_bounds.v2":
        raise ValueError("Incompatible resource-bound schema; fresh bounds are required")
    if bounds["status"] == "UNSUPPORTED":
        return
    for name, predicted in bounds["operations"].items():
        value = actual["operations"][name]["native_gates"]
        limit = predicted["native_gates"]
        if value < limit["lower"] or (limit["upper"] is not None and value > limit["upper"]):
            raise AssertionError(f"Unsound resource bound for {name}: {limit} excludes {value}")
        q = actual["operations"][name]["peak_qubits"]
        if q < predicted["peak_qubits"]["lower"] or (predicted["peak_qubits"]["upper"] is not None and q > predicted["peak_qubits"]["upper"]):
            raise AssertionError("Unsound circuit logical-qubit interval")
        if "peak_live_qubits" in predicted and "peak_live_qubits" in actual["operations"][name]:
            if actual["operations"][name]["peak_live_qubits"] != predicted["peak_live_qubits"]["lower"]:
                raise AssertionError("Unsound simultaneous-live-qubit replay")
        for field in ("logical_gates", "t_count"):
            if field in actual["operations"][name]:
                limit = predicted[field]
                value = actual["operations"][name][field]
                if value < limit["lower"] or (limit["upper"] is not None and value > limit["upper"]):
                    raise AssertionError("Unsound " + field + " bound")
        if "native_operations" in actual["operations"][name]:
            if Counter(actual["operations"][name]["native_operations"]) != Counter(predicted["native_operations"]):
                raise AssertionError("Unsound native-operation histogram")


def repeated_probe_break_even(rounds, new_rounds, probe_cost, new_probe_increase, other_increase):
    values = rounds, new_rounds, probe_cost, new_probe_increase
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in values):
        raise ValueError("Rounds, probe cost and its increase must be nonnegative integers")
    if new_rounds > rounds or isinstance(other_increase, bool) or not isinstance(other_increase, int):
        raise ValueError("Invalid repeated-probe theorem inputs")
    lower = (rounds - new_rounds) * probe_cost - new_rounds * new_probe_increase - other_increase
    return dict(proven=lower > 0, guaranteed_saving_lower_bound=lower,
                assumption="Aligned stages, constant complete probe costs, and all other weighted changes bounded")
