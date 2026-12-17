import bisect
import math

from qnli_v3.model import Predictor, plateau_points, resolve_precision


def coefficient_constraints(table, owned, fractional, error_low, error_high, *, pair_limit=65536):
    if (any(isinstance(v, bool) or not isinstance(v, int) for v in
            (fractional, error_low, error_high, pair_limit)) or fractional < 0 or
            error_low > error_high or pair_limit < 1):
        raise ValueError("Invalid exact quantized constraint request")
    table, owned = tuple(table), tuple(owned)
    points = plateau_points(table, owned)
    if not points:
        return dict(status="UNREACHABLE", lower=[], upper=[], pairs=0, complete=True)
    m, scale = len(table), 1 << fractional
    lower, upper = [], []
    for x in points:
        rank = bisect.bisect_left(table, x)
        lo, hi = max(0, rank - error_high), min(m, rank - error_low)
        if lo > hi:
            return dict(status="INFEASIBLE", reason="EMPTY_CLIPPED_PREDICTION_INTERVAL", pairs=0, complete=True)
        if lo > 0:
            lower.append((x, scale * lo))
        if hi < m:
            upper.append((x, scale * (hi + 1) - 1))
    complete = len(lower) * len(upper) <= pair_limit
    if not complete:
        count = max(1, math.isqrt(pair_limit))
        sample = lambda values: [values[i * (len(values) - 1) // max(1, count - 1)] for i in range(count)] if len(values) > count else values
        paired_lower, paired_upper = sample(lower), sample(upper)
    else:
        paired_lower, paired_upper = lower, upper
    a_low, a_high, pairs = 1, None, 0
    for x, low in paired_lower:
        for y, high in paired_upper:
            pairs += 1
            delta, bound = y - x, high - low
            if delta > 0:
                limit = bound // delta
                a_high = limit if a_high is None else min(a_high, limit)
            elif delta < 0:
                a_low = max(a_low, -((-bound) // delta))
            elif bound < 0:
                return dict(status="INFEASIBLE", reason="CONFLICTING_EQUAL_THRESHOLD_CONSTRAINTS", pairs=pairs, complete=complete)
            if a_high is not None and a_low > a_high:
                return dict(status="INFEASIBLE", reason="EMPTY_INTEGER_SLOPE_INTERVAL", pairs=pairs, complete=complete)
    return dict(status="EXACT_INTERVAL" if complete else "RELAXED_INTERVAL",
        a_low=a_low, a_high=a_high, lower=lower, upper=upper, pairs=pairs, complete=complete,
        proof_scope="Relaxed intervals are proposal generators only; all plateau endpoints must still verify")


def fixed_slope_intercept(constraints, slope):
    if slope < 1:
        raise ValueError("Learned slope must be positive")
    low = max((value - slope * point for point, value in constraints["lower"]), default=None)
    high = min((value - slope * point for point, value in constraints["upper"]), default=None)
    return low, high


def fit_bucket(table, owned, key_width, target_rounds, *, reserve=lambda n: None,
               trial_limit=48, pair_limit=65536, candidate_limit=12, account=lambda kind, n: None):
    if min(key_width, trial_limit, pair_limit, candidate_limit) < 1 or target_rounds < 0:
        raise ValueError("Invalid bucket-fitting budget")
    table, owned = tuple(table), tuple(owned)
    points = plateau_points(table, owned)
    if not points or not table or bisect.bisect_left(table, points[0]) == bisect.bisect_left(table, points[-1]):
        return dict(status="NO_LEARNED_DOMAIN", candidates=[], trials=0, pairs=0, constant_rejections=0)
    span = min(len(table), (1 << target_rounds) - 1)
    original = resolve_precision(table, owned, 0, "auto")
    precisions = sorted({0, original // 2, max(0, original - 2), max(0, original - 1),
                         original, original + 1, original + 2})
    offsets = sorted({-span, -(span // 2), 0, -min(span, len(table) // 4),
                      bisect.bisect_left(table, points[0]),
                      bisect.bisect_left(table, points[-1]) - len(table) - span})
    candidates, trials, pairs, constants, incomplete = {}, 0, 0, 0, 0
    for fractional in precisions:
        for low_error in offsets:
            if trials >= trial_limit:
                break
            reserve(1)
            account("trials", 1)
            trials += 1
            constraints = coefficient_constraints(table, owned, fractional, low_error,
                                                  low_error + span, pair_limit=pair_limit)
            pairs += constraints["pairs"]
            account("pairs", constraints["pairs"])
            incomplete += int(not constraints["complete"])
            if constraints["status"] not in ("EXACT_INTERVAL", "RELAXED_INTERVAL"):
                continue
            amin, amax = constraints["a_low"], constraints["a_high"]
            slopes = {amin, 1 << max(0, (amin - 1).bit_length())}
            if amax is not None:
                slopes.update((amax, 1 << max(0, amax.bit_length() - 1)))
            for a in sorted(x for x in slopes if x >= amin and (amax is None or x <= amax)):
                blo, bhi = fixed_slope_intercept(constraints, a)
                if blo is not None and bhi is not None and blo > bhi:
                    continue
                valid = lambda b: (blo is None or b >= blo) and (bhi is None or b <= bhi)
                intercepts = {0, *(x for x in (blo, bhi) if x is not None)}
                for bound in (blo, bhi):
                    if bound:
                        power = 1 << max(0, abs(bound).bit_length() - 1)
                        intercepts.update((power, -power))
                for b in sorted(x for x in intercepts if valid(x)):
                    proposed = Predictor(a, b, fractional, 0, 0, len(table), owned)
                    errors = [bisect.bisect_left(table, x) - proposed.predict(x) for x in points]
                    model = Predictor(a, b, fractional, min(errors), max(errors), len(table), owned)
                    if model.e_high - model.e_low > span or not model.certify(table):
                        continue
                    if model.predict(points[-1]) == model.predict(points[0]):
                        constants += 1
                        account("constants", 1)
                        continue
                    candidates[(a, b, fractional)] = model
    def key(model):
        width = max(2, (model.A * ((1 << key_width) - 1) + abs(model.B)).bit_length() + 1)
        population = model.A.bit_count() + (model.B % (1 << width)).bit_count()
        return model.A.bit_length(), width, population, model.f, model.A, model.B
    models = sorted(candidates.values(), key=key)[:candidate_limit]
    return dict(status="CERTIFIED_MODELS" if models else "NO_MODEL_WITHIN_BOUNDED_SEARCH",
        candidates=models, trials=trials, pairs=pairs, relaxed_intervals=incomplete,
        constant_rejections=constants, target_rounds=target_rounds, target_span=span,
        precisions=precisions, offsets=offsets,
        scope="Positive varying absolute-coordinate affine models; no global optimality or infeasibility claim")
