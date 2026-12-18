"""Scheduling domain, conversation paths, and independent answer verification."""

from dataclasses import asdict, dataclass
import json
import random
from typing import Dict, List, Optional, Tuple


SHIFTS = (
    "Mon-Day", "Mon-Night", "Tue-Day", "Tue-Night", "Wed-Day", "Wed-Night"
)
FINAL_REQUEST = (
    'Return the complete current schedule as JSON only, in the form '
    '{"assignments":{"Mon-Day":"Name",...}}. Include every shift exactly once. '
    'Apply all current requirements, including changes and removals.'
)


@dataclass(frozen=True)
class Constraint:
    id: str
    kind: str  # unavailable or required
    employee: str
    shift: str


@dataclass(frozen=True)
class Event:
    action: str  # add, remove, modify
    constraint: Optional[Constraint] = None
    constraint_id: Optional[str] = None


@dataclass(frozen=True)
class Problem:
    seed: int
    employees: Tuple[str, ...]
    shifts: Tuple[str, ...]
    max_shifts: int
    base: Tuple[Constraint, ...]
    target: Constraint
    temporary: Constraint
    temporary_update: Constraint
    planted_solution: Dict[str, str]


@dataclass(frozen=True)
class Turn:
    prompt: str
    state: Tuple[Constraint, ...]


def generate_problem(seed: int) -> Problem:
    """Plant one solution, then add restrictions that cannot invalidate it."""
    rng = random.Random(seed)
    employees = ["Asha", "Bala", "Charu", "Dev"]
    rng.shuffle(employees)
    witness_names = [employees[i] for i in (0, 1, 2, 3, 0, 1)]
    planted = dict(zip(SHIFTS, witness_names))
    candidates = [(name, shift) for name in employees for shift in SHIFTS
                  if planted[shift] != name]
    rng.shuffle(candidates)
    restrictions = [Constraint("U%d" % i, "unavailable", *pair)
                    for i, pair in enumerate(candidates[:8], 1)]
    required_shift = rng.choice(SHIFTS)
    required = Constraint("R1", "required", planted[required_shift], required_shift)
    problem = Problem(
        seed=seed, employees=tuple(employees), shifts=SHIFTS, max_shifts=2,
        base=tuple(restrictions[:5]) + (required,),
        target=restrictions[5], temporary=Constraint("TEMP", "unavailable", *candidates[6]),
        temporary_update=Constraint("TEMP", "unavailable", *candidates[7]),
        planted_solution=planted,
    )
    assert solve(problem, final_state(problem)) is not None
    return problem


def canonical(state: Dict[str, Constraint]) -> Tuple[Constraint, ...]:
    return tuple(sorted(state.values(), key=lambda c: c.id))


def final_state(problem: Problem) -> Tuple[Constraint, ...]:
    return canonical({c.id: c for c in problem.base + (problem.target,)})


def apply_event(state: Dict[str, Constraint], event: Event) -> Dict[str, Constraint]:
    updated = dict(state)
    if event.action == "add" and event.constraint is not None:
        if event.constraint.id in updated:
            raise ValueError("Cannot add an existing constraint")
        updated[event.constraint.id] = event.constraint
    elif event.action == "modify" and event.constraint is not None:
        if event.constraint.id not in updated:
            raise ValueError("Cannot modify a missing constraint")
        updated[event.constraint.id] = event.constraint
    elif event.action == "remove" and event.constraint_id is not None:
        if event.constraint_id not in updated:
            raise ValueError("Cannot remove a missing constraint")
        del updated[event.constraint_id]
    else:
        raise ValueError("Malformed event")
    return updated


def constraint_text(constraint: Constraint) -> str:
    if constraint.kind == "unavailable":
        return "%s cannot work %s." % (constraint.employee, constraint.shift)
    if constraint.kind == "required":
        return "%s must work %s." % (constraint.employee, constraint.shift)
    raise ValueError("Unknown constraint kind")


def introduction(problem: Problem, state: Tuple[Constraint, ...]) -> str:
    lines = [
        "Create a staff schedule. Employees: %s." % ", ".join(problem.employees),
        "Shifts: %s." % ", ".join(problem.shifts),
        "Assign exactly one employee to every shift. Each employee may work at most %d shifts."
        % problem.max_shifts,
        "No employee may work both shifts on the same day.",
        "Current requirements:",
    ]
    lines.extend("- " + constraint_text(c) for c in state)
    return "\n".join(lines)


def paths(problem: Problem) -> Dict[str, Tuple[Turn, ...]]:
    """Construct real dialogue turns; all final structured states must match."""
    base = {c.id: c for c in problem.base}
    final = final_state(problem)
    direct = (Turn(introduction(problem, final) + "\n\n" + FINAL_REQUEST, final),)

    addition_state = apply_event(base, Event("add", problem.target))
    addition = (
        Turn(introduction(problem, canonical(base)) + "\n\n" + FINAL_REQUEST, canonical(base)),
        Turn("Add this requirement: " + constraint_text(problem.target) +
             "\n" + FINAL_REQUEST, canonical(addition_state)),
        Turn(FINAL_REQUEST, canonical(addition_state)),
    )

    revision_state = apply_event(base, Event("add", problem.temporary))
    revision_initial = canonical(revision_state)
    revision_state = apply_event(revision_state, Event("modify", problem.temporary_update))
    revision_modified = canonical(revision_state)
    revision_state = apply_event(revision_state, Event("remove", constraint_id="TEMP"))
    revision_state = apply_event(revision_state, Event("add", problem.target))
    revision = (
        Turn(introduction(problem, revision_initial) + "\n\n" + FINAL_REQUEST, revision_initial),
        Turn("Change the temporary requirement from '" + constraint_text(problem.temporary) +
             "' to '" + constraint_text(problem.temporary_update) +
             "'\n" + FINAL_REQUEST, revision_modified),
        Turn("Remove the temporary requirement entirely. Add this requirement: " +
             constraint_text(problem.target) + "\n" + FINAL_REQUEST,
             canonical(revision_state)),
        Turn(FINAL_REQUEST, canonical(revision_state)),
    )
    result = {"direct": direct, "addition": addition, "revision": revision}
    assert all(turns[-1].state == final for turns in result.values())
    return result


def solve(problem: Problem, state: Tuple[Constraint, ...]) -> Optional[Dict[str, str]]:
    """Exhaustive feasibility search for this deliberately small domain."""
    blocked = {(c.employee, c.shift) for c in state if c.kind == "unavailable"}
    required = {c.shift: c.employee for c in state if c.kind == "required"}
    options = {
        shift: [name for name in problem.employees
                if (name, shift) not in blocked
                and (shift not in required or required[shift] == name)]
        for shift in problem.shifts
    }
    order = sorted(problem.shifts, key=lambda shift: len(options[shift]))
    counts = {name: 0 for name in problem.employees}
    assigned: Dict[str, str] = {}

    def search(index: int) -> bool:
        if index == len(order):
            return True
        shift = order[index]
        day = shift.split("-")[0]
        for name in options[shift]:
            if counts[name] >= problem.max_shifts:
                continue
            if any(other.split("-")[0] == day and employee == name
                   for other, employee in assigned.items()):
                continue
            assigned[shift] = name
            counts[name] += 1
            if search(index + 1):
                return True
            counts[name] -= 1
            del assigned[shift]
        return False

    return {shift: assigned[shift] for shift in problem.shifts} if search(0) else None


def verify(problem: Problem, state: Tuple[Constraint, ...], raw: str) -> Dict[str, object]:
    """Check the response directly; do not compare it with a solver solution."""
    cleaned = raw.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        document = json.loads(cleaned)
    except (ValueError, TypeError):
        label = "false_infeasible" if any(word in cleaned.lower() for word in
                                      ("impossible", "infeasible", "no valid schedule")) else "format_error"
        return {"outcome": label, "violations": ["Response is not valid JSON"], "assignments": None}
    if isinstance(document, dict) and document.get("infeasible") is True:
        return {"outcome": "false_infeasible", "violations": ["Model claimed infeasibility for a feasible problem"], "assignments": None}
    if not isinstance(document, dict) or not isinstance(document.get("assignments"), dict):
        return {"outcome": "format_error", "violations": ["Expected an assignments object"], "assignments": None}
    assignments = document["assignments"]
    violations: List[str] = []
    missing = set(problem.shifts) - set(assignments)
    extra = set(assignments) - set(problem.shifts)
    if missing:
        violations.append("Missing shifts: " + ", ".join(sorted(missing)))
    if extra:
        violations.append("Unknown shifts: " + ", ".join(sorted(extra)))
    counts = {name: 0 for name in problem.employees}
    for shift, name in assignments.items():
        if not isinstance(name, str) or name not in counts:
            violations.append("Unknown employee for %s: %s" % (shift, name))
        elif shift in problem.shifts:
            counts[name] += 1
    for name, count in counts.items():
        if count > problem.max_shifts:
            violations.append("%s has %d shifts; maximum is %d" %
                              (name, count, problem.max_shifts))
    for day in ("Mon", "Tue", "Wed"):
        if assignments.get(day + "-Day") == assignments.get(day + "-Night") and \
                assignments.get(day + "-Day") in counts:
            violations.append("%s works both %s shifts" % (assignments[day + "-Day"], day))
    for constraint in state:
        actual = assignments.get(constraint.shift)
        if constraint.kind == "unavailable" and actual == constraint.employee:
            violations.append("%s violated: %s" % (constraint.id, constraint_text(constraint)))
        if constraint.kind == "required" and actual != constraint.employee:
            violations.append("%s violated: %s" % (constraint.id, constraint_text(constraint)))
    return {"outcome": "pass" if not violations else "constraint_failure",
            "violations": violations, "assignments": assignments}


def problem_record(problem: Problem) -> Dict[str, object]:
    return asdict(problem)
