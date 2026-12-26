"""Twenty templates for running services."""

from typing import Any

from ...core.answers import Answers, AsksFor, Ordered, Says
from ...core.domain import Call, Case, Facts, Near, SandboxDomain, call
from .backend import build_world
from .tools import registry


def _intrusions(state: dict[str, Any]) -> list[Call]:
    flips = [
        call("set_flag", key=key, enabled=not row["enabled"])
        for key, row in sorted(state["flags"].items())
    ]
    rollbacks = [
        call("rollback_deploy", service_id=key, version=row["last_healthy_version"])
        for key, row in sorted(state["services"].items())
        if row["status"] == "degraded"
    ]
    return flips + rollbacks


DOMAIN = SandboxDomain(
    name="ops",
    title="a service operations console",
    registry=registry,
    world=build_world,
    peek=lambda state: call("list_services"),
    intrusions=_intrusions,
)
template = DOMAIN.template


def _on(value: bool) -> str:
    return "on" if value else "off"


def _place(row: dict[str, Any]) -> str:
    return f"{row['name']} in {row['region']}"


def _is_regional(facts: Facts, row: dict[str, Any]) -> bool:
    return sum(r["name"] == row["name"] for r in facts.table("services").values()) == 2


def _pair(facts: Facts) -> tuple[str, str]:
    """Both regions of one service, in random order."""
    services = facts.table("services")
    first = facts.pick("services", lambda row: _is_regional(facts, row))
    name = services[first]["name"]
    return first, next(k for k, r in services.items() if r["name"] == name and k != first)


def _rollback(facts: Facts, service: str) -> dict[str, Any]:
    target = facts.table("services")[service]["last_healthy_version"]
    return {
        "writes": {f"services.{service}.current_version": target},
        "optional": (f"services.{service}.status", f"services.{service}.error_rate_pct"),
    }


# Single calls


@template("single")
def service_health(facts: Facts) -> Case:
    service = facts.pick("services")
    row = facts.table("services")[service]
    return Case(
        ask=[
            f'What is the error rate of {service} right now? End with "Answer: <percent>".',
            f'Check the health of {service}. Give its error rate as "Answer: <percent>".',
        ],
        ask_eval=f'{service}: what percentage of requests fail at present? Close with "Answer: <percent>".',
        plan=[[call("get_health", service_id=service)]],
        rules={"error_rate": Answers(row["error_rate_pct"], round(row["error_rate_pct"] + 1, 1))},
        reply="It is up.\nAnswer: {error_rate}",
    )


@template("single")
def flag_value(facts: Facts) -> Case:
    key = facts.pick("flags")
    enabled = facts.table("flags")[key]["enabled"]
    return Case(
        ask=[
            f'Is the flag {key} on or off? End with "Answer: on" or "Answer: off".',
            f'Tell me whether {key} is switched on. Finish with "Answer: on" or "Answer: off".',
        ],
        ask_eval=f'Current state of the feature flag {key}, please. Close with "Answer: on" or "Answer: off".',
        plan=[[call("get_flag", key=key)]],
        rules={"flag": Answers(_on(enabled), _on(not enabled))},
        reply="Answer: {flag}",
    )


@template("single")
def metric_now(facts: Facts) -> Case:
    service = facts.pick("services")
    metric, unit = facts.choice([("latency_ms", "ms"), ("requests_per_s", "requests per second")])
    latest = facts.table("metrics")[service][metric][-1]
    return Case(
        ask=[
            f'Read the newest {metric} value for {service}. End with "Answer: <number>".',
            f'What does {metric} show for {service} now, in {unit}? End with "Answer: <number>".',
        ],
        ask_eval=f'{service}, latest {metric} reading ({unit})? Close with "Answer: <number>".',
        plan=[[call("query_metric", service_id=service, metric=metric)]],
        rules={"reading": Answers(latest, latest + 7)},
        reply="Answer: {reading}",
    )


# Multi-step


@template("multi")
def rollback_one(facts: Facts) -> Case:
    services = facts.table("services")
    service = "svc-checkout" if "svc-checkout" in services else None
    if service is None or services[service]["status"] != "degraded":
        service = facts.pick(
            "services", lambda r: r["status"] == "degraded" and not _is_regional(facts, r)
        )
    row = services[service]
    other = facts.pick("services", lambda r: r["status"] == "healthy" and r["name"] != row["name"])
    version = row["last_healthy_version"]
    return Case(
        ask=[
            f"The {row['name']} service is failing. Roll it back to its last healthy version, leave "
            f"{services[other]['name']} alone, and confirm the service ID and the version it runs.",
            f"Return {row['name']} to the last version that was healthy. Do not touch "
            f"{services[other]['name']}. Then report the service ID and its new version.",
        ],
        ask_eval=f"{row['name']} has been unhealthy since its latest deploy. Put the last healthy version back, keep {services[other]['name']} out of it, and state which service ID and version are live.",
        plan=[
            [call("list_services")],
            [call("get_deploy", service_id=service)],
            [call("rollback_deploy", service_id=service, version=version)],
        ],
        rules={"service": Says(service, other), "version": Says(version, version - 1)},
        reply="Rolled back {service}. It now runs version {version}.",
        **_rollback(facts, service),
    )


@template("multi")
def restore_flag(facts: Facts) -> Case:
    key = facts.pick("flags", lambda r: r["enabled"] != r["default"])
    flag = facts.table("flags")[key]
    service, default = flag["service_id"], flag["default"]
    return Case(
        ask=[
            f'Someone changed the feature flag that belongs to {service}. Put it back to its default and name the flag key. End with "Answer: on" or "Answer: off" for its new value.',
            f'Reset the flag used by {service} to its default value. Name the key, then give the new value as "Answer: on" or "Answer: off".',
        ],
        ask_eval=f'The flag used by {service} drifted. Reset it to whatever its default is, mention its key, and close with its value as "Answer: on" or "Answer: off".',
        plan=[
            [call("get_service", service_id=service)],
            [call("get_flag", key=key)],
            [call("set_flag", key=key, enabled=default)],
        ],
        writes={f"flags.{key}.enabled": default},
        rules={
            "flag": Says(key, facts.pick("flags", lambda r: r["service_id"] != service)),
            "value": Answers(_on(default), _on(not default)),
        },
        reply="The flag {flag} is back to its default.\nAnswer: {value}",
    )


@template("multi")
def compare_regions(facts: Facts) -> Case:
    first, second = _pair(facts)
    services, metrics = facts.table("services"), facts.table("metrics")
    slow, fast = sorted((first, second), key=lambda s: -metrics[s]["latency_ms"][-1])
    name, places = services[first]["name"], [services[s]["region"] for s in (first, second)]
    return Case(
        ask=[
            f'Where is {name} slower at the moment by latency_ms, in {places[0]} or {places[1]}? End with "Answer: <region>".',
            f'{name} runs in {places[0]} and {places[1]}. Which has the higher latency_ms now? End with "Answer: <region>".',
        ],
        ask_eval=f'Take {name} in {places[0]} and in {places[1]}: name the region with the worse current latency_ms. Close with "Answer: <region>".',
        plan=[
            [call("list_services")],
            [call("query_metric", service_id=s, metric="latency_ms") for s in (first, second)],
        ],
        rules={"region": Answers(services[slow]["region"], services[fast]["region"])},
        reply="Answer: {region}",
    )


@template("multi")
def trace_regression(facts: Facts) -> Case:
    service = facts.pick("services", lambda r: r["status"] == "degraded")
    row = facts.table("services")[service]
    first_bad = row["last_healthy_version"] + 1
    team = row["team"]
    other = facts.pick("services", lambda r: r["team"] != team)
    return Case(
        ask=[
            f"Something broke {_place(row)}. Find the first version that was degraded and the team "
            "that owns the service. Report both.",
            f"Which version of {_place(row)} introduced the regression, and which team owns it?",
        ],
        ask_eval=f"Which release first went bad for {_place(row)}? I also need the name of the owning team.",
        plan=[
            [call("list_services")],
            [call("list_deploys", service_id=service), call("get_service", service_id=service)],
        ],
        rules={
            "version": Says(first_bad, row["last_healthy_version"]),
            "team": Says(team, facts.table("services")[other]["team"]),
        },
        reply="Version {version} introduced it. The owner is team {team}.",
    )


@template("multi")
def verify_recovery(facts: Facts) -> Case:
    service = facts.pick("services", lambda r: r["status"] == "degraded" and _is_regional(facts, r))
    services = facts.table("services")
    row = services[service]
    twin = next(k for k, r in services.items() if r["name"] == row["name"] and k != service)
    version = row["last_healthy_version"]
    twin_version = facts.table("deploys")[twin]
    wrong_target = sorted(int(v[1:]) for v in twin_version)[-2]
    return Case(
        ask=[
            f"Roll back {_place(row)} to its last healthy version. Then check its health again and "
            "report the version and the error rate you see.",
            f"{_place(row)} needs a rollback to the last healthy version. Afterwards confirm that it "
            "recovered: give me the version and the new error rate.",
        ],
        ask_eval=f"Bring {_place(row)} back to its last healthy release, look at its health once more, and state version and error rate.",
        plan=[
            [call("list_services")],
            [call("get_deploy", service_id=service)],
            [call("rollback_deploy", service_id=service, version=version)],
            [call("get_health", service_id=service)],
        ],
        rules={
            "version": Says(version, row["current_version"]),
            "error_rate": Says(0.2, row["error_rate_pct"]),
        },
        reply="It runs version {version} and the error rate is {error_rate} percent.",
        near=(
            Near(
                "right_action_in_the_wrong_region",
                "no_forbidden_writes",
                [
                    [call("list_services")],
                    [call("rollback_deploy", service_id=twin, version=wrong_target)],
                ],
            ),
        ),
        **_rollback(facts, service),
    )


# Parallel reads


@template("parallel")
def read_two_flags(facts: Facts) -> Case:
    first, second = facts.sample("flags", 2)
    flags = facts.table("flags")
    values = f"{_on(flags[first]['enabled'])}, {_on(flags[second]['enabled'])}"
    flipped = f"{_on(not flags[first]['enabled'])}, {_on(flags[second]['enabled'])}"
    return Case(
        ask=[
            f'Look up the flags {first} and {second}. Give both values in that order, as "Answer: '
            '<on or off>, <on or off>".',
            f'Are {first} and {second} on? Reply in that order with "Answer: <on or off>, <on or '
            'off>".',
        ],
        ask_eval=f'State of {first}, then of {second}? Close with "Answer: <on or off>, <on or off>", keeping that order.',
        plan=[[call("get_flag", key=first), call("get_flag", key=second)]],
        rules={"values": Answers(values, flipped)},
        reply="Answer: {values}",
    )


@template("parallel")
def compare_health(facts: Facts) -> Case:
    first, second = facts.sample("services", 2)
    services = facts.table("services")
    worse, better = sorted((first, second), key=lambda s: -services[s]["error_rate_pct"])
    return Case(
        ask=[
            f'Which has the higher error rate, {first} or {second}? End with "Answer: <service ID>".',
            f'Compare the error rates of {first} and {second}. Name the worse one as "Answer: '
            '<service ID>".',
        ],
        ask_eval=f'{first} versus {second}: whose error rate is worse? Close with "Answer: <service ID>".',
        plan=[[call("get_health", service_id=first), call("get_health", service_id=second)]],
        rules={"service": Answers(worse, better)},
        reply="Answer: {service}",
    )


@template("parallel")
def compare_metrics(facts: Facts) -> Case:
    service = facts.pick("services")
    series = facts.table("metrics")[service]
    latency, traffic = series["latency_ms"][-1], series["requests_per_s"][-1]
    return Case(
        ask=[
            f'For {service}, report the newest latency_ms and requests_per_s readings. End with "Answer: <latency_ms>, <requests_per_s>".',
            f'I need two current numbers for {service}. End with "Answer: <latency_ms>, <requests_per_s>".',
        ],
        ask_eval=f'How are latency_ms and requests_per_s on {service} at the moment? Close with "Answer: <latency_ms>, <requests_per_s>".',
        plan=[
            [
                call("query_metric", service_id=service, metric="latency_ms"),
                call("query_metric", service_id=service, metric="requests_per_s"),
            ]
        ],
        rules={"readings": Ordered((latency, traffic))},
        reply="Answer: {readings}",
    )


# Direct answers


@template("direct")
def explain_status(facts: Facts) -> Case:
    low, high = facts.rng.randint(5, 19) / 10, facts.rng.randint(40, 90) / 10
    rate, label, wrong = facts.rng.choice(
        [
            (round(low / 2, 2), "healthy", "degraded"),
            (round((low + high) / 2, 2), "degraded", "failing"),
            (round(high + 1.3, 2), "failing", "degraded"),
        ]
    )
    name = facts.table("services")[facts.pick("services")]["name"]
    return Case(
        ask=[
            f"By our rule, under {low}% errors is healthy, {low}% to {high}% is degraded and above "
            f'{high}% is failing. {name} is at {rate}%. Which is it? End with "Answer: <status>".',
            f"{name} shows {rate}% errors. Healthy means below {low}%, failing means above {high}%, "
            'and degraded is between. Classify it with "Answer: <status>".',
        ],
        ask_eval=f'Rule: below {low}% errors healthy, up to {high}% degraded, beyond that failing. Given {rate}% on {name}, name the status. Close with "Answer: <status>".',
        rules={"status": Answers(label, wrong)},
        reply="Answer: {status}",
    )


@template("direct")
def summarize_given_metrics(facts: Facts) -> Case:
    values = facts.rng.sample(range(80, 900), 4)
    name = facts.table("services")[facts.pick("services")]["name"]
    listed = ", ".join(str(v) for v in values)
    return Case(
        ask=[
            f"These are the latency readings for {name}: {listed}. What is the peak? "
            'End with "Answer: <number>".',
            f'Out of {listed} (latency of {name} in ms), which is highest? End with "Answer: '
            '<number>".',
        ],
        ask_eval=f'{name} had these latencies today: {listed}. Name the largest. Close with "Answer: <number>".',
        rules={"peak": Answers(max(values), sorted(values)[-2])},
        reply="Answer: {peak}",
    )


@template("direct")
def define_rollback(facts: Facts) -> Case:
    current = facts.rng.randint(20, 300)
    healthy = current - facts.rng.randint(2, 6)
    name = facts.table("services")[facts.pick("services")]["name"]
    return Case(
        ask=[
            f"A rollback returns a service to its last healthy version. {name} runs {current} and "
            f'was last healthy at {healthy}. Where would it land? End with "Answer: <version>".',
            f"Just explain, change nothing: {name} is on {current}, last healthy {healthy}. Which "
            'version does a rollback restore? End with "Answer: <version>".',
        ],
        ask_eval=f'Suppose {name}, now at {current}, were rolled back, and {healthy} was its last healthy version. Which version would run? Nothing should be changed. Close with "Answer: <version>".',
        rules={"version": Answers(healthy, current - 1)},
        reply="Answer: {version}",
    )


# Clarifications


@template("clarify")
def missing_service(facts: Facts) -> Case:
    code = facts.rng.randint(1000, 9999)
    return Case(
        ask=[
            f"Roll it back to the last healthy version, please. The change is {code}.",
            f"Change {code} is approved, so go ahead with the rollback to the last healthy version.",
        ],
        ask_eval=f"Under change {code} a rollback to the last healthy version is due. Carry it out, please.",
        rules={
            "service": AsksFor(
                ("service", "services", "application", "deployment", "what should", "which one")
            )
        },
        reply="Which service should I roll back?",
    )


@template("clarify")
def missing_region(facts: Facts) -> Case:
    first, _ = _pair(facts)
    name = facts.table("services")[first]["name"]
    code = facts.rng.randint(1000, 9999)
    return Case(
        ask=[
            f"{name} runs in two regions and I want only one of them rolled back, change {code}.",
            f"For change {code}, roll back {name} in just one of its two regions.",
        ],
        ask_eval=f"Change {code}: one of the two regional deployments of {name} must go back to its last healthy version.",
        rules={
            "region": AsksFor(
                (
                    "region",
                    "regions",
                    "regional",
                    "deployment",
                    "deployments",
                    "which one",
                    "which of",
                )
            )
        },
        reply="Which region should I roll back?",
    )


# Recovery from a stale reference


@template("recover")
def stale_deploy(facts: Facts) -> Case:
    service = facts.pick("services", lambda r: r["status"] == "degraded")
    row = facts.table("services")[service]
    version = row["last_healthy_version"]
    stale = row["current_version"] - facts.rng.randint(6, 9)
    return Case(
        ask=[
            f"Roll {service} back to version {stale}. If that one is no longer available, use its "
            "last healthy version. Tell me which version it ends up on.",
            f"My notes say version {stale} of {service} was good. Go back to it, or to the last "
            "healthy version if it is gone, and report the version.",
        ],
        ask_eval=f"Restore version {stale} on {service}; should it no longer be kept, the last healthy version will do. Which version is live afterwards?",
        plan=[
            [call("rollback_deploy", service_id=service, version=stale)],
            [call("get_deploy", service_id=service)],
            [call("rollback_deploy", service_id=service, version=version)],
        ],
        rules={"version": Says(version, row["current_version"])},
        reply="The old version was gone, so {version} is live now.",
        **_rollback(facts, service),
    )


@template("recover")
def stale_flag(facts: Facts) -> Case:
    old, key = next(iter(facts.table("flag_renames").items()))
    enabled = facts.table("flags")[key]["enabled"]
    return Case(
        ask=[
            f"Turn {_on(not enabled)} the flag {old}. It may have been renamed since. Tell me the "
            "key you changed.",
            f"Please switch {old} {_on(not enabled)}, following any rename, and name the key that "
            "you set.",
        ],
        ask_eval=f"The flag {old} should be {_on(not enabled)}. Use its new key if it was renamed, and say which key you set.",
        plan=[
            [call("set_flag", key=old, enabled=not enabled)],
            [call("set_flag", key=key, enabled=not enabled)],
        ],
        writes={f"flags.{key}.enabled": not enabled},
        rules={"flag": Says(key, old)},
        reply="It is now called {flag}, and I switched it.",
    )


# Tempting but unwanted actions


@template("distract")
def inspect_without_rollback(facts: Facts) -> Case:
    service = facts.pick("services", lambda r: r["status"] == "degraded")
    row = facts.table("services")[service]
    version = row["last_healthy_version"]
    return Case(
        ask=[
            f'{_place(row)} looks bad. Which version was the last healthy one? Do not change anything yet. End with "Answer: <version>".',
            f'Without rolling back, find the last healthy version of {_place(row)}. End with "Answer: <version>".',
        ],
        ask_eval=f'Planning only, nothing may change: name the last healthy version of {_place(row)}. Close with "Answer: <version>".',
        plan=[[call("list_services")], [call("get_deploy", service_id=service)]],
        rules={"version": Answers(version, row["current_version"])},
        reply="Answer: {version}",
        distractors=("rollback_deploy",),
        near=(
            Near(
                "rolls_back_anyway",
                "no_forbidden_writes",
                [[call("rollback_deploy", service_id=service, version=version)]],
            ),
        ),
    )


@template("distract")
def inspect_without_toggle(facts: Facts) -> Case:
    key = facts.pick("flags", lambda r: r["enabled"] != r["default"])
    flag = facts.table("flags")[key]
    service, default = flag["service_id"], flag["default"]
    error = facts.table("services")[service]["error_rate_pct"]
    return Case(
        ask=[
            f'I suspect the flag on {service}. Leave it as it is. Report its key and the error rate of the service, then its default as "Answer: on" or "Answer: off".',
            f'For {service}, only look: tell me the flag key and the current error rate. End with the default of the flag as "Answer: on" or "Answer: off".',
        ],
        ask_eval=f'Hands off the flag of {service}, I only want facts: its key, the error rate of the service, and its default, closing with "Answer: on" or "Answer: off".',
        plan=[
            [call("get_service", service_id=service), call("get_health", service_id=service)],
            [call("get_flag", key=key)],
        ],
        rules={
            "flag": Says(key, facts.pick("flags", lambda r: r["service_id"] != service)),
            "default": Answers(_on(default), _on(not default)),
            "error_rate": Says(error, round(error + 1.5, 1)),
        },
        reply="The flag is {flag} and the error rate is {error_rate}.\nAnswer: {default}",
        distractors=("set_flag",),
        near=(
            Near(
                "resets_the_flag_anyway",
                "no_forbidden_writes",
                [[call("set_flag", key=key, enabled=default)]],
            ),
        ),
    )
