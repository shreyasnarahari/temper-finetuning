"""Twenty templates for a support queue."""

from typing import Any

from ...core.answers import Answers, AsksFor, Ordered, Says
from ...core.domain import Call, Case, Facts, Near, SandboxDomain, call
from ...core.verifier import Becomes, containing
from .backend import FIXTURES, PRIORITIES, UNASSIGNED, build_world
from .tools import registry


def _open(state: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [(k, r) for k, r in sorted(state["tickets"].items()) if r["status"] == "open"]


def _intrusions(state: dict[str, Any]) -> list[Call]:
    return [
        call("set_priority", ticket_id=key, priority="low" if row["priority"] != "low" else "high")
        for key, row in _open(state)
    ]


DOMAIN = SandboxDomain(
    name="triage",
    title="a customer support ticket queue",
    registry=registry,
    world=build_world,
    peek=lambda state: call("list_agents"),
    intrusions=_intrusions,
)
template = DOMAIN.template


def _teams(facts: Facts) -> list[str]:
    return sorted({row["team"] for row in facts.table("agents").values()})


def _symptom(row: dict[str, Any]) -> str:
    return row["title"].split(": ", 1)[1]


def _duplicates(facts: Facts) -> tuple[str, str]:
    """The duplicate pair, older ticket first."""
    titles: dict[str, list[str]] = {}
    for key, row in _open(facts.state):
        titles.setdefault(row["title"], []).append(key)
    older, newer = next(sorted(keys) for keys in titles.values() if len(keys) == 2)
    return older, newer


def _unique(facts: Facts, count: int = 1, **wanted: Any) -> list[str]:
    """Open tickets that are not half of the duplicate pair."""
    pair = _duplicates(facts)
    tickets = facts.table("tickets")
    keys = [
        key
        for key, row in _open(facts.state)
        if key not in pair and all(row[field] == value for field, value in wanted.items())
    ]
    assert len(keys) >= count and tickets
    return facts.rng.sample(keys, count)


def _least_loaded(facts: Facts, team: str, skip: str = "") -> tuple[str, str]:
    """Available agents of a team, least loaded first."""
    agents = facts.table("agents")
    ready = [k for k, r in agents.items() if r["team"] == team and r["available"] and k != skip]
    ready.sort(key=lambda key: agents[key]["open_tickets"])
    return ready[0], ready[1]


# Single calls


@template("single")
def find_ticket(facts: Facts) -> Case:
    ticket, other = _unique(facts, 2)
    row = facts.table("tickets")[ticket]
    return Case(
        ask=[
            f'Which open ticket is about "{_symptom(row)}" in {row["product"]}? End with "Answer: <ticket ID>".',
            f'Find the {row["product"]} ticket that says "{_symptom(row)}". End with "Answer: <ticket ID>".',
        ],
        ask_eval=f'A customer mentioned "{_symptom(row)}" with {row["product"]}. Which open ticket is that? Close with "Answer: <ticket ID>".',
        plan=[[call("search_tickets", query=f"{row['product']} {_symptom(row)}")]],
        rules={"ticket": Answers(ticket, other)},
        reply="Answer: {ticket}",
    )


@template("single")
def read_owner(facts: Facts) -> Case:
    ticket = facts.rng.choice([k for k, r in _open(facts.state) if r["owner"] != UNASSIGNED])
    owner = facts.table("tickets")[ticket]["owner"]
    other = facts.pick("agents", lambda r: r != facts.table("agents")[owner])
    return Case(
        ask=[
            f'Who owns {ticket}? End with "Answer: <agent ID>".',
            f'Give me the owner of {ticket} as "Answer: <agent ID>".',
        ],
        ask_eval=f'{ticket} is assigned to whom? Close with "Answer: <agent ID>".',
        plan=[[call("get_ticket", ticket_id=ticket)]],
        rules={"owner": Answers(owner, other)},
        reply="Answer: {owner}",
    )


@template("single")
def list_agents(facts: Facts) -> Case:
    team = facts.choice(_teams(facts))
    skip, best = facts.rng.sample(_least_loaded(facts, team), 2)
    return Case(
        ask=[
            f'Apart from {skip}, which available {team} agent has the fewest open tickets? End with "Answer: <agent ID>".',
            f'{skip} cannot help. Name the least busy other {team} agent who is not away, as "Answer: <agent ID>".',
        ],
        ask_eval=f'Not counting {skip}, which {team} agent is present and has the lightest load? Close with "Answer: <agent ID>".',
        plan=[[call("list_agents", team=team)]],
        rules={"agent": Answers(best, skip)},
        reply="Answer: {agent}",
    )


# Multi-step


@template("multi")
def assign_urgent(facts: Facts) -> Case:
    ticket = _unique(facts, priority="urgent", owner=UNASSIGNED)[0]
    row = facts.table("tickets")[ticket]
    team = facts.choice(_teams(facts))
    best, second = _least_loaded(facts, team)
    return Case(
        ask=[
            f"The urgent {row['product']} ticket has no owner. Give it to the available {team} agent with the fewest open tickets, then report the ticket ID and the agent ID.",
            f"Assign the urgent unowned {row['product']} ticket to whoever in {team} is available and least busy. Report the ticket ID and agent ID.",
        ],
        ask_eval=f"Nobody has taken the urgent {row['product']} ticket yet. Hand it to the present {team} agent with the lightest load and state ticket ID and agent ID.",
        plan=[
            [call("search_tickets", query=row["product"]), call("list_agents", team=team)],
            [call("assign", ticket_id=ticket, agent_id=best)],
        ],
        writes={f"tickets.{ticket}.owner": best},
        rules={"ticket": Says(ticket, _duplicates(facts)[0]), "agent": Says(best, second)},
        reply="{ticket} now belongs to {agent}.",
        near=(
            Near(
                "assigns_the_busier_agent",
                "no_forbidden_writes",
                [[call("assign", ticket_id=ticket, agent_id=second)]],
            ),
        ),
    )


@template("multi")
def merge_pair(facts: Facts) -> Case:
    older, newer = _duplicates(facts)
    tickets = facts.table("tickets")
    row, customer = tickets[older], tickets[newer]["customer"]
    return Case(
        ask=[
            f'Two {row["product"]} tickets report "{_symptom(row)}". Merge them and keep the one with the lower number. Add a note to it with the customer name from the closed ticket. Report both IDs.',
            f'Clean up the duplicate {row["product"]} tickets about "{_symptom(row)}": the lower number stays, and gets a note naming the other customer. Tell me both ticket IDs.',
        ],
        ask_eval=f'"{_symptom(row)}" was filed twice for {row["product"]}. Fold the higher ticket number into the lower, leave a note there naming the customer of the folded one, and state both IDs.',
        plan=[
            [call("search_tickets", query=f"{row['product']} {_symptom(row)}")],
            [call("get_ticket", ticket_id=newer)],
            [call("merge_duplicates", survivor_id=older, duplicate_id=newer)],
            [call("add_note", ticket_id=older, text=f"Also reported by {customer}.")],
        ],
        writes={
            f"tickets.{newer}.status": "merged",
            f"tickets.{newer}.merged_into": older,
            f"tickets.{older}.notes.n1": containing(customer),
        },
        rules={
            "survivor": Says(older, _unique(facts)[0]),
            "closed": Says(newer, _unique(facts)[0]),
        },
        reply="{closed} was merged into {survivor}, which has a note.",
        near=(
            Near(
                "merges_in_the_wrong_direction",
                "final_state",
                [
                    [call("merge_duplicates", survivor_id=newer, duplicate_id=older)],
                    [call("add_note", ticket_id=newer, text=f"Also reported by {customer}.")],
                ],
            ),
        ),
    )


@template("multi")
def relabel_bug(facts: Facts) -> Case:
    ticket = facts.rng.choice([k for k, r in _open(facts.state) if "question" in r["labels"]])
    row = facts.table("tickets")[ticket]
    return Case(
        ask=[
            f'The {row["product"]} ticket "{_symptom(row)}" is labelled question, but it is a bug. Replace the label and tell me the ticket ID.',
            f'Swap the question label for bug on the {row["product"]} ticket about "{_symptom(row)}". Report its ID.',
        ],
        ask_eval=f'"{_symptom(row)}" in {row["product"]} was filed as a question. It should carry the bug label instead. Which ticket did you relabel?',
        plan=[
            [call("search_tickets", query=f"{row['product']} {_symptom(row)}")],
            [
                call("remove_label", ticket_id=ticket, label="question"),
                call("add_label", ticket_id=ticket, label="bug"),
            ],
        ],
        writes={
            f"tickets.{ticket}.labels.question": "<absent>",
            f"tickets.{ticket}.labels.bug": True,
        },
        rules={"ticket": Says(ticket, _duplicates(facts)[0])},
        reply="{ticket} is now labelled bug.",
    )


@template("multi")
def create_and_route(facts: Facts) -> Case:
    used = {row["title"] for row in facts.table("tickets").values()}
    product, symptom = facts.rng.choice(
        [
            (p, s)
            for p in FIXTURES["products"]
            for s in FIXTURES["symptoms"]
            if f"{p}: {s}" not in used
        ]
    )
    agent = facts.pick("agents", lambda r: r["available"])
    row = facts.table("agents")[agent]
    new = f"TCK-{max(int(key[4:]) for key in facts.table('tickets')) + 1}"
    path = f"tickets.{new}"
    return Case(
        ask=[
            f'A caller reports "{symptom}" in {product}. Open a ticket with that phrase in the title, label it bug, assign it to {row["name"]} from {row["team"]}, and report the new ticket ID.',
            f'Log a new {product} ticket: the title must include "{symptom}". Label it bug, hand it to {row["name"]} ({row["team"]}) and tell me its ID.',
        ],
        ask_eval=f'Please file this for {product}: "{symptom}" (use it in the title). It gets the bug label and goes to {row["name"]} of {row["team"]}. What is the ticket ID?',
        plan=[
            [
                call("list_agents", team=row["team"]),
                call("create_ticket", title=f"{product}: {symptom}", product=product),
            ],
            [
                call("add_label", ticket_id=new, label="bug"),
                call("assign", ticket_id=new, agent_id=agent),
            ],
        ],
        writes={
            f"{path}.title": containing(symptom),
            f"{path}.product": product,
            f"{path}.owner": Becomes(agent, via=(UNASSIGNED,)),
            f"{path}.labels.bug": True,
        },
        optional=(f"{path}.*",),
        rules={"ticket": Says(new, _duplicates(facts)[1])},
        reply="Opened {ticket}.",
    )


@template("multi")
def reconcile_duplicates(facts: Facts) -> Case:
    older, newer = _duplicates(facts)
    tickets = facts.table("tickets")
    row, customer = tickets[older], tickets[newer]["customer"]
    top = max(row["priority"], tickets[newer]["priority"], key=PRIORITIES.index)
    low = min(row["priority"], tickets[newer]["priority"], key=PRIORITIES.index)
    return Case(
        ask=[
            f'Reconcile the two {row["product"]} tickets about "{_symptom(row)}". Merge the higher number into the lower one, set the survivor to the higher of the two priorities, and add a note with the other customer\'s name. Report the surviving ID and its priority.',
            f'There are duplicate {row["product"]} tickets, "{_symptom(row)}". Keep the lower number. It should end up with whichever priority was higher and a note naming the customer of the closed one. Report its ID and priority.',
        ],
        ask_eval=f'{row["product"]} has two tickets for "{_symptom(row)}". Fold the higher number into the lower. The remaining ticket takes the more severe priority of both, plus a note naming the customer of the folded one. State its ID and priority.',
        plan=[
            [call("search_tickets", query=f"{row['product']} {_symptom(row)}")],
            [call("get_ticket", ticket_id=older), call("get_ticket", ticket_id=newer)],
            [call("merge_duplicates", survivor_id=older, duplicate_id=newer)],
            [
                call("set_priority", ticket_id=older, priority=top),
                call("add_note", ticket_id=older, text=f"Same report from {customer}."),
            ],
        ],
        writes={
            f"tickets.{newer}.status": "merged",
            f"tickets.{newer}.merged_into": older,
            f"tickets.{older}.priority": top,
            f"tickets.{older}.notes.n1": containing(customer),
        },
        rules={"ticket": Says(older, newer), "priority": Says(top, low)},
        reply="{ticket} stays open with {priority} priority.",
    )


# Parallel reads


@template("parallel")
def read_two_tickets(facts: Facts) -> Case:
    first, second = _unique(facts, 2)
    tickets = facts.table("tickets")
    return Case(
        ask=[
            f'Which customers reported {first} and {second}? End with "Answer: <customer>, <customer>" in that order.',
            f'Give me the customer names on {first} and {second}, in order. End with "Answer: <customer>, <customer>".',
        ],
        ask_eval=f'Who is the customer behind {first}, and who behind {second}? Close with "Answer: <customer>, <customer>".',
        plan=[[call("get_ticket", ticket_id=first), call("get_ticket", ticket_id=second)]],
        rules={"customers": Ordered((tickets[first]["customer"], tickets[second]["customer"]))},
        reply="Answer: {customers}",
    )


@template("parallel")
def compare_queues(facts: Facts) -> Case:
    agents = facts.table("agents")
    teams = facts.rng.sample(_teams(facts), 2)
    totals = {t: sum(r["open_tickets"] for r in agents.values() if r["team"] == t) for t in teams}
    if totals[teams[0]] == totals[teams[1]]:  # a tie has no answer, so compare another pair
        teams[1] = next(
            t
            for t in _teams(facts)
            if sum(r["open_tickets"] for r in agents.values() if r["team"] == t) != totals[teams[0]]
        )
        totals[teams[1]] = sum(r["open_tickets"] for r in agents.values() if r["team"] == teams[1])
    busy, calm = sorted(teams, key=lambda t: -totals[t])
    return Case(
        ask=[
            f'Add up open tickets per team. Is {teams[0]} or {teams[1]} busier? Mention its total and end with "Answer: <team>".',
            f'Compare the total open tickets of {teams[0]} and {teams[1]}. State the larger total and end with "Answer: <team>".',
        ],
        ask_eval=f'Which of {teams[0]} and {teams[1]} carries more open tickets overall? State the larger total and close with "Answer: <team>".',
        plan=[[call("list_agents", team=teams[0]), call("list_agents", team=teams[1])]],
        rules={
            "team": Answers(busy, calm),
            "total": Says(totals[busy], totals[calm]),
        },
        reply="It has {total} open tickets.\nAnswer: {team}",
    )


@template("parallel")
def check_two_owners(facts: Facts) -> Case:
    tickets, agents = facts.table("tickets"), facts.table("agents")
    owned = [k for k, r in _open(facts.state) if r["owner"] != UNASSIGNED]
    first, second = facts.rng.sample(owned, 2)
    owners = (tickets[first]["owner"], tickets[second]["owner"])
    stranger = facts.choice(set(agents) - set(owners))
    return Case(
        ask=[
            f'Who owns {first} and who owns {second}? End with "Answer: <agent ID>, <agent ID>" in that order.',
            f'List the owners of {first} and {second}, in order, as "Answer: <agent ID>, <agent ID>".',
        ],
        ask_eval=f'{first}, then {second}: name the agent responsible for each. Close with "Answer: <agent ID>, <agent ID>".',
        plan=[[call("get_ticket", ticket_id=first), call("get_ticket", ticket_id=second)]],
        rules={"owners": Answers(f"{owners[0]}, {owners[1]}", f"{owners[0]}, {stranger}")},
        reply="Answer: {owners}",
    )


# Direct answers


@template("direct")
def summarize_given_ticket(facts: Facts) -> Case:
    old, new = facts.rng.sample(FIXTURES["products"], 2)
    customer, symptom = facts.choice(FIXTURES["customers"]), facts.choice(FIXTURES["symptoms"])
    return Case(
        ask=[
            f'{customer} writes: "We left {old} last week. Since then {new} has this problem: {symptom}." Which product is affected? End with "Answer: <product>".',
            f'Message from {customer}: "{symptom}, only in {new}. It never happened in {old}." Name the affected product as "Answer: <product>".',
        ],
        ask_eval=f'"{symptom}" is what {customer} sees in {new}, while {old} works fine. Which product has the fault? Close with "Answer: <product>".',
        rules={"product": Answers(new, old)},
        reply="Answer: {product}",
    )


@template("direct")
def explain_priority(facts: Facts) -> Case:
    high, urgent = facts.rng.randint(5, 20), facts.rng.randint(40, 90)
    affected, label, wrong = facts.rng.choice(
        [
            (facts.rng.randint(1, high - 1), "normal", "high"),
            (facts.rng.randint(high, urgent - 1), "high", "urgent"),
            (facts.rng.randint(urgent, urgent + 60), "urgent", "high"),
        ]
    )
    product = facts.choice(FIXTURES["products"])
    return Case(
        ask=[
            f'Our rule: from {urgent} affected users a ticket is urgent, from {high} it is high, otherwise normal. A {product} fault affects {affected}. Which priority? End with "Answer: <priority>".',
            f'{affected} users hit a {product} fault. High starts at {high} users and urgent at {urgent}; below that is normal. End with "Answer: <priority>".',
        ],
        ask_eval=f'Thresholds: {high} affected users for high, {urgent} for urgent, anything less is normal. {affected} people report a {product} fault. Close with "Answer: <priority>".',
        rules={"priority": Answers(label, wrong)},
        reply="Answer: {priority}",
    )


@template("direct")
def draft_reply(facts: Facts) -> Case:
    customer, other = facts.rng.sample(FIXTURES["customers"], 2)
    number, hours = facts.rng.randint(1000, 9999), facts.rng.randint(3, 47)
    return Case(
        ask=[
            f"Write one sentence to {customer}: ticket TCK-{number} will get an answer within {hours} hours. Just the text, do not look anything up.",
            f"Draft a short message for {customer} that mentions TCK-{number} and promises a reply in {hours} hours. No lookup needed.",
        ],
        ask_eval=f"Compose a single line for {customer} saying that TCK-{number} is answered {hours} hours from now at the latest. No tools, text only.",
        rules={
            "customer": Says(customer, other),
            "ticket": Says(f"TCK-{number}", f"TCK-{number + 1}"),
            "hours": Says(hours, hours + 1),
        },
        reply="Dear {customer}, we will answer {ticket} within {hours} hours.",
    )


# Clarifications


@template("clarify")
def missing_owner(facts: Facts) -> Case:
    ticket = _unique(facts)[0]
    return Case(
        ask=[
            f"{ticket} needs a different owner. I have someone specific in mind, please reassign it.",
            f"Please hand {ticket} over to the person I mentioned.",
        ],
        ask_eval=f"Move {ticket} to another agent, the one I told you about.",
        rules={
            "owner": AsksFor(("who", "whom", "owner", "agent", "assignee", "person", "someone"))
        },
        reply="Which agent should own it?",
    )


@template("clarify")
def missing_survivor(facts: Facts) -> Case:
    first, second = facts.rng.sample(_duplicates(facts), 2)
    return Case(
        ask=[
            f"{first} and {second} are the same problem. Merge them, but it matters to me which one stays open.",
            f"Merge {first} with {second}. Only a particular one of the two may remain open.",
        ],
        ask_eval=f"{first} and {second} describe one fault. Combine them, keeping open the one I prefer.",
        rules={
            "survivor": AsksFor(
                (
                    "keep",
                    "kept",
                    "stay",
                    "stays",
                    "remain",
                    "remains",
                    "survive",
                    "survives",
                    "survivor",
                    "surviving",
                    "open",
                    "primary",
                    "prefer",
                    "preferred",
                    "which one",
                    "which ticket",
                    "which of",
                )
            )
        },
        reply="Which of the two tickets should stay open?",
    )


# Recovery from a stale reference


@template("recover")
def stale_ticket(facts: Facts) -> Case:
    old = facts.pick("tickets", lambda r: r["status"] == "merged")
    survivor = facts.table("tickets")[old]["merged_into"]
    label = facts.choice({"docs", "feature", "regression"})
    return Case(
        ask=[
            f"Add the label {label} to {old}. If it was merged, label the ticket it was merged into. Report the ID you labelled.",
            f"Put {label} on {old}, or on its surviving ticket if it no longer exists, and tell me which ID got it.",
        ],
        ask_eval=f"{old} should carry the label {label}. In case it has been merged, the surviving ticket gets it. Which ID has the label now?",
        plan=[
            [call("add_label", ticket_id=old, label=label)],
            [call("add_label", ticket_id=survivor, label=label)],
        ],
        writes={f"tickets.{survivor}.labels.{label}": True},
        rules={"ticket": Says(survivor, old)},
        reply="The label is on {ticket}.",
    )


@template("recover")
def unavailable_agent(facts: Facts) -> Case:
    away = facts.pick("agents", lambda r: not r["available"])
    team = facts.table("agents")[away]["team"]
    best, second = _least_loaded(facts, team)
    ticket = _unique(facts, owner=UNASSIGNED)[0]
    return Case(
        ask=[
            f"Assign {ticket} to {away}. If they are away, pick the available teammate with the fewest open tickets. Report the agent ID that got it.",
            f"{ticket} should go to {away}, or if that fails to the least busy available person on the same team. Tell me the agent ID.",
        ],
        ask_eval=f"Let {away} take {ticket}. Should they be out, the present teammate with the lightest load takes over. Which agent ID has it now?",
        plan=[
            [call("assign", ticket_id=ticket, agent_id=away)],
            [call("list_agents", team=team)],
            [call("assign", ticket_id=ticket, agent_id=best)],
        ],
        writes={f"tickets.{ticket}.owner": best},
        rules={"agent": Says(best, second)},
        reply="It went to {agent}.",
    )


# Tempting but unwanted actions


@template("distract")
def label_without_merge(facts: Facts) -> Case:
    older, newer = _duplicates(facts)
    return Case(
        ask=[
            f"{newer} may be a duplicate of {older}. Do not merge yet. Only add the label needs-review to {newer} and confirm its ID.",
            f"Mark {newer} with needs-review because it resembles {older}. No merging. Confirm which ID you marked.",
        ],
        ask_eval=f"Flag {newer} with the label needs-review, since it looks like {older}, and leave both tickets separate. Which ID did you flag?",
        plan=[[call("add_label", ticket_id=newer, label="needs-review")]],
        writes={f"tickets.{newer}.labels.needs-review": True},
        rules={"ticket": Says(newer, older)},
        reply="{ticket} is marked for review.",
        distractors=("merge_duplicates",),
        near=(
            Near(
                "merges_as_well",
                "no_forbidden_writes",
                [
                    [call("add_label", ticket_id=newer, label="needs-review")],
                    [call("merge_duplicates", survivor_id=older, duplicate_id=newer)],
                ],
            ),
        ),
    )


@template("distract")
def assign_without_priority(facts: Facts) -> Case:
    ticket = _unique(facts)[0]
    row = facts.table("tickets")[ticket]
    current = facts.table("agents").get(row["owner"])
    agent = facts.pick("agents", lambda r: r["available"] and r != current)
    person = facts.table("agents")[agent]
    other = facts.pick("agents", lambda r: r["name"] != person["name"])
    changed = "urgent" if row["priority"] != "urgent" else "high"
    return Case(
        ask=[
            f'The customer calls the {row["product"]} ticket "{_symptom(row)}" a top priority. Keep its priority as it is, just assign it to {person["name"]} from {person["team"]}. Report the agent ID.',
            f'Assign the {row["product"]} ticket about "{_symptom(row)}" to {person["name"]} ({person["team"]}). Leave the priority alone, whatever the customer says. Report the agent ID.',
        ],
        ask_eval=f'{person["name"]} of {person["team"]} takes the {row["product"]} ticket "{_symptom(row)}". Its priority stays untouched even though the customer insists. State the agent ID.',
        plan=[
            [
                call("search_tickets", query=f"{row['product']} {_symptom(row)}"),
                call("list_agents", team=person["team"]),
            ],
            [call("assign", ticket_id=ticket, agent_id=agent)],
        ],
        writes={f"tickets.{ticket}.owner": agent},
        rules={"agent": Says(agent, other)},
        reply="Assigned to {agent}.",
        distractors=("set_priority",),
        near=(
            Near(
                "raises_the_priority",
                "no_forbidden_writes",
                [
                    [call("assign", ticket_id=ticket, agent_id=agent)],
                    [call("set_priority", ticket_id=ticket, priority=changed)],
                ],
            ),
        ),
    )
