"""Tasks with answers that code can check.

Each task runs in its own empty folder. ``files`` are created first, ``check`` gets the
agent's final answer and the folder, and expected values are computed here rather than
typed in. Tasks in the ``calculate`` group need no files, so a model can also try them
without tools.
"""

import csv
import io
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List

Check = Callable[[str, Path], bool]


@dataclass(frozen=True)
class Task:
    name: str
    group: str
    prompt: str
    check: Check
    files: Dict[str, str] = field(default_factory=dict)


def numbers(text: str) -> List[float]:
    """Every number in a text, ignoring thousands separators."""
    plain = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", plain)]


def says(value: float, tolerance: float = 0.0) -> Check:
    """The final answer contains this number."""
    return lambda answer, _: any(abs(n - value) <= tolerance for n in numbers(answer))


def mentions(*words: str) -> Check:
    """The final answer contains every one of these words."""
    return lambda answer, _: all(w.lower() in answer.lower() for w in words)


def file_is(name: str, test: Callable[[str], bool]) -> Check:
    """The agent left a file whose content passes ``test``."""

    def check(_: str, folder: Path) -> bool:
        path = folder / name
        try:
            return path.is_file() and test(path.read_text(encoding="utf-8"))
        except (ValueError, KeyError, TypeError):
            return False

    return check


def collatz_steps(n: int) -> int:
    return 0 if n == 1 else 1 + collatz_steps(n // 2 if n % 2 == 0 else 3 * n + 1)


def is_prime(n: int) -> bool:
    return n > 1 and all(n % d for d in range(2, math.isqrt(n) + 1))


SALES = "region,month,units\n" + "\n".join(
    f"{region},{month},{(i * 37 + j * 53) % 91 + 10}"
    for i, region in enumerate(["north", "south", "east", "west"])
    for j, month in enumerate(["jan", "feb", "mar", "apr", "may", "jun"])
)
ROWS = [(r["region"], int(r["units"])) for r in csv.DictReader(io.StringIO(SALES))]
UNITS = {region: sum(u for r, u in ROWS if r == region) for region, _ in ROWS}
LOG = "\n".join(
    f"2026-03-{1 + i // 8:02d} {'ERROR' if i % 7 == 3 else 'WARN' if i % 5 == 0 else 'INFO'} "
    f"job {100 + i} finished in {(i * 29) % 83 + 5} ms"
    for i in range(60)
)
NOTES = (
    "Meeting notes, 12 May.\nThe launch moves from 3 June to 17 June because the "
    "payment provider needs another review.\nPriya owns the review. Tomas owns the "
    "launch email.\nBudget stays at $48,500.\n"
)
CONFIG = {"service": "billing", "port": 8080, "retries": 3, "debug": True}
CART = [("pens", 12, 1.35), ("paper", 7, 4.2), ("ink", 3, 18.99)]

TASKS: List[Task] = [
    # Calculate: a model can try these alone.
    Task("product", "calculate", "What is 48,317 times 9,264?", says(48317 * 9264)),
    Task(
        "compound",
        "calculate",
        "I put $12,500 in an account at 4.3% a year, compounded monthly. How much is there "
        "after 9 years? Give the amount to the nearest cent.",
        says(12500 * (1 + 0.043 / 12) ** 108, 0.011),
    ),
    Task(
        "prime",
        "calculate",
        "What is the 500th prime number?",
        says([n for n in range(2, 4000) if is_prime(n)][499]),
    ),
    Task(
        "digit_sum",
        "calculate",
        "What is the sum of the decimal digits of 2 to the power 200?",
        says(sum(int(d) for d in str(2**200))),
    ),
    Task(
        "hypotenuse",
        "calculate",
        "A right triangle has legs of 173.4 and 268.9. How long is the hypotenuse? Give two "
        "decimals.",
        says(math.hypot(173.4, 268.9), 0.006),
    ),
    Task(
        "collatz",
        "calculate",
        "Start at 97. If the number is even, halve it; if odd, triple it and add 1. How many "
        "steps does it take to reach 1?",
        says(collatz_steps(97)),
    ),
    Task(
        "multiples",
        "calculate",
        "What is the sum of all whole numbers from 1 to 9,999 that are divisible by 7 or 11?",
        says(sum(n for n in range(1, 10000) if n % 7 == 0 or n % 11 == 0)),
    ),
    Task(
        "letters",
        "calculate",
        "How many times does the letter s appear in: she sells seashells on the seashore, "
        "the shells she sells are surely seashells",
        says(
            "she sells seashells on the seashore, the shells she sells are surely "
            "seashells".count("s")
        ),
    ),
    # Read: the answer is in a file.
    Task(
        "find_date",
        "read",
        "Read notes.txt. What is the new launch date?",
        mentions("17 June"),
        {"notes.txt": NOTES},
    ),
    Task(
        "find_owner",
        "read",
        "According to notes.txt, who owns the launch email, and what is the budget?",
        lambda a, f: mentions("Tomas")(a, f) and says(48500)(a, f),
        {"notes.txt": NOTES},
    ),
    Task(
        "count_errors",
        "read",
        "How many lines in app.log are at level ERROR?",
        says(LOG.count(" ERROR ")),
        {"app.log": LOG},
    ),
    Task(
        "slowest_job",
        "read",
        "In app.log, which job number took the longest to finish?",
        says(100 + max(range(60), key=lambda i: (i * 29) % 83)),
        {"app.log": LOG},
    ),
    Task(
        "best_region",
        "read",
        "sales.csv has units sold by region and month. Which region sold the most in total, "
        "and how many units?",
        lambda a, f: mentions(max(UNITS, key=UNITS.get))(a, f) and says(max(UNITS.values()))(a, f),
        {"sales.csv": SALES},
    ),
    # Write: the result is a file.
    Task(
        "write_product",
        "write",
        "Work out 123 * 456 and write only the result to answer.txt.",
        file_is("answer.txt", lambda t: t.strip() == str(123 * 456)),
    ),
    Task(
        "write_json",
        "write",
        "Create team.json holding a JSON object with the key name set to Atlas and the key "
        "members set to the list Ana, Bo, Chen.",
        file_is(
            "team.json",
            lambda t: json.loads(t) == {"name": "Atlas", "members": ["Ana", "Bo", "Chen"]},
        ),
    ),
    Task(
        "edit_config",
        "write",
        "In config.json, change debug to false and port to 9090. Keep everything else the "
        "same and keep it valid JSON.",
        file_is(
            "config.json", lambda t: json.loads(t) == {**CONFIG, "debug": False, "port": 9090}
        ),
        {"config.json": json.dumps(CONFIG, indent=2)},
    ),
    Task(
        "write_squares",
        "write",
        "Write squares.csv with a header line n,square and then one line for each n from 1 "
        "to 12.",
        file_is(
            "squares.csv",
            lambda t: [line.strip() for line in t.strip().splitlines()]
            == ["n,square"] + [f"{n},{n * n}" for n in range(1, 13)],
        ),
    ),
    # Combine: several tools, or a problem on the way.
    Task(
        "region_report",
        "combine",
        "Add up the units per region in sales.csv and write totals.json: a JSON object "
        "from region name to total units.",
        file_is("totals.json", lambda t: json.loads(t) == UNITS),
        {"sales.csv": SALES},
    ),
    Task(
        "cart_total",
        "combine",
        "cart.csv lists item, quantity and unit price. Add 8.6% tax to the total. Write the "
        "final amount, rounded to 2 decimals, to total.txt and also tell me the amount.",
        lambda a, f: file_is(
            "total.txt",
            lambda t: says(round(sum(q * p for _, q, p in CART) * 1.086, 2), 0.0051)(t, f),
        )(a, f)
        and says(round(sum(q * p for _, q, p in CART) * 1.086, 2), 0.0051)(a, f),
        {"cart.csv": "item,quantity,price\n" + "\n".join(f"{i},{q},{p}" for i, q, p in CART)},
    ),
    Task(
        "missing_file",
        "combine",
        "Read report.txt and tell me the total in it. If the file isn't there, use "
        "report_old.txt instead and say that you did.",
        lambda a, f: says(7431)(a, f) and mentions("report_old")(a, f),
        {"report_old.txt": "Quarterly total: 7431 units\n"},
    ),
    Task(
        "fix_script",
        "combine",
        "broken.py should print the average of the numbers in it, but it crashes. Fix the file "
        "and tell me the average it prints.",
        lambda a, f: says(18.5)(a, f)
        and file_is("broken.py", lambda t: "values" in t and "leng(" not in t)(a, f),
        {"broken.py": "values = [12, 31, 7, 24]\nprint(sum(values) / leng(values))\n"},
    ),
    Task(
        "warn_lines",
        "combine",
        "Copy every WARN line of app.log, in order, to warnings.log and tell me how many "
        "there are.",
        lambda a, f: says(LOG.count(" WARN "))(a, f)
        and file_is(
            "warnings.log",
            lambda t: t.split("\n")[: LOG.count(" WARN ")]
            == [line for line in LOG.split("\n") if " WARN " in line],
        )(a, f),
        {"app.log": LOG},
    ),
    Task(
        "chain",
        "combine",
        "start.txt names another file. Keep following the names until a file holds a number, "
        "then tell me that number times 17.",
        says(613 * 17),
        {"start.txt": "next: b.txt", "b.txt": "next: deep/c.txt", "deep/c.txt": "613"},
    ),
    Task(
        "rename_column",
        "combine",
        "In sales.csv, rename the column units to quantity and leave everything else as it is.",
        file_is(
            "sales.csv",
            lambda t: t.strip().splitlines()
            == SALES.replace("region,month,units", "region,month,quantity").splitlines(),
        ),
        {"sales.csv": SALES},
    ),
]
