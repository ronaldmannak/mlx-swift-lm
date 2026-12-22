"""Short, self-contained facts and exact answers for the Muse prefill sweep.

The renderer supplies the neutral records, chat template and total token count.
Use each family with indices 0 through 5. The facts and answer stay fixed when
the renderer repeats an instance at a different length.
"""

import json


FAMILIES = ["lookup", "multihop", "arithmetic", "code", "json", "instructions"]
LENGTHS = (621, 1025, 2049, 3001, 4097, 6145)
_POSITIONS = (0.03, 0.21, 0.39, 0.61, 0.79, 0.97)


def _lookup(i):
    entries = (
        ("Alder", "silver", "VB42"),
        ("Rowan", "gold", "FK75"),
        ("Linden", "silver", "HZ31"),
        ("Alder", "gold", "CL86"),
        ("Rowan", "silver", "DM59"),
        ("Linden", "gold", "PS24"),
    )
    house, badge, code = entries[i]
    rows = [f"{h} | {b} | {c}" for h, b, c in entries]
    return (
        "Juniper access register (house | badge color | locker code)\n" + "\n".join(rows),
        f"In the Juniper access register, which locker code goes with the {badge} "
        f"badge for {house} house? Reply with only the four-character code.",
        code,
    )


def _multihop(i):
    # An itinerary, the key to its gate, and the keeper of that key.
    paths = (
        ("Foxtrot", "West", "Pearl", "Inez"),
        ("Delta", "North", "Flint", "Oscar"),
        ("Echo", "South", "Opal", "Jules"),
        ("Bravo", "East", "Slate", "Ari"),
        ("Alpha", "Lake", "Ruby", "Sofia"),
        ("Charlie", "Park", "Jade", "Leo"),
    )

    def links(column, order):
        return ", ".join(f"{paths[j][column]} -> {paths[j][column + 1]}" for j in order)

    return (
        "Kestrel festival assignments\n"
        "Route -> gate: " + links(0, (4, 2, 0, 5, 1, 3)) + "\n"
        "Gate -> key: " + links(1, (3, 0, 5, 1, 4, 2)) + "\n"
        "Key -> keeper: " + links(2, (1, 5, 4, 2, 3, 0)),
        f"At the Kestrel festival, who holds the key to the gate used by route "
        f"{paths[i][0]}? Reply with only the keeper's name.",
        paths[i][3],
    )


def _arithmetic(i):
    boxes, per_box, loose, spent = (
        (7, 12, 5, 31), (9, 8, 6, 19), (11, 7, 2, 36),
        (6, 15, 8, 27), (8, 14, 3, 49), (12, 9, 4, 25),
    )[i]
    return (
        f"Elm Studio stock note. The studio started Monday with {boxes} full boxes "
        f"of {per_box} blue tiles each and {loose} loose blue tiles. The artists used "
        f"{spent} blue tiles on Monday. The studio received 20 red tiles that evening. "
        "There were no other stock changes.",
        "How many blue tiles did Elm Studio have at the end of Monday? "
        "Reply with only the integer in decimal digits.",
        str(boxes * per_box + loose - spent),
    )


def _code(i):
    program, answer = (
        ("a = [4, 9, 2, 8, 5]\nprint(sum(a[1::2]))", 17),
        ("total = 0\nfor n in range(1, 6):\n    if n % 2:\n        total += n * n\nprint(total)", 35),
        ("a = [6, 2, 9]\nb = a.copy()\na[0] = 1\nprint(b[0] + a[-1])", 15),
        ("x = 3\nfor n in [1, 4, 2]:\n    x = 2 * x - n\nprint(x)", 10),
        ("d = {'red': 7, 'blue': 3}\nd['red'] += d.get('green', 5)\nprint(d['red'])", 12),
        ("s = 'banana'\nprint(10 * s.count('a') + s.index('n'))", 32),
    )[i]
    return (
        "Cobalt calculation, Python 3\n```python\n" + program + "\n```",
        "What does the Cobalt calculation print? Reply with only the integer in decimal digits.",
        str(answer),
    )


def _json(i):
    shipments = (
        ("G17", "Birch", 43), ("B52", "Iris", 27), ("G71", "Maple", 95),
        ("T38", "Oak", 18), ("B25", "Willow", 62), ("T83", "Fern", 74),
    )
    reference, dock, units = shipments[i]
    rows = [f"{ref},{name},{qty}" for ref, name, qty in shipments]
    return (
        "Marlin cargo manifest\nshipment,dock,units\n" + "\n".join(rows),
        f"Extract shipment {reference} from the Marlin cargo manifest. Return only a JSON "
        'object with exactly two keys, "dock" (string) and "units" (integer). Preserve '
        "capitalization. Omit Markdown.",
        json.dumps({"dock": dock, "units": units}, separators=(",", ":")),
    )


def _instructions(i):
    first, second = (
        ("copper", "orchid"), ("juniper", "violet"), ("sunset", "maple"),
        ("canvas", "lemon"), ("tulip", "pepper"), ("saffron", "birch"),
    )[i]
    return (
        f"Lantern workshop labels\nFirst label: {first}\nSecond label: {second}",
        "Use the Lantern workshop labels. Take the first two letters of the second label, "
        "then the last two letters of the first label. Join those parts in that order. "
        "Reply with only the four uppercase letters, without spaces.",
        (second[:2] + first[-2:]).upper(),
    )


_CASES = dict(zip(FAMILIES, (_lookup, _multihop, _arithmetic, _code, _json, _instructions)))


def make_case(family: str, i: int, length: int) -> dict:
    """Return a fact block, final question, expected answer string and placement."""
    if length <= 0:
        raise ValueError("Expected a positive target token count")
    index = i % len(_POSITIONS)
    prefix, suffix, answer = _CASES[family](index)
    return {
        "prefix": prefix,
        "suffix": suffix,
        "answer": answer,
        "position": _POSITIONS[(index + FAMILIES.index(family)) % len(_POSITIONS)],
    }
