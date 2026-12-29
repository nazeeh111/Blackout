"""Train against observed transitions, then evaluate on the true transition law."""

import json
from pathlib import Path

from blackout.expedition import train
from verify import verify


def main():
    results = Path("results")
    cards = {
        s: json.loads((results / (s + ".witness.json")).read_text()) for s in ("launch", "hot", "loop")
    }
    for c in cards.values():
        verify(c)
    d = train(cards)
    print(d["values"], flush=True)
    print("first action and its learned margin", d["policy"][0][2][0], d["margin"][0][2][0])
    (results / "expedition.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    main()
