"""Switch from local Bell readouts to a different coordination task without a QPU.

Run with `python examples/offline.py`. Every observation here was previously
recorded. Receipt and checkpoint paths mirror a live lab workflow.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from blackout import Lab, Task
from blackout.datasets import bell
from blackout.verify import check

SESSION = "fez-37-45-8dd900"


def main():
    history = bell(SESSION, bases=["ZZ", "YY"], repeats=[0])
    lab = Lab(history, budget=2048, batch=2048, alpha=0.05 / 256, allowed=[(0, 0), (1, 1), (2, 2)])
    learned = lab.policies()
    print("Offline", learned.status, learned.comparison.lower, learned.comparison.upper)
    ticket = lab.ask(learned.comparison)
    if ticket is None:
        raise RuntimeError("Expected a request on this archived example")
    print("Next measurement", ticket.basis, ticket.shots)
    print("Worst width and gap", lab.forecast.guaranteed_width, lab.forecast.gap)
    check(lab.forecast.dump())
    with TemporaryDirectory() as folder:
        checkpoint = lab.save(Path(folder) / "checkpoint.json")
        print(ticket.qasm().strip())
        # In the lab, compose the suffix after the original source preparation
        # and submit it once, indexing the external job by ticket.token.
        lab = Lab.load(checkpoint, history)
        if ticket.basis != (0, 0):
            raise RuntimeError("The requested basis is unavailable here")
        record = bell(SESSION, bases="XX", repeats=[0]).rows[0]
        receipt = ticket.reply_parity(record.plus, record.minus, job=record.job)
        decision = lab.resume(receipt)
        print("Rival after return", check(decision.dump()))
        for task in [learned.task, Task([[4, 4, 1], [4, -4, 0], [0, 0, 60]])]:
            result = lab.policies(task)
            print(
                "New task",
                result.status,
                result.comparison.lower,
                "additional copies",
                lab.costs["additional"],
            )
            check(result.comparison.dump())


if __name__ == "__main__":
    main()
