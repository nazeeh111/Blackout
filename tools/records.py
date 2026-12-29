"""Bundle only aggregate numeric records needed for the offline exhibit."""

import json
from pathlib import Path


def load(s):
    return json.loads(Path(s).read_text())


def build():
    obj = {k: load("results/" + k + ".witness.json") for k in ("hot", "cold", "launch", "loop")}
    for k in ["switch", "pulses", "dispatch", "clocks", "sensitivity"]:
        obj[k] = load("results/" + k + ".json")
    env = load("results/envelope.json")
    from fractions import Fraction

    obj["floors"] = {k: float(Fraction(x["quantum_floor"])) for k, x in env.items()}
    obj["zurich"] = load("data/zurich.json")
    obj["controller"] = load("results/online.json")
    obj["history"] = {}
    for name, item in load("results/recency.json").items():
        cap = item["capacity"]
        obj["history"][name] = dict(
            patch=item["patch"],
            rule=item["policy"],
            local=item["local"],
            anchor=item["by_rule"]["anchor"],
            hybrid=item["hybrid"],
            net=cap["max_net"],
            hindsight=cap["local"],
            noisy=float(Fraction(cap["noisy_floor"])),
            ideal=float(Fraction(cap["ideal_floor"])),
        )
    obj["detectors"] = load("results/instruments.json")
    obj["selective"] = load("results/selective.json")
    obj["retimed"] = load("results/clock-designs.json")["clocks"][-1]
    obj["windows"] = load("results/windows.json")["archival_model"]
    memory = load("results/memory.json")
    obj["memory"] = {
        k: memory[k] for k in ("audits", "transfer", "chosen", "predicted", "true_score", "ceiling_gap")
    }
    obj["memory"]["plan"] = load("examples/memory/plan.json")
    obj["memory"]["calibration"] = load("examples/memory/calibration.json")
    obj["trace"] = load("data/azure-windows.json")
    obj["expedition"] = load("results/expedition.json")
    obj["learning"] = load("results/identification.json")["summary"]
    obj["hardwareTransfer"] = load("results/transfer-hardware.json")["ideal"]["projection"]
    obj["contrarian"] = load("results/contrarian.json")
    dense = load("results/dense.json")
    obj["dense"] = {k: dense[k]["full"] for k in ("cold", "hot")}
    obj["moved"] = load("results/move.json")
    obj["llm"] = load("data/llm-windows.json")
    source = load("results/inference.json")
    obj["llmReport"] = {k: v for k, v in source["default"].items() if k != "envelope"}
    obj["llmFloor"] = float(Fraction(source["default_fixed"]["envelope"]["quantum_floor"]))
    obj["boundary"] = {k: v for k, v in load("results/boundary.json").items() if k != "cases"}
    held = load("results/heldout.json")
    obj["heldout"] = {k: v for k, v in held.items() if k != "cases"}
    return (
        "const Records="
        + json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        + ";\n"
    )


if __name__ == "__main__":
    Path("web/records.js").write_text(build())
