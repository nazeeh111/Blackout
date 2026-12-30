"""Optional PyTorch training against the logged, incomplete measurement set."""

import torch

from blackout import CertificateLoss, Circuit, Lab
from blackout.datasets import ibm_parities


def main():
    lab = Lab(ibm_parities("fez"))
    decoder = Circuit(2).ry(1, "alignment").cx(0, 1).h(0)
    h = {"I": -0.25, "Z0": 0.25, "Z1": 0.25, "Z0 Z1": -0.25}
    objective = CertificateLoss(lab, decoder, h, [0.0])
    # The first coordinate is the gate. Remaining entries price the
    # evidence used to establish safety for the proposed gate update.
    parameters = torch.tensor(objective.pack(), requires_grad=True, dtype=torch.float64)
    loss = objective.torch()
    optimizer = torch.optim.Adam([parameters], lr=0.04)
    for _ in range(180):
        optimizer.zero_grad()
        value = loss(parameters)
        value.backward()
        optimizer.step()
    update = objective.update(parameters.detach().numpy())
    verdict = update.select(lab, anchors=objective.anchors)
    print("Selected proposed update", verdict.accepted)
    print("Lower improvement bound", verdict.comparison.lower)
    print(verdict.selected.qasm())


if __name__ == "__main__":
    main()
