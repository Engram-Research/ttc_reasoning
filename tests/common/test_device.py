import torch

from ttc_reasoning.common.device import get_device


def test_device_runs_matmul():
  d = get_device()
  x = torch.ones(4, 4, device=d)
  assert (x @ x).sum().item() == 64
