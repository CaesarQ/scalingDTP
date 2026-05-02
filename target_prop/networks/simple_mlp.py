from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from torch import nn

from target_prop.layers import Reshape

from .network import Network


class SimpleMLP(nn.Sequential, Network):
    @dataclass
    class HParams(Network.HParams):
        width: int = 256
        depth: int = 5
        bias: bool = True

    def __init__(self, in_channels: int, n_classes: int, hparams: SimpleMLP.HParams | None = None):
        hparams = hparams or self.HParams()
        layers: OrderedDict[str, nn.Module] = OrderedDict()
        activation = hparams.activation_class

        layers["fc_0"] = nn.Sequential(
            OrderedDict(
                reshape=Reshape(target_shape=(-1,)),
                linear=nn.LazyLinear(hparams.width, bias=hparams.bias),
                rho=activation(),
            )
        )
        for i in range(1, hparams.depth - 1):
            layers[f"fc_{i}"] = nn.Sequential(
                OrderedDict(
                    linear=nn.Linear(hparams.width, hparams.width, bias=hparams.bias),
                    rho=activation(),
                )
            )
        layers[f"fc_{hparams.depth - 1}"] = nn.Linear(hparams.width, n_classes, bias=hparams.bias)

        super().__init__(layers)
        self.hparams = hparams


simple_mlp = SimpleMLP
SimpleMlpHParams = SimpleMLP.HParams
