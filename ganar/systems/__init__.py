from .base import ImplicitSystem, finite_difference_jacobian
from .quartic_oracle import AnisotropicQuartic
from .ac_power_flow import IEEE118ACPowerFlow
from .kuramoto import Kuramoto64
from .nonlinear_heat import NonlinearHeatFEM
SYSTEMS={"quartic":AnisotropicQuartic,"ieee118_acpf":IEEE118ACPowerFlow,"kuramoto64":Kuramoto64,"nonlinear_heat_fem":NonlinearHeatFEM}
def make_system(name): return SYSTEMS[name]()
