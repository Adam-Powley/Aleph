from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Therapeutic
from Display import Display, run_display_app
from Interaction import Hill, HillGate, Injection, Signal, TherapyHill, mass_action
from Network import Gene_Reg_Net, TherapyNet
from Scale import Microcanon
from Model import SimpleODEGRN
from Simulation import ODESimulation

# Feed Forward
# Genes X,Y,Z
S = Therapeutic('S')
X = TF('X')
Y = TF('Y')

SX = Signal(0, X, bind_const= 50., n_coef=3)
SY = Signal(0, Y, bind_const= 50., n_coef=3)

XX = Hill(X, X, bind_const= 50., n_coef=3, suf_nec_inh=0)

therapy = TherapyNet([S])
FFL = Gene_Reg_Net([X, Y], [SX, SY, XX])

micro = Microcanon([FFL, therapy], therapeutics_net=1)

model = SimpleODEGRN(micro)
model.build_ode()

y0 = [0,0, 1.]
t_range = linspace(0.0, 100., 100)
sim = ODESimulation(model, y0, t_range)

run_display_app(sim)
