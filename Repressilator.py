from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Therapeutic
from Display import Display, run_display_app
from Interaction import Hill, HillGate, Injection, TherapyHill, mass_action
from Network import Gene_Reg_Net, TherapyNet
from Scale import Microcanon
from Model import SimpleODEGRN
from Simulation import ODESimulation

# Feed Forward
# Genes X,Y,Z
S = Therapeutic('S')
X = TF('X')
Y = TF('Y')
Z = TF('Z')

SX = TherapyHill(S, 0, bind_const= 10., n_coef=3)
XY = Hill(X, Y, bind_const= 10., n_coef=3, suf_nec_inh=0)
YZ = Hill(Y, Z, bind_const= 10., n_coef=3, suf_nec_inh=0)
ZX = Hill(Z, X, bind_const= 10., n_coef=3, suf_nec_inh=0)

FFL = Gene_Reg_Net([X, Y, Z], [XY, YZ, ZX])
therapy = TherapyNet([S],)

micro = Microcanon([therapy, FFL], therapeutics_net=0)

model = SimpleODEGRN(micro)
model.build_ode()

y0 = [0.,0.,.5,0.]
t_range = linspace(0.0, 100., 100)
sim = ODESimulation(model, y0, t_range)

run_display_app(sim)
