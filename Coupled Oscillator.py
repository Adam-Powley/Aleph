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
XY = Hill(X, Y, bind_const= 10., n_coef=10, suf_nec_inh=0)
YZ = Hill(Y, Z, bind_const= 10., n_coef=10, suf_nec_inh=0)
ZX = Hill(Z, X, bind_const= 10., n_coef=10, suf_nec_inh=0)

X2 = TF('X2')
Y2 = TF('Y2')
Z2 = TF('Z2')
B = TF('B')
F = TF('F')

XY2 = Hill(X2, Y2, bind_const= 10., n_coef=3, suf_nec_inh=0)
YZ2 = Hill(Y2, Z2, bind_const= 10., n_coef=3, suf_nec_inh=0)
Z2B = Hill(Z2, B, bind_const= 10., n_coef=3, suf_nec_inh=0)



XX2 = Hill(X, B, bind_const= 10., n_coef=3, suf_nec_inh=0)
BF = Hill(B, F, bind_const= 10., n_coef=3, suf_nec_inh=0)
FX2 = Hill(F, X2, bind_const= 10., n_coef=3, suf_nec_inh=0)


cyc = Gene_Reg_Net([X, Y, Z, X2, Y2, Z2, B, F], [XY, YZ, ZX, XY2, YZ2, XX2, BF, FX2, Z2B])
therapy = TherapyNet([S],)

micro = Microcanon([therapy, cyc], therapeutics_net=0)

model = SimpleODEGRN(micro)
model.build_ode()

y0 = [0.,0.33,0.,0.,0.,0.,0., 0., 0]
t_range = linspace(0.0, 1000., 100000)
sim = ODESimulation(model, y0, t_range)

run_display_app(sim)
