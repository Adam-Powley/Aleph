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
X = TF('X')
Y = TF('Y')

XX = Hill(X, X, bind_const= 50., n_coef=3, suf_nec_inh=2)
YY = Hill(Y, Y, bind_const= 50., n_coef=3, suf_nec_inh=2)
XY = Hill(X, Y, bind_const= 50., n_coef=3, suf_nec_inh=0)
YX = Hill(Y, X, bind_const= 50., n_coef=3, suf_nec_inh=0)


FFL = Gene_Reg_Net([X, Y], [XX, YY, XY, YX])

micro = Microcanon([FFL])

model = SimpleODEGRN(micro)
model.build_ode()

y0 = [.4,.5]
t_range = linspace(0.0, 100., 100)
sim = ODESimulation(model, y0, t_range)

run_display_app(sim)
