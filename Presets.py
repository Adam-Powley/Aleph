
from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Therapeutic
from Display import Display
from Interaction import Hill, HillGate, Injection, TherapyHill, mass_action
from Network import Gene_Reg_Net
from Scale import Microcanon
from Model import SimpleODEGRN
from Simulation import ODESimulation

# Feed Forward
# Genes X,Y,Z
S = Therapeutic('S')
X = TF('X')
Y = TF('Y')
Z = TF('Z')

SX = TherapyHill(S, 0, bind_const= 50., n_coef=3)
XY = Hill(X, Y, bind_const= 50., n_coef=3)
YZ = Hill(Y, Z, bind_const= 50., n_coef=3, suf_nec_inh=1)
XZ = Hill(X, Z, bind_const= 50., n_coef=3, suf_nec_inh=1)

FFL = Gene_Reg_Net([X, Y, Z], [SX, XY, YZ, XZ])
therapy = Gene_Reg_Net([S])

micro = Microcanon([therapy, FFL], therapeutics_net=0)
