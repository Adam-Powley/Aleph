from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Molecule, Therapeutic
from Display import Display, run_display_app
from Interaction import Hill, HillGate, Injection, TherapyHill, mass_action
from Network import Gene_Reg_Net, TherapyNet
from Scale import Microcanon
from Model import SimpleODEGRN
from Simulation import ODESimulation

# Feed Forward
# Genes X,Y,Z
X = Molecule('X')
Y = Molecule('ENZYME')
Z = Molecule('ENZYME-X')
W = Molecule('W')

XY = mass_action(X, Y, weight= -10.)
YX = mass_action(Y, X, weight= -10.)

XZ = mass_action(X, Z, weight=10)
YZ = mass_action(Y, Z, weight=10)
ZX = mass_action(Z, X, weight= 3.)
ZY = mass_action(Z, Y, weight = 3.)
ZZ = mass_action(Z, Z, weight = -11)
ZW = mass_action(Z, W, weight=5)



FFL = Gene_Reg_Net([X, Y, Z, W], [XZ, YZ, ZX, ZY, ZZ, ZW])

micro = Microcanon([FFL])

model = SimpleODEGRN(micro)
model.build_ode()

y0 = [0.,0.,0.,0]
t_range = linspace(0.0, 100., 100)
sim = ODESimulation(model, y0, t_range)

run_display_app(sim)
