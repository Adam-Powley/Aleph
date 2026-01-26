from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Molecule, Therapeutic
from Display import Display, run_display_app
from Interaction import ChemicalRxn, Hill, HillGate, Injection, TherapyHill, mass_action
from Network import Gene_Reg_Net, TherapyNet
from Scale import Microcanon
from Model import ChemicalKinetics, SimpleODEGRN
from Simulation import ODESimulation

# Feed Forward
# Genes X,Y,Z
X = Molecule('X')
E = Molecule('E')
EX = Molecule('EX')
Y = Molecule('Y')


XE = ChemicalRxn([X, E], [EX], rxn_const=1., stoic = [1, 1, 1])
EXX = ChemicalRxn([EX], [E, X], rxn_const= .1, stoic = [1, 1, 1])
EXY = ChemicalRxn([EX], [E, Y], rxn_const=1., stoic = [1, 1, 1])

CME = Gene_Reg_Net([X, E, EX, Y], [XE, EXX, EXY])
micro = Microcanon([CME])

model = ChemicalKinetics(micro)
model.build_ode()

y0 = [1.1,1.1, 0, 0]
t_range = linspace(0.0, 100, 10000)
sim = ODESimulation(model, y0, t_range)

run_display_app(sim)
