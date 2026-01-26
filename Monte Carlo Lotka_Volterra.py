from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Molecule, Therapeutic
from Display import Display, run_display_app
from Interaction import ChemicalRxn, Hill, HillGate, Injection, TherapyHill, mass_action
from Network import Gene_Reg_Net, TherapyNet
from Scale import Microcanon
from Model import SSA, SimpleODEGRN
from Simulation import MonteCarloSimulation, ODESimulation
import numpy as np

# Feed Forward
# Genes X,Y,Z
X = Molecule('X')
Y = Molecule('Y')

XX = ChemicalRxn([X], [X], rxn_const=10., stoic = [1, 2])
XY = ChemicalRxn([X, Y], [Y], rxn_const= .001, stoic = [1, 1, 2])
YY = ChemicalRxn([Y], [Y], rxn_const=4., stoic = [1, 0])

CME = Gene_Reg_Net([X, Y], [XX, XY, YY])

micro = Microcanon([CME])

model = SSA(micro)
model.build_ssa()

y0 = np.array([1000, 1000])
t_range = [0, 100]
sim = MonteCarloSimulation(model, y0, t_range)

run_display_app(sim)
