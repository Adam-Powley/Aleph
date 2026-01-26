from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Molecule, Therapeutic
from Display import Display, run_display_app
from Interaction import ChemicalRxn, Hill, HillGate, Injection, TherapyHill, mass_action
from Network import ChemicalNet, Gene_Reg_Net, TherapyNet
from Scale import Microcanon
from Model import SSA, ChemicalKinetics, SimpleODEGRN
from Simulation import MonteCarloSimulation, MonteCarloSimulationProb, ODESimulation
import numpy as np

# Feed Forward
# Genes X1, X2, X3
GeneX = Molecule('GeneX')
ActiveGeneX = Molecule('ActiveGeneX')
X = Molecule('X')

GeneY = Molecule('GeneY')
ActiveGeneY = Molecule('ActiveGeneY')
Y = Molecule('Y')

GeneZ = Molecule('GeneZ')
ActiveGeneZ = Molecule('ActiveGeneZ')
Z = Molecule('Z')

InactiveGeneX = Molecule('InactiveGeneX')
InactiveGeneY = Molecule('InactiveGeneY')
InactiveGeneZ = Molecule('InactiveGeneZ')

LeakyX = ChemicalRxn([GeneX], [ActiveGeneX], rxn_const=.1, stoic = [1, 1])
LeakyY = ChemicalRxn([GeneY], [ActiveGeneY], rxn_const=.1, stoic = [1, 1])
LeakyZ = ChemicalRxn([GeneZ], [ActiveGeneZ], rxn_const=.1, stoic = [1, 1])

XOn = ChemicalRxn([GeneX, X], [ActiveGeneX], rxn_const=1., stoic = [1, 1, 1])
XOff = ChemicalRxn([ActiveGeneX], [GeneX, X], rxn_const=.1, stoic = [1, 1, 1])
YOn = ChemicalRxn([GeneY, Y], [ActiveGeneY], rxn_const=1., stoic = [1, 1, 1])
YOff = ChemicalRxn([ActiveGeneY], [GeneY, Y], rxn_const=.1, stoic = [1, 1, 1])
ZOn = ChemicalRxn([GeneZ, Z], [ActiveGeneZ], rxn_const=1., stoic = [1, 1, 1])
ZOff = ChemicalRxn([ActiveGeneZ], [GeneZ, Z], rxn_const=.1, stoic = [1, 1, 1])

Xprod = ChemicalRxn([ActiveGeneX], [ActiveGeneX, X], rxn_const=1., stoic = [1, 1, 1])
Yprod = ChemicalRxn([ActiveGeneY], [ActiveGeneY, Y], rxn_const=1., stoic = [1, 1, 1])
Zprod = ChemicalRxn([ActiveGeneZ], [ActiveGeneZ, Z], rxn_const=1., stoic = [1, 1, 1])

Xrep = ChemicalRxn([ActiveGeneX, Z], [InactiveGeneX], rxn_const=.1, stoic = [1, 1, 1])
XrepOff = ChemicalRxn([InactiveGeneX], [GeneX, Z], rxn_const=.5, stoic = [1, 1, 1])

Yrep = ChemicalRxn([ActiveGeneY, X], [InactiveGeneY], rxn_const=.1, stoic = [1, 1, 1])
YrepOff = ChemicalRxn([InactiveGeneY], [GeneY, X], rxn_const=.5, stoic = [1, 1, 1])

Zrep = ChemicalRxn([ActiveGeneZ, Y], [InactiveGeneZ], rxn_const=.1, stoic = [1, 1, 1])
ZrepOff = ChemicalRxn([InactiveGeneZ], [GeneZ, Y], rxn_const=.5, stoic = [1, 1, 1])

Xtrans = ChemicalNet([GeneX, ActiveGeneX, X, InactiveGeneX],
                     [XOn, XOff, Xprod, Xrep, XrepOff, LeakyX])

Ytrans = ChemicalNet([GeneY, ActiveGeneY, Y, InactiveGeneY],
                     [YOn, YOff, Yprod, Yrep, YrepOff, LeakyY])

Ztrans = ChemicalNet([GeneZ, ActiveGeneZ, Z, InactiveGeneZ],
                     [ZOn, ZOff, Zprod, Zrep, ZrepOff, LeakyZ])

micro = Microcanon([Xtrans, Ytrans, Ztrans])

model = ChemicalKinetics(micro)
model.build_ode()

y0 = np.array([5, 0, 20, 0, 5, 0, 0, 0, 5, 0, 0, 0])
t_range = linspace(0.0, 100, 10000)
sim = ODESimulation(model, y0, t_range)

run_display_app(sim)
