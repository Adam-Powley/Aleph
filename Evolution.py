from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Therapeutic
from Interaction import Hill, HillGate, Injection, TherapyHill, mass_action
from Network import Gene_Reg_Net, Population, TherapyNet
from Operator import Clone, Cull, LogicFunction, Mutate
from Scale import Microcanon
from Model import GeneticAlgorithm, SimpleODEGRN
from Simulation import EvoSimulation, ODESimulation

# doesn't optimize fitness as desired
cell1 = Genotype(4, 3, 4, 1, 2, 2, 101)

rep = Clone(1)
mut = Mutate(.2)
fit = LogicFunction()
sel = Cull(5)
# fit.fit_geno(cell1, show=True)
pop = Population([cell1], [rep, mut, fit, sel])
ga = GeneticAlgorithm(pop)

t_range = linspace(0, 100, 10)
evo = EvoSimulation(ga, 0, t_range)
evo.run_sim()
print(evo.data['fit'][:][-1])

fit.fit_geno(evo.data['y'][-1][0], show=True)

