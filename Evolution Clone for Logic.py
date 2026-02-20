from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Therapeutic
from Interaction import Hill, HillGate, Injection, TherapyHill, mass_action
from Network import Gene_Reg_Net, Population, TherapyNet
from Operator import Clone, Cull, LogicFunction, Mutate
from Scale import Microcanon
from Model import GeneticAlgorithm, SimpleODEGRN
from Simulation import EvoSimulation, ODESimulation

# doesn't optimize fitness as desired
cell1 = Genotype(7, 3, 4, 1, 2, 3, 11)
cell2 = Genotype(7, 3, 4, 1, 2, 3, 11)
cell3 = Genotype(7, 3, 4, 1, 2, 3, 11)
cell4 = Genotype(7, 3, 4, 1, 2, 3, 11)
cell5 = Genotype(7, 3, 4, 1, 2, 3, 11)
cell6 = Genotype(7, 3, 4, 1, 2, 3, 11)
cell7 = Genotype(7, 3, 4, 1, 2, 3, 11)
cell8 = Genotype(7, 3, 4, 1, 2, 3, 11)
cell9 = Genotype(7, 3, 4, 1, 2, 3, 11)
cell10 = Genotype(7, 3, 4, 1, 2, 3, 11)


rep = Clone(1)
mut = Mutate(.01, dup_rate = .01, del_rate=.075)
fit = LogicFunction()
sel = Cull(5)
# fit.fit_geno(cell1, show=True)
pop = Population([cell1, cell2, cell3, cell4, cell5, cell6, cell7, cell8, cell9, cell10], [rep, mut, fit, sel])
ga = GeneticAlgorithm(pop)

t_range = linspace(0, 200, 200)
evo = EvoSimulation(ga, 0, t_range)
evo.run_sim()
print(evo.data['fit'][:][-1])

fit.fit_geno(evo.data['y'][-1][0], show=True)

