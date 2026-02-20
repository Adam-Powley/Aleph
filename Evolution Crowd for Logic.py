from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Therapeutic
from Interaction import Hill, HillGate, Injection, TherapyHill, mass_action
from Network import Gene_Reg_Net, Population, TherapyNet
from Operator import Clone, Crowd, CrowdReproduce, Cull, LogicFunction, Mutate, PairMatch, PairReproduce
from Scale import Microcanon
from Model import GeneticAlgorithm, SimpleODEGRN
from Simulation import EvoSimulation, ODESimulation

# doesn't optimize fitness as desired
cell1 = Genotype(4, 3, 4, 1, 2, 3, 1, 7, 101)
cell2 = Genotype(4, 3, 4, 1, 2, 3, 1, 7, 100)
cell3 = Genotype(4, 3, 4, 1, 2, 3, 1, 7, 99)
cell4 = Genotype(4, 3, 4, 1, 2, 3, 1, 7, 98)
cell5 = Genotype(4, 3, 4, 1, 2, 3, 1, 7, 97)

pair = PairMatch()
rep = CrowdReproduce(1)
mut = Mutate(.01, .01, .075)
fit = LogicFunction()
sel = Crowd()
# fit.fit_geno(cell1, show=True)
pop = Population([cell1, cell2, cell3, cell4], [pair, rep, mut, fit, sel])
ga = GeneticAlgorithm(pop)

t_range = linspace(0, 200, 200)
evo = EvoSimulation(ga, 0, t_range)
evo.run_sim()
print(evo.data['fit'][:][-1])

fit.fit_geno(evo.data['y'][-1][0], show=True)

