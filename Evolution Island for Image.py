from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Therapeutic
from Interaction import Hill, HillGate, Injection, Migration, TherapyHill, mass_action
from Network import Gene_Reg_Net, Population, TherapyNet
from Operator import Clone, CullError, GradientImage, LogicFunction, Mutate, PairMatch, PairReproduce
from Scale import Evolutionary, Microcanon
from Model import GeneIslandsAlg, GeneticAlgorithm, SimpleODEGRN
from Simulation import EvoSimulation, ODESimulation


subpop_vol = 20
island_vol = 3

pair = PairMatch()
rep = PairReproduce(0.5)
mut = Mutate(.01, .01, .075)
fit = GradientImage()
sel = CullError(subpop_vol)

pop_islands = []

for i in range(island_vol):
    island = []
    for j in range(subpop_vol):
        island.append(Genotype(5, 3, 4, 1, 2, 2, 1, 8))
    pop_islands.append(Population(island, [pair, rep, mut, fit, sel]))

migration = []
for i in range(island_vol):
    migration.append(Migration(pop_islands[i], pop_islands[i-1], 1, 20))


scale = Evolutionary(pop_islands, migration)
ga = GeneIslandsAlg(scale)

t_range = linspace(0, 100, 100)
evo = EvoSimulation(ga, 0, t_range)
evo.run_sim()
print(evo.data['fit'][:][-1])

fit.fit_geno(evo.data['y'][-1][0], show=True)

