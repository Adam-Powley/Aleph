from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Therapeutic
from Interaction import Hill, HillGate, Injection, Migration, TherapyHill, mass_action
from Network import Gene_Reg_Net, Population, TherapyNet
from Operator import Clone, Cull, LogicFunction, Mutate, PairMatch, PairReproduce
from Scale import Evolutionary, Microcanon
from Model import GeneIslandsAlg, GeneticAlgorithm, SimpleODEGRN
from Simulation import EvoSimulation, ODESimulation


pair = PairMatch()
rep = PairReproduce(1)
mut = Mutate(.03)
fit = LogicFunction()
sel = Cull(20)

subpop_vol = 20
island_vol = 4
pop_islands = []

for i in range(island_vol):
    island = []
    for j in range(subpop_vol):
        island.append(Genotype(5, 2, 2, 1, 2, 3))
    pop_islands.append(Population(island, [pair, rep, mut, fit, sel]))

migration = []
for i in range(island_vol):
    migration.append(Migration(pop_islands[i], pop_islands[i-1], 1, 10))


scale = Evolutionary(pop_islands, migration)
ga = GeneIslandsAlg(scale)

t_range = linspace(0, 200, 100)
evo = EvoSimulation(ga, 0, t_range)
evo.run_sim()
print(evo.data['fit'][:][-1])

fit.fit_geno(evo.data['y'][-1][0], show=True)

