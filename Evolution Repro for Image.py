from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Therapeutic
from Interaction import Hill, HillGate, Injection, TherapyHill, mass_action
from Network import Gene_Reg_Net, Population, TherapyNet
from Operator import Clone, CullError, GradientImage, LogicFunction, Mutate, PairMatch, PairReproduce
from Scale import Microcanon
from Model import GeneticAlgorithm, SimpleODEGRN
from Simulation import EvoSimulation, ODESimulation

# doesn't optimize fitness as desired
cells = []
for i in range(20):
    cells.append(Genotype(5, 3, 4, 1, 2, 2, 2, 8))

pair = PairMatch()
rep = PairReproduce(0.5)
mut = Mutate(.01, 0.075, .075)
fit = GradientImage()
sel = CullError(20)
# fit.fit_geno(cell1, show=True)
pop = Population(cells, [pair, rep, mut, fit, sel])
ga = GeneticAlgorithm(pop)

t_range = linspace(0, 20, 20)
evo = EvoSimulation(ga, 0, t_range)
evo.run_sim()
print(evo.data['fit'][:][-1])

fit.fit_geno(evo.data['y'][-1][-1], show=True)

