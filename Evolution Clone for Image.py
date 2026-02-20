from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Therapeutic
from Interaction import Hill, HillGate, Injection, TherapyHill, mass_action
from Network import Gene_Reg_Net, Population, TherapyNet
from Operator import Clone, CullError, GradientImage, LogicFunction, Mutate
from Scale import Microcanon
from Model import GeneticAlgorithm, SimpleODEGRN
from Simulation import EvoSimulation, ODESimulation

# doesn't optimize fitness as desired
cells = []
for i in range(20):
    cells.append(Genotype(5, 3, 4, 1, 2, 2, 1, 8))



rep = Clone(1)
mut = Mutate(.1, .01, .01)
fit = GradientImage(kernel=1, difference_penalty=0, equilibrium_penalty=0)
sel = CullError(20)
# fit.fit_geno(cell1, show=True)
pop = Population(cells, [rep, mut, fit, sel])
ga = GeneticAlgorithm(pop)

t_range = linspace(1, 20, 20)
evo = EvoSimulation(ga, 0, t_range)
evo.run_sim()
print(evo.data['fit'][:][-1])

fit.fit_geno(evo.data['y'][-1][0], show=True)

