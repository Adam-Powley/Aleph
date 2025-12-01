from numpy import linspace
from Agent import TF, Genotype, InjectionSite, Therapeutic
from Interaction import Hill, HillGate, Injection, TherapyHill, mass_action
from Network import Gene_Reg_Net, Population, TherapyNet
from Scale import Microcanon
from Model import GeneticAlgorithm, SimpleODEGRN
from Display import Display
from Simulation import EvoSimulation, ODESimulation

cell = Genotype(3, 1, 1, 1, 2, 2)
cell.initialize()
net = cell.express()

inj = Therapeutic()
inj2 = Therapeutic()
env = TherapyNet([inj, inj2])
scale = Microcanon([net, env], therapeutics_net=1)
dis = Display()

dis.show_scale(scale)
model = SimpleODEGRN(scale)
model.build_ode()
y0 = [0, 0, 0, 1, 1]
t_range = linspace(0, 100, 100)
sim = ODESimulation(model, y0, t_range)
sim.run_sim()
sim.plot_agent([0, 1, 2, 3, 4])

# mut = Mutate(.1)
# fit = LogicFunction()
# pop = Population([cell], [mut, fit])
# ga = GeneticAlgorithm(pop)
# evo = EvoSimulation(ga, )