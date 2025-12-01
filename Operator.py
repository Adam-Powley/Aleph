import math
from random import randint, random, randrange

import numpy as np
from Agent import Therapeutic
from Display import run_display_app
import Interaction
from Model import SimpleODEGRN
from Network import TherapyNet
from Scale import Microcanon
import Simulation

class Operator:
    def __init__(self, type = 0, data_types = []):
        self.type = type
        self.data_types = data_types

    def transform(y, params = []):
        print("Implement transformation")

class Selection(Operator):
    def __init__(self, fit_const):
        super().__init__(1)
        self.fit_const = fit_const
    
    def transform(self, agents):
        selected = []
        for agent in agents:
            rand = randrange(0., 1., .1)
            prob = agent.fitness * self.fit_const
            if rand < prob:
                selected.append(agent)
        return selected

class Mutate(Operator):
    def __init__(self, rate):
        super().__init__(2)
        self.rate = rate
    
    def transform(self, y):
        mems = y
        for i in range(len(mems)):
            mems[i] = mems[i].mutate_genome(self.rate)
        return mems

class PairMatch(Operator):
    def __init__(self):
        super().__init__(3)

    def transform(self, agents):
        random.shuffle(agents)
        return agents

class Reproduce(Operator):
    def __init__(self):
        super().__init__(4)

class Clone(Reproduce):
    def __init__(self, rate):
        super().__init__()
        self.rate = rate

    def transform(self, agents):
        for r in range(self.rate):
            for a in range(len(agents)):
                agents.append(agents[a].copy())
        return(agents)

class PairReproduce(Reproduce):
    def __init__(self, rate):
        self.rate = rate
    
    def transform(self, agents, rate = 2):
        from Agent import Genotype
        genos = agents
        new_genos = []
        for j in range(0, len(genos), 2):
            mama = genos[j]
            papa = genos[j+1]
            new_genos.append(mama)
            new_genos.append(papa)
            for time in rate:
                new_strings = mama.get_strings()
                for i in range(mama.get_volume()):
                    if randint(0, 1) == 1:
                        new_strings[i] = papa.i_gene(i)
                child = Genotype(gene_strings = new_strings)
                new_genos.append(child)
        return new_genos

class Fitness(Operator):
    def __init__(self, repro_rate = 0):
        super().__init__(5, data_types = ['fit', 'pheno'])
        self.score = 0
        self.initials = [0.]
        self.repro_rate = repro_rate
        self.data = {'fit': [], 'pheno': []}

class InOutPair(Fitness):
    def __init__(self, y0, target, t_range):
        super().__init__()
        self.y0 = y0
        self.target = target
        self.t_range = t_range
    
    def set_test(self, y0, target, t_range):
        self.y0 = y0
        self.target = target
        self.t_range = t_range
    
    def fit(self, actual):
        if self.target == actual:
            return 1.
        else:
            return 0

class LogicFunction(Fitness):
    example2 = [[1.,1.,1., 1.], # (P->Q) /\ (Q->R)
               [1.,1.,0., 0.],
               [1.,0.,1., 0.],
               [1.,0.,0., 0.],
               [0.,1.,1., 1.],
               [0.,1.,0., 0.],
               [0.,0.,1., 1.],
               [0.,0.,0., 1.]]
    example = [[1., 1., 1.],
               [1., 0., 0.],
               [0., 1., 1.],
               [0., 0., 0.]]

    def __init__(self, truth_table = example):
        super().__init__()
        self.truth_table = truth_table
        self.test_volume = len(self.truth_table)
        self.initials = [ins[:-1] for ins in self.truth_table]
        self.targets = [ins[-1] for ins in self.truth_table]
        self.scores = [0. for i in range(self.test_volume)]
        self.signal_vol = len(self.truth_table[0]) - 1
        

    def fit_case(self, case_num, final):
        if (self.targets[case_num] > 0) != (final > 0.):
            self.scores[case_num] = 0.
        else:
            self.scores[case_num] = 1.

    def get_score(self):
        self.score = sum(self.scores) / self.test_volume
        return self.score
    
    def fit_geno(self, geno, show=False):
        self.scores = [0. for i in range(self.test_volume)]
        net = geno.express()
        therapeutics = []
        for i in range(self.signal_vol):
            therapeutics.append(Therapeutic())

        therapy = TherapyNet(therapeutics)
        micro = Microcanon([net, therapy], therapeutics_net=1)
            
        model = SimpleODEGRN(micro)
        model.build_ode()

        for i in range(self.test_volume):
            y0 = [0. for i in range(net.volume)]
            for j in self.initials[i]:
                y0.append(j)
            t_range = np.linspace(0.0, 100., 20)
            sim = Simulation.ODESimulation(model, y0, t_range)
            if show:
                run_display_app(sim)
            sim.run_sim()
            if show and i == 0:
                sim.plot_agent([0, 1, 2, 3])
            self.fit_case(i, sim.data[0][-1, 0])
        self.data['fit'].append(self.get_score())
        # try:
        self.data['pheno'].append(sim.data[0][-1, :])
        # except:
        #     self.data['pheno'].append(y0)
        #     print('hello')
    # def family_keep(self, mama, papa, children):
    #     remove = []
    #     for child in children:
    #         if self.data['fit'][mama] < self.data['fit'][child] and self.data['fit'][papa] < self.data['fit'][child]:
    #                         similar0 = math.distance(self.data['pheno'][mama], self.data['pheno'][child])
    #                         similar1 = math.distance(self.data['pheno'][papa], self.data['pheno'][child])
    #                         if similar0 > similar1:
    #                             remove.append(mama)
    #                         else:
    #                             remove.append(papa)
    #         else:
    #             remove.append(child)
    #     keep = [i for i in [mama] + [papa] + children if i not in remove]
    #     return keep
    
    def transform(self, agents): # only works for 2 chil'en
        self.data['fit'] = []
        self.data['pheno'] = []
        keep = []
        for geno in agents:
            self.fit_geno(geno)
        # if self.repro_rate > 0:
        #     for i in range(len(agents), 2 + self.repro_rate):
        #         mama = agents[i]
        #         papa = agents[i+1]
        #         children = [agents[i+j+2] for j in range(self.repro_rate)]
        #         keep += self.family_keep(mama, papa, children)
        #     new_y = [agents[k] for k in keep]
            # self.data['fit'] = [self.data['fit'][k] for k in keep]
            # self.data['pheno'] = [self.data['pheno'][k] for k in keep]
        output = [e for _, e in sorted(zip(self.data['fit'], agents), key=lambda pair: pair[0])]
        return output


class Select(Operator):
    def __init__(self):
        super().__init__(type=6)

class Cull(Select):
    def __init__(self, target_pop):
        super().__init__()
        self.target_pop = target_pop

    def transform(self, agents):
        return agents[len(agents) - self.target_pop:]

        

        





