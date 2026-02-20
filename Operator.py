import math
from random import randint, random, randrange, shuffle

import cv2
from matplotlib import pyplot as plt
import numpy as np
from Agent import Genotype, Therapeutic
from Display import run_display_app
from Entropy import series_entropy
import Interaction
from Model import SimpleODEGRN
from Network import TherapyNet
from Scale import Microcanon
import Simulation
import antropy as ant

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
    def __init__(self, rate, dup_rate, del_rate):
        super().__init__(2)
        self.rate = rate
        self.dup_rate = dup_rate
        self.del_rate = del_rate
    
    def transform(self, y):
        mems = y
        for i in range(1, len(mems)):
            mems[i] = mems[i].mutate_genome(self.rate, self.dup_rate, self.del_rate)
        return mems

class PairMatch(Operator):
    def __init__(self):
        super().__init__(3)

    def transform(self, agents):
        shuffle(agents)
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
    def __init__(self, rate, num = 1):
        super().__init__()
        self.rate = rate
        self.num = num

    
    def transform(self, agents):
        genos = agents
        new_genos = []
        for j in range(0, len(genos), 2):
            mama = genos[j]
            new_genos.append(mama)
            if j+1 == len(genos):
                break
            papa = genos[j+1]
            new_genos.append(papa)
            for time in range(self.num):
                child = Genotype(mama.gene_volume, mama.max_in, mama.max_out, mama.agent_types, mama.interaction_types, mama.signal_vol, mama.target_vol, mama.max_volume)
                new_strings = mama.get_strings()
                if random() < self.rate:
                    for i in range(mama.get_volume()):
                        if i < papa.get_volume():
                            if randint(0, 1) == 1:
                                new_strings[i] = papa.i_gene(i)
                child.initialize(gstrings=new_strings)
                new_genos.append(child)
        return new_genos

class CrowdReproduce(Reproduce):
    def __init__(self, rate):
        super().__init__()
        self.rate = rate
    
    def transform(self, agents):
        genos = agents
        new_genos = []
        for j in range(0, len(genos), 2):
            mama = genos[j]
            new_genos.append(mama)
            if j+1 == len(genos):
                break
            papa = genos[j+1]
            new_genos.append(papa)
            if random() < self.rate:
                for time in range(2):
                    child = Genotype(mama.gene_volume, mama.max_in, mama.max_out, mama.agent_types, mama.interaction_types, mama.signal_vol, mama.target_vol, mama.max_volume)
                    new_strings = mama.get_strings()
                    for i in range(mama.get_volume()):
                        if i < papa.get_volume():
                            if randint(0, 1) == 1:
                                new_strings[i] = papa.i_gene(i)
                    child.initialize(gstrings=new_strings)
                    new_genos.append(child)
            else:
                child = Genotype(mama.gene_volume, mama.max_in, mama.max_out, mama.agent_types, mama.interaction_types, mama.signal_vol, mama.target_vol, mama.max_volume)
                new_strings = mama.get_strings()
                child.initialize(gstrings=new_strings)
                new_genos.append(child)
                child = Genotype(papa.gene_volume, papa.max_in, papa.max_out, papa.agent_types, papa.interaction_types, papa.signal_vol, papa.target_vol, papa.max_volume)
                new_strings = papa.get_strings()
                child.initialize(gstrings=new_strings)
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

    def __init__(self, truth_table = example2):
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
        print(self.score)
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
        pheno = []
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
            self.fit_case(i, sim.data[0][-1, self.signal_vol])
            pheno.append(sim.data[0][-1, self.signal_vol])
        self.data['fit'].append(self.get_score())
        # try:
        self.data['pheno'].append(pheno)
    
    def transform(self, agents): # only works for 2 chil'en
        self.data['fit'] = []
        self.data['pheno'] = []
        for geno in agents:
            self.fit_geno(geno)
        output = []
        for i in range(len(agents)):
            output.append([agents[i], self.data['fit'][i], self.data['pheno'][i]])
        return output
    
class GradientImage(Fitness):
    xx, yy = np.mgrid[:6, :6]
    circle = (xx - 1) ** 2 + (yy - 1) ** 2
    box = ((xx < 2)).astype(np.int32) #& (yy < 2)).astype(np.int32)
    gradientx = -.1 * xx + 1
    gradienty = -.1 * yy + 1

    def __init__(self, gradx = gradientx, grady = gradienty, image = box, difference_penalty = 0.1, equilibrium_penalty = 0.001, kernel = 2):
        super().__init__()
        self.initialx = gradx
        self.initialy = grady
        self.image = image
        self.alpha = difference_penalty
        self.beta = equilibrium_penalty
        self.kernel = kernel
        self.target = cv2.blur(self.image, (self.kernel,self.kernel))
        self.final = np.zeros(self.image.shape)
        self.final_flux = np.zeros(self.image.shape)
        self.signal_vol = 2
        self.error = None
        self.target_entropy = ant.perm_entropy(self.target.flatten()) + series_entropy(self.target.flatten())

    def fit_case(self, final, final_flux, x, y):
        self.final[x,y] = final
        self.final_flux[x, y] = final_flux

    def get_score(self):
        blurred_final = cv2.blur(self.final, (self.kernel,self.kernel))
        error  = 0
        const = 1 / (self.image.shape[0] * self.image.shape[1])
        for i in range(self.target.shape[0]):
           for j in range(self.target.shape[1]):
                error += np.log(1. + max(0., abs(blurred_final[i][j] - self.target[i][j])) - self.alpha)
        error *= const
        error += max(0., np.max(self.final_flux) - self.beta)
        # error += abs(ant.perm_entropy(blurred_final.flatten()) - self.target_entropy) * 5
        # if (self.final == self.final[0]).all() or (self.final.T == self.final.T[0]).all():
        #     error = 10
        self.error = error
        return self.error
    
    def fit_geno(self, geno, show=False):
        net = geno.express()
        therapeutics = []
        for i in range(self.signal_vol):
            therapeutics.append(Therapeutic())

        therapy = TherapyNet(therapeutics)
        micro = Microcanon([net, therapy], therapeutics_net=1)
            
        model = SimpleODEGRN(micro)
        model.build_ode()

        target_gene = self.signal_vol
        pheno = []
        for i in range(len(self.initialx[:,0])):
            for j in range(len(self.initialy[0, :])):
                y0 = [0. for i in range(net.volume)]
                y0.append(self.initialx[i][j])
                y0.append(self.initialy[i][j])

                t_range = np.linspace(0.0, 50., 20)
                sim = Simulation.ODESimulation(model, y0, t_range)
                sim.run_sim()
                sim.data[0][:, target_gene]
                self.fit_case(sim.data[0][-1, target_gene], abs(sim.data[0][-1, target_gene] - sim.data[0][-2, target_gene]), i, j, )
                pheno.append(sim.data[0][-1, self.signal_vol])
        if show:
            plt.imshow(self.target)
            plt.show()
            plt.imshow(self.gradientx)
            plt.show()
            plt.imshow(self.gradienty)
            plt.show()
            plt.imshow(self.final)
            plt.show()
            plt.plot(sim.data[0][:, target_gene])
            plt.show()
        # if self.get_score() < 1.5:
        #     plt.imshow(self.final)
        #     plt.show()
            
            run_display_app(sim)
        self.data['fit'].append(self.get_score())
        # try:
        self.data['pheno'].append(pheno)
    
    def transform(self, agents): # only works for 2 chil'en
        self.data['fit'] = []
        self.data['pheno'] = []
        best = 1000
        for geno in agents:
            self.fit_geno(geno)
            if self.error < best:
                best = self.error
        output = []
        print(best)
        for i in range(len(agents)):
            output.append([agents[i], self.data['fit'][i], self.data['pheno'][i]])
        return output

class MaxEntropyFit(Fitness):
    xx, yy = np.mgrid[:6, :6]
    circle = (xx - 1) ** 2 + (yy - 1) ** 2
    gradientx = -.1 * xx + 1
    gradienty = -.1 * yy + 1

    def __init__(self, gradx = gradientx, grady = gradienty):
        super().__init__()
        self.initialx = gradx
        self.initialy = grady
        self.final = np.zeros(self.gradientx.shape)
        self.signal_vol = 2
        self.score = None

    def fit_case(self, final, x, y):
        self.final[x,y] = final

    def get_score(self):
        flat = self.final.flatten()
        entropy = ant.svd_entropy(flat)
        self.score = entropy
        return self.score
    
    def fit_geno(self, geno, show=False):
        self.score = 0.
        net = geno.express()
        therapeutics = []
        for i in range(self.signal_vol):
            therapeutics.append(Therapeutic())

        therapy = TherapyNet(therapeutics)
        micro = Microcanon([net, therapy], therapeutics_net=1)
            
        model = SimpleODEGRN(micro)
        model.build_ode()

        target_gene = self.signal_vol
        pheno = []
        for i in range(len(self.initialx[:,0])):
            for j in range(len(self.initialy[0, :])):
                y0 = [0. for i in range(net.volume)]
                y0.append(self.initialx[i][j])
                y0.append(self.initialy[i][j])

                t_range = np.linspace(0.0, 50., 20)
                sim = Simulation.ODESimulation(model, y0, t_range)
                sim.run_sim()
                sim.data[0][:, target_gene]
                self.fit_case(sim.data[0][-1, target_gene], abs(sim.data[0][-1, target_gene] - sim.data[0][-2, target_gene]), i, j, )
                pheno.append(sim.data[0][-1, self.signal_vol])
        if show:
            plt.imshow(self.final)
            plt.show()
            plt.plot(sim.data[0][:, target_gene])
            plt.show()
            
            # run_display_app(sim)
        self.data['fit'].append(self.get_score())
        # try:
        self.data['pheno'].append(pheno)
    
    def transform(self, agents): # only works for 2 chil'en
        self.data['fit'] = []
        self.data['pheno'] = []
        best = 0.
        for geno in agents:
            self.fit_geno(geno)
            if self.score > best:
                best = self.score
        output = []
        print(best)
        for i in range(len(agents)):
            output.append([agents[i], self.data['fit'][i], self.data['pheno'][i]])
        return output
    

class FrequencyFit(Fitness):
    def __init__(self, k, length, diff_penalty = .1, equil_penalty = .001):
        super().__init__()
        self.length = length
        self.alpha = diff_penalty
        self.beta = equil_penalty
        self.target = np.zeros(self.length)
        self.initials = np.zeros(self.length)
        for i in range(length):
            self.target[i] = 1 + .5 * math.sin(i * math.pi /(self.length-1))
            self.initials[i] = 1. - i / self.length
        self.final = np.zeros(self.length)
        self.final_flux = np.zeros(self.length)
        self.signal_vol = 1
        self.score = None

    def fit_case(self, final, flux, x):
        self.final[x] = final
        self.final_flux[x] = flux

    def get_score(self):
        error  = 0
        const = 1 / self.length
        for i in range(self.length):
            error += (max(0., abs(self.final[i] - self.target[i])) - self.alpha) ** 2
        error *= const
        error += max(0., np.max(self.final_flux) - self.beta)
        self.error = error
        return self.error
    
    def fit_geno(self, geno, show=False):
        net = geno.express()
        therapeutics = []
        for i in range(self.signal_vol):
            therapeutics.append(Therapeutic())

        therapy = TherapyNet(therapeutics)
        micro = Microcanon([net, therapy], therapeutics_net=1)
            
        model = SimpleODEGRN(micro)
        model.build_ode()

        target_gene = self.signal_vol
        pheno = []
        for i in range(self.length):
            y0 = [0. for i in range(net.volume)]
            y0.append(self.initials[i])

            t_range = np.linspace(0.0, 50., 20)
            sim = Simulation.ODESimulation(model, y0, t_range)
            sim.run_sim()
            sim.data[0][:, target_gene]
            self.fit_case(sim.data[0][-1, target_gene], abs(sim.data[0][-1, target_gene] - sim.data[0][-2, target_gene]), i)
            pheno.append(sim.data[0][-1, self.signal_vol])
        if show:
            plt.plot(self.target)
            plt.show()
            plt.plot(self.final)
            plt.show()
            plt.plot(sim.data[0][:, target_gene])
            plt.show()
            
            # run_display_app(sim)
        self.data['fit'].append(self.get_score())
        # try:
        self.data['pheno'].append(pheno)
    
    def transform(self, agents):
        self.data['fit'] = []
        self.data['pheno'] = []
        best = 10.
        for geno in agents:
            self.fit_geno(geno)
            if self.error < best:
                best = self.error
        output = []
        print(best)
        for i in range(len(agents)):
            output.append([agents[i], self.data['fit'][i], self.data['pheno'][i]])
        return output


class Select(Operator):
    def __init__(self, data_types = []):
        super().__init__(data_types = [], type=6)

class CullError(Select):
    def __init__(self, target_pop):
        super().__init__()
        self.target_pop = target_pop

    def transform(self, agents_fit):
        agents_fit.sort(key=lambda x: x[1])
        out = []
        for i in range(self.target_pop):
            out.append(agents_fit[i][0])
        return out

class CullScore(Select):
    def __init__(self, target_pop):
        super().__init__()
        self.target_pop = target_pop

    def transform(self, agents_fit):
        agents_fit.sort(key=lambda x: x[1], reverse = True)
        out = []
        for i in range(self.target_pop):
            out.append(agents_fit[i][0])
        return out

class CrowdScore(Select):
    def __init__(self):
        super().__init__()

    def transform(self, agents_fit):
        output = []
        for i in range(0, len(agents_fit), 4):
            if i + 2 > len(agents_fit):
                output.append(agents_fit[i])
                continue
            mama = i
            papa = i + 1
            child1 = i + 2
            child2 = i + 3
            mama_1_sim = math.dist(agents_fit[mama][2], agents_fit[child1][2])
            mama_2_sim = math.dist(agents_fit[mama][2], agents_fit[child2][2])
            papa_1_sim = math.dist(agents_fit[papa][2], agents_fit[child1][2])
            papa_2_sim = math.dist(agents_fit[papa][2], agents_fit[child2][2])

            if mama_1_sim + papa_2_sim < mama_2_sim + papa_1_sim:
                if agents_fit[mama][1] > agents_fit[child1][1]:
                    output.append(agents_fit[mama][0])
                else:
                    output.append(agents_fit[child1][0])
                if agents_fit[papa][1] > agents_fit[child2][1]:
                    output.append(agents_fit[papa][0])
                else:
                    output.append(agents_fit[child2][0])
            else:
                if agents_fit[mama][1] > agents_fit[child2][1]:
                    output.append(agents_fit[mama][0])
                else:
                    output.append(agents_fit[child2][0])
                if agents_fit[papa][1] > agents_fit[child1][1]:
                    output.append(agents_fit[papa][0])
                else:
                    output.append(agents_fit[child1][0])
        return output

class CrowdError(Select):
    def __init__(self):
        super().__init__()

    def transform(self, agents_fit):
        output = []
        for i in range(0, len(agents_fit), 4):
            if i + 2 > len(agents_fit):
                output.append(agents_fit[i])
                continue
            mama = i
            papa = i + 1
            child1 = i + 2
            child2 = i + 3
            mama_1_sim = math.dist(agents_fit[mama][2], agents_fit[child1][2])
            mama_2_sim = math.dist(agents_fit[mama][2], agents_fit[child2][2])
            papa_1_sim = math.dist(agents_fit[papa][2], agents_fit[child1][2])
            papa_2_sim = math.dist(agents_fit[papa][2], agents_fit[child2][2])

            if mama_1_sim + papa_2_sim > mama_2_sim + papa_1_sim:
                if agents_fit[mama][1] < agents_fit[child1][1]:
                    output.append(agents_fit[mama][0])
                else:
                    output.append(agents_fit[child1][0])
                if agents_fit[papa][1] < agents_fit[child2][1]:
                    output.append(agents_fit[papa][0])
                else:
                    output.append(agents_fit[child2][0])
            else:
                if agents_fit[mama][1] < agents_fit[child2][1]:
                    output.append(agents_fit[mama][0])
                else:
                    output.append(agents_fit[child2][0])
                if agents_fit[papa][1] < agents_fit[child1][1]:
                    output.append(agents_fit[papa][0])
                else:
                    output.append(agents_fit[child1][0])
        return output

        





       





