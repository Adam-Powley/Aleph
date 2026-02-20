import math
import random
import numpy as np

from Agent import Therapeutic
from Network import TherapyNet
from Scale import Microcanon
from Simulation import ODESimulation
class Model:
    def __init__(self, scales):
        self.scales = scales
    
    def integrate(self):
            raise NotImplementedError("impemented in sublcass")

class SimpleODEGRN(Model):
    def __init__(self, scale):
          super().__init__([scale])
          self.system = scale
          self.ode = None

    def build_ode(self):
        def func(y, t):
            out = np.zeros(self.system.volume)
            for interaction in self.system.get_interactions():
                inputs = [ins.scale_index for ins in interaction.get_inputs()]
                outputs = [outs.scale_index for outs in interaction.get_outputs()]
                out[outputs] += interaction.calculate(y[inputs])
                

            for i in range(self.system.volume):
                 if self.system.agents[i].decays:
                    out[i] -= self.system.agents[i].decay_rate * y[i]
            return out
                     
        self.ode = func
    
    
    def add_agent(self, agent, scale_id):
         self.scales[scale_id].add_agent(agent)

class ChemicalKinetics(Model):
    def __init__(self, scale):
          super().__init__([scale])
          self.system = scale
          self.ode = None

    def build_ode(self):
        def func(y, t):
            out = np.zeros(self.system.volume)
            for interaction in self.system.get_interactions():
                inputs = [ins.scale_index for ins in interaction.get_inputs()]
                outputs = [outs.scale_index for outs in interaction.get_outputs()]
                if np.any(y[inputs] <= 0):
                     continue
                out[outputs] += interaction.calculate(y[inputs])
            return out
                     
        self.ode = func
    
    
    def add_agent(self, agent, scale_id):
         self.scales[scale_id].add_agent(agent)

class SSA(Model):
    def __init__(self, scale):
          super().__init__([scale])
          self.system = scale
          self.ssa = None
    
    def aamu(self, y):
        amu = []
        a = 0
        for interaction in self.system.get_interactions():
            inputs = [ins.scale_index for ins in interaction.get_inputs()]
            ai = interaction.propensity(y[inputs])
            amu.append(ai)
            a += ai
        return a, amu

    def build_ssa(self):
        def ssa(y, t, aamu):
            a, amu = aamu
            if a == 0:
                return (y, t + 1, aamu)
            r1 = random.uniform(0, 1)
            r2 = random.uniform(0, 1)
            tau = (1 / a) * math.log(1 / r1)

            sum = amu[0]
            i = 0
            while sum < a * r2:
                i += 1
                sum += amu[i]
            mu = i
                 
            out = np.zeros(self.system.volume)
            interaction = self.system.interactions[mu]
            inputs = [ins.scale_index for ins in interaction.get_inputs()]
            outputs = [outs.scale_index for outs in interaction.get_outputs()]
            out[outputs] = self.system.interactions[mu].calculate_stoch(y[inputs])
            return (y + out, t + tau, self.aamu(y + out))
        
        self.ssa = ssa

class GeneticAlgorithm(Model):
    def __init__(self, pop):
          super().__init__([pop])
          self.system = pop
    
    def evolve(self, y, t):
        for operator in self.system.get_interactions():
            y = operator.transform(y)
        return y

class GeneIslandsAlg(Model):
    def __init__(self, evo_scale):
          super().__init__([evo_scale.networks])
          self.system = evo_scale
          self.island_structure = [[i, i + evo_scale.networks[i].volume] for i in range(len(evo_scale.networks))]
    
    def evolve(self, yin, tin):
        y = yin
        t = tin
        for i, j in self.island_structure:
            for operator in self.system.subpop_inters:
                y[i:j] = operator.transform(y[i:j])
        for interaction in self.system.island_inters:
            input_range = self.island_structure[interaction.get_input().scale_index]
            output_range = self.island_structure[interaction.get_output().scale_index]
            pop1 = y[input_range[0]: input_range[1]]
            pop2 = y[output_range[0]: output_range[1]]
            y[input_range[0]: input_range[1]], y[output_range[0]: output_range[1]] = interaction.calculate(pop1, pop2, t)
        return y
