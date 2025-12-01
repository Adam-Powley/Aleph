import math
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
                # if interaction.int_type == 4:
                #     out[interaction.get_output().scale_index] += interaction.calculate(y[interaction.get_output().scale_index], t)
                if interaction.int_type == 2 or interaction.int_type == 5:
                    change = interaction.calculate(y[interaction.get_input().scale_index]) # + interaction.get_output().decay_rate * y[interaction.get_output().scale_index]
                    out[interaction.get_output().scale_index] += change
                    
                if interaction.int_type == 3:
                    inputs = []
                    for input in interaction.get_inputs():
                        inputs.append(input.scale_index)
                    y_in = y[inputs]
                    out[interaction.get_output().scale_index] += interaction.calculate(y_in)
                if interaction.int_type == 1:
                     out[interaction.get_output().scale_index] += interaction.calculate(y[interaction.get_input().scale_index])
            for i in range(self.system.volume):
                 if self.system.agents[i].decays:
                    out[i] -= self.system.agents[i].decay_rate * y[i]
            return out
                     
        self.ode = func
    
    def add_agent(self, agent, scale_id):
         self.scales[scale_id].add_agent(agent)

class GeneticAlgorithm(Model):
    def __init__(self, pop):
          super().__init__([pop])
          self.system = pop
    
    def evolve(self, y, t):
        for operator in self.system.get_interactions():
            y = operator.transform(y)
        return y






                        
             