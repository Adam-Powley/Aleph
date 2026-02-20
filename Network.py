from string import printable
import numpy as np

from Interaction import HillGate, Signal, TherapyHill
import type_info

class Network:
    def __init__(self, agents, interactions = []):
        self.agents = agents
        self.interactions = interactions
        self.volume = len(self.agents)
        if interactions:
            self.interaction_volume = len(self.interactions)
        self.scale_index = None

    def get_volume(self):
        return self.volume
    
    def add_agent(self, agent):
        agent.net_id = self.net_id
        agent.net_index = self.volume
        self.agents.append(agent)
        self.volume += 1
        self.scale.add_agent(agent)
        
        for i in range(len(agent.interactions)):
            self.add_interaction(agent.interactions[i])
    
    def add_interaction(self, interaction):
        self.interactions.append(interaction)
        self.interaction_volume += 1
    
    def add_interactions(self, interactions):
        for interaction in interactions:
            self.add_interaction(interaction)
    
    def get_agents(self):
        return self.agents

    def get_agent(self, i):
        return self.agents[i]

    def get_interaction_volume(self):
        return self.interaction_volume
    
    def get_interactions(self):
        return self.interactions
    
    def clone_agent(self, net_index):
        original = self.agent[net_index]
        clone = original.clone()
        for interaction in original.interactions:
            int_clone = interaction.clone().replace(original, clone)
            self.add_interaction(int_clone)
        self.add_agent(clone)
    
    def remove_interaction(self, interaction):
        if interaction in self.interactions:
            self.interactions.remove(interaction)
            interaction.remove_agents()
            

    def remove_interactions(self, interactions):
        for int in interactions:
            self.remove_interaction(int)
    
    def remove_agent(self, net_index):
        interactions = self.agents[net_index].get_interactions()
        self.remove_interactions(interactions)
        self.agents.pop(net_index)
    
    def set_id(self, id):
        for agent in self.agents:
            agent.set_net_id(id)


class Gene_Reg_Net(Network):
    def __init__(self, agents = [], interactions = []):
        super().__init__(agents, interactions)
        for i in range(self.volume):
            self.agents[i].net_index = i
            if self.agents[i].get_name() == 'unnamed':
                self.agents[i].set_name(printable[i])
        for int in interactions:
            if not isinstance(int, Signal):
                for input in int.get_inputs():
                    input.add_outgoing(int)
            if not isinstance(int, TherapyHill):
                for output in int.get_outputs():
                    output.add_incoming(int)

    def agent_build(self):
        adjacency_mat = np.zeros([self.volume, self.volume])
        for i in range(self.volume):
            for interaction in self.agents[i].get_outgoing():
                if interaction.get_order() == 2:
                    adjacency_mat[i,interaction.get_output().net_index] = interaction.weight
                else:
                    for int in interaction.interactions:
                        adjacency_mat[i,int.get_output().net_index] = int.weight
        self.adjacency_mat = adjacency_mat

class ChemicalNet(Network):
    def __init__(self, agents = [], interactions = []):
        super().__init__(agents, interactions)
        for i in range(self.volume):
            self.agents[i].net_index = i
            if self.agents[i].get_name() == 'unnamed':
                self.agents[i].set_name(type_info.default_names['generic'][i])

    def agent_build(self):
        adjacency_mat = np.zeros([self.volume, self.volume])
        for i in range(self.volume):
            for interaction in self.agents[i].get_outgoing():
                if interaction.get_order() == 2:
                    adjacency_mat[i,interaction.get_output().net_index] = interaction.weight
                else:
                    for int in interaction.interactions:
                        adjacency_mat[i,int.get_output().net_index] = int.weight
        self.adjacency_mat = adjacency_mat
        

class TherapyNet(Network):
    def __init__(self, agents = None, interactions = []):
        super().__init__(agents, interactions)
        for i in range(self.volume):
            self.agents[i].net_index = i
            self.agents[i].set_name(type_info.default_names['therapy'][i])

class Population(Network):
    def __init__(self, members = [], operators = []):
        super().__init__(members, operators)


class TissueGrid(Network):
    def __init__(self, cells = None, grid_dimensions = None, diffusion_constant = .1):
        self.grid_dimensions = grid_dimensions
        if len(cells) != grid_dimensions[0] * grid_dimensions[1]:
            raise ValueError("quantity of cells must mach area of grid")
        
        gradient_x = [1. - .1* i for i in range(grid_dimensions[0])]
        gradient_x = [1. - .1* j for j in range(grid_dimensions[1])]
                
        super().__init__(cells, None)

