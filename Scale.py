import math
from Interaction import Hill, HillGate, Signal, TherapyHill
import type_info
class Scale:
    def __init__(self, dt = 1, networks = None, system = 0, environment_net = None, therapeutics_net = None, id = None):
        self.dt = dt
        self.agents = []
        self.interactions = []
        self.networks = networks
        self.id = id
        self.volume = 0
        self.env_index = environment_net
        self.ther_index = therapeutics_net
        if environment_net is not None:
            self.environment_net = networks[environment_net]
        if therapeutics_net is not None:
            self.therapeutics_net = networks[therapeutics_net]

        for i in range(len(self.networks)):
            self.networks[i].set_id(i)
            if i == therapeutics_net:
                continue
            else:
                for agent in self.networks[i].agents:
                    self.agents.append(agent)
                    agent.scale_index = self.volume
                    self.volume += 1
                for interaction in self.networks[i].interactions:
                    if isinstance(interaction, Signal):
                        interaction.set_input(self.therapeutics_net.agents[interaction.signal_index])
                    self.interactions.append(interaction)
        if therapeutics_net is not None:
            for agent in self.networks[therapeutics_net].agents:
                self.agents.append(agent)
                agent.scale_index = self.volume
                self.volume += 1
        for inter in self.interactions:
            if isinstance(inter, TherapyHill):
                inter.set_output(self.agents[inter.output_index])
                self.agents[inter.output_index].add_incoming(inter)
        
        for i in range(len(self.networks)):
            self.networks[i].scale_index = i 
    
    def add_agent(self, agent):
        agent.scale_index = self.volume
        self.agents[self.volume] = agent
        self.volume += 1
    
    def add_interaction(self, inter):
        self.interactions.append(inter)
    
    def remove_interaction(self, interaction):
        for inter in self.interactions:
            if isinstance(inter, HillGate):
                inter.remove_interaction(interaction)
        if interaction in self.interactions:
            self.interactions.remove(interaction)
            interaction.remove_agents()

        for net in self.networks:
            net.remove_interaction(interaction)

        

        

        
    
    def remove_inters(self, interactions):
        for int in interactions:
            self.remove_interaction(int)
    
    def get_networks(self):
        return self.networks
    
    def get_network(self, index):
        if len(self.networks) > index:
            return self.networks[index]
    
    def get_agents(self):
        return self.agents
    
    def get_agent(self, i):
        return self.agents[i]
    
    def get_volume(self):
        return self.volume
    
    def get_interactions(self):
        return self.interactions
    
    def get_net_interactions(self):
        inters = []
        for net in self.networks:
            for inter in net.get_interactions():
                inters.append(inter)
        return inters


class Microcanon(Scale):
    def __init__(self, networks = None, dt = 1, system = 0, environment_net = None, therapeutics_net = None):
        super().__init__(dt, networks, system, environment_net, therapeutics_net)
        for agent in self.agents:
            if agent.get_in_degree() > 1:
                incoming = agent.get_incoming() 
                hills = [] 
                for inter in incoming:
                    if isinstance(inter, Hill):
                        hills.append(inter)
                if len(hills) > 1:
                    comp = HillGate(hills)
                    self.add_interaction(comp)
                    for inc in hills:
                        if inc in self.interactions:
                            self.interactions.remove(inc)

class Evolutionary(Scale):
    def __init__(self, nets, island_inters):
        super().__init__(networks = nets)
        self.island_inters = island_inters
        self.subpop_inters = nets[0].get_interactions()

class Tissue(Scale):
    def __init__(self, networks):
        super().__init__(networks)