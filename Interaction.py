from math import exp
from random import randint

import numpy

class Interaction():
    def __init__(self, agents = None, directed = True, int_type = 0):
        self.agents = agents
        self.order = len(agents)
        self.directed = directed
        self.inputs = []
        self.outputs = []
        self.input = 0
        self.output = 1
        self.int_type = int_type
        if not self.directed:
            self.inputs = agents
            self.outputs = agents
        if self.order == 2:
            self.input = 0
            self.output = 1
            self.inputs = [0]
            self.outputs = [1]

    def set_agents(self, agents):
        self.agents = agents
        self.order = len(agents)

    def calculate(self):
        raise NotImplementedError("impemented in sublcass")
    
    def replace_agent(self, agent, replacement):
        for i in range(self.order):
            if self.agents[i] == agent:
                self.agents[i] = replacement

    def set_io(self, input = 0, output = 1):
        self.input = input
        self.output = output
        self.inputs = [0]
        self.outputs = [1]


    def add_in(self, input):
        self.inputs.append(input)
        
    def add_out(self, output):
        if output not in self.outputs:
            self.outputs.append(output)
        if len(self.outputs) == 1:
            self.output = output
        else:
            self.output = None

    def add_agent(self, agent):
        if agent not in self.agents:
            self.agents.append(agent)
            self.order = len(self.agents)
    
    def get_output(self):
        return self.agents[self.output]
    
    def get_input(self):
        return self.agents[self.input]
    
    def get_outputs(self):
        return [self.agents[i] for i in self.outputs]
    
    def get_inputs(self):
        return [self.agents[i] for i in self.inputs]
    
    def get_order(self):
        return self.order
    
    def remove_input(self, agent):
        self.agents[self.input] = None
    
    def remove_output(self, agent):
        self.agents[self.output] = None
    
    def remove_agents(self):
        if self.order > 0:
            self.agents[self.output].remove_interaction(self)
            self.agents[self.input].remove_interaction(self)
            self.order = 0


class DirectedEdge(Interaction):
    def __init__(self, input, output, weight = 1, int_type = 0):
        super().__init__([input, output], directed = True, int_type = int_type)
        self.weight = weight
    
    def set_input(self, new_agent):
        # Remove from old inpu
        if self.inputs:
            self.agents[self.input].remove_interaction(self)
        # Set new input
        self.agents[self.input] = new_agent
        if new_agent:
            new_agent.add_outgoing(self)


    def set_output(self, new_agent):
        # Remove from old output
        if self.agents[self.output] is not None:
            self.agents[self.output].remove_interaction(self)

        # Set new output
        self.agents[self.output] = new_agent
        if new_agent:
            new_agent.add_incoming(self)

class ChemicalRxn(Interaction):
    def __init__(self, inputs, outputs, rxn_const, stoic):
        agents = []
        for i in inputs + outputs:
            if i not in agents:
                agents.append(i)
        ins = []
        outs = []
        prods = []
        for input in inputs:
            ins.append(agents.index(input))
            outs.append(agents.index(input))
        for output in outputs:
            index = agents.index(output)
            prods.append(index)
            if index not in outs:
                outs.append(index)

        super().__init__(agents, directed = False, int_type = 5)
        self.inputs = ins
        self.outputs = outs
        self.rxn_rate = rxn_const
        self.stoic = stoic
        self.default_param_range = {'rate': [i/100 for i in range(10000)],
                                    'stoiciometry': []}
        self.products = prods
    
    def propensity(self, ligands):
        term = 1
        for i in range(len(self.inputs)):
            for j in range(self.stoic[i]):
                term *= (ligands[i] - j ) / (j + 1)

        rate = self.rxn_rate * term
        return rate
    
    def calculate_stoch(self, ligands):
        output = numpy.zeros(self.order)
        for i in range(len(self.inputs)):
            output[self.inputs[i]] -= self.stoic[i]
        for i in range(len(self.products)):
            output[self.products[i]] += self.stoic[i + len(self.inputs)]
        return output
    
    def calculate(self, ligands):
        output = numpy.zeros(self.order)
        rate = self.propensity(ligands)
        for i in range(len(self.inputs)):
            output[self.inputs[i]] -= self.stoic[i] * rate
        for i in range(len(self.products)):
            output[self.products[i]] += self.stoic[i + len(self.inputs)] * rate
        return output

    def get_params(self):
        return {'rate': self.rxn_rate,
                'stoiciometry': self.stoic}
    
    def get_default_range(self):
        return self.default_param_range
    
    def set_params(self, params):
        self.rxn_rate = params['rate']
        self.stoic = params['stoiciometry']
class Hill(DirectedEdge):
    def __init__(self, input, output, bind_const = 100, n_coef = 1, suf_nec_inh = 0, params = {}):
        super().__init__(input, output, weight = bind_const, int_type = 2)
        self.n_coef = n_coef
        self.bind_const = bind_const
        self.suf_nec_inh = suf_nec_inh
        self.sufficient = self.suf_nec_inh == 2
        self.necessary = self.suf_nec_inh == 1
        self.inhibitory = self.suf_nec_inh == 0
        self.default_param_range = {'n_coef': [i for i in range(1, 11)],
                                    'bind_const': [i for i in range(1, 101, 1)],
                                    'suf_nec_inh': [0, 1, 2]}
        if params:
            self.set_params(params)
    
    def get_default_range(self):
        return self.default_param_range
    
    def set_params(self, params):
        self.n_coef = params['n_coef']
        self.bind_const = params['bind_const']
        self.sufficient = params['suf_nec_inh'] == 2
        self.necessary = params['suf_nec_inh'] == 1
        self.inhibitory = params['suf_nec_inh'] == 0
        self.suf_nec_inh = params['suf_nec_inh']
        
    def calculate(self, ligand):
        basal = 1.
        term = (ligand * self.bind_const) ** self.n_coef
        if self.inhibitory:
            frac = 1 / (1 + term)
            return self.get_output().max_rate * frac
            
        else:
            if ligand > 0.0001:
                basal = 0.
            frac = (term)/ (1 + term)
            return self.get_output().max_rate * frac
            
    
    def get_params(self):
        return {'n_coef': self.n_coef,
                'bind_const': self.bind_const,
                'suf_nec_inh': self.suf_nec_inh
                }
    def get_bind_const(self):
        return self.bind_const

    def get_hill_type(self):
        if self.sufficient:
            return 'sufficient'
        if self.necessary:
            return 'necessary'
        if self.inhibitory:
            return 'inhibitory'
        

class TherapyHill(Hill):
    def __init__(self, input, output_index, bind_const = 100, n_coef = 1):
        super().__init__(input, None, bind_const = 100, n_coef = 1, suf_nec_inh = 2)
        self.output_index = output_index

class Signal(Hill):
    def __init__(self, signal_index, output, bind_const = 100, n_coef = 1):
        super().__init__(None, output, bind_const = 100, n_coef = 1, suf_nec_inh = 2)
        self.signal_index = signal_index
    
    def set_input(self, input):
        if self.order == 1:
            self.agents = [input, self.agents[0]]
        if self.order == 2:
            self.agents[0] = input
            self.agents[0]


class HillGate(Interaction):
    def __init__(self, interactions = []):
        self.set_up(interactions)
    
    def set_up(self, interactions):
        super().__init__([], directed = True, int_type = 3)
        self.interactions = interactions
        self.sufficient = []
        self.necessary = []
        self.inhibitors = []
        for int in self.interactions: # oraganize so calculate indexing works
            if int.sufficient:
                self.sufficient.append(int)
            if int.necessary:
                self.necessary.append(int)
            if int.inhibitory:
                self.inhibitors.append(int)
        self.interactions = self.sufficient + self.necessary + self.inhibitors

        for int in self.interactions:
            input = int.get_input()
            output = int.get_output()
            self.add_agent(input)
            self.add_agent(output)
            self.add_in(input)
            self.add_out(output)

    def add_in(self, agent):
        for i in range(self.order):
            if agent == self.agents[i]:
                super().add_in(i)
    
    def add_out(self, agent):
        for i in range(self.order):
            if agent == self.agents[i]:
                super().add_out(i)

    def calculate(self, ligands):
        if len(self.interactions) == 1:
            return self.interactions[0].calculate(ligands[0])
        denominator = 1
        suf_mult = 1
        suf_add = 0

        nec_term = 1
        
        for i in range(len(self.interactions)):
            if self.interactions[i].sufficient:
                term = self.interactions[i].bind_const * ligands[i] ** self.interactions[i].n_coef
                suf_mult *= term
                suf_add += term
                denominator *= 1 + term
            elif self.interactions[i].necessary:
                term = self.interactions[i].bind_const * ligands[i] ** self.interactions[i].n_coef
                nec_term *= term
                denominator *= 1 + term
            elif self.interactions[i].inhibitory:
                term = self.interactions[i].bind_const * ligands[i] ** self.interactions[i].n_coef
                denominator *= 1 + term
        suf_term = suf_mult + suf_add
            
        odes = []
        for output in self.get_outputs():
            numerator = suf_term * nec_term
            frac = numerator / denominator
            ode = output.max_rate * frac
            odes.append(ode)
        return odes
    
    def remove_in(self, removing):
        for i in range(self.order):
            if self.agents[i] is removing:
                self.inputs.remove(i)
    
    def remove_interaction(self, interaction):
        if interaction in self.interactions:
            self.interactions.remove(interaction)
            self.set_up(self.interactions)
    
    def get_params(self):
        all = [interaction.get_params() for interaction in self.interactions]
        out = {}
        for i in range(len(self.interactions)):
            params = self.interactions[i].get_params()
            for par in params:
                out[par + str(i)] = params[par]
        return out
    
    def get_interactions(self):
        return self.interactions
    
    def get_clone_params(self):
        clone_necessary = []
        clone_sufficient = []
        clone_inhibitors = []
        for int in self.necessary:
            clone_necessary.append(int.clone())
        for int in self.sufficient:
            clone_sufficient.append(int.clone())
        for int in self.inhibitors:
            clone_inhibitors.append(int.clone())    
        return {'sufficient': clone_sufficient,
                'necessary': clone_necessary,
                'inhibitors': clone_inhibitors}
    
    def replace_agent(self, agent, replacement):
        super().replace_agent(agent, replacement)
        for int in self.necessary:
            int.replace_agent(agent, replacement)
        for int in self.sufficient:
            int.replace_agent(agent, replacement)
        for int in self.inhibitors:
            int.replace_agent(agent, replacement)

class mass_action(DirectedEdge):
    def __init__(self, input, output, weight):
        super().__init__(input, output, weight, 1)
        self.default_param_range = {'weight': [i-10 for i in range(21)]}
    
    def calculate(self, ligand):
        return self.weight * ligand
    
    def get_params(self):
        return {'weight': self.weight}
    
    def get_default_range(self):
        return self.default_param_range
    
    def set_params(self, params):
        self.weight = params['weight']
    
    
class Injection(DirectedEdge):
    def __init__(self, input, output, weight, t_start, t_stop):
        super().__init__(input = input, output = output, weight = weight, int_type = 4)
        self.t_start = t_start
        self.t_stop = t_stop

    def calculate(self, ligand, t):
        if self.t_start < t < self.t_stop:
            return (self.weight - ligand) * 8
        else:
            return (-ligand) * 8

class Migration(DirectedEdge):
    def __init__(self, island1, island2, rate, frequency):
        super().__init__(island1, island2)
        self.rate = rate
        self.frequency = frequency
    
    def calculate(self, sub1, sub2, t):
        pop1 = sub1
        pop2 = sub2
        if t % self.frequency == 0:
            for i in range(self.rate):
                rand = len(pop1) - 1
                pop2.append(pop1.pop(rand))
        return pop1, pop2





        
