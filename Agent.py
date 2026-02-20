import math

import numpy as np
from random import random, randint
from Interaction import Hill, Signal
# from Network import Gene_Reg_Net
import type_info


class Agent():
    def __init__(self, name='unnamed', scale_id = None, net_id = None, scale_index = None, net_index = None, decays = True, agent_type = 0):
        self.name = name
        self.net_id = net_id
        self.scale_id = scale_id
        self.scale_index = scale_index
        self.net_index = net_index
        self.incoming = []
        self.outgoing = []
        self.decays = decays
    
    def add_incoming(self, int):
        self.incoming.append(int)
    
    def decays(self):
        return self.decays

    def add_outgoing(self, int):
        self.outgoing.append(int)
    
    def set_incoming(self, inc):
        self.incoming = inc
    
    def set_outgoing(self, out):
        self.outgoing = out
    
    def get_incoming(self):
        return self.incoming
    
    def get_outgoing(self):
        return self.outgoing
    
    def get_in_degree(self):
        return len(self.incoming)
    
    def get_name(self):
        return self.name
    
    def encode(self):
        raise NotImplementedError("impemented in sublcass")
    
    def get_params(self):
        raise NotImplementedError("impemented in sublcass")
    
    def clone(self):
        raise NotImplementedError("impemented in sublcass")
    
    def set_params(self):
        raise NotImplementedError("impemented in sublcass")
    
    def set_net_id(self, id):
        self.net_id = id
    
    def set_name(self, name):
        self.name = name

    def add_incoming(self, interaction):
        if interaction not in self.incoming:
            self.incoming.append(interaction)

    def remove_interaction(self, inter):
        if inter in self.incoming:
            self.incoming.remove(inter)
            return
        
        if inter in self.outgoing:
            self.outgoing.remove(inter)
            return

    def add_outgoing(self, interaction):
        if interaction not in self.outgoing:
            self.outgoing.append(interaction)

class Molecule(Agent):
    def __init__(self, name = 'unnamed', interactions = [], scale_id = None, net_id = None, scale_index = None, net_index = None):
        super().__init__(name, scale_id, net_id, scale_index, net_index, False, 2)
        self.default_param_range = {None}
    
    def get_params(self):
        return {}

class TF(Agent):
    def __init__(self, name = "unnamed", interactions = [], scale_id = None, net_id = None, scale_index = None, net_index = None, max_rate = 0.1, decay_rate = .2, params = {}):
        super().__init__(name, scale_id, net_id, scale_index, net_index, True, 0)
        if params:
            self.max_rate = params['max_rate']
            self.decay_rate = params['decay_rate']
        else:
            self.max_rate = max_rate
            self.decay_rate = decay_rate
        self.default_param_range = {'max_rate': [i/100. for i in range(1, 11)],
                                    'decay_rate': [i/10. for i in range(1, 2)],}
    
    def get_range(self):
        return self.default_param_range

    def get_clone_params(self):
        return {
            'name': self.name,
            'scale_id': self.scale_id,
            'net_id': self.net_id,
            'max_rate': self.max_rate,
            'decay_rate': self.decay_rate
        }
    
    def set_params(self, params: dict):
        self.max_rate = params['max_rate']
        self.decay_rate = params['decay_rate']

    
    def get_params(self):
        return {'max_rate': self.max_rate,
            'decay_rate': self.decay_rate,}
    
    def get_default_range(self):
        return self.default_param_range
    

class Therapeutic(Agent):
    def __init__(self, name = "unnamed", scale_id = None, net_id = None, scale_index = None):
        super().__init__(scale_id = None, net_id = None, scale_index = None, net_index = None, decays = False)

    def get_params(self):
        return {'None': 'yet'}
class InjectionSite(Agent):
    def __init__(self, name = "unnamed", scale_id = None, net_id = None, scale_index = None):
        super().__init__(scale_id = None, net_id = None, scale_index = None, net_index = None, decays= False)

class Gstring:
    def __init__(self, gene_structure, max_out):
        self.gene_structure = gene_structure
        self.string = np.zeros(self.gene_structure['size'], dtype=bool)
        self.max_out = max_out

    def add_regulatory_target(self, target):
        for region in self.gene_structure['reg_region']:
            reg = self.gene_structure['reg_region'][region]
            if self.is_empty(reg):
                self.write(reg, target)
                return
        return

    def add_active_site(self, enzyme, params):
        for i in range(self.max_out):
            region = self.gene_structure['act_region']['act_{}_terminal'.format(i)]
            if self.is_empty(region):
                self.write(region, enzyme)
                for param in params:
                    self.write(self.gene_structure['act_region']['act_{}_{}'.format(i, param)], params[param])
                return
        return
    
    def add_params(self, params):
        for param in params:
            self.write(self.gene_structure['gene_params'][param], params[param])
    
    def get_terminals(self):
        terminals = []
        for param in self.gene_structure['reg_region']:
            terminals.append(self.read(self.gene_structure['reg_region'][param]))
        return terminals
    
    def get_params(self):
        params = {}
        for param in self.gene_structure['gene_params']:
            params[param] = self.read(self.gene_structure['gene_params'][param])
        return params
    
    def get_active_sites(self):
        active_sites = []
        for i in range(self.max_out):
            site = {}
            region = self.gene_structure['act_region']['act_{}_terminal'.format(i)]
            if not self.is_empty(region):
                for param in self.gene_structure['act_region']:
                    if str(i) in param:
                        site["_".join(param.split('_')[2:])] = self.read(self.gene_structure['act_region'][param])
                active_sites.append(site)
        return active_sites

    def get_string(self):
        return self.string
    
    def set_string(self, string=np.zeros(2, dtype=bool)):
        self.string = string
    
    def is_empty(self, region):
        return not np.any(self.string[region[0]:region[1]])
    
    def write(self, region, target):
        for i in range(region[1] - region[0]):
            self.string[region[0] + i] = (target[i] == '1')

    def read(self, region):
        return self.string[region[0]:region[1]]
    
    def mutate(self, mutations):
        for param in mutations['act_region']:
            self.write(self.gene_structure['act_region'][param], mutations['act_region'][param])
        for param in mutations['gene_params']:
            self.write(self.gene_structure['gene_params'][param], mutations['gene_params'][param])


class Genotype(Agent):
    def from_net_construct(self, network = None, gene_volume = 10, max_in = 3, max_out = 3, agent_types = 1, interaction_types = 1, signal_vol = 3, gene_strings = []):
        self.network = network
        self.gene_volume = gene_volume
        self.max_in = max_in
        self.max_out = max_out
        self.agent_types = agent_types
        self.interaction_types = interaction_types
        self.signal_vol = signal_vol
        self.string = None
        self.gene_strings = gene_strings
        self.terminal_volume = 1
        self.max_terminal = gene_volume * max_in
        self.fitness = 0
        self.agent_space = self.network.agents[0].get_default_range()
        self.interaction_space = self.network.interactions[0].get_default_range()
        self.agent_param_vol = len(self.agent_space)
        self.int_param_vol = len(self.interaction_space)
        self.terminal_to_agents = [[] for i in range(self.max_terminal)]
        self.agent_space_sizes = self.agent_space.copy()
        self.interaction_space_sizes = self.interaction_space.copy()

        for param in self.agent_space_sizes:
            self.agent_space_sizes[param] = math.ceil(math.log2(len(self.agent_space_sizes[param])))
        
        for param in self.interaction_space_sizes:
            self.interaction_space_sizes[param] = math.ceil(math.log2(len(self.interaction_space_sizes[param])))
        
        self.terminal_size = math.ceil(math.log2(self.max_terminal))

        self.gene_structure = {}
        gene_size = 0
        regulatory_region = {}
        active_sites = {}
        gene_params = {}
        for i in range(max_in):
            regulatory_region['reg_{}'.format(i)] = [gene_size, gene_size + self.terminal_size]
            gene_size += self.terminal_size
        self.gene_structure['reg_region'] = regulatory_region
        for i in range(max_out):
            active_sites['act_{}_terminal'.format(i)] = [gene_size, gene_size + self.terminal_size]
            gene_size += self.terminal_size
            for param in self.interaction_space_sizes:
                active_sites['act_{}_{}'.format(i, param)] = [gene_size, gene_size + self.interaction_space_sizes[param]]
                gene_size += self.interaction_space_sizes[param]
        self.gene_structure['act_region'] = active_sites
        for param in self.agent_space_sizes:
            gene_params[param] = [gene_size, gene_size + self.agent_space_sizes[param]]
            gene_size += self.agent_space_sizes[param]
        self.gene_structure['gene_params'] = gene_params
        self.gene_structure['size'] = gene_size

        self.int_to_bit = self.interaction_space.copy()
        for param in self.interaction_space:
            param_code = {}
            for i in range(len(self.interaction_space[param])):
                param_code[self.interaction_space[param][i]] = f"{i:0{self.interaction_space_sizes[param]}b}"
            self.int_to_bit[param] = param_code
        
        self.agent_to_bit = self.agent_space.copy()
        for param in self.agent_space:
            param_code = {}
            for i in range(len(self.agent_space[param])):
                param_code[self.agent_space[param][i]] = f"{i:0{self.agent_space_sizes[param]}b}"
            self.agent_to_bit[param] = param_code

        
        for i in range(self.gene_volume):
            gene = Gstring(self.gene_structure, self.max_out)
            self.gene_strings.append(gene)
        
        
        self.encode_agents()

    # generator for random initialization
    def __init__(self, gene_volume=0, max_in=0, max_out=0, agent_types = 1, interaction_types = 2, signal_vol = 3, target_vol = 1, max_volume = 10, seed = None, network=None):
        if network:
            self.from_net_construct(network, max_in=max_in, max_out=max_out, agent_types=agent_types, interaction_types=interaction_types, signal_vol=signal_vol)
        else:
            self.gene_volume = gene_volume
            self.max_volume = max_volume
            self.max_in = max_in
            self.max_out = max_out
            self.agent_types = agent_types
            self.interaction_types = interaction_types
            self.signal_vol = signal_vol
            self.signal_genes = range(0,self.signal_vol)
            self.target_vol = target_vol
            self.target_genes = range(self.signal_vol, self.signal_vol + self.target_vol)
            self.fitness = 0
            self.agent_space = type_info.agent_ranges[agent_types]
            self.interaction_space = type_info.interaction_ranges[interaction_types]
            self.agent_param_vol = len(self.agent_space)
            self.max_terminal = self.next_power_of_2(max_volume * max_in)
            self.terminal_volume = 0
            self.int_param_vol = len(self.interaction_space)
            self.terminal_to_agents = [[] for i in range(self.max_terminal)]
            self.agent_space_sizes = self.agent_space.copy()
            self.interaction_space_sizes = self.interaction_space.copy()
            self.gene_strings = []
            self.seed = seed
            for param in self.agent_space_sizes:
                self.agent_space_sizes[param] = math.ceil(math.log2(len(self.agent_space_sizes[param])))
            
            for param in self.interaction_space_sizes:
                self.interaction_space_sizes[param] = math.ceil(math.log2(len(self.interaction_space_sizes[param])))
            
            self.terminal_size = math.ceil(math.log2(self.max_terminal))

            self.gene_structure = {}
            gene_size = 0
            regulatory_region = {}
            active_sites = {}
            gene_params = {}
            for i in range(max_in):
                regulatory_region['reg_{}'.format(i)] = [gene_size, gene_size + self.terminal_size]
                gene_size += self.terminal_size
            self.gene_structure['reg_region'] = regulatory_region
            for i in range(max_out):
                active_sites['act_{}_terminal'.format(i)] = [gene_size, gene_size + self.terminal_size]
                gene_size += self.terminal_size
                for param in self.interaction_space_sizes:
                    active_sites['act_{}_{}'.format(i, param)] = [gene_size, gene_size + self.interaction_space_sizes[param]]
                    gene_size += self.interaction_space_sizes[param]
            self.gene_structure['act_region'] = active_sites
            for param in self.agent_space_sizes:
                gene_params[param] = [gene_size, gene_size + self.agent_space_sizes[param]]
                gene_size += self.agent_space_sizes[param]
            self.gene_structure['gene_params'] = gene_params
            self.gene_structure['size'] = gene_size

            self.int_to_bit = self.interaction_space.copy()
            for param in self.interaction_space:
                param_code = {}
                for i in range(len(self.interaction_space[param])):
                    param_code[self.interaction_space[param][i]] = f"{i:0{self.interaction_space_sizes[param]}b}"
                self.int_to_bit[param] = param_code
            
            self.agent_to_bit = self.agent_space.copy()
            for param in self.agent_space:
                param_code = {}
                for i in range(len(self.agent_space[param])):
                    param_code[self.agent_space[param][i]] = f"{i:0{self.agent_space_sizes[param]}b}"
                self.agent_to_bit[param] = param_code
            
            for i in range(self.gene_volume):
                gene = Gstring(self.gene_structure, self.max_out)
                self.gene_strings.append(gene)

            if self.seed:
                self.initialize(self.seed)


    def initialize(self, seed=None, gstrings=None):
        if gstrings:
            for i in range(self.gene_volume):
                self.gene_strings[i].set_string(np.copy(gstrings[i].get_string()))
        else:
            if seed is not None:
                np.random.seed(seed)
            for i in range(self.gene_volume):
                self.gene_strings[i].set_string(np.random.choice([True, False], self.gene_structure['size']))
        
    def encode_agents(self):
        for interaction in self.network.interactions:
            if interaction.order == 2:
                enc_term = f"{self.terminal_volume:0{self.terminal_size}b}"
                self.terminal_to_agents[self.terminal_volume].append(interaction.get_output().net_index)
                self.gene_strings[interaction.get_output().net_index].add_regulatory_target(enc_term)
                self.gene_strings[interaction.get_input().net_index].add_active_site(enc_term, self.int_encode(interaction.get_params()))
                self.terminal_volume += 1
            else:
                for int in interaction.interactions:
                    enc_term = f"{self.terminal_volume:0{self.terminal_size}b}"
                    input = int.get_input().net_index
                    output = int.get_output().net_index
                    self.terminal_to_agents[self.terminal_volume].append(output)
                    self.gene_strings[output].add_regulatory_target(enc_term)
                    self.gene_strings[input].add_active_site(enc_term, self.int_encode(int.get_params()))
                    self.terminal_volume += 1
        for i in range(self.network.volume):
            self.gene_strings[i].add_params(self.agent_encode(self.network.agents[i].get_params()))

    
    def get_string(self):
        string = np.concat([gene.get_string() for gene in self.gene_strings])
        self.string = string
        return self.string
    
    def int_encode(self, int_params):
        encoded_params = {}
        for param in int_params:
            encoded_params[param] = self.int_to_bit[param][int_params[param]]
        return encoded_params
    
    def agent_encode(self, agent_params):
        encoded_params = {}
        for param in agent_params:
            encoded_params[param] = self.agent_to_bit[param][agent_params[param]]

        return encoded_params
    
    def terminal_decode(self, encoded_terminals):
        terminals = []
        for term in encoded_terminals:
            terminals.append(self.bin_to_int(term))
        return terminals
    
    def agent_decode(self, encoded_params):
        params = self.agent_space.copy()
        for param in encoded_params:
            try:
                params[param] = params[param][self.bin_to_int(encoded_params[param])]
            except IndexError:
                params[param] = params[param][1]
        return params
    
    def int_decode(self, encoded_sites):
        decoded_sites = []
        for site in encoded_sites:
            output = self.bin_to_int(site['terminal'])
            params = self.interaction_space.copy()
            for param in site:
                if param != 'terminal':
                    try:
                        params[param] = params[param][self.bin_to_int(site[param])]
                    except IndexError:
                        params[param] = params[param][1]
            decoded_sites.append([output, params])
        return decoded_sites
            
    def express(self):
        from Network import Gene_Reg_Net
        agents = []
        interactions = []
        int_params = []
        self.terminal_volume = 0
        self.terminal_to_agents = [[] for i in range(self.max_terminal)]
        for i in range(self.gene_volume):
            decoded_sites = []
            terminals = self.terminal_decode(self.gene_strings[i].get_terminals())
            for terminal in terminals:
                if i not in self.terminal_to_agents[terminal]:
                    self.terminal_to_agents[terminal].append(i)
                    self.terminal_volume += 1
            new_agent = TF(params = self.agent_decode(self.gene_strings[i].get_params()))
            agents.append(new_agent)
            decoded_sites = self.int_decode(self.gene_strings[i].get_active_sites())
            for interaction_params in decoded_sites:
                int_params.append([i, interaction_params[0], interaction_params[1]])
            
        for params in int_params:
            outputs = self.terminal_to_agents[params[1]]
            for output in outputs:
                hill = Hill(agents[params[0]], agents[output])
                hill.set_params(params[2])
                interactions.append(hill)
        
        for i in range(self.signal_vol):
            sig = Signal(i, agents[i])
            interactions.append(sig)
        network = Gene_Reg_Net(agents, interactions)
        return network
    
    def bin_to_int(self, bin):
        binary_string = "".join(str(int(x)) for x in bin)
        if binary_string:
            integer_value = int(binary_string, 2)
            return integer_value
        else:
            return 0
    
    def mutate_gene(self, index, mutation_rate):
        mutations = {}
        act_region = {}
        for param in self.gene_structure['act_region']:
            if random() < mutation_rate:
                if 'terminal' in param:
                    act_region[param] = self.random_terminal()
                else:
                    act_region[param] = self.random_int_param("_".join(param.split('_')[2:]))
        mutations['act_region'] = act_region
        gene_params = {}
        for param in self.gene_structure['gene_params']:
            if random() < mutation_rate:
                gene_params[param] = self.random_agent_param(param)
        mutations['gene_params'] = gene_params
        self.gene_strings[index].mutate(mutations)
    
    def duplicate_gene(self, index, rate):
        if self.gene_volume == self.max_volume:
            return
        if random() < rate:
            self.gene_volume += 1
            new_gene = Gstring(self.gene_structure, self.max_out)
            new_gene.set_string(np.copy(self.gene_strings[index].get_string()))
            self.gene_strings.append(new_gene)
    
    def delete_gene(self, index, rate):
        if index >= self.gene_volume:
            return
        if random() < rate:
            self.gene_volume -= 1
            del self.gene_strings[index]

    
    def mutate_genome(self, mutation_rate, dup_rate, del_rate):
        for i in range(self.gene_volume):
            self.mutate_gene(i, mutation_rate)
        for i in range(self.gene_volume):
            self.duplicate_gene(i, dup_rate)
        for i in range(self.gene_volume):
            if self.gene_volume > self.signal_vol + self.target_vol:
                self.delete_gene(i, del_rate)
        return self

    def random_agent_param(self, param):
        rand = randint(0, len(self.agent_space[param]) - 1)
        return self.agent_to_bit[param][self.agent_space[param][rand]]
    
    def random_int_param(self, param):
        rand = randint(0, len(self.interaction_space[param]) - 1)
        return self.int_to_bit[param][self.interaction_space[param][rand]]
    
    def random_terminal(self):
        rand = randint(1, self.max_terminal)
        return f"{rand:0{self.terminal_size}b}"
    
    def i_gene(self, index):
        return self.gene_strings[index]
    
    def get_strings(self):
        return self.gene_strings
    
    def set_gene(self, gene, index):
        self.gene_strings[index] = gene
    
    def get_volume(self):
        return self.gene_volume
    
    def next_power_of_2(self, x):
        return 1 if x == 0 else 2**math.ceil(math.log2(x))
    
    def copy(self):
        copy = Genotype(self.gene_volume, self.max_in, self.max_out, self.agent_types, self.interaction_types, self.signal_vol)
        copy.initialize(gstrings=self.get_strings())
        return copy
