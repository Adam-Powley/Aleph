from random import randint



class Evolution():
    def __init__(self, duplicate_rate, remove_rate, param_drift_rate):
        self.duplicate_rate = duplicate_rate
        self.remove_rate = remove_rate
        self.param_drift_rate = param_drift_rate
        self.randy = randint()

    def set_param_range(self, param_range):
        self.param_range = param_range

    def duplicate(self, network):
        network.clone_agent(self.randy % network.get_volume())

    def remove_agent(self, network):
        network.remove_agent(self.randy % network.get_volume())

    def remove_interaction(self, network):
        network.remove_interaction(self.randy % network.get_volume())

    def param_drift(self, network):
        network.drift_params(self.randy % network.get_volume(), )

    def evolve(self, model, fitness):
        print('evolve')