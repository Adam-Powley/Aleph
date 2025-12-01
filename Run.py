from Population import Population
from Simulation import Simulation

class Run():
    def __init__(self, init_model = None, fitness = None, evolution = None, iterations = 10, pop = 5):
        self.init_model = init_model
        self.fitness = fitness
        self.evolution = evolution
        self.sims = []
        self.iterations = iterations
        self.cell_line = Population(volume = pop)
        if init_model:
            self.cell_line.init_model(init_model)
    
    def initialize_model(self, model):
        self.init_model = model
    
    def set_fitness(self, fitness):
        self.fitness = fitness
    
    def set_evolution(self, evolution):
        self.evolution = evolution
    
    def start(self):
        model = self.init_model
        y0 = self.fitness.y0
        t_range = self.fitness.t_range
        self.run(model, y0, t_range, 0)
    
    def run(self, model, y0, t_range, iteration):
        if not self.stop_condition(iteration):
            new_sim = Simulation(model, y0, t_range)
            new_sim.run_sim()
            self.sims.append(new_sim)
            fitness = self.fitness.fit(new_sim.data)
            self.cell_line.add_pop(model, fitness)
            new_model = self.evolution.evolve(model, fitness)
            self.run(new_model, y0, t_range, iteration + 1)

    def stop_condition(self, iteration):
        return iteration == self.iterations