class Population():
    def __init__(self, model = None, volume = 5, variability = 0):
        self.model = model
        self.variability = variability
        self.population = []
        self.scores = []
        self.volume = volume
    
    def add_pop(self, model, fitness):
        if len(self.population) < self.volume:
            self.population.append(model)
            self.scores.append(fitness)
        else:
            for i in range(self.volume):
                if fitness > self.scores[i]:
                    self.population[i] = model
                    self.scores[i] = fitness

    def init_model(self, model):
        self.model = model