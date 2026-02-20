from scipy.integrate import odeint
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
import numpy as np

class Simulation:
    def run_sim(self):
        raise NotImplementedError

    def get_time(self):
        """Return a 1D numpy array of time points."""
        raise NotImplementedError

    def get_results(self):
        """Return a 2D numpy array of shape (n_times, n_vars)."""
        raise NotImplementedError


class ODESimulation(Simulation):
    def __init__(self, model = None, y0 = None, t_range = None):
        self.model = model
        self.t_range = t_range
        self.y0 = y0
        self.data = None
        self.colorsmat = ['b', 'g', 'r', 'c', 'm']
        self.colorsani = ['blue', 'blue', 'green', 'yellow', 'red']
    
    def configure(self, model, y0, t_range):
        self.model = model
        self.t_range = t_range
        self.y0 = y0

    def run_sim(self):
        self.model.build_ode()
        y = odeint(self.model.ode, self.y0, self.t_range, full_output=1) #self.model.ode
        self.data = y
    
    def plot_agent(self, scale_index):
        for i in scale_index:
            plt.plot(self.t_range, self.data[0][:,i], color=plt.cm.RdYlBu(i*100))
            plt.xlabel('t')
            plt.ylim(0,1.)
        # plt.legend()
        plt.show()
    
    def get_time(self):
        return self.t_range
    
    def get_results(self):
        return self.data[0]
    
class MonteCarloSimulation(Simulation):
    def __init__(self, model = None, y0 = None, t_range = None):
        self.model = model
        self.t_range = t_range
        self.y0 = y0
        self.aamu0 = self.model.aamu(self.y0)
        self.data = None

    def run_sim(self):
        t = self.t_range[0]
        y = self.y0
        data = [y]
        time = [t]
        aamu = self.aamu0
        step = self.model.ssa
        while t < self.t_range[-1]:            
            y, t, aamu = step(y, t, aamu)
            time.append(t)
            data.append(y)
        self.t_range = time
        self.data = np.array(data)


    def get_time(self):
        return self.t_range
    
    def get_results(self):
        return self.data
    
class MonteCarloSimulationProb(Simulation):
    def __init__(self, model = None, y0 = None, t_range = None, N = None):
        self.model = model
        self.t_range = t_range
        self.y0 = y0
        self.aamu0 = self.model.aamu(self.y0)
        self.data = None
        self.N = N

    def run_sim(self):
        data = []
        time = []
        for i in range(self.N):
            t = self.t_range[0]
            y = self.y0
            data.append(y)
            time.append(t)
            aamu = self.aamu0
            step = self.model.ssa
            while t < self.t_range[-1]:            
                y, t, aamu = step(y, t, aamu)
                time.append(t)
                data.append(y)
        self.t_range = time
        self.data = np.array(data)
        


    def get_time(self):
        return self.t_range
    
    def get_results(self):
        return self.data

class EvoSimulation(Simulation):
    def __init__(self, model = None, y0 = None, t_range = None):
        self.model = model
        self.t_range = t_range
        for geno in self.model.system.get_agents():
            geno.initialize(y0)
        self.y0 = self.model.system.get_agents()
        self.data = None
        self.colorsmat = ['b', 'g', 'r', 'c', 'm']
        self.colorsani = ['blue', 'blue', 'green', 'yellow', 'red']
    
    def configure(self, model, y0, t_range):
        self.model = model
        self.t_range = t_range
        for geno in self.model.system.get_agents():
            geno.initialize(y0)
        self.y0 = self.model.system.get_agents()

    def run_sim(self):
        data = {'t': [], 'y': []}
        for op in self.model.system.get_interactions():
            for d in op.data_types:
                data.update({d: []})
        y = self.y0
        
        for t in self.t_range:
            print(t)
            y = self.model.evolve(y, t)
            data['t'].append(t)
            data['y'].append(y)
            for op in self.model.system.get_interactions():
                for d in op.data_types:
                    data[d].append(op.data[d])
        self.data = data
    
    def get_time(self):
        return np.array(self.data['t'])
    
    def get_results(self):
        return np.vstack(self.data['y'])
