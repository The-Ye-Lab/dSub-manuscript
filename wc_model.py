from config import *
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.optimize import fsolve
from scipy.stats import gaussian_kde
from scipy.stats._distn_infrastructure import rv_frozen
import random
from collections import Counter
from phaseportrait import PhasePortrait2D

class WCModel:
    def __init__(self, current, interruption_distribution):

        self.tau_E = tau_E
        self.tau_I = tau_I
        self.dt = dt

        self.w_EE = w_EE
        self.w_EI = w_EI
        self.w_IE = w_IE
        self.w_II = w_II

        self.a = a
        self.theta = theta
        
        self.current = current
        self.interruption_distribution = interruption_distribution

        self.noise = noise                             # noise level for the network

        self.interruption_mean = interruption_mean     # mean of the interruption input strength
        self.interruption_std = interruption_std       # std of the interruption input strength 

        self.E_threshold = self.get_E_threshold()      # calculate the E threshold between the two states

        self.tau_gcamp = tau_gcamp

        self.reset_simulation_data()

    def step(self, E, I):
        '''Calculate the change in E and I at each time step.'''
        dE = -E + self.gain(self.w_EE * E - self.w_IE * I + self.current)
        dI = -I + self.gain(self.w_EI * E - self.w_II * I)

        return dE/self.tau_E, dI/self.tau_I
    
    def gain(self, x):
        '''Sigmoid function for the gain.'''
        return 1/(1 + np.exp(-self.a*(x - self.theta)))
    
    def simulate_behavior(self):
        '''One time simulation of a bout, output the bout length and interruption times.'''
        E = 0.0
        I = 0.0
        t = 0.0

        t_to_interrupt = self.sample_interruption()
        n_interrupt = 0
        
        while True:
            dE, dI = self.step(E, I)
            E += dE * self.dt + np.random.normal(loc=0, scale=self.noise) * np.sqrt(self.dt)
            I += dI * self.dt + np.random.normal(loc=0, scale=self.noise) * np.sqrt(self.dt)
        
            if t_to_interrupt <= 0:
                E += np.random.normal(loc=self.interruption_mean, scale=self.interruption_std)
                n_interrupt += 1
                t_to_interrupt = self.sample_interruption()
        
            t += self.dt
            t_to_interrupt -= self.dt
        
            if E > self.E_threshold:
                break
        
        self.bout_length_list.append(t)
        self.interrupt_n_list.append(n_interrupt-1)
    
        return n_interrupt-1, t
    
    def simulate_activity(self, duration, colvolve_gcamp=False):
        '''Simulate the model for a given duration, output the activity.'''
        E = 0.0
        I = 0.0
        t = 0.0

        t_to_interrupt = self.sample_interruption()

        E_list = [E]
        I_list = [I]
        t_list = [t]
        t_interrupt_list = []
        
        while t < duration:
            dE, dI = self.step(E, I)
            E += dE * self.dt + np.random.normal(loc=0, scale=self.noise) * np.sqrt(self.dt)
            I += dI * self.dt + np.random.normal(loc=0, scale=self.noise) * np.sqrt(self.dt)
        
            if t_to_interrupt <= 0 and E < self.E_threshold:
                E += np.random.normal(loc=self.interruption_mean, scale=self.interruption_std)
                t_to_interrupt = self.sample_interruption()
                t_interrupt_list.append(t)
            elif E > self.E_threshold:
                t_to_interrupt = self.sample_interruption()
            
            t_to_interrupt -= self.dt
            t += self.dt

            E_list.append(E)
            I_list.append(I)
            t_list.append(t)
        
        if colvolve_gcamp:
            # Convolve with a calcium kernel if needed
            calcium_kernel = np.exp(-np.arange(0, 5, self.dt) / self.tau_gcamp)
            calcium_kernel /= np.sum(calcium_kernel)  # Normalize the kernel
            E_list = np.convolve(E_list, calcium_kernel, mode='full')[:len(E_list)]
            I_list = np.convolve(I_list, calcium_kernel, mode='full')[:len(I_list)]
        
        return t_list, E_list, I_list, t_interrupt_list
    
    def simulate_activity_without_interruption(self, duration, start=(0,0), colvolve_gcamp=False):
        '''Simulate the model for a given duration without interruption, output the activity.'''
        E, I = start
        t = 0.0

        E_list = [E]
        I_list = [I]
        t_list = [t]
        
        while t < duration:
            dE, dI = self.step(E, I)
            E += dE * self.dt + np.random.normal(loc=0, scale=self.noise) * np.sqrt(self.dt)
            I += dI * self.dt + np.random.normal(loc=0, scale=self.noise) * np.sqrt(self.dt)
        
            t += self.dt

            E_list.append(E)
            I_list.append(I)
            t_list.append(t)
        
        if colvolve_gcamp:
            # Convolve with a calcium kernel if needed
            calcium_kernel = np.exp(-np.arange(0, 5, self.dt) / self.tau_gcamp)
            calcium_kernel /= np.sum(calcium_kernel)  # Normalize the kernel
            E_list = np.convolve(E_list, calcium_kernel, mode='full')[:len(E_list)]
            I_list = np.convolve(I_list, calcium_kernel, mode='full')[:len(I_list)]
        
        return t_list, E_list, I_list
    
    def simulate_interruption_strength(self):
        '''One time simulation of a bout, output amplitude of interruptions and termination.'''
        E = 0.0
        I = 0.0
        t = 0.0

        t_to_interrupt = self.sample_interruption()
        
        interrupt_list = []
        terminate_list = []

        recorded = True
        
        while True:
            dE, dI = self.step(E, I)
            E += dE * self.dt + np.random.normal(loc=0, scale=self.noise) * np.sqrt(self.dt)
            I += dI * self.dt + np.random.normal(loc=0, scale=self.noise) * np.sqrt(self.dt)
        
            if t_to_interrupt <= 0:
                interrupt = np.random.normal(loc=self.interruption_mean, scale=self.interruption_std)
                E += interrupt
                recorded = False
        
            t += self.dt
            t_to_interrupt -= self.dt

            if not recorded:
                if E > self.E_threshold:
                    terminate_list.append(interrupt)
                    break
                else:
                    interrupt_list.append(interrupt)
                recorded = True
    
        return interrupt_list, terminate_list
    
    def simulate_behavior_repeated(self, n=100):
        '''Repeatedly simulate the bout for n times.'''
        interrupt_n_list = []
        bout_length_list = []
        for _ in range(n):
            n_interrupt, t = self.simulate_behavior()
            interrupt_n_list.append(n_interrupt)
            bout_length_list.append(t)
        
        return np.array(interrupt_n_list), np.array(bout_length_list)
    
    def simulte_interrupt_strength_repeated(self, n=100):
        '''Repeatedly simulate the interruption strength for n times.'''
        interrupt_strength_list = []
        terminate_strength_list = []
        for _ in range(n):
            interrupt_list, terminate_list = self.simulate_interruption_strength()
            interrupt_strength_list.extend(interrupt_list)
            terminate_strength_list.extend(terminate_list)
        
        return np.array(interrupt_strength_list), np.array(terminate_strength_list)
    
    def compute_interrupt_n_likelihood(self, data):
        '''Compute the likelihood of the interruption number given the data.'''
        if not self.interrupt_n_list:
            raise ValueError("No interruption data available. Run simulate_behavior_repeated first.")
        
        model_counts = Counter(self.interrupt_n_list)
        total = sum(model_counts.values())
        pmf = {k: v / total for k, v in model_counts.items()}

        log_likelihood = sum(np.log(pmf.get(x, 1e-12)) for x in data)

        return log_likelihood
    
    def compute_bout_length_likelihood(self, data):
        '''Compute the likelihood of the bout length given the data.'''
        if not self.bout_length_list:
            raise ValueError("No bout length data available. Run simulate_behavior_repeated first.")
        
        kde = gaussian_kde(self.bout_length_list)
        likelihoods = kde.evaluate(data)
        likelihoods = np.clip(likelihoods, 1e-300, None)     # avoid log(0)
        log_likelihood = np.sum(np.log(likelihoods))

        return log_likelihood
    
    def reset_simulation_data(self):
        '''Reset the simulation data for calculating stats.'''
        self.interrupt_n_list = []
        self.bout_length_list = []

    def I_hat(self, E):
        '''Calculate the steady state I at each given E.'''

        def I_nullcline_inner(I):
            return self.gain(self.w_EI * E - self.w_II * I) - I

        I_ss, = fsolve(I_nullcline_inner, 0)
        return I_ss

    def get_E_threshold(self):
        '''Calculate the E threshold between the two states.'''
        E_range = np.arange(0, 1, 0.005)
        dV = np.array([(-E + self.gain(self.w_EE * E - self.w_IE * self.I_hat(E) + self.current)) for E in E_range])
        V = -np.cumsum(dV) * 0.005

        loc_max, _ = find_peaks(V)

        if loc_max.size > 0:
            return loc_max[0] * 0.005
        else:
            return np.argmax(V) * 0.005
    
    def get_attractors(self):
        '''Calculate the attractors of the system, assuming they are close to (0,0) and (1,0).'''
        attractors = []

        for E, I in [(0, 0), (1, 0)]:
            while True:
                dE, dI = self.step(E, I)
                E += dE * self.dt
                I += dI * self.dt

                if abs(dE) < 1e-3 and abs(dI) < 1e-3:
                    attractors.append((E, I))
                    break
        
        return attractors
    
    def sample_interruption(self):
        '''Sample the time to next interruption.'''
        if isinstance(self.interruption_distribution, list) or isinstance(self.interruption_distribution, np.ndarray):
            return np.random.choice(self.interruption_distribution)
        elif isinstance(self.interruption_distribution, rv_frozen):
            return self.interruption_distribution.rvs()
        else:
            raise ValueError("Unsupported distribution type. Must be list, np.ndarray or scipy.stats continuous distribution.")


    '''------Plotting methods for visualization------'''
    def plot_phase_plane(self):
        '''Plot the 2D phase plane and the nullclines of the model.'''
        wc = PhasePortrait2D(self.step, [0, 1], xlabel='E', ylabel='I', title='Phase Plane of the model')
        wc.add_nullclines(xcolor='black', ycolor='black')
        wc.plot()
        plt.gcf().set_size_inches(4, 4)

    def plot_energy_landscape(self):
        '''Plot the 1D energy landscape of E under quasi-static assumption.'''
        E_range = np.arange(self.E_threshold - 2, self.E_threshold + 2, 0.01)
        dV = np.array([(-E + self.gain(self.w_EE * E - self.w_IE * self.I_hat(E) + self.current)) for E in E_range])
        V = -np.cumsum(dV) * 0.005
        V -= V[int(self.E_threshold * 200)]  # Normalize to zero at the threshold

        plt.plot(E_range, V)
        plt.xlabel('E')
        plt.ylabel('Energy V')
        plt.title('Energy landscape of E')
        plt.xlim([-0.5, 1.5])
        plt.gcf().set_size_inches(4, 4)

    def plot_activity_E(self, duration, zscore=False, colvolve_gcamp=False):
        '''Plot the activity of the model over a given duration.'''
        t_list, E_list, I_list, t_interrupt_list = self.simulate_activity(duration, colvolve_gcamp)
        if zscore:
            E_list = (E_list - np.mean(E_list)) / np.std(E_list)
            
        plt.figure(figsize=(10, 5))
        plt.plot(t_list, E_list, label='E', color='black')
        plt.xlabel('Time (s)')
        plt.ylabel('Activity')
        
        if t_interrupt_list:
            for t_interrupt in t_interrupt_list:
                plt.axvline(x=t_interrupt, color='gray', linestyle='--', label='Interruption')

