import numpy as np
import random
 
 
class DrugDosageGA:
    """
    Genetic Algorithm to optimize drug dosage for a patient.
 
    Parameters:
    -----------
    min_dose      : float — minimum safe dose (mg)
    max_dose      : float — maximum safe dose (mg)
    dl_prediction : float — initial dose predicted by Deep Learning model
    patient_params: dict  — patient's clinical info for constraint checking
    population_size: int  — number of dosage candidates per generation
    generations   : int  — how many evolution rounds to run
    mutation_rate : float — probability of random mutation (0 to 1)
    """
 
    def __init__(self,
                 min_dose,
                 max_dose,
                 dl_prediction,
                 patient_params,
                 population_size=100,
                 generations=50,
                 mutation_rate=0.15):
 
        self.min_dose        = min_dose
        self.max_dose        = max_dose
        self.dl_prediction   = dl_prediction
        self.patient_params  = patient_params
        self.pop_size        = population_size
        self.generations     = generations
        self.mutation_rate   = mutation_rate
 
        # Track evolution history for visualization
        self.history = {
            'generation'  : [],
            'best_fitness': [],
            'best_dose'   : [],
            'avg_fitness' : [],
        }
 
    # ─────────────────────────────────────
    # FITNESS FUNCTION
    # Higher score = better dosage
    # ─────────────────────────────────────
    def fitness(self, dose):
        """
        Evaluates how good a dosage is for this specific patient.
 
        Score = Therapeutic Benefit - Toxicity Risk - Constraint Penalties
        """
        p = self.patient_params
        score = 0.0
 
        # 1. Therapeutic Effectiveness
        #    Dosage closest to the DL prediction is most effective
        #    Bell curve centered at dl_prediction
        effectiveness = np.exp(
            -0.5 * ((dose - self.dl_prediction) / (self.max_dose * 0.15)) ** 2
        )
        score += 40 * effectiveness
 
        # 2. Toxicity Risk (higher dose = more risk)
        #    Penalise when dose is too high relative to max
        dose_ratio     = dose / self.max_dose
        toxicity_risk  = dose_ratio ** 2                 # quadratic penalty
        score         -= 20 * toxicity_risk
 
        # 3. Patient-Specific Constraints
        #    Organ function — impaired organs can't process high doses
        organ_factor   = min(p.get('kidney_fn', 1.0), p.get('liver_fn', 1.0))
        safe_max       = self.max_dose * organ_factor
        if dose > safe_max:
            score     -= 25 * ((dose - safe_max) / self.max_dose)
 
        #    Age constraint — elderly patients (>65) need lower doses
        if p.get('age', 30) > 65 and dose > self.max_dose * 0.75:
            score     -= 10 * ((dose - self.max_dose * 0.75) / self.max_dose)
 
        #    Allergy flag — reduce dose by 10% for safety
        if p.get('allergy_flag', 0) == 1:
            safe_allergy = self.max_dose * 0.90
            if dose > safe_allergy:
                score -= 8 * ((dose - safe_allergy) / self.max_dose)
 
        #    Hard boundary penalty
        if dose < self.min_dose or dose > self.max_dose:
            score     -= 50
 
        return score
 
    # ─────────────────────────────────────
    # GA OPERATIONS
    # ─────────────────────────────────────
    def _create_population(self):
        """Create initial random population of dosages (chromosomes)."""
        population = []
        for _ in range(self.pop_size):
            # 70% random, 30% near DL prediction (guided initialisation)
            if random.random() < 0.30:
                dose = np.random.normal(self.dl_prediction,
                                        (self.max_dose - self.min_dose) * 0.1)
            else:
                dose = np.random.uniform(self.min_dose, self.max_dose)
            dose = np.clip(dose, self.min_dose, self.max_dose)
            population.append(dose)
        return population
 
    def _selection(self, population, fitnesses):
        """
        Tournament Selection — pick the best of 3 random candidates.
        Mimics natural selection (survival of the fittest).
        """
        selected = []
        for _ in range(len(population)):
            # Pick 3 random candidates
            candidates = random.sample(range(len(population)), 3)
            # Select the one with highest fitness
            winner = max(candidates, key=lambda i: fitnesses[i])
            selected.append(population[winner])
        return selected
 
    def _crossover(self, parent1, parent2):
        """
        Arithmetic Crossover — blend two parent dosages.
        child = α × parent1 + (1-α) × parent2
        """
        alpha  = random.random()
        child1 = alpha * parent1 + (1 - alpha) * parent2
        child2 = (1 - alpha) * parent1 + alpha * parent2
        return child1, child2
 
    def _mutate(self, dose):
        """
        Gaussian Mutation — add small random noise to a dosage.
        Prevents the algorithm from getting stuck.
        """
        if random.random() < self.mutation_rate:
            noise = np.random.normal(0, (self.max_dose - self.min_dose) * 0.05)
            dose  = dose + noise
            dose  = np.clip(dose, self.min_dose, self.max_dose)
        return dose
 
    # ─────────────────────────────────────
    # MAIN EVOLUTION LOOP
    # ─────────────────────────────────────
    def run(self):
        """
        Run the Genetic Algorithm and return the optimal dosage.
        """
        population = self._create_population()
 
        for gen in range(self.generations):
            # Step 1: Evaluate fitness of every chromosome
            fitnesses = [self.fitness(d) for d in population]
 
            # Step 2: Track best of this generation
            best_idx = np.argmax(fitnesses)
            self.history['generation'].append(gen + 1)
            self.history['best_fitness'].append(fitnesses[best_idx])
            self.history['best_dose'].append(population[best_idx])
            self.history['avg_fitness'].append(np.mean(fitnesses))
 
            # Step 3: Selection
            selected = self._selection(population, fitnesses)
 
            # Step 4: Crossover → create next generation
            next_gen = []
            for i in range(0, len(selected) - 1, 2):
                c1, c2 = self._crossover(selected[i], selected[i + 1])
                next_gen.extend([c1, c2])
            if len(next_gen) < self.pop_size:
                next_gen.append(selected[-1])
 
            # Step 5: Mutation
            population = [self._mutate(d) for d in next_gen[:self.pop_size]]
 
            # Elitism — keep the best individual from previous generation
            population[0] = self.history['best_dose'][-1]
 
        # Return best dosage found across all generations
        optimal_dose    = max(self.history['best_dose'],
                              key=lambda d: self.fitness(d))
        optimal_dose    = np.clip(optimal_dose, self.min_dose, self.max_dose)
        optimal_fitness = self.fitness(optimal_dose)
 
        return round(optimal_dose, 2), optimal_fitness, self.history