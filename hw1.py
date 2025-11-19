###### Your ID ######
# ID1: 
# ID2: 
#####################

# imports 
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt


### Question 1 ###

def find_sample_size_binom():
    """
    Using Binom to returns the minimal number of samples required to have requested probability of receiving 
    at least x defective products from a production line with a defective rate.
    """
    pass

def find_sample_size_nbinom():
    """
    Using NBinom to returns the minimal number of samples required to have requested probability of receiving 
    at least x defective products from a production line with a defective rate.
    """
    pass

def compare_q1():
    pass

def same_prob():
    pass


### Question 2 ###

def empirical_centralized_third_moment(n=20, p=[0.2, 0.1, 0.1, 0.1, 0.2, 0.3], k=100, seed=None):
    """
    Create k experiments where X is sampled. Calculate the empirical centralized third moment of Y based 
    on your k experiments.
    """
    #if seed is not None:
    #    np.random.seed(seed)
    
    #return empirical_moment
    pass

def class_moment():

    #return moment
    pass
def plot_moments():
    
    #return dist_var
    pass
def plot_moments_smaller_variance():
    
    #return dist_var
    pass
    
### Question 3 ###

def NFoldConv(P, n):
    """
    Calculating the distribution, Q, of the sum of n independent repeats of random variables, 
    each of which has the distribution P.

    Input:
    - P: 2d numpy array: [[values], [probabilities]].
    - n: An integer.

    Returns:
    - Q: 2d numpy array: [[values], [probabilities]].
    """
    
    #return Q
    pass

def plot_dist(P):
    """
    Ploting the distribution P using barplot.

    Input:
    - P: 2d numpy array: [[values], [probabilities]].
    """
    
    pass


### Qeustion 4 ###

def evenBinom(n, p):
    """
    The program outputs the probability P(X\ is\ even) for the random variable X~Binom(n, p).
    
    Input:
    - n, p: The parameters for the binomial distribution.

    Returns:
    - prob: The output probability.
    """

    # Define the RV
    X = stats.binom(n, p)
    print(type(X))
    return np.sum(X.pmf([number for number in range(n) if number % 2 == 0]))

def evenBinomFormula(n, p):
    """
    The program outputs the probability P(X\ is\ even) for the random variable X~Binom(n, p) Using a closed-form formula.
    It should also print the proof for the formula.
    
    Input:
    - n, p: The parameters for the binomial distribution.

    Returns:
    - prob: The output probability.
    """
    # First print the proof:
    print("Proof: Closed Formula for P(X is even) where X ~ Binom(n, p)")
    print("=" * 60)
    print()
    print("Let X ~ Binom(n, p)")
    print("Denote p_even = P(X is even)")
    print("Denote p_odd = P(X is odd)")
    print()
    print("Note that:")
    print("  p_even + p_odd = 1")
    print()
    print("So it follows that:")
    print("  p_even = 1 - p_odd")
    print()
    print("Now, denote the difference δ = p_even - p_odd")
    print("Hence we also have:")
    print("  p_odd = p_even - δ")
    print()
    print("Substituting into p_even + p_odd = 1:")
    print("  p_even + (p_even - δ) = 1")
    print("  2·p_even - δ = 1")
    print("  2·p_even = 1 + δ")
    print()
    print("Therefore:")
    print("  p_even = (1 + δ) / 2")
    print()
    print("That is, P(X is even) = (1 + δ) / 2")
    print()
    print("We can further express δ as:")
    print()
    print("δ = p_even - p_odd = Σ(-1)^k · C(n,k) · p^k · (1-p)^(n-k)")
    print("  where (-1)^k gives +1 for even k, -1 for odd k")
    print()
    print("By Newton's binomial, setting a = -p and b = (1-p):")
    print()
    print("  (-p + (1-p))^n = Σ C(n,k) · (-p)^k · (1-p)^(n-k)")
    print("  (1 - 2p)^n = Σ (-1)^k · C(n,k) · p^k · (1-p)^(n-k) = δ")
    print()
    print("Therefore: δ = (1 - 2p)^n")
    print()
    print("=" * 60)
    print("Finally:")
    print("  P(X is even) = (1 + (1 - 2p)^n) / 2")
    print("=" * 60)


    # Now compute the probability using the formula:
    
    return (1 + (1 - 2*p)**n) / 2

### Question 5 ###

def three_RV(values, joint_probs):
    """
 
    Input:          
    - values: 3d numpy array of tuples: all the value combinations of X, Y, and Z
      Each tuple has the form (x_i, y_j, z_k) representing the i, j, and k values of X, Y, and Z, respectively
    - joint_probs: 3d numpy array: joint probability of X, Y, and Z
      The marginal distribution of each RV can be calculated from the joint distribution
    
    Returns:
    - v: The variance of X + Y + Z. (you cannot create the RV U = X + Y + Z) 
    """
    
    # return v
    pass

def three_RV_pairwise_independent(values, joint_probs):
    """
 
    Input:          
    - values: 3d numpy array of tuples: all the value combinations of X, Y, and Z
      Each tuple has the form (x_i, y_j, z_k) representing the i, j, and k values of X, Y, and Z, respectively
    - joint_probs: 3d numpy array: joint probability of X, Y, and Z
      The marginal distribution of each RV can be calculated from the joint distribution
    
    Returns:
    - v: The variance of X + Y + Z. (you cannot create the RV U = X + Y + Z)
    """
    
    #return v
    pass

def is_pairwise_collectively(X, Y, Z, joint_probs):
    """

    Input:
    - values: 3d numpy array of tuples: all the value combinations of X, Y, and Z
      Each tuple has the form (x_i, y_j, z_k) representing the i, j, and k values of X, Y, and Z, respectively
    - joint_probs: 3d numpy array: joint probability of X, Y, and Z
      The marginal distribution of each RV can be calculated from the joint distribution
    
    Returns:
    TRUE or FALSE
    """
    
    pass


### Question 6 ###

def expectedC(n, p):
    """
    The program outputs the expected value of the RV C as defined in the notebook.
    """
    
    pass











    
    
    
    
    
    