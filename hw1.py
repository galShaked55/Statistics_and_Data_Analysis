###### Your ID ######
# ID1: 313415416
# ID2: 
#####################

# imports
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from scipy.special import comb


### Question 1 ###

def find_sample_size_binom():
    """
    Using Binom to returns the minimal number of samples required to have requested probability of receiving 
    at least x defective products from a production line with a defective rate.
    """
    p = 0.03
    x = 1
    requested_prob = 0.85
    n = np.ceil(np.log(1 - requested_prob) / np.log(1 - p))
    return n


def find_sample_size_nbinom(p=0.03, requested_prob=0.85, k=1):
    """
    Using NBinom to returns the minimal number of samples required to have requested probability of receiving
    at least x defective products from a production line with a defective rate.
    """
    num_samples = k - 1
    prob = 0
    while prob < requested_prob:
        num_samples+= 1
        prob = stats.nbinom.cdf(num_samples, k, p, loc=k)

    return num_samples

def compare_q1():
    p1 = 0.1
    target_prob = 0.9
    num_of_defects1 = 5
    num_of_defects2 = 15
    p2 = 0.3
    n_1 = find_sample_size_nbinom(p1,target_prob,num_of_defects1)
    n_2 = find_sample_size_nbinom(p2, target_prob, num_of_defects2)
    return (n_1, n_2)

def same_prob():
    num_samples = 15
    p_1 = 0.1
    p_2 = 0.3
    k_1 = 5
    k_2 = 15
    prob_1 = stats.nbinom.cdf(num_samples, k_1, p_1, k_1)
    prob_2 = stats.nbinom.cdf(num_samples, k_2, p_2, k_2)
    while not np.isclose(prob_1, prob_2, atol=1e-2):
        num_samples+=1
        prob_1  = stats.nbinom.cdf(num_samples, k_1, p_1, k_1)
        prob_2  = stats.nbinom.cdf(num_samples, k_2, p_2, k_2)

    return num_samples


### Question 2 ###

def empirical_centralized_third_moment(n=20, p=[0.2, 0.1, 0.1, 0.1, 0.2, 0.3], k=100, seed=None):
    """
    Create k experiments where X is sampled. Calculate the empirical centralized third moment of Y based 
    on your k experiments.
    """
    if seed is not None:
        np.random.seed(seed)

    # Define X multinomial RV
    X = stats.multinomial(n=n, p=p)

    # Perform k experiments where X is sampled
    X_samples = X.rvs(size=k)

    # Extract & calculate Y = X_2 + X_3 + X_4 samples out of X's
    Y_samples = X_samples[:, 1] + X_samples[:, 2] + X_samples[:, 3]

    # Empirical mean of Y
    Y_mean = np.mean(Y_samples)

    # Empirical 3rd central moment
    empirical_moment = np.mean((Y_samples - Y_mean) ** 3)
    
    return empirical_moment


def class_moment(n=20, p=[0.2, 0.1, 0.1, 0.1, 0.2, 0.3]):
    # We define Y as Y~Binom(n,p_1 + p_2 + p_3)
    p_success = p[1] + p[2] + p[3]

    # Then we can apply the formula developed in class for the third central moment of a binomial RV
    moment = n * p_success * (1 - p_success) * (1 - 2 * p_success)

    return moment

def plot_moments(t=1000, seed=None, n=20, p=[0.2, 0.1, 0.1, 0.1, 0.2, 0.3], k=100):
    """
    t: the number of times to run the empirical third central moment calculation
    seed: the random state seed. The random state is initialized here so we can retain reproducibility across the # of times we perform the empirical moment calc.
          Then, no seed is being passed to the empirical third moment calculation.
          This way we get different empirical moments in each iteration such that the set of different results doesn't change.
    n, p, k: parameters for the empirical third central moment calculation
    """
    # We set the initial seed once here instead of in
    if seed:
        np.random.seed(seed)

    results = np.zeros(t)

    # Calculate the empirical third central moment t times
    for i in range(t):
        results[i] = empirical_centralized_third_moment(n, p, k)

    # Get the true central moment
    true_central_moment = class_moment()

    # Plot the histogram
    plt.figure(figsize=(10, 6))
    plt.hist(results, bins=30, alpha=0.7, color='skyblue', edgecolor='black', label='Empirical Results')
    plt.axvline(x=true_central_moment, color='red', linestyle='--', linewidth=2,label=f'True moment: {true_central_moment:.3f}')
    plt.title(f"Distribution of Empirical Centralized Third Moments ({t} Repeats)")
    plt.xlabel("Centralized Third Moment Value")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(axis='y', alpha=0.5)
    plt.show()

    # Calculate the variance of the moments distribution
    dist_var = np.var(results)
    return dist_var

def plot_moments_smaller_variance(x_experiments=500, seed=None):
    """
    This function plots the moments histogram by calling the plot_moments function with increased number of experiments that samples X.
    Increasing the amount of experiments where we sample X -> more samples of Y -> better approximation of Y's third central moment in each
    empirical_centralized_third_moment function call -> more stable results across several repeated calls to empirical_centralized_third_moment
    -> lower variance in of the plotted distribution.
    """
    dist_var = plot_moments(k=x_experiments, seed=seed)
    return dist_var


### Question 3 ###

def helper_dict_to_np_array(origin_dict):
    keys_arr = np.fromiter(iter=origin_dict.keys(), dtype=int)
    probs_arr = np.fromiter(iter=origin_dict.values(), dtype=float)
    target_arr = np.vstack((keys_arr, probs_arr), dtype=object)
    return target_arr


def TwoFoldConv(current_conv_dict, P, size_of_P):
    Q = defaultdict(float)
    for dict_key, dict_prob in current_conv_dict.items():
        for i in range(size_of_P):
            Q[dict_key + P[0][i]] += dict_prob * P[1][i]
    return Q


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
    Q = dict(zip(P[0], P[1]))
    size_of_P = P.shape[1]

    for i in range(1, n):
        Q = TwoFoldConv(Q, P, size_of_P)

    return helper_dict_to_np_array(Q)


def plot_dist(P):
    """
    Ploting the distribution P using barplot.

    Input:
    - P: 2d numpy array: [[values], [probabilities]].
    """
    values = P[0]
    probailities = P[1]
    plt.bar(values, probailities)
    plt.title("Distribution P")
    plt.xlabel("values")
    plt.ylabel("probabilities")
    plt.show()


### Question 4 ###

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

    """
    my notes to self Steps:
    1 - Find the marginal distribution of each RV
    2 - Find the Expected Value of each RV
    3 - Find the Variance of each RV
    4 - Find the Cov of each pair of RVs
    5 - Caluclate the Variance of the sum of RVs according to the found formula

    """
    # step 1
    x_values = np.zeros(values.shape[0])
    for i in range(values.shape[0]):
        x_values[i] = values[i, 0, 0][0]
    marginal_x_probs = np.sum(joint_probs, axis=(1, 2))
    y_values = np.zeros(values.shape[1])
    for i in range(values.shape[1]):
        y_values[i] = values[0, i, 0][1]
    marginal_y_probs = np.sum(joint_probs, axis=(0, 2))
    z_values = np.zeros(values.shape[2])
    for i in range(values.shape[2]):
        z_values[i] = values[0, 0, i][2]
    marginal_z_probs = np.sum(joint_probs, axis=(0, 1))

    # step 2:
    expected_x_value = np.sum(x_values * marginal_x_probs)
    expected_y_value = np.sum(y_values * marginal_y_probs)
    expected_z_value = np.sum(z_values * marginal_z_probs)

    # step 3:
    var_x_val = np.sum((x_values ** 2) * marginal_x_probs) - (expected_x_value ** 2)
    var_y_val = np.sum((y_values ** 2) * marginal_y_probs) - (expected_y_value ** 2)
    var_z_val = np.sum((z_values ** 2) * marginal_z_probs) - (expected_z_value ** 2)

    # step 4:

    cov_xy = helper_calc_cov(joint_probs, x_values, expected_x_value, y_values, expected_y_value, 2)
    cov_xz = helper_calc_cov(joint_probs, x_values, expected_x_value, z_values, expected_z_value, 1)
    cov_yz = helper_calc_cov(joint_probs, y_values, expected_y_value, z_values, expected_z_value, 0)

    v = var_x_val + var_y_val + var_z_val + (2 * cov_xy) + (2 * cov_yz) + (2 * cov_xz)

    return v


def helper_calc_cov(original_joint_probs, first_rv_values, first_rv_mean, second_rv_values, second_rv_mean,
                    ignored_rv_index):
    joint_probs = np.sum(original_joint_probs, axis=ignored_rv_index)
    joint_expected_values = 0.0
    for i in range(first_rv_values.shape[0]):
        for j in range(second_rv_values.shape[0]):
            joint_expected_values += first_rv_values[i] * second_rv_values[j] * joint_probs[i, j]
    return joint_expected_values - first_rv_mean * second_rv_mean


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

    x_values = np.zeros(values.shape[0])
    for i in range(values.shape[0]):
        x_values[i] = values[i, 0, 0][0]
    marginal_x_probs = np.sum(joint_probs, axis=(1, 2))
    y_values = np.zeros(values.shape[1])
    for i in range(values.shape[1]):
        y_values[i] = values[0, i, 0][1]
    marginal_y_probs = np.sum(joint_probs, axis=(0, 2))
    z_values = np.zeros(values.shape[2])
    for i in range(values.shape[2]):
        z_values[i] = values[0, 0, i][2]
    marginal_z_probs = np.sum(joint_probs, axis=(0, 1))

    # step 2:
    expected_x_value = np.sum(x_values * marginal_x_probs)
    expected_y_value = np.sum(y_values * marginal_y_probs)
    expected_z_value = np.sum(z_values * marginal_z_probs)

    # step 3:
    var_x_val = np.sum((x_values ** 2) * marginal_x_probs) - (expected_x_value ** 2)
    var_y_val = np.sum((y_values ** 2) * marginal_y_probs) - (expected_y_value ** 2)
    var_z_val = np.sum((z_values ** 2) * marginal_z_probs) - (expected_z_value ** 2)

    v = var_x_val + var_y_val + var_z_val

    return v


def is_pairwise_collectively(values, joint_probs):
    """

    Input:
    - values: 3d numpy array of tuples: all the value combinations of X, Y, and Z
      Each tuple has the form (x_i, y_j, z_k) representing the i, j, and k values of X, Y, and Z, respectively
    - joint_probs: 3d numpy array: joint probability of X, Y, and Z
      The marginal distribution of each RV can be calculated from the joint distribution

    Returns:
    TRUE or FALSE
    """
    nx = joint_probs.shape[0]
    ny = joint_probs.shape[1]
    nz = joint_probs.shape[2]
    marginal_x_prob = np.sum(joint_probs, axis=(1, 2))
    marginal_y_prob = np.sum(joint_probs, axis=(0, 2))
    marginal_z_prob = np.sum(joint_probs, axis=(0, 1))
    for i_x in range(nx):
        for i_y in range(ny):
            for i_z in range(nz):
                mult = marginal_x_prob[i_x] * marginal_y_prob[i_y] * marginal_z_prob[i_z]
                if not np.isclose(a=mult, b=joint_probs[i_x, i_y, i_z], atol=1e-2):
                    return False

    return True


### Question 6 ###

def expectedC(n, p):
    """
    The program outputs the expected value of the RV C as defined in the notebook.
    Explanation is provided in the notebook.
    """
    # Generate numpy array [0,1,...,n]
    k_values = np.arange(n + 1)

    # Get pmf of X~binom(n,p) for each possible value
    probs = stats.binom.pmf(k_values, n, p)

    # Calculate the binomial coefficient for each vale
    combinations = comb(n, k_values)

    expected_val = np.sum(combinations * probs)
    return expected_val.item()











    
    
    
    
    
    