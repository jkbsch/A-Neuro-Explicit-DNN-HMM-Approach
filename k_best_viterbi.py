import torch
import numpy as np

def calc_viterbi_k_best(A, P, Pi, alpha, k_best, K, T, device="cpu"):
    """
    :param A: Transition matrix of the HMM model
    :param P: P-matrix created by the base model
    :param Pi: Initial distribution of the HMM model; if not given, it is set to uniform
    :param alpha: Parameter alpha for weighing the transition matrix and the P-matrix
    :param k_best: Number of the best paths returned by the Viterbi algorithm
    :param K: cardinality of the state space - will be A.shape[0]
    :param T: length of the sequence - will be len(P)
    :param device: torch tensor device
    """

    # Initialize the tracking tables
    T1 = torch.full((k_best, K, T), fill_value=float('-inf'), dtype=torch.float64, device=device)
    T2 = torch.full((k_best, K, T, 2), fill_value=-1, dtype=torch.int, device=device)

    # only the first-best path can be given for initialization; It is initialized with the initial distribution
    T1[0, :, 0] = Pi + P[0]
    T2[0, :, 0] = 0

    # Iterate through the observations updating the tracking tables
    for i in range(1, T):
        temp = T1[:, :, i - 1] + alpha * A.T[:, None]
        flattened_vals, flattened_idx = torch.topk(temp.flatten(start_dim=1, end_dim=2), k_best)
        T1[:, :, i] = flattened_vals.T + P[i]
        unraveled = np.array(np.unravel_index(flattened_idx.cpu().numpy(), shape=(k_best, K))).T
        T2[:, :, i, :] = torch.tensor(unraveled, device=device)

    final_vals, final_idx = torch.topk((T1[:, :, -1]).flatten(), k_best)
    last_valid = torch.where(final_vals == float('-inf'))[0]
    if len(last_valid) > 0:  # check if there are less than k_best valid paths
        last_valid = last_valid[0]
        final_idx = final_idx[0:last_valid]
        x = torch.empty((last_valid, T), dtype=torch.int64, device=device)
    else:
        x = torch.empty((k_best, T), dtype=torch.int64, device=device)

    final_state = final_idx % K  # find the last state of the k-best paths
    k_prev = final_idx // K
    x[:, -1] = final_state

    # iterate through T to find the previous states
    for i in reversed(range(1, T)):
        x[:, i - 1] = T2[k_prev, x[:, i], i, 1]
        k_prev = T2[k_prev, x[:, i], i, 0]

    return x, T1, T2, None, None