import torch
from k_best_viterbi import calc_viterbi_k_best

def calc_MMI_loss(A, P, Pi, alpha, k_best, K, T, labels, device="cpu"):
    """
    :param A: Transition matrix of the HMM model
    :param P: P-matrix created by the base model
    :param Pi: Initial distribution of the HMM model; if not given, it is set to uniform
    :param alpha: Parameter alpha for weighing the transition matrix and the P-matrix
    :param k_best: Number of the best paths returned by the Viterbi algorithm
    :param K: cardinality of the state space - will be A.shape[0]
    :param T: length of the sequence - will be len(P)
    :param labels: correct labels
    :param device: torch tensor device
    """
    k_best += 1  # if the correct path is in one of the k-best paths, then we need to have one more path

    if not isinstance(A, torch.Tensor):
        A = torch.from_numpy(A)
        P = torch.from_numpy(P)
        if Pi is not None:
            Pi = torch.from_numpy(Pi)

    else:
        A_optimizable = torch.clone(A)
        if torch.is_tensor(alpha):
            alpha_optimizable = torch.clone(alpha)
            alpha.detach()
        else:
            alpha_optimizable = alpha
        A.detach()

    best_paths, _, _, _, _ = calc_viterbi_k_best(A, P, Pi, alpha, k_best, K, T, device=device)  # only the k_best paths are of interest

    exclude_path = len(best_paths)  # exclude the path that equals the correct one, or exclude the last path
    for i in range(len(best_paths) - 1):
        if torch.equal(labels, best_paths[i]):
            exclude_path = i
            break

    try:
        num = Pi[labels[0]] + torch.sum(P[torch.arange(len(labels)), labels])
    except:
        raise RuntimeError
    transitions = torch.zeros((K, K), device=device)

    for i in range(len(labels) - 1):
        transitions[labels[i], labels[i + 1]] += 1
    num = num + alpha_optimizable * (transitions * A_optimizable).sum()

    den = 0
    transitions = torch.zeros((K, K), device=device)

    for i in range(len(best_paths)):
        if i == exclude_path:
            continue
        den_temp = Pi[best_paths[i][0]] + torch.sum(P[torch.arange(len(best_paths[i])), best_paths[i]])
        transitions = transitions * 0
        for j in range(len(best_paths[i]) - 1):
            transitions[best_paths[i][j], best_paths[i][j + 1]] += 1
        den_temp = den_temp + alpha_optimizable * (transitions * A_optimizable).sum()
        den = den + den_temp.exp()
    den = torch.log(den)

    return best_paths[0], -(num - den)