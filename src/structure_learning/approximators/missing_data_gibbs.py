from typing import Union

import numpy as np
from scipy.linalg import solve
import pandas as pd
import numba

from structure_learning.approximators.structure_mcmc import StructureMCMC
from structure_learning.scores import Score
from structure_learning.priors import Prior
from structure_learning.scores import Score, BGeScore
from structure_learning.proposals import StructureLearningProposal, GraphProposal
from structure_learning.data_structures import DAG
from structure_learning.data import Data
from .pc import PC
from structure_learning.data_structures.node import NIW_BGe_GlobalPrior_Node

@numba.njit
def compute_mu_sigma(B, intercept, sigma2):
    p = B.shape[0]
    A = np.eye(p) - B.T
    A_inv = np.linalg.solve(A, np.eye(p))
    mu = A_inv @ np.ravel(intercept)
    # D = np.diag(np.ravel(sigma2))
    # sigma = A_inv @ D @ A_inv.T
    sigma = np.zeros((p, p))
    s = sigma2.ravel()

    for k in range(p):
        sigma += s[k] * np.outer(A_inv[:, k], A_inv[:, k])

    return mu, sigma

class GibbsMissingDataNIWSampler(StructureMCMC):
    """
    Experimental
    Currently, hijacking the StructureMCMC mechanism to handle missing data. In general, a gibbs step should have multiple samplers
    Current mechanism the core sampler is a standardMCMC class. The only change in this class is the step function that sample missing data
    """

    def __init__(self, data: pd.DataFrame = None, initial_state: np.ndarray = None, max_iter: int = 30000,
                 score_object: Union[str, Score] = None, proposal_object: StructureLearningProposal = None,
                 prior: Prior = None, pc_init=True, pc_significance_level=0.01, pc_ci_test='pearsonr',
                 blacklist: np.ndarray = None, whitelist: np.ndarray = None, seed: int = None, sparse=True,
                 result_type: str = 'distribution', graph_type='dag', burn_in: float = 0.1, verbose=True, slim=False, **kwargs):

        self._missing_rng = np.random.default_rng(seed)

        # As we have missing data, we need to wrap the initialisation of the StructureMCMC class.
        self.original_data = data.__copy__()

        self.nan_mask = np.isnan(self.original_data.values.to_numpy())
        _, self.nan_pattern_indices = np.unique(self.nan_mask, axis=0, return_inverse=True)



        #TODO: generalise as currently this is only BGe (how should we generalise to MCMC struct)
        # Init of StructureMCMC instance

        #TODO: why StrctureMCMC is only pandas dataframe and not our DATA strcture.
        super().__init__(data.values.dropna(), initial_state, max_iter, score_object, proposal_object, prior, pc_init,
                         pc_significance_level, pc_ci_test, blacklist, whitelist, seed, sparse, result_type, graph_type,
                         burn_in, verbose, slim=slim, **kwargs)
        # sample initial parameters given an initial graph from the prior
        self.param_state = self.sample_params(Data(data.values.dropna(), variables=data.variables),
                                              # Using empty data to sample from the prior
                                              self.proposal_object.current_state
                                              )

        # 2. Data handling - to use the StructureMCMC structure, Data must not have NaNs - sampling missing data given sampled params
        data_missing_resampled = self.sample_missing_data(data, self.param_state['mu'],
                                                          self.param_state['sigma'])

        #TODO: dump data in a file
        self.data = data_missing_resampled
        self.score_object = BGeScore(data=data_missing_resampled)
        state_score = self.score_object.compute(self.proposal_object.current_state)
        self.scores = {node: info['score'] for node, info in state_score['parameters'].items()}

    def step(self):
        smcmc_res = super().step()

        self.param_state = self.sample_params(self.data, self.proposal_object.current_state )

        data_missing_resampled = self.sample_missing_data(self.original_data, self.param_state['mu'],
                                                          self.param_state['sigma'])

        # Update the data in the StructureMCMC instance to the newly sampled data
        self.data = data_missing_resampled

        # Flush the data in the score object to the new sampled data
        self.score_object = BGeScore(data=data_missing_resampled)
        state_score = self.score_object.compute(self.proposal_object.current_state)
        self.scores = {node: info['score'] for node, info in state_score['parameters'].items()}

        return {**smcmc_res, **self.param_state}


    def sample_params(self,
                      data: Data,
                      graph: DAG,
                      ):
        """
        #TODO: this is not genenralizable as I assume NIW model
        Sample missing values from node-wise conditional models following
        the DAG's topological order.

        Existing observed values are never overwritten.

        Parameters
        ----------
        data : pd.DataFrame
            Data with columns corresponding to graph nodes.

        graph : nx.DiGraph
            Directed acyclic graph.

        Returns
        -------
        pd.DataFrame
            Copy of data with sampleable missing values filled.
        """
        # if DAG.has_cycle(graph):
        #     # TODO: this might not be neccesary in the future if we can guarantee that the graph is a DAG.
        #     raise ValueError("graph must be a DAG")

        if data.values.isna().any().any():
            raise ValueError(
                "sample_params requires a completed dataset"
            )

        p = graph.shape[0]
        sigma2 = np.zeros(p)  # Node residual noise
        intercept = np.zeros(p)
        B = np.zeros((p, p))

        # build the covariance matrix using the BGeNode for each node in the graph
        data_np = data.values.to_numpy()
        for node, i in self._node_label_to_idx.items():

            parents = list(graph.find_parents(node, return_index=True)[1])

            BGeNode = NIW_BGe_GlobalPrior_Node(
                data=data_np[:, [i]+parents],
                variables=data.columns,
                parents=parents,
                target_col=i,
            ).fit()

            params = BGeNode.sample_parameters()

            intercept[i] = np.asarray(params["intercept"]).item()
            sigma2[i] = np.asarray(params["sigma2"]).item()
            for parent, beta in zip(parents, params["beta"].flatten()):
                B[self._node_label_to_idx[parent], i] = beta

        mu, sigma = compute_mu_sigma(B, intercept, sigma2)

        return {"mu": mu, "sigma": sigma}

    def sample_missing_data(self, data, mu, sigma, rng=None):
        """
        Jointly sample all missing values in one row at a time from

            X_missing | X_observed

        where X ~ N(mu, Sigma).

        row, mu and Sigma must use the same variable ordering.
        """

        if rng is None:
            rng = self._missing_rng

        sampled_data = data.values.to_numpy()

        for pattern_id in np.unique(self.nan_pattern_indices):

            row_idx = np.flatnonzero(self.nan_pattern_indices == pattern_id)
            missing_mask = self.nan_mask[row_idx[0]]

            missing = np.flatnonzero(missing_mask)

            if len(missing) == 0:
                continue

            observed = np.flatnonzero(~missing_mask)

            mu_m = mu[missing]
            sigma_mm = sigma[np.ix_(missing, missing)]

            # Entire row missing
            if len(observed) == 0:
                sampled_data[np.ix_(row_idx, missing)] = rng.multivariate_normal(
                    mean=mu_m,
                    cov=sigma_mm,
                    size=len(row_idx)
                )
                continue

            mu_o = mu[observed]

            Sigma_mo = sigma[np.ix_(missing, observed)]
            Sigma_oo = sigma[np.ix_(observed, observed)]

            K = solve(Sigma_oo, Sigma_mo.T, assume_a="pos").T

            X_o = sampled_data[np.ix_(row_idx, observed)]

            conditional_mean = mu_m + (X_o - mu_o) @ K.T

            conditional_cov = sigma_mm - K @ Sigma_mo.T
            conditional_cov = (conditional_cov + conditional_cov.T) / 2

            sampled_data[np.ix_(row_idx, missing)] = rng.multivariate_normal(
                mean=np.zeros(len(missing)),
                cov=conditional_cov,
                size=len(row_idx)
            ) + conditional_mean

        return Data(sampled_data, variables=self.original_data.variables)
