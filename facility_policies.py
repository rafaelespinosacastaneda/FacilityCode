"""Facility-side scientific calculations and interchangeable selection policies.

simulation.py calls begin_round(), select(), and observe(); the policy never calls
the pool. select() uses only submitted predictions, public features, and previously
revealed observations. observe() receives newly revealed outcomes from the engine.

QualityVendiPolicy combines inverse-variance Gaussian aggregation, expected
improvement, mean stakeholder scores, and greedy RBF/PCA Vendi diversity.
Calibration filtering updates which agents contribute predictions, not their
uncertainty values. RandomFacilityPolicy implements the same interface.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy.linalg import solve_triangular
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
from config import Selection
from submission_processing import minmax_scale

def combine_gaussians_independent(mu, sigma, sigma_floor=1e-5):
    """Combine independent Gaussian estimates using precision weighting.
    
    mu and sigma are aligned 1D arrays for one candidate across agents. Returns
    combined (mean,std). Shared-data correlations are not modeled, so combined
    uncertainty can be overconfident. A positive floor prevents infinite weights.
    """
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    if len(mu) == 0 or mu.shape != sigma.shape or not np.isfinite(mu).all() or not np.isfinite(sigma).all() or (sigma < 0).any():
        raise ValueError('Invalid Gaussian predictions.')
    # Relative precision weights avoid overflow when all scales are small.
    # Apply a configured std floor before computing precision weights.
    sigma = np.maximum(sigma, sigma_floor)
    # Equivalent to inverse-variance weighting, scaled to avoid huge absolute precisions.
    relative = (sigma.min()/sigma)**2
    return np.dot(relative, mu)/relative.sum(), sigma.min()/np.sqrt(relative.sum())

def expected_improvement(mu, sigma, y_best, xi=0.01, direction='maximize'):
    """Compute facility EI from aggregated means/std and the best observed value.
    
    Supports maximize/minimize; xi is an improvement margin in outcome units.
    This is Gaussian EI on moment-matched predictions, not exact log-normal EI.
    """
    sign = 1 if direction == 'maximize' else -1
    improvement = sign*(np.asarray(mu)-y_best)-xi
    sigma = np.asarray(sigma)
    # Standardized improvement; the denominator guard handles deterministic predictions.
    z = improvement/np.maximum(sigma, 1e-12)
    return np.where(sigma > 1e-12, improvement*norm.cdf(z)+sigma*norm.pdf(z), np.maximum(improvement, 0))

def vendi_score_from_gram(K):
    """Compute effective diversity from a positive-semidefinite similarity matrix.
    
    Normalize eigenvalues to probabilities, calculate Shannon entropy, and
    exponentiate it. Identical samples give 1; an identity matrix of size n gives n.
    """
    # Only eigenvalues are needed for entropy; the kernel is symmetric.
    w = np.linalg.eigvalsh((K+K.T)/2)
    if w.min(initial=0) < -1e-7:
        raise ValueError('Kernel is not positive semidefinite.')
    w = np.maximum(w, 0)
    if w.sum() <= 1e-12:
        return 1.0
    # Ignore zero eigenvalues so log(0) is never evaluated.
    p = w[w > 0]/w.sum()
    return float(np.exp(-np.sum(p*np.log(p))))

def q_vendi_score(K, quality_scores):
    """Multiply mean raw candidate quality by the Vendi diversity of a Gram matrix.
    
    This utility expresses the mathematical objective; the policy computes its
    parts inline so it can save the separate diversity value in diagnostics.
    """
    return float(np.mean(quality_scores))*vendi_score_from_gram(K)

def mean_absolute_calibration_error(mu, sigma, y, levels=5):
    """Measure error between nominal and empirical Gaussian interval coverage.
    
    Inputs are aligned past predictions/std and REVEALED outcomes. The grid
    includes endpoints 0 and 1. This measures calibration; it does not adjust std.
    """
    expected = np.linspace(0, 1, levels)
    # Convert nominal central coverages to Gaussian half-widths in std units.
    widths = norm.ppf((1+expected)/2)
    error = np.abs(np.asarray(y)-np.asarray(mu))
    observed = np.mean(error[:, None] <= np.asarray(sigma)[:, None]*widths[None, :], axis=0)
    return float(np.mean(np.abs(observed-expected)))

class QualityVendiPolicy:
    """Facility selector maintaining a round-specific diversity and calibration state.
    """
    def __init__(self, config):
        """Store settings; calibration history is retained across rounds for logging.
        """
        self.config = config
        self.calibration_log = []

    def begin_round(self, submissions, context):
        """Reset round state and fit a feature-only PCA representation.
        
        Called once after initial submissions. Keep issued predictions for honest
        post-measurement calibration, and make all valid agents initially eligible.
        """
        # Save predictions issued before measurement; calibration must not use hindsight fits.
        self.issued = submissions.copy()
        # Reset calibration evidence for a new round, matching the notebook within-batch logic.
        self.calibration_observations = []
        self.eligible_agents = set(submissions.agent_id)
        self.selected_qualities = []
        self.round_selected = []
        self.round_id = context.round_id
        # Fit only on known features, with IDs explicitly aligned.
        # Known candidate/observed FEATURES can be combined without exposing hidden labels.
        all_features = pd.concat([context.candidates[['candidate_id', *context.features]], context.observations[['candidate_id', *context.features]]]).drop_duplicates('candidate_id').sort_values('candidate_id')
        X = all_features[list(context.features)].to_numpy(float)
        if self.config.scale_features:
            X = StandardScaler().fit_transform(X)
        # Prevent requesting more PCA dimensions than available data can support.
        n = min(self.config.pca_components, *X.shape)
        if n < 1:
            raise ValueError('Diversity representation needs candidates and features.')
        Z = PCA(n_components=n, svd_solver='full').fit_transform(X)
        # Index PCA vectors by candidate ID so selection joins cannot shift rows.
        self.embedding = pd.DataFrame(Z, index=all_features.candidate_id)
        self.gamma = self.config.gamma if self.config.gamma is not None else 1/n

    def refresh(self, submissions, context):
        # Save refreshed, not-yet-measured predictions for future calibration.
        """Replace future issued predictions when agents resubmit within a round.
        
        The simulation controls whether refresh happens. Previously recorded
        predictions remain in calibration_observations and are not recomputed.
        """
        # Save predictions issued before measurement; calibration must not use hindsight fits.
        self.issued = submissions.copy()

    def select(self, submissions, context, batch_size):
        """Greedily select up to batch_size unique submitted available candidates.
        
        Aggregate eligible predictions -> compute EI -> normalize EI -> combine with
        mean stakeholder score -> maximize mean selected raw quality times Vendi.
        Returns Selection for engine validation, measurement and storage.
        """
        remaining = submissions[submissions.candidate_id.isin(context.candidates.candidate_id)]
        if remaining.empty:
            return Selection([], pd.DataFrame())
        rows = []
        # Aggregate rows sharing a physical candidate; different agents remain attributable.
        for candidate_id, group in remaining.groupby('candidate_id', sort=True):
            # Calibration eligibility affects prediction contributors.
            use = group[group.agent_id.isin(self.eligible_agents)]
            if use.empty:
                continue
            mu, std = combine_gaussians_independent(use.prediction, use.uncertainty, self.config.sigma_floor)
            # Match notebook: all valid stakeholder scores contribute; calibration filters prediction aggregation.
            # Stakeholder scores still average ALL valid submissions, as in the notebook design.
            rows.append((candidate_id, mu, std, group.score.mean()))
        if not rows:
            raise ValueError('No eligible model covers remaining candidates.')
        table = pd.DataFrame(rows, columns=['candidate_id', 'prediction', 'uncertainty', 'score_avg']).set_index('candidate_id', drop=False)
        y = context.observations[context.target]
        best = y.max() if context.direction == 'maximize' else y.min()
        table['ei'] = expected_improvement(table.prediction, table.uncertainty, best, self.config.xi, context.direction)
        # Keep the weight interpretation consistent each time EI is recomputed.
        table['ei_normalized'] = minmax_scale(table.ei)
        table['quality'] = self.config.ei_weight*table.ei_normalized + self.config.stakeholder_weight*table.score_avg
        # Measured samples contribute diversity geometry, not selected-batch quality.
        reference = list(dict.fromkeys(context.observations.candidate_id.tolist()))
        # Retain raw qualities selected earlier in this round across measurement stages.
        chosen, qualities, diagnostics = [], list(self.selected_qualities), []
        for _ in range(min(batch_size, len(table))):
            winner, best_value, winner_vendi = None, -np.inf, None
            for candidate_id in table.index:
                if candidate_id in chosen:
                    continue
                # Use each physical sample once in the diversity kernel, even if multiple agents proposed it.
                ids = list(dict.fromkeys(reference+chosen+[candidate_id]))
                Z = self.embedding.loc[ids].to_numpy()
                K = rbf_kernel(Z, gamma=self.gamma)
                diversity = vendi_score_from_gram(K)
                # Quality average covers current-round selections; Vendi includes measured reference geometry.
                value = np.mean(qualities+[table.at[candidate_id, 'quality']])*diversity
                # Sorted candidate IDs give deterministic zero-score and tie handling.
                if value > best_value:
                    winner, best_value, winner_vendi = candidate_id, value, diversity
            chosen.append(winner)
            # Append RAW quality, not the already multiplied objective, avoiding recursive score distortion.
            qualities.append(float(table.at[winner, 'quality']))
            row = table.loc[winner].to_dict()
            # Record both the final objective and its diversity factor for posthoc inspection.
            row.update(selection_objective=float(best_value), vendi=float(winner_vendi))
            diagnostics.append(row)
        self.selected_qualities = qualities
        self.round_selected.extend(chosen)
        return Selection(chosen, pd.DataFrame(diagnostics))

    def observe(self, observations, target):
        # Preserve the predictions issued BEFORE each outcome was revealed.
        """Evaluate issued predictions against new outcomes and filter at checkpoints.
        
        Only simulation.py supplies observations. At a checkpoint, compare relative
        MACE across agents; do not duplicate model columns or recalibrate std values.
        """
        measured = observations[['candidate_id', target]].rename(columns={target: 'observed_y'})
        # Join revealed labels to predictions that existed before those labels were available.
        evidence = self.issued.merge(measured, on='candidate_id', validate='many_to_one')
        self.calibration_observations.append(evidence)
        count = len(self.round_selected)
        # In batch mode a mid-batch checkpoint cannot fire before outcomes are revealed.
        if count not in self.config.calibration_checkpoints:
            return
        evidence = pd.concat(self.calibration_observations, ignore_index=True)
        errors = {}
        for agent_id, group in evidence.groupby('agent_id'):
            errors[agent_id] = mean_absolute_calibration_error(group.prediction, np.maximum(group.uncertainty, self.config.sigma_floor), group.observed_y, self.config.calibration_levels)
        if not errors:
            return
        names = list(errors)
        scaled = minmax_scale([errors[n] for n in names])
        # Agents lacking evidence stay eligible; relative threshold reproduces the notebook's rule.
        # Do not reject sparse-submission agents solely because no selected point tested them.
        self.eligible_agents = set(self.issued.agent_id)-set(names)
        # The notebook filter compares RELATIVE calibration error across participating models.
        self.eligible_agents.update(n for n, e in zip(names, scaled) if e <= self.config.calibration_threshold)
        for n, e in zip(names, scaled):
            self.calibration_log.append({'round_id': self.round_id, 'measurements': count, 'agent_id': n, 'mace': errors[n], 'relative_mace': float(e), 'eligible': n in self.eligible_agents})

class RandomFacilityPolicy:
    """Baseline selecting uniformly from the union of valid submitted candidates.
    """
    def __init__(self, config):
        """Own an independent random generator and an empty calibration log.
        """
        self.rng = np.random.default_rng(config.seed)
        self.calibration_log = []
    def begin_round(self, submissions, context):
        """Accept the common interface; random selection has no round setup.
        """
        pass
    def refresh(self, submissions, context):
        """Accept refreshed submissions; no fitted state needs updating.
        """
        pass
    def select(self, submissions, context, batch_size):
        """Sample unique available proposal IDs and return minimal diagnostics.
        """
        # Random baseline samples only available proposed candidates, without replacement.
        ids = sorted(set(submissions.candidate_id)&set(context.candidates.candidate_id))
        selected = self.rng.choice(ids, size=min(batch_size, len(ids)), replace=False).tolist()
        return Selection(selected, pd.DataFrame({'candidate_id': selected}))
    def observe(self, observations, target):
        """Accept shared outcomes; this baseline does not learn from them.
        """
        pass


# =============================================================================
# CrowdGPPL preference + information gain about Y + expected improvement in Y
# =============================================================================

# Preference lower confidence bound: mean - beta * standard deviation.
BETA_PREF = 1.0

# Convert each stakeholder's submitted, scored subset into pairwise labels.
# A larger submission score means a stronger preference. Unsubmitted candidates
# are never treated as worse than submitted candidates.
CROWDGPPL_MAX_ITEMS_PER_STAKEHOLDER = 250
CROWDGPPL_MAX_PAIRS_PER_STAKEHOLDER = 3000

# Official CrowdGPPL stochastic variational inference settings.
CROWDGPPL_NFACTORS = 5
CROWDGPPL_NINDUCING = 100
CROWDGPPL_MAX_UPDATE_SIZE = 500
CROWDGPPL_MAX_ITER = 100
CROWDGPPL_VARIANCE_CHUNK = 512

# Used only to choose one balanced knee point from the nondominated front.
# Order: preference LCB, information gain about Y, expected improvement in Y.
KNEE_WEIGHTS = np.array([1.0, 1.0, 1.0], dtype=float)

# Facility-side GP settings.
GP_RESTARTS = 2
GP_MATERN_NU = 2.5
GP_INITIAL_NOISE_Z = 1e-2
GP_NOISE_FLOOR_Z = 1e-8


def normalize_pareto_objectives(values):
    """Normalize columns to [0,1] only for the final knee-point tie-break.

    Pareto dominance itself is calculated from the unnormalized objectives.
    """
    values = np.asarray(values, dtype=float)
    minimum = values.min(axis=0)
    span = values.max(axis=0)-minimum
    return np.divide(values-minimum, span, out=np.zeros_like(values), where=span > 0)


class CrowdGPPLParetoPolicy:
    """Maximize CrowdGPPL preference LCB, information gain about Y, and EI in Y.

    Stakeholder rankings are derived directly from their submitted scores. The
    official CrowdGPPL implementation is then fitted inside the facility policy;
    no precomputed crowdgppl_preferences.csv file is required. A separate
    facility-side Gaussian process is fitted from public observed Y data because
    joint batch information gain requires a posterior covariance over Y.
    """

    def __init__(self, config):
        self.config = config
        self.calibration_log = []
        self.rng = np.random.default_rng(config.seed)

    @staticmethod
    def _crowdgppl_class():
        """Import the vendored official CrowdGPPL implementation lazily."""
        models_directory = Path(__file__).with_name('crowdgppl_models')
        if not models_directory.is_dir():
            raise FileNotFoundError(
                f'Missing official CrowdGPPL model directory: {models_directory}'
            )
        path = str(models_directory)
        if path not in sys.path:
            sys.path.insert(0, path)
        from collab_pref_learning_svi import CollabPrefLearningSVI
        return CollabPrefLearningSVI

    def _preference_pairs(self, submissions, candidate_ids):
        """Create bounded pairwise rankings from each stakeholder's scored subset."""
        id_to_position = {candidate_id: i for i, candidate_id in enumerate(candidate_ids)}
        work = submissions.copy()
        work['candidate_id'] = work.candidate_id.astype(str)
        work = work[work.candidate_id.isin(id_to_position)]
        score_column = 'raw_score' if 'raw_score' in work.columns else 'score'

        first_items, second_items, stakeholder_indexes, labels = [], [], [], []
        stakeholder_names = sorted(work.agent_id.astype(str).unique())
        stakeholder_to_index = {name: i for i, name in enumerate(stakeholder_names)}

        for stakeholder_name, group in work.groupby('agent_id', sort=True):
            group = group.sort_values(
                [score_column, 'candidate_id'], ascending=[False, True], kind='stable'
            ).head(CROWDGPPL_MAX_ITEMS_PER_STAKEHOLDER)
            ids = group.candidate_id.tolist()
            scores = group[score_column].to_numpy(float)
            if len(ids) < 2:
                continue

            # Adjacent ranks preserve local ordering; sampled long-range pairs
            # connect distant regions without the quadratic all-pairs explosion.
            ranked_pairs = set()
            for i in range(len(ids)-1):
                if scores[i] > scores[i+1]:
                    ranked_pairs.add((i, i+1))

            attempts = 0
            attempt_limit = 20*CROWDGPPL_MAX_PAIRS_PER_STAKEHOLDER
            while len(ranked_pairs) < CROWDGPPL_MAX_PAIRS_PER_STAKEHOLDER and attempts < attempt_limit:
                i, j = self.rng.integers(0, len(ids), size=2)
                attempts += 1
                if i == j:
                    continue
                better, worse = (i, j) if i < j else (j, i)
                if scores[better] <= scores[worse]:
                    continue
                ranked_pairs.add((better, worse))

            stakeholder_index = stakeholder_to_index[str(stakeholder_name)]
            for better, worse in sorted(ranked_pairs):
                better_position = id_to_position[ids[better]]
                worse_position = id_to_position[ids[worse]]
                # Randomly reverse half the ordered pairs so labels contain both
                # 0 and 1 while preserving the same preference relation.
                if self.rng.random() < 0.5:
                    first_items.append(better_position)
                    second_items.append(worse_position)
                    labels.append(1.0)
                else:
                    first_items.append(worse_position)
                    second_items.append(better_position)
                    labels.append(0.0)
                stakeholder_indexes.append(stakeholder_index)

        if not labels:
            raise ValueError(
                'CrowdGPPL needs at least one strict within-stakeholder score comparison.'
            )
        return (
            np.asarray(stakeholder_indexes, dtype=int),
            np.asarray(first_items, dtype=int),
            np.asarray(second_items, dtype=int),
            np.asarray(labels, dtype=float),
            stakeholder_names,
        )

    @staticmethod
    def _consensus_variance(model, item_features):
        """Compute only diag Cov[t(x)] so the full pool covariance is never built."""
        if not model.use_t:
            return np.zeros(len(item_features), dtype=float)
        K_nm = model.kernel_func(item_features, model.ls, model.inducing_coords)
        covpair = K_nm.dot(model.invK_mm)
        scale = float(model.rate_st/model.shape_st)
        correction = covpair.dot(model.tS)-covpair.dot(model.K_mm*scale)
        variance = np.empty(len(item_features), dtype=float)
        for start in range(0, len(item_features), CROWDGPPL_VARIANCE_CHUNK):
            stop = min(start+CROWDGPPL_VARIANCE_CHUNK, len(item_features))
            chunk = item_features[start:stop]
            prior_diagonal = np.diag(model.kernel_func(chunk, model.ls, chunk))*scale
            variance[start:stop] = prior_diagonal+np.sum(
                correction[start:stop]*covpair[start:stop], axis=1
            )
        return np.maximum(variance, 0.0)

    def _fit_preferences(self, submissions, context):
        """Fit CrowdGPPL from submitted rankings and predict crowd consensus."""
        candidates = context.candidates[['candidate_id', *context.features]].copy()
        candidates['candidate_id'] = candidates.candidate_id.astype(str)
        candidates = candidates.sort_values('candidate_id', kind='stable').reset_index(drop=True)
        candidate_ids = candidates.candidate_id.tolist()
        X = candidates[list(context.features)].to_numpy(float)
        if not np.isfinite(X).all():
            raise ValueError('CrowdGPPL received nonfinite candidate features.')
        X = StandardScaler().fit_transform(X)

        users, item_1, item_2, labels, stakeholder_names = self._preference_pairs(
            submissions, candidate_ids
        )
        CrowdGPPL = self._crowdgppl_class()
        np.random.seed(self.config.seed)  # the official implementation uses NumPy's global RNG
        model = CrowdGPPL(
            nitem_features=X.shape[1],
            nperson_features=0,
            ls=np.ones(X.shape[1], dtype=float),
            shape_s0=2,
            rate_s0=200,
            use_common_mean_t=True,
            nfactors=min(CROWDGPPL_NFACTORS, len(stakeholder_names)),
            ninducing=min(CROWDGPPL_NINDUCING, len(X)),
            max_update_size=min(CROWDGPPL_MAX_UPDATE_SIZE, len(labels)),
            exhaustive_train_count=1,
            use_lb=True,
            verbose=False,
        )
        model.max_iter = CROWDGPPL_MAX_ITER
        model.fit(
            users, item_1, item_2, X, labels, None,
            optimize=False, use_median_ls=False,
        )
        mean = np.asarray(model.predict_t(X), dtype=float).reshape(-1)
        variance = self._consensus_variance(model, X)
        std = np.sqrt(variance)
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError('CrowdGPPL produced nonfinite consensus predictions.')

        self.crowdgppl_model = model
        self.preference_pair_count = len(labels)
        self.preference_stakeholder_count = len(stakeholder_names)
        return pd.DataFrame({
            'candidate_id': candidate_ids,
            'pref_mean': mean,
            'pref_std': std,
            'pref_lcb': mean-BETA_PREF*std,
        })

    def begin_round(self, submissions, context):
        """Fit CrowdGPPL from the current stakeholder submissions."""
        self.preferences = self._fit_preferences(submissions, context)
        self.round_id = context.round_id

    def refresh(self, submissions, context):
        """Refit CrowdGPPL when stakeholders resubmit updated scores."""
        self.preferences = self._fit_preferences(submissions, context)

    def _fit_y_gp(self, context, candidates):
        """Fit a GP to public Y observations and predict the available pool."""
        features = list(context.features)
        X_train = context.observations[features].to_numpy(float)
        y_train = context.observations[context.target].to_numpy(float)
        X_pool = candidates[features].to_numpy(float)
        if len(y_train) < 2:
            raise ValueError('At least two measured Y values are required for the facility GP.')
        if not np.isfinite(X_train).all() or not np.isfinite(X_pool).all() or not np.isfinite(y_train).all():
            raise ValueError('Facility GP received nonfinite features or outcomes.')

        x_scaler = StandardScaler().fit(X_train)
        X_train_scaled = x_scaler.transform(X_train)
        X_pool_scaled = x_scaler.transform(X_pool)
        y_center = float(y_train.mean())
        y_scale = float(y_train.std())
        if y_scale < 1e-12:
            y_scale = 1.0
        y_scaled = (y_train-y_center)/y_scale

        dimension = X_train_scaled.shape[1]
        signal_kernel = ConstantKernel(1.0, (1e-3, 1e3))*Matern(
            length_scale=np.ones(dimension), length_scale_bounds=(1e-2, 1e2),
            nu=GP_MATERN_NU,
        )
        kernel = signal_kernel+WhiteKernel(
            noise_level=GP_INITIAL_NOISE_Z,
            noise_level_bounds=(GP_NOISE_FLOOR_Z, 1e1),
        )
        gp = GaussianProcessRegressor(
            kernel=kernel, alpha=1e-10, normalize_y=False,
            n_restarts_optimizer=GP_RESTARTS, random_state=self.config.seed,
        ).fit(X_train_scaled, y_scaled)

        # kernel_.k1 is the signal kernel; kernel_.k2 is the observation noise.
        signal = gp.kernel_.k1
        observation_noise_z = max(
            float(gp.kernel_.k2.noise_level)+float(gp.alpha), GP_NOISE_FLOOR_Z,
        )
        posterior_mean_z = gp.predict(X_pool_scaled)

        # Latent posterior variance without forming the full pool-by-pool matrix.
        K_train_pool = signal(X_train_scaled, X_pool_scaled)
        V_pool = solve_triangular(
            gp.L_, K_train_pool, lower=True, check_finite=False,
        )
        posterior_variance_z = signal.diag(X_pool_scaled)-np.einsum(
            'ij,ij->j', V_pool, V_pool,
        )
        posterior_variance_z = np.maximum(posterior_variance_z, 0.0)

        return {
            'signal': signal,
            'X_pool_scaled': X_pool_scaled,
            'V_pool': V_pool,
            'observation_noise_z': observation_noise_z,
            'posterior_variance_z': posterior_variance_z,
            'mean_y': y_center+y_scale*posterior_mean_z,
            'std_y': y_scale*np.sqrt(posterior_variance_z),
            'observation_noise_variance_y': y_scale*y_scale*observation_noise_z,
            'y_train': y_train,
        }

    @staticmethod
    def _conditional_variance(gp_state, selected_positions):
        """Latent variance after conditioning on noisy future measurements at A."""
        base_variance = gp_state['posterior_variance_z']
        if not selected_positions:
            return base_variance.copy()
        selected_positions = np.asarray(selected_positions, dtype=int)
        X_pool = gp_state['X_pool_scaled']
        X_selected = X_pool[selected_positions]
        V_pool = gp_state['V_pool']
        V_selected = V_pool[:, selected_positions]
        signal = gp_state['signal']

        K_xa_posterior = signal(X_pool, X_selected)-V_pool.T@V_selected
        K_aa_posterior = signal(X_selected, X_selected)-V_selected.T@V_selected
        noisy_K_aa = K_aa_posterior+gp_state['observation_noise_z']*np.eye(len(selected_positions))
        solved = np.linalg.solve(noisy_K_aa, K_xa_posterior.T)
        variance_reduction = np.einsum('ij,ji->i', K_xa_posterior, solved)
        return np.maximum(base_variance-variance_reduction, 0.0)

    @staticmethod
    def _joint_information_gain(gp_state, selected_positions):
        """Exact GP joint information gain of the currently constructed batch."""
        if not selected_positions:
            return 0.0
        selected_positions = np.asarray(selected_positions, dtype=int)
        X_selected = gp_state['X_pool_scaled'][selected_positions]
        V_selected = gp_state['V_pool'][:, selected_positions]
        K_aa_posterior = (
            gp_state['signal'](X_selected, X_selected)-V_selected.T@V_selected
        )
        matrix = np.eye(len(selected_positions))+K_aa_posterior/gp_state['observation_noise_z']
        matrix = (matrix+matrix.T)/2
        sign, logdet = np.linalg.slogdet(matrix)
        if sign <= 0:
            raise ValueError('Joint information-gain matrix is not positive definite.')
        return 0.5*float(logdet)

    def select(self, submissions, context, batch_size):
        """Construct a batch through Pareto sorting and conditional information gain."""
        submitted_ids = set(submissions.candidate_id.astype(str))
        candidates = context.candidates.copy()
        candidates['candidate_id'] = candidates.candidate_id.astype(str)
        candidates = candidates[candidates.candidate_id.isin(submitted_ids)]
        candidates = candidates.merge(
            self.preferences, on='candidate_id', how='inner', validate='one_to_one',
        ).sort_values('candidate_id', kind='stable').reset_index(drop=True)
        if candidates.empty or batch_size <= 0:
            return Selection([], pd.DataFrame())

        gp_state = self._fit_y_gp(context, candidates)
        best_observed = (
            gp_state['y_train'].max() if context.direction == 'maximize'
            else gp_state['y_train'].min()
        )
        ei_y = expected_improvement(
            gp_state['mean_y'], gp_state['std_y'], best_observed,
            self.config.xi, context.direction,
        )

        chosen_positions, diagnostics = [], []
        available = np.ones(len(candidates), dtype=bool)
        for selection_step in range(min(int(batch_size), len(candidates))):
            conditional_variance_z = self._conditional_variance(gp_state, chosen_positions)
            marginal_ig_y = 0.5*np.log1p(
                conditional_variance_z/gp_state['observation_noise_z'],
            )
            remaining_positions = np.flatnonzero(available)
            objectives = np.column_stack([
                candidates.loc[remaining_positions, 'pref_lcb'].to_numpy(float),
                marginal_ig_y[remaining_positions],
                ei_y[remaining_positions],
            ])

            # Exact nondominated sorting is preferable to approximate NSGA-II search
            # because this facility uses a finite, enumerable candidate pool.
            front_local = np.asarray(NonDominatedSorting().do(
                -objectives, only_non_dominated_front=True,
            ), dtype=int)
            front_positions = remaining_positions[front_local]
            front_objectives = objectives[front_local]

            # Pareto sorting returns a front, so select its balanced knee point.
            normalized = normalize_pareto_objectives(front_objectives)
            weights = KNEE_WEIGHTS/KNEE_WEIGHTS.sum()
            distance = np.sqrt(np.sum(weights*(1.0-normalized)**2, axis=1))
            winner_local = min(
                range(len(front_positions)),
                key=lambda j: (
                    distance[j], candidates.at[front_positions[j], 'candidate_id'],
                ),
            )
            winner = int(front_positions[winner_local])
            chosen_positions.append(winner)
            available[winner] = False

            row = candidates.loc[
                winner, ['candidate_id', 'pref_mean', 'pref_std', 'pref_lcb'],
            ].to_dict()
            row.update(
                selection_step=int(selection_step),
                y_mean=float(gp_state['mean_y'][winner]),
                y_std=float(gp_state['std_y'][winner]),
                y_noise_variance=float(gp_state['observation_noise_variance_y']),
                ig_y_marginal=float(marginal_ig_y[winner]),
                ig_y_joint_batch=float(self._joint_information_gain(gp_state, chosen_positions)),
                ei_y=float(ei_y[winner]),
                pareto_front_size=int(len(front_positions)),
                pareto_knee_distance=float(distance[winner_local]),
                crowdgppl_training_pairs=int(self.preference_pair_count),
                crowdgppl_stakeholders=int(self.preference_stakeholder_count),
            )
            diagnostics.append(row)

        selected_ids = candidates.loc[chosen_positions, 'candidate_id'].tolist()
        return Selection(selected_ids, pd.DataFrame(diagnostics))

    def observe(self, observations, target):
        """The facility GP is refitted from the next public Context snapshot."""
        pass


# Register another select/begin_round/refresh/observe implementation here.
FACILITY_POLICIES = {
    'quality_vendi': QualityVendiPolicy,
    'random': RandomFacilityPolicy,
    'crowdgppl_pareto': CrowdGPPLParetoPolicy,
}
