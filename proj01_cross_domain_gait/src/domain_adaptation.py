#!/usr/bin/env python3
"""
domain_adaptation.py - Lightweight domain adaptation toolkit

Includes:
  - CORAL (CORrelation ALignment): second-order statistics alignment
  - MMD  (Maximum Mean Discrepancy): distribution gap metric
  - TCA  (Transfer Component Analysis): MMD-based shared subspace
  - SubspaceAlignment
  - Helpers: covariance regularization, t-SNE visualization
"""
import numpy as np
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler


def regularized_cov(X, reg=1e-6):
    C = np.cov(X.T)
    if C.ndim == 0:
        C = np.array([[C]])
    C += reg * np.eye(C.shape[0])
    return C


def cov_sqrt(C):
    vals, vecs = np.linalg.eigh(C)
    vals = np.maximum(vals, 1e-10)
    return vecs @ np.diag(np.sqrt(vals)) @ vecs.T


def cov_invsqrt(C):
    vals, vecs = np.linalg.eigh(C)
    vals = np.maximum(vals, 1e-10)
    return vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T


# === CORAL ===

def coral_transform(X_source, X_target, reg=1e-6):
    """CORAL: align source covariance to target.
    X_aligned = (X_source - mu_S) @ C_S^{-1/2} @ C_T^{1/2} + mu_T
    """
    mu_s = X_source.mean(axis=0)
    mu_t = X_target.mean(axis=0)
    C_s = regularized_cov(X_source, reg)
    C_t = regularized_cov(X_target, reg)
    A = cov_invsqrt(C_s) @ cov_sqrt(C_t)
    return (X_source - mu_s) @ A + mu_t


def coral_distance(X_source, X_target, reg=1e-6):
    """d_CORAL = ||C_S - C_T||_F^2 / (4 * d^2)"""
    C_s = regularized_cov(X_source, reg)
    C_t = regularized_cov(X_target, reg)
    d = C_s.shape[0]
    return np.sum((C_s - C_t) ** 2) / (4 * d * d)


# === MMD ===

def rbf_kernel(X, Y, gamma=None):
    if gamma is None:
        gamma = 1.0 / X.shape[1]
    XX = np.sum(X ** 2, axis=1, keepdims=True)
    YY = np.sum(Y ** 2, axis=1, keepdims=True)
    D = XX + YY.T - 2 * X @ Y.T
    return np.exp(-gamma * D)


def compute_mmd(X_source, X_target, gamma=None):
    """MMD^2 with Gaussian RBF kernel (unbiased)."""
    K_ss = rbf_kernel(X_source, X_source, gamma)
    K_tt = rbf_kernel(X_target, X_target, gamma)
    K_st = rbf_kernel(X_source, X_target, gamma)
    n_s, n_t = len(X_source), len(X_target)
    np.fill_diagonal(K_ss, 0)
    np.fill_diagonal(K_tt, 0)
    mmd2 = (K_ss.sum() / (n_s * (n_s - 1))
            + K_tt.sum() / (n_t * (n_t - 1))
            - 2 * K_st.sum() / (n_s * n_t))
    return max(mmd2, 0.0)


# === TCA ===

def tca_transform(X_source, X_target, n_components=10, gamma=None, mu=1.0):
    """Transfer Component Analysis: minimize MMD in shared subspace."""
    n_s, n_t = len(X_source), len(X_target)
    X_all = np.vstack([X_source, X_target])
    n = n_s + n_t

    L = np.zeros((n, n))
    L[:n_s, :n_s] = 1.0 / (n_s * n_s)
    L[n_s:, n_s:] = 1.0 / (n_t * n_t)
    L[:n_s, n_s:] = -1.0 / (n_s * n_t)
    L[n_s:, :n_s] = -1.0 / (n_s * n_t)

    K = rbf_kernel(X_all, X_all, gamma)
    H = np.eye(n) - np.ones((n, n)) / n

    A = K @ L @ K + mu * np.eye(n)
    B = K @ H @ K

    eigenvalues, eigenvectors = eigh(A, B)
    idx = np.argsort(eigenvalues)[:n_components]
    W = eigenvectors[:, idx]

    Z_all = K @ W
    return Z_all[:n_s], Z_all[n_s:], W


# === Subspace Alignment ===

def subspace_alignment(X_source, X_target, n_components=10):
    """Subspace alignment (Fernando et al. 2013)."""
    from sklearn.decomposition import PCA
    pca_s = PCA(n_components=n_components).fit(X_source)
    pca_t = PCA(n_components=n_components).fit(X_target)
    P_s = pca_s.components_.T
    P_t = pca_t.components_.T
    M = P_s.T @ P_t
    return X_source @ P_s @ M, X_target @ P_t


# === Helpers ===

def domain_discrepancy_report(X_source, X_target):
    """Compute domain gap metrics."""
    from scipy.stats import ks_2samp
    report = {
        'coral_distance': coral_distance(X_source, X_target),
        'mmd': compute_mmd(X_source, X_target),
    }
    d = X_source.shape[1]
    ks_stats = []
    for i in range(d):
        stat, pval = ks_2samp(X_source[:, i], X_target[:, i])
        ks_stats.append({'feature': i, 'ks_stat': stat, 'p_value': pval})
    report['ks_tests'] = ks_stats
    report['mean_ks_stat'] = np.mean([ks['ks_stat'] for ks in ks_stats])
    return report


def plot_domain_distributions(X_source, X_target, feature_names=None,
                              save_path=None, title='Domain Distribution Comparison'):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = X_source.shape[1]
    if feature_names is None:
        feature_names = [f'F{i}' for i in range(d)]
    n_cols = 4
    n_rows = (d + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 3*n_rows))
    axes = axes.flatten()
    for i in range(d):
        axes[i].hist(X_source[:, i], bins=30, alpha=0.5, label='Source', density=True, color='#2196F3')
        axes[i].hist(X_target[:, i], bins=30, alpha=0.5, label='Target', density=True, color='#FF5722')
        axes[i].set_title(feature_names[i], fontsize=8)
        axes[i].legend(fontsize=6)
    for i in range(d, len(axes)):
        axes[i].set_visible(False)
    plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


def plot_tsne_domains(X_source, X_target, y_source=None, y_target=None,
                      domain_labels=('Source', 'Target'),
                      save_path=None, title='t-SNE Domain Visualization',
                      max_samples=500):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    rng = np.random.default_rng(42)
    n_s = min(max_samples, len(X_source))
    n_t = min(max_samples, len(X_target))
    idx_s = rng.choice(len(X_source), n_s, replace=False)
    idx_t = rng.choice(len(X_target), n_t, replace=False)
    X_vis = np.vstack([X_source[idx_s], X_target[idx_t]])
    dom = np.array([domain_labels[0]]*n_s + [domain_labels[1]]*n_t)
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=500)
    emb = tsne.fit_transform(X_vis)
    n_plots = 2 if (y_source is not None and y_target is not None) else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(6*n_plots, 5))
    if n_plots == 1:
        axes = [axes]
    for lab in sorted(set(dom)):
        mask = dom == lab
        axes[0].scatter(emb[mask, 0], emb[mask, 1], s=5, alpha=0.5, label=lab)
    axes[0].set_title('Domain'); axes[0].legend(markerscale=3)
    if n_plots == 2:
        act = np.concatenate([y_source[idx_s], y_target[idx_t]])
        for lab in sorted(set(act)):
            mask = act == lab
            axes[1].scatter(emb[mask, 0], emb[mask, 1], s=5, alpha=0.5, label=f'{lab}')
        axes[1].set_title('Activity Label'); axes[1].legend(markerscale=3)
    for ax in axes:
        ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
    plt.suptitle(title, fontsize=11)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
