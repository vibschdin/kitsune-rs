//! Incremental correlative dimension clustering ([`CorClust`]) for KitNET feature mapping.

use crate::error::{KitsuneError, Result};

/// Incremental correlative dimension clustering (`corClust` in `KitNET/corClust.py`).
///
/// Incrementally tracks pairwise feature correlation residuals in `O(n²)` time and
/// `O(n²)` space without storing historical observations, then partitions the `n`
/// features into clusters of size at most `max_clust` via single-linkage hierarchical
/// agglomerative clustering (exact parity with `scipy.cluster.hierarchy.linkage`).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct CorClust {
    n: usize,
    c: Vec<f64>,
    c_rs: Vec<f64>,
    c_mat: Vec<f64>,
    count: usize,
    #[cfg_attr(feature = "serde", serde(skip))]
    scratch_crt: Vec<f64>,
}

#[derive(Clone, Copy)]
struct TreeNode {
    left: Option<usize>,
    right: Option<usize>,
    count: usize,
}

impl CorClust {
    /// Creates a new incremental correlation clustering helper for `n` features.
    pub fn new(n: usize) -> Self {
        let mat_len = n
            .checked_mul(n)
            .expect("CorClust feature count overflows matrix size");
        Self {
            n,
            c: vec![0.0; n],
            c_rs: vec![0.0; n],
            c_mat: vec![0.0; mat_len],
            count: 0,
            scratch_crt: vec![0.0; n],
        }
    }

    /// Dimensionality `n` of the input vectors.
    #[inline]
    pub fn num_features(&self) -> usize {
        self.n
    }

    #[cfg(feature = "serde")]
    fn validate(&self) -> Result<()> {
        let expected_mat = self.n.checked_mul(self.n).ok_or_else(|| {
            KitsuneError::InvalidParameter("CorClust feature count overflows matrix size".into())
        })?;
        if self.c.len() != self.n || self.c_rs.len() != self.n || self.c_mat.len() != expected_mat {
            return Err(KitsuneError::InvalidParameter(
                "CorClust deserialized state has inconsistent buffer dimensions".into(),
            ));
        }
        if let Some((idx, &bad)) = self.c.iter().enumerate().find(|(_, &v)| !v.is_finite()) {
            return Err(KitsuneError::InvalidParameter(format!(
                "CorClust deserialized c[{idx}] must be finite, got {bad}"
            )));
        }
        if let Some((idx, &bad)) = self
            .c_rs
            .iter()
            .enumerate()
            .find(|(_, &v)| !v.is_finite() || v < 0.0)
        {
            return Err(KitsuneError::InvalidParameter(format!(
                "CorClust deserialized c_rs[{idx}] must be finite and non-negative, got {bad}"
            )));
        }
        if let Some((idx, &bad)) = self.c_mat.iter().enumerate().find(|(_, &v)| !v.is_finite()) {
            return Err(KitsuneError::InvalidParameter(format!(
                "CorClust deserialized c_mat[{idx}] must be finite, got {bad}"
            )));
        }
        Ok(())
    }

    /// Number of observations ingested so far.
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.count
    }

    /// Incrementally updates running feature sums, residuals, and outer-product covariance accumulator.
    pub fn update(&mut self, x: &[f64]) -> Result<()> {
        if x.len() != self.n {
            return Err(KitsuneError::InvalidParameter(format!(
                "CorClust expected feature vector of length {}, got {}",
                self.n,
                x.len()
            )));
        }
        if let Some((idx, &bad)) = x.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(KitsuneError::InvalidParameter(format!(
                "CorClust input contains non-finite value {bad} at index {idx}"
            )));
        }
        self.update_unchecked(x);
        Ok(())
    }

    pub(super) fn update_unchecked(&mut self, x: &[f64]) {
        if self.scratch_crt.len() != self.n {
            self.scratch_crt.resize(self.n, 0.0);
        }

        self.count += 1;
        let n_f = self.count as f64;

        for i in 0..self.n {
            let xi = x[i];
            self.c[i] = (self.c[i] + xi).clamp(-f64::MAX, f64::MAX);
            let crt = (xi - self.c[i] / n_f).clamp(-f64::MAX, f64::MAX);
            self.c_rs[i] = (self.c_rs[i] + crt * crt).min(f64::MAX);
            self.scratch_crt[i] = crt;
        }

        let crt_slice = &self.scratch_crt;
        for i in 0..self.n {
            let ci = crt_slice[i];
            let row = &mut self.c_mat[i * self.n..(i + 1) * self.n];
            for j in 0..self.n {
                row[j] = (row[j] + ci * crt_slice[j]).clamp(-f64::MAX, f64::MAX);
            }
        }
    }

    /// Computes the `n × n` pairwise correlation distance matrix
    /// `D[i, j] = max(0, 1 - C[i, j] / sqrt(c_rs[i] * c_rs[j]))`.
    pub fn corr_dist(&self) -> Vec<f64> {
        let n = self.n;
        let mut c_rs_sqrt = vec![0.0; n];
        for i in 0..n {
            c_rs_sqrt[i] = self.c_rs[i].sqrt();
        }

        let mut d_mat = vec![0.0; n * n];
        for i in 0..n {
            let si = c_rs_sqrt[i];
            for j in 0..n {
                let mut denom = si * c_rs_sqrt[j];
                if denom == 0.0 {
                    // Guard against constant-value features (exact parity with corClust.py: 1e-100)
                    denom = 1e-100;
                }
                let mut d = 1.0 - self.c_mat[i * n + j] / denom;
                if d < 0.0 {
                    d = 0.0;
                } else if !d.is_finite() {
                    d = if i == j {
                        0.0
                    } else if d.is_nan() {
                        1.0
                    } else {
                        2.0
                    };
                }
                d_mat[i * n + j] = d;
            }
        }
        d_mat
    }

    /// Partitions the `n` features into clusters each containing at most `max_clust` feature indices.
    ///
    /// Replicates `scipy.cluster.hierarchy.linkage(D[triu_indices(n, 1)], method='single')`
    /// (`mst_single_linkage`) followed by `to_tree(Z)` recursive splitting.
    pub fn cluster(&self, max_clust: usize) -> Vec<Vec<usize>> {
        let n = self.n;
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![vec![0]];
        }

        let max_clust = max_clust.clamp(1, n);
        let d_mat = self.corr_dist();

        // Step 1: Prim's MST starting at vertex 0 (matches SciPy's `mst_single_linkage`)
        let mut merged = vec![false; n];
        let mut dist = vec![f64::INFINITY; n];
        let mut parent = vec![0usize; n];
        let mut cur = 0usize;
        let mut edges = Vec::with_capacity(n - 1);

        for _ in 0..(n - 1) {
            merged[cur] = true;
            let mut best_d = f64::INFINITY;
            let mut best_j = None;

            for j in 0..n {
                if merged[j] {
                    continue;
                }
                let d = if cur < j {
                    d_mat[cur * n + j]
                } else {
                    d_mat[j * n + cur]
                };
                if d < dist[j] {
                    dist[j] = d;
                    parent[j] = cur;
                }
                if dist[j] < best_d || best_j.is_none() {
                    best_d = dist[j];
                    best_j = Some(j);
                }
            }

            let next_j = best_j.expect("unmerged node must exist");
            edges.push((best_d, parent[next_j], next_j));
            cur = next_j;
        }

        // Step 2: Stable sort MST edges by non-decreasing distance
        edges.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Step 3: Build dendrogram tree via Union-Find (matches SciPy's `linkage_from_mst` + `to_tree`)
        let total_nodes = 2 * n - 1;
        let mut uf_parent: Vec<usize> = (0..total_nodes).collect();
        let mut nodes = Vec::with_capacity(total_nodes);
        for _ in 0..n {
            nodes.push(TreeNode {
                left: None,
                right: None,
                count: 1,
            });
        }

        fn find(uf_parent: &mut [usize], mut x: usize) -> usize {
            while uf_parent[x] != x {
                uf_parent[x] = uf_parent[uf_parent[x]];
                x = uf_parent[x];
            }
            x
        }

        for (step, &(_d, u, v)) in edges.iter().enumerate() {
            let cu = find(&mut uf_parent, u);
            let cv = find(&mut uf_parent, v);
            let (left, right) = if cu < cv { (cu, cv) } else { (cv, cu) };
            let new_id = n + step;
            let count = nodes[left].count + nodes[right].count;
            nodes.push(TreeNode {
                left: Some(left),
                right: Some(right),
                count,
            });
            uf_parent[left] = new_id;
            uf_parent[right] = new_id;
        }

        // Step 4: Recursively split clusters exceeding `max_clust` (matches `__breakClust__`)
        let mut clusters = Vec::new();
        Self::break_clust(&nodes, total_nodes - 1, max_clust, &mut clusters);
        clusters
    }

    fn break_clust(
        nodes: &[TreeNode],
        node_idx: usize,
        max_clust: usize,
        out: &mut Vec<Vec<usize>>,
    ) {
        let node = nodes[node_idx];
        if node.count <= max_clust {
            let mut leaves = Vec::with_capacity(node.count);
            Self::pre_order(nodes, node_idx, &mut leaves);
            out.push(leaves);
            return;
        }
        if let (Some(left), Some(right)) = (node.left, node.right) {
            Self::break_clust(nodes, left, max_clust, out);
            Self::break_clust(nodes, right, max_clust, out);
        }
    }

    fn pre_order(nodes: &[TreeNode], node_idx: usize, leaves: &mut Vec<usize>) {
        let node = nodes[node_idx];
        match (node.left, node.right) {
            (None, None) => leaves.push(node_idx),
            (Some(left), Some(right)) => {
                Self::pre_order(nodes, left, leaves);
                Self::pre_order(nodes, right, leaves);
            }
            _ => unreachable!("dendrogram internal node always has two children"),
        }
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for CorClust {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawCorClust {
            n: usize,
            c: Vec<f64>,
            c_rs: Vec<f64>,
            c_mat: Vec<f64>,
            count: usize,
        }
        let raw = RawCorClust::deserialize(deserializer)?;
        let cc = Self {
            n: raw.n,
            c: raw.c,
            c_rs: raw.c_rs,
            c_mat: raw.c_mat,
            count: raw.count,
            scratch_crt: Vec::new(),
        };
        cc.validate().map_err(serde::de::Error::custom)?;
        Ok(cc)
    }
}
