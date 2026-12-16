# MGSC architecture

[MGSC](../mgsc/model.py) uses the preceding 30 days to forecast next-day counts
for each category in each 1.5 km cell. It also predicts counts on nested 3 km
and 6 km grids. The public point forecast is the mean of the 1.5 km distribution.

## Daily features and graph experts

The [data loader](../mgsc/data.py) groups fine cells into parents. MGSC sums
counts before applying $\log(1+x)$, averages observed local features and
weights static features by valid cell area. The [fusion layer](../mgsc/fusion.py)
uses ST-HHOL's Hypergraph1 method to combine counts with local, citywide and
static features and their observation masks. Category-specific gates weight
the external fields. Each cell and category gets a 16-dimensional state per day.

Each scale has its own [four graph experts](../mgsc/spatial.py).

| Expert | Prior |
| --- | --- |
| Geography | Gaussian similarities to up to eight grid landmarks chosen by farthest-point sampling |
| Points of interest | Density profiles across point-of-interest types |
| Socioeconomics | Population density, unemployment, median household income and education |
| History | Mean log-transformed counts by weekday and category, fixed from the 30 days before the first training target |

Each expert combines a fixed graph within each category and a learned rank-16
graph across cells and categories. The learned branch starts with weight 0.8.
The oldest 23 days share one parameter group and each of the last seven days
has its own. A softmax gate combines the four messages using the local state
and its cosine similarity to each message.

## Cross-scale exchange

Let $H_0,H_1,H_2$ be the daily graph outputs from fine to coarse. At boundary
$i$, $P_i$ averages child states weighted by the number of fine cells they
represent, and $U_i$ copies a parent state to each child. The
[two sweeps](../mgsc/model.py) give

$$
\begin{aligned}
Z_0 &= H_0 + 0.2 U_0 H_1 + 0.04 U_0 U_1 H_2 \\
Z_1 &= H_1 + 0.8 P_0 H_0 + 0.2 U_1 H_2 \\
Z_2 &= H_2 + 0.8 P_1 H_1 + 0.64 P_1 P_0 H_0 .
\end{aligned}
$$

The downward sweep starts from the original coarse state so that a child's
upward message cannot immediately return to it.

## Temporal encoding and count distribution

A [shared Transformer](../mgsc/temporal_readout.py) processes each 30-day
sequence with learned position embeddings, one layer and two attention heads.
A category-specific projection maps the flattened sequence to 64 features.
MGSC combines them with the target-day context described in the
[data guide](data.md).

Each scale and category has a [count head](../mgsc/objectives.py) with
structural-zero probability $q$, softmax weights $w_k$ and positive rates $r_k$.
The eight-component Poisson mixture gives

$$
\begin{aligned}
p(y) &= q\,\mathbf{1}_{y=0} + (1-q)\sum_{k=1}^{8} w_k \frac{e^{-r_k}r_k^y}{y!}, \\
\mu &= (1-q)\sum_{k=1}^{8} w_k r_k .
\end{aligned}
$$

## Training objective

The [loss](../mgsc/objectives.py) averages over dates, cells and categories,
including zeros. Let $y_i$ be the true counts at scale $i$ and $S_i$ sum child
counts into their parents. The fine scale uses $s_0=1$. Each coarser scale
uses its category-wise mean count over training days and cells, floored at one.

$$
\begin{aligned}
D_i &= \operatorname{mean}\left[\left(\frac{\mu_i-y_i}{s_i}\right)^2 - \gamma \log p_i(y_i)\right], \\
C_i &= \operatorname{mean}\left[\left(\frac{S_i\mu_i-\mu_{i+1}}{s_{i+1}}\right)^2\right], \\
\mathcal{L} &= D_0 + \frac{\lambda}{2}(D_1+D_2) + \frac{\eta}{2}(C_0+C_1).
\end{aligned}
$$

The [default weights](../config.json) are $\gamma=0.25$ for negative log
likelihood, $\lambda=0.1$ for coarser-scale supervision and $\eta=0.1$ for
consistency. The consistency term sends gradients to both adjacent heads.
