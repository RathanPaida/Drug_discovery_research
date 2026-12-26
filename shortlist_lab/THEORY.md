# Score, turnover and quota under group constraints

The archived paper concerns minimum turnover with one binary eligibility criterion. This extension adds an additive score and studies feasible interventions, with proofs conditional on the supplied labels. These are mathematical derivations, not claims of priority.

## 1. Exact score frontier

Partition a finite pool into G groups. Fix an original set B of size k and eligible set E. A legal list S has size k and satisfies lower and upper group bounds. Write d = k − |S ∩ B| and h = |S ∩ E|. We minimize d and maximize h and the sum of item scores. Maximizing that sum minimizes lost score relative to the fixed baseline, even when the baseline violates a cap. Loss may be negative for an arbitrary baseline.

**Proposition.** Keeping the maximum score for each pair (d,h), then deleting dominated points, gives the entire frontier of objective vectors.

**Proof.** Split each group into four queues by membership in B and E. Sort each queue by decreasing score. For fixed selected counts per queue, exchanging a lower-scoring selected item for a higher-scoring unselected member preserves every count. Hence some optimum takes prefixes. Enumerate these prefixes, retaining only the best local score Wᵢ(u,v,w) for each legal group size u, outsider count v and eligible count w.

Let Dᵢ(t,d,h) be the maximum score on the first i groups using t places, d outsiders and h eligible items. Initialize only D₀(0,0,0) to zero and the remaining cells to negative infinity. The recurrence is

    Dᵢ(t,d,h) = max over u,v,w of Dᵢ₋₁(t−u,d−v,h−w) + Wᵢ(u,v,w).

All invalid indices have value negative infinity. Restricting any feasible selection to group i and the preceding groups gives one candidate on the right. Conversely a maximizing pair combines disjoint selections and preserves every group constraint. Induction proves equality. For t=k any inferior score in the same cell is dominated. Prefix maxima in increasing d and decreasing h remove domination by another cell, including ties. For any requested quota q the smallest d having a finite cell at h≥q recovers minimum turnover. The implementation rounds scores to ten decimal places when testing dominance, not when computing optimal scores.

For C the smaller of k and the maximum cap, sorting and local enumeration cost O(n log n + G(C+1)⁴). Each group has at most (C+1)³ triples. Dense time is O(G(k+1)³(C+1)³) with O((k+1)³) working storage plus input. This is a bounded-list implementation. It is not intended to fill a dense table for k=1,500.

**Nested groups and grades.** Associate each item with a path of containing groups in a rooted hierarchy. Replace the binary hit count with an additive nonnegative integer grade. At each node perform the same maximization over combinations of child states and direct items. Enforce its lower bound only after processing all children. Counts above the upper bound can be pruned immediately. The disjoint-union proof applies at each node. Complexity is pseudopolynomial in the total grade.

## 2. Exact query by overlap and integral flow

Consider upper caps only. For fixed d,h let j = |S ∩ B ∩ E|. The required supplies in order (outsider negative, outsider positive, retained negative, retained positive) are

    m(j) = (d−h+j, h−j, k−d−j, j).

Nonnegativity requires max(0,h−d) ≤ j ≤ min(k−d,h). For each of the 15 nonempty type subsets T impose

    sum over t in T of m_t(j) ≤ sum over g of min(c_g, sum over t in T of n_gt),

where n_gt is the number of available items of type t in group g.

**Proposition.** The remaining integer overlaps form exactly the feasible interval. Within this interval the best score is discretely concave in j.

**Proof.** Count selected items in T by group to get necessity. For sufficiency, send each type's supply from a common source to its node, then through one unit edge per item to its group, then through a capped edge to the sink. For a cut keeping type nodes T on the source side, source arcs contribute the supplies outside T. Each group's cheaper side adds the smaller of its cap and the count of its incoming T edges. Every cut therefore has capacity at least k. Max-flow/min-cut and integrality give a selection. Each inequality is affine in j, proving the interval statement.

Give every item edge cost equal to its negative score. Write V(j) for optimal score. Averaging optimal flows at j−1 and j+1 yields a feasible fractional flow at j with average score. For integral supplies and capacities the network LP admits an integral optimum. Thus 2V(j) ≥ V(j−1)+V(j+1). Adjacent differences are nonincreasing. Binary search comparing neighboring values finds a maximizer, including plateaus, in O(log(k+1)) flow calls per feasible pair for k≥1. The flow returns a witness. Retaining only the best min(k,c_g) edges per group and type is safe by the same exchange argument.

Enumerating at most (k+1)² pairs gives an alternative polynomial reduction with a polynomial min-cost-flow solver. The implementation uses integer weights and NetworkX network simplex. We make no worst-case runtime claim for that particular solver. Arbitrary lower bounds are handled by the dynamic program separately.

## 3. Crossing caps and conflict bounds

Two crossing partitions with upper caps admit a fixed-value integral flow. Supply the left groups through their cap edges, direct one unit edge per item from its left to its right group, and drain each right group through its cap. Integral flows of size k correspond to legal lists, and negative item costs maximize one additive objective. Binary weights give maximum eligibility. An extra independent quota is outside this argument.

For arbitrary pair conflicts, size-k feasibility with constant weights is exactly independent-set decision. Partition the conflict graph into verified cliques. Forgetting inter-clique edges relaxes the constraints to one per block. A valid eligibility upper bound is the smaller of k and the number of cliques containing an eligible vertex. For score take the k largest clique maxima when there are at least k cliques. A feasible list meeting the bound certifies optimality. Ordinary scaffold classes need not be cliques and cannot automatically be used here.

For an arbitrary cover, no positive constant approximation ratio follows. With singleton blocks, k mutually conflicting eligible items and k isolated ineligible items the ceiling is k and the optimum is one. The ratio k is tight for a positive integer optimum. If all eligible items also conflict with all fillers and k≥2, the true optimum can be zero while the relaxation gives k.

## 4. Probabilistic eligibility

Expected hit count is the sum of marginal probabilities even under dependence. Under independent Bernoulli labels the exact fixed-list tail is the sum of coefficients of degree at least q in the product of (1−pᵢ)+pᵢz. For q≥1 failure means at most q−1 hits. Hoeffding gives a sufficient condition for failure probability at most α when expected hits are at least q−1+sqrt(k log(1/α)/2). This may reject feasible lists. The supplied RF scores are proxies. Calibration and independence are unverified, so the biological interpretation is descriptive only.

## 5. Estimation and a finite-population stopping rule

A group census and baseline identities are known. Draw m of G groups uniformly without replacement and reveal all labels in them. N is known total capped capacity. The unknown group contributions to E, A and U are respectively capped eligible count, capped eligible baseline count and eligible outsider count limited by spare capacity after the baseline. Each lies in [0,c]. Multiply sampled means by G, intersect the confidence bands with deterministic limits from observed totals and remaining capped group sizes, and clip the estimates to this intersection. The radius is

    G c sqrt(log(2 × 3 × 5 / 0.05)/(2m)).

Hoeffding for sampling without replacement and the union bound give at least 95% simultaneous coverage for three totals at five fixed looks within one pool. At census the bands collapse. N<k or upper E<q certifies impossibility at the stated confidence level. N≥k and lower E≥q certifies feasibility.

**Sharper test at cap two.** Test the null that untruncated eligible capacity is at least q. Every group contributes 0, 1 or 2. For any null population above q, lower contributions to reach q. Under the same sampled group indices the sum cannot increase. Therefore the worst probability of observing a sum at most x is attained at total q.

For j groups contributing two, q−2j contribute one and G−q+j contribute zero. Enumerate j from max(0,q−G) to floor(q/2). The number T of sampled twos is hypergeometric with G members, j successes and m draws. Conditional on T=t, sampled ones are hypergeometric with G−j members, q−2j successes and m−t draws. Sum the mass of T=t times the conditional probability of at most x−2t ones. Maximize over j. The result is a conservative p-value for the composite null. It is nondecreasing in x. The stored lower confidence endpoint for E is at least the observed integer sum by deterministic clipping, so replacing x by its floor in the archived replay is conservative.

Reject at 0.05/4 at each of four early looks (10%, 25%, 50%, 75% of groups). The union bound controls erroneous early stopping at 5% for a fixed pool and prespecified rule even with dependent looks. Size infeasibility is deterministic. At census resolve the quota exactly. This does not adjust for developing the test after inspecting the first results or simultaneous use across pools. Group sampling need not save an equal percentage of compound evaluations. Future, ungenerated pools are outside the guarantee.

## 6. Prior work and claim boundaries

- [Edmonds](https://doi.org/10.1007/BF01584082) supplies greedy rank structure. [Gorski, Klamroth and Sudhoff](https://arxiv.org/pdf/2108.00709), problem BBMP and Theorem 5.3, consider one general and one binary objective. Complement retention and eligibility to place the old two counts inside this framework. Their discussion on page 18 cites Seipp's earlier three-criterion uniform-matroid setting with two binary costs. Removing the caps recovers that objective pattern.
- [Lendl, Peis and Timmermans](https://arxiv.org/pdf/1907.04741), Theorem 1, reduce overlap inequalities on two bases to weighted matroid intersection. Theorem 2 gives sufficient conditions for the weighted pair. Theorem 3 computes exact intersection cardinality optima across cardinalities. Fixing the second basis to B handles a retention slice. Requiring full intersection of a capacity matroid and a type-quota matroid handles weighted selection at fixed type counts. Theorem 4 connects recoverable polymatroids to flow. The explicit overlap reduction does not establish that no equivalent construction exists.
- [Fukuda et al.](https://doi.org/10.1007/s10107-026-02393-7) give broader discrete-convex context. Network integrality and parametric concavity already explain the overlap property. Priority needs further review, including Seipp's thesis and multiobjective flow literature. The old formula is not being claimed as a new general theorem.
- [Chakraborty et al.](https://proceedings.neurips.cc/paper_files/paper/2022/hash/974309ef51ebd89034adc64a57e304f2-Abstract-Conference.html) address closest fair rankings. The weak top-k implementation takes mandatory earliest entries then fills by order within caps. Upper caps alone give partition greedy. [Wei et al.](https://doi.org/10.1145/3514221.3517865) use proportionate fairness. Our binary all-prefix comparator solves that objective by stable interleaving. Removing a within-group inversion preserves prefix counts. Appending position i incurs one inversion per earlier original position still unused. This is an independent objective implementation. Weak top-k and all-prefix constraints differ.
- [OPDiv 0.1.0](https://pypi.org/project/opdiv/0.1.0/) ran directly. Maximizing mean score at fixed k is equivalent to maximizing total score. The reference MILP uses the same graph. The clique bound relaxes that graph alone.
