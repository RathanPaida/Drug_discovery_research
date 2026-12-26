# Claim audit

The earlier replacement formula is a corollary. It cannot carry a claim of mathematical priority. The paper's main question concerns randomized measurements before the labels are visible.

## Gorski, Klamroth and Sudhoff

Read [the preprint](https://arxiv.org/pdf/2108.00709), version 3, pages 8–12, using its theorem numbering. Let the ground set be all items, and truncate the upper-cap partition matroid at k. Assume its rank is k. B is the original list of length k, which need not itself be a basis. E denotes eligible items.

| Source step | Substitution and consequence |
| --- | --- |
| Binary objective and primary weights | Cost is one outside B and zero inside. Binary cost is zero on E and one elsewhere. Both are additive. |
| Classes Xi and Si | The green count i is exactly the hit count. Si minimizes replacements among bases with i hits. No claim that every i from zero through k is possible. |
| Theorem 4.2 | A minimum swap from a cost-optimal basis of level i−1 gives an optimum at feasible level i. Replacing one item increases the primary objective by at most one here. |
| Corollary 4.3 | Intermediate hit levels between attainable endpoints have no gaps. |
| Theorems 4.6 and 4.7 | Increasing swap costs give a convex sequence and a strictly increasing tail after the first positive increment. Positive costs here must equal one. The short-interval edge cases follow directly from the single swap. |
| Greedy endpoint calculation | Order by both flags, baseline only, eligible only, then neither. The baseline count reaches r(B). The sum of baseline and hit counts is D = r(B intersection E) + r(B union E), since the first and third prefixes saturate their ranks. Swapping the middle classes gives the max-hit endpoint r(E). |
| Result | For quotas through D−r(B), the first endpoint is optimal. For higher quotas up to r(E), each extra hit costs exactly one because x+h cannot exceed D. Hence minimum replacements equal max(k−r(B), k+q−D). |

This also proves why the exchange comparison is appropriate. We implemented the partition specialization, without claiming to reproduce the authors' general implementation.

## Lendl, Peis and Timmermans

In [the preprint](https://arxiv.org/pdf/1907.04741) use their common ground set for both matroids. The first is the truncated partition matroid above. The second has every eligible item as a coloop and every other item as a loop. Its unique basis is E, even when its rank differs from k. Give the first basis the outside-B cost and the second zero cost.

1. The cardinality of the intersection is exactly the hit count on the selected first basis.
2. Their lower-bound problem with intersection at least q is precisely minimum turnover with a quota. Theorem 1 covers this problem via weighted matroid intersection.
3. The equality problem with intersection equal to h is the corresponding fixed-hit turnover query. Theorem 3 treats exact intersection size.
4. The reduction supplies a general algorithm. Evaluating the two greedy endpoints and using the swap path supplies the short value expression. The expression need not appear verbatim to be implied by earlier results.

Neither substitution by itself gives the sequential inspection rule. These comparisons also do not establish priority for the score-constrained flow computation.

## Statistical context and remaining priority risk

[Lan and DeMets](https://doi.org/10.1093/biomet/70.3.659) establish the broader spending approach. [Exact sequential binomial design](https://search.r-project.org/CRAN/refmans/BinGSD/html/exactdesign.html) also uses discrete boundary search. [Waudby-Smith and Ramdas](https://proceedings.neurips.cc/paper/2020/hash/e96c7de8f6390b1e6c71556e4e0a4959-Abstract.html) address uncertainty in sampling without replacement. These precedents rule out generic novelty claims for repeated looks, spending or stopping on finite populations. The narrower contribution evaluated here combines a fixed feasible witness, independent whole-group arrival times, exact maximization over hit compositions, and extension to intersecting upper caps. Certification at this one design can even use unequal Bonferroni spending. The exhaustive cutoff frontier and limit on power are restricted to their stated information and design classes. The literature check was targeted, not an exhaustive priority review.
