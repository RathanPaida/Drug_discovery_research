"""Build a new anonymous manuscript without changing the prior draft or any run."""
from pathlib import Path
import shutil,json,re
from prepare import ROOT,OUT,HERE

orig=ROOT/'paper/ieee_tnk1_reviewed'
dest=ROOT/'paper/ieee_shortlist_updated'
dest.mkdir(exist_ok=True)
(dest/'figures').mkdir(exist_ok=True)
for f in (orig/'figures').glob('*.pdf'):shutil.copyfile(f,dest/'figures'/f.name)
shutil.copyfile(OUT/'overview.pdf',dest/'figures/overview.pdf')
def read(f):return f.read_text(encoding='utf-8')
def save(name,s):(dest/name).write_text(s,encoding='utf-8')
def between(s,a,b):return s.split(a,1)[1].split(b,1)[0]
def replace_block(s,a,b,body):
    assert a in s and b in s
    start=s.index(a)
    stop=s.index(b,start+len(a))
    return s[:start]+body+'\n'+s[stop:]

m=read(orig/'main.tex')
m=replace_block(m,r'\title{',r'\author{',r'''\title{When Can Reranking Repair a Molecular Shortlist?\\Score, Diversity and Measured Activity Across Kinase Targets}''')
m=m.replace('Shortlist Bounds for TNK1-Directed Molecular Generation','Repairing Molecular Shortlists')
m=replace_block(m,r'\begin{abstract}',r'\end{abstract}',r'''\begin{abstract}
A molecular library can contain many active compounds yet fail to support a diverse shortlist. We distinguish the number of hits in the pool, the maximum compatible with group caps and the number recovered by a ranking. We derive an exact score frontier for fixed-size lists and a sampling test for early detection of infeasibility. Across 40 kinase targets and five scaffold holdouts, only two of 200 primary top-20 lists missed a quota of 15 measured hits. Both were repairable with label knowledge. In an exploratory 60-entry acquisition comparison, selecting across scaffolds reduced infeasibility from 15.5\% to 1.5\% at a $\mathrm{pIC}_{50}$ threshold of seven. At nine, infeasibility increased from 93.0\% to 96.0\%. In five of 15 external assay tasks, too few actives existed to reach the quota under any ranking. A separate TNK1 generation study illustrates how predicted selectivity can remain insufficient despite reward improvement. No TNK1 inhibitor was experimentally validated.''')
m=m.replace('We study this problem in a computational campaign',r'''We first study this distinction on retrospective kinase measurements with labels hidden during ranking. We then examine acquisition policies and external screening tasks. An oracle that sees the labels supplies an upper bound on what reranking could achieve. The difference between this bound and an actual list measures headroom, without implying that a deployable algorithm could identify all the hits.

Our companion case study is a computational campaign''')
m=replace_block(m,'Our contribution is a retrospective audit.',r'\section{A Shortlist',r'''Our contribution is an audit that quantifies the tradeoff among replacements, retained score and hit count. We give two exact computations, compare their objectives with constrained ranking and pairwise exclusion, and identify a dependence of feasibility on the activity threshold in retrospectively sampled libraries. We also investigate whether partial group labels can establish infeasibility before a full census. The underlying binary matroid problem has established precedents. We claim no priority for its general solution.''')
m=m.replace(r'\section{Study Design}',r'''\input{multitarget}
\section{TNK1 Generation Study Design}''')
save('main.tex',m)
s=read(HERE/'supplement.tex')
theory=between(s,r'\section{Score-aware selection}',r'\begin{figure*}').replace(r'\cite{gor,len}',r'\cite{gorski,lendl}')
theory=theory.replace('For each of 600 ranker-fixed grouping folds the projection onto minimum turnover agreed with the old bound at all 21 quotas.',r'''For each group, sort the four baseline--eligibility classes by score. Let $W_i(u,v,w)$ be the best total of legal prefixes in group $i$ with size $u$, outsider count $v$ and eligible count $w$. If $D_i$ denotes the best score after processing the first $i$ groups, then
\begin{multline}
D_i(t,d,h)=\max_{u,v,w}\{W_i(u,v,w)\\
+D_{i-1}(t-u,d-v,h-w)\}.
\end{multline}
Only $D_0(0,0,0)=0$ is initially finite. Every feasible prefix union admits this decomposition, and disjointness permits every compatible union. Thus induction proves optimality. Removing dominated cells at $t=k$ yields the frontier. The smallest $d$ with a finite cell for $h\ge q$ recovers minimum turnover. For $C=\min(k,\max_g c_g)$, dense merging uses $O(G(k+1)^3(C+1)^3)$ time after local enumeration and $O((k+1)^3)$ working space. Lower bounds restrict the local prefix totals. A hierarchy of nested groups can be processed by the same merge over siblings, enforcing parent bounds after combination. Replacing hits by integer grades gives pseudopolynomial dependence on the grade sum.''')
flow=between(s,'For an alternative single-cell query','On the 199 size-feasible')
figure=between(s,r'\begin{figure*}',r'\end{figure*}').replace('../runs/shortlist_lab/overview.pdf','figures/overview.pdf')
study=between(s,r'\section{Evaluation design}',r'\section{Score-aware selection}')
study=study.replace('We compared random forests, extremely randomized trees and five-neighbor ranking.',r'''Each model used 1,024-bit radius-two Morgan fingerprints \cite{rogers}. We compared random forests \cite{breiman}, extremely randomized trees \cite{geurts} and five-neighbor Tanimoto ranking. Each forest used 48 trees with a minimum of two entries per leaf. The groups were stored scaffolds, generic frameworks and Butina clusters at similarity 0.55. Only stored scaffolds determined the holdout. We crossed caps 1, 2 and 4 with quotas 10, 15 and 18. Each target used seeds 42, 101, 202, 303 and 404. We collapsed repeated connectivity keys within targets by median activity and excluded inconsistent scaffold assignments.''')
study=study.replace(r'\section{Full pools and acquisition}',r'\subsection{Full pools and acquisition}').replace(r'\section{External assay evaluation}',r'\subsection{External assay evaluation}')
study=study.replace('A separate forest per task',r'Fifteen tasks represent assay endpoints rather than fifteen independent kinase targets. A separate forest per task')
comparisons=between(s,'On the 199 size-feasible',r'\section{Forecasting and intervention}').replace(r'\cite{op}',r'\cite{opdiv}')
forecast=between(s,r'\section{Forecasting and intervention}',r'\section{Interpretation}')
forecast=forecast.replace('Library-restricted GRU and transformer draws',r'''\subsection{Library-restricted generation}
For each kinase split, we fitted two character-level autoregressive language models to training actives, one gated recurrent unit (GRU) and one causal transformer with four attention heads. Both used width 48, 48 updates and batches of 32. Length-normalized log likelihoods and shared Gumbel draws at temperature 0.20 selected 60 distinct test molecules. Because the sampling universe is fixed, measured labels are available for evaluation. Library-restricted GRU and transformer draws''').split('Separately, a short')[0]
comparisons=comparisons.replace('On the 199 size-feasible','Across 600 RF folds and grouping definitions the projection matched the original bound for all 12,600 quota queries. On the 199 size-feasible')
save('multitarget.tex',r'''\subsection{Score-aware frontier}'''+theory+'\nFor an alternative single-cell query '+flow+r'''
In 200 independent small-instance checks with three to nine items, direct enumeration and overlap flow agreed on all 4,829 queried cells, including 386 feasible ones. This derivation uses classical integral flow and concavity. Earlier three-objective work on uniform matroids is discussed in \cite{gorski}.

\section{Measured-Label Benchmark}
'''+study+r'''
\begin{figure*}'''+figure+r'''\end{figure*}
\subsection{Objective-matched algorithm comparisons}
We rounded scores to units of $10^{-5}$ for solver comparisons. For the oracle comparison we first fixed the least turnover that attained the smaller of the requested quota and the ceiling, then maximized score. The dynamic program computed all cells. The flow solver was given the selected hit count. The integer program required at least the quota at fixed turnover.

On the 199 size-feasible'''+comparisons.replace('On the 199 size-feasible','').replace('the original bound','Theorem~\\ref{thm:main}').replace('Across 600 RF folds and grouping definitions the projection matched Theorem~\\ref{thm:main} for all 12,600 quota queries. ','')+r'''
The frontier projection matched Theorem~\ref{thm:main} for all 12,600 queries across 600 random-forest folds and grouping definitions. Under upper caps alone, the closest weak top-$k$ procedure \cite{chakra} and partition greedy agreed. We separately solved the binary all-prefix proportional objective \cite{wei} by interleaving two stable subsequences, identifying membership in the most frequent scaffold as one group. These implementations address different fairness constraints. The pairwise comparison instead used 2,048-bit radius-two fingerprints with conflicts above Tanimoto similarity 0.55. A verified clique cover is necessary for the reported relaxation. A scaffold class need not be a clique.

A two-partition flow using one item edge between a scaffold and a cluster met the measured quota in 190 of 200 trials. A separate expected-hit constraint on predicted probabilities returned 192 lists, of which 175 met quota. A sufficient Hoeffding condition under independent Bernoulli outcomes, $\sum p_i\ge q-1+\sqrt{k\log(10)/2}$, returned 139 lists, all meeting quota. Forest scores are uncalibrated proxies here. These frequencies cannot validate an independence assumption.

\subsection{Forecasting from sampled groups}
'''+forecast)
save('rank.tex',read(orig/'rank.tex'))
save('extensions.tex',read(orig/'extensions.tex').replace(r'\section{Replication and Computational Cost}',r'\section{TNK1 Replication and Computational Cost}'))
r=read(orig/'results.tex').replace(r'\section{Results}',r'\section{TNK1 Case Study Results}')
r=r.replace(r'\section{Discussion}',r'''\input{followup}
\section{Discussion}
The kinase comparison suggests that diversity can preserve quota feasibility when many hits share a scaffold. At high thresholds the balance can reverse as the pool runs out of hits. These exploratory comparisons share target labels and ranking models. The external scarcity result depends on the requested quota. The stopping test was devised after inspecting the first analysis and calls for prospectively specified replication.
''')
r=r.replace('No synthetic routes, docking evidence or experimental measurements were obtained for this pool.', 'The follow-up supplies computational hypotheses only. No synthesis or experimental activity measurement was performed on the proposed compounds.')
r=replace_block(r,r'\section{Conclusion}',r'\section*{Data and Code',r'''\section{Conclusion}
The score frontier separates loss due to turnover, ranking and pool composition. In the primary benchmark most lists already satisfied the quota, limiting inference about failure. In the smaller acquisition experiment, scaffold round robin preserved list feasibility at moderate thresholds but lost that advantage at the strictest threshold. A fixed protocol on additional assays is the next test of this observation. No scored TNK1 structure reached the original predicted selectivity margin.''')
r=r.replace('The accompanying package includes anonymous group counts, an implementation of the bound, a brute-force verifier, integer-program checks, aggregate results and plotting code.', 'The companion research archive includes algorithms, aggregate tables and verification code. The external study uses the public LIT-PCBA AVE release.')
save('results.tex',r)
save('followup.tex',r'''\section{Exploratory TNK1 Follow-up}
\subsection{Capacity-aware policy pilot}
Five matched seeds compared standard DAP and a capacity bonus at 32 updates of 64 samples each, with fixed final uncertainty penalty, no replay and a common starting prior. The intervention combined 75\% of the original reward with 25\% of a unit bonus for each new canonical identity with reward at least 0.20 that increased eligible capacity at cap two. For each policy a fresh counter evaluated 512 draws under the unchanged scorer. Mean counts were 43.6 for the prior, 46.4 for standard DAP and 47.0 with the bonus. Paired differences were $+2,+1,-3,-1,+4$. The cap rarely constrained these draws. The pilot is distinct from the 1,000-update generator replications and measures a model-derived objective.

\subsection{Structural and synthesis checks}
We examined the 84 distinct qualifying connectivity keys from the three exploratory shortlists. AutoDock Vina \cite{vina} used a rigid AlphaFold model \cite{af} of residues 116--377, two random seeds and three reference compounds. For 77 candidates the two top poses differed by at most 2~\AA{} in the receptor frame. None of the three references met the project's 3.5~\AA{} proximity criterion for residues 194--202 on either run. Changing neutral carboxylic acids to carboxylates altered the number of proximity passes for 22 of 61 candidates. We therefore do not classify hits by this distance.

OpenMM \cite{openmm} supplied two short implicit-solvent trajectories each for five selected candidates and dasatinib. Each comprised 10~ps relaxation and 20~ps sampled dynamics. We used ff14SB for protein and OpenFF 2.3.0 for ligands. All five candidates had less favorable single-trajectory endpoint scores than the reference in both comparisons. Sampling was short, entropy was omitted, and no converged binding free energy was obtained.

AiZynthFinder \cite{aiz} returned at least one proposal passing a stock, score and reaction-graph consistency check for 77 of 84 candidates. Eight of 84 target keys also matched the historical ZINC stock. Template replay checks only graph consistency. It cannot demonstrate experimental feasibility, current availability or chemical novelty.''')
refs=read(orig/'references.tex')+'\n'+r'''\bibitem{lit} V.-K. Tran-Nguyen, C. Jacquemard, and D. Rognan, LIT-PCBA: An unbiased data set for machine learning and virtual screening, \emph{J. Chem. Inf. Model.}, 2020, doi: 10.1021/acs.jcim.0c00155.
\bibitem{chakra} D. Chakraborty \emph{et al.}, Fair rank aggregation, in \emph{Proc. NeurIPS}, 2022.
\bibitem{wei} D. Wei \emph{et al.}, Rank aggregation with proportionate fairness, in \emph{Proc. SIGMOD}, 2022, doi: 10.1145/3514221.3517865.
\bibitem{vina} J. Eberhardt \emph{et al.}, AutoDock Vina 1.2.0: New docking methods, expanded force field, and Python bindings, \emph{J. Chem. Inf. Model.}, 2021, doi: 10.1021/acs.jcim.1c00203.
\bibitem{af} M. Varadi \emph{et al.}, AlphaFold Protein Structure Database: Massively expanding the structural coverage of protein-sequence space with high-accuracy models, \emph{Nucleic Acids Res.}, 2022, doi: 10.1093/nar/gkab1061.
\bibitem{openmm} P. Eastman \emph{et al.}, OpenMM 8: Molecular dynamics simulation with machine learning potentials, \emph{J. Phys. Chem. B}, 2024, doi: 10.1021/acs.jpcb.3c06662.
\bibitem{aiz} S. Genheden \emph{et al.}, AiZynthFinder: A fast, robust and flexible open-source software for retrosynthetic planning, \emph{J. Cheminformatics}, 2020, doi: 10.1186/s13321-020-00472-1.'''
bib=dict(re.findall(r'^\\bibitem\{([^}]+)\} (.*)$',refs,re.M))
def expand(s):
    return re.sub(r'\\input\{(\w+)\}',lambda x:'' if x[1]=='references' else expand(read(dest/(x[1]+'.tex'))),s)
keys=list(dict.fromkeys(','.join(re.findall(r'\\cite\{([^}]+)\}',expand(m))).split(',')))
assert len(keys)==len(bib)==32 and set(keys)==set(bib)
save('references.tex','\\begin{thebibliography}{99}\n'+''.join('\\bibitem{'+k+'} '+bib[k]+'\n' for k in keys)+'\\end{thebibliography}\n')
print(dest,len(keys))
