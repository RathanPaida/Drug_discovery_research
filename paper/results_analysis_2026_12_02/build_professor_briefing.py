"""Build the professor briefing (DOCX) from an inline structured source.

Reads nothing from the training pipeline and writes nothing into runs/.
Verified figures come from audit_local/verified_metrics.json; Cycle-03 figures
are transcribed from docs/reports/RUN_REPORT_CYCLE03_HPC.md and are labelled as such.
"""
from pathlib import Path
import json
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
V = json.loads((ROOT / 'audit_local' / 'verified_metrics.json').read_text(encoding='utf-8'))

TITLE = 'TNK1 Discovery Programme: Status, Results and Decisions Required'
SUBTITLE = ('Briefing for Prof. — prepared 3 December 2026 by Rathan Paida. '
            'Covers all work to date, what the results do and do not support, '
            'what remains, and four decisions needed before the next campaign.')


def build(items, out_name, title, subtitle):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
    sec.top_margin = sec.bottom_margin = Inches(0.72)
    sec.left_margin = sec.right_margin = Inches(0.8)
    sec.footer_distance = Inches(0.32)
    for name in ['Normal', 'Title', 'Heading 1', 'Heading 2', 'Caption',
                 'List Bullet', 'List Number']:
        st = doc.styles[name]
        st.font.name = 'Times New Roman'
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.line_spacing = 1.06
    doc.styles['Normal'].font.size = Pt(10.5)
    doc.styles['Title'].font.size = Pt(18)
    doc.styles['Title'].font.bold = True
    doc.styles['Title'].paragraph_format.space_after = Pt(4)
    doc.styles['Heading 1'].font.size = Pt(12.5)
    doc.styles['Heading 1'].font.bold = True
    doc.styles['Heading 1'].paragraph_format.space_before = Pt(11)
    doc.styles['Heading 2'].font.size = Pt(11)
    doc.styles['Heading 2'].font.bold = True
    doc.styles['Heading 2'].paragraph_format.space_before = Pt(7)
    doc.styles['Caption'].font.size = Pt(8.6)
    doc.styles['Caption'].font.italic = False
    doc.styles['List Bullet'].font.size = Pt(10.5)
    doc.styles['List Number'].font.size = Pt(10.5)

    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement('w:fldSimple'); fld.set(qn('w:instr'), 'PAGE')
    footer._p.append(fld)
    doc.core_properties.title = title
    doc.core_properties.author = 'Rathan Paida'
    doc.core_properties.subject = 'TNK1 programme status briefing'

    def para(text, style=None, justify=True):
        p = doc.add_paragraph(text, style)
        if style is None and justify:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        return p

    def shade(cell, fill):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), fill); tcPr.append(shd)

    def table(item):
        cap = para(item['caption'], 'Caption')
        cap.paragraph_format.keep_with_next = True
        heads = item['headers']
        t = doc.add_table(rows=1, cols=len(heads))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        widths = item.get('widths', [6.67 / len(heads)] * len(heads))
        for c, w in zip(t.columns, widths):
            c.width = Inches(w)
        for c, w, s in zip(t.rows[0].cells, widths, heads):
            c.width = Inches(w); c.text = s
        for row in item['rows']:
            cells = t.add_row().cells
            for c, w, s in zip(cells, widths, row):
                c.width = Inches(w); c.text = str(s)
        for i, row in enumerate(t.rows):
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement('w:cantSplit'))
            if i == 0:
                trPr.append(OxmlElement('w:tblHeader'))
            for c in row.cells:
                c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                tcPr = c._tc.get_or_add_tcPr()
                mar = OxmlElement('w:tcMar')
                for edge in ['top', 'bottom', 'left', 'right']:
                    e = OxmlElement('w:' + edge)
                    e.set(qn('w:w'), '70'); e.set(qn('w:type'), 'dxa'); mar.append(e)
                tcPr.append(mar)
                if i == 0:
                    shade(c, 'E8EDF2')
                for p in c.paragraphs:
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.line_spacing = 1.0
                    for run in p.runs:
                        run.font.size = Pt(item.get('font_size', 8.8))
                        run.font.bold = (i == 0)
        borders = OxmlElement('w:tblBorders')
        for edge in ['top', 'bottom', 'insideH']:
            b = OxmlElement('w:' + edge)
            b.set(qn('w:val'), 'single'); b.set(qn('w:sz'), '4')
            b.set(qn('w:color'), 'BAC3CC'); borders.append(b)
        t._tbl.tblPr.append(borders)
        if item.get('note'):
            p = para(item['note'], 'Caption')
            p.paragraph_format.space_before = Pt(3)

    for item in items:
        k = item['kind']
        if k == 'title':
            para(item['text'], 'Title')
        elif k == 'subtitle':
            p = para(item['text'])
            for run in p.runs:
                run.font.size = Pt(9.8); run.font.italic = True
        elif k == 'h1':
            doc.add_heading(item['text'], 1)
        elif k == 'h2':
            doc.add_heading(item['text'], 2)
        elif k == 'p':
            para(item['text'])
        elif k == 'bullet':
            para(item['text'], 'List Bullet')
        elif k == 'number':
            para(item['text'], 'List Number')
        elif k == 'table':
            table(item)
        elif k == 'pagebreak':
            doc.add_page_break()
        elif k == 'figure':
            p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(str(ROOT / item['path']),
                                    width=Inches(item.get('width', 6.3)))
            para(item['caption'], 'Caption')
        else:
            raise ValueError(k)

    out = REPO / out_name
    doc.save(out)
    return out, doc


ITEMS = [
 {'kind':'title','text':TITLE},
 {'kind':'subtitle','text':SUBTITLE},

 {'kind':'h1','text':'1  Bottom line'},
 {'kind':'p','text':'The programme has produced a defensible methodological result and a large, '
  'internally consistent body of computational evidence. It has not produced a validated selective '
  'TNK1 inhibitor, and on the current evidence it cannot claim one. The honest output available now '
  'is a methods paper about predictive reliability and reward alignment in low-data molecular design, '
  'for which a complete draft exists and is attached.'},
 {'kind':'p','text':'Two findings drive that paper. First, on the directly re-audited target data a '
  'Morgan-count random forest outperforms the deep ensemble that the generative reward is built on, '
  'in every one of five paired folds. Second, the generator raises its internal reward 7.28-fold while '
  'the molecules it produces fail the pipeline’s own absolute selectivity criterion entirely. The '
  'reward improved; the scientific requirement was not met. Those two facts together are the paper.'},
 {'kind':'p','text':'The practical blocker today is that the cluster is unreachable from the lab '
  'machine, so the status of the corrected run chain submitted on 1 December is unknown. That chain '
  'contains the five re-run reinforcement-learning objectives that would complete the eight-algorithm '
  'comparison. Until it is confirmed, the generative half of the study has three valid arms, not eight.'},
 {'kind':'table','caption':'Table 1. Programme status at a glance, 3 December 2026.',
  'headers':['Component','Status','Consequence'],
  'rows':[
   ['Data curation and partitioning','Complete, re-verified','172 exact TNK1 measurements; zero dev/test key or scaffold overlap'],
   ['Predictor benchmarking','Complete, re-verified on v3','Random forest is the strongest predictor; ensemble is the weakest'],
   ['Uncertainty and calibration','Complete, re-verified','Calibration fixes coverage, not error ranking'],
   ['Model zoo, stacking, transfer, ablation','Complete, reported only','Raw v4 tables are on the cluster; not yet independently recomputed'],
   ['Reinforcement learning (8 objectives)','3 of 8 valid','5 corrected re-runs queued 1 Dec; completion unconfirmed'],
   ['Candidate generation','3,000 molecules, 2 valid sets','Novel and diverse, but zero meet the selectivity threshold'],
   ['Docking, routes, registry novelty','Not started','Blocked on a decision, not on compute'],
   ['Wet-lab validation','Not started','No experimental activity data exists for any candidate'],
   ['Manuscript','Complete draft, v3-scoped','Attached; ready for your review'],
  ],'note':'Re-verified means recomputed from raw per-row artifacts with recorded input hashes. Reported means transcribed from the campaign report pending that recomputation.',
  'widths':[2.05,1.5,3.12]},

 {'kind':'h1','text':'2  What has been done'},
 {'kind':'p','text':'The work spans the whole design stack rather than one layer, which is its main '
  'claim to novelty as a study. Every layer below was run under one protocol, on one target, with the '
  'same data partitions.'},
 {'kind':'table','caption':'Table 2. Work completed across the pipeline.',
  'headers':['Layer','Scale of evaluation'],
  'rows':[
   ['Dataset','1,103,498 measurement rows, 448 kinase targets, 331,620 distinct compounds'],
   ['TNK1 evidence base','380 compounds: 172 exact (105 IC50, 67 Kd) and 208 censored'],
   ['Partition','304 development / 76 test compound keys = 127 / 45 exact rows, scaffold-split'],
   ['Predictor families','26 models, 50 evaluations each, with per-model uncertainty metrics'],
   ['Ensembling','26 candidate members against 12 stacking combiners, discrete super learner'],
   ['Paired critic benchmark','4 model classes on 5 matched outer folds, identical rows'],
   ['Uncertainty quality','Error ranking, coverage, ECE, sharpness; raw, temperature-scaled, MC-dropout'],
   ['Pretraining','8-arm ablation ladder (A0 scratch to A7 full recipe)'],
   ['Fine-tuning','10 strategies, 5 folds, Holm-adjusted multiple comparison'],
   ['Donor selection','466 candidate donor kinases screened, 339 judged, 140 strongly correlated'],
   ['Generative objectives','8 reinforcement-learning algorithms, identical reward, seed and budget'],
   ['Candidate output','2 valid sets of 1,500 molecules with full per-molecule reward decomposition'],
   ['Replication','Two independent data freezes (v3, v4) with the headline ordering preserved'],
   ['Compute','66.8 h of stage wall-clock over 61 cluster jobs, full provenance recorded'],
  ],'note':'',
  'widths':[1.68,4.99]},

 {'kind':'pagebreak'},
 {'kind':'h1','text':'3  Results that have been independently re-verified'},
 {'kind':'p','text':'The figures in this section were recomputed on 2 December from the archived raw '
  'per-row prediction tables, with SHA256 hashes recorded for every input. Per-fold recomputation '
  'matched the saved summaries to within floating-point tolerance, so the stored results are arithmetically '
  'sound. This is the v3 data freeze.'},
 {'kind':'h2','text':'3.1  The reward’s predictor is the weakest predictor measured'},
 {'kind':'table','caption':'Table 3. Paired development results, five matched outer folds, 127 exact rows.',
  'headers':['Model','Mean fold RMSE','Mean fold Spearman','Folds better than ensemble (RMSE)'],
  'rows':[
   ['Random forest','0.675','0.686','5 of 5'],
   ['Gradient-boosted trees','0.696','0.683','5 of 5'],
   ['Nearest neighbours','0.793','0.589','5 of 5'],
   ['Deep ensemble (reward critic)','0.954','0.501','—'],
  ],'note':'Errors in pActivity units. The random forest reduces mean fold RMSE by 0.279 units, or 29.2%.',
  'widths':[2.3,1.4,1.4,1.57]},
 {'kind':'p','text':'The direction is unanimous, but it must be stated with the right strength. With five '
  'paired folds, the exact two-sided Wilcoxon test cannot return a p-value below 0.0625 even when every '
  'fold agrees, and that is what it returns (0.0625 for RMSE, 0.125 for Spearman). The correct claim is '
  'consistent numerical superiority in the observed partitions, not statistical significance at the 0.05 '
  'level. A per-row test gives p = 0.00086 but the rows share scaffolds and training folds, so it is '
  'exploratory. On the separate 45-row held-out set the tuned forest reaches RMSE 0.439 and Spearman 0.628, '
  'against 0.672 and 0.176 for the production ensemble.'},
 {'kind':'h2','text':'3.2  Calibration improved coverage and nothing else'},
 {'kind':'table','caption':'Table 4. Uncertainty diagnostics on the fixed 45-row held-out set.',
  'headers':['Predictor','RMSE','Gaussian 90% coverage','Error–uncertainty Spearman'],
  'rows':[
   ['Ensemble, raw','0.672','82.2%','−0.021'],
   ['Ensemble, temperature-scaled','0.672','88.9%','−0.021'],
   ['MC dropout','0.554','77.8%','−0.142'],
   ['Random forest','0.439','84.4%','+0.258'],
   ['Tanimoto GP','0.474','86.7%','+0.283'],
  ],'note':'Temperature scaling raised mean predicted SD from 0.568 to 0.642 and lowered NLL from 0.944 to 0.933. It is a positive rescaling, so it cannot change the error ranking.',
  'widths':[2.3,1.0,1.75,1.62]},
 {'kind':'p','text':'This matters because that uncertainty feeds the potency reward term, the conformal '
  'interval, the applicability-domain filter and the acquisition function. One nuance must be carried into '
  'any talk on this: the failure is population-specific, not universal. On the 127 development rows the '
  'same ensemble uncertainty has error-rank correlation +0.354. The honest statement is that favourable '
  'development diagnostics did not survive transfer to the held-out population — not that the uncertainty '
  'is globally uninformative.'},
 {'kind':'h2','text':'3.3  The generator optimised its reward and produced nothing that passed'},
 {'kind':'p','text':'The archived v3 run raised mean reward from a prior baseline of 0.0743 (2,000 samples) '
  'to 0.5410 over its last ten steps — a 7.28-fold increase — at 98.2% validity, 97.2% uniqueness and '
  '120.7 scaffolds per batch. The downstream candidate table is empty: zero survivors. The campaign report '
  'attributes this to an ensemble-versus-GP disagreement gate rejecting all 89 sampled molecules at gaps of '
  '1.18–2.37 log units against a tolerance of 1.0. The empty output is directly verified; the funnel counts '
  'are report-derived. Optimisation success and candidate acceptance were completely decoupled.'},

 {'kind':'pagebreak'},
 {'kind':'h1','text':'4  Results reported but not yet re-verified'},
 {'kind':'p','text':'These come from the v4 campaign. The raw tables are on the cluster and were not in the '
  'local archive, so they are transcribed from the campaign report rather than recomputed. They should be '
  'treated as provisional until the bundle is pulled down.'},
 {'kind':'table','caption':'Table 5. Reported v4 campaign results.',
  'headers':['Evaluation','Reported result','What it supports'],
  'rows':[
   ['Paired critic benchmark','RF 0.671 RMSE / 0.689 ρ vs ensemble 0.913 / 0.446','Same ordering as v3, on a second freeze'],
   ['Model zoo','Best SVR 0.690 ρ; RF fingerprints 0.679; 25 of 26 models ran','Spread from 1st to 20th is 0.690→0.590, inside one SD'],
   ['Super learner','Chose a single random forest; CV risk −0.70639','Best stack (trimmed mean) lost at −0.70574'],
   ['Fine-tuning strategies','10 strategies, ρ 0.652–0.677','All nine Holm-adjusted comparisons p = 1.0'],
   ['Pretraining ablation','A0 scratch 1.144 → A5 pretrained 0.560 RMSE','51% reduction; the one clear positive result'],
   ['Added refinements','A6 0.591, A7 full recipe 0.587','No improvement over plain fine-tuning'],
   ['RL objectives','3 of 8 valid (6.3–7.3× prior); 5 quarantined','Scaling defect and policy collapse; re-runs queued'],
  ],'note':'Source: docs/reports/RUN_REPORT_CYCLE03_HPC.md, sections 3.1–3.5. Note that A0 and A5 differ in several recipe elements at once, so the 51% figure cannot be attributed to pretraining alone.',
  'widths':[1.5,2.6,2.57]},

 {'kind':'h1','text':'5  The candidates, and the gap that matters'},
 {'kind':'table','caption':'Table 6. The two valid candidate sets, as reported.',
  'headers':['Quantity','Augmented Memory','AHC'],
  'rows':[
   ['Candidates / Murcko scaffolds','1,500 / 1,107','1,500 / 893'],
   ['Median predicted pActivity','7.232','7.743'],
   ['Median predicted selectivity margin','−0.039','+0.044'],
   ['Candidates above +0.5 log units','0 of 1,500','0 of 1,500'],
   ['Candidates meeting the +1.5 threshold','0 of 1,500','0 of 1,500'],
   ['Ensemble prediction above independent GP','98.7%','99.5%'],
   ['Median signed ensemble–GP gap','+0.788','+0.821'],
   ['Reward vs absolute gap, Pearson r','+0.618','+0.316'],
   ['Molecular weight above 500 Da','79 of 1,500','526 of 1,500'],
   ['Already present in our measured table','0','0'],
  ],'note':'Model outputs on selected survivors, not biochemical measurements.',
  'widths':[3.3,1.7,1.67]},
 {'kind':'p','text':'The chemistry is real: 2,000 distinct scaffolds across the two sets, no shared SMILES '
  'or scaffolds between them, and nothing already in our measured kinome table. The problem is the '
  'selectivity column. The reward centres its selectivity term on the prior distribution’s 70th percentile '
  '(−0.460), which was a deliberate fix — at the configured literal of +1.2 the term was above the entire '
  'pool’s maximum and carried no gradient. But recentring made the term relative, while the downstream '
  'selection criterion stayed absolute at +1.5 log units. The trainer optimises “better than the prior”; '
  'the selector demands roughly 30-fold concentration separation; nothing connects them. That is why 3,000 '
  'molecules can all score well and none qualify.'},
 {'kind':'p','text':'The ensemble–GP asymmetry is the most scientifically interesting observation in the '
  'programme, and also the one needing the most care. Molecules from generators that learned show the '
  'ensemble reading above the independent GP almost always, by about 0.8 log units, and more so the higher '
  'the reward; generators that failed to learn show no such asymmetry. That pattern is consistent with the '
  'policy finding where its critic is optimistic. It is not proof: the GP is trained on the same 127 rows '
  'and its posterior mean reverts toward the prior as chemical similarity falls, which would produce a '
  'similar signature for novel molecules. Settling that requires conditioning the gap on distance to the '
  'training set, which is analysis we can do on existing data and have not yet done. I would not present '
  'this result externally until that check is complete.'},

 {'kind':'pagebreak'},
 {'kind':'h1','text':'6  What may and may not be claimed'},
 {'kind':'h2','text':'Supported by the evidence'},
 {'kind':'bullet','text':'A random forest on Morgan counts outperforms the production deep ensemble on '
  'matched TNK1 folds, consistently in direction, on two data freezes.'},
 {'kind':'bullet','text':'Temperature scaling improves Gaussian interval coverage without improving the '
  'ranking of errors by predicted uncertainty.'},
 {'kind':'bullet','text':'Stacking 26 models does not beat the best single model under the discrete super learner.'},
 {'kind':'bullet','text':'Pan-kinome pretraining substantially reduces error relative to training from scratch; '
  'the three refinements layered on top of plain fine-tuning do not add measurable benefit.'},
 {'kind':'bullet','text':'Ten fine-tuning strategies are statistically indistinguishable at this sample size — '
  'which is a statement about resolution, not an equivalence proof.'},
 {'kind':'bullet','text':'Three generative objectives learn against the production reward and emit valid, '
  'diverse, previously unmeasured chemistry.'},
 {'kind':'h2','text':'Not supported'},
 {'kind':'bullet','text':'Any claim that the candidates are selective for TNK1. Median margin is approximately '
  'zero and none of 3,000 reaches the pipeline’s own threshold.'},
 {'kind':'bullet','text':'Any claim of biological activity, potency or therapeutic benefit. No compound has been '
  'experimentally measured.'},
 {'kind':'bullet','text':'Any claim of worldwide novelty. Absence from our measured table is not a registry check, '
  'and the registry check has not been run on these candidates.'},
 {'kind':'bullet','text':'Any claim about PPO, GRPO, Dr.GRPO, RLOO or GFlowNet. Those five results are quarantined '
  'and the corrected runs are unconfirmed.'},
 {'kind':'bullet','text':'Any claim of synthesisability, docking score or improvement over a reference compound. '
  'The final screen has never run.'},
 {'kind':'bullet','text':'Any statistical significance claim at the 0.05 level from the five-fold comparisons.'},

 {'kind':'h1','text':'7  The paper'},
 {'kind':'p','text':'The attached draft is titled “Predictive reliability and reward alignment in low data TNK1 '
  'molecular design.” It is scoped to the re-verified v3 evidence, with the v4 campaign results included and '
  'explicitly labelled as reported rather than reproduced. It has an abstract, methods with full provenance, '
  'five results sections, discussion, limitations, conclusion and an evidence map appendix.'},
 {'kind':'p','text':'On novelty, we should be clear-eyed. The individual phenomena are known in the literature. '
  'That simple baselines match or beat neural models on small molecular datasets is established (Janela and '
  'Bajorath, Nature Machine Intelligence 2022). That goal-directed generators exploit the specific predictor '
  'they optimise, detectable through a control model, was shown by Renz and colleagues (Journal of '
  'Cheminformatics 2022), and mitigation via applicability-domain reliability is recent work (DyRAMO, Nature '
  'Communications 2025). We must cite these as confirmation and claim something else: the systematic '
  'end-to-end evaluation, under one protocol, from 26 predictor families through uncertainty, stacking, '
  'pretraining and fine-tuning and into the generative layer that consumes the selected predictor. Published '
  'work addresses one layer at a time. Tracing how a predictor-selection error propagates into generator '
  'behaviour, and demonstrating that the pipeline’s own gates do not catch it, is the contribution.'},
 {'kind':'p','text':'Two secondary findings look genuinely under-reported and are worth foregrounding. One is '
  'the relative-versus-absolute threshold decoupling described in section 5, which is a reusable warning about '
  'reward recentring. The other is that a fixed-tolerance model-agreement gate becomes vacuous under selection '
  'pressure: the same gate rejected all 89 molecules in v3 and passed all 1,500 selected from a 200,000-molecule '
  'pool in v4, with the gap distribution pressed against the tolerance at the 99th percentile. Agreement did not '
  'improve; the pool grew. A gate’s pass rate at scale measures pool size, not model agreement.'},
 {'kind':'p','text':'Target venue: Journal of Cheminformatics or the Journal of Chemical Information and Modeling. '
  'A main-track machine-learning conference is not realistic with one target at this sample size. The honest risk '
  'in review is the evidence base — 172 exact measurements, one target — and the most effective mitigation would '
  'be replicating the cross-layer findings on one or two additional kinases.'},

 {'kind':'pagebreak'},
 {'kind':'h1','text':'8  What remains'},
 {'kind':'table','caption':'Table 7. Outstanding work, in priority order.',
  'headers':['#','Task','Effort','Blocked by'],
  'rows':[
   ['1','Confirm the run chain submitted 1 December (jobs 2307–2314) and whether the five corrected RL objectives executed','Minutes','Cluster unreachable'],
   ['2','Pull the v4 raw result bundle down and recompute the zoo, stacking, transfer and ablation tables as was done for v3','1–2 days','Cluster unreachable'],
   ['3','Condition the ensemble–GP gap on distance to the training set, to separate critic optimism from GP mean reversion','1 day','Nothing — can start now'],
   ['4','Re-run the sweep comparison once the five objectives land, giving an eight-arm table','Hours','Task 1'],
   ['5','Decide and execute the docking and route-screening route for the 3,000 candidates','Days','Decision 3 below'],
   ['6','Registry and freedom-to-operate novelty check on the shortlists','1 day','Not started'],
   ['7','Replicate the cross-layer analysis on one or two further kinases to harden the paper','2–3 weeks','Decision 4 below'],
   ['8','Finalise and submit the manuscript','1–2 weeks','Tasks 2, 3 and your review'],
  ],'note':'Tasks 1 and 2 require the lab machine to be on the wired campus network; the cluster is not reachable over the current connection.',
  'widths':[0.3,3.65,0.82,1.9]},

 {'kind':'h1','text':'9  Decisions required from you'},
 {'kind':'number','text':'The reward’s predictor. The generator is rewarded by the weakest predictor we have '
  'measured, whose uncertainty does not rank errors on held-out data. Switching the critic to the random forest '
  'would address this, but it starts a new campaign and makes the new runs incomparable to the three valid arms. '
  'My recommendation: finish the eight-arm comparison on the current critic for the paper, and switch the critic '
  'for the next campaign rather than mid-comparison.'},
 {'kind':'number','text':'The selectivity criterion. The trainer’s reward is relative to the prior; the selector '
  'demands an absolute +1.5 log units. One of them has to change. Either we accept a percentile-based selection '
  'criterion and say so explicitly, or we keep the absolute requirement and accept that the current reward cannot '
  'reach it. This is a scientific judgement about what the programme is trying to achieve, which is why it is yours.'},
 {'kind':'number','text':'Docking and route screening. The cluster has the ligand-preparation tools but no docking '
  'engine and no retrosynthesis package. Either we install them there, which modifies the only working environment '
  'we have and consumes roughly 1 GB of the 66 GB remaining quota, or we run the final screen locally where the '
  'engine and prepared receptor already work, accepting that the shortlist is then produced off-cluster. Nothing '
  'can be ranked until one is chosen.'},
 {'kind':'number','text':'Paper scope and timing. Submit the v3-verified methods paper in the next few weeks, or '
  'hold it to incorporate the completed eight-arm comparison, the v4 re-verification and a second target. The first '
  'is faster and defensible; the second is materially stronger in review. My recommendation is to complete tasks 2 '
  'and 3, then decide on the second target with the reviewer risk in front of us.'},

 {'kind':'h1','text':'10  Note on the current blocker'},
 {'kind':'p','text':'The cluster at the lab address is not reachable from the workstation: the wired adapter is '
  'disconnected and the only live connection is a mobile hotspot, which has no route to the lab subnet. Connecting '
  'to the campus network resolves it, and a read-only status script is ready to run the moment it is. No cluster '
  'state has been changed; nothing was submitted, cancelled or deleted during this review.'},

 {'kind':'h1','text':'Appendix  Provenance'},
 {'kind':'p','text':'All re-verified figures derive from archived raw outputs under '
  'runs/archive/hpc_export/runs together with the frozen dataset and split files, with SHA256 hashes recorded '
  'for fifteen inputs in paper/results_analysis_2026_12_02/audit_local/verified_metrics.json. Per-fold '
  'recomputation reproduced the stored summaries to within 2.2e-16. The recomputation script, figure code, '
  'manuscript source and this briefing’s source are in the same directory. No training output was modified and '
  'no new experiment was run for this analysis.'},
]

if __name__ == '__main__':
    out, doc = build(ITEMS, 'docs/reports/PROFESSOR_BRIEFING_2026_12_03.docx', TITLE, SUBTITLE)
    print(out)
    print(f"paragraphs: {len(doc.paragraphs)}; tables: {len(doc.tables)}")
