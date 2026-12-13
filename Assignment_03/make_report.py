"""Generate a FINISHED A3 technical report using actual local experiment results.

Requires all 20 held-out folds. Refuses to generate a supposedly final PDF from
partial runs. The original Kaggle A2 numbers are labeled historical, NOT paired.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from html import escape
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
DOMAINS=['consumer_protection','privacy','tcpa','wage']


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--results',type=Path,default=ROOT/'results_complete')
    ap.add_argument('--out',type=Path,default=ROOT/'Assignment_03_LegalLens_Final_Report.pdf')
    args=ap.parse_args()
    r=args.results.resolve(); out=args.out.resolve()
    status=r/'summary_status.json'
    if not status.exists(): raise SystemExit('No experiment results yet. Run run_full_a3.py first.')
    s=json.loads(status.read_text(encoding='utf8'))
    if not s['full_4domain_5seed_protocol_complete']:
        raise SystemExit(f'Only {s["completed_runs"]}/20 runs completed. Final report requires all 20; no invented values.')
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT, TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,KeepTogether
    except ImportError:
        raise SystemExit('ReportLab missing. Install once: python -m pip install reportlab')
    raw=pd.read_csv(r/'per_run_comparison.csv')
    d=pd.read_csv(r/'domain_summary.csv').set_index('domain').reindex(DOMAINS)
    hist=pd.read_csv(ROOT/'historical_a2_comparison.csv').set_index('domain')
    env=json.loads((r/'environment.json').read_text(encoding='utf8'))
    audit=json.loads((r/'dataset_audit.json').read_text(encoding='utf8'))
    paper={'consumer_protection':79.8,'privacy':53.9,'tcpa':72.1,'wage':71.2}
    out.parent.mkdir(parents=True,exist_ok=True)
    navy=colors.HexColor('#183147');teal=colors.HexColor('#217C83')
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ATitle',fontName='Helvetica-Bold',fontSize=19,leading=23,textColor=navy,spaceAfter=11))
    styles.add(ParagraphStyle(name='ASub',fontName='Helvetica-Bold',fontSize=12.4,leading=16,textColor=navy,spaceBefore=10,spaceAfter=6))
    styles.add(ParagraphStyle(name='ABody',fontName='Helvetica',fontSize=9.2,leading=14,spaceAfter=7))
    styles.add(ParagraphStyle(name='ASmall',fontName='Helvetica',fontSize=8.1,leading=11.5,spaceAfter=5))
    styles.add(ParagraphStyle(name='ACaption',fontName='Helvetica-Oblique',fontSize=7.8,leading=11,textColor=colors.HexColor('#53646B'),spaceAfter=7))
    styles.add(ParagraphStyle(name='AMeta',fontName='Helvetica',fontSize=9,leading=14,textColor=navy,spaceAfter=4))
    pages=[]
    def P(text,kind='ABody'): return Paragraph(text,styles[kind])
    def H(text): pages.append(P(text,'ASub'))
    def para(text): pages.append(P(text))
    def small(text): pages.append(P(text,'ASmall'))
    def tbl(header, data, widths=None):
        cells=[[P(escape(str(x)),'ASmall') for x in header]]+[[P(escape(str(x)),'ASmall') for x in row] for row in data]
        t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),navy),('TEXTCOLOR',(0,0),(-1,0),colors.white),
            ('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#F1F5F6')),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F7F9FA'),colors.white]),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
            ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
            ('LINEBELOW',(0,0),(-1,0),1,teal),
        ]))
        # heading font is white; paragraph style overrides text color, apply colored inline using fresh paragraphs.
        t._cellvalues[0]=[Paragraph(f'<font color="white"><b>{escape(str(x))}</b></font>',styles['ASmall']) for x in header]
        pages.append(t); pages.append(Spacer(1,7))
    def img(filename,width=167*mm):
        f=r/filename
        if not f.exists():return
        from PIL import Image as PILImage
        im=PILImage.open(f)
        height=width*im.height/im.width
        maxheight=81*mm
        if height>maxheight:
            width*=maxheight/height;height=maxheight
        pages.append(Image(str(f),width=width,height=height,hAlign='CENTER'))
        pages.append(Spacer(1,5))
    def fnum(x,digits=2): return 'N/A' if pd.isna(x) else f'{x:.{digits}f}'
    def percent(x): return 'N/A' if pd.isna(x) else f'{100*x:.1f}%'
    def pg(): pages.append(PageBreak())

    # PAGE 1
    pages.append(P('Deep Learning - Assignment 03','ATitle'))
    pages.append(P('Proposed Improvement and Experimental Comparison','AMeta'))
    pages.append(P('Validation-Calibrated Selective Legal Entailment with DistilBERT','AMeta'))
    pages.append(Spacer(1,8))
    tbl(['Study','Dataset','Model'],[['Legal NLI','LegalLensNLI','DistilBERT']],[58*mm,57*mm,40*mm])
    H('Abstract')
    avg_base_false=raw['baseline_false_accept'].mean()
    avg_new_false=raw['improved_false_accept'].mean()
    avg_cov=raw['acceptance_coverage'].mean()
    avg_f1=raw['macro_f1'].mean()
    para(f'This study extends the DistilBERT natural language inference (NLI) baseline from LegalLens with a validation-calibrated selective decision rule. The original three-class classifier remains unchanged. For each of four held-out legal domains and five random seeds, a temperature parameter and entailment acceptance threshold were estimated from predictions made by the <b>same trained checkpoint on the inner validation set</b>. The selected values were applied once to the held-out domain. Across the 20 domain-seed runs, the mean number of false accepted entailments was {avg_base_false:.2f} before the decision rule and {avg_new_false:.2f} after it; mean acceptance coverage was {percent(avg_cov)}. These values describe correlated repeated evaluations, not independent observations. Overall classification macro F1 remained {percent(avg_f1)} because post-processing does not change the three-class predicted label.')
    H('1. Introduction and research problem')
    para('A legal-language classifier can mistakenly label an unsupported hypothesis as entailed. Such a false affirmative decision is particularly problematic if an assistant subsequently treats the prediction as sufficient evidence for an answer. The baseline experiment from Assignment 02 tested whether a DistilBERT model can classify premise-hypothesis pairs as Contradict, Neutral or Entailed; the current work asks when the model should decline to accept an apparent entailment.')
    para('The objective is not to improve the underlying model architecture or to claim verified Pakistani legal advice. Rather, it is to measure whether temperature scaling and selective acceptance can reduce wrong affirmative evidence decisions, how much coverage is lost, and what remains uncertain.')
    H('2. Research questions')
    small('RQ1: Can validation-calibrated selective prediction reduce false accepted entailments relative to the identical retrained baseline?')
    small('RQ2: What change occurs in precision among accepted entailments and in automatic acceptance coverage?')
    small('RQ3: Does temperature scaling improve held-out predictive NLL or expected calibration error (ECE), and how consistent are findings across domains?')
    pg()

    # PAGE 2
    H('3. Dataset and reproducible experimental setup')
    para(f'The public LegalLensNLI dataset contains {audit["rows"]} English premise-hypothesis pairs. Domain counts are consumer protection 62, privacy 163, TCPA 74 and wage 13. Label totals are Contradict 104, Neutral 101 and Entailed 107. It contains one public training file; no independently supplied public test split exists. We followed the original domain holdout design rather than mixing domains into a random test split.')
    tbl(['Parameter','Setting'],[
        ('Baseline','distilbert-base-uncased; 3-class NLI'),
        ('Outer evaluation','Four held-out legal domains'),
        ('Repeatability','Five seeds: 42, 52, 62, 72, 82'),
        ('Internal split','15% stratified validation inside remaining domains'),
        ('Training','Up to 10 epochs; AdamW 2e-5; batch 8; weight decay 0.01'),
        ('Selection','Best validation macro F1; patience 2'),
        ('Inputs','Premise/hypothesis; max sequence length 512'),
        ('Execution',f'Python {escape(env["python"])}; PyTorch {escape(env["torch"])}; GPU {escape(str(env["gpu"]))}'),
    ],[51*mm,108*mm])
    H('4. Baseline model and change introduced')
    para('The baseline embeds both input texts with DistilBERT and predicts three class scores using its sequence-classification head. Cross-entropy and the pretrained encoder are the same as in Assignment 02. This experiment retrained each fold because the compressed Kaggle submission contained the result files but not the saved checkpoint weights. The baseline and improved decisions reported here use the <b>same</b> new checkpoint and the same held-out examples.')
    tbl(['Pipeline stage','Implementation'],[
        ('Unchanged','Dataset rows, A2 split seeds, model, optimizer, training schedule, predicted three-way label'),
        ('Added: temperature','One scalar T (0.5 to 10) minimizes cross-entropy on same-model inner validation logits'),
        ('Added: threshold','Select validation T-aware entailment threshold to limit false accepts on non-entailed validation examples to at most 10%'),
        ('Added: abstention','Predicted Entailed below threshold is NEEDS_REVIEW, rather than accepted evidence'),
        ('Test isolation','No held-out labels or logits are used to choose T or threshold'),
    ],[48*mm,111*mm])
    small('The target 10% refers to the non-entailed validation denominator, not a promised maximum error on unseen held-out data. The validation sample is small, so estimates can be noisy.')
    pg()

    # PAGE 3
    H('5. Experimental results: identical-checkpoint comparison')
    rows=[]
    for name in DOMAINS:
        x=d.loc[name]
        rows.append([name.replace('_',' ').title(),percent(x['macro_f1_mean']),
                     fnum(x['baseline_false_accept_mean'],1),fnum(x['improved_false_accept_mean'],1),
                     percent(x['baseline_precision_accepted_mean']),percent(x['improved_precision_accepted_mean']),
                     percent(x['acceptance_coverage_mean'])])
    tbl(['Held-out domain','Macro F1','False B','False A3','Prec B','Prec A3','Coverage'],rows,
        [39*mm,18*mm,19*mm,20*mm,19*mm,19*mm,25*mm])
    small('B = baseline; A3 = validation-calibrated selective method. Values are the means across five independent seeds in each domain. Coverage = retained accepted entailments / baseline predicted entailments. No new 3-class F1 score is implied by rejection.')
    img('false_accept_comparison.png')
    pages.append(P('Figure 1. False accepted legal entailment decisions on held-out test domains.','ACaption'))
    para('False accepted entailment counts should always be interpreted together with acceptance precision and coverage: rejecting more candidate predictions automatically reduces the number of errors, but can also suppress correctly supported decisions. A method that accepts no claims would have zero false accepts without being useful.')
    pg()

    # PAGE 4
    H('6. The coverage cost of abstention')
    img('acceptance_comparison.png')
    pages.append(P('Figure 2. Mean accepted entailment decisions before and after selective prediction.','ACaption'))
    img('risk_coverage.png')
    pages.append(P('Figure 3. Descriptive held-out risk-coverage curves; operating thresholds were selected beforehand on validation, not from these test curves.','ACaption'))
    H('7. Calibration quality')
    calrows=[]
    for name in DOMAINS:
        x=d.loc[name]
        calrows.append([name.replace('_',' ').title(),fnum(x['nll_before_mean'],3),fnum(x['nll_after_mean'],3),
                        fnum(x['ece_before_mean'],3),fnum(x['ece_after_mean'],3),fnum(x['temperature_mean'],2)])
    tbl(['Domain','NLL before','NLL after','ECE before','ECE after','Mean T'],calrows,
        [44*mm,24*mm,24*mm,22*mm,22*mm,23*mm])
    pg()

    # PAGE 5
    H('8. Discussion of findings and trade-offs')
    def outcome_sentence(dom):
        x=d.loc[dom]
        return (f'On the {dom.replace("_", " ")} domain, mean false accepted entailments changed from '
                f'{x["baseline_false_accept_mean"]:.1f} to {x["improved_false_accept_mean"]:.1f} per run, '
                f'with {percent(x["acceptance_coverage_mean"])} of baseline entailment decisions retained.')
    para(' '.join(outcome_sentence(dn) for dn in DOMAINS))
    para(f'Across the 20 runs, the mean accuracy was {percent(raw.accuracy.mean())}, and the mean macro F1 was '
         f'{percent(raw.macro_f1.mean())}; both remain the same before and after calibration because the temperature '
         'does not change the winning class and the abstention mechanism operates downstream of classification. '
         'The correct comparison for the proposed improvement is therefore selective entailment precision, false accepted '
         'conclusions and acceptance coverage, not a fictional gain in standard classification F1.')
    H('9. Calibration and deployment considerations')
    mean_nll_before=raw['nll_before'].mean();mean_nll_after=raw['nll_after'].mean()
    para(f'Mean held-out NLL was {mean_nll_before:.3f} without temperature scaling and {mean_nll_after:.3f} after scaling. '
         + ('The average held-out NLL improved, although domain-level behavior can differ.' if mean_nll_after<mean_nll_before else
            'The average held-out NLL did not improve; fitting calibration on very small validation splits can fail to generalize.')
         + ' Selecting thresholds from validation, rather than from test predictions, prevents direct test-set tuning. '
         'Calibration has negligible inference-time overhead (one scalar division and softmax) once the baseline model is trained.')
    H('10. Threats to validity')
    small('<b>Small inner validation:</b> Temperature and thresholds were fitted on a small sample, especially in the domain-holdout setting. Wage contains only 13 held-out examples, so its mean metrics are unstable.')
    small('<b>Same validation for checkpoint selection and calibration:</b> This faithfully reuses the A2 inner split, but it can make calibration tuning optimistic. A future design can reserve a separate calibration subset or use cross-fitting inside the training domains.')
    small('<b>Repeated test observations:</b> Five seed runs reuse the same domain examples. Per-seed scores provide a variability summary, not 5 times more independent test subjects.')
    small('<b>Hardware and weights:</b> Local GPU and software versions differ from the Kaggle A2 environment. Results in this report compare the newly retrained model to itself, with and without the post-processing; earlier Kaggle scores are supplementary.')
    small('<b>Real-world domain shift:</b> The dataset models US-style legal scenarios and synthetic statements. A low false-accept count here cannot guarantee reliable evidence decisions for Pakistani statutes or new legal amendments.')
    pg()

    # PAGE 6
    H('11. Relation to the submitted Assignment 02')
    para('The earlier Kaggle A2 reproduction established a four-domain, five-seed baseline, but its compact ZIP contained only aggregate metrics and held-out probabilities, not fitted weights or the corresponding inner-validation probabilities. The present local experiment therefore retrained models using the same split and hyperparameter logic. Differences between historical Kaggle F1 and the local F1 are expected across stochastic runs and software environments; the fair causal comparison is always within each new local run.')
    histrows=[]
    for dom in DOMAINS:
        x=d.loc[dom]
        histrows.append([dom.replace('_',' ').title(),f'{paper[dom]:.1f}%',
                         f'{hist.loc[dom,"reproduced_f1_pct"]:.1f}%',
                         percent(x['macro_f1_mean'])])
    tbl(['Domain','Paper F1','Historical Kaggle A2 F1','New local A3 baseline F1'],histrows,
        [42*mm,27*mm,48*mm,42*mm])
    pages.append(P('Caution: the two reproduction columns are not paired runs and should not be interpreted as improvement due to calibration.','ACaption'))
    H('12. Conclusion and next steps')
    para('This experiment applied the improvement proposed in Assignment 01: temperature-calibrated selective entailment prediction on top of a reproduced DistilBERT LegalLens baseline. The model was not retrained for the improvement itself; its decision policy was changed only after supervised baseline training. Observed changes in false accepted entailments and retained coverage are reported from the actual held-out predictions, including results that do not favor the method.')
    para('A useful next experiment would separate calibration data from checkpoint selection and study the precision/coverage curve on more independently labeled legal evidence pairs. Any extension into Daleel would also require authenticated source provisions, jurisdiction and amendment validation, and a strict rule that an NLI score alone never authorizes legal advice.')
    H('References')
    small('[1] D. Bernsohn et al., "LegalLens: Leveraging LLMs for Legal Violation Identification in Unstructured Text," EACL 2024, pp. 2129-2145. https://doi.org/10.18653/v1/2024.eacl-long.130')
    small('[2] Darrow AI, "LegalLensNLI," https://huggingface.co/datasets/darrow-ai/LegalLensNLI (dataset repository).')
    small('[3] C. Guo et al., "On Calibration of Modern Neural Networks," ICML 2017, pp. 1321-1330. https://proceedings.mlr.press/v70/guo17a.html')
    small('[4] V. Sanh et al., "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," arXiv:1910.01108, 2019.')
    small('[5] Local experiment outputs and per-seed records in results_complete/; all 20 runs generated by run_full_a3.py.')

    def decorations(canvas, doc):
        canvas.saveState()
        W,H=A4
        canvas.setStrokeColor(colors.HexColor('#CFDCE0'));canvas.line(19*mm,H-20*mm,W-19*mm,H-20*mm)
        canvas.setFont('Helvetica',8);canvas.setFillColor(navy)
        canvas.drawString(20*mm,H-17*mm,'PUBLIC RESEARCH REPRODUCTION  |  DEEP LEARNING')
        canvas.setFillColor(colors.HexColor('#72858D'))
        canvas.drawString(20*mm,14*mm,'LEGAL LENS / ASSIGNMENT 03  -  ACTUAL LOCAL EXPERIMENT')
        canvas.drawRightString(W-20*mm,14*mm,f'{doc.page} / 6')
        canvas.restoreState()
    doc=SimpleDocTemplate(str(out),pagesize=A4,rightMargin=22*mm,leftMargin=22*mm,
                          topMargin=26*mm,bottomMargin=22*mm,title='Assignment 03 - LegalLens Same-Model Calibration',
                          author='LegalLens reproduction')
    doc.build(pages,onFirstPage=decorations,onLaterPages=decorations)
    print('Final technical report created:',out)
    print('NOTE: Confirm page count is exactly 6 and check rendering before submission.')

if __name__=='__main__':main()
