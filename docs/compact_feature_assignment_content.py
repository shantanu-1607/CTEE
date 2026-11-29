"""Nineteen-page presentation version of the verified feature assignment."""
from io import BytesIO
from pathlib import Path
import csv

from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from feature_assignment_catalogue import FORMULAS, REFERENCES

ROOT = Path(__file__).resolve().parents[1]


def write_compact(add, heading, sub, table, picture, source, width):
    def p(text):
        para=add(text)
        para.paragraph_format.line_spacing=1.1
        para.paragraph_format.space_after=Pt(6)
        return para

    def small(text,size=10):
        para=p(text)
        for run in para.runs:run.font.size=Pt(size)
        return para

    def code(text):
        para=p(text);para.alignment=WD_ALIGN_PARAGRAPH.LEFT
        para.paragraph_format.line_spacing=1.0
        for run in para.runs:run.font.name='Courier New';run.font.size=Pt(9)
        return para

    equations={}
    for ident,title,*_ in FORMULAS:
        shape=next((s for s in source.inline_shapes if (s._inline.docPr.get('descr') or '').startswith(title+':')),None)
        if shape is not None:equations[ident]=shape

    def eq(ident,explanation):
        _,title,_,_,refs=next(f for f in FORMULAS if f[0]==ident)
        para=sub(title)
        para.paragraph_format.space_before=Pt(5);para.paragraph_format.space_after=Pt(2)
        for run in para.runs:run.font.size=Pt(11)
        original=equations[ident]
        rid=original._inline.xpath('.//a:blip')[0].get(qn('r:embed'))
        para=p('');para.paragraph_format.space_after=Pt(2)
        para.paragraph_format.keep_with_next=True
        shape=para.add_run().add_picture(BytesIO(source.part.related_parts[rid].blob),
                                        width=min(int(original.width*.80),int(Inches(width))))
        shape._inline.docPr.set('descr',original._inline.docPr.get('descr'))
        small(explanation+' ['+', '.join(refs.split())+']',10)

    def ranked_rows(path,n):
        return list(csv.DictReader(path.open()))[:n]

    # Page 2: the inherited cover occupies page 1.
    heading('Contents')
    for title,page in [('01 Introduction',3),('02 Objective',3),
                       ('03 Dataset and Feature Design',4),('04 Literature Survey',12),
                       ('05 Literature Summary and Research Gap',12),
                       ('06 The Solution What Is Our Model',14),('07 Architecture',15),
                       ('08 Conclusion',17),('09 References',18)]:
        p(f'{title}   {page}')
    sub('Reading guide')
    p('Pages 4 to 11 cover datasets, formulas, verification and ranking. Page 13 shows the voltage response and feature experiment. Pages 14 to 16 explain the classifiers, architecture and errors. Page 17 contains the demonstration and conclusion.')
    p('The full calculated-value tables are kept in the repository CSV files. This report includes the main findings and verification results without printing hundreds of input values.')

    # Page 3.
    heading('01 Introduction')
    p('A heater, a fan and a regulated charger can draw different currents from the same supply. Current magnitude, phase, harmonics and voltage response give us useful clues about the load. We use these clues as numerical inputs to a classifier.')
    p('A classifier learns from examples with known labels. Our models use decision trees: each tree follows numerical questions about the features until it produces a class prediction. Using several trees helps capture relationships that a single fixed threshold may miss.')
    p('We built two separate models because the supplied datasets describe different tasks. One classifies complete appliance recordings. The other predicts behaviour and circuit composition for simulated workbook rows. Their accuracies should be interpreted separately.')
    add('02 Objective','h1')
    p('The aim is to classify the supplied loads and explain the features used. For this assignment, we also document data sources, timestamps, mathematical references, Python calculations, verification and feature ranking.')
    table(['Task','Labels'],[
        ['Timestamped recording','R, I, RC, RLC, exactly as supplied'],
        ['Workbook behaviour','CC, CP, CZ'],
        ['Workbook circuit','R, L, C, RL, RC, LC, RLC']],[2,width-2])
    table(['Ideal behaviour','Current response','Power response'],[
        ['CC','Constant','Proportional to voltage'],
        ['CP','Inversely proportional to voltage','Constant'],
        ['CZ','Proportional to voltage','Proportional to voltage squared']],[1,2.6,width-3.6])
    p('These ideal relations assume fixed power factor. Workbook rows are noisy mixtures with a dominant behaviour, so their responses need not match the ideal cases exactly. The meaning of the recording label I has not been independently confirmed; we preserve it unchanged.')

    # Page 4.
    heading('03 Dataset and Feature Design')
    p('There are two classification datasets and three supplied source files: a feature CSV with matching JSON metadata, and one Excel workbook. No additional training dataset was introduced.')
    table(['Property','Timestamped dataset','Workbook dataset'],[
        ['Files','all_features.csv and meta_labeled.json','load_dataset_with_timestamp.xlsx; local copy source.xlsx'],
        ['Size','214,166,054 bytes for CSV','4,414,847 bytes'],
        ['Raw table','209,554 windows; 64 columns','16,800 rows; 27 columns'],
        ['Classification samples','1,074 recordings; 55 houses','16,800 simulated load rows'],
        ['Electrical fields','54 supplied descriptors','22 electrical columns'],
        ['Final inputs','23 channels × 8 summaries + 64 flags = 248','19 distinct original + 7 added = 26'],
        ['Development / evaluation','859 / 215 recordings; separate houses','13,300 / 3,500 rows; separate dates'],
        ['Time information','Elapsed window times and sample indices','Calendar timestamp and hour']],[1.45,2.4,width-3.85])
    sub('Sources and timestamps')
    small('Both datasets contain time information; neither is time-free. The appliance data has elapsed times within each recording, plus coarse collection-date metadata. Its 500-sample windows at 30 kHz last 1/60 second. Its structure is consistent with a PLAID-related collection [R16], but the exact release and added label origin are unconfirmed.')
    small('The workbook spans 1 to 31 August 2022. Its Read me describes simulated loads built from circuit equations and ZIP mixtures. Demand profiles from Singh\u2019s published collection provide size and time context [R15]; they do not supply measured classification labels. The calendar dates are profile timestamps, not acquisition times for physical load waveforms.')
    small('The workbook describes IITK profile intervals as five minutes, while the publisher describes 94 slots of 15 minutes for a daily curve. These descriptions disagree and remain unresolved. We analyze the supplied workbook as received.')

    # Page 5.
    heading('Feature selection and class balance')
    picture(ROOT/'models/timestamped-loads/outputs/assignment_dataset_balance.png',
            'Figure 1. Separate class counts. The workbook has 800 rows per behaviour and circuit combination.',5.8)
    sub('Timestamped recording features')
    small('We summarize 23 channels: v_rms, i_rms, P_real_W, S_apparent_VA, Q_nonactive_var, pf, i_crest_factor, v_crest_factor, i_form_factor, i_skew, i_kurtosis, i_zero_cross, f0_Hz, cos_phi, sin_phi, i_h3_ratio, i_h5_ratio, i_h7_ratio, i_thd, v_thd, i_spec_centroid_Hz, i_spec_entropy and i_hf_energy_ratio.')
    small('Eight summaries per channel give 184 recording features. Training-median imputation adds 64 availability flags, giving 248 fitted inputs. IDs, house, appliance tags and labels are excluded from predictors.')
    sub('Workbook inputs and seven additions')
    small('V_L2, I_L2 and P_L2 are exact copies of Vrms, Irms and P. Removing them leaves 19 distinct original inputs. We retain seven additions:')
    table(['Feature or pair','Purpose'],[
        ['current_voltage_exponent','Current sensitivity to voltage'],
        ['power_voltage_exponent','Power sensitivity to voltage'],
        ['current_relative_L0 and current_relative_L3','Low/high current relative to nominal'],
        ['power_relative_L0 and power_relative_L3','Low/high power relative to nominal'],
        ['harmonic_ratio','Current distortion relative to supply distortion']],[2.85,width-2.85])
    small('All additions use the same row\u2019s measurements. No target, calendar field or neighbouring row is used. The final workbook count is 26.')

    # Page 6.
    heading('Electrical feature formulas and meaning')
    small('Here N is the waveform sample count; v and i are simultaneous voltage and current. RMS gives effective magnitude. These definitions explain the supplied features; reproducing waveform extraction itself requires the original waveforms.')
    eq('F01','Use voltage or current for x. Units are V or A. RMS describes operating magnitude.')
    eq('F02','P is real power in W; S is apparent power in VA. Together they describe useful power and total loading.')
    eq('F03','PF is dimensionless. Nonactive magnitude is nonnegative and has no leading or lagging sign.')
    eq('F04','Dimensionless shape measures. Crest factor detects peaks; form factor compares RMS with mean rectified magnitude.')
    eq('F12','This ratio is in ohms. Under distortion it is a magnitude index, not a complete complex impedance.')
    small('Total PF = P/S need not equal cosine of fundamental phase under harmonics. Signed fundamental reactive power Q1 is a different quantity from the nonnegative nonactive magnitude. We keep these distinctions in the verification.')

    # Page 7.
    heading('Waveform phase and distortion features')
    eq('F05','Skewness describes asymmetry; Pearson kurtosis describes peak and tail concentration. Source moment conventions are unconfirmed.')
    eq('F06','The reference implementation counts strict adjacent sign changes. The source zero-handling rule is unknown.')
    eq('F07','Fourier coefficients separate frequencies. Our test estimator finds the strongest voltage bin from 45 to 65 Hz.')
    eq('F08','Sine and cosine describe signed phase. Q1 uses fundamental RMS values; angles are converted from degrees to radians.')
    eq('F09','Third, fifth and seventh current ratios describe harmonics. THD measures combined distortion; stored ratios are fractions.')
    eq('F10','Centroid locates spectral energy in Hz. Our reference excludes DC and uses one-sided power weights.')
    eq('F11','Entropy describes spectral spread; HF ratio describes energy above a cutoff. Tests use natural log and 1 kHz; source settings are unknown.')

    # Page 8.
    heading('Recording summaries and added features')
    small('Each channel is summarized by p10, median, p90, IQR, early median, late median, slope and step. Quantiles and medians retain channel units; slope and step use channel units per second.')
    eq('T01','Sort finite values. Use q = 0.10, 0.50 and 0.90; IQR = Q(0.75) − Q(0.25). Linear interpolation follows NumPy method 7.')
    small('Early and late medians use the first and last 20% of elapsed recording time. Elapsed time is measured from window midpoints. These are project choices, not a claim that every recording begins at switch-on. Missing values are skipped; remaining missing summaries use training medians with binary flags. [R12, R17]')
    eq('T04','Slope measures overall trend. Step is the median absolute adjacent change rate; it does not bridge missing windows.')
    eq('A01','Use actual voltage values at L0, L1, nominal L2 and L3. X is current or power. The slope is dimensionless.')
    eq('A02','Four ratios compare current and power at L0 and L3 with the same row at nominal voltage.')
    eq('A03','One ratio compares current THD with voltage THD. The 10⁻⁶ floor avoids division by very small values.')
    small('With fixed PF, ideal (current exponent, power exponent) pairs are CC (0,1), CP (−1,0) and CZ (1,2). The regression follows least squares [R13]. The ratios and 20% boundaries are declared project designs, not newly claimed standard formulas.')

    # Page 9.
    heading('Python implementation and verification')
    p('The independent script recalculates summaries using sorting and statistics. For the workbook exponents it uses a least-squares solve, while the production feature code uses a centered dot product. Comparing separate implementations is stronger than calling the same function twice.')
    code('import numpy as np\n\ndef voltage_exponent(v, x):\n    a = np.column_stack((np.log(v), np.ones(4)))\n    return np.linalg.lstsq(a, np.log(x), rcond=None)[0][0]\n\n# v and x contain L0, L1, nominal L2 and L3 values.\ncurrent_L0_ratio = I_L0 / Irms\npower_L3_ratio = P_L3 / P\nharmonic_ratio = THD_I / max(THD_V, 1e-6)')
    small('The function above is an executable regression helper. The last three lines illustrate row-level ratios once those names hold the supplied measurements. The complete implementation, including the other selected ratios, is in docs/feature_assignment_analysis.py.')
    table(['Check','Result'],[
        ['184 summaries × 1,074 recordings','All reproduced; maximum finite error 1.82 × 10⁻¹²'],
        ['7 additions × 16,800 workbook rows','All 117,600 values match within 10⁻¹⁰ relative/absolute tolerance'],
        ['Missing values and imputation','448 missing summary cells, all masks and training medians agree'],
        ['Known mathematical cases','All 44 analytic tests pass'],
        ['Supplied algebraic identities','Within declared floating-point or propagated rounding bounds']],[2.4,width-2.4])
    small('For example, a known sine test with 230 V RMS, 10 A RMS and 60° lag gives P = 1,150 W, S = 2,300 VA and PF = 0.5. These generated signals are implementation tests only, not training data.')
    sub('Discrepancies and limits')
    small('PF differs from cosine of phase, as can happen under distortion. Reconstructing workbook Q1 from total RMS is inappropriate; a THD-based approximation reduces the maximum residual from 10,163.90 to 8.67 var, but does not remove it. The cause cannot be resolved without the generator and waveforms. No source values were changed to force agreement.')

    # Page 10.
    heading('Feature ranking for the recording model')
    p('We fit separate copies of the final configuration on the four development folds. Each feature is shuffled five times per fold. Importance is the mean drop in macro-F1 across those 20 runs. No holdout rows are scored for ranking. [R14]')
    picture(ROOT/'models/timestamped-loads/outputs/assignment_feature_ranking.png',
            'Figure 2. Recording measurement groups ranked by validation macro-F1 drop. Error bars show standard deviation.',5.9)
    rows=ranked_rows(ROOT/'models/timestamped-loads/outputs/assignment_measurement_group_ranking.csv',5)
    table(['Rank','Measurement group','Mean score drop'],[[r['rank'],r['measurement'],f"{float(r['mean_macro_f1_drop']):.5f}"] for r in rows],[.5,3,width-3.5])
    small('Each group shuffles its eight summaries and associated missing flags together. Signed phase and current harmonic groups are most influential here. House IDs and duplicate-linked houses stay grouped within development validation.')
    small('Individual and group importance are different analyses and must not be added together. Correlated inputs can hide one another\u2019s importance. A small or negative drop does not prove that an input can be removed safely.')

    # Page 11.
    heading('Feature ranking for the workbook model')
    picture(ROOT/'models/simulated-loads/outputs/assignment_feature_ranking.png',
            'Figure 3. Workbook feature ranking. The score averages behaviour and circuit macro-F1; error bars show standard deviation.',5.9)
    rows=ranked_rows(ROOT/'models/simulated-loads/outputs/assignment_feature_ranking.csv',5)
    table(['Rank','Feature','Mean score drop'],[[r['rank'],r['feature'],f"{float(r['mean_macro_f1_drop']):.5f}"] for r in rows],[.5,3,width-3.5])
    sub('What the ranking tells us')
    p('PF and phase angle lead the ranking. The added harmonic ratio is third, low-voltage power ratio fourth and current-voltage exponent fifth. This suggests that both the original electrical values and the additions help the chosen model.')
    small('The folds expand through August: train on days 1–8 and validate on 9–12, then 1–12/13–16, 1–16/17–20 and 1–20/21–24. The mean baseline validation score is 0.984722 for the workbook and 0.905618 for the recording task; these tasks are not directly comparable.')
    small('A drop is measured by shuffling an input after preprocessing. It is not an accuracy gain, a causal effect or the result of retraining without that feature. The 19-original-plus-seven-added final model stays unchanged. Full individual rankings remain in the CSV files.')

    # Page 12: preserve both required sections on one page.
    heading('04 Literature Survey')
    small('The literature explains our datasets and methods. Published accuracies are not directly comparable because tasks, labels and evaluation sets differ.')
    table(['Source','Contribution and use'],[
        ['Medico et al. (2020) [R16]','PLAID electrical signatures at 30 kHz; exact supplied subset lineage unconfirmed'],
        ['Geurts et al. (2006) [R18]','Extremely randomized trees used for our recording classifier'],
        ['Friedman (2001) [R19] and scikit-learn [R20]','Successive loss reduction and histogram boosting used for the workbook'],
        ['Singh (2023) [R15]','Demand profiles cited by the simulated workbook'],
        ['Formula and ranking references [R01–R14, R17]','Power, signal descriptors, quantiles, least squares, imputation and permutation ranking']],[2.1,width-2.1])
    add('05 Literature Summary and Research Gap','h1')
    sub('Contribution')
    small('We apply established classifiers and explain the feature pipeline. Recording summaries capture levels, variability and change. Seven workbook additions describe voltage sensitivity and relative distortion. Independent Python calculations and development-only ranking make the analysis reproducible; we do not claim a new learning algorithm.')
    sub('Limits and next step')
    small('Workbook labels and values come from related simulation rules, so later dates do not establish accuracy on physical loads. Original waveform arrays, extraction settings and added recording-label definitions are unavailable. Analytic checks cannot replace that source information.')
    small('The next step is an independently labelled measured-load collection. One month of profile timestamps cannot establish seasonality. No additional training dataset was introduced in this project.')

    # Page 13: the added features need visual evidence, not just equations.
    heading('Voltage response and feature comparison')
    picture(ROOT/'models/simulated-loads/outputs/assignment_voltage_response.png',
            'Figure 4. Three selected workbook examples, one per behaviour. Both axes are normalized to nominal values; these are simulated examples, not class averages.',6.0)
    small('CC tends to maintain current; CP tends to maintain power; CZ current and power rise with voltage. The displayed examples are chosen from normal R-circuit rows nearest the ideal current exponent. They illustrate feature meaning, not an independent performance test. Mixtures and noise can change these patterns.',10)
    picture(ROOT/'docs/feature_assignment_feature_effects.png',
            'Figure 5. Same gradient boosting settings and four development date folds; average validation accuracies for three feature sets.',6.0)
    small('Joint validation accuracy increases from 89.73% with 19 original inputs to 96.98% with the final 26, a gain of 7.25 percentage points. The earlier 32-input set gives 96.83%. The compact set retains seven additions; its small lead over 32 inputs does not establish statistical superiority.',10)

    # Page 14.
    heading('06 The Solution What Is Our Model')
    sub('Recording classifier using Extra Trees')
    p('The model has 400 randomized decision trees. Each tree tests numerical feature thresholds, using randomness in candidate features and split thresholds. Predictions average the trees\u2019 class probabilities. The saved setting uses balanced class weights, max_features = 0.5 and seed 42.')
    sub('Workbook classifier using histogram gradient boosting')
    p('MultiOutputClassifier fits two separate HistGradientBoostingClassifier estimators: one for behaviour and one for circuit. Each uses the same 26 inputs. Small trees are added in sequence to improve class scores and reduce classification loss.')
    small('Each estimator uses 250 boosting iterations, learning rate 0.07, at most 15 leaves per tree and L2 regularization of 1. Early stopping is disabled and seed is 42. Multiclass boosting can use several trees per iteration; 250 iterations does not mean 250 total trees.')
    table(['Saved evaluation','Recording model','Workbook model'],[
        ['Samples','215','3,500'],
        ['Correct predictions','202','3,401 with both targets correct'],
        ['Accuracy','93.95%','Joint 97.17%'],
        ['Other results','Macro-F1 0.927502','Behaviour 99.23%; circuit 97.94%']],[1.4,1.75,width-3.15])
    sub('Why accuracy is high')
    small('The workbook simulation creates recognizable phase, distortion and voltage-response patterns. Our features expose those patterns, making its labels easier to recover. The high score is plausible for this dataset; it is not evidence of the same accuracy on measured field loads.')
    small('The configurations were selected using development folds. The workbook holdout had previously been examined, and the recording evaluation was repeated after duplicate-group correction. We report the saved results as such, not as fresh independent tests. Deliberately lowering accuracy would not improve validity.')

    # Page 15.
    heading('07 Architecture')
    picture(ROOT/'models/simulated-loads/outputs/assignment_architecture.png',
            'Figure 6. Two independent pipelines within one repository. Each model uses its own data, features and trained classifier.',6.0)
    sub('Training')
    p('Features are prepared from the allowed measurements. The imputer learns medians from training rows, and the classifier learns from their labels. Validation rows reuse that fitted preprocessing. For the recording model, duplicate-linked houses stay together; for the workbook, validation dates follow training dates.')
    sub('Prediction')
    p('The saved pipeline applies the same feature definitions, order and preprocessing before returning labels. The models are tree ensembles, so there is no neural-network backbone or back-propagation. model.joblib stores the fitted pipeline; Python source files define how it is built and run.')

    # Page 16: include the error evidence in this report itself.
    heading('Results and classification errors')
    picture(ROOT/'docs/feature_assignment_results.png',
            'Figure 7. Counts from saved evaluation predictions. Rows are actual labels and columns are predictions. Diagonal cells are correct; off-diagonal cells are errors. The tasks use different datasets and should not be ranked against one another.',6.0)
    small('The recording model gets 202 of 215 correct: three R and ten I recordings become RLC. I recall is 30/40 = 75%, showing why the 93.95% overall score is not enough by itself.',10)
    small('Workbook behaviour is correct for 3,473 of 3,500 rows and circuit for 3,428. Both are correct for 3,401 (97.17%). The circuit matrix shows 38 RLC rows predicted as RC; RLC recall is 437/483 = 90.48%.',10)
    small('These are the saved evaluations described on page 14: the workbook holdout was previously examined, and the recording evaluation was repeated after duplicate correction. They are not fresh independent tests.',10)

    # Page 17: a compact demonstration and conclusion.
    heading('Running the models and conclusion')
    small('Run these commands in Terminal. The demos verify saved results and predict unlabelled development examples; they demonstrate inference rather than a new accuracy test.')
    code('cd /Users/shantanusingh/Documents/ChatGPT/CTEE\nsource .venv/bin/activate\npython run_model.py list\npython run_model.py simulated demo\npython run_model.py timestamped demo')
    table(['Code location','Role'],[
        ['run_model.py','Launch either model'],
        ['models/simulated-loads/workbook_classifier/','features.py: inputs; compact.py: final settings'],
        ['models/timestamped-loads/load_classifier/','features.py: summaries; models.py: classifier'],
        ['docs/feature_assignment_analysis.py','Independent formulas, checks and ranking'],
        ['Each model’s runs/ and outputs/','Saved pipeline, predictions, metrics and calculated CSV values']],[3.25,width-3.25])
    add('08 Conclusion','h1')
    small('The recording model uses 184 summaries plus 64 missing indicators. The workbook model uses 19 original features plus seven additions. All available summaries and additions were independently reproduced within tolerance, and all 44 analytic tests passed.')
    small('Extra Trees averages randomized trees; histogram boosting improves class scores in sequence. The workbook score is high because the simulated classes have recognizable electrical patterns. Accuracy on independently measured field loads remains to be tested.')
    sub('Proposed group review')
    small('Shantanu Singh (BTECH/10232/24): sources, timestamps, power, waveform shape, recording summaries and demo. Aanyaa Sinha (BTECH/10789/24): phase, harmonics, spectral formulas, seven additions and Q1 discrepancy. Both should cross-review the results. This is a proposed split, not completed sign-off.',9.5)

    # Pages 18–19. Retain every existing reference ID used in the formulas.
    for start in [0,10]:
        heading('09 References' if start==0 else 'References continued')
        if start==0:small('References support the formulas and methods above. Web access date: 27 November 2026. The unavailable source extractor and full IEEE standard text are not claimed to have been audited.',9.5)
        for ident,author,title,description,url in REFERENCES[start:start+10]:
            extras={
                'R03':' Publisher catalogue; 2025 supersedes 2010.',
                'R15':' Mendeley Data V1, 2023. DOI 10.17632/dyd858nvmc.1.',
                'R16':' Scientific Data 7, 49 (2020). DOI 10.1038/s41597-020-0389-7.',
                'R18':' Machine Learning 63, 3–42 (2006). DOI 10.1007/s10994-006-6226-1.',
                'R19':' Annals of Statistics 29(5), 1189–1232 (2001). DOI 10.1214/aos/1013203451.',
            }.get(ident,'')
            para=small(f'[{ident}] {author}. {title}.{extras}',9.5)
            para.paragraph_format.space_after=Pt(2);para.paragraph_format.keep_with_next=True
            para=small(url,8.5);para.paragraph_format.space_after=Pt(8)
