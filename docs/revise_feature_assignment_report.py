"""Rewrite the report using the supplied college report as its format reference.

Uses only the existing verified report and evidence. It never loads or changes
either trained classifier. Run with the bundled document Python and --reference.
"""
from pathlib import Path
from copy import deepcopy
from io import BytesIO
import argparse
import hashlib
import json
import zipfile

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'docs/feature_assignment_submission.docx'
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}


def replace_text(paragraph, text):
    """Keep source paragraph and first run formatting while changing its text."""
    runs = paragraph.runs
    if runs:
        runs[0].text = text
        for run in runs[1:]:
            run.text = ''
    else:
        paragraph.add_run(text)


def build(reference, source, compact=False):
    reference_hash = hashlib.sha256(reference.read_bytes()).hexdigest()
    old = Document(source)
    doc = Document(reference)
    templates = {name: deepcopy(doc.paragraphs[index]._p) for name, index in
                 [('body', 23), ('h1', 21), ('h2', 22), ('contents', 11)]}
    source_table = deepcopy(doc.tables[0]._tbl)
    original_cover = doc.paragraphs[:9]
    replace_text(original_cover[1], 'Electrical Load Classification and Feature Analysis')
    original_cover[1].style = doc.styles['Title']
    # Preserve the supplied cover appearance when assigning the semantic title.
    for run in original_cover[1].runs:
        run.font.name = 'Arial'; run.font.size = Pt(22)
        run.font.bold = True; run.font.color.rgb = RGBColor.from_string('2F3B6B')
    replace_text(original_cover[6], 'SHANTANU SINGH (BTECH/10232/24)')
    replace_text(original_cover[7], 'AANYAA SINHA (BTECH/10789/24)')
    replace_text(original_cover[8], 'Feature Extraction and Dataset Analysis | 27 November 2026')
    for run in original_cover[8].runs:
        run.font.size = Pt(10)
    keep = {id(p._p) for p in original_cover}
    body = doc.element.body
    for element in list(body):
        if element.tag != qn('w:sectPr') and id(element) not in keep:
            body.remove(element)
    section = doc.sections[0]
    available = section.page_width - section.left_margin - section.right_margin
    width = available / 914400

    def add(text, role='body', page=False):
        element = deepcopy(templates[role])
        from docx.text.paragraph import Paragraph
        paragraph = Paragraph(element, doc._body)
        replace_text(paragraph, text)
        if page:
            paragraph.paragraph_format.page_break_before = True
        body.insert(len(body)-1, element)
        return paragraph

    def heading(text):
        return add(text, 'h1', page=True)

    def sub(text):
        return add(text, 'h2')

    def table(headers, rows, widths):
        from docx.table import Table
        element = deepcopy(source_table)
        t = Table(element, doc._body)
        while len(t.rows) > 1:
            t._tbl.remove(t.rows[-1]._tr)
        # Clone a real reference cell for each column rather than use defaults.
        cell_template = deepcopy(t.rows[0].cells[0]._tc)
        row = t.rows[0]
        for cell in list(row._tr):
            if cell.tag == qn('w:tc'): row._tr.remove(cell)
        for _ in headers: row._tr.append(deepcopy(cell_template))
        grid = t._tbl.tblGrid
        for element in list(grid): grid.remove(element)
        for w in widths:
            el = OxmlElement('w:gridCol'); el.set(qn('w:w'), str(round(w*1440))); grid.append(el)
        t.autofit = False
        for index, values in enumerate([headers, *rows]):
            row = t.rows[0] if index == 0 else t.add_row()
            pr = row._tr.get_or_add_trPr()
            pr.append(OxmlElement('w:cantSplit'))
            if index == 0: pr.append(OxmlElement('w:tblHeader'))
            for cell, value, w in zip(row.cells, values, widths):
                cell.width = Inches(w); cell.text = str(value)
                cp = cell._tc.get_or_add_tcPr()
                for tag in ['shd', 'tcBorders', 'tcMar']:
                    for item in list(cp.findall(qn('w:'+tag))): cp.remove(item)
                sh = OxmlElement('w:shd'); sh.set(qn('w:fill'), '2F3B6B' if index == 0 else 'FFFFFF'); cp.append(sh)
                borders = OxmlElement('w:tcBorders')
                for edge in ['top','bottom','left','right']:
                    item=OxmlElement('w:'+edge)
                    for k,v in [('val','single'),('sz','4'),('color','B8C1D3')]:item.set(qn('w:'+k),v)
                    borders.append(item)
                cp.append(borders)
                margins=OxmlElement('w:tcMar')
                for edge, val in [('top',65),('bottom',65),('left',75),('right',75)]:
                    item=OxmlElement('w:'+edge);item.set(qn('w:w'),str(val));item.set(qn('w:type'),'dxa');margins.append(item)
                cp.append(margins)
                for p in cell.paragraphs:
                    p.paragraph_format.line_spacing=1.05;p.paragraph_format.space_after=Pt(1)
                    for r in p.runs:
                        r.font.name='Arial';r.font.size=Pt(9)
                        r.bold=index==0;r.font.color.rgb=RGBColor.from_string('FFFFFF' if index==0 else '000000')
        body.insert(len(body)-1,t._tbl)
        p=add('');p.paragraph_format.line_spacing=Pt(3);p.paragraph_format.space_after=Pt(2)
        return t

    def picture(path, caption, inches=None):
        p=add('');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next=True
        shape=p.add_run().add_picture(str(path),width=Inches(inches or width))
        shape._inline.docPr.set('descr',caption)
        p=add(caption);p.alignment=WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing=1.0
        for run in p.runs:run.italic=True;run.font.size=Pt(9)

    if compact:
        from compact_feature_assignment_content import write_compact
        write_compact(add, heading, sub, table, picture, old, width)
    else:
        headings = ['01 Introduction','02 Objective','03 Dataset and Feature Design',
                    '04 Literature Survey','05 Literature Summary and Research Gap',
                    '06 The Solution What Is Our Model','07 Architecture',
                    '08 Conclusion','09 References']
        heading('Contents')
        for text in headings:add(text,'contents')
        sub('Technical appendices')
        add('Feature formulas and units; Python implementation; verification and discrepancies; feature rankings; proposed group review; calculated values for every model input.')

        heading(headings[0])
        sub('1.1 What we are trying to classify')
        add('A heater, a fan and a regulated charger can draw very different currents from the same supply. The difference is not only in the amount of power they use. Current can lead or lag voltage, contain harmonics, and change differently when the supply voltage changes. These differences give us useful features for electrical load classification.')
        add('In this project, we built two separate classifiers. The first assigns a supplied load label to a timestamped appliance recording. The second uses the provided Excel dataset to predict load behaviour and circuit composition. We kept the datasets and their results separate because they describe different tasks.')
        sub('1.2 What a classifier does')
        add('A classifier learns from examples with known labels. Each example is represented by numbers called features, such as RMS current, power factor or a voltage-response ratio. During training, the classifier finds combinations of these values that help separate the classes. Once trained, it can assign a label to another example with the same feature format.')
        add('Our classifiers use decision trees. A tree follows numerical questions about the inputs until it reaches an output. Using many trees makes the prediction less dependent on one set of questions. The timestamped model averages predictions from randomized trees. The workbook model builds trees in sequence, with later trees improving the current prediction.')
        sub('1.3 Why the features need checking')
        add('A high score does not tell us whether a feature was calculated correctly. It also does not show whether a model will work on a different source of data. For this assignment, we checked the dataset contents, wrote down the formulas, recalculated the features that could be reproduced, and measured which inputs the trained configurations relied on most.')
        add('The workbook describes its loads as simulated. Its scores therefore tell us how well the model classifies those simulated examples. We have kept that distinction throughout the report.')

        heading(headings[1])
        sub('2.1 Project objective')
        add('Our aim is to classify electrical loads using features whose meaning and calculation we can explain. The assignment also requires us to document the data sources, timestamps, feature formulas, verification results and feature importance. The detailed calculations are included after the nine main sections.')
        table(['Model','Prediction required','Class labels'],[
            ['Timestamped appliance model','One label for a complete recording','R, I, RC, RLC, as supplied in the metadata'],
            ['Workbook model','One behaviour label and one circuit label for each row','Behaviour: CC, CP, CZ\nCircuit: R, L, C, RL, RC, LC, RLC']],[1.5,2.0,width-3.5])
        sub('2.2 Meaning of the behaviour labels')
        add('The behaviour label describes the response to a change in voltage. Under ideal conditions with fixed power factor, constant-current behaviour keeps current unchanged, constant-power behaviour keeps real power unchanged, and constant-impedance behaviour makes current proportional to voltage. These ideal cases help us interpret the added features.')
        table(['Behaviour','Ideal current response','Ideal power response'],[
            ['CC','Constant current','Power proportional to voltage'],
            ['CP','Current inversely proportional to voltage','Constant real power'],
            ['CZ','Current proportional to voltage','Power proportional to voltage squared']],[.85,2.7,width-3.55])
        add('The workbook uses mixtures with a dominant behaviour, so noisy rows do not have to follow these ideal relations exactly. Circuit labels describe the R, L and C combinations used in the simulation. For the other dataset, we preserve the label I exactly as provided because its original label definition has not been independently confirmed.')
        sub('2.3 What this assignment verifies')
        add('We verify the calculations available from the supplied tables and test the mathematical implementations on cases with known answers. Checking the original waveform extractor would also require the waveform files and its settings. Those were not supplied.')

        heading(headings[2])
        sub('3.1 Number of data sources and samples')
        add('We use two classification datasets. The first consists of a feature CSV and matching JSON metadata. The second is the supplied Excel workbook. That makes three supplied source files for two datasets. The workbook cites upstream demand profiles, but we did not add those profiles as another training dataset.')
        table(['Property','Timestamped dataset','Excel workbook'],[
            ['Supplied files','all_features.csv and meta_labeled.json','load_dataset_with_timestamp.xlsx, stored locally as source.xlsx'],
            ['Table size','209,554 windows and 64 columns','16,800 rows and 27 columns'],
            ['Classification samples','1,074 recordings','16,800 simulated load rows'],
            ['Electrical fields','54 precomputed descriptors','22 electrical columns'],
            ['Final fitted inputs','184 recording summaries + 64 missing indicators = 248','19 distinct original inputs + 7 additions = 26'],
            ['Time information','Elapsed start/end times and sample indices','Calendar timestamp and hour'],
            ['Development / evaluation','859 / 215 recordings','13,300 / 3,500 rows']],[1.4,2.45,width-3.85])
        sub('3.2 Which datasets contain timestamps')
        add('Both datasets contain time information. The appliance data uses elapsed time within a recording, not a calendar timestamp for every sample. Its metadata also includes a coarse collection date. The workbook has dates from 1 to 31 August 2022. These dates come from the demand profiles used to construct the simulated rows; they are not acquisition times for measured load waveforms. Neither dataset should be listed as having no time information.')
        add('For the timestamped task, houses are separated between development and evaluation. For the workbook, development uses 1 to 24 August and evaluation uses 25 to 31 August. House IDs and calendar dates control these splits; they are excluded from the predictor columns.')

        heading('Dataset sources and class balance')
        picture(ROOT/'models/timestamped-loads/outputs/assignment_dataset_balance.png',
                'Figure 1. Class counts for the two tasks. The workbook has 800 examples of each behaviour and circuit combination.')
        add('The appliance dataset contains 55 houses and 11 appliance types. It provides electrical descriptors computed over 500-sample windows at 30 kHz. Its structure is consistent with a PLAID-related source [R16], but we cannot establish the exact public release or the origin of the added load labels from the supplied files alone.')
        add('The workbook has four sheets: Dataset_with_timestamp, Feature guide, Read me and Source link. Its Read me describes circuit equations and ZIP mixtures used to generate labels and waveforms. It cites Samarendra Singh\u2019s Mendeley collection for demand-profile context [R15]. Those profiles set quantities such as size and time; they do not supply measured CC, CP or CZ labels.')
        add('One source detail remains unresolved. The workbook describes IITK profile intervals as five minutes, whereas the publisher describes 94 slots of 15 minutes for a daily curve. Those descriptions do not agree, and 94 such slots do not cover 24 hours. We record the discrepancy rather than choose an unsupported interpretation.')

        heading('Feature design and extraction')
        sub('3.3 Features for a complete recording')
        add('A recording has many windows, but it needs one prediction. We therefore take 23 selected measurement channels and calculate eight summaries for each: the 10th percentile, median, 90th percentile, interquartile range, early median, late median, trend slope and typical adjacent change rate. This gives 184 values for each recording.')
        add('The summaries describe both the usual signal level and how it changes. For example, median current describes a typical level, while the early and late medians distinguish the beginning from the end of a recording. The imputer fills unavailable values with training medians and adds 64 missing indicators. These indicators record availability and have no separate electrical meaning.')
        sub('3.4 The seven added workbook features')
        add('Three source columns repeat nominal measurements exactly: V_L2 equals Vrms, I_L2 equals Irms, and P_L2 equals P. Removing these copies leaves 19 original inputs. We then retain the following seven additions, giving the final model 26 inputs.')
        table(['Added feature','What it describes'],[
            ['current_voltage_exponent','Slope of log current against log voltage across four supplied voltage levels'],
            ['power_voltage_exponent','Slope of log real power against log voltage across the same levels'],
            ['current_relative_L0 and current_relative_L3','Current at low and high voltage divided by nominal current'],
            ['power_relative_L0 and power_relative_L3','Power at low and high voltage divided by nominal power'],
            ['harmonic_ratio','Current THD divided by voltage THD, with a small denominator floor']],[2.65,width-2.65])
        add('These additions express response and distortion directly, rather than asking a tree to infer every ratio from absolute values. Each uses values from its own row. No label, timestamp or neighbouring row is used. The appendices provide the formulas, units, code and calculated examples for all 274 fitted inputs across the two models.')

        heading(headings[3])
        sub('4.1 Related data and methods')
        add('We used the literature to understand the data and the learning methods. The sources below serve different purposes: some describe measurements, some explain classifiers, and others define the feature calculations. Their results are not directly comparable with our scores because the labels and evaluation sets differ.')
        table(['Reference','Relevant contribution','Use in this project'],[
            ['Medico et al. (2020) [R16]','PLAID voltage and current recordings for appliance identification at 30 kHz','Context for appliance signatures; not proof that our feature subset is an exact release'],
            ['Geurts et al. (2006) [R18]','Extra Trees, with randomized features and split thresholds','Algorithm used for the recording classifier'],
            ['Friedman (2001) [R19]','Gradient boosting through successive improvements to a loss function','Basis of the workbook classifier'],
            ['scikit-learn documentation [R20]','Histogram binning and boosted decision trees','Implementation and parameter definitions'],
            ['Singh (2023) [R15]','Published All India and IIT Kanpur demand profiles','Upstream context cited by the workbook']],[1.5,2.5,width-4.0])
        sub('4.2 References for mathematical features')
        add('Signal-processing documentation provides definitions for RMS, crest factor, moments, Fourier analysis and spectral descriptors [R01, R04\u2013R11]. The NumPy quantile documentation and NIST least-squares reference support the recording summaries and voltage-response slopes [R12, R13]. Power definitions are checked against electrical engineering references [R02, R03].')
        add('We also followed the documented interpretation of permutation importance [R14]. A large score drop indicates that a fitted model relies on an input. Correlated features can hide one another\u2019s importance, so a low rank alone is not a reason to remove a feature.')

        heading(headings[4])
        sub('5.1 What our work adds')
        add('The methods themselves are established. Our work applies them to the two supplied datasets and makes the feature calculations and evaluation choices explicit. A useful contribution at this stage is being able to trace a model input back to a source column, a formula and a calculated value.')
        add('For the recording model, this means converting window measurements into a fixed set of recording summaries and keeping connected houses together during validation. For the workbook, it means retaining a compact set of seven additions and checking them independently across all 16,800 rows.')
        sub('5.2 What is still missing')
        add('The largest open question is whether the workbook model will work on separately measured loads. Its labels and electrical features were produced by related simulation rules. A later-date split is useful within that dataset, but it does not establish performance on new physical devices or a different measurement system.')
        add('The other gap concerns the original feature extractor. We have the precomputed descriptors, but not the underlying waveforms or all extraction settings. We can verify algebraic relations in the tables and test a clearly defined implementation on known signals. We cannot use those checks to certify an unavailable source extractor.')
        sub('5.3 Limits of the present study')
        add('The workbook covers one month, so it cannot establish seasonal performance. We did not apply power-factor correction, add calendar inputs or deploy a live monitoring service. Those would require separate design decisions and validation. They are not part of the two saved classifiers described here.')
        add('The practical next step would be a controlled comparison on independently measured, labelled examples. For this assignment, we keep the supplied datasets and document the limits of the evidence we already have.')

        heading(headings[5])
        sub('6.1 Timestamped model using Extra Trees')
        add('The recording classifier is an ExtraTreesClassifier with 400 trees. Each tree tests feature thresholds, using randomness in the candidate features and split thresholds. At prediction time, the class probabilities from the trees are averaged and the class with the highest average is selected. Balanced class weights help account for unequal class counts.')
        add('The saved setting uses max_features = 0.5 and random_state = 42. Missing values are handled by a median imputer before classification. There is no neural-network backbone, and this model does not train through back-propagation or epochs.')
        sub('6.2 Workbook model using histogram gradient boosting')
        add('The workbook pipeline uses MultiOutputClassifier with a HistGradientBoostingClassifier for each target. One estimator learns the three behaviour classes and another learns the seven circuit classes. Both receive the same 26 features, but they are fitted separately.')
        add('Histogram gradient boosting groups continuous values into bins and builds small trees in sequence. Each new stage improves the current class scores by reducing classification loss. Our setting uses 250 boosting iterations, learning rate 0.07, at most 15 leaves per tree and L2 regularization of 1. Early stopping is disabled. In a multiclass task, an iteration can contain several trees, so 250 iterations does not mean 250 trees in total.')
        sub('6.3 Why we selected these models')
        add('Both datasets are tables of numerical features, and tree ensembles can learn nonlinear combinations without requiring a feature scaler. We selected the saved settings from the candidates evaluated on development folds. The workbook comparison also tested compact feature sets and retained the version with seven additions. This supports the chosen setting among the tested options; it does not establish a universal best classifier.')

        heading('Model results and feature importance')
        table(['Result','Timestamped model','Workbook model'],[
            ['Evaluation samples','215 recordings from other houses','3,500 rows from later dates'],
            ['Correct predictions','202 recordings','3,401 rows with both labels correct'],
            ['Accuracy','93.95%','Joint accuracy 97.17%'],
            ['Other metrics','Macro-F1 0.927502','Behaviour accuracy 99.23%\nCircuit accuracy 97.94%']],[1.4,2.05,width-3.45])
        sub('6.4 Why the workbook accuracy is high')
        add('The simulation gives the classes recognizable electrical patterns. Phase and distortion help separate circuit classes, while the voltage sweeps reveal dominant load behaviour. The added ratios and exponents make those patterns easier for the classifier to use. This explains why a high score is plausible on the supplied workbook.')
        add('The score should still be read with its evaluation history. The workbook holdout had already been examined, and the timestamped evaluation was repeated after duplicate-group correction. These are saved evaluation results, not fresh independent tests. Lowering the score deliberately would not make the experiment more valid; an independent evaluation would.')
        sub('6.5 How we ranked the features')
        add('We used the four development validation folds for each task. After fitting a separate copy of the final configuration, we shuffled one input and measured the drop in macro-F1. Each input was shuffled five times per fold, giving 20 score drops. No holdout rows were scored for the ranking.')
        add('Signed phase and current harmonic groups led the recording ranking. In the workbook, PF ranked first, phase angle second and the added harmonic ratio third. We include every rank and its variability in the appendices. These ranks describe model reliance, not physical causation or the result of retraining without an input.')

        heading(headings[6])
        picture(ROOT/'models/simulated-loads/outputs/assignment_architecture.png',
                'Figure 2. The two saved pipelines. Each model has its own input data, preprocessing and classifier.')
        sub('7.1 Training and prediction')
        add('During training, the feature code prepares the inputs and the imputer learns its medians from training rows. The classifier then learns from the corresponding labels. Validation rows use that fitted preprocessing, so their values do not set the training medians.')
        add('During prediction, the saved pipeline applies the same feature definitions, order and preprocessing. It then returns one load label for a recording, or two labels for a workbook row. The stored model.joblib contains this fitted pipeline; the Python files contain the code that builds and runs it.')
        add('Both models are in the same repository, under models/timestamped-loads and models/simulated-loads. They do not consume one another\u2019s predictions. The root run_model.py selects the required model for a demonstration.')

        heading('Running the models and showing the code')
        sub('7.2 Demonstration on this Mac')
        add('Open Terminal in the existing project folder and run the commands below. Each demonstration verifies the saved results and predicts labels for a small set of unlabelled development examples. Those examples demonstrate inference; they are not a new test set.')
        p=add('cd /Users/shantanusingh/Documents/ChatGPT/CTEE\nsource .venv/bin/activate\npython run_model.py list\npython run_model.py simulated demo\npython run_model.py timestamped demo')
        p.alignment=WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing=1.15
        for run in p.runs:run.font.name='Courier New';run.font.size=Pt(9)
        sub('7.3 Files to explain during the demonstration')
        table(['File or location','Role'],[
            ['run_model.py','Chooses the model and launches its commands'],
            ['models/simulated-loads/workbook_classifier/features.py','Calculates candidate electrical features; the final selector keeps 26 inputs'],
            ['models/simulated-loads/workbook_classifier/compact.py','Defines the compact feature experiment and final workbook configuration'],
            ['models/timestamped-loads/load_classifier/features.py','Calculates the recording summaries'],
            ['models/timestamped-loads/load_classifier/models.py','Defines candidate recording model pipelines'],
            ['Each model\u2019s runs folder','Saved fitted model, predictions, metrics and selection records'],
            ['docs/feature_assignment_analysis.py','Independent calculations, checks and development feature ranking']],[3.35,width-3.35])
        add('The existing presentation PDF contains the confusion matrices and class-level results. For this assignment, use the formula and verification appendices when asked how the feature values were checked.')

        heading(headings[7])
        sub('8.1 What we completed')
        add('We documented two datasets, checked their time information and mapped the inputs used by both classifiers. The recording model uses 184 summaries and 64 missing indicators. The workbook model uses 19 distinct original features and seven added features.')
        add('Independent calculations reproduced all 184 summaries for all 1,074 recordings and all seven additions for all 16,800 workbook rows within numerical tolerance. All 44 tests with known expected answers passed. The appendices also record rounding effects and the differences between total power factor, phase and fundamental reactive power.')
        add('The saved results show that both models learn useful patterns in their respective datasets. The workbook result is especially strong because its features reveal much of the structure used to generate the labels. That is a meaningful result for the simulation, with measured-data generalization still to be tested.')
        sub('8.2 Explanation for the project discussion')
        add('We started with the supplied data and checked what each column represents before discussing accuracy. For the timestamped data, we summarized each recording so it could receive one prediction. For the workbook, we kept 19 original inputs and added seven features that describe voltage response and distortion. We checked those calculations independently and ranked the inputs using development data only.')
        add('The recording classifier is Extra Trees, while the workbook uses two histogram gradient boosting classifiers. We can explain their decisions in terms of the features they use, but we do not claim that the high workbook score proves field performance. Our main result is a reproducible classification pipeline with documented features, tests and limitations.')

        # Retain the established twenty references and the complete numerical
        # appendices. Import their relationships and map paragraph styles to the
        # reference report instead of reconstructing equations or tables.
        copying=False;ref_section=False
        image_map={}
        appendix_rewrites={
            'The following allocation is proposed for the two named members. It is a review plan, not a claim that either member has already completed or signed off the work. Each member should inspect the assigned formulas, calculated examples and discrepancies, then explain that part in their own words. Both members should cross-review the ranking and final conclusion before submission.':
            'We propose the following review split. Shantanu and Aanyaa should each check the assigned formulas and examples, then explain that part in their own words. Both members should review the ranking and conclusion together before submission. The table is a plan; it does not record completed individual contributions.',
            'The report builder checks that its complete feature catalogue has 274 distinct rows, matching 248 A inputs and 26 B inputs. The catalogue records sample value, formula IDs, units, significance, verification scope and development ranking. Original source data, trained model artifacts and production Python files are preserved; separate hash comparison is recorded in docs/feature_assignment_delivery_verification.json.':
            'The feature catalogue contains all 274 fitted inputs: 248 for Dataset A and 26 for Dataset B. For each input, it records a sample value, formulas, units, purpose and validation rank. The calculations and report preparation leave the source datasets and saved classifiers unchanged. The verification JSON records the file checks.',
            'The workbook generates labels and measurements from related circuit and ZIP rules. Phase, distortion and voltage-response features expose much of that generated structure. Ratios and exponents make it easier for a classifier to recover the simulated rules. Strong scores therefore show success on this construction; they do not prove equal performance on measured field appliances. Artificially reducing accuracy would not improve validity. The useful response is honest provenance, separated validation and measured-data evaluation when it becomes available.':
            'The workbook uses related circuit and ZIP rules to generate its labels and electrical values. Phase, distortion and voltage response reveal much of that structure, and the added ratios make it easier for the classifier to use. This helps explain the high score. An independent test on measured loads would tell us more about generalization than deliberately reducing the accuracy.',
            'The earlier development comparison already selected 19 original plus seven added inputs. Keeping this frozen final version maintains consistency with its stored reports and predictions. The helper feature function still computes other candidate quantities internally; the selector excludes them from the fitted classifier. The assignment does not count those unused candidates as final inputs.':
            'The development comparison selected 19 original inputs and seven additions. We keep that final version so this analysis refers to the same model as the saved predictions. Although the helper computes other candidates, the selector passes only the retained 26 columns to the classifier.',
            'We can defend the implemented summary and added-feature calculations, their mathematical references, their internal source consistency checks and their development-only rankings. We cannot independently certify raw waveform extraction, physical load labels or field generalization from these tables alone. The supplied workbook remains a simulation-based classification experiment.':
            'The evidence supports our summary calculations, added features, mathematical references and development rankings. It does not verify the unavailable waveform extractor or establish accuracy on physical field loads. The workbook results describe the supplied simulation.',
        }
        from docx.text.paragraph import Paragraph
        for original in old.element.body:
            text=''.join(original.itertext()) if original.tag==qn('w:p') else ''
            p=Paragraph(original,old._body) if original.tag==qn('w:p') else None
            if p is not None and p.text=='09 References' and p.style.style_id=='Heading1':copying=True;ref_section=True
            if not copying or original.tag==qn('w:sectPr'):continue
            element=deepcopy(original)
            if p is not None:
                para=Paragraph(element,doc._body)
                if para.text=='Appendix A Feature construction and measurement units':ref_section=False
                if para.text in appendix_rewrites:replace_text(para,appendix_rewrites[para.text])
                style_id=para._p.pPr.pStyle.val if para._p.pPr is not None and para._p.pPr.pStyle is not None else 'Normal'
                if style_id in ['Heading1','Heading2','Heading3']:
                    # Source heading styles carry the reference colour and rule.
                    for run in para.runs:
                        run.font.color.rgb=None
                    para.paragraph_format.space_before=Pt(9 if style_id=='Heading1' else 6)
                    if style_id=='Heading1':para.paragraph_format.page_break_before=True
                else:
                    para.style=doc.styles['Normal']
                    para.paragraph_format.line_spacing=1.08
                    para.paragraph_format.space_after=Pt(6)
                    for run in para.runs:
                        if run.font.name!='Courier New':
                            run.font.name='Arial'
                            if run.font.size is None:run.font.size=Pt(10.5)
                if p.text=='09 References':replace_text(para,headings[8])
            # Import every image, retaining exact source image bytes.
            for blip in element.iter(qn('a:blip')):
                old_id=blip.get(qn('r:embed'))
                if not old_id:continue
                if old_id not in image_map:
                    blob=old.part.related_parts[old_id].blob
                    image_map[old_id]=doc.part.get_or_add_image(BytesIO(blob))[0]
                blip.set(qn('r:embed'),image_map[old_id])
            for inline in element.iter(qn('wp:inline')):
                ext=inline.find(qn('wp:extent'))
                if ext is not None and int(ext.get('cx'))>available:
                    factor=available/int(ext.get('cx'));ext.set('cx',str(available));ext.set('cy',str(round(int(ext.get('cy'))*factor)))
                    for shape_ext in inline.iter(qn('a:ext')):
                        if 'cx' in shape_ext.attrib:
                            shape_ext.set('cx',str(available));shape_ext.set('cy',ext.get('cy'))
            if element.tag==qn('w:tbl'):
                grid=element.find(qn('w:tblGrid'))
                if grid is not None:
                    total=sum(int(x.get(qn('w:w'))) for x in grid)
                    ratio=min(1,(available/635)/total)
                    for child in grid:child.set(qn('w:w'),str(round(int(child.get(qn('w:w')))*ratio)))
                    for cell_width in element.iter(qn('w:tcW')):
                        cell_width.set(qn('w:w'),str(round(int(cell_width.get(qn('w:w')))*ratio)))
            body.insert(len(body)-1,element)

    # Resolve duplicate drawing IDs after retaining the source emblem.
    for index,pr in enumerate(doc.element.body.iter(qn('wp:docPr')),1):pr.set('id',str(index))
    doc.core_properties.title='Electrical Load Classification and Feature Analysis'
    doc.core_properties.author='Shantanu Singh and Aanyaa Sinha'
    doc.core_properties.last_modified_by='Shantanu Singh and Aanyaa Sinha'
    doc.core_properties.subject='Feature extraction and dataset analysis'
    doc.core_properties.comments=''
    # Use a temporary serialization, then preserve all opaque reference parts.
    serialized=BytesIO();doc.save(serialized)
    overrides={'word/document.xml','word/_rels/document.xml.rels',
               'word/styles.xml','docProps/core.xml','[Content_Types].xml'}
    with zipfile.ZipFile(reference) as baseline, zipfile.ZipFile(BytesIO(serialized.getvalue())) as edited:
        with zipfile.ZipFile(OUTPUT,'w',zipfile.ZIP_DEFLATED) as final:
            for item in baseline.infolist():
                final.writestr(item,edited.read(item.filename) if item.filename in overrides else baseline.read(item.filename))
            for name in edited.namelist():
                if name not in baseline.namelist():final.writestr(name,edited.read(name))
    assert hashlib.sha256(reference.read_bytes()).hexdigest()==reference_hash
    result=Document(OUTPUT)
    visible='\n'.join(p.text for p in result.paragraphs)
    assert all(text in visible for text in ['01 Introduction','02 Objective','03 Dataset and Feature Design','04 Literature Survey','05 Literature Summary and Research Gap','06 The Solution What Is Our Model','07 Architecture','08 Conclusion','09 References'])
    assert not any(name in visible for name in ['PUSHPIT','VIJAYA','SANSKRITI'])
    assert len(result.inline_shapes)==(25 if compact else 29)
    with zipfile.ZipFile(reference) as z,zipfile.ZipFile(OUTPUT) as out:
        changed=[name for name in z.namelist() if z.read(name)!=out.read(name)]
        assert set(changed)<=overrides,changed
    print(OUTPUT)
    print(json.dumps({'reference_sha256':reference_hash,'changed_reference_parts':changed,
                      'inline_shapes':len(result.inline_shapes),'paragraphs':len(result.paragraphs)},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--source',type=Path,default=OUTPUT)
    parser.add_argument('--compact',action='store_true',help='Write the nineteen-page presentation version')
    args=parser.parse_args()
    build(args.reference,args.source,args.compact)
