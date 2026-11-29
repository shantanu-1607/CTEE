"""Build the consolidated Word submission from verified analysis artifacts.

Run with the document runtime Python. Equation rendering needs the document
runtime Node executable and NODE_PATH pointing to its bundled node_modules.
The ML calculations and figures are built separately with the project's .venv.
"""
import argparse
import csv
import inspect
import json
import os
from pathlib import Path
import subprocess
import textwrap

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from feature_assignment_catalogue import FORMULAS, MEASUREMENTS, OPERATORS, WORKBOOK, REFERENCES

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/'docs'
TIM = ROOT/'models/timestamped-loads'
SIM = ROOT/'models/simulated-loads'
DATA = json.loads((DOCS/'feature_assignment_analysis.json').read_text())
FAMILIES = {f[0]:f for f in FORMULAS}

def csv_rows(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))

def number(value, digits=7):
    return format(float(value), f'.{digits}g')

def chunk(items, n):
    return [items[i:i+n] for i in range(0,len(items),n)]

def shade(cell, fill):
    element=OxmlElement('w:shd');element.set(qn('w:fill'),fill);cell._tc.get_or_add_tcPr().append(element)

def prohibit_split(row):
    row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))

class Report:
    def __init__(self, equation_dir):
        self.doc=Document()
        self.equation_dir=equation_dir
        self.sizes=json.loads((equation_dir/'sizes.json').read_text())
        section=self.doc.sections[0]
        section.page_width=Inches(8.5);section.page_height=Inches(11)
        section.top_margin=section.bottom_margin=Inches(.85)
        section.left_margin=section.right_margin=Inches(1)
        section.header_distance=section.footer_distance=Inches(.35)
        for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption']:
            style=self.doc.styles[name];style.font.name='Arial';style.font.color.rgb=RGBColor(0,0,0)
            style.paragraph_format.space_after=Pt(6)
        for style in self.doc.styles:
            ppr=style.element.find(qn('w:pPr'))
            if ppr is not None:
                for border in list(ppr.findall(qn('w:pBdr'))):ppr.remove(border)
        normal=self.doc.styles['Normal'];normal.font.size=Pt(10.5)
        normal.paragraph_format.line_spacing=1.08
        for name,size in [('Title',25),('Heading 1',17),('Heading 2',12),('Heading 3',11)]:
            style=self.doc.styles[name];style.font.size=Pt(size)
            style.paragraph_format.space_before=Pt(9 if name!='Title' else 0)
        self.doc.styles['Title'].font.bold=True
        self.doc.styles['Caption'].font.size=Pt(9)
        # Page numbers are useful for an extended academic submission.
        foot=section.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.RIGHT
        run=foot.add_run('Feature extraction and dataset analysis  |  ');run.font.size=Pt(8)
        field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');foot._p.append(field)
        self.doc.core_properties.title='Electrical Load Feature Extraction and Dataset Analysis'
        self.doc.core_properties.subject='Common assignment with formulas, calculations, verification and ranking'
        self.doc.core_properties.author='Shantanu Singh and Aanyaa Sinha'
        self.doc.core_properties.keywords='Electrical loads, feature extraction, validation, ranking'
        self.doc.core_properties.comments=''

    def page(self, title):
        p=self.doc.add_heading(title,1)
        p.paragraph_format.page_break_before=True

    def p(self, text='', style=None):
        return self.doc.add_paragraph(text,style)

    def h(self, text):
        return self.doc.add_heading(text,2)

    def table(self, headers, rows, widths, font=9):
        t=self.doc.add_table(rows=1, cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER
        t.autofit=False
        for col,width in zip(t.columns,widths):col.width=Inches(width)
        borders=OxmlElement('w:tblBorders')
        for edge in ['top','left','bottom','right','insideH','insideV']:
            el=OxmlElement('w:'+edge);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
        t._tbl.tblPr.append(borders)
        for i,values in enumerate([headers,*rows]):
            cells=t.rows[0].cells if i==0 else t.add_row().cells
            row=t.rows[i];prohibit_split(row)
            if i==0:
                repeat=OxmlElement('w:tblHeader');row._tr.get_or_add_trPr().append(repeat)
            for index,(cell,value,width) in enumerate(zip(cells,values,widths)):
                cell.width=Inches(width);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                tcpr=cell._tc.get_or_add_tcPr();margins=OxmlElement('w:tcMar')
                for edge,size in [('top',45),('bottom',45),('left',75),('right',75)]:
                    item=OxmlElement('w:'+edge);item.set(qn('w:w'),str(size));item.set(qn('w:type'),'dxa');margins.append(item)
                tcpr.append(margins)
                cell.text=str(value)
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after=Pt(0);paragraph.paragraph_format.space_before=Pt(0)
                    paragraph.paragraph_format.line_spacing=1.03
                    for run in paragraph.runs:
                        run.font.name='Arial';run.font.size=Pt(font)
                        if i==0:run.bold=True;run.font.color.rgb=RGBColor(255,255,255)
                shade(cell,'234A70' if i==0 else ('F2F5F7' if i%2==0 else 'FFFFFF'))
        spacer=self.p();spacer.paragraph_format.space_after=Pt(0)
        spacer.paragraph_format.line_spacing=Pt(3)
        spacer.add_run().font.size=Pt(1)
        return t

    def picture(self,path,caption,width=6.25):
        p=self.p();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True
        shape=p.add_run().add_picture(str(path),width=Inches(width))
        shape._inline.docPr.set('descr',caption)
        self.p(caption,'Caption')

    def formula(self, id):
        _,title,latex,explanation,refs=FAMILIES[id]
        self.h(f'{id}  {title}')
        self.equation(id)
        self.p(explanation+f' References {refs}.')

    def equation(self, id):
        p=self.p();p.paragraph_format.keep_with_next=True
        size=self.sizes[id]
        width=min(6.3,size['width']/400)
        shape=p.add_run().add_picture(str(self.equation_dir/f'{id}.png'),width=Inches(width))
        shape._inline.docPr.set('descr',self.sizes[id]['alt'])

    def code(self,text,font=8.2):
        p=self.p();p.paragraph_format.line_spacing=1.0;p.paragraph_format.space_after=Pt(0)
        # A code block may flow across pages, but individual source lines remain
        # intact and Word wraps long lines visually without changing the code.
        run=p.add_run(text);run.font.name='Courier New';run.font.size=Pt(font)
        return p

def build(equation_dir):
    r=Report(equation_dir)
    a=DATA['datasets']['timestamped'];b=DATA['datasets']['workbook']
    ar=csv_rows(TIM/'outputs/assignment_feature_ranking.csv');br=csv_rows(SIM/'outputs/assignment_feature_ranking.csv')
    ag=csv_rows(TIM/'outputs/assignment_measurement_group_ranking.csv')
    ari={x['feature']:x for x in ar};bri={x['feature']:x for x in br}
    r.doc.add_paragraph('Electrical Load Feature Extraction and Dataset Analysis','Title')
    r.p('Common assignment submission  |  27 November 2026','Subtitle')
    r.table(['Group member','Roll number'],[['Shantanu Singh','BTECH/10232/24'],['Aanyaa Sinha','BTECH/10789/24']],[3.3,3.2],11)
    r.p('This report analyzes the features used by two electrical load classifiers. It documents two classification datasets, explains the mathematical meaning of each retained feature, recomputes derived values, checks expected results, and ranks inputs using development validation data.')
    r.p('The analysis reproduces all 184 timestamped recording summaries and all seven added workbook features within numerical tolerance. The two tasks have 248 and 26 fitted input columns respectively. Strong classification scores must be interpreted with the source labels, simulated workbook construction, feature correlation and evaluation limitations described here.')
    r.h('Submission contents')
    for heading in ['01 Introduction','02 Objective','03 Dataset and Feature Design','04 Literature Survey','05 Literature Summary and Research Gap','06 The Solution What Is Our Model','07 Architecture','08 Conclusion','09 References']:
        r.p(heading)
    r.p('Technical appendices follow the nine main sections: detailed formulas, executable Python, verification, feature rankings, member review allocation and complete calculated input values.')
    r.page('01 Introduction')
    r.p('Electrical loads differ in how much current they draw, how current responds to voltage, and how phase and harmonics relate voltage to current. A supervised classifier learns patterns in these quantities from labelled examples. This project uses interpretable electrical features rather than learning directly from raw waveform images.')
    r.p('Two tasks are kept separate. The timestamped appliance task assigns one supplied R, I, RC or RLC label to an entire recording. The workbook task predicts both dominant behaviour and circuit class for each simulated load. Their labels, sources and units of observation differ, so they are not pooled into a common accuracy claim.')
    r.p('The feature analysis matters because high accuracy alone cannot establish that inputs are correctly computed or that labels represent measured physics. The report therefore separates mathematical authenticity, reproducibility from the available tables, validation performance and the remaining limits of source provenance.')
    r.doc.add_heading('02 Objective',1)
    r.p('The objective is to produce a reproducible feature extraction and dataset analysis for both supplied classification datasets, while preserving the two existing trained model pipelines.')
    r.table(['Assignment requirement','Location in this document'],[
      ['Data sources and timestamps','Dataset description and provenance'],
      ['Feature definitions and reliable formulas','Mathematical definitions F01 to F12, T01 to T05 and A01 to A04'],
      ['Implementation and calculated values','Python implementation and complete feature appendices'],
      ['Verification and discrepancies',f'Identity checks, {DATA["analytic_tests_passed"]} analytic tests and interpretation'],
      ['Feature ranking and basis','Development permutation ranking and all 274 ranked inputs'],
      ['Group responsibilities','Proposed review allocation and reproducibility instructions']],[2.5,4.0],10)
    r.p('Companion evidence consists of the Python analysis script, calculated feature CSVs, validation CSVs and ranking CSVs stored in the existing repository. The appendices show one calculated example for every fitted input, and the CSVs contain all sample values.')

    r.page('03 Dataset and Feature Design')
    r.p('There are two independent classification datasets. Their authoritative supplied inputs are three files: one timestamped feature CSV, its matching JSON metadata, and one Excel workbook. The workbook names two upstream load profile tables from one published collection; these are provenance context, not additional independently downloaded training datasets.')
    r.table(['Attribute','Dataset A  Timestamped records','Dataset B  Supplied workbook'],[
      ['Primary files','all_features.csv and meta_labeled.json','source.xlsx copied from load_dataset_with_timestamp.xlsx'],
      ['Size on disk',f'{(TIM/"data/raw/all_features.csv").stat().st_size:,} bytes for feature CSV',f'{(SIM/"data/workbook/source.xlsx").stat().st_size:,} bytes'],
      ['Raw shape','209,554 windows and 64 columns','16,800 rows and 27 columns'],
      ['Classification samples','1,074 recording summaries','16,800 simulated load rows'],
      ['Raw electrical fields','54 precomputed electrical or statistical fields','22 electrical fields; 19 after exact duplicate columns are removed'],
      ['Retained model inputs','23 measurements × 8 summaries = 184; plus 64 missing indicators = 248','19 original distinct inputs + 7 additions = 26'],
      ['Time information','Elapsed window start and end times; sample indices','Calendar timestamp and hour from source profile readings'],
      ['Timestamp absent','Neither classification dataset is time-free','Neither classification dataset is time-free'],
      ['Targets','R, I, RC and RLC supplied labels','Behaviour CC, CP, CZ and circuit R, L, C, RL, RC, LC, RLC'],
      ['Development and evaluation','859 records from 43 houses; 215 from 12 other houses','13,300 rows on Aug 1 to 24; 3,500 on Aug 25 to 31, 2022']
    ],[1.4,2.55,2.55],9.3)
    r.p('Dataset A spans 55 houses and 11 appliance types. Its 30 kHz sampling and 500-sample windows imply 1/60 second per window. Recordings have 60 to 806 windows. Elapsed times reset for each recording and are not calendar acquisition timestamps. Metadata collection_time such as July 2013 is coarse context rather than a sample-level time series.')
    r.p('Dataset B has four sheets: Dataset_with_timestamp, Feature guide, Read me and Source link. Its timestamps cover 1 to 31 August 2022. They originate from source load profile readings and must not be described as physical acquisition times for the simulated load waveforms. Calendar time, hour, sample IDs and labels are excluded from predictors.')

    r.page('Source provenance and class distributions')
    r.picture(TIM/'outputs/assignment_dataset_balance.png','Figure 1  Sample counts for the two separate tasks. Dataset B also has 5,600 rows per behaviour and 800 rows per behaviour and circuit combination.')
    r.p('Dataset A is a supplied set of precomputed electrical window features with house and appliance metadata. Its structure and sampling are consistent with a PLAID-related appliance collection [R16], but the exact public release, added load-label origin and extraction code have not been independently authenticated. Public paper totals differ from the supplied subset, so the paper does not establish an exact file identity. The label I is preserved exactly; its intended physical meaning is not independently confirmed.')
    r.p('Dataset B explicitly describes simulated electrical loads. Its Read me sheet states that IITK profile readings set load size and time, while an All India profile sets grid stress. Labels and waveforms then come from circuit equations and ZIP mixtures, with dominant behaviour weight 0.65 to 1.0. It describes 128 samples per cycle, 10-cycle windows, sensor noise, harmonics and voltage sweeps. These are workbook provenance statements; the original generator and waveform arrays are not supplied.')
    r.p('The workbook cites Samarendra Singh, Mendeley Data version 1, DOI 10.17632/dyd858nvmc.1, published 19 June 2023 under CC BY 4.0 [R15]. Its source profiles do not themselves provide the classification labels. The workbook assumes a load unit and size conversion, so that scale is a construction assumption rather than a verified source measurement.')
    r.p('A provenance discrepancy remains: the workbook describes IITK readings at 5-minute intervals, while the publisher description says a 24-hour curve has 94 slots of 15 minutes. Since 94 × 15 minutes is not 24 hours, and no upstream files were imported for this analysis, the original profile granularity cannot be independently resolved here. The supplied workbook is analyzed as received.')
    r.p('The workbook has 8,400 normal-condition and 8,400 tougher-condition rows according to its documentation. Tougher conditions include additional noise, drift and distortion. This balance helps controlled evaluation but does not establish the frequency of these conditions in deployed appliances.')

    r.page('04 Literature Survey')
    r.p('The survey distinguishes data resources, established classifier methods and the implementation used here. It motivates the choices without claiming a new algorithm or comparing scores from different tasks as though they shared a benchmark.')
    r.h('Appliance measurement data')
    r.p('Medico and colleagues describe PLAID, a high-frequency voltage and current appliance dataset sampled at 30 kHz [R16]. It provides individually metered appliance records and supports appliance identification research. This establishes the value of waveform signatures, but the supplied timestamped feature subset has different counts and added load labels. The paper therefore supports context rather than authentication of the supplied CSV or its label mapping.')
    r.h('Extremely randomized trees')
    r.p('Geurts, Ernst and Wehenkel introduced Extra Trees, which randomizes both feature choice and split thresholds in a tree ensemble [R18]. Combining diverse trees can reduce variance and learn nonlinear feature interactions. This is the established algorithm used for the timestamped task. The project contribution is the recording representation and controlled evaluation on the supplied features, rather than a new form of tree learning.')
    r.h('Gradient boosting and histogram implementation')
    r.p('Friedman formulates gradient boosting as stagewise function approximation driven by a loss gradient [R19]. The scikit-learn histogram implementation bins continuous values and fits boosted trees using multiclass log loss [R20]. This motivates an efficient tabular learner for the workbook. Our multi-output wrapper trains one estimator per target; it does not create a joint physical circuit simulator or explicitly model dependence between the two target predictions.')
    r.h('Load profile provenance')
    r.p('Singh publishes the All India and IIT Kanpur load profile collection [R15]. The workbook cites this collection for load size, time and grid context, then generates classification labels through a separate simulation process. The source publication is therefore a provenance reference, not evidence that the workbook contains measured CC, CP or CZ examples.')
    r.h('Feature interpretation')
    r.p('Authoritative signal-processing documentation defines RMS, moments, phase, harmonic ratios and spectral descriptors [R01 to R13]. The permutation importance documentation explains model-specific score drops and the masking effects of correlation [R14]. These references guide the mathematical validation and interpretation in the technical appendices.')

    r.page('05 Literature Summary and Research Gap')
    r.table(['Prior work or resource','What it provides','Gap addressed in this project'],[
      ['PLAID measurement paper [R16]','Measured appliance waveform context','Represent the supplied windows at recording level and document unverified source label lineage'],
      ['Extra Trees [R18]','Established randomized tree ensemble','Apply a fixed classifier to transparent electrical summaries with house and duplicate grouping'],
      ['Gradient boosting [R19 R20]','Established nonlinear tabular classification','Use a compact set of row-local response features with forward-date validation'],
      ['Published profile collection [R15]','Upstream demand profile context','Distinguish the source profiles from separately simulated circuit labels'],
      ['Mathematical and ranking references [R01 to R14]','Definitions and interpretation principles','Map every final input to a formula, calculated example and validation ranking']
    ],[1.5,2.1,2.9],10)
    r.p('The practical gap is traceability in this particular project: source timestamps, feature definitions, model input counts and high classification scores need a single auditable account. This report contributes that account through independent recomputation, analytic expected-value tests and complete rankings. It does not claim that these features, tree methods or ratios are novel research inventions.')
    r.p('A broader unresolved gap is transfer to real measured loads for the workbook task. A forward-date split within a common simulator tests temporal partitions of that construction; it does not create a new population of physical devices. Validation on separately acquired measured waveforms and independently verified labels is still needed before a field-performance claim can be made. No additional dataset is introduced in this assignment.')
    r.p('Another unresolved gap is the original feature extractor. Without waveform arrays and exact extraction settings, the source spectral, moment and phase conventions cannot be certified from a plausible formula alone. The report marks that boundary, rather than presenting analytic fixture success as proof of source authenticity.')

    r.page('06 The Solution What Is Our Model')
    r.h('Timestamped classifier')
    r.p('The first solution converts each ordered recording into 184 robust temporal summaries, fills missing values using training medians, adds 64 binary availability indicators and fits an ExtraTreesClassifier. The selected setting uses 400 trees, balanced class weights, max_features 0.5 and random seed 42. The prediction is the class with the highest average probability across trees. Each tree asks a sequence of numerical threshold questions about the recording features.')
    r.h('Workbook classifier')
    r.p('The final workbook model keeps 19 distinct original inputs and seven calculated features, for 26 fitted columns. SelectedElectricalFeatures is followed by a median imputer and MultiOutputClassifier wrapping HistGradientBoostingClassifier. Separate estimators predict behaviour and circuit. Each uses 250 boosting iterations, learning rate 0.07, maximum 15 leaves and L2 regularization 1, with early stopping disabled and seed 42. Multiclass boosting can fit multiple trees per iteration, so 250 iterations should not be described as exactly 250 total trees.')
    r.p('In simple terms, boosting begins with class scores and repeatedly adds small trees that improve the loss. Later trees correct remaining patterns in the current prediction. A learning rate controls how strongly each update contributes. The classifiers can learn interactions such as phase direction with distortion and voltage response without a manually written rule for every class.')
    r.h('Why these choices were made')
    r.p('The saved experiments compared declared candidate pipelines using development validation. Timestamped selection used four house-grouped folds. Workbook selection used four expanding-date folds, followed by a compact six-or-seven-addition comparison. The retained seven-addition setting maximized the declared mean target macro-F1 among those tested settings. This is evidence for the chosen tested configuration, not proof of a globally optimal algorithm or feature subset.')
    r.p('The current models are tree ensembles rather than neural networks. They have feature extraction, preprocessing and tree prediction stages; they do not have convolutional layers, recurrent layers or training epochs. The new assignment calculations audit the final configurations without replacing saved model parameters.')
    r.table(['Saved result','Timestamped task','Workbook task'],[
      ['Evaluation size','215 recordings from held-out houses','3,500 simulated rows on later dates'],
      ['Accuracy','202/215 = 93.95 percent','Both targets correct: 3,401/3,500 = 97.17 percent'],
      ['Additional metric','Macro-F1 0.927502','Behaviour 99.23 percent; circuit 97.94 percent'],
      ['Interpretation','Repeated evaluation after duplicate-group correction','Previously examined holdout; descriptive re-evaluation']
    ],[1.25,2.5,2.75],9.5)

    r.page('07 Architecture')
    r.picture(SIM/'outputs/assignment_architecture.png','Figure 2  Two separate model pipelines in one repository. Neither pipeline consumes the other model outputs. Calendar dates and house IDs control splits rather than entering the fitted predictor matrix.',6.4)
    r.p('At training time, features are calculated from allowed measurements, preprocessing is fitted on the training fold and labels are used only to fit the classifier. At inference time, the saved preprocessing and feature order are reused before a prediction is produced. No label is available to the feature function. Training-only preprocessing prevents validation data from setting imputation medians.')
    r.p('Both models stay in separate existing directories: models/timestamped-loads and models/simulated-loads. The root run_model.py routes demonstrations to the intended package. Trained model.joblib files contain fitted pipelines, while Python source files contain the implementation. Calculated feature CSVs and ranking evidence are stored in each model outputs directory.')

    r.page('08 Conclusion')
    r.p('The project has two independent classification datasets with time information. Dataset A supplies 209,554 windows summarized into 1,074 recording samples, with 248 fitted columns after missing indicators. Dataset B supplies 16,800 simulated load rows with 19 distinct original inputs and seven retained additions, totaling 26 fitted columns.')
    r.p(f'Independent computation reproduces all timestamped summaries and added workbook features within numerical tolerance. All {DATA["analytic_tests_passed"]} analytic expected-value checks pass. Source algebraic checks agree within floating-point or propagated rounding bounds. The remaining phase, reactive-power and spectral interpretation issues are explicitly documented rather than hidden.')
    r.p('Development permutation ranking identifies signed phase and current harmonics as influential timestamped measurement groups, while PF, phase angle and harmonic ratio lead the workbook ranking. Because feature correlation can mask individual contributions, these are model-reliance rankings rather than causal statements or instructions to remove lower-ranked columns.')
    r.p('The workbook score is high partly because its physical features reflect the same simulation rules that generated its labels. The defensible conclusion is that the model learns those supplied simulated patterns well. It has not established performance on real measured field loads. The report preserves the final model, explains its limitations and provides reproducible feature evidence for academic review.')
    r.h('Short oral explanation')
    r.p('We used two separate datasets and kept their tasks separate. We converted timestamped appliance windows into recording summaries, and for the workbook we retained 19 original measurements plus seven voltage-response and harmonic features. We verified the formulas with reliable references, independently recalculated the derived values and tested known mathematical cases. We ranked features only on development validation folds. The high workbook score is plausible because the data and labels share circuit simulation rules, so we present it as simulation performance and do not claim measured field accuracy.')

    for page,refs in enumerate(chunk(REFERENCES,7),1):
        r.page('09 References' if page==1 else f'References continued {page}')
        if page==1:r.p('References support definitions and provenance cited by ID. The 20 percent temporal boundaries, row response ratios, denominator floor and retained feature choice are declared project designs. Web access date is 27 November 2026. No full standard text or unavailable raw extractor is claimed to have been audited.')
        for id,author,title,description,url in refs:
            r.h(f'{id}  {title}');r.p(f'{author}. {description}')
            p=r.p(url)
            for run in p.runs:run.font.size=Pt(9)

    r.page('Appendix A Feature construction and measurement units')
    r.h('Timestamped recording representation')
    r.p('For each recording, sort windows by elapsed start time and compute eight summaries for each of the 23 selected measurement channels. The resulting field name is measurement__statistic, for example i_rms__median. Timing determines aggregation; appliance type, house, status, location, labels and IDs never enter the classifier as input columns.')
    r.table(['Operator','Formula','What it adds'],[[x,y,z] for x,y,z in OPERATORS],[1.0,.85,4.65],10)
    r.p('Percentiles, IQR and early or late medians retain their measurement units. Slope and step have those units per second. For dimensionless input channels, their slopes and steps are rates per second. Missing indicators are dimensionless binary values. Every measurement, its significance, its base formula and all eight calculated values are listed in the timestamped appendices.')
    r.h('Workbook representation')
    r.p('The source has 22 electrical fields, but V_L2 equals Vrms, I_L2 equals Irms and P_L2 equals P on every row. Removing these exact aliases leaves 19 original inputs. Seven additions are calculated within each row: two voltage exponents, four relative responses and one harmonic ratio. No feature uses either target, another row or calendar time. Full names, units, significance and sample values appear in the workbook appendix.')
    r.p('Raw waveform extraction and our feature extraction are different levels of computation. We reproduce recording summaries and workbook additions from available tables. For precomputed RMS, moments and spectral descriptors, we provide reliable mathematical references and declared analytic implementation tests. Those tests validate the formulas and our implementation; they cannot certify unknown source extractor settings without the original waveforms.')

    for title,ids in [
      ('Magnitude and power definitions',['F01','F02','F03']),
      ('Waveform shape definitions',['F04','F05','F06']),
      ('Frequency phase and harmonic definitions',['F07','F08','F09']),
      ('Spectral and impedance definitions',['F10','F11','F12']),
      ('Recording summary definitions',['T01','T02','T03','T04']),
    ]:
        r.page(title)
        if ids[0]=='F01':r.p('Notation: N waveform samples; v and i are simultaneous voltage and current; fs is sampling frequency. For recording summaries, M is the number of windows and m the number of finite values. Asterisks denote complex conjugation. Formula IDs map directly to the appendices and implementation.')
        for id in ids:r.formula(id)

    r.page('Missing data duplicate control and source conventions')
    r.formula('T05')
    r.table(['Check','Observed result','Treatment'],[
      ['Missing source windows','Eight harmonic or spectral channels each have 1,972 missing windows','Skip nonfinite values during summary calculation'],
      ['Missing summaries','448 cells across 64 summary columns; 7 rows per affected column','Development medians and 64 binary flags'],
      ['Recording duplicates','5 identical summary pairs; 1,069 distinct input rows','Linked houses stay together in grouped folds'],
      ['Duplicate house connection','House 11 and house 19 are connected by identical inputs','54 duplicate-connected groups across 55 houses'],
      ['Workbook input quality','No missing retained inputs or identical full input rows','No missing indicators fitted for this workbook'],
      ['Workbook source keys','No repeated source timestamp and column key','Unique source keys do not imply measured load labels']
    ],[1.55,2.45,2.5],9.3)
    r.p('The duplicate recording pairs are 234/389, 235/390, 236/391, 237/392 and 238/393. Their linked houses are both in development and kept in the same fold; identical inputs do not cross these train-validation boundaries. Evaluation uses separate houses. Duplicate correction preceded the current saved evaluation; the evaluation was subsequently repeated, so it should not be described as an untouched one-time assessment.')
    r.p('Open source conventions are recorded rather than silently guessed: original waveform windowing, detrending, peak handling, zero-crossing zero rules, moment bias correction, kurtosis convention, fundamental estimator, harmonic cutoff, spectral magnitude versus power weighting, entropy base and normalization, and HF cutoff. The reference implementation declares its own settings. Dataset values remain unchanged.')

    r.page('Seven workbook additions and their physical meaning')
    for id in ['A01','A02','A03','A04']:r.formula(id)
    r.p('The nominal four sweep levels are 90, 95, 100 and 105 percent, but the calculation uses the actual supplied voltage values, which include variation. Applying logarithms to nominal percentages alone would discard that information. The final selector retains only the seven additions listed; other candidate features in make_features are not fitted inputs.')

    # Embed the exact independent Python implementation as printed source.
    source=(DOCS/'feature_assignment_analysis.py').read_text()
    def function(name,next_name):
        return source[source.index('def '+name+'('):source.index('\ndef '+next_name+'(')].strip()
    r.page('Python implementation of recording summaries')
    r.p('The independent implementation below uses Python sorting and statistics rather than the production NumPy quantile and dot-product path. STATISTICS is ordered as p10, median, p90, iqr, early, late, slope, step. Full execution, input checks and evidence export are in docs/feature_assignment_analysis.py.')
    r.code(function('quantile','independent_summary')+'\n\n'+function('independent_summary','independent_added'),8)

    r.page('Python implementation of workbook additions')
    r.p('This implementation independently solves the log-log regression using numpy.linalg.lstsq. Production uses a centered dot-product slope. Matching both paths provides a useful cross-check beyond calling the same feature function twice. Only the seven selected columns are compared and retained.')
    r.code(function('independent_added','identity'),8.5)
    r.picture(SIM/'outputs/assignment_voltage_response.png','Figure 3  Actual supplied voltage sweeps for representative normal-condition R-circuit rows, one per behaviour. Current and power are normalized within each row. These examples illustrate the added features; they are not additional acquired measurements.')

    r.page('Python reference waveform implementation')
    r.p('The reference below implements the declared waveform formulas for analytic tests. It uses uncorrected Pearson moments, a strict crossing count, a one-sided power spectrum, no DC spectral contribution and a 45 to 65 Hz fundamental search. It does not replace the supplied extractor. Both current and voltage THD are implemented and tested.')
    waveform=function('reference_waveform','analytic_tests')
    lines=waveform.splitlines()
    # Split at a meaningful source boundary to keep the printed source readable.
    cut=next(i for i,line in enumerate(lines) if line.strip().startswith('return {'))
    r.code('\n'.join(lines[:cut]),8.5)
    r.page('Python reference waveform output formulas')
    r.p('Continuation of reference_waveform. The return values use the intermediate variables defined on the previous page. The formulas are implemented in docs/feature_assignment_analysis.py; the tests are in analytic_tests in the same file.')
    r.code('\n'.join(lines[cut:]),8.3)
    r.p('Known analytic fixtures use generated sine waves and ideal voltage response arrays exclusively as implementation tests. They are not extra training data and are not used to change either trained classifier. The test sine has 12,000 samples at 12 kHz, 50 Hz, 230 V RMS, 10 A RMS and a 60-degree current lag. Expected P is 1,150 W, S is 2,300 VA and PF is 0.5.')
    r.p('A 10 percent third harmonic gives THD 0.1 and power-weighted centroid (50 + 0.01 × 150) / 1.01 = 50.990099 Hz. A 2 kHz component with amplitude ratio 0.2 gives HF energy ratio 0.04 / 1.04 = 0.0384615. The Nyquist fixture separately checks the one-sided endpoint weighting.')

    r.page('Verification against supplied values')
    r.p('All 184 summaries were independently recomputed for all 1,074 recordings: 197,616 cells, comprising 197,168 finite values and 448 matching missing cells. Maximum finite absolute error is 1.82 × 10^-12. The comparison uses rtol 10^-9 and atol 10^-8. All 64 missing indicators and development-only imputation medians also match the saved pipeline.')
    r.p('All 117,600 added workbook values, seven per row across 16,800 rows, match the production feature functions at rtol and atol 10^-10. Calculations use float64. Printed samples are rounded for readability; the exported CSVs preserve calculation precision.')
    checks=[x for x in DATA['identity_checks'] if x['type']=='identity check']
    labels={'A S equals Vrms times Irms':'A  S = Vrms × Irms','A nonactive magnitude':'A  Nonactive magnitude','A true power factor':'A  PF = P / S','A i crest factor':'A  Current crest factor','A v crest factor':'A  Voltage crest factor','A sin_phi':'A  Sine of supplied phase','A cos_phi':'A  Cosine of supplied phase','A elapsed window duration':'A  Window duration','B S from rounded voltage and current':'B  S from rounded V and I','B true PF from rounded P and S':'B  PF from rounded P and S','B RMS voltage-current ratio':'B  Zmag from rounded V and I'}
    r.table(['Identity','Rows','Maximum absolute error','Outside bound'],[[labels[x['check']],f"{x['rows_checked']:,}",number(x['max_abs_error'],5),x['outside_tolerance']] for x in checks],[2.75,.7,1.9,1.15],9.2)
    r.p('Timestamped S uses tolerance 10^-8 + 10^-9 |S|; nonactive magnitude uses 10^-6 + 10^-8 |N_a|; PF, crest and phase checks use 10^-8. Duration uses 10^-12 seconds and confirms t_end minus t_start equals (end_sample minus start_sample plus 1) / 30,000. The sample endpoint is inclusive and elapsed-time end exclusive. These checks establish internal consistency rather than independent sensor calibration.')
    r.p('Workbook values are rounded to four decimals. We propagate e = 0.00005 through products and ratios instead of expecting exact equality. For apparent power the bound is e(|V| + |I|) + e + e². Ratio bounds account for rounding of both numerator and denominator, plus the rounded supplied result. Every checked row is within its corresponding bound; the script records the full formulas.')

    tests=csv_rows(DOCS/'feature_assignment_analytic_tests.csv')
    for index,rows in enumerate(chunk(tests,22),1):
        r.page(f'Analytic expected value checks {index}')
        r.p(f'These tests compare known mathematical results with the declared implementation, independently of source table identities. All {len(tests)} tests pass. Absolute tolerances account for floating-point arithmetic and finite sampling of sine extrema. A zero expected value can have a very small calculated numerical residue.')
        r.table(['Test','Expected','Calculated','Tolerance','Pass'],[[x['test'],number(x['expected'],6),number(x['calculated'],6),number(x['tolerance'],2),'Yes' if x['passed']=='True' else 'No'] for x in rows],[2.85,1.0,1.15,.8,.7],8.8)
        if index==len(chunk(tests,22)):
            r.p('The linear summary fixture is t = [0, 1, 2, 3, 4], x = [3, 5, 7, 9, 11]. It checks every summary operator, including slope 2 and step 2. Ideal current exponents are 0, -1 and 1 for CC, CP and CZ, while power exponents are 1, 0 and 2. These ideal limits validate the regression calculation; they are not expected to hold exactly for mixed, noisy workbook rows.')

    r.page('Discrepancies and interpretation')
    r.h('True power factor is not always cosine of phase')
    r.p('On Dataset A, PF and cos_phi differ by more than 0.001 in 173,675 of 209,554 windows; the largest absolute difference is 1.003239. On Dataset B, PF and cos(phi_deg) differ by more than 0.001 on 4,130 of 16,800 rows, with maximum difference 0.0438331. These are diagnostic comparisons, not failed identities: PF uses total waveform power, while cosine of fundamental phase is a displacement quantity. Harmonics, low-power windows and extraction choices can separate them.')
    r.h('Fundamental reactive power needs fundamental RMS')
    r.p('Using total S × sin(phi) to reconstruct workbook Q1 gives a maximum error of 10,163.904 var and 14,348 rows outside a 0.1 var diagnostic threshold. This is the wrong identity under distortion because Q1 uses fundamental voltage and current. The following approximate correction follows from RMS and THD definitions F01 and F09 [R01 R02].')
    r.equation('D01')
    r.p('This correction reduces the maximum residual to 8.66869 var and the mean residual to 0.417821 var. It assumes negligible DC and consistent harmonic bands; 7,767 rows still exceed 0.1 var.')
    q=DATA['q1_discrepancy_example']
    r.table(['Example sample','Supplied Q1','Total RMS estimate','THD adjusted estimate'],[[q['sample_id'],number(q['supplied_Q1']),number(q['total_rms_prediction']),number(q['thd_adjusted_prediction'])]],[1.3,1.6,1.8,1.8],10)
    r.p('Remaining residuals cannot be assigned to one cause without the underlying waveform windows, generator and exact harmonic definitions. Rounding, differing analysis bands, DC and windowing are possible explanations, not verified diagnoses. No source value has been overwritten to force agreement.')
    r.h('Why the workbook classifier scores highly')
    r.p('The workbook generates labels and measurements from related circuit and ZIP rules. Phase, distortion and voltage-response features expose much of that generated structure. Ratios and exponents make it easier for a classifier to recover the simulated rules. Strong scores therefore show success on this construction; they do not prove equal performance on measured field appliances. Artificially reducing accuracy would not improve validity. The useful response is honest provenance, separated validation and measured-data evaluation when it becomes available.')

    r.page('Feature ranking method and evaluation boundaries')
    r.formula('V01')
    r.p('Ranking uses private clones of each frozen final configuration, fitted on the existing four development training folds. Saved production models and data splits are not replaced. For each fold and feature, five deterministic permutations are paired across columns using seed 2026 + 100 × fold + repeat. This yields 20 score drops per input. No holdout row is scored to create the ranking.')
    r.p('Dataset A folds group by houses and duplicate connections. Dataset B uses expanding dates: train Aug 1 to 8 and validate 9 to 12; train 1 to 12 and validate 13 to 16; train 1 to 16 and validate 17 to 20; train 1 to 20 and validate 21 to 24. Means of the four baseline validation macro-F1 scores are 0.905618 for A and 0.984722 for B. The B metric is the average of behaviour and circuit macro-F1.')
    r.p('Individual ranking permutes a column after feature transformation and imputation. This measures reliance of the fitted classifier on that column; it does not estimate a causal effect or the accuracy of a model retrained without it. Because physically related columns are correlated, individual shuffling can produce unrealistic combinations and can hide redundant importance. Negative values are retained and tied means are ordered alphabetically without implying a meaningful difference.')
    r.p('For Dataset A, a second analysis jointly permutes all eight summaries and any missing flags belonging to one source measurement, using the same permutation within that group. This preserves within-group relationships and helps interpret correlated summary families. It still does not preserve relationships across different measurement channels. Group and individual importance values must not be added together or treated as comparable accuracy contributions.')
    r.p('SD in the tables and error bars is sample standard deviation across folds and permutations. It describes variability; it is not a confidence interval or a test of significance. Features with a small or negative mean drop have not been proved useless. No additional pruning or retraining decision is made from these assignment rankings.')
    r.h('Existing classifier context')
    r.p('Dataset A uses 400 extremely randomized trees, balanced class weights and half the input columns as candidate features per split. It summarizes 184 inputs, adds 64 missing flags, and averages tree class probabilities. Dataset B uses two histogram gradient boosting classifiers, one per target, each with 250 boosting iterations, learning rate 0.07, at most 15 leaves per tree and L2 regularization 1. Trees are added sequentially to reduce classification loss. The final feature pipeline provides 26 columns; it fits no missing flags on the complete workbook.')
    r.p('Saved evaluation context: A has 202 correct answers out of 215 held-out-house recordings, accuracy 93.95 percent and macro-F1 0.927502. B has 3,401 jointly correct rows out of 3,500, joint accuracy 97.17 percent, behaviour accuracy 99.23 percent and circuit accuracy 97.94 percent. B is a descriptive re-evaluation of a previously examined holdout, not a fresh independent test. The tasks differ, so these accuracies are not a fair head-to-head ranking of classifiers.')

    r.page('Timestamped measurement group ranking')
    r.picture(TIM/'outputs/assignment_feature_ranking.png','Figure 4  Top twelve measurement groups by mean validation macro-F1 drop. Each group includes its eight summaries and any missing flags. Error bars show SD across 20 drops.',6.1)
    r.table(['Rank','Measurement','Mean drop','SD'],[[x['rank'],x['measurement'],number(x['mean_macro_f1_drop'],6),number(x['sd_macro_f1_drop'],6)] for x in ag],[.5,3.0,1.5,1.5],8.5)

    r.page('Workbook feature ranking and practical conclusions')
    r.picture(SIM/'outputs/assignment_feature_ranking.png','Figure 5  Top twelve workbook inputs. Error bars show SD, not a confidence interval. The complete 26-input ranking and sample values appear in the workbook appendix.',6.1)
    r.p('PF, phase angle and harmonic_ratio have the largest individual drops. The added harmonic ratio ranks third, low-voltage power ratio fourth and current exponent fifth. This is consistent with the simulated circuit and dominant behaviour rules, although importance alone does not prove a physical mechanism.')
    r.p('Of the seven retained additions, current_relative_L3 and power_relative_L3 have small individual drops, and power_voltage_exponent is also less influential than the first three inputs. Correlation with the other sweep measurements and ratios can explain part of this pattern. Their ranking is evidence for a future controlled ablation study, not grounds for changing the final model during this assignment.')
    r.p('The earlier development comparison already selected 19 original plus seven added inputs. Keeping this frozen final version maintains consistency with its stored reports and predictions. The helper feature function still computes other candidate quantities internally; the selector excludes them from the fitted classifier. The assignment does not count those unused candidates as final inputs.')
    r.h('What can be defended from the evidence')
    r.p('We can defend the implemented summary and added-feature calculations, their mathematical references, their internal source consistency checks and their development-only rankings. We cannot independently certify raw waveform extraction, physical load labels or field generalization from these tables alone. The supplied workbook remains a simulation-based classification experiment.')

    r.page('Group review allocation and reproducibility')
    r.p('The following allocation is proposed for the two named members. It is a review plan, not a claim that either member has already completed or signed off the work. Each member should inspect the assigned formulas, calculated examples and discrepancies, then explain that part in their own words. Both members should cross-review the ranking and final conclusion before submission.')
    r.table(['Member','Primary review responsibility','Cross review'],[
      ['Shantanu Singh\nBTECH/10232/24','Source files, sample counts and time fields; F01 to F06 and F12; T01 to T05; all magnitude, power and waveform-shape summary rows; missing flags and duplicates.','Review the seven added features, log slope fixture, workbook ranking and provenance description.'],
      ['Aanyaa Sinha\nBTECH/10789/24','F07 to F11; harmonic and spectral summary rows; all 26 workbook inputs and A01 to A04; source formula references and Q1 discrepancy.','Review quantile and trend fixtures, imputation medians, timestamped group ranking and source counts.']
    ],[1.35,3.1,2.05],9.4)
    r.h('Reproduce the calculations on this Mac')
    r.code('cd /Users/shantanusingh/Documents/ChatGPT/CTEE\nsource .venv/bin/activate\npython docs/feature_assignment_analysis.py --compute\npython docs/feature_assignment_analysis.py --rank both --repeats 5\npython docs/build_feature_assignment_charts.py',9)
    r.p('The first command recomputes summaries, additions, identities and analytic tests. Ranking is more time-consuming because private validation models are fitted and each feature is permuted. It writes assignment evidence under the existing outputs directories and does not replace production model.joblib files. Existing trained-model demonstrations use python run_model.py simulated demo and python run_model.py timestamped demo.')
    r.h('Where to show the implementation')
    r.table(['File relative to repository root','Role'],[
      ['docs/feature_assignment_analysis.py','Independent formulas, cross-checks, analytic tests, ranking and CSV export'],
      ['models/timestamped-loads/load_classifier/features.py','Production recording feature extraction'],
      ['models/simulated-loads/workbook_classifier/features.py','Production additions and final feature selector'],
      ['docs/feature_assignment_catalogue.py','Feature definitions, references and mathematical family mapping'],
      ['docs/build_feature_assignment_document.py','Rebuild this report from computed evidence'],
      ['docs/build_feature_assignment_charts.py','Build figures from the supplied tables and saved rankings']
    ],[3.65,2.85],9)

    r.page('Calculated feature evidence and integrity')
    r.p('Every fitted input appears in the next appendices. Timestamped tables use recording 1 and workbook tables use sample S00001. A timestamped row is identified by its measurement heading plus the operator, for example v_rms and p10 form v_rms__p10. Numerical samples are displayed to seven significant digits. Importance values are shown to six significant digits. Use the CSVs when exact calculation precision is needed.')
    r.table(['Existing output location','Contents'],[
      ['models/timestamped-loads/outputs/','assignment_recomputed_summaries.csv: all 1,074 × 184 summaries; assignment_model_feature_values.csv: all 1,074 × 248 imputed inputs; assignment_summary_verification.csv: error per summary'],
      ['models/simulated-loads/outputs/','assignment_model_feature_values.csv: all 16,800 × 26 model inputs; assignment_added_verification.csv: error per addition'],
      ['Both model outputs directories','assignment_feature_ranking.csv, assignment_ranking_folds.csv and assignment_ranking_protocol.json'],
      ['Timestamped outputs directory','assignment_measurement_group_ranking.csv: all 23 groups'],
      ['docs/','feature_assignment_verification.csv, feature_assignment_analytic_tests.csv, feature_assignment_analysis.json and feature_assignment_feature_catalogue.csv']
    ],[2.4,4.1],9.3)
    r.h('Source fingerprints')
    for title,value in [('A feature CSV',a['raw_sha256']),('A metadata JSON',a['metadata_sha256']),('B supplied workbook',b['source_sha256'])]:
        r.p(title+'  SHA256');r.code(value,8)
    r.p('The report builder checks that its complete feature catalogue has 274 distinct rows, matching 248 A inputs and 26 B inputs. The catalogue records sample value, formula IDs, units, significance, verification scope and development ranking. Original source data, trained model artifacts and production Python files are preserved; separate hash comparison is recorded in docs/feature_assignment_delivery_verification.json.')

    # A: 184 physical summaries. Three measurement groups per page.
    catalogue=[]
    for page,measurements in enumerate(chunk(MEASUREMENTS,3),1):
        r.page(f'Timestamped calculated feature values {page}')
        if page==1:r.p('All columns below are independently reproduced from the supplied windows. Rank is among all 248 fitted A inputs. Base formula refers to the physical source quantity; the operator formula defines the recording summary. Source verification scope does not imply independent sensor or label authentication.')
        for name,family,units,meaning,scope in measurements:
            heading=r.h(name);heading.paragraph_format.space_before=Pt(6);heading.paragraph_format.space_after=Pt(3)
            for run in heading.runs:run.font.size=Pt(10.5)
            description=r.p(f'Base formula {family}. Units {units}; slope and step use {units} per second. {meaning} Source check scope: {scope}.')
            description.paragraph_format.space_after=Pt(3);description.paragraph_format.line_spacing=1
            for run in description.runs:run.font.size=Pt(9)
            rows=[]
            for operator,formula,significance in OPERATORS:
                field=f'{name}__{operator}';rank=ari[field];sample=a['sample_model_input'][field]
                rows.append([operator,formula,number(sample),rank['rank'],number(rank['mean_macro_f1_drop'],6),number(rank['sd_macro_f1_drop'],6)])
                catalogue.append(dict(dataset='A',feature=field,base_formula=family,extraction_formula=formula,units=units+('/s' if operator in ['slope','step'] else ''),significance=meaning+' '+significance,verification_scope='independent summary reproduced; source '+scope,sample_id=1,sample_value=sample,rank=int(rank['rank']),mean_macro_f1_drop=rank['mean_macro_f1_drop'],sd_macro_f1_drop=rank['sd_macro_f1_drop']))
            r.table(['Operator','Formula','Record 1 value','Rank','Mean drop','SD'],rows,[.7,.6,1.55,.5,1.6,1.55],8.7)

    # A: missing flags. Every flag has the full source summary name.
    flags=[x for x in ar if x['feature'].startswith('missingindicator_')]
    flags.sort(key=lambda x:x['feature'])
    for page,rows in enumerate(chunk(flags,22),1):
        r.page(f'Timestamped missing indicator values {page}')
        r.p('Each input name is missingindicator_ followed by the source summary shown below. Formula T05 gives 1 for missing and 0 for finite before imputation. Record 1 has no missing values in these columns, so every displayed flag is 0. Rank is among all 248 A inputs. Missing flags are verified against source missing masks; they have no independent electrical meaning.')
        values=[]
        for x in rows:
            name=x['feature'];short=name.removeprefix('missingindicator_');sample=a['sample_model_input'][name]
            values.append([short,number(sample),x['rank'],number(x['mean_macro_f1_drop'],5),number(x['sd_macro_f1_drop'],5)])
            catalogue.append(dict(dataset='A',feature=name,base_formula='T05',extraction_formula='T05',units='binary',significance='Availability of '+short,verification_scope='exact missing mask and training median verified',sample_id=1,sample_value=sample,rank=int(x['rank']),mean_macro_f1_drop=x['mean_macro_f1_drop'],sd_macro_f1_drop=x['sd_macro_f1_drop']))
        r.table(['Source summary for flag','Value','Rank','Mean drop','SD'],values,[3.0,.5,.5,1.0,1.0],9)

    # B: all 19 originals and 7 additions, in model input order.
    for page,features in enumerate(chunk(WORKBOOK,13),1):
        r.page(f'Workbook calculated feature values {page}')
        r.p('Values are from supplied sample S00001, labelled CZ and RC. Ranking is among the 26 workbook inputs. Original fields are supplied precomputed measurements; added fields are independently reproduced. Formula F08 for Q1 requires fundamental RMS. See the discrepancy discussion before using total RMS with phase.')
        rows=[]
        for name,family,units,meaning in features:
            x=bri[name];sample=b['sample_features'][name]
            rows.append([name,family,number(sample),x['rank'],number(x['mean_macro_f1_drop'],6),number(x['sd_macro_f1_drop'],6)])
            added=name in {row[0] for row in WORKBOOK[19:]}
            catalogue.append(dict(dataset='B',feature=name,base_formula=family,extraction_formula=family,units=units,significance=meaning,verification_scope='independent addition reproduced' if added else 'supplied source value; waveform extractor unavailable',sample_id='S00001',sample_value=sample,rank=int(x['rank']),mean_macro_f1_drop=x['mean_macro_f1_drop'],sd_macro_f1_drop=x['sd_macro_f1_drop']))
        r.table(['Feature','Formula','S00001 value','Rank','Mean drop','SD'],rows,[2.05,.7,1.1,.45,1.1,1.1],8.8)
        r.h('Necessity and units for these features')
        for name,family,units,meaning in features:
            p=r.p(f'{name} ({units})  {meaning}.');p.paragraph_format.space_after=Pt(3)
            for run in p.runs:run.font.size=Pt(9)

    r.page('Source columns excluded from fitted inputs')
    r.p('Dataset A retains 23 of its 54 supplied electrical descriptors. The 31 excluded electrical columns are inventoried below; they are not counted among extracted model inputs, not imputed for the classifier, and not assigned a model importance rank. Their presence in the source does not mean they were used. Several are algebraic alternatives, extra waveform summaries or equivalent-element estimates whose interpretation requires source conventions.')
    excluded=[('Additional waveform summaries','v_mean, i_mean, v_rms_ac, i_rms_ac, v_peak, i_peak, v_pp, i_pp, i_std'),
      ('Energy and instantaneous power extrema','energy_Wh, p_inst_max, p_inst_min'),
      ('Total RMS derived indices','Z_ohm, R_eff_ohm'),
      ('Fundamental phasor quantities','v1_rms, i1_rms, phase_deg, P1_W, Q1_var, S1_VA, D_distortion_VA, Z1_ohm, R1_ohm, X1_ohm, Y1_siemens, G1_siemens, B1_siemens'),
      ('Equivalent elements and extra harmonic descriptors','L_equiv_H, C_equiv_F, i_odd_even_ratio, i_harm_phase_h3_deg')]
    r.table(['Excluded electrical family','Source field names'],excluded,[2.0,4.5],9.5)
    r.p('Dataset A also excludes ID and the labels or metadata appliance_type, load, status and location. Window index and start or end sample fields support ordering and time checks; t_start_s and t_end_s support summaries without becoming standalone classifier inputs. Supplied peaks and phase are used in validation checks even though they are not fitted inputs.')
    r.p('Dataset B excludes the three exact nominal aliases V_L2, I_L2 and P_L2. It also excludes sample_id, behaviour, circuit, timestamp and hour as predictors. The helper calculates candidate current and power fit errors, L1 relative ratios and phase encodings, but the final selector does not pass them to the model. The final count remains 19 original plus seven added features.')

    assert len(catalogue)==274
    assert len({(x['dataset'],x['feature']) for x in catalogue})==274
    assert set(x['feature'] for x in catalogue if x['dataset']=='A')==set(ari)
    assert set(x['feature'] for x in catalogue if x['dataset']=='B')==set(bri)
    with (DOCS/'feature_assignment_feature_catalogue.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(catalogue[0]));writer.writeheader();writer.writerows(catalogue)
    output=DOCS/'feature_assignment_submission.docx';r.doc.save(output)
    print(output)
    print('Complete feature catalogue:',len(catalogue),'inputs')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--equation-dir',type=Path,default=Path('/tmp/ctee-feature-assignment/equations'))
    parser.add_argument('--node',required=True)
    args=parser.parse_args()
    args.equation_dir.mkdir(parents=True,exist_ok=True)
    input=args.equation_dir/'formulas.json';input.write_text(json.dumps(FORMULAS))
    subprocess.run([args.node,str(DOCS/'render_feature_equations.cjs'),str(input),str(args.equation_dir)],check=True)
    build(args.equation_dir)

if __name__=='__main__':
    main()
