"""Build both manuscript formats from one source, from the project root."""
from pathlib import Path
import csv, json, hashlib
from xml.sax.saxutils import escape
from docx import Document
from docx.shared import Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor
from PIL import Image
from pypdf import PdfReader

base=Path('experiments/cesnet')
def read(path):
    with Path(path).open() as f: return list(csv.DictReader(f))
lock=base/'final_test/freeze.json'
assert hashlib.sha256(lock.read_bytes()).hexdigest()=='7769a5222d944974af470d501b26cb2a68cdae84b9d088fb406df6e7e84db291'
metrics={(int(r['horizon']),r['model']):r for r in read(base/'final_test/metrics.csv')}
assert len(metrics)==30 and all(int(r['n'])==14578 for r in metrics.values())
deltas={(int(r['horizon']),r['model'],r['reference']):r for r in read(base/'final_test/intervals.csv') if r['block']=='360'}
mil={r['model']:r for r in read('experiments/milan_week/metrics.csv')}
out=Path('paper/traffic_forecasting')
title='Forecast horizon and the value of signal decomposition for network traffic prediction'
for k,v in [('T','times'),('B','arialbd'),('A','arial')]:
    pdfmetrics.registerFont(TTFont(k,'C:/Windows/Fonts/'+v+'.ttf'))
W,H=A4
x=60
w=W-2*x
pdf=Canvas(str(out.with_suffix('.pdf')),pagesize=A4)
pdf.setTitle(title)
pdf.setAuthor('')
doc=Document()
doc.core_properties.title=title
doc.core_properties.author=''
s=doc.sections[0]
s.page_height=Pt(H); s.page_width=Pt(W)
s.left_margin=s.right_margin=Pt(x)
s.top_margin=s.bottom_margin=Pt(51)
s.footer_distance=Pt(29)
f=s.footer.paragraphs[0]
f.alignment=2
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');f._p.append(field)
ink='18232F';blue='154E65'
styles={'p':('T',11.8,15.4,0,8,ink),'h':('B',19,24,0,12,'000000'),
 'title':('B',24,28,0,14,'000000'),'sub':('B',12,16,6,5,blue),
 'cap':('B',9.5,13,5,5,blue),'note':('A',9.3,12.4,0,8,'405366'),
 'ref':('T',11,13.5,0,8,ink)}
pg=0
def font(run,k,size,color):
    run.font.name='Times New Roman' if k=='T' else 'Arial'
    run.font.size=Pt(size);run.bold=k=='B';run.font.color.rgb=RGBColor.from_string(color)
def page():
    global pg,y
    if pg:
        print('Page',pg,'bottom clearance',round(y-52))
        pdf.showPage()
    pg+=1;y=H-56
    pdf.setFillColor(HexColor('#49606E'));pdf.setFont('A',9)
    pdf.drawRightString(W-x,30,str(pg))
def p(t,style='p'):
    global y
    k,size,line,b,a,c=styles[style]
    y-=b
    v=Paragraph(escape(t),ParagraphStyle(style,fontName=k,fontSize=size,leading=line,textColor=HexColor('#'+c),splitLongWords=1))
    y-=v.wrap(w,900)[1];v.drawOn(pdf,x,y);y-=a
    q=doc.add_paragraph(style={'h':'Heading 1','title':'Title','sub':'Heading 2'}.get(style,'Normal'))
    fmt=q.paragraph_format;fmt.space_after=Pt(a);fmt.space_before=Pt(b);fmt.line_spacing=Pt(line-.5)
    if style=='h' and pg>1:fmt.page_break_before=True
    font(q.add_run(t),k,size,c)
    if style=='title':
        pr=doc.styles['Title']._element.get_or_add_pPr()
        for el in pr.findall(qn('w:pBdr')):pr.remove(el)
def sub(t):p(t,'sub')
def cap(t):p(t,'cap')
def note(t):p(t,'note')
def start(t):page();p(t,'h')
def table(rows,widths):
    global y
    t=doc.add_table(rows=0,cols=len(widths));t.autofit=False
    for c,frac in zip(t.columns,widths):c.width=Pt(w*frac)
    for i,row in enumerate(rows):
        cells=t.add_row().cells
        xx=x;y-=20
        bg=blue if not i else ('EEF4F6' if i%2 else 'FAFBFC')
        fg='FFFFFF' if not i else ink
        k='B' if not i or row[0]=='XGBoost' else 'A'
        pdf.setFillColor(HexColor('#'+bg));pdf.rect(x,y,w,20,fill=1,stroke=0)
        for j,(v,frac,cell) in enumerate(zip(row,widths,cells)):
            size=9.3
            while pdfmetrics.stringWidth(v,k,size)>w*frac-14:size-=.2
            assert size>=8,(v,size)
            pdf.setFont(k,size);pdf.setFillColor(HexColor('#'+fg))
            if j:pdf.drawRightString(xx+w*frac-6,y+6.5,v)
            else:pdf.drawString(xx+6,y+6.5,v)
            xx+=w*frac
            cell.width=Pt(w*frac)
            fill=OxmlElement('w:shd');fill.set(qn('w:fill'),bg);cell._tc.get_or_add_tcPr().append(fill)
            q=cell.paragraphs[0];q.alignment=2 if j else 0
            q.paragraph_format.space_before=Pt(3);q.paragraph_format.space_after=Pt(3)
            q.paragraph_format.line_spacing=Pt(13)
            font(q.add_run(v),k,size,fg)
    y-=8
def fig(path):
    global y
    img=Image.open(path)
    height=w*img.height/img.width
    y-=height;pdf.drawImage(path,x,y,width=w,height=height)
    q=doc.add_paragraph();q.paragraph_format.space_after=Pt(2);q.add_run().add_picture(path,width=Pt(w-1))
    y-=3

page()
p(title,'title')
sub('Abstract')
p('Does decomposing an hour of network traffic help predict traffic five minutes ahead as much as an hour ahead? We compared raw, Haar wavelet and variational mode decomposition (VMD) inputs for two recurrent architectures on CESNET-AGG23. Each forecast used only measurements available at its origin. We evaluated ten methods on 14,578 held-out targets per horizon. Both transforms reduced mean absolute error (MAE) for both architectures at 60 minutes, while all eight shorter-horizon comparisons favored raw inputs on average. XGBoost achieved the lowest MAE at 5, 15 and 60 minutes, at 300.27, 384.08 and 652.40 Mbps. At five minutes its lead over ridge regression was only 0.80 Mbps. At 60 minutes, VMD improved the gated recurrent unit by 37.85 Mbps but increased median CPU latency from 1.56 to 4.91 ms. A separate replication on Milan mobile activity reproduced two published statistical forecasts. Restricting the decomposition to observations available before the forecast week increased MAE from 2.733 to 2.834 activity units. Together, these results show why evaluation must specify both the lead time and the information available to the transform.')
note('Keywords    Network traffic forecasting, wavelets, variational mode decomposition, forecast evaluation, TreeSHAP')
sub('1   Introduction')
p('A network operator forecasting demand five minutes ahead can often start with the current load. An hour ahead, the recent direction of traffic may matter more. A decomposition that separates a slowly varying level from short fluctuations could help a model distinguish these patterns. Yet the transform also costs time, and a smoothed historical series can contain information that was unavailable when the forecast would have been issued.')
p('We ask when a decomposition improves prediction under a common information constraint, how large that gain is relative to simple alternatives, and what it costs to compute. The distinction between improving a particular recurrent model and improving on the strongest practical baseline is central to this comparison.')
p('We make two empirical contributions. First, we compare input representations within two recurrent architectures and benchmark them against linear, tree and lookup forecasts at matched origins. Second, we reproduce a published week-ahead experiment and quantify how its preprocessing boundary affects the reported error. We use numerical checks, CPU measurements and feature attributions to interpret these results.')
start('2   Related work and study design')
sub('2.1   Forecast horizons and decomposition')
p('Ferreira et al. [1] compare statistical and neural approaches to network traffic forecasting and provide code for their Milan experiments. Saha et al. [2] examine variable forecast horizons for proactive network management. The protocols answer different operational questions. A fixed-origin forecast commits to a complete future path. A rolling forecast can incorporate newly observed traffic each time the origin advances.')
p('Mao [3] used Haar wavelets to separate network traffic by timescale before forecasting. Variational mode decomposition estimates a collection of modes with concentrated frequency content [4]. Liu et al. [5] combined wavelet and VMD features for traffic forecasting and scheduling in edge cloud networks. These studies establish prior use of both transforms in this domain. We compare them separately so that each has a direct raw-input counterpart.')
p('Our research question concerns the conditions under which a representation helps. A fair comparison must keep the target timestamps, information available to each method and model selection procedure explicit [6]. Even a chronological split can give optimistic results if preprocessing earlier in the pipeline uses later observations. We examine that risk directly in Section 6.')
sub('2.2   CESNET data and forecast origins')
p('CESNET-AGG23 [7] aggregates traffic on CESNET2 in one-minute intervals. We converted bytes per second to decimal megabits per second (Mbps) by multiplying by eight and dividing by one million. The 96,882 observed minutes and 301 missing minutes form a regular grid of 97,183 positions. We left gaps in place and excluded examples with missing targets, incomplete histories or unavailable daily references.')
p('Let t denote the target minute and h the horizon in minutes. The forecast origin is t − h. Each learned model receives the 60 consecutive readings from t − h − 59 through t − h, inclusive. The target is the throughput during minute t. Thus a 60-minute forecast predicts one minute of traffic an hour later. It does not estimate the average load over the intervening hour.')
cap('Table 1. Chronological split and last permitted fitting label in dataset time')
table([['Horizon','Fitting rows','Last fitting label','Validation targets','Test targets']]+
 [[f'{h} min',f"{v['n']:,}",v['last_label'][5:16],'14,577','14,578'] for h,v in json.loads(lock.read_text())['fits'].items()],[.14,.17,.23,.25,.21])
note('All fitting cutoffs fall on 13 April 2023. Validation began at 05:48 that day. The test period ran from 23 April at 08:45 through 3 May at 11:42. Timestamps retain the source clock.')
p('We allocated 70%, 15% and 15% of the grid to fitting, validation and testing. The last fitting label could be no later than the first validation origin. Models stayed fixed as the evaluation advanced. Newly observed inputs could enter later windows without updating model weights.')

start('3   Models and statistical analysis')
sub('3.1   Baselines and model selection')
p('Persistence copied the reading at the origin. The daily baseline copied the same target minute one day earlier. Ridge regression predicted the target level using standardized readings and a penalty of one. XGBoost [8] predicted the residual, defined as the target minus the latest reading. Adding its predicted residual to that reading produced the final forecast.')
p('For each horizon, the last fifth of eligible fitting rows served as an inner validation block. Inner fitting labels stopped at its first origin. We compared tree depth and boosting rounds in three pairs, (3, 120), (5, 120) and (5, 240). The last pair minimized inner MAE at every horizon. Squared-error training used histogram trees, a learning rate of 0.08 and seed 41.')
p('We trained a long short-term memory network (LSTM) and a gated recurrent unit (GRU), each with one recurrent layer of 12 hidden units and a linear output. Both predicted scaled residuals. We standardized inputs using fitting data and trained with Adam and mean squared loss for three epochs in batches of 512. At 15 minutes, a seed-41 search over rates 0.001, 0.003 and 0.005 selected 0.005 for each family. We transferred that rate to both other horizons and evaluated seeds 41 through 45.')
sub('3.2   Transforming the observed window')
p('Raw inputs used one channel. The two-level Haar transform reconstructed three channels on the original grid. The coarse channel repeated each four-reading mean. The two detail channels captured pair means relative to the coarse level and individual readings relative to their pair mean. These channels sum to the original signal.')
p('We normalized each VMD window by its root mean square, mirrored 30 samples at each end and estimated three modes. We used a bandwidth penalty of 2,000, zero dual step, a fixed zero-frequency mode and uniform initial centers. We excluded the Nyquist bin. Each window stopped when the squared complex update summed across modes and frequencies, divided by 120, fell to 1 × 10⁻¹⁰ or less. We rejected nonconvergence after 2,000 sweeps. Modes were frequency ordered and restored to Mbps before standardization.')
sub('3.3   Frozen evaluation and uncertainty')
p('XGBoost led validation MAE at all horizons. We froze the models and scoring rules before testing, without a validation refit. We averaged the five individual neural scores and report their sample standard deviation. We also report root mean squared error (RMSE) and symmetric mean absolute percentage error (sMAPE), using twice the absolute error divided by the sum of absolute values, with zero for a pair of zeros.')
p('For each contrast we paired absolute errors by minute, averaging over seeds first. We resampled the difference series in circular blocks of 360 minutes for 2,000 draws with seed 41. Percentiles 2.5 and 97.5 give descriptive intervals conditional on the trained models. The intervals exclude retraining variability and carry no multiplicity adjustment.')

start('4   Forecast accuracy on the test period')
p('XGBoost recorded the lowest MAE at every horizon. Its relative MAE reduction against persistence grew from 9.77% at five minutes to 14.25% at 15 minutes and 28.84% at 60 minutes. Absolute error still increased with lead time for every learned model.')
cap('Table 2. Test MAE in Mbps across 14,578 common targets per horizon')
def score(h,m):
    r=metrics[h,m]
    return f"{float(r['mae_mean']):,.2f}"+(f" ± {float(r['mae_std']):.2f}" if r['mae_std'] else '')
hs=[5,15,60]
models={'daily':'Daily naive','persistence':'Persistence','ridge':'Ridge','xgboost':'XGBoost','raw_lstm':'Raw LSTM','haar_lstm':'Haar LSTM','vmd_lstm':'VMD LSTM','raw_gru':'Raw GRU','haar_gru':'Haar GRU','vmd_gru':'VMD GRU'}
table([['Method','5 minutes','15 minutes','60 minutes']]+[[label]+[score(h,m) for h in hs] for m,label in models.items()],[.25,.25,.25,.25])
note('Neural entries give the mean ± sample standard deviation across five seeds. Each seed produced a separate forecast. The other rows represent one fitted model or one lookup rule.')
sub('4.1   Comparison with ridge regression')
p('The five-minute MAE difference between XGBoost and ridge was −0.80 Mbps, with a 95% interval of [−5.53, 4.31]. Ridge had slightly lower RMSE, 424.79 versus 424.84 Mbps. At this horizon, the evidence leaves room for either method. At 15 and 60 minutes the MAE differences were −17.74 [−32.17, −3.82] and −118.45 [−182.44, −57.83] Mbps. Using 60- or 1,440-minute blocks preserved this interpretation.')
p('At 15 and 60 minutes XGBoost RMSE was 530.16 and 876.33 Mbps. Its sMAPE rose from 6.60% at five minutes to 8.50% and 14.41% at the two longer horizons.')
sub('4.2   Gains within the recurrent models')
p('At both shorter horizons, raw inputs had lower mean MAE than either transform for each architecture. Four of the eight paired intervals included zero. At 60 minutes, both decompositions lowered mean MAE for each architecture. The best recurrent mean, 707.31 Mbps for VMD-GRU, still exceeded XGBoost by 54.92 Mbps. The paired interval for XGBoost minus VMD-GRU was [−81.32, −24.77] Mbps.')
p('The validation ranking also changed. Haar-GRU had led the neural comparison at 5 and 15 minutes on validation. Raw GRU led on test at both horizons. This reversal illustrates the uncertainty of selecting among closely ranked representations on a single validation block.')
start('5   Computational cost and model behavior')
cap('Table 3. Effect of decomposition on 60 minute forecasts relative to raw inputs')
def contrast(m):
    d=deltas[60,m,'raw_'+m.split('_')[1]]
    return [models[m],f"{float(d['delta_mae']):.2f}",f"[{float(d['lower']):.2f}, {float(d['upper']):.2f}]"]
table([['Representation and model','MAE change (Mbps)','95% paired interval']]+[contrast(m) for m in ('haar_lstm','vmd_lstm','haar_gru','vmd_gru')],[.4,.28,.32])
note('Negative values favor the transform. These intervals summarize variation across time for fixed fits. For example, raw GRU had a seed standard deviation of 93.07 Mbps at 60 minutes.')
sub('5.1   Cost per forecast')
p('We timed warm CPU calls from in-memory windows on Windows using three threads for XGBoost and PyTorch. Each run used 20 warmups followed by 512 calls per classical fit or 128 per neural seed. We report medians of run medians across three classical repeats or five seeds. Timing includes preprocessing, scaling and prediction. It excludes disk access, service overhead and explanations.')
fig('reports/cesnet/final_efficiency.png')
note('Figure 1. CPU latency on a logarithmic scale and held-out MAE. The number beside each bar is the error in Mbps. The two lookup rules require no fitted checkpoint.')
p('At 60 minutes, Haar-GRU reduced MAE by 31.36 Mbps at a median 1.88 ms per call. VMD-GRU reduced MAE by a further 6.49 Mbps at 4.91 ms. XGBoost used 0.264 ms and achieved lower error than both. Across all horizons, VMD preprocessing accounted for over 92% of VMD-GRU batch time when charged once per model. Actual electricity consumption was unmeasured.')
sub('5.2   Interpreting the residual forecast')
p('We used exact TreeSHAP [9] to decompose each predicted change into a bias and 60 signed contributions. Adding the latest observation reconstructed all 43,734 forecasts within 0.0052 Mbps. The five latest readings accounted for 45.3%, 43.2% and 33.3% of summed mean absolute contributions at increasing horizons. Their shares exclude the separate persistence term.')

start('6   Replication of the Milan experiment')
p('To examine the information constraint in a published procedure, we used the hourly Milan activity data [10] processed by Ferreira et al. [1, 11]. Their week-ahead task takes 55 days of history from cell 1051 and predicts the next 168 hours from one origin. The evaluation uses the original activity units. The resulting errors have no direct numerical conversion to CESNET throughput errors.')
sub('6.1   Statistical reproduction')
p('We ran seasonal autoregressive integrated moving average (SARIMA) models using the orders reported in the paper. The regular model used (2,0,2) × (1,1,2) with a 24-hour period. The repository search grid allowed orders zero and one, excluding the published order. We therefore ran the grid separately. Both decomposed fits used the published (2,0,1) × (1,0,1) specification with the same period.')
cap('Table 4. Fixed origin forecasts for cell 1051 over the final 168 hours')
labels={'weekly_naive':'Weekly naive','sarima_published_order':'SARIMA with published order','sarima_notebook_grid':'SARIMA with repository grid','decomposed_notebook':'Decomposition using all 62 days','decomposed_causal':'Decomposition using 55 days'}
table([['Procedure','MAE','MSE','Published MAE']]+[[lab,f"{float(mil[k]['mae']):.3f}",f"{float(mil[k]['mse']):.3f}",mil[k]['published_mae'] or '—'] for k,lab in labels.items()],[.48,.14,.14,.24])
note('MSE denotes mean squared error in squared activity units. For the two published procedures, both MAE and MSE reproduce Table 12 of [1] to three decimal places.')
p('The notebook smoother reaches across the forecast origin and the seasonal profile uses all 62 days. Recomputing both from the first 55 days raised MAE by 0.101 and MSE by 0.943. The restricted decomposition retained a smaller advantage over regular SARIMA, with MAE of 2.834 versus 2.911. The optimizer reported nonconvergence for both decomposed fits under the original budget. These comparisons describe the solutions returned by that procedure.')
sub('6.2   Neural window alignment')
p('The supplied neural notebooks split arrays after constructing 24-hour windows. This admits 24 labels beyond the nominal fitting cutoff. The last validation input contains 23 observations from the test week. Its first predicted hour has zero-based index 1343, while scoring starts at 1320. We restricted fitting labels to indices below 1200 and seeded recursion with the 24 hours immediately before 1320.')
p('The boundary and alignment changes raised LSTM MAE from 2.757 to 3.091 and lowered simple RNN MAE from 3.486 to 3.336. These are protocol checks in PyTorch with seed 41 and 100 epochs. The original experiments used 1,000 epochs and a broader search. Framework and training differences preclude a claim of full neural replication.')

start('7   Discussion and limitations')
sub('7.1   Choosing a model for a particular lead time')
p('At five minutes, ridge regression took about 0.004 ms per forecast compared with 0.240 ms for XGBoost. A system that generates many forecasts under a tight CPU budget could reasonably choose ridge given the small and uncertain difference in MAE. At 60 minutes the XGBoost advantage over ridge grew to 118.45 Mbps. A deployment decision would still require measuring the cost of forecast errors for the intended network.')
p('The most recent observation served two roles in XGBoost. It supplied the starting level and also helped the trees predict a correction. In the 60-minute model, the oldest reading ranked second overall by mean absolute SHAP value. Among 3,471 low-traffic origins below or at the training lower quartile, it ranked first, contributing 531.8 Mbps in absolute terms on average compared with 163.6 Mbps for the latest reading. Correlated lags can share information [12]. These rankings cannot establish a causal mechanism.')
sub('7.2   Numerical checks and limits of generalization')
p('A preliminary VMD implementation stopped after 25 sweeps. In the revised 15-minute experiment all 67,493 fitting windows converged, with some requiring as many as 1,620 sweeps. Across 128 sampled fitting windows the mean matched-mode RMSE against vmdpy 0.2 [13] was 0.163 Mbps. The revision changed normalization and frequency handling as well as convergence, so its effect cannot be attributed to the stopping rule alone.')
p('The CESNET test interval spans about ten days on one aggregate network. Overlapping windows limit the number of independent traffic patterns. The three-epoch neural budget, rate transfer and increased input width for decomposed models also limit architectural comparisons. A longer study should repeat the freeze across seasons, match parameter budgets and estimate the variability of retraining.')
p('A separate rolling validation check on Milan cells 950 and 951 illustrates the scope of the ranking. Each cell supplied 120 validation targets at one and six hours ahead. Ridge led both horizons on cell 950. On cell 951, XGBoost led at one hour and weekly persistence at six. This small comparison changes both sampling interval and traffic source, so it cannot isolate which difference drove the change in ranking.')
sub('8   Conclusion')
p('In this benchmark, decomposition improved recurrent forecasts at the hour horizon, while raw recurrent inputs yielded smaller mean errors at shorter horizons. XGBoost gave the lowest MAE across all three tasks. The Milan replication showed that a published score can be reproduced even when preprocessing uses future observations. Reporting the forecast origin, preprocessing scope and full inference cost makes the practical value of a model easier to judge.')

start('References')
refs=[
('G. O. Ferreira, C. Ravazzi, F. Dabbene, G. Calafiore and M. Fiore (2023). Forecasting network traffic: A survey and tutorial with open-source comparative evaluation. IEEE Access, 11.','10.1109/ACCESS.2023.3236261'),
('S. Saha et al. (2024). Multi-step Internet traffic forecasting models with variable forecast horizons for proactive network management. Sensors, 24(6), 1871.','10.3390/s24061871'),
('G. Mao (2005). A timescale decomposition approach to network traffic prediction. IEICE Transactions on Communications, E88-B(10), 3974–3981.','10.1093/ietcom/e88-b.10.3974'),
('K. Dragomiretskiy and D. Zosso (2014). Variational mode decomposition. IEEE Transactions on Signal Processing, 62(3), 531–544.','10.1109/TSP.2013.2288675'),
('S. Liu, Q. He, Y. Chen and F. Zhang (2025). Wavelet and VMD enhanced traffic forecasting and scheduling method for edge cloud networks. Computers and Electrical Engineering, 109862.','10.1016/j.compeleceng.2024.109862'),
('H. Hewamalage, K. Ackermann and C. Bergmeir (2023). Forecast evaluation for data scientists: Common pitfalls and best practices. Data Mining and Knowledge Discovery, 37, 788–832.','10.1007/s10618-022-00894-5'),
('T. Benes and J. Pesek (2023). CESNET-AGG23, version 1. Zenodo.','10.5281/zenodo.8053021'),
('T. Chen and C. Guestrin (2016). XGBoost: A scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794.','10.1145/2939672.2939785'),
('S. M. Lundberg et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2, 56–67.','10.1038/s42256-019-0138-9'),
('G. Barlacchi et al. (2015). A multi-source dataset of urban life in the city of Milan and the Province of Trentino. Scientific Data, 2, 150055.','10.1038/sdata.2015.55'),
('G. O. Ferreira et al. Network Traffic Prediction. GitHub repository, revision c78e37366721df99a7bf7cac65d0915f5437ae93.','https://github.com/Ferreira-O-Gabriel/Network-Traffic-Prediction'),
('K. Aas, M. Jullum and A. Løland (2021). Explaining individual predictions when features are dependent: More accurate approximations to Shapley values. Artificial Intelligence, 298, 103502.','10.1016/j.artint.2021.103502'),
('V. R. Carvalho. vmdpy, version 0.2. Python implementation of variational mode decomposition.','https://github.com/vrcarva/vmdpy')]
for i,(ref,url) in enumerate(refs,1):
    if not url.startswith('http'):url='https://doi.org/'+url
    prev=y
    p(f'[{i}]  {ref} {url}','ref')
    pdf.linkURL(url,(x,y+7,x+w,prev),relative=0,thickness=0)
sub('Data and reproducibility')
p('CESNET observations are available from [7] and the processed Milan series from [11]. The local research archive retains the frozen model manifest, per-target forecasts, paired contrasts, timing logs and attribution checks. The analysis used Python 3.13.2, PyTorch 2.8.0, XGBoost 3.0.4 and statsmodels 0.14.5.','ref')
print('Page',pg,'bottom clearance',round(y-52))
pdf.save();doc.save(out.with_suffix('.docx'))
assert len(PdfReader(out.with_suffix('.pdf')).pages)==8
assert len(Document(out.with_suffix('.docx')).tables)==4
