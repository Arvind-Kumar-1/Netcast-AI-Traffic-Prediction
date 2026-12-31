"""Build the technical report from the reviewed paper and local experiment artifacts."""
from pathlib import Path
from docx import Document
from docx.shared import Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import csv, json, gzip
from PIL import Image,ImageDraw,ImageFont
root=Path('project_report')
doc=Document('paper/traffic_forecasting.docx')
doc.core_properties.title='Network traffic forecasting with machine learning'
doc.core_properties.subject='Major project report'
def find(s):
    return next(p for p in doc.paragraphs if p.text.startswith(s))
def replace(a,b):
    q=find(a)
    q.runs[0].text=q.text.replace(a,b)
for a,b in [('7   Discussion','12   Discussion'),('7.1   Choosing','12.1   Choosing'),('7.2   Numerical','12.2   Numerical'),('8   Conclusion','13   Conclusion')]:
    replace(a,b)
def style(r,size=11.8,b=False,color='18232F',name='Times New Roman'):
    r.font.name=name;r.font.size=Pt(size);r.bold=b;r.font.color.rgb=RGBColor.from_string(color)
def para(txt,kind='body'):
    opts={'body':(11.8,15.5,0,8,False,'18232F','Times New Roman'),
          'h':(19,24,0,12,True,'000000','Arial'),
          'sub':(12,16,7,5,True,'154E65','Arial'),
          'caption':(9.5,13,5,6,True,'154E65','Arial'),
          'note':(9.6,13,1,9,False,'435A68','Arial'),
          'code':(10,14,0,6,False,'154E65','Consolas'),
          'title':(28,33,15,15,True,'000000','Arial')}
    size,line,pre,post,b,c,face=opts[kind]
    q=doc.add_paragraph(style={'h':'Heading 1','sub':'Heading 2','title':'Title'}.get(kind,'Normal'))
    f=q.paragraph_format
    f.space_before=Pt(pre);f.space_after=Pt(post);f.line_spacing=Pt(line)
    if kind=='h':f.page_break_before=True
    style(q.add_run(txt),size,b,c,face)
    if anchor is not None:anchor._p.addprevious(q._p)
    return q
def h(t):return para(t,'h')
def sub(t):return para(t,'sub')
def cap(t):return para(t,'caption')
def note(t):return para(t,'note')
def code(t):return para(t,'code')
def table(rows,widths):
    t=doc.add_table(rows=0,cols=len(widths));t.autofit=False
    for col,w in zip(t.columns,widths):col.width=Pt(w)
    for i,row in enumerate(rows):
        for j,(cell,txt) in enumerate(zip(t.add_row().cells,row)):
            cell.width=Pt(widths[j])
            fill=OxmlElement('w:shd');fill.set(qn('w:fill'),'154E65' if not i else ('EAF2F5' if i%2 else 'F7FAFB'))
            cell._tc.get_or_add_tcPr().append(fill)
            q=cell.paragraphs[0];f=q.paragraph_format
            f.space_before=f.space_after=Pt(4);f.line_spacing=Pt(13)
            style(q.add_run(txt),9.5,i==0,'FFFFFF' if not i else '18232F','Arial')
    if anchor is not None:anchor._p.addprevious(t._tbl)
def fig(path,width,alt):
    q=para('');q.alignment=1
    q.paragraph_format.line_spacing=1.0
    q.paragraph_format.space_after=Pt(2)
    pic=q.add_run().add_picture(str(path),width=Pt(width))
    pic._inline.docPr.set('descr',alt)
anchor=doc.paragraphs[0]
anchor._p.getparent().remove(anchor._p)
anchor=find('Abstract')
anchor.paragraph_format.page_break_before=True
cap('MAJOR PROJECT REPORT')
para('Network traffic forecasting with machine learning','title')
para('Forecast accuracy, computational cost and explanations for a local decision support application','sub')
para('This project estimates aggregate network throughput 5, 15 and 60 minutes ahead from one hour of measurements. It connects a controlled forecasting experiment to a working application that displays the forecast, identifies influential readings and preserves an audit trail.')
para('XGBoost achieved the lowest mean absolute error at every tested lead time. Ridge regression came within 0.80 Mbps at five minutes. At one hour, decomposing the inputs improved recurrent forecasts, although XGBoost retained a 54.92 Mbps advantage over the best recurrent mean.')
sub('Contents')
table([['Part','Coverage','Pages'],['Overview','Abstract and project objectives','2'],['Research design','Literature, data and model selection','3–4'],['Evaluation','Test accuracy, CPU cost and Milan replication','5–7'],['System design','Architecture, service contracts and storage','8–9'],['Application','Forecast explanation and user interface','10–11'],['Verification','Application tests and visual inspection','12'],['Interpretation','Discussion, limitations and conclusion','13'],['Sources','References and research materials','14'],['Appendices','Operating guide and reproducibility checks','15–16']],[110,300,64])
note('The primary evaluation uses minute-level CESNET throughput. The Milan replication uses hourly mobile activity and a separate forecast protocol. Their scores use different units.')
anchor=find('12   Discussion')
h('7   System architecture')
para('An operator needs to know which minute a forecast describes, what observations the model used and which version produced the result. A researcher also needs to compare the model with alternatives on identical targets. The application separates these tasks. Forecasts use a selected checkpoint and a submitted history. Benchmark views read previously recorded experiments.')
img=Image.new('RGB',(1420,640),'white');d=ImageDraw.Draw(img)
def font(n,b=False):return ImageFont.truetype('C:/Windows/Fonts/arial'+('bd' if b else '')+'.ttf',n)
for x,title,desc,color in [(12,'Offline research','Fit and evaluate once','#174E65'),(493,'Local API','Validate each request','#164E65'),(974,'React dashboard','Inspect the result','#176B62')]:
    d.rounded_rectangle((x,12,x+430,622),radius=20,fill='#F0F5F7')
    d.rounded_rectangle((x,12,x+430,132),radius=20,fill=color)
    d.text((x+23,32),title,font=font(34,True),fill='white')
    d.text((x+23,79),desc,font=font(26),fill='white')
for k,items in enumerate([[('CESNET windows','60 readings at each origin'),('Frozen models','Tree weights and hashes'),('Experiment records','Test errors, timing and SHAP')],[('FastAPI requests','Check times, units and model'),('Inference engine','Load, predict and explain'),('SQLite history','Save versioned responses')],[('Input window','CSV, JSON or sample data'),('Forecast view','Target and signed effects'),('Comparison and history','Rankings and saved results')]]):
    x=12+k*481
    for j,(a,b) in enumerate(items):
        y=180+j*146
        d.text((x+22,y),a,font=font(27,True),fill='#142F40')
        d.text((x+22,y+45),b,font=font(25),fill='#324E60')
        if j<2:d.line((x+22,y+110,x+405,y+110),fill='#C7D7DD',width=2)
for x in [448,929]:
    d.line((x,320,x+34,320),fill='#176B62',width=6)
    d.polygon([(x+34,304),(x+34,336),(x+47,320)],fill='#176B62')
    if x==929:d.polygon([(x+5,304),(x+5,336),(x-7,320)],fill='#176B62')
img.save(root/'architecture.png')
fig(root/'architecture.png',473,'Offline experiments supply frozen models and evidence to FastAPI. React exchanges requests and results with the API, which manages SQLite history.')
cap('Figure 2. Model preparation and application responsibilities')
sub('7.1   Release integrity')
para('The release manifest records the original dataset, preprocessing code, fitted models and forecast protocol. The application checks the manifest against a pinned SHA-256 digest and verifies the requested XGBoost file before loading its bytes. It checks that the tree count is 240 and that 60 feature names match the selected lead time. These checks guard against serving the wrong model under a familiar name.')
sub('7.2   Separation of research and live use')
para('The service caches loaded models and serializes inference within each worker. Its timing includes model loading on the first call and any requested explanation. The research benchmark measures warm computation separately. This distinction matters when interpreting a slow first request.')
para('A forecast made on an uploaded history has no known future outcome at issuance. The dashboard therefore displays forecast values separately from test scores. The six recurrent families in the research tables summarize five seeds each. A live comparison at 15 minutes uses individual saved fits, including earlier comparison versions.')
h('8   Service contracts and storage')
sub('8.1   From observations to a forecast')
para('The client accepts a CSV file with timestamp and mbps columns or a JSON array of readings, optionally under a readings key. It selects the latest 60 records in file order. The API independently requires exactly 60 observations in oldest-first order. Timestamps must include a time zone and align to whole minutes. After conversion to UTC, consecutive times must differ by exactly one minute.')
para('Throughput must be numeric, finite and between zero and one billion Mbps. This broad range prevents invalid arithmetic but does not establish that a new input resembles the training distribution. The API rejects incompatible seed, horizon and explanation combinations before inference.')
cap('Table 5. Local API operations')
table([['Method','Route','Responsibility'],['GET','/health','Service status and available model count'],['GET','/v1/models','Model versions, horizons and seeds'],['GET','/v1/benchmarks','Held-out results and global attribution ranks'],['POST','/v1/predict','Create a forecast with optional explanation'],['POST','/v1/explain','Create an explained XGBoost forecast'],['GET','/v1/predictions','Read history by limit and offset'],['GET','/v1/predictions/{id}','Retrieve one forecast and its metadata']],[62,151,261])
sub('8.2   Traceability and failure handling')
para('The service derives the target time by adding the lead time to the final timestamp. Each successful prediction receives a unique identifier and a creation time. The response includes the model version, optional seed, origin, target, latest reading, forecast, inference time, warnings and any explanation. A negative model result is preserved with a warning to make the raw output auditable.')
para('SQLite stores the identifier as the primary key, an indexed creation timestamp and the serialized response. Parameterized queries return newer entries first. The original array is omitted, so a user who needs to reproduce an individual forecast must preserve its input file. Stored responses still contain the latest throughput and may reveal operational information.')
para('The service returns HTTP 201 after saving a successful prediction. Invalid input or failed VMD convergence returns 422. A history lookup for an unknown identifier returns 404. An unavailable artifact or database returns 503. A client that times out should inspect history before retrying to avoid duplicate entries.')
h('9   A forecast explained step by step')
para('At 08:40 on 23 April 2023 the latest CESNET reading was 3,624.43 Mbps. This is the earliest origin shared by all three test horizons. Each model saw the same one-hour history, beginning at 07:41. Later observations enter this example only to evaluate the forecasts.')
cap('Table 6. Forecast reconstruction for a common origin in Mbps')
rows=[['Target','Tree bias','Lag sum','Change','Forecast','Observed']]
for lead in (5,15,60):
    with gzip.open(f'experiments/cesnet/final_shap/shap_{lead}min.csv.gz','rt') as f:
        row=next(r for r in csv.DictReader(f) if r['origin']=='2023-04-23 08:40:00')
    lag=sum(float(v) for k,v in row.items() if k.startswith('lag_'))
    bias=float(row['tree_bias'])
    assert abs(float(row['persistence'])+lag+bias-float(row['forecast']))<.02
    rows.append([row['target_time'][11:16],f'{bias:+.2f}',f'{lag:+.2f}']+[f'{float(row[k]):,.2f}' for k in ['predicted_change','forecast','actual']])
table(rows,[68,76,78,78,87,87])
note('The change equals the tree bias plus the signed lag sum. The forecast equals the latest reading plus that change. Each displayed value is independently rounded.')
fig('reports/cesnet/final_shap.png',470,'Mean absolute and signed TreeSHAP contributions by observation age at three horizons')
cap('Figure 3. Global importance and signed local contributions at the shared origin')
para('For the five-minute forecast the latest reading contributes +327.00 Mbps to the adjustment, while readings eight and five minutes earlier contribute −105.46 and −71.17 Mbps. Other contributions offset much of the remaining increase. The net change is +79.25 Mbps. Observed throughput instead fell to 3,445.32 Mbps.')
para('For the hour-ahead forecast, the reading at 07:41 adds 315.36 Mbps, the largest individual adjustment. The API names this feature lag_119 because it counts back from 09:40. The interface labels the same reading as 59 minutes earlier because it counts from 08:40. A large attribution describes the model’s use of a feature, even when the resulting forecast is wrong.')
h('10   Dashboard and user workflow')
para('The forecast workspace opens with a historical validation sample. A user can replace it with an uploaded time series, select a horizon and request an explanation. The interface uses Gbps for the chart and Mbps for the input records and individual contributions.')
fig('reports/application/forecast.png',442,'Netcast forecast workspace with a 15 minute prediction, input chart, controls and signed SHAP contributions')
cap('Figure 4. Desktop workspace after forecasting the demonstration sample')
para('The solid curve shows observed traffic. The dashed line connects the last observation to one future target. It does not predict a path between them. In this example, a latest reading of 6.53 Gbps leads to a forecast of 7.44 Gbps after 15 minutes. The displayed change of 13.9% is relative to the last observation.')
para('The comparison view ranks methods by test MAE. Its CPU tab reports median and upper-tail latency, full-batch timing, process memory and checkpoint size. Users can filter global explanations by the traffic level known at issuance. History opens the original saved response, including the artifact version used for that prediction.')
h('11   Application verification')
para('We tested the production React bundle in headless Chrome on Windows with FastAPI running on a temporary loopback port. The browser exercise created 13 sample predictions in an isolated SQLite database. This separation allowed the test to check pagination without changing existing user history.')
cap('Table 7. Verification coverage and observed outcomes')
table([['Test layer','Coverage','Outcome'],['Python','Forecast replay, split boundaries, integrity and storage','46 passed'],['Frontend','Parsing, validation, requests and benchmark rendering','5 passed'],['Browser','Three forecast horizons and signed explanations','Passed'],['Comparison','Nine live models and ten recorded benchmark rows','Passed'],['Data exchange','CSV, JSON, invalid file rejection and exports','Passed'],['Recovery','Simulated service failure and reconnection','Passed']],[102,288,84])
sub('11.1   Validating numerical and interface behavior')
para('For the demonstration input, the browser received forecasts of 6,691.52, 7,438.63 and 9,487.19 Mbps at 5, 15 and 60 minutes. Each explained response contained 60 lag contributions. The reconstructed forecast agreed within 0.02 Mbps. The exported JSON matched its response. The API tests also compared individual contributions with saved results at each horizon.')
para('Tests checked unsupported controls, invalid timestamps and unavailable models. A modified checkpoint failed verification. During a simulated health endpoint failure, the dashboard displayed a labeled local benchmark snapshot and disabled the forecast action from that view. Reconnecting restored API results.')
sub('11.2   Visual review')
para('We inspected layouts at 1440 × 960, 1024 × 768, 390 × 844 and 360 × 800 pixels. The first mobile review exposed a history action that required horizontal scrolling. The revised layout groups each prediction into a compact card with its forecast, time and Inspect action. On narrow screens, benchmark metrics scroll inside the table while model names remain visible.')
para('We strengthened text contrast and added a local icon after the browser reported a missing resource. The final run showed no page-level horizontal overflow and no unexpected console errors in the connected workflow. These checks cover resized Chrome viewports. Physical phones, other browser engines, concurrent production load and remote hosting remain untested.')
sub('11.3   Release boundary')
para('The verified release supports a local demonstration. The current service has no user authentication or automatic retention limit. A shared installation would need access controls, an explicit data retention policy and tests on the intended infrastructure.')
anchor=None
h('Appendix A   Operating the prototype')
sub('A1   Start the local services')
para('Use a project environment with the Python dependencies in requirements.txt, a compatible Node.js installation and the saved model and experiment files. The tested setup used Python 3.13.2 and Node.js 22.14. Run the following command from the project root in a terminal.')
code('python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000')
para('Open a second terminal at the project root. Install the locked frontend dependencies on first setup, then start the development server.')
code('cd frontend\nnpm ci\nnpm run dev')
para('Open http://127.0.0.1:5173 and check for the API connected indicator. Interactive API documentation is available at http://127.0.0.1:8000/docs. Keep both services on loopback. To stop them, press Ctrl+C in each terminal.')
sub('A2   Run a demonstration')
para('Start with the sample and frozen XGBoost at 15 minutes. Enable the explanation, generate a forecast and compare the target time with the last input timestamp. Expand all 60 contributions and export the prediction. Save the input CSV separately if the example needs to be repeated.')
para('Open Model comparison, choose 60 minutes and inspect the difference between XGBoost and VMD-GRU. Switch to CPU and memory, then filter the global SHAP chart to low traffic. The oldest reading should lead this group. Use the XGBoost action to return to the forecast workspace at the selected horizon.')
para('In Prediction history, inspect the saved response. The target timestamp belongs to the input series, while the creation timestamp records when the application ran. The supplied sample assigns UTC for display because the original clock zone is unconfirmed.')
sub('A3   Bring a new traffic window')
para('Use the downloaded sample as a template. The first column is a timestamp with an explicit offset, and the second column is throughput in Mbps. A valid file includes at least 60 consecutive one-minute readings. The first two rows below illustrate the format.')
code('timestamp,mbps\n2026-01-01T12:00:00+00:00,6200.5\n2026-01-01T12:01:00+00:00,6245.1')
note('These illustrative rows are too short for a prediction. Use a complete window. A forecast on a new network needs independent evaluation against subsequent observations.')
h('Appendix B   Reproducibility guide')
para('The project keeps model selection, held-out scoring and application history in separate directories. The checks below use the archived results. They do not require selecting a new configuration or reopening the test period for tuning.')
cap('Table 8. Evidence locations relative to the project root')
table([['Evidence','Directory','Key files'],['Selection','experiments/cesnet/horizons','tuning.csv, metrics.csv'],['Freeze and scores','experiments/cesnet/final_test','freeze.json, runs.csv, intervals.csv'],['CPU measurements','experiments/cesnet/final_efficiency','metrics.csv, environment.json'],['Explanations','experiments/cesnet/final_shap','audit.json, local.csv, importance.csv'],['Milan replication','experiments/milan_week','protocol.json, metrics.csv'],['Application tests','reports/application','README.md and screenshots']],[107,191,176])
sub('B1   Check the released results')
para('From the project root, run the following checks with the original CESNET archive and experiment files present. The first script confirms the test timestamps and baseline values and recalculates all 102 run scores. The second command checks the Python implementation.')
code('python verify_cesnet.py\npython -m unittest')
para('For a release audit, confirm the forecast service reports artifact version cesnet-frozen-7769a5222d94. The suffix matches the beginning of the SHA-256 digest of the freeze manifest. The timestamped test files contain 14,578 targets per horizon, and the SHAP audit records the maximum reconstruction differences.')
sub('B2   Repeat the interface checks')
para('In the frontend directory, run the commands below after installing dependencies. The application test uses an installed Chrome browser, builds the application, launches temporary services and replaces the inspection screenshots. Preserve the prior images first if comparisons between releases are needed.')
code('npm test\nnpm run test:app')
sub('B3   Extending the research')
para('Use a separate experiment directory for new fitting runs. Retain the original model files and freeze manifest. A new comparison should define its search budget, forecast origin, eligibility rules and independent evaluation period before scoring. For production evaluation, collect observed traffic after forecast issuance and align each outcome with its stored target time.')
doc.save(root/'network_traffic_report.docx')
print('Tables',len(doc.tables),'Figures',len(doc.inline_shapes))
