from docx import Document
from docx.shared import Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
import csv
d=Document()
s=d.sections[0]
s.page_width=Pt(595);s.page_height=Pt(842)
s.left_margin=s.right_margin=Pt(54)
s.top_margin=s.bottom_margin=Pt(49)
s.footer_distance=Pt(24)
d.core_properties.title='Network traffic forecasting viva guide'
def run(q,v,size,bold=False,col='1D3347'):
    r=q.add_run(v);r.font.name='Calibri';r.font.size=Pt(size);r.bold=bold;r.font.color.rgb=RGBColor.from_string(col)
def p(v,k='a'):
    size,line,pre,after,b,c={'a':(12.5,16,0,6,False,'213448'),'q':(13.2,17,7,3,True,'0C5D61'),'h':(23,29,0,11,True,'101D31'),'t':(26,32,0,11,True,'000000'),'n':(11,14,9,2,False,'455971')}[k]
    q=d.add_paragraph(style={'t':'Title','h':'Heading 1','q':'Heading 2'}.get(k,'Normal'))
    f=q.paragraph_format;f.space_before=Pt(pre);f.space_after=Pt(after);f.line_spacing=Pt(line)
    if k=='h':f.page_break_before=True
    run(q,v,size,b,c)
def table(data,widths):
    t=d.add_table(rows=0,cols=len(widths));t.autofit=False
    for col,w in zip(t.columns,widths):col.width=Pt(w)
    for i,row in enumerate(data):
        for j,(cell,val) in enumerate(zip(t.add_row().cells,row)):
            cell.width=Pt(widths[j])
            el=OxmlElement('w:shd');el.set(qn('w:fill'),'13445A' if i==0 else ('EAF4F4' if i%2 else 'F5F8FA'));cell._tc.get_or_add_tcPr().append(el)
            q=cell.paragraphs[0];q.paragraph_format.space_after=Pt(4);q.paragraph_format.space_before=Pt(4);q.paragraph_format.line_spacing=Pt(15)
            run(q,val,11.5,i==0,'FFFFFF' if i==0 else '182F42')
footer=s.footer.paragraphs[0];footer.alignment=2;run(footer,'Netcast    /    Viva guide       ',10,False,'476373')
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
pr=d.styles['Title']._element.get_or_add_pPr()
for el in pr.findall(qn('w:pBdr')):pr.remove(el)
p('Network traffic forecasting viva guide','t')
p('One minute opening','q')
p('“We built Netcast to predict network throughput 5, 15 and 60 minutes ahead using the previous hour of traffic. Our main question was whether separating a signal into components improves the forecast enough to justify the extra computation.”')
p('“We compared ten methods on identical test minutes. XGBoost had the lowest mean absolute error at all three horizons, although ridge regression nearly tied it at five minutes. Haar wavelets and variational mode decomposition improved both recurrent networks only at the one-hour horizon.”')
p('“We also reproduced two published statistical results on Milan mobile activity. When we restricted preprocessing to the history available at forecast time, the reported advantage shrank. Our dashboard lets an operator inspect each forecast and the readings that influenced it.”')
p('Numbers to remember','q')
data=list(csv.DictReader(open('experiments/cesnet/final_test/metrics.csv')))
rows=[['Lead','Persistence','Ridge','XGBoost','Best neural mean']]
for h in ['5','15','60']:
    scores={r['model']:float(r['mae_mean']) for r in data if r['horizon']==h}
    best=min((m for m in scores if '_' in m),key=scores.get)
    rows.append([h+' min']+[f'{scores[m]:.2f}' for m in ['persistence','ridge','xgboost']]+[best.replace('_',' ').upper()+f'   {scores[best]:.2f}'])
table(rows,[57,94,65,85,186])
p('All entries are held-out mean absolute errors in Mbps. Lower is better. Each horizon has 14,578 targets. Neural entries average five seed scores.','n')
p('How to rehearse','q')
p('Cover the answers on pages 2–7. Give a direct answer, one supporting result and one limitation in under 30 seconds. Use page 8 for the live demonstration. If asked about your individual contribution, name only work you personally performed and can explain.')
p('For a short practice round, answer questions 6, 9, 16, 20, 23, 27, 30 and 32. Then explain why a five-minute forecast might use a different model from an hour-ahead forecast.','n')
n=0
for line in Path('viva/questions.txt').read_text(encoding='utf-8-sig').splitlines():
    if line.startswith('# '):p(line[2:],'h')
    elif line.startswith('!'):p(line[1:],'n')
    elif line.endswith('?'):
        n+=1;p(f'{n:02}    {line}','q')
    elif line:p(line)
assert n==36
p('Three minute demonstration','h')
p('Before the panel arrives','q')
p('Start FastAPI in the project root and Vite in a second terminal inside frontend. Use the prepared environment with dependencies installed. Open http://127.0.0.1:5173 and confirm that the API is connected. Have the saved screenshots open as a fallback.')
p('Terminal 1     python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000\nTerminal 2     npm run dev','n')
p('0:00–0:40    Establish the forecast target','q')
p('Load the CESNET sample. Select frozen XGBoost, 15 minutes and Include explanation. Point out the 60 observations. Say, “The final reading is 6.53 Gbps at 05:33. We are asking for a single value at 05:48.” Generate the forecast. Expect about 7.44 Gbps, up 13.9%.')
p('0:40–1:20    Explain the prediction','q')
p('Expand all 60 contributions. Explain the latest reading, tree bias and signed changes. Show how the latest value can supply the starting level and also affect the predicted adjustment. The dashboard sample differs from the 08:40 example in question 32.')
p('1:20–2:10    Defend the model choice','q')
p('Open Model comparison and choose 60 minutes. Point to XGBoost at 652.40 Mbps MAE and VMD-GRU at 707.31. Switch to CPU and memory. Compare 0.264 ms with 4.91 ms. Select low traffic in the global TreeSHAP view and identify the reading 59 minutes before the origin.')
p('2:10–3:00    Show the audit trail and close','q')
p('Open Prediction history, select Inspect and show the model version, target time and JSON export. Close with, “The model choice depends on the lead time and compute budget. Before using this on another network, we would validate it on fresh observations.”')
p('If the demonstration fails','q')
p('If the API is offline, restart it and refresh the connection. The saved benchmark snapshot still supports discussion. If a request times out, check history before retrying. If the model fails verification, switch to the saved evidence and explain that the service refused an unverified artifact.')
p('Fallback images in reports/application/ include forecast.png, accuracy.png and history-detail.png. For the numerical evidence, see the project report on pages 5–7 and 10–12.','n')
d.save('viva/Netcast_viva_guide.docx')
