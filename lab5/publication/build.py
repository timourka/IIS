import argparse
import csv
from html import escape
import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Mm, Pt
from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent
LAB=HERE.parent

FONT=Path('C:/Windows/Fonts/arial.ttf')


def diagram(name,nodes,edges,heading):
    w,h=1000,max(y+b for x,y,a,b,t in nodes.values())+25
    out=Image.new('RGB',(w*2,h*2),'white')
    d=ImageDraw.Draw(out)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{escape(heading)}" viewBox="0 0 {w} {h}"><defs><marker id="{name}-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8z" fill="#64748b"/></marker><pattern id="{name}-grid" width="40" height="40" patternUnits="userSpaceOnUse"><path d="M40 0H0V40" fill="none" stroke="#1e293b"/></pattern></defs><rect width="100%" height="100%" fill="#020617"/><rect width="100%" height="100%" fill="url(#{name}-grid)"/>']
    used=set()
    for a,b in edges:
        x,y,aw,ah,_=nodes[a]; xx,yy,bw,bh,_=nodes[b]
        if y==yy:
            p=(x+aw,y+ah/2) if xx>x else (x,y+ah/2)
            q=(xx,yy+bh/2) if xx>x else (xx+bw,yy+bh/2)
        elif x==xx:
            p=(x+aw/2,y+ah) if yy>y else (x+aw/2,y)
            q=(xx+bw/2,yy) if yy>y else (xx+bw/2,yy+bh)
        else:
            raise ValueError((a,b))
        if (b,a) in edges:
            shift=8 if (xx,yy)>(x,y) else -8
            if y==yy: p,q=(p[0],p[1]+shift),(q[0],q[1]+shift)
            else: p,q=(p[0]+shift,p[1]),(q[0]+shift,q[1])
        used.update((a,b))
        d.line([tuple(2*v for v in k) for k in (p,q)],fill='#31343a',width=4)
        dx,dy=q[0]-p[0],q[1]-p[1]; length=(dx*dx+dy*dy)**.5; dx/=length; dy/=length
        arrow=[q,(q[0]-12*dx+5*dy,q[1]-12*dy-5*dx),(q[0]-12*dx-5*dy,q[1]-12*dy+5*dx)]
        d.polygon([(2*x,2*y) for x,y in arrow],fill='#31343a')
        svg.append(f'<path d="M{p[0]} {p[1]}L{q[0]} {q[1]}" stroke="#64748b" stroke-width="2" marker-end="url(#{name}-arrow)"/>')
    assert used==set(nodes)
    font=ImageFont.truetype(str(FONT),40)
    for i,(x,y,a,b,text) in enumerate(nodes.values()):
        color=('#22d3ee','#34d399','#a78bfa')[i%3]
        svg.append(f'<rect x="{x}" y="{y}" width="{a}" height="{b}" rx="6" fill="#0f172a" stroke="{color}" stroke-width="2"/>')
        d.rounded_rectangle((2*x,2*y,2*(x+a),2*(y+b)),radius=12,fill='#f2f4f7',outline='#31343a',width=3)
        lines=text.split('|')
        for j,line in enumerate(lines):
            ty=y+b/2+(j-(len(lines)-1)/2)*23
            assert font.getlength(line)<2*(a-12),line
            svg.append(f'<text x="{x+a/2}" y="{ty}" text-anchor="middle" dominant-baseline="middle" fill="white" font-size="20">{escape(line)}</text>')
            d.text((2*(x+a/2),2*ty),line,fill='#101013',font=font,anchor='mm')
    svg.append('</svg>')
    (HERE/f'{name}.svg').write_text(''.join(svg),encoding='utf-8')
    out.save(HERE/f'{name}.png')
    return ''.join(svg)


def diagrams():
    # Nodes are grouped by row. Arrows connect explicit node IDs.
    def node(c,r,t): return (25+325*c,14+87*r,300,58,t)
    specs=[('architecture','Компоненты и границы системы',{
        'operator':node(0,0,'Оператор|выбор детали и цели'),'ui':node(1,0,'Tkinter|кадр, сетка, статус'),'files':node(2,0,'Файлы результатов|PLY, NPZ, JSON, PNG'),
        'sim':node(0,1,'Webots R2025a|UR5e, RGB-камера, вакуум'),'control':node(1,1,'Внешний контроллер|Cell + сценарий переноса'),'vision':node(2,1,'Зрение и геометрия|MobileSAM / OpenCV / SciPy'),
        'audit':node(0,2,'Независимая проверка|истина только для тестов'),'motion':node(1,2,'Планирование|IK, спуск, зазор до стола')}, [('operator','ui'),('ui','control'),('control','ui'),('sim','control'),('control','sim'),('control','vision'),('vision','control'),('vision','files'),('control','motion'),('motion','control'),('sim','audit')]),
        ('process','Процесс осмотра и переноса',{
        'pick':node(0,0,'Выбор детали и цели'),'mask':node(1,0,'Начальная маска|MobileSAM'),'scan':node(2,0,'Три ракурса через 120°|уточнение на спуске'),
        'vac':node(0,1,'Подход по нормали|подтвердить захват'),'fit':node(1,1,'Оценить площадку|и точку укладки'),'hull':node(2,1,'Пересечь ограничения|контуров; получить сетку'),
        'move':node(0,2,'При подтверждении:|подъём, перенос, укладка')}, [('pick','mask'),('mask','scan'),('scan','hull'),('hull','fit'),('fit','vac'),('vac','move')]),
        ('scan_loop','Обратная связь нижнего спуска',{
        'camera':node(0,0,'Свежий RGB-кадр|и измеренная поза камеры'),'track':node(1,0,'Найти контур|и проверить пригодность'),'update':node(2,0,'Уточнить оболочку|и оценку верха'),
        'servo':node(0,1,'Плавно опускать камеру|или закончить спуск'),'guard':node(1,1,'Проверить IK и зазор|звеньев до столешницы'),'target':node(2,1,'Сопоставить высоту|камеры и верх модели')}, [('camera','track'),('track','update'),('update','target'),('target','guard'),('guard','servo'),('servo','camera')])]

    cards=''.join(f'<section><h2>{escape(title)}</h2>{diagram(name,nodes,edges,title)}</section>' for name,title,nodes,edges in specs)
    (HERE/'architecture.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>1CamPicker: итоговая система</title><style>body{margin:0;background:#020617;color:#f1f5f9;font:16px system-ui}main{max-width:1100px;margin:auto;padding:24px}section{border:1px solid #334155;border-radius:12px;padding:14px;margin:20px 0;overflow:auto}svg{display:block;width:100%;min-width:720px;font-family:Arial,sans-serif}p,a{color:#cbd5e1}</style><main><h1>1CamPicker: итоговая система</h1><p>Одна камера на запястье UR5e; внешний Python-контроллер; симуляция и независимая проверка в Webots.</p>'''+cards+'<p>Схемы отражают реализованный цикл. Полного планировщика самостолкновений и подтверждения работы на физическом манипуляторе нет.</p></main>',encoding='utf-8')


def article(output, template, source=HERE/'article.md'):
    d=Document(template)
    manuscript=source.read_text(encoding='utf-8').strip()
    blocks=manuscript.split('\n\n')
    authors=next((block.removeprefix('@authors ') for block in blocks if block.startswith('@authors ')),'')
    body=d._element.body
    for element in list(body):
        if not element.tag.endswith('}sectPr'): body.remove(element)
    d.core_properties.title=manuscript.splitlines()[0].removeprefix('# ')
    d.core_properties.author=authors
    d.add_paragraph('УДК 004.93 + 621.865.8','_УДК')
    def number(value, digits):return f'{value:.{digits}f}'.replace('.',',')
    def add_table(caption, widths, header, records):
        p=d.add_paragraph(caption,'_ЗаголТабл'); p.paragraph_format.keep_with_next=True
        table=d.add_table(rows=0,cols=len(widths)); table.autofit=False
        for col,width in zip(table.columns,widths):col.width=Mm(width)
        for i,row in enumerate([header,*records]):
            for cell,width,text in zip(table.add_row().cells,widths,row):
                cell.width=Mm(width); p=cell.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before=Pt(2); p.paragraph_format.space_after=Pt(2); p.paragraph_format.keep_with_next=i<len(records)
                run=p.add_run(text); run.font.name='Times New Roman'; run.font.size=Pt(8); run.bold=i==0
    for block in blocks:
        if block.startswith('# '):
            d.add_paragraph(block[2:],'_Название'); d.add_paragraph(authors or '[И. О. Фамилия автора]','_Автор')
            p=d.add_paragraph('[Организация, город; электронная почта]','_Автор')
            p.runs[0].font.size=Pt(9)
        elif block.startswith('@authors '):continue
        elif block.startswith('@abstract '):d.add_paragraph(block[10:],'_Аннот')
        elif block.startswith('##! '):
            p=d.add_paragraph(block[4:],'_Подзаголовок')
            p.paragraph_format.page_break_before=True
        elif block.startswith('## '):d.add_paragraph(block[3:],'_Подзаголовок')
        elif block.startswith('@formula '):
            p=d.add_paragraph(style='_Формула')
            p.paragraph_format.keep_with_next=True
            p.add_run(block.removeprefix('@formula ')).font.name='Cambria Math'
        elif block.startswith('@image '):
            _,img,caption=block.split(' ',2)
            p=d.add_paragraph(style='_Рис'); p.paragraph_format.keep_with_next=True
            with Image.open(HERE/img) as graphic:
                ratio=graphic.width/graphic.height
            p.add_run().add_picture(str(HERE/img),width=Mm(min(113,140*ratio)))
            d.add_paragraph(caption,'_ПодрисПодпись')
        elif block=='@table':
            records=[]
            for i,title in enumerate(('Куб','Цилиндр','Тетраэдр')):
                r=json.loads((LAB/f'results/part{i}-transfer/result.json').read_text(encoding='utf-8'))
                assert r['passed'] and r['picker']['status']=='released' and r['part']==f'PART{i}'
                a=r['reconstruction']; records.append([title,number(100*a['volume_iou'],1),number(a['xy_error_mm'],2),number(a['height_error_mm'],2),number(r['xy_error_mm'],2)])
            add_table('Таблица 1. Результаты контрольных переносов',[24,17,24,23,25],
                      ['Деталь','IoU, %','Ошибка XY модели, мм','Ошибка высоты, мм','Ошибка укладки, мм'],records)
        elif block in ('@comparison','@comparison_current'):
            current=block=='@comparison_current'
            data_file='reconstruction_comparison_rev6.csv' if current else 'reconstruction_comparison.csv'
            with (HERE/data_file).open(encoding='utf-8',newline='') as stream:
                measures=list(csv.DictReader(stream))
            methods=('silhouettes','edges','regions')
            lookup={(r['part'],r['method']):r for r in measures}
            if len(measures)!=9 or set(lookup)!={(f'PART{i}',m) for i in range(3) for m in methods}:
                raise ValueError('Expected exactly one comparison measurement for each part and method')
            records=[]
            for i,title in enumerate(('Куб','Цилиндр','Тетраэдр')):
                entries=[lookup[f'PART{i}',m] for m in methods]
                if len({r['frames'] for r in entries})!=1:
                    raise ValueError(f'Frame counts disagree for PART{i}')
                records.append([title,entries[0]['frames'],*(number(100*float(r['volume_iou']),2)
                                if r['status']=='built' else 'Нет модели' for r in entries)])
            add_table(f'Таблица {2 if current else 1}. Объёмный IoU с эталоном, %',[24,19,21,17,32],
                      ['Деталь','Кадры','Силуэты','Рёбра','Трекинг областей'],records)
        elif block=='@rgb_accuracy':
            with (HERE/'rgb_accuracy_comparison.csv').open(encoding='utf-8',newline='') as stream:
                measures=list(csv.DictReader(stream))
            variants=[(method,version) for method in ('edges','regions') for version in ('before','after')]
            lookup={(r['part'],r['method'],r['version']):r for r in measures}
            if len(measures)!=12 or set(lookup)!={(f'PART{i}',*variant) for i in range(3) for variant in variants}:
                raise ValueError('Expected before and after results for each object and RGB method')
            records=[]
            for i,title in enumerate(('Куб','Цилиндр','Тетраэдр')):
                entries=[lookup[f'PART{i}',*variant] for variant in variants]
                if len({r['frames'] for r in entries})!=1:
                    raise ValueError(f'Frame counts disagree for PART{i}')
                records.append([title,*(number(100*float(r['volume_iou']),2) for r in entries)])
            add_table('Таблица 2. Объёмный IoU до и после изменений, %',[25,20,20,24,24],
                      ['Деталь','Рёбра до','Рёбра после','Области до','Области после'],records)
        elif block.startswith('['):d.add_paragraph(block.split('] ',1)[1],'_СписЛитер')
        else:d.add_paragraph(block,'_Текст')
    d.save(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Build the 1CamPicker conference article.')
    parser.add_argument('--template', type=Path, required=True, help='Conference template converted to DOCX')
    parser.add_argument('--output', type=Path, required=True, help='Output DOCX path')
    parser.add_argument('--source', type=Path, default=HERE/'article.md', help='Article manuscript')
    parser.add_argument('--diagrams', action='store_true', help='Also regenerate the architecture diagrams')
    args=parser.parse_args()
    if args.diagrams:
        diagrams()
    article(args.output, args.template, args.source)
