"""Enlarge text in the native Visual Paradigm SVG, leaving every path unchanged."""
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
NS = 'http://www.w3.org/2000/svg'
TAG = '{'+NS+'}'
ET.register_namespace('', NS)
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
WRAP = {
    'Начальная маска и луч к столу': ('Начальная маска', 'и луч к столу'),
    'Проверить контур; уточнить оболочку H': ('Проверить контур;', 'уточнить оболочку H'),
    'Спуск: обновлять высоту по кадрам': ('Спуск: обновлять', 'высоту по кадрам'),
    'Уточнить грани и сохранить сетку': ('Уточнить грани', 'и сохранить сетку'),
    'Модель; результат оценки захвата': ('Модель; результат', 'оценки захвата'),
    'Отказ: модель не построена': ('Отказ: модель', 'не построена'),
}
EDGE = {
    '[мало данных]': (276, 630), '[нет тройки]': (127, 370),
    '[маска непригодна]': (129, 271), 'площадка или отказ': (664, 953),
    'анализ захвата': (701, 712), '[критерий выполнен]': (484, 678),
    '[все три пройдены]': (480, 601), '[остались проходы]': (740, 609),
    'условие остановки': (651, 583), '[проход 2/3, есть H]': (659, 403),
    '[без спуска]': (474, 479),
}


def main():
    svg = ET.parse(HERE/'08_rev9.svg').getroot()
    parents = {child: parent for parent in svg.iter() for child in parent}
    overlay = ET.SubElement(svg, TAG+'g', {'font-family': 'Arial', 'fill': 'black', 'fill-opacity': '1'})
    for t in list(svg.iter(TAG+'text')):
        text = t.text or ''
        if text.startswith('Powered By'):
            continue
        par = parents[t]
        if text in EDGE:
            x,y = EDGE[text]
            ET.SubElement(overlay, TAG+'text', {'x': str(x), 'y': str(y), 'font-size': '18px',
                          'stroke': 'white', 'stroke-opacity': '1', 'stroke-width': '4',
                          'paint-order': 'stroke'}).text = text
        else:
            width = 246 if text.startswith('Отказ:') else (300 if text.startswith(('Спуск:', 'Оценить')) else 310)
            lines = WRAP.get(text, (text,))
            for i,line in enumerate(lines):
                ET.SubElement(par, TAG+'text', {'x': str(width/2),
                              'y': str(21+22*i if len(lines)>1 else 32), 'font-size': '20px',
                              'font-family': 'Arial', 'stroke': 'none', 'text-anchor': 'middle'}).text = line
        par.remove(t)
    width,height = svg.attrib['width'],svg.attrib['height']
    svg.attrib.pop('viewbox',None)
    svg.set('viewBox',f'0 0 {width} {height}')
    svg.set('width',str(3*int(width)))
    svg.set('height',str(3*int(height)))
    svg.insert(0, ET.Element(TAG+'rect', {'width':width, 'height':height, 'fill':'white', 'fill-opacity':'1'}))
    ET.ElementTree(svg).write(HERE/'08_rev9_print.svg',encoding='utf-8',xml_declaration=True)


if __name__ == '__main__':
    main()
