"""Prepare the native VP SVG for print without changing the state graph."""

import xml.etree.ElementTree as ET
from pathlib import Path


HERE = Path(__file__).resolve().parent
NS = 'http://www.w3.org/2000/svg'
TAG = '{'+NS+'}'
ET.register_namespace('', NS)
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
WRAP = {
    'Начальная маска и луч к столу': ('Начальная маска', 'и луч к столу'),
    'Выбрать три азимута через 120°': ('Выбрать три азимута', 'через 120°'),
    'Осмотр: от 65° к 20°, 35°, 25°': ('Осмотр: от 65°', 'к 20°, 35°, 25°'),
    'Проверить контур; уточнить оболочку H': ('Проверить контур;', 'уточнить оболочку H'),
    'Спуск: обновлять высоту по кадрам': ('Спуск: обновлять', 'высоту по кадрам'),
    'Выход вверх; завершить проход': ('Выход вверх;', 'завершить проход'),
    'Уточнить грани и сохранить сетку': ('Уточнить грани', 'и сохранить сетку'),
    'Модель; результат оценки захвата': ('Модель; результат', 'оценки захвата'),
    'Отказ: модель не построена': ('Отказ: модель', 'не построена'),
}
EDGE = {
    '[мало данных]': (225, 623), '[нет тройки]': (135, 186),
    '[маска непригодна]': (52, 103), 'площадка или отказ': (630, 940),
    'анализ захвата': (640, 710), '[критерий выполнен]': (479, 675),
    '[все три пройдены]': (478, 617), '[остались проходы]': (763, 264),
    'условие остановки': (642, 559), '[проход 2/3, есть H]': (600, 402),
    '[без спуска]': (477, 481),
}


def main():
    svg = ET.parse(HERE/'08_rev9.svg').getroot()
    parents = {child: parent for parent in svg.iter() for child in parent}
    overlay = ET.SubElement(svg, TAG+'g', {'font-family': 'Arial', 'fill': 'black', 'fill-opacity': '1'})
    edges = set()
    for t in list(svg.iter(TAG+'text')):
        text = t.text or ''
        if text.startswith('Powered By'):
            continue
        par = parents[t]
        if text in EDGE:
            edges.add(text)
            x, y = EDGE[text]
            ET.SubElement(overlay, TAG+'text', {'x':str(x), 'y':str(y), 'font-size':'20px'}).text = text
        else:
            width = 246 if text.startswith('Отказ:') else (300 if text.startswith(('Спуск:', 'Оценить')) else 310)
            lines = WRAP.get(text, (text,))
            for i, line in enumerate(lines):
                ET.SubElement(par, TAG+'text', {'x':str(width/2), 'y':str(19+23*i if len(lines)>1 else 32),
                              'font-size':'21px', 'font-family':'Arial', 'stroke':'none',
                              'text-anchor':'middle'}).text = line
        par.remove(t)
    assert edges == EDGE.keys()
    # The native clip paths cut gaps for the original transition label positions.
    # Keep endpoints and paths, but remove those clipping masks now that labels are offset.
    for line in svg.iter(TAG+'line'):
        line.attrib.pop('clip-path', None)
    width, height = svg.attrib['width'], svg.attrib['height']
    svg.attrib.pop('viewbox', None)
    svg.set('viewBox', f'-8 -8 {int(width)+16} {int(height)+16}')
    svg.set('width', str(3*(int(width)+16)))
    svg.set('height', str(3*(int(height)+16)))
    svg.insert(0, ET.Element(TAG+'rect', {'x':'-8','y':'-8','width':str(int(width)+16),
               'height':str(int(height)+16),'fill':'white','fill-opacity':'1'}))
    ET.ElementTree(svg).write(HERE/'08_rev10_print.svg', encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    main()
