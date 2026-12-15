"""Draw the compact, print-size version of the state diagram in VP/08.json."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SCALE = 3
WIDTH, HEIGHT = 820, 490
LEFT, RIGHT = 12, 770
CENTER = (LEFT+RIGHT)/2


def main():
    image = Image.new('RGB', (WIDTH*SCALE, HEIGHT*SCALE), 'white')
    draw = ImageDraw.Draw(image)
    bold = ImageFont.truetype('arialbd.ttf', 29*SCALE)
    regular = ImageFont.truetype('arial.ttf', 26*SCALE)
    ink = '#182533'

    def px(*values):
        return tuple(v*SCALE for v in values)

    def box(y, bottom, title, *lines):
        draw.rounded_rectangle(px(LEFT, y, RIGHT, bottom), radius=9*SCALE,
                               fill='#f4f6f8', outline=ink, width=2*SCALE)
        for i, line in enumerate((title, *lines)):
            font = bold if i == 0 else regular
            assert draw.textlength(line, font=font) < (RIGHT-LEFT-30)*SCALE, line
            draw.text(px(CENTER, y + 23 + 31*i), line, font=font,
                      fill=ink, anchor='mm')

    def arrow(y, bottom):
        draw.line(px(CENTER, y, CENTER, bottom-10), fill=ink, width=3*SCALE)
        draw.polygon([px(CENTER-8, bottom-12), px(CENTER+8, bottom-12),
                      px(CENTER, bottom)], fill=ink)

    box(6, 79, 'Подготовка осмотра',
        'Маска и три азимута с шагом 120°; иначе отказ')
    arrow(79, 101)
    box(101, 204, 'Осмотр с очередного направления',
        'По пригодным контурам уточняется оболочка',
        'На проходах 2 и 3 — спуск с уточнением высоты')
    arrow(204, 226)
    box(226, 299, 'Выход вверх и завершение прохода',
        'Переход к очередному азимуту, если он остался')
    draw.line([px(RIGHT, 262), px(807, 262), px(807, 151), px(RIGHT+10, 151)],
              fill=ink, width=3*SCALE)
    draw.polygon([px(RIGHT, 151), px(RIGHT+12, 143), px(RIGHT+12, 159)], fill=ink)
    arrow(299, 320)
    box(320, 393, 'Проверка данных и сохранение модели',
        'Данных достаточно — сохранить сетку; иначе отказ')
    arrow(393, 409)
    box(409, 482, 'Оценка площадки по готовой модели',
        'Результат: площадка под присоску или отказ в захвате')
    image.save(HERE/'silhouette_scan_rev8.png', optimize=True)


if __name__ == '__main__':
    main()
