import argparse
import csv
import hashlib
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parents[1] / 'results')
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--thesis', type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

sources = ['metal_native_2048.csv', 'metal_native_sizes.csv', 'metal_native_thresholds.csv', 'metal_native_large.csv', 'metal_native_negative_confirmation.csv']
summary = {}
cpu = {}
manifest = {}
for name in sources:
    path = args.results / name
    manifest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    groups = defaultdict(list)
    for row in csv.DictReader(path.open()):
        if int(row['cpu_different_pixels']) != 0:
            raise ValueError(f'Pixels differ in {name}')
        key = (int(row['width']), row['algorithm'], float(row['low']), float(row['high']),
               int(row['zero_copy']), row['hysteresis'])
        groups[key].append(row)
    for key, rows in groups.items():
        rounds = defaultdict(list)
        for row in rows:
            rounds[int(row['round'])].append(row)
        if len(rounds) != 5:
            raise ValueError(f'Expected five rounds: {name} {key}')
        totals = [statistics.median(float(r['total_us']) for r in group) for group in rounds.values()]
        kernels = [statistics.median(float(r['kernel_us']) for r in group) for group in rounds.values()]
        white = {int(row['white_pixels']) for row in rows}
        if len(white) != 1:
            raise ValueError(f'Output changed between repeats: {name} {key}')
        summary[key] = dict(total=statistics.median(totals), sd=statistics.stdev(totals),
                            minimum=min(totals), maximum=max(totals), kernel=statistics.median(kernels),
                            white=white.pop(), repeats=len(next(iter(rounds.values()))), source=name)
    cpu_path = Path(str(path) + '.cpu.csv')
    for row in csv.DictReader(cpu_path.open()):
        if int(row['cpu_different_pixels']) != 0:
            raise ValueError(f'CPU results differ: {cpu_path}')
        cpu[(int(row['width']), row['algorithm'], float(row['low']), float(row['high']), row['mode'])] = float(row['total_us'])

names = {'threshold': 'Progowanie', 'negative': 'Negatyw', 'contrast': 'Kontrast', 'otsu': 'Otsu',
         'multi_otsu': 'Multi-Otsu (3 klasy)', 'peaks_valleys': 'Doliny histogramu', 'bernsen': r'Bernsen (\(r=7\))',
         'niblack': r'Niblack (\(r=7\))', 'sauvola': r'Sauvola (\(r=7\))', 'convolution': r'Konwolucja \(3\times3\)',
         'median': r'Mediana \(3\times3\), sortowanie', 'distortion': 'Korekcja dystorsji',
         'resize': r'Zmiana rozmiaru \(\times2\)', 'region_growing': 'Rozrost obszaru',
         'canny': 'Canny (spójne składowe)', 'gabor': r'Gabor (\(25\times25\), 4 kierunki)'}


def measurement(size, algorithm, zero=1, method=None, low=50, high=100):
    return summary[(size, algorithm, float(low), float(high), zero, method or ('components' if algorithm == 'canny' else 'none'))]


def cpu_time(size, algorithm, mode='cpu_nt', low=50, high=100):
    return cpu[(size, algorithm, float(low), float(high), mode)]


def value(number, digits=3):
    return f'{number:.{digits}f}'.replace('.', '{,}')


def math_value(number, digits=3):
    return r'\(' + value(number, digits) + r'\)'


def table(label, caption, columns, header, rows, size=r'\footnotesize'):
    return '\n'.join([r'\begin{table}[H]', r'\centering', r'\caption{' + caption + '}', r'\label{' + label + '}',
                       r'\begingroup', size, r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{@{}' + columns + '@{}}',
                       r'\toprule', header + r' \\', r'\midrule', *[row + r' \\' for row in rows],
                       r'\bottomrule', r'\end{tabular}', r'\endgroup', r'\end{table}', ''])


rows = []
for algorithm, name in names.items():
    copied = measurement(2048, algorithm, 0)
    shared = measurement(2048, algorithm)
    rows.append(' & '.join([name, math_value(cpu_time(2048, algorithm) / 1000),
                           r'\(' + value(copied['total'] / 1000) + r'\pm' + value(copied['sd'] / 1000) + r'\)',
                           r'\(' + value(shared['total'] / 1000) + r'\pm' + value(shared['sd'] / 1000) + r'\)',
                           math_value(copied['total'] / shared['total'], 2), '0']))
current_table = table('tab:metal-zero-copy-all',
                      r'Metal z kopiowaniem i bez kopiowania: CMS \(2048\times2048\), 26 listopada 2026 [ms]. '
                      r'Mediana pięciu median po 30 powtórzeń; \(\pm\) oznacza odchylenie standardowe median rund. '
                      r'Rozgrzewka: co najmniej 5 uruchomień i 200 ms. Kolejność wariantów zmieniana między rundami. '
                      r'CPU: 11 wątków, podział równy. Canny: etykietowanie składowych w obu wariantach Metal. '
                      r'Czas obejmuje uruchomienie i oczekiwanie na GPU; alokacja buforów i pierwsze mapowanie poprzedzają pomiar.',
                      'lrrrrr',
                      r'\textbf{Algorytm} & \shortstack{\textbf{CPU}\\\textbf{11 w.}} & \shortstack{\textbf{Metal}\\\textbf{kopiowanie}} & '
                      r'\shortstack{\textbf{Metal}\\\textbf{zero-copy}} & \shortstack{\textbf{Kopiowanie}\\\(\div\) \textbf{zero-copy}} & '
                      r'\shortstack{\textbf{Różne}\\\textbf{piksele}}', rows)
(args.output / 'metal_extensions_tables.tex').write_text(current_table)

rows = []
for low, high in [(100, 100), (50, 100), (30, 150)]:
    tile = measurement(2048, 'canny', 0, 'tiles', low, high)
    copied = measurement(2048, 'canny', 0, 'components', low, high)
    shared = measurement(2048, 'canny', 1, 'components', low, high)
    rows.append(' & '.join([f'{low} i {high}', math_value(cpu_time(2048, 'canny', low=low, high=high) / 1000),
                           math_value(tile['total'] / 1000), math_value(copied['total'] / 1000),
                           math_value(shared['total'] / 1000), math_value(tile['total'] / shared['total'], 2),
                           str(shared['white'])]))
threshold_table = table('tab:canny-thresholds',
                        r'Canny dla CMS \(2048\times2048\), różne progi [ms], pomiar 26 listopada 2026. '
                        r'Metal: propagacja kafelkowa z kopiowaniem oraz etykietowanie spójnych składowych (CCL). '
                        r'Mediana z pięciu rund po 30 powtórzeń. Wszystkie wyniki identyczne z CPU.',
                        'lrrrrrr',
                        r'\textbf{Progi} & \shortstack{\textbf{CPU}\\\textbf{11 w.}} & \shortstack{\textbf{Metal}\\\textbf{kafelki}} & '
                        r'\shortstack{\textbf{Metal CCL}\\\textbf{kopiowanie}} & \shortstack{\textbf{Metal CCL}\\\textbf{zero-copy}} & '
                        r'\shortstack{\textbf{Kafelki}\\\(\div\) \textbf{CCL z.-c.}} & \shortstack{\textbf{Piksele}\\\textbf{krawędzi}}', rows)

rows = []
for size in [512, 1024, 2048, 4096, 8192]:
    tile = measurement(size, 'canny', 0, 'tiles')
    copied = measurement(size, 'canny', 0)
    shared = measurement(size, 'canny')
    cpu_nt = cpu_time(size, 'canny')
    rows.append(' & '.join([r'\(' + str(size) + r'^2\)', math_value(cpu_nt / 1000),
                           math_value(tile['total'] / 1000), math_value(copied['total'] / 1000),
                           math_value(shared['total'] / 1000), math_value(cpu_nt / shared['total'], 2),
                           math_value(tile['total'] / shared['total'], 2)]))
sizes_table = table('tab:canny-sizes',
                    r'Canny dla obrazów CMS, progi 50 i 100 [ms], pomiar 26 listopada 2026. '
                    r'Mediana z pięciu rund po 30 powtórzeń (dla \(8192^2\): 10 powtórzeń). '
                    r'Kafelki: Metal z kopiowaniem; CCL: etykietowanie składowych. Wszystkie wyniki identyczne z CPU.',
                    'lrrrrrr',
                    r'\textbf{Obraz} & \shortstack{\textbf{CPU}\\\textbf{11 w.}} & \shortstack{\textbf{Metal}\\\textbf{kafelki}} & '
                    r'\shortstack{\textbf{Metal CCL}\\\textbf{kopiowanie}} & \shortstack{\textbf{Metal CCL}\\\textbf{zero-copy}} & '
                    r'\shortstack{\textbf{CPU 11 w.}\\\(\div\) \textbf{CCL z.-c.}} & \shortstack{\textbf{Kafelki}\\\(\div\) \textbf{CCL z.-c.}}', rows)
(args.output / 'canny_thresholds_table.tex').write_text(threshold_table)
(args.output / 'canny_sizes_table.tex').write_text(sizes_table)

negative_copy = measurement(8192, 'negative', 0)
negative_shared = measurement(8192, 'negative')
negative_bytes = 2 * 8192 * 8192
bandwidth = lambda microseconds: negative_bytes / microseconds / 1000
negative_rows = [r'CPU 11 wątków, pętla skalarna (wcześniej) & \(4{,}05\) & \(33\)',
                 'CPU 1 wątek, pętla zwektoryzowana & ' + math_value(cpu_time(8192, 'negative', 'cpu_1t') / 1000) + ' & ' + math_value(bandwidth(cpu_time(8192, 'negative', 'cpu_1t')), 1),
                 'CPU 11 wątków, pętla zwektoryzowana & ' + math_value(cpu_time(8192, 'negative') / 1000) + ' & ' + math_value(bandwidth(cpu_time(8192, 'negative')), 1),
                 r'GPU OpenCL z kopiowaniem (wcześniej) & \(4{,}34\) & ---',
                 'GPU Metal z kopiowaniem & ' + math_value(negative_copy['total'] / 1000) + ' & ---',
                 'GPU Metal bez kopiowania & ' + math_value(negative_shared['total'] / 1000) + ' & ' + math_value(bandwidth(negative_shared['total']), 1),
                 r'GPU OpenCL, sam kernel (wcześniej) & \(1{,}02\) & \(131\)',
                 'GPU Metal, sam kernel z kopiowaniem & ' + math_value(negative_copy['kernel'] / 1000) + ' & ' + math_value(bandwidth(negative_copy['kernel']), 1),
                 'GPU Metal, sam kernel bez kopiowania & ' + math_value(negative_shared['kernel'] / 1000) + ' & ' + math_value(bandwidth(negative_shared['kernel']), 1)]
negative_table = table('tab:unified-memory',
                       r'Negatyw obrazu \(8192\times8192\), \(134\,\mathrm{MB}\) odczytu i zapisu [ms]. '
                       r'CPU i Metal: pomiar 26 listopada 2026, 100 powtórzeń; Metal: mediana pięciu rund. '
                       r'Wiersze oznaczone jako wcześniejsze zachowują poprzednie pomiary OpenCL i skalarnego CPU.',
                       'lrr', r'\textbf{Wersja} & \textbf{Czas [ms]} & \shortstack{\textbf{Przepustowość}\\\textbf{[GB/s]}}', negative_rows, r'\small')
(args.output / 'negative_table.tex').write_text(negative_table)

with (args.output / 'metal_extensions_summary.csv').open('w') as file:
    fields = ['width', 'algorithm', 'low', 'high', 'zero_copy', 'hysteresis', 'total', 'sd', 'minimum', 'maximum', 'kernel', 'white', 'repeats', 'source']
    writer = csv.writer(file)
    writer.writerow(fields)
    for key, record in sorted(summary.items()):
        writer.writerow([*key, *[record[field] for field in fields[6:]]])
(args.output / 'metal_extensions_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

if args.thesis:
    chapter = args.thesis / 'chapters/5_wyniki.tex'
    text = chapter.read_text()
    def replace_table(label, replacement):
        global text
        pattern = r'\\begin\{table\}\[H\](?:(?!\\begin\{table\}).)*?\\label\{' + re.escape(label) + r'\}.*?\\end\{table\}'
        text, count = re.subn(pattern, lambda match: replacement.rstrip(), text, count=1, flags=re.S)
        if count != 1:
            raise ValueError(f'Missing table {label}')
    replace_table('tab:canny-thresholds', threshold_table)
    replace_table('tab:canny-sizes', sizes_table)
    replace_table('tab:unified-memory', negative_table)
    text = text.replace(r'\caption{OpenCL i Metal dla obrazu CMS', r'\caption{Pomiar wcześniejszy, wariant z kopiowaniem i histerezą kafelkową: OpenCL i Metal dla obrazu CMS', 1)
    marker = r'\subsection{Co można jeszcze poprawić}'
    insertion = r'\input{chapters/metal_extensions_tables}' + '\n\n'
    if insertion not in text:
        text = text.replace(marker, insertion + marker, 1)
    for beginning in ['Bez słabych pikseli histereza', 'Śledzenie ścieżki jest z natury sekwencyjne:', 'CPU na 11 wątkach przyspiesza od 3 razy']:
        if beginning in text:
            start = text.index(beginning)
            end = text.index('\n\n', start)
            text = text[:start] + text[end + 2:]
    text = text.replace('Histereza jest częścią sekwencyjną.', 'W wariancie kafelkowym histereza wymaga propagacji między sąsiadami.', 1)
    text = text.replace("    \\item Do sprawdzenia zostają dwa pomysły. Pierwszy to histereza na GPU przez etykietowanie spójnych składowych zamiast powtarzanych uruchomień. Drugi to wersja mieszana: kroki 1--4 na GPU, a histereza na CPU.\n", '')
    old = r'Program \path{tests/canny_test.cpp}, kompilacja Release, obrazy CMS, 100 powtórzeń i mediana.'
    new = r'Program \path{tests/metal_extensions_benchmark.cpp}, kompilacja Release, obrazy CMS, pięć rund po 30 powtórzeń (dla \(8192^2\): 10) i mediana.'
    text = text.replace(old, new, 1)
    section_start = text.index(r'\section{Detektor krawędzi Canny')
    section_end = text.index(r'\section{Korekcja dystorsji obrazu}', section_start)
    canny_section = text[section_start:section_end]
    canny_section = canny_section.replace('ze zdarzeń OpenCL.', 'ze znaczników czasu Metal.')
    canny_section = canny_section.replace(r'Dane są w pliku \path{results/canny_scaling.csv}', r'Dane są w plikach \path{results/metal_native_2048.csv}, \path{results/metal_native_sizes.csv} i \path{results/metal_native_thresholds.csv}')
    text = text[:section_start] + canny_section + text[section_end:]
    ratio = value(negative_copy['total'] / negative_shared['total'], 1)
    memory_start = text.index(r'\subsection{Pamięć zunifikowana:')
    memory_end = text.index(r'\subsection{Co można jeszcze poprawić}', memory_start)
    memory = text[memory_start:memory_end]
    phrase = r'W Metal z kopiowaniem negatyw trwa \('
    if phrase in memory:
        begin = memory.index(phrase) + len(phrase)
        end = memory.index(r'\)', begin)
        memory = memory[:begin] + ratio + memory[end:]
    memory = memory.replace(r'a w OpenCL \(5{,}5\) raza dłużej.', r'a w poprzednim pomiarze OpenCL \(5{,}5\) raza dłużej.')
    text = text[:memory_start] + memory + text[memory_end:]
    improvements_start = text.index(r'\subsection{Co można jeszcze poprawić}')
    first_item = text.find(r'    \item \textbf{Bez kopiowania obrazu.}', improvements_start)
    if first_item >= 0:
        first_item_end = text.index('\n', first_item)
        text = text[:first_item] + text[first_item_end + 1:]
    text = text.replace('w 11 z 15 algorytmów przy użyciu Metal i w 10 przy użyciu OpenCL', 'w 10 z 15 algorytmów przy użyciu Metal i w 9 przy użyciu OpenCL', 1)
    text = text.replace('które nic nie liczą, oraz w rozroście obszaru', 'które wykonują niewiele obliczeń, w wariancie kafelkowym Canny’ego oraz w rozroście obszaru', 1)
    text = text.replace('obejmuje przesłanie obrazu, wszystkie kernele i odczyt wyniku, a', 'obejmuje wszystkie kernele, uruchomienie i oczekiwanie na GPU oraz, w wariancie z kopiowaniem, przesłanie obrazu i odczyt wyniku, a', 1)
    text = text.replace(", a w Cannym, tak jak w rozroście obszaru, można wykonywać kilka kroków histerezy między sprawdzeniami flagi (w obu interfejsach).", ".", 1)
    text = text.replace(r'\ref{sec:opencl-metal-fixes}', r'\ref{sec:cpu-gpu-agreement-implementation}')
    chapter.write_text(text)
    ending_path = args.thesis / 'chapters/6_podsumowanie.tex'
    ending = ending_path.read_text()
    phrase = r'wydłuża przebieg nawet \('
    if phrase in ending:
        begin = ending.index(phrase) + len(phrase)
        end = ending.index(r'\)', begin)
        ending = ending[:begin] + ratio + ending[end:]
    ending_path.write_text(ending)
    (args.thesis / 'chapters/metal_extensions_tables.tex').write_text(current_table)
