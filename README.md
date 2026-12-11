# Masowo równoległe przetwarzanie obrazów

Kod źródłowy do projektu dyplomowego inżynierskiego „Masowo równoległe przetwarzanie obrazów” (Wydział Elektroniki, Telekomunikacji i Informatyki Politechniki Gdańskiej).

Projekt zawiera 16 algorytmów przetwarzania obrazów w skali szarości (8 bitów na piksel), każdy w kilku wersjach:

- CPU z jednym wątkiem,
- CPU z wieloma wątkami, z podziałem pracy równym albo dynamicznym,
- GPU w OpenCL, także bez kopiowania obrazu dla multi-Otsu i metody dolin,
- GPU w Metal, z kopiowaniem obrazu albo bez niego.

Wszystkie wersje dają obrazy wynikowe identyczne co do piksela. W repozytorium są też interfejs graficzny, programy testowe i pomiarowe, skrypty do wykresów i tabel oraz wyniki pomiarów użyte w pracy.

## Wymagania

Projekt działa tylko na komputerach Mac z procesorem Apple, ponieważ wersje GPU korzystają z interfejsu Metal i z implementacji OpenCL wbudowanej w macOS.

Wersje użyte do pomiarów w pracy:

| Narzędzie lub biblioteka | Wersja |
|---|---|
| komputer | MacBook Pro 14", Apple M3 Pro (5 rdzeni wydajnych, 6 energooszczędnych, GPU o 14 rdzeniach, 18 GB pamięci zunifikowanej) |
| system | macOS 27.2.1 |
| kompilator | Apple clang 21.0.0 (Xcode 27.2), standard C++17 |
| kompilator kerneli Metal | Apple metal 32023.922, język Metal 3.0 |
| OpenCL | 1.2 (systemowy, macOS) |
| CMake | 4.3.1 (wymagane co najmniej 3.16) |
| Ninja | 1.13.2 (opcjonalnie) |
| Qt | 6.11.1 (Homebrew, tylko interfejs graficzny) |
| Python | 3.13.2 z pakietami z pliku `requirements.txt` (OpenCV 5.1 tylko do porównania z biblioteką) |

Biblioteki zewnętrzne:

- **stb_image** i **stb_image_write**: odczyt i zapis plików graficznych. Pliki znajdują się w katalogu `include/`, licencja MIT albo domena publiczna.
- **Qt 6**: interfejs graficzny, licencja LGPL v3.
- **OpenCL, Metal, Metal Performance Shaders**: biblioteki systemowe macOS.
- **OpenCV**: używana tylko w programach porównawczych, licencja Apache 2.0.

## Budowanie

Polecenia uruchamia się w głównym katalogu repozytorium:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/clang++
cmake --build build -j 8
```

Domyślnie budowana jest konfiguracja Release. Podczas budowania:

- program `median_network_codegen` generuje sieci sortujące dla filtru medianowego,
- kernele Metal z katalogu `kernels/metal/` są kompilowane do jednej biblioteki `build/metal/image_processing.metallib`.

Kernele OpenCL z katalogu `kernels/` kompiluje sterownik podczas działania programu.

Interfejs graficzny `img_gui` jest budowany tylko wtedy, gdy CMake znajdzie Qt 6, np. zainstalowane poleceniem `brew install qt`.

Jeżeli w środowisku są ustawione zmienne `CXXFLAGS` albo `LDFLAGS` innego kompilatora (np. z Condy), budowanie może się nie udać. Wtedy należy uruchomić CMake poleceniem `env -u CXXFLAGS -u LDFLAGS -u CFLAGS cmake …`.

Skrypty w Pythonie wymagają środowiska z pakietami:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Uruchamianie

Wszystkie programy należy uruchamiać z głównego katalogu repozytorium, ponieważ ścieżki do kerneli OpenCL (`kernels/*.cl`) i do obrazów są względne. Przykłady:

```bash
./build/img_gui
./build/metal_test
./build/final_comparison --algorithm otsu --sizes 2048 --rounds 1 --output /tmp/otsu.csv
```

Programy pomiarowe przyjmują wspólne opcje:

- `--image`: obraz wejściowy,
- `--output`: plik CSV z wynikami,
- `--threads`: liczba wątków,
- `--repeats`: liczba powtórzeń.

Ich dodatkowe opcje opisano niżej. Domyślne ścieżki wyników wskazują na katalog `results/`, więc uruchomienie bez opcji `--output` nadpisuje wyniki zapisane w repozytorium.

Pomiary należy wykonywać na nieobciążonym komputerze, podłączonym do zasilania, najlepiej z poleceniem `caffeinate -i`. Program uruchomiony w tle system może przenieść na rdzenie energooszczędne, przez co czasy CPU są wtedy kilkukrotnie dłuższe.

## Struktura repozytorium

| Katalog | Zawartość |
|---|---|
| `src/`, `include/` | biblioteka `image_processing`: algorytmy w wersjach CPU, OpenCL i Metal, odczyt i zapis obrazów, pomiar czasu, wspólny podział pracy na wątki (`include/parallel_utils.hpp`) |
| `kernels/` | kernele OpenCL C |
| `kernels/metal/` | kernele w języku Metal Shading Language |
| `gui/` | interfejs graficzny (Qt 6) i warstwa uruchamiająca algorytmy w różnych trybach, wspólna z programami pomiarowymi |
| `tests/` | programy testowe i pomiarowe |
| `helpers/` | skrypty w Pythonie do wykresów, tabel, modelu opłacalności i analizy energii |
| `images/` | obrazy testowe i ich przeskalowane wersje (`*_resolution_change/`) |
| `results/` | wyniki pomiarów (CSV), wykresy i zestawienia użyte w pracy |

## Testy poprawności

Programy testowe porównują piksel po pikselu wyniki wszystkich wersji danego algorytmu z wynikiem CPU na jednym wątku, a różnicę zgłaszają w wyniku programu. Programy pomiarowe także zapisują w każdym wierszu CSV liczbę różniących się pikseli (kolumna `different_pixels`).

| Program | Co sprawdza |
|---|---|
| `negative_test`, `contrast_test`, `thresholding_time_comparison` | operacje punktowe |
| `identity_convolution_test` | filtry konwolucyjne 3×3 |
| `gabor_test` | filtr Gabora |
| `median_filter_test` | warianty filtru medianowego |
| `bernsen_test`, `niblack_sauvola_test` | progowanie lokalne, także na obrazach jednolitych i dla dużych promieni |
| `otsu_test`, `multi_otsu_test`, `peaks_valleys_detection_test` | metoda Otsu, multi-Otsu i metoda dolin |
| `canny_test`, `canny_components_test` | detektor Canny'ego i histereza przez etykietowanie spójnych składowych |
| `region_growing_test` | rozrost obszaru (z opcją `--naive 1` także wersja GPU poszerzająca obszar o jeden piksel na uruchomienie) |
| `distortion_test`, `brown_conrady_test` | korekcja dystorsji radialnej i Browna–Conrady'ego |
| `metal_test`, `metal_extensions_test` | wszystkie algorytmy w Metal, także bez kopiowania i na obrazach o wymiarach niebędących wielokrotnością rozmiaru grupy |
| `check_metal` | dostępność GPU w interfejsie Metal |
| `threshold_search_check` | czas szukania progów multi-Otsu i metodą dolin na CPU i GPU |
| `opencl_fill_buffer_check` | błąd funkcji wypełniania bufora w OpenCL na macOS |

## Odtworzenie wyników z pracy

Poniżej podano, który program i skrypt daje wyniki użyte w pracy. Pliki wyników znajdują się w katalogu `results/`.

### Pomiar końcowy

```bash
caffeinate -i ./build/final_comparison --rounds 5 --threads 11 --output results/final_comparison.csv
.venv/bin/python helpers/final_comparison_plots.py
```

Program `final_comparison` mierzy 16 algorytmów na obrazach `images/cms_resolution_change/cms_{256…8192}.png` w 5 rundach, w każdej rundzie w innej kolejności wersji. Opcje dodatkowe:

- `--algorithm`: lista algorytmów, domyślnie wszystkie,
- `--sizes`: lista boków obrazu,
- `--modes`: wersje `cpu_1t`, `cpu_nt`, `cpu_dynamic`, `opencl`, `opencl_zero_copy`, `metal`, `metal_zero_copy`,
- `--images`: wzorzec ścieżki z `{size}`,
- `--budget`: czas pomiaru jednego wariantu w µs.

Skrypt `final_comparison_plots.py` zapisuje wykresy (PNG i PDF) oraz plik `results/final_comparison_plots/summary.csv` z medianami median rund i wartościami 1,4826·MAD. Z tego pliku korzystają skrypty modelu opłacalności.

### Liczba wątków i narzut tworzenia wątków

```bash
caffeinate -i ./build/thread_scaling --algorithm none --overhead yes
caffeinate -i ./build/thread_scaling --algorithm <nazwa>      # dla każdego z 16 algorytmów
.venv/bin/python helpers/thread_scaling_final.py
```

Wyniki trafiają do pliku `results/thread_scaling_final.csv`, a wykresy do katalogu `results/thread_scaling_final_plots/`.

### Zysk z wektoryzacji pętli

Ten sam kod buduje się drugi raz z wyłączoną wektoryzacją. Opcje muszą być w `CMAKE_CXX_FLAGS_RELEASE`, za `-O3`, bo inaczej `-O3` włącza wektoryzację z powrotem:

```bash
cmake -S . -B build_novec -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
      "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -fno-vectorize -fno-slp-vectorize"
cmake --build build_novec --target final_comparison -j 8
```

Pomiar składa się z 5 rund, w których obie wersje uruchamia się na przemian:

```bash
A=negative,threshold,contrast,convolution,otsu,multi_otsu,peaks_valleys
for r in 1 2 3 4 5; do
  ./build/final_comparison --algorithm $A --sizes 2048,8192 --modes cpu_1t,cpu_nt,cpu_dynamic --rounds 1 --output /tmp/vec_$r.csv
  ./build_novec/final_comparison --algorithm $A --sizes 2048,8192 --modes cpu_1t,cpu_nt,cpu_dynamic --rounds 1 --output /tmp/novec_$r.csv
done
.venv/bin/python helpers/vectorization_current.py merge --vectorized /tmp/vec_{1..5}.csv --no-vectorization /tmp/novec_{1..5}.csv
.venv/bin/python helpers/vectorization_current.py summary
```

Dane z pracy znajdują się w pliku `results/cpu_vectorization_current.csv`.

### Rdzenie wydajne i energooszczędne

```bash
caffeinate -i ./build/core_scheduling_test
.venv/bin/python helpers/core_scheduling_graphs.py
```

Program zapisuje wyniki do plików `results/core_scheduling.csv` oraz `results/core_throughput.csv`. W tym drugim są czasy od 1 do 11 kopii algorytmu uruchomionych jednocześnie. Z kopii filtru medianowego skrypt wyznacza, jaką część pracy rdzenia wydajnego wykonuje rdzeń energooszczędny (0,47).

### OpenCL a Metal

| Program | Wynik | Zawartość |
|---|---|---|
| `opencl_metal_overhead` | `results/opencl_metal_overhead.csv`, `results/metal_timestamp_units.csv` | jednostki znaczników czasu OpenCL i Metal, składniki narzutu (zapis, odczyt, pusty kernel) |
| `opencl_metal_workgroups` | `results/opencl_metal_workgroups.csv` | czas kerneli dla różnych rozmiarów grupy roboczej |
| `metal_median_options` | `results/metal_median_options.csv` | kernel mediany w Metal przy różnych opcjach kompilacji |
| `metal_fp_contract` | `results/metal_fp_contract.csv` | zgodność Metal z CPU przy różnych regułach łączenia mnożenia i dodawania |
| `convolution_local_memory` | `results/convolution_local_memory.csv` | konwolucja 3×3 z fragmentem obrazu w pamięci lokalnej i bez niego |

### Gotowe biblioteki (podrozdział 5.5)

- **MPS**: program `mps_comparison` mierzy funkcje Metal Performance Shaders i porównuje ich wyniki z implementacją własną.
- **OpenCV**:
  - skrypt `helpers/opencv_comparison.py --outputs <katalog>` mierzy funkcje OpenCV w Pythonie;
  - program `opencv_comparison --outputs <katalog>` mierzy te same operacje w implementacji własnej i porównuje wyniki.
- Pomiar wykonano w pięciu rundach. Wyniki są w plikach `results/libraries_final/*_round{1…5}.csv`.
- Skrypt `helpers/libraries_tables.py` tworzy z nich tabelę `results/libraries_final/table_libraries.tex`.

### Model opłacalności GPU

1. `helpers/breakeven_model.py` wyznacza stałe modelu z pliku `summary.csv` i wypisuje je na ekran (w repozytorium są zapisane w pliku `results/breakeven_model.txt`).
2. `helpers/breakeven_predict.py --image cms|clic|mitsubishi` zapisuje przewidywania do pliku `results/model_validation/predictions*.csv`, a skrót SHA-256 do pliku `*.sha256`. Krok wykonano przed pomiarem.
   - Danymi wejściowymi są pliki `inputs_cpu1_2048*.csv` (model B) i `inputs_1024*.csv` (model A). Mierzy się je programem `final_comparison` z opcjami `--sizes 2048 --modes cpu_1t` oraz `--sizes 1024`.
3. Pomiar przypadków testowych mierzy się programem `final_comparison` z opcjami `--algorithm <warianty>` lub `--images images/clic_resolution_change/clic_{size}.png`. Wyniki trafiają do plików `results/model_validation/measured*.csv`.
4. `helpers/breakeven_check.py` porównuje przewidywania z pomiarem i sprawdza skrót SHA-256.
5. `helpers/breakeven_ablation.py` liczy warianty modelu bez jednej części i proste reguły, `helpers/breakeven_bootstrap.py` przedziały ufności, a `helpers/breakeven_plots.py` wykresy.

Test na operacjach z bibliotek (MPS wobec OpenCV) przebiega tak:

- `helpers/library_breakeven_cpu.py` mierzy czasy OpenCV;
- program `library_breakeven` mierzy czasy MPS;
- `helpers/library_breakeven.py predict` i `helpers/library_breakeven.py check` zapisują wyniki do katalogu `results/library_validation/`.

### Zużycie energii

Moc odczytuje się programem systemowym `powermetrics`, który wymaga uprawnień administratora. Uruchamia się go równolegle z programem `energy_run`:

```bash
sudo powermetrics --samplers cpu_power,gpu_power -i 200 -o powermetrics.txt
caffeinate -i ./build/energy_run --cases "<algorytm>:<wersja>:<bok>;…" --seconds 4 --gap 3 --threads 11 --output windows.csv
```

Skrypt `helpers/energy_analysis.py` wykonuje kolejne etapy analizy:

- `calibrate` i `check`: kalibracja i sprawdzenie modelu;
- `schedule`: losowa kolejność okien w rundzie;
- `rounds`: zestawienie pięciu rund.
