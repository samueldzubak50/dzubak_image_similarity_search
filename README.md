# Image Similarity Search (CIFAR-10)

Vyhľadávanie podobných obrázkov pomocou embeddingov z predtrénovanej siete ResNet18
a porovnanie s jednoduchým prístupom založeným na farebnom histograme.

Autori: Bc. Samuel Džubák, Bc. Peter Hanzélý
Predmet: Modelovanie a simulácie mechatronických sústav

## Čo skript robí
- načíta CIFAR-10 (databáza = 10 000 testovacích obrázkov, dotazy = 1 000 trénovacích, 100 z každej triedy)
- získa 512-rozmerné príznaky z vrstvy pool5 siete ResNet18 (vstup 224 × 224)
- vypočíta podobnosť cez cosine similarity a euklidovskú vzdialenosť
- porovná výsledky s farebným histogramom (8 × 8 × 8 = 512 hodnôt)
- vyhodnotí Precision@1, @5 a @10 a vytvorí galérie, grafy a matice zámen

## Spustenie
1. MATLAB s Deep Learning Toolbox a doplnkom Deep Learning Toolbox Model for ResNet-18 Network
2. Stiahni `cifar-10-matlab.tar.gz` (https://www.cs.toronto.edu/~kriz/cifar.html) a v skripte nastav cestu v premennej `archiveFile`
   (ak ju necháš prázdnu, skript sa dataset pokúsi stiahnuť sám)
3. Spusti `image_similarity.m`

Výstupy sa uložia do priečinka `vysledky/`. Náhodnosť je pevne nastavená (`rng(42)`), takže výsledky sú opakovateľné.

## Výsledky
| Metóda | P@1 | P@5 | P@10 |
|---|---|---|---|
| CNN + cosine | 0,816 | 0,770 | 0,748 |
| CNN + euklid | 0,797 | 0,742 | 0,715 |
| Farba + cosine | 0,244 | 0,220 | 0,214 |
| Farba + euklid | 0,253 | 0,230 | 0,223 |

Náhodný výber by dal približne 0,10.

![Precision@5 podľa tried](p5_podla_tried.png)
![Ukážka CNN + cosine](galeria_cnn.png)
![Ukážka farba + cosine](galeria_farba.png)
![Matica zámen CNN](matica_cnn.png)
![Matica zámen farba](matica_farba.png)
