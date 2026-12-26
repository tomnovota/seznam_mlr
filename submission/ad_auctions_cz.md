# Reklamní aukce: úloha pro přijímací řízení, výzkumník strojového učení pro reklamní systémy

Tomáš Novotný

Tento dokument je česká verze notebooku `ad_auctions.ipynb`. Má stejnou strukturu i výsledky, ale
neobsahuje zdrojový kód. Popisky v obrázcích jsou anglicky, pod každým obrázkem je český popis.

## Shrnutí

| Úloha | Odpověď |
|---|---|
| 1.1 Podíly výher (podle nabídky) | C 38,0 %, A 35,8 %, B 26,2 % |
| 1.2 Cena v každé aukci | druhá nejvyšší nabídka: medián 13, průměr 16,2; úplný seznam je v `part1_prices.csv` |
| 1.3 Celkový výnos | 16 165; minimální cena by přidala méně než 1 % |
| 1.4 Rozdělení cen | log-normální (medián 13,0, σ = 0,73) a k tomu 4,2 % nulových cen z aukcí s jedním účastníkem |
| 1.5 Ochota platit | za proklik: nejvyšší C (rozdíl proti A není statisticky významný), nejnižší B |
| 1.6 Vývoj ceny v čase | žádný trend, žádný denní vzorec, žádná závislost na předchozích cenách |
| 2.1 Faktory | feature_1: kvalita reklamy, specifická pro inzerenta. feature_2: kontext zobrazení stránky během dne, například návštěvnost |
| 2.3 Podíly výher (podle online bidu) | B 70,3 %, A 15,5 %, C 14,2 %; příčinou je vyšší pravděpodobnost prokliku reklam B |
| 2.4 Cena za proklik | medián 9,63 v aukcích s alespoň dvěma účastníky |
| 2.5 Celkový výnos | 4 548 podle skutečných prokliků (očekávaný 4 643) |
| 3.1 Model prokliku | logistická regrese s účastníkem a feature_2; log-loss z křížové validace 0,640, nejlepší dosažitelná hodnota je asi 0,638 |
| 3.2.1 Predikce na testovacích datech | průměrná pravděpodobnost prokliku A 0,152, B 0,294, C 0,143; vše je v `part3_test_predictions.csv` |
| 3.2.2 Očekávaný výnos z testovacích aukcí | 301,5, s 95% rozmezím přibližně 140–460 |

## Předpoklady

Zadání nechává několik případů otevřených. Volím toto řešení:

| Situace | Volba | Důvod |
|---|---|---|
| Chybějící nabídka | účastník se aukce nezúčastnil | nabídky přesně odpovídají řádkům v souboru s faktory |
| Shoda nejvyšších nabídek (108 z 1 000 aukcí) | každý z k shodných účastníků získá 1/k výhry | odpovídá očekávanému podílu při losování; cena je stejná, ať vyhraje kdokoli z nich |
| Jediný účastník (42 aukcí) | cena 0 | pravidla jinou cenu neurčují; vliv minimální ceny zkoumají části 1.3 a 2.5 |
| „První“ a „druhý“ v části 2 | pořadí podle online bidu | jen tak cena nikdy nepřesáhne vlastní nabídku výherce |
| Výnos v 2.5 | cena × skutečný proklik | prokliky jsou známé; očekávaný výnos slouží jako kontrola |
| Faktory v testovacích datech | vyděleny 10 | zdůvodnění je v 3.2.1 |

# Data

K dispozici jsou dvě dvojice souborů. Soubory *bids* mají jeden řádek na aukci, soubory *features*
jeden řádek na nabídku. Trénovací soubory obsahují 1 000 aukcí a testovací 100, vše z jednoho dne.
Testovací aukce proběhly jako první, před trénovacími.

| | trénovací | testovací |
|---|---:|---:|
| aukce | 1 000 | 100 |
| nabídky | 2 641 | 265 |
| od | 02:10 | 00:00 |
| do | 23:59 | 02:09 |
| chybějící nabídky A | 88 | 8 |
| chybějící nabídky B | 161 | 17 |
| chybějící nabídky C | 110 | 10 |
| aukce s 1 účastníkem | 42 | 5 |
| aukce se 2 účastníky | 275 | 25 |
| aukce se 3 účastníky | 683 | 70 |
| prokliky | 380 | 28 |
| nejvíce prokliků v jedné aukci | 1 | 1 |

Mezi po sobě jdoucími aukcemi je vždy 78 až 79 sekund.

**Nabídky (trénovací data)**

| účastník | počet | průměr | sm. odchylka | min | 25 % | medián | 75 % | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 912 | 17,7 | 14,4 | 2 | 8 | 14 | 22 | 122 |
| B | 839 | 17,9 | 14,4 | 1 | 8 | 13 | 22 | 104 |
| C | 890 | 18,2 | 14,7 | 1 | 8 | 14 | 23 | 118 |

**Faktory**

| soubor | feature_1: průměr | min | max | feature_2: průměr | min | max |
|---|---:|---:|---:|---:|---:|---:|
| trénovací | 1,49 | 0,68 | 2,35 | 2,18 | 1,99 | 2,27 |
| testovací | 14,90 | 7,03 | 22,32 | 20,42 | 19,83 | 20,91 |

![Nabídky účastníků](figures/data_bids.png)

*Vlevo: rozdělení nabídek jednotlivých účastníků (logaritmická osa). Vpravo: nabídky A a C ve stejné
aukci.*

Pořadová korelace nabídek ve stejné aukci je 0,85 (A a B), 0,89 (A a C) a 0,87 (B a C).

Co je důležité pro další části:

- **Ne každý se účastní každé aukce.** 42 trénovacích aukcí má jediného účastníka, takže v nich
  neexistuje druhá cena (viz 1.3).
- **Všichni tři účastníci mají velmi podobné rozdělení nabídek**, zešikmené doprava a na
  logaritmické škále téměř symetrické.
- **Nabídky ve stejné aukci spolu silně souvisejí.** Některé reklamní plochy mají zkrátka větší
  hodnotu pro všechny, proto je třeba účastníky porovnávat v rámci stejné aukce (viz 1.5).
- **V každé aukci je nejvýše jeden proklik**, protože se zobrazí jen výherce.
- **Faktory v testovacích datech jsou asi desetkrát větší než v trénovacích** (viz 3.2.1).

# Část 1: aukce

Části 1 a 2 používají stejný mechanismus: účastníci se seřadí podle skóre a výherce zaplatí právě
tolik, aby vyrovnal druhého v pořadí. V části 1 je skóre nabídka, v části 2 je to nabídka ×
pravděpodobnost prokliku. Obojí proto počítá jedna funkce a část 1 je zvláštní případ, kdy jsou
všechny pravděpodobnosti rovny 1.

## 1.1 Procenta výher

**C vyhrává 38,0 % všech aukcí, A 35,8 % a B 26,2 %.**

Ve 108 aukcích mají nejvyšší nabídku dva nebo tři účastníci a zadání neříká, kdo pak vyhrává.
**Výhru dělím rovným dílem**: každý z k shodných účastníků získá 1/k. Tolik by každý z nich získal
v průměru, kdyby se výherce losoval. Pro ověření také výherce 1 000× náhodně losuji. Tabulka
obsahuje i běžnou zkratku `idxmax`, která vždy vybere první sloupec.

| účastník | rovné dělení, výhry % | losování, průměr % | losování, sm. odchylka | `idxmax`, výhry % (zkreslené) | počet účastí |
|---|---:|---:|---:|---:|---:|
| A | 35,82 | 35,82 | 0,48 | 40,3 | 912 |
| B | 26,17 | 26,16 | 0,40 | 25,4 | 839 |
| C | 38,02 | 38,02 | 0,46 | 34,3 | 890 |

Losování se shoduje s rovným dělením a C zůstává před A v 994 z 1 000 losování. `idxmax` by každou
shodu přiřkl prvnímu sloupci a na první místo by chybně zařadil A. Nízký podíl B je zčásti dán tím,
že se B účastní méně často.

## 1.2 Cena v každé aukci

**Cena je druhá nejvyšší nabídka: medián 13, průměr 16,2, rozsah 0–103.** Všech 1 000 cen je uloženo
v `part1_prices.csv`. Tabulka ukazuje dvě náhodné aukce od každého případu, který může nastat:

- při **shodě na prvním místě** se druhá nejvyšší nabídka rovná nejvyšší, takže výherce platí svou
  vlastní nabídku, ať je to kdokoli;
- při **jediném účastníkovi** druhá nabídka neexistuje a cena je 0 (viz 1.3).

| případ | počet aukcí | ukázková aukce | A | B | C | cena |
|---|---:|---:|---:|---:|---:|---:|
| 1 účastník | 42 | 904 | – | – | 13 | 0 |
| | | 969 | 14 | – | – | 0 |
| 2 účastníci, jedna nejvyšší nabídka | 254 | 352 | 9 | – | 12 | 9 |
| | | 612 | 11 | 10 | – | 10 |
| 2 účastníci, shoda obou | 21 | 114 | 9 | – | 9 | 9 |
| | | 412 | – | 4 | 4 | 4 |
| 3 účastníci, jedna nejvyšší nabídka | 596 | 615 | 50 | 36 | 38 | 38 |
| | | 168 | 10 | 4 | 8 | 8 |
| 3 účastníci, shoda všech tří | 11 | 682 | 14 | 14 | 14 | 14 |
| | | 767 | 5 | 5 | 5 | 5 |
| 3 účastníci, shoda dvou nejvyšších | 76 | 720 | 8 | 8 | 7 | 8 |
| | | 1032 | 16 | 16 | 14 | 16 |

## 1.3 Celkový výnos

**Celkový výnos je 16 165** v jednotkách nabídek.

### Aukce s jediným účastníkem

Ve 42 aukcích byl jen jeden účastník. Pravidlo „zaplať druhou nejvyšší nabídku“ pak žádnou cenu
neurčuje. Používám **0**, protože zadání o minimální ceně nemluví a její vymyšlení by změnilo
výsledky.

Skutečný prodejce by plochu sotva dal zadarmo. Obvyklým řešením je **minimální (rezervní) cena r**:
nabídky pod r se odmítnou a výherce zaplatí druhou nabídku, nebo r, podle toho, co je vyšší. Vyšší r
přinese více od jediných účastníků, ale některé plochy zůstanou neprodané. Které r je pro prodejce
nejlepší? Počítám výnos pro každé r. Protože nejlepší r vypadá na stejných datech lépe, než ve
skutečnosti je, volím r také na čtyřech pětinách aukcí a zisk měřím na zbytku (5násobná křížová
validace, 20× opakovaná).

![Vliv minimální ceny na výnos](figures/1_3_minimum_price.png)

*Změna výnosu podle minimální ceny r: všechny aukce (černě), aukce s jediným účastníkem (modře), aukce
se dvěma nebo třemi účastníky (oranžově).*

**Minimální cena by přidala méně než 1 %.** Nejlepší hodnota je r = 4 s výnosem 16 320, tedy
o 0,96 % vyšším. Na aukcích, které se k volbě r nepoužily, je zisk stejný, protože každé rozdělení
dat vybere stejnou hodnotu. Celý zisk pochází od jediných účastníků (+160), ostatní aukce ztrácejí 5.
V nich cenu určuje už konkurence a vyšší r hlavně nechává plochy neprodané. Od r = 7 by prodejce
prodělával.

Výpočet předpokládá, že by účastníci své nabídky nezměnili a že neprodaná plocha nemá žádnou hodnotu.
Pokud ji prodejce může zaplnit jinou reklamou, vyplatí se vyšší r.

Výnos 16 165 odpovídá pravidlům části 1, kde platí každý výherce. Podle pravidel části 2 platí
výherce jen za proklik a výnos je mnohem nižší (viz 2.5).

## 1.4 Rozdělení cen

**Ceny mají přibližně log-normální rozdělení** s mediánem 13,0 a σ = 0,73 a k tomu 4,2%
pravděpodobnost nulové ceny, když je účastník jediný.

- **Která data.** Úloha se ptá na ceny z pohledu prodejce, proto používám zaplacené ceny, ne všechny
  nabídky. Nuly plynou z pravidla pro jediného účastníka a beru je zvlášť. Zbývá 958 cen.
- **Kandidáti.** Histogram je zešikmený doprava a ceny jsou kladné, proto zkouším čtyři běžná
  rozdělení tohoto tvaru.
- **Odhad parametrů: metoda maximální věrohodnosti (MLE).** Volí parametry, při kterých jsou
  pozorované ceny nejpravděpodobnější. Pro všechny čtyři kandidáty funguje stejně a AIC ji vyžaduje.
- **Porovnání: AIC.** Odměňuje dobrou shodu s daty a penalizuje parametry navíc. Důležité jsou jen
  rozdíly mezi modely, proto tabulka uvádí vzdálenost od nejlepšího, která je pro nejlepší model
  z definice 0.
- **Test: chí-kvadrát test dobré shody.** AIC říká jen to, který kandidát je nejlepší, ne zda je
  dobrý. Test zjišťuje, zda se pozorované četnosti cen liší od těch, které rozdělení předpovídá.
  Obvyklý Kolmogorovův–Smirnovův test nepoužívám, protože předpokládá spojitá data bez opakujících se
  hodnot, a ceny jsou celá čísla. *Malá* p-hodnota rozdělení zamítá.

| rozdělení | AIC | vzdálenost od nejlepšího | chí-kvadrát | p-hodnota |
|---|---:|---:|---:|---:|
| log-normální | 7 027,3 | 0,0 | 23,2 | 0,623 |
| gama | 7 091,6 | 64,3 | 51,1 | 0,002 |
| Weibullovo | 7 157,4 | 130,1 | 73,2 | < 0,001 |
| exponenciální | 7 332,1 | 304,9 | 137,8 | < 0,001 |

Pořadí je stejné i při použití všech nabídek (vzdálenosti 0, 181, 361 a 810).

![Rozdělení cen](figures/1_4_distribution.png)

*Vlevo: histogram cen a čtyři odhadnutá rozdělení. Vpravo: pozorované kvantily proti kvantilům
log-normálního rozdělení (Q–Q graf).*

Log-normální rozdělení je podle AIC jednoznačně nejlepší a jako jediné ho test nezamítá. Pravý obrázek
porovnává pozorované ceny s těmi, které log-normální rozdělení předpovídá: body na přímce znamenají
shodu. Jen několik nejvyšších cen je nižších, než by se čekalo. Jde o dobrý popis, ne o přesný zákon,
protože cena je druhá nejvyšší ze dvou nebo tří navzájem závislých nabídek.

## 1.5 Ochota platit

**Nejvyšší ochotu platit za proklik má C a nejnižší B.** Náskok C před A není statisticky významný.

**Co měřím.** V aukci typu second-price je nejlepší strategií nabídnout to, jakou má pro mě plocha
skutečnou hodnotu, takže ochotu platit ukazuje *nabídka*. Zaplacená cena ne, protože tu určují
konkurenti.

**Jak porovnávám.** Průměrné nabídky jsou zavádějící, protože B častěji vynechává levné aukce.
Účastníky porovnávám **v rámci stejné aukce** lineární regresí log(nabídka) s jedním členem pro každou
aukci (jak je plocha cenná) a jedním pro každého účastníka. Členy účastníků pak říkají, o kolik procent
nabízí jeden za stejnou plochu více než druhý.

**Dvě jednotky.** Část 2 vysvětluje, že inzerenti platí jen za proklik, takže nabídka je ochota platit
*za proklik*. Hodnota samotného zobrazení je pro ně nabídka × pravděpodobnost prokliku, tedy ochota
platit *za zobrazení*. Uvádím obojí.

**Testy.** Všechny jsou Waldovy testy v regresi se směrodatnými chybami shlukovanými podle aukcí,
protože nabídky v jedné aukci nejsou nezávislé.

1. *Liší se účastníci vůbec?* Jeden společný test všech tří.
2. *Kteří se liší?* Společný test neřekne, kdo je nejvýše a kdo nejníže, proto pak porovnávám
   dvojice. Regrese přitom stále používá najednou všechny aukce se dvěma i třemi účastníky.
   P-hodnoty upravuji kvůli třem porovnáním (Holmova metoda).

| ochota platit | dvojice | rozdíl % | 95% interval | p-hodnota (Holm) |
|---|---|---:|---:|---:|
| za proklik (nabídka) | B proti A | −5,0 | −8,1 až −1,9 | 0,004 |
| | C proti A | +2,2 | −0,8 až 5,4 | 0,152 |
| | C proti B | +7,7 | 4,2 až 11,2 | < 0,001 |
| za zobrazení (nabídka × prob) | B proti A | +60,7 | 55,5 až 66,0 | < 0,001 |
| | C proti A | −1,5 | −4,5 až 1,5 | 0,316 |
| | C proti B | −38,7 | −40,7 až −36,6 | < 0,001 |

Společný test všech tří účastníků: p = 4·10⁻⁵ za proklik, p = 8·10⁻²²⁵ za zobrazení.

- **Za proklik:** ve stejné aukci nabízí B asi o 5 % méně než A a C asi o 8 % více než B. Prosté
  průměry (A 17,66, B 17,86, C 18,21) řadí B na druhé místo jen proto, že jeho nabídky pocházejí
  z dražších aukcí: medián nabídek A a C je 10,5, když B chybí, a 15,0, když se účastní.
- **Za zobrazení se pořadí obrací:** hodnota pro B je asi o 61 % vyšší než pro A, zatímco A a C nelze
  odlišit. B nabízí za proklik méně, ale na jeho reklamy se kliká mnohem častěji, takže plocha má
  největší hodnotu právě pro B.

Hodnoty v tabulce jsou nabídky, proto je mou odpovědí pořadí za proklik. Pro prodejce je důležitější
pořadí za zobrazení, jak ukazuje část 2. Obojí předpokládá, že účastníci nabízejí svou skutečnou
hodnotu. Kvůli omezeným rozpočtům by mohli nabízet méně.

## 1.6 Vývoj ceny v čase

**Cena nemá žádný trend ani denní vzorec a nezávisí na předchozích cenách.**

Jednotlivé ceny hodně kolísají, proto přidávám klouzavý medián a prostřední polovinu cen v hodinovém
okně. Medián neovlivní několik velmi vysokých cen. Pravý obrázek je standardní nástroj pro časové
řady, autokorelační funkce: jak silně cena souvisí s cenou o jednu, dvě a více aukcí dříve. Aukce jsou
v čase rozmístěny rovnoměrně, takže ji lze použít přímo.

**Testy.** Kde to jde, volím testy založené na pořadí, protože ceny jsou zešikmené.

- *Existuje trend?* Spearmanova pořadová korelace ceny a času.
- *Liší se cena mezi hodinami?* Kruskalův–Wallisův test, který porovnává více skupin bez předpokladu
  normálního rozdělení.
- *Závisí cena na předchozích cenách?* Ljungův–Boxův test, který ověřuje mnoho autokorelací najednou.
  Používám 10 aukcí zpět a 46, což je asi hodina.

![Vývoj ceny v čase](figures/1_6_price_over_time.png)

*Vlevo: cena v každé aukci, klouzavý medián a prostředních 50 % cen v hodinovém okně. Vpravo:
autokorelace; pás je 95% rozmezí pro nezávislé ceny.*

| test | otázka | p-hodnota |
|---|---|---:|
| Spearmanova korelace (0,017) | trend | 0,59 |
| Kruskalův–Wallisův | rozdíl mezi hodinami | 0,97 |
| Ljungův–Boxův, 10 zpět | závislost na minulých cenách | 0,23 |
| Ljungův–Boxův, 46 zpět | závislost na minulých cenách | 0,23 |

Žádný test nenachází vzorec. V grafu autokorelace lze čekat, že se jedna nebo dvě ze 46 hodnot ocitnou
mimo pás náhodou. Predikční model typu ARIMA by tedy neměl co využít. Nezávislost to nedokazuje, ale
podporuje to přístup z 1.4, kde ceny beru jako náhodné výběry z jednoho rozdělení. Data pokrývají
jediný den, takže týdenní ani sezónní vzorce posoudit nelze.

# Část 2: online aukce

## 2.1 Co zachycují faktory 1 a 2?

**feature_1 se chová jako kvalita reklamy, jejíž vliv je specifický pro inzerenta. feature_2 se chová
jako kontext zobrazení stránky, který se mění během dne, například návštěvnost nebo aktivita
uživatelů.**

### Kde se faktory mění

| | rozptyl vysvětlený aukcí | rozptyl vysvětlený účastníkem | pořadová korelace s nabídkou |
|---|---:|---:|---:|
| feature_1 | 0,089 | 0,943 | 0,002 |
| feature_2 | 1,000 | 0,000 | −0,011 |

![Faktory](figures/2_1_factors.png)

*Vlevo: feature_1 a prob, každý inzerent tvoří samostatný shluk. Vpravo: feature_2 tvoří během dne
hladkou křivku.*

feature_1 patří k reklamě inzerenta. feature_2 je stejný pro všechny reklamy v aukci a sleduje denní
dobu.

### Jak faktory tvoří `prob`

`prob` leží mezi 0 a 1 a modely prokliku bývají logistické regrese. V takovém modelu je logaritmus
šance, log(prob / (1 − prob)), součtem jednoduchých členů. Na logaritmus šance proto odhaduji lineární
regrese a přidávám členy, dokud zbývá co vysvětlovat.

| model | R² | největší chyba v logaritmu šance |
|---|---:|---:|
| oba faktory | 0,7821 | 0,51 |
| + úroveň pro každého účastníka | 0,9987 | 0,081 |
| + sklon feature_1 pro každého účastníka | 1,0000 | 1,4·10⁻¹⁴ |

Poslednímu modelu nezbývá žádná chyba kromě počítačového zaokrouhlení a jeho koeficienty jsou kulatá
čísla. Toto je tedy vzorec, podle kterého vzniklo `prob` (σ je logistická funkce, která převádí
logaritmus šance zpět na pravděpodobnost):

$$\text{prob} = \sigma(-10 + 4\cdot\text{feature\_2} + w\cdot\text{feature\_1}),\qquad
w_A = \text{0,2},\; w_B = \text{0,5},\; w_C = \text{0,1}$$

### Co každý faktor dělá v aukci

Vždy jeden faktor „vypnu“ tak, že jeho člen nahradím průměrem, a aukce znovu vyhodnotím podle online
bidu. Oba faktory také ověřuji na skutečných proklicích zobrazených reklam logistickou regresí.

| vypnuto | aukce s jiným výhercem | výhry A % | výhry B % | výhry C % |
|---|---:|---:|---:|---:|
| nic (skutečné aukce) | 0,0 | 15,5 | 70,3 | 14,2 |
| feature_1 | 452,8 | 35,8 | 26,2 | 38,0 |
| feature_2 | 17,0 | 15,5 | 70,8 | 13,7 |

Na skutečných proklicích má feature_1 koeficient 0,9 (95% interval −0,4 až 2,2) a feature_2 4,5
(95% interval 2,5 až 6,6).

| | feature_1 | feature_2 |
|---|---|---|
| mění se podle | inzerenta (94 % rozptylu) | aukce (100 %), podle denní křivky |
| vliv na `prob` | váha se liší podle inzerenta, zdaleka největší je u B | pro všechny stejný |
| role v aukci | rozhoduje, kdo vyhraje | určuje, jak pravděpodobný je proklik, zřídka kdo vyhraje |
| potvrzeno skutečnými prokliky | nelze oddělit od účastníka | ano |

- **feature_1:** bez něj mají všechny reklamy v aukci stejnou pravděpodobnost prokliku, takže pořadí je
  stejné jako v části 1. Záleží téměř výhradně na rozdílu *mezi* inzerenty. Kolísání *uvnitř* jednoho
  inzerenta změní výherce jen ve 12 aukcích. Hodnoty nelze mezi inzerenty porovnávat přímo: C má vyšší
  hodnoty než A, ale nižší váhu, a výsledná pravděpodobnost prokliku je o něco nižší.
- **feature_2:** může popisovat návštěvnost webu prodejce nebo aktivitu jeho uživatelů. Data to
  potvrdit nemohou. Aukce navíc přicházejí po celý den stejným tempem, takže feature_2 není počet
  aukcí.

Jde o interpretaci dat, ne o zdokumentovaný význam. Přesný vzorec s kulatými čísly také naznačuje, že
data jsou simulovaná.

## 2.2 Online bidy a 2.3 výherci

**Podle online bidu vyhrává B 70,3 % aukcí, A 15,5 % a C 14,2 %.** B si proti části 1 polepší
o 44 procentních bodů. První tabulka ukazuje jednu náhodnou aukci od každého případu.

| případ | aukce | účastník | nabídka | prob | online bid | výherce | proklik |
|---|---:|---|---:|---:|---:|---|---:|
| shoda v části 1, rozhodlo prob | 345 | B | 15 | 0,462 | 6,930 | ano | 0 |
| | | C | 15 | 0,262 | 3,937 | ne | 0 |
| jediný účastník | 503 | C | 18 | 0,291 | 5,246 | ano | 0 |
| stejný výherce jako v části 1 | 550 | A | 18 | 0,330 | 5,936 | ano | 0 |
| | | B | 8 | 0,504 | 4,029 | ne | 0 |
| | | C | 12 | 0,314 | 3,767 | ne | 0 |
| jiný výherce | 824 | A | 11 | 0,271 | 2,983 | ne | 0 |
| | | B | 7 | 0,450 | 3,150 | ano | 1 |
| | | C | 7 | 0,265 | 1,852 | ne | 0 |

| účastník | část 1: podle nabídky, % | část 2: podle online bidu, % | změna, p. b. | průměrná nabídka | průměrné prob | průměrný online bid |
|---|---:|---:|---:|---:|---:|---:|
| A | 35,82 | 15,5 | −20,32 | 17,66 | 0,26 | 4,50 |
| B | 26,17 | 70,3 | +44,13 | 17,86 | 0,43 | 7,71 |
| C | 38,02 | 14,2 | −23,82 | 18,21 | 0,25 | 4,50 |

Výherce se změní ve 453 aukcích (shody se počítají jako zlomky).

**Příčinou je pravděpodobnost prokliku reklam B.** Všichni tři nabízejí za proklik podobné částky, ale
proklik je u reklam B asi 1,7× pravděpodobnější. Jak ukazuje 2.1, způsobuje to člen s feature_1.

Všech 380 prokliků patří výherci podle online bidu, takže takto se reklamy skutečně přidělovaly.
Pořadí z části 1 je hypotetické.

## 2.4 Cena za proklik

**V aukcích s alespoň dvěma účastníky je medián ceny za proklik 9,63 (průměr 13,06), v průměru 69 %
nabídky výherce.** Podle pravidla platí

$$\text{cena za proklik} = \frac{\text{p.p. druhého}}{\text{p.p. prvního}}\times
\text{nabídka druhého} = \frac{\text{online bid druhého}}{\text{p.p. prvního}}$$

To je nejnižší nabídka, se kterou by výherce ještě vyhrál. Lepší reklama proto platí proti stejnému
konkurentovi za proklik méně. Jediný účastník nemá druhého v pořadí, takže jeho cena je 0 jako
v části 1. Tabulka ukazuje dvě náhodné aukce od každého případu.

| případ | aukce | první | nabídka | p.p. | online bid | druhý | nabídka | p.p. | online bid | cena za proklik | proklik | zaplaceno |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| jediný účastník, s proklikem | 515 | C | 14 | 0,300 | 4,204 | – | – | – | – | 0 | 1 | 0 |
| | 1073 | B | 14 | 0,285 | 3,988 | – | – | – | – | 0 | 1 | 0 |
| jediný účastník, bez prokliku | 278 | A | 9 | 0,275 | 2,476 | – | – | – | – | 0 | 0 | 0 |
| | 1026 | A | 21 | 0,180 | 3,772 | – | – | – | – | 0 | 0 | 0 |
| dva nebo tři účastníci, s proklikem | 728 | C | 23 | 0,272 | 6,261 | B | 12 | 0,463 | 5,551 | 20,391 | 1 | 20,391 |
| | 871 | B | 7 | 0,428 | 2,995 | A | 7 | 0,250 | 1,752 | 4,094 | 1 | 4,094 |
| dva nebo tři účastníci, bez prokliku | 523 | B | 14 | 0,474 | 6,634 | C | 16 | 0,285 | 4,562 | 9,629 | 0 | 0 |
| | 215 | A | 122 | 0,248 | 30,260 | B | 66 | 0,421 | 27,773 | 111,970 | 0 | 0 |

## 2.5 Celkový výnos

**Celkový výnos je 4 548**, tedy součet cen v aukcích, kde výherce získal proklik.

Počítám také **očekávaný výnos**: cena × pravděpodobnost prokliku výherce (`prob`), sečteno přes
všechny aukce. Je to průměrný výnos, kdyby se stejné aukce mnohokrát opakovaly s novými návštěvníky.
Používám ho ke dvěma účelům:

1. **Kontrola výsledku.** Pokud je `prob` správné, měl by se skutečný a očekávaný výnos lišit jen
   náhodou.
2. **Co kdyby se reklamy řadily jen podle nabídky a stále se platilo za proklik?** Ve 453 aukcích by se
   zobrazila jiná reklama. Tu v dané aukci nikdo neviděl, takže nemůžeme vědět, zda by získala proklik.
   Nejlepší dostupnou náhradou je její `prob`. Obě pořadí porovnávám podle očekávaného výnosu, aby se
   měřila stejně.

Skutečný výnos je 4 548,17 a očekávaný 4 643,44. Rozdíl je −95, zatímco směrodatná odchylka způsobená
náhodností prokliků je 248.

| | očekávaný výnos | očekávané prokliky |
|---|---:|---:|
| řazení podle nabídky | 4 882,0 | 298,2 |
| řazení podle online bidu | 4 643,4 | 377,7 |
| rozdíl, % | −4,9 | +26,6 |

- **Kontrola:** skutečný výnos je hluboko uvnitř rozmezí náhody, takže `prob` odpovídá proklikům.
- **S částí 1 nelze srovnávat:** výnos 16 165 předpokládal, že platí každý výherce, zde platí jen 380
  výherců s proklikem.
- **Kompromis:** řazení podle online bidu přináší proti řazení podle nabídky o 4,9 % nižší očekávaný
  výnos, ale o 27 % více očekávaných prokliků. Vzdává se části okamžitého výnosu ve prospěch reklam, na
  které lidé skutečně klikají. Tento výsledek je jen tak dobrý, jak dobré je `prob` pro nezobrazené
  reklamy, a to prokliky ověřit nemohou.
- **Minimální cena:** při platbě za proklik se minimum vztahuje na online bid. Závěr je stejný jako
  v 1.3: nejlepší hodnota (1,3) přidá méně než 1 %, konkrétně 0,86 %, a na aukcích, které se k její
  volbě nepoužily, 0,75 %.

Obě porovnání předpokládají, že by inzerenti své nabídky nezměnili.

# Část 3: model

## 3.1 Model prokliku

**Můj model je logistická regrese s účastníkem a feature_2, natrénovaná na zobrazených reklamách.**

### Na čem trénovat

Reklama, která prohrála, se nikdy nezobrazila, takže její `click = 0` nic neříká o návštěvnících. Aukce
potřebuje P(proklik | zobrazení). Trénink na všech řádcích by místo toho odhadoval pravděpodobnost, že
reklama vyhraje *a zároveň* získá proklik, a ta je pro A a C příliš nízká, jak ukazuje tabulka. Zbývá
1 000 reklam s 380 prokliky.

| účastník | řádky | zobrazené | prokliky | míra prokliku, všechny řádky | průměrné prob | míra prokliku, zobrazené |
|---|---:|---:|---:|---:|---:|---:|
| A | 912 | 155 | 39 | 0,043 | 0,256 | 0,252 |
| B | 839 | 703 | 306 | 0,365 | 0,431 | 0,435 |
| C | 890 | 142 | 35 | 0,039 | 0,247 | 0,246 |

Zobrazené reklamy nejsou náhodný výběr, protože vyhrály díky `prob`. Výhra ale závisela jen na nabídce,
účastníkovi a obou faktorech. Model, který tyto proměnné používá, proto není výběrem zkreslený, pokud
má správný tvar. Praktickým problémem je přesnost: A i C mají méně než 40 prokliků.

### Které vstupy jsou užitečné?

Kandidáty jsou **účastník**, **feature_1**, **feature_2** a **denní doba**. Nepoužívám *nabídku*,
protože by si inzerent mohl zvýšit předpovězenou pravděpodobnost prokliku pouhým zvýšením nabídky, ani
`prob`, protože úkolem je vytvořit vlastní model.

**Test.** U každého vstupu zjišťuji, zda jeho přidání zlepší logistickou regresi více, než by zlepšila
náhoda. Test poměrem věrohodností je standardní volba pro porovnání modelu s jeho rozšířenou verzí. Čas
vstupuje jako křivka (hodina a hodina na druhou), protože i feature_2 jednou za den stoupne a klesne.

| přidaný vstup | k modelu s | p-hodnota |
|---|---|---:|
| feature_1 | feature_2 | 3,1·10⁻⁸ |
| feature_1 | účastník + feature_2 | 0,17 |
| účastník | feature_2 | 3,7·10⁻⁸ |
| účastník | feature_1 + feature_2 | 0,064 |
| feature_2 | účastník | 1·10⁻⁵ |
| feature_2 | účastník + čas | 0,97 |
| čas | účastník | 4,4·10⁻⁵ |
| čas | účastník + feature_2 | 0,76 |

- **feature_1 je užitečný, ale hlavně proto, že identifikuje inzerenta.** Zřetelně pomáhá, když
  účastník v modelu není. Jakmile je účastník známý, nepřidává nic významného. To odpovídá 2.1: 94 %
  jeho rozptylu je rozdíl mezi inzerenty.
- **feature_2 a čas nesou stejnou informaci.** Každý z nich zřetelně pomáhá a žádný nepřidává nic
  k druhému, protože feature_2 je téměř přesně hladkou křivkou času (čas vysvětluje 97,9 % jeho
  rozptylu). Samotné prokliky neřeknou, co je skutečná příčina. Dávám přednost feature_2: potřebuje
  jeden parametr místo dvou a popisuje situaci přímo, takže může fungovat i v den s jiným průběhem.

### Výběr modelu

Porovnávám modely od nejjednoduššího po složitější: konstantu (bez vstupů), jednotlivé vstupy, jejich
kombinace, tvar vzorce z 2.1 se sklonem feature_1 pro každého účastníka a boosted trees (gradientní
boosting stromů), které by mohly najít vzorce nedostupné logistické regresi.

**Metrika.** Cena se počítá z předpovězené pravděpodobnosti, takže predikce o 20 % vyšší změní cenu,
i když je pořadí reklam správné. Proto používám **log-loss**, který odměňuje přesné pravděpodobnosti.
AUC měří jen pořadí a uvádím ji pro informaci.

**Metoda.** 5násobná křížová validace, 5× opakovaná: model se vždy hodnotí na reklamách, které neviděl.
Poslední dva sloupce porovnávají modely s `prob` na *prohraných* reklamách, které nemají použitelnou
informaci o prokliku.

| model | log-loss | rozdíl od zvoleného | směrodatná chyba | AUC | průměrná chyba proti prob, prohrané reklamy | aukce s jiným výhercem |
|---|---:|---:|---:|---:|---:|---:|
| konstanta | 0,6641 | 0,0245 | 0,0069 | 0,500 | 0,125 | 453 |
| feature_1 | 0,6495 | 0,0099 | 0,0050 | 0,600 | 0,061 | 191 |
| účastník | 0,6481 | 0,0086 | 0,0043 | 0,582 | 0,041 | 26 |
| feature_2 | 0,6566 | 0,0171 | 0,0057 | 0,563 | 0,122 | 453 |
| feature_1 + feature_2 | 0,6415 | 0,0019 | 0,0027 | 0,623 | 0,049 | 191 |
| **účastník + feature_2** | **0,6396** | 0 | 0 | 0,622 | 0,007 | 29 |
| účastník + čas | 0,6402 | 0,0006 | 0,0007 | 0,620 | 0,010 | 26 |
| účastník + feature_2 + čas | 0,6411 | 0,0015 | 0,0008 | 0,617 | 0,011 | 25 |
| účastník + feature_1 + feature_2 | 0,6394 | −0,0001 | 0,0014 | 0,624 | 0,013 | 34 |
| účastník × feature_1 + feature_2 | 0,6408 | 0,0012 | 0,0021 | 0,623 | 0,017 | 61 |
| boosted trees | 0,6429 | 0,0033 | 0,0036 | 0,616 | 0,030 | 70 |
| prob (reference) | 0,6376 | −0,0020 | 0,0010 | 0,628 | – | – |

**Co prokliky říci mohou.** Modely, které znají inzerenta (přes účastníka nebo feature_1) *a zároveň*
denní kontext (feature_2 nebo čas), se blíží `prob`. To je přibližně nejlepší dosažitelný log-loss,
protože proklik je z velké části náhoda. Složitější modely nepřinášejí zřetelné zlepšení.

**Co říci nemohou.** Několik nejlepších modelů je příliš blízko u sebe, než aby šly odlišit. Přidání
feature_1 k mému modelu dává nepatrně nižší log-loss, ale rozdíl je jen zlomkem své směrodatné chyby.
Totéž platí o modelu feature_1 + feature_2 bez účastníka. Moje první pravidlo, „nejjednodušší model
v rámci jedné směrodatné chyby od nejlepšího“, dokonce vybralo právě ten. Problém pak ukázalo porovnání
s `prob` na prohraných reklamách: tento model by změnil výherce ve 191 z 1 000 aukcí, zvolený model jen
ve 29. Vyšší feature_1 u C považuje za lepší kvalitu, i když na reklamy C se nekliká častěji.

**Volím účastníka + feature_2.** Aukce porovnává inzerenty, takže model potřebuje pro každého z nich
spolehlivou úroveň. Přidání feature_1 predikce pro prohrané reklamy zhoršuje, ne zlepšuje. Totéž platí
pro tvar vzorce: při méně než 40 proklicích u A i u C nelze jejich sklony feature_1 dobře odhadnout.
S více daty by se podle mého očekávání feature_1 stal užitečným.

Ve skutečném systému by žádné `prob` k porovnání nebylo. Malý náhodný podíl reklam by se zobrazoval
mimo pořadí, aby vznikla data o proklicích i pro reklamy, které běžně prohrávají.

### Zvolený model

| | koeficient | 95% interval | p-hodnota (Wald) |
|---|---:|---:|---:|
| konstanta | −10,936 | −15,430 až −6,442 | < 0,001 |
| účastník B (proti A) | 0,848 | 0,452 až 1,243 | < 0,001 |
| účastník C (proti A) | −0,068 | −0,598 až 0,462 | 0,802 |
| feature_2 | 4,510 | 2,463 až 6,557 | < 0,001 |

![Zvolený model](figures/3_1_model.png)

*Vlevo: predikce proti skutečným proklikům zobrazených reklam. Vpravo: predikce proti prob pro všechny
reklamy včetně prohraných.*

**Model.** Pravděpodobnost prokliku roste s feature_2 a ve stejném kontextu má reklama B asi 2,3× vyšší
šanci (odds) na proklik než reklama A. C se od A neliší.

**Levý obrázek: jsou pravděpodobnosti správné?** Jednotlivou predikci ověřit nelze, protože reklama
proklik buď získá, nebo ne. Skupinu ověřit lze. Zobrazené reklamy řadím podle předpovězené
pravděpodobnosti (z křížové validace) a dělím do deseti skupin po 100. Je-li průměrná predikce ve
skupině 30 %, mělo by proklik získat asi 30 z jejích 100 reklam a bod leží na přerušované přímce. Šedé
úsečky ukazují, jak daleko se bod může posunout náhodou, i když je model správný. Jeden z deseti bodů
leží těsně mimo svou úsečku, což není neobvyklé, a body se od přímky neodchylují systematicky.

**Pravý obrázek:** každý bod je jedna reklama. Moje predikce zůstávají blízko `prob` i pro prohrané
reklamy, na kterých se model netrénoval.

### Jakou chybu lze očekávat v produkci?

Odpověď závisí na tom, zda bude produkce vypadat jako trénovací data, proto otázku dělím:

| | Otázka | Metoda |
|---|---|---|
| **A** | Jakou chybu čekat, pokud se produkce podobá trénovacím datům? | křížová validace |
| **B** | Co se může stát, pokud se nepodobá? | trénink na první části dne, predikce večera |
| **C** | Jak nejistá je jedna předpovězená pravděpodobnost? | bootstrap |

**Hlavní odpovědí je A.** Křížová validace je správný odhad, pokud jsou trénovací data dobře zvolená
a reprezentují provoz, se kterým se model setká.

#### A. Produkce se podobá trénovacím datům

**Očekávám log-loss asi 0,64** (0,640, směrodatná chyba 0,010; konstanta má 0,664). Téměř celý je dán
náhodností prokliků, kterou žádný model neodstraní: referenční `prob` dosahuje 0,638. Poměr
předpovězených a skutečných prokliků je 1,00. Vyjádřeno v pravděpodobnostech, moje predikce se od `prob`
liší v průměru asi o 0,01.

#### B. Produkce se od trénovacích dat liší

Tuto situaci napodobuji tak, že trénuji na prvních 80 % zobrazených reklam (do 19:37) a predikuji
posledních 20 %, tedy večer, kdy feature_2 klesá k hodnotám, které model viděl zřídka nebo vůbec.
Večer obsahuje 200 reklam s 53 prokliky; u 64 z nich je feature_2 nižší než kdekoli v tréninku.

| model | log-loss | předpovězené / skutečné prokliky |
|---|---:|---:|
| konstanta | 0,623 | 1,542 |
| feature_1 | 0,608 | 1,548 |
| účastník | 0,611 | 1,558 |
| feature_2 | 0,589 | 1,311 |
| feature_1 + feature_2 | 0,571 | 1,306 |
| **účastník + feature_2** | **0,572** | **1,306** |
| účastník + čas | 0,631 | 1,672 |
| účastník + feature_2 + čas | 0,631 | 1,670 |
| účastník + feature_1 + feature_2 | 0,569 | 1,303 |
| účastník × feature_1 + feature_2 | 0,569 | 1,301 |
| boosted trees | 0,549 | 1,044 |
| prob (reference) | 0,554 | 1,108 |

**Model pak předpovídá asi o 30 % prokliků více, než kolik nastane.** Část rozdílu je náhoda, protože
i samotné `prob` je na těchto 53 proklicích o 11 % vyšší. Výsledek ukazuje velikost rizika, není to
přesné číslo.

- **Čas je zde horší než feature_2.** Modely s časem předpovídají asi o 70 % prokliků více, protože se
  denní křivka musí prodloužit do hodin, na kterých nebyla odhadnuta.
- **Boosted trees dopadly v tomto jednom večeru nejlépe.** V části A lepší nebyly a 53 prokliků
  nepovažuji za důvod model měnit, na větších datech to ale stojí za sledování.
- **Test je mírně optimistický**, protože vstupy jsou zvoleny podle celého dne. Bez večera není vliv
  feature_2 ani statisticky významný (koeficient 2,36, 95% interval −0,86 až 5,58).

#### C. Nejistota jedné predikce

Kdyby přišli jiní návštěvníci, model by byl trochu jiný. Bootstrap to napodobuje:

1. z 1 000 zobrazených reklam náhodně vyberu 1 000 reklam *s vracením*, takže se některé opakují a jiné
   chybí (v jednom výběru je průměrně 632 různých reklam);
2. na tomto výběru odhadnu model a předpovím pravděpodobnost prokliku každé reklamy;
3. postup 1 000× zopakuji. Směrodatná odchylka 1 000 predikcí pro jednu reklamu je její nejistota.

Všech 1 000 odhadnutých modelů si ponechávám a znovu je používám pro očekávaný výnos v 3.2.2.

| účastník | medián predikce | typická směrodatná odchylka |
|---|---:|---:|
| A | 0,263 | 0,036 |
| B | 0,458 | 0,024 |
| C | 0,251 | 0,038 |

**Jedna predikce má nejistotu zhruba ±0,02 pro B a ±0,04 pro A a C** (jedna směrodatná odchylka). A a C
jsou méně jisté, protože mají méně prokliků.

**V produkci** by proto bylo vhodné trénovat na několika celých dnech, aby trénovací data pokryla
všechny podmínky, model pravidelně přetrénovávat a sledovat předpovězené a skutečné prokliky podle
inzerenta a hodiny. Noví inzerenti by potřebovali náhradní hodnotu, například průměrného inzerenta.

## 3.2 Testovací aukce

### 3.2.1 Předpovězené pravděpodobnosti prokliku

**Měřítko faktorů.** Průměrné hodnoty obou faktorů jsou v testovacím souboru asi desetkrát větší než
v trénovacím.

| účastník | trénovací: feature_1 | feature_2 | testovací: feature_1 | feature_2 |
|---|---:|---:|---:|---:|
| A | 1,0 | 2,18 | 10,15 | 20,42 |
| B | 2,0 | 2,18 | 20,09 | 20,42 |
| C | 1,5 | 2,18 | 14,97 | 20,43 |

| měřítko | nejmenší prob | největší prob | prokliky na vítězné reklamě |
|---|---:|---:|---:|
| původní | 1,000 | 1,000 | 13 z 28 |
| vyděleno 10 | 0,128 | 0,354 | 28 z 28 |

**Faktory v testovacích datech dělím 10.** Poměr je asi deset u každého účastníka i obou faktorů, což
vypadá jako změna jednotek. Existuje i silnější kontrola. Proklik může získat jen zobrazená reklama,
takže prokliky musí připadat na výherce aukcí. Když výherce určím podle vzorce z 2.1, platí to po
vydělení pro všech 28 prokliků, v původním měřítku jen pro 13. Kontrola předpokládá, že testovací data
vznikla podle stejného vzorce.

Testovací soubor sloupec `click` obsahuje. Používám ho jen pro tuto kontrolu a pro porovnání v 3.2.2, ne
k tréninku ani k výběru modelu. V praxi by prvním krokem byl dotaz na měřítko u vlastníka dat.

**Predikce.** `prob` v testovacím souboru chybí, ale vzorec z 2.1 ho umí dopočítat. Moje predikce tak
lze porovnat s tím, co by řekl původní model.

Náhodné testovací aukce, jedna pro každý počet účastníků (faktory už jsou vydělené 10):

| aukce | účastník | nabídka | feature_1 | feature_2 | predikce | prob podle vzorce |
|---:|---|---:|---:|---:|---:|---:|
| 2 | A | 17 | 1,214 | 2,004 | 0,130 | 0,149 |
| | B | 25 | 1,899 | 2,004 | 0,259 | 0,262 |
| | C | 15 | 1,598 | 2,004 | 0,123 | 0,139 |
| 16 | A | 13 | 1,058 | 2,020 | 0,139 | 0,153 |
| | C | 10 | 1,373 | 2,020 | 0,131 | 0,144 |
| 46 | A | 51 | 1,183 | 2,032 | 0,146 | 0,163 |

| účastník | počet | průměrná predikce | min | max | průměr podle vzorce |
|---|---:|---:|---:|---:|---:|
| A | 92 | 0,152 | 0,120 | 0,182 | 0,165 |
| B | 83 | 0,294 | 0,242 | 0,341 | 0,305 |
| C | 90 | 0,143 | 0,113 | 0,172 | 0,158 |

![Predikce na testovacích datech](figures/3_2_test.png)

*Predikce mého modelu proti prob vypočtenému podle vzorce, testovací reklamy.*

Moje predikce řadí reklamy téměř přesně jako vzorec (korelace 0,996), ale jsou mírně nízké, asi
o 0,013. Důvodem je čas testovacích aukcí, 00:00–02:09. Z těchto hodin nejsou žádná trénovací data
a feature_2 je nízký. Trénovací reklamy s podobně nízkými hodnotami pocházejí jen z časného rána
a pozdního večera, je jich 130 z 1 000. Malá chyba v odhadnutém vlivu feature_2 se pak projeví nejvíce.

### 3.2.2 Očekávaný celkový výnos

**Očekávaný celkový výnos ze 100 testovacích aukcí je 301,5** v jednotkách nabídek.

Aukce probíhají podle pravidel části 2 s mými predikcemi místo `prob`. Očekávaný výnos jedné aukce je
cena × předpovězená pravděpodobnost prokliku výherce. Výsledek je nejistý ze dvou důvodů: prokliky jsou
náhodné a model je jen odhadnutý. Kvůli druhému důvodu výpočet opakuji s 1 000 bootstrapovými modely
z 3.1.

| zdroj nejistoty | směrodatná odchylka |
|---|---:|
| náhodnost prokliků | 65,7 |
| model | 50,0 |
| dohromady | 82,6 |

| | výnos |
|---|---:|
| moje aukce, moje predikce (odpověď) | 301,5 |
| moje aukce, pravděpodobnost prokliku podle vzorce | 316,7 |
| aukce podle vzorce, očekávaný výnos | 326,7 |
| aukce podle vzorce, podle prokliků v testovacím souboru | 319,2 |

Můj model a vzorec určí stejného výherce v 99 ze 100 aukcí. Pět aukcí má jediného účastníka, a tedy
cenu 0.

Očekávaných prokliků je jen asi 26, takže skutečný výnos by mohl být kdekoli mezi přibližně 140 a 460
(přibližné 95% rozmezí 140 až 463). Náhodnost prokliků k tomuto rozmezí přispívá o něco více než
nejistota modelu.

Odhad je pravděpodobně mírně nízký, protože nízké jsou i predikce. Porovnání se vzorcem a se skutečnými
prokliky dávají 317–327, což je hluboko uvnitř rozmezí.

# Omezení a další kroky

- **Málo dat z jednoho dne.** O týdenních vzorcích ani sezónnosti nelze nic říci a závěry o A a C
  stojí na méně než 40 proklicích u každého z nich.
- **Pravděpodobně simulovaná data.** Naznačuje to přesný vzorec i rovnoměrné rozestupy aukcí. Díky tomu
  šlo provést kontroly, které by skutečná data neumožnila, například chybu na reklamách, které se nikdy
  nezobrazily.
- **Neměnné nabídky.** Porovnání pravidel aukce předpokládají, že by inzerenti nereagovali. Ve
  skutečnosti by reagovali, takže takovou změnu by měl potvrdit A/B test.

Se skutečným provozem by další kroky byly:

1. zobrazovat malý náhodný podíl reklam a získat tak nezkreslená data i pro reklamy, které běžně
   prohrávají;
2. trénovat na několika týdnech a nechat inzerenty sdílet informaci, aby malí a noví inzerenti dostali
   rozumné predikce;
3. sledovat měřítko vstupů a kalibraci predikcí, což by odhalilo jak desetinásobnou změnu jednotek, tak
   večerní chybu.
