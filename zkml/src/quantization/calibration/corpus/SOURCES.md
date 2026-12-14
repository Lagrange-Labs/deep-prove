# Calibration corpus sources

The quantization of LLMs is calibrated on passages sampled from these excerpts (see
`zkml/src/quantization/calibration.rs`). They are embedded in the binary, so changing any of
them changes every quantized model: parameters generated before the change are rejected by the
version check of `SetupId`.

All excerpts are in the public domain: the literary works are taken from Project Gutenberg,
whose authors all died more than 70 years ago, and the code is from SQLite, whose authors
dedicated it to the public domain. The Project Gutenberg texts were cut from the body of each
ebook only: the Project Gutenberg headers, license, trademarks and production credits are not
included, and Gutenberg's hard line wraps and `_italic_` markup were undone in prose. Verse,
problem lists and code keep their line breaks.

## Literature (Project Gutenberg)

| File | Work | Author | Language | Ebook |
|------|------|--------|----------|-------|
| `en-austen-pride-and-prejudice.txt` | Pride and Prejudice | Jane Austen (1775–1817) | English | [#1342](https://www.gutenberg.org/ebooks/1342) |
| `en-carroll-alice.txt` | Alice's Adventures in Wonderland | Lewis Carroll (1832–1898) | English | [#11](https://www.gutenberg.org/ebooks/11) |
| `en-doyle-sherlock-holmes.txt` | The Adventures of Sherlock Holmes | Arthur Conan Doyle (1859–1930) | English | [#1661](https://www.gutenberg.org/ebooks/1661) |
| `fr-verne-tour-du-monde.txt` | Le tour du monde en quatre-vingts jours | Jules Verne (1828–1905) | French | [#800](https://www.gutenberg.org/ebooks/800) |
| `fr-hugo-dernier-jour.txt` | Le Dernier Jour d'un Condamné | Victor Hugo (1802–1885) | French | [#6838](https://www.gutenberg.org/ebooks/6838) |
| `de-kafka-verwandlung.txt` | Die Verwandlung | Franz Kafka (1883–1924) | German | [#22367](https://www.gutenberg.org/ebooks/22367) |
| `de-goethe-faust.txt` | Faust: Der Tragödie erster Teil | Johann Wolfgang von Goethe (1749–1832) | German | [#2229](https://www.gutenberg.org/ebooks/2229) |
| `es-cervantes-quijote.txt` | Don Quijote | Miguel de Cervantes Saavedra (1547–1616) | Spanish | [#2000](https://www.gutenberg.org/ebooks/2000) |
| `es-galdos-trafalgar.txt` | Trafalgar | Benito Pérez Galdós (1843–1920) | Spanish | [#16961](https://www.gutenberg.org/ebooks/16961) |
| `ru-apostol-moskoviya.txt` | Московия в представлении иностранцев XVI-XVII в. | P. N. Apostol (1872–1942) | Russian | [#30774](https://www.gutenberg.org/ebooks/30774) |
| `ru-rachinskii-zadachi.txt` | 1001 задача для умственного счета | S. A. Rachinskii (1836–1902) | Russian | [#16527](https://www.gutenberg.org/ebooks/16527) |
| `ru-pushkin-krasavitse.txt` | Красавице, которая нюхала табак | A. S. Pushkin (1799–1837) | Russian | [#5316](https://www.gutenberg.org/ebooks/5316) |

The Russian texts keep the spelling of their editions (pre-1918 orthography for #30774).

## Code (SQLite, public domain)

Verbatim excerpts, including their public-domain blessings, from the SQLite source tree
(`https://sqlite.org/src`, mirrored at `https://github.com/sqlite/sqlite`):

| File | Source |
|------|--------|
| `code-sqlite-random-c.txt` | `src/random.c` (whole file) |
| `code-sqlite-util-c.txt` | `src/util.c`, first 260 lines |
| `code-sqlite-printf-c.txt` | `src/printf.c`, first 220 lines |
| `code-sqlite-select1-test.txt` | `test/select1.test` (Tcl), first 200 lines |
| `code-sqlite-where-test.txt` | `test/where.test` (Tcl), first 200 lines |
