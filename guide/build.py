"""Builds the guide: guide/guide.md becomes guide/how_tinychord_works.tex, .pdf and .html.

    python3 guide/build.py             from the repo root; needs pandoc, Tectonic and Google Chrome
    python3 guide/build.py --html      the HTML only
    python3 guide/build.py --browser   the PDF printed from the HTML by Chrome, for a machine without Tectonic

The PDF is LaTeX. guide.md is Markdown with its equations in LaTeX notation and a few conventions of its own.
as_latex() rewrites those conventions as LaTeX, pandoc turns the rest into an article, and Tectonic (brew
install tectonic) compiles it. The figures are the SVG files of figures/, printed to PDF by Chrome into
guide/figures/. The HTML is the same text for reading on a screen: pandoc writes the equations as MathML,
guide.css gives the page the look of a paper, and numbered() does the numbering.

The conventions of guide.md:
  # Title {#sec:name}            a section; ## for a subsection. After the line <!-- appendix -->, sections
                                 get letters.
  ::: {.figure #fig:name}        a figure: a picture, then a paragraph that starts "Caption:"
  ::: {.table #tab:name}         a table: a paragraph that starts "Caption:", then the table
  $$ ... $$ {#eq:name}           a numbered equation: "$$" alone on a line opens it, "$$ {#eq:name}" closes it
  @fig:name @tab:name @sec:name @eq:name   a reference: "Figure 3", "Table 2", "Section 4.1", "(5)"
  [4] or [1, 2]                  a citation of the numbered references at the end
  <!-- contents -->              the list of sections
A reference to a name that does not exist stops the build, and so does an en or em dash in what was built.
"""
import base64
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
NAME = "how_tinychord_works"
KINDS = {"fig": "Figure", "tab": "Table"}
MARKDOWN = "markdown+fenced_divs+bracketed_spans+pipe_tables+tex_math_dollars+raw_html+smart-auto_identifiers-implicit_figures"


# Stops the build with a message.
def stop(message):
    sys.exit("build.py: " + message)


def numbered(source):
    """The source with every section, figure, table and equation numbered and every reference filled in, for
    the HTML. Also returns the counts, and what each name is called ("Figure 3", "Section 4.1",
    "Appendix B")."""
    labels, counts, lines, contents = {}, {"fig": 0, "tab": 0, "eq": 0}, [], []
    section, sub, appendix, in_math, waiting = 0, 0, False, False, None
    for line in source.split("\n"):
        if line.strip() == "<!-- appendix -->":
            appendix, section = True, 0
            continue

        # a display equation: "$$" opens it, "$$" or "$$ {#eq:name}" closes it
        if line.strip() == "$$" and not in_math:
            in_math, math = True, []
            continue
        if in_math:
            closing = re.fullmatch(r"\$\$(?: \{#(eq:[\w-]+)\})?", line.strip())
            if not closing:
                math.append(line)
                continue
            in_math = False
            if closing.group(1):
                counts["eq"] += 1
                labels[closing.group(1)] = f"({counts['eq']})"
                lines += [f"::: {{.equation #{closing.group(1)}}}", "$$", *math, "$$", "", f"[({counts['eq']})]{{.eqno}}", ":::"]
            else:
                lines += ["::: {.equation}", "$$", *math, "$$", ":::"]
            continue

        heading = re.fullmatch(r"(#{1,2}) (.+?)(?: \{#(sec:[\w-]+)\})?", line)
        if heading and heading.group(2).endswith("{-}"):
            title = heading.group(2)[:-3].strip()
            contents.append(("", title, "sec:" + title.lower()))
            lines.append(f"{heading.group(1)} {title} {{#sec:{title.lower()} .unnumbered}}")
            continue
        if heading:
            if heading.group(1) == "#":
                section, sub = section + 1, 0
                number = chr(64 + section) if appendix else str(section)
            else:
                sub += 1
                number = f"{chr(64 + section) if appendix else section}.{sub}"
            name = heading.group(3) or f"sec:{number}"
            labels[name] = f"Appendix {number}" if appendix else f"Section {number}"
            if heading.group(1) == "#": contents.append((number, heading.group(2), name))
            lines.append(f"{heading.group(1)} [{number}]{{.secno}} {heading.group(2)} {{#{name}}}")
            continue

        opened = re.fullmatch(r"::: \{\.(figure|table)([^}]*) #((fig|tab):[\w-]+)\}", line)
        if opened:
            kind = opened.group(4)
            counts[kind] += 1
            labels[opened.group(3)] = f"{KINDS[kind]} {counts[kind]}"
            waiting = f"{KINDS[kind]} {counts[kind]}"
        if waiting and line.startswith("Caption:"):
            line, waiting = f"[{waiting}.]{{.capno}}" + line[len("Caption:"):], None
        lines.append(line)

    def filled(match):
        name = match.group(0)[1:]
        if name not in labels: stop(f"{match.group(0)} is referred to and does not exist")
        return f"[{labels[name]}](#{name})"

    listed = ["::: {.contents}"] + [line for number, title, name in contents for line in (f"[{number}]{{.n}} [{title}](#{name})", "")] + [":::"]
    text = "\n".join(lines).replace("<!-- contents -->", "\n".join(listed))
    return re.sub(r"@(?:fig|tab|sec|eq):[\w-]+", filled, text), counts, labels


def title_page(source):
    """The title, subtitle, byline, date, abstract and note of the guide, and the source without them."""
    said = {key: re.search(rf'<p class="{key}">(.*?)</p>', source).group(1) for key in ("title", "subtitle", "byline", "date")}
    said["abstract"] = re.search(r'(?s)<div class="abstract">\n<p class="head">Abstract</p>\n\n(.*?)\n</div>', source).group(1).strip()
    said["note"] = re.search(r'(?s)<div class="note">\n(.*?)\n</div>', source).group(1).strip()
    return said, re.sub(r'(?s)<div class="(?:titleblock|abstract|note)">.*?</div>\n', "", source)


def with_pictures_inside(html):
    """The page with every SVG figure written into it, so that the one file can be opened anywhere."""
    def inside(match):
        picture = (HERE / match.group(1)).resolve()
        return 'src="data:image/svg+xml;base64,' + base64.b64encode(picture.read_bytes()).decode() + '"'
    return re.sub(r'src="([^"]+\.svg)"', inside, html)


def write_html(source):
    """Writes the guide as one HTML page, numbered here and set by guide.css."""
    text, counts, _ = numbered(source)
    made = subprocess.run(["pandoc", "-f", MARKDOWN, "-t", "html5", "--mathml", "--wrap=none", "--columns=100"], input=text, capture_output=True, text=True)
    if made.returncode or made.stderr.strip(): stop("pandoc said:\n" + made.stderr)
    body = with_pictures_inside(made.stdout)
    # a table row that is only a bold label becomes a heading across the table
    body = re.sub(r"<tr[^>]*>\s*<td[^>]*><strong>([^<]+)</strong></td>\s*<td[^>]*></td>\s*</tr>", r'<tr><td class="group" colspan="2">\1</td></tr>', body)
    # a short cell (a number, a pair of scores, yes or no) stays on one line
    body = re.sub(r"<td([^>]*)>((?:(?!</td>).){1,14})</td>", lambda m: m.group(0) if "<" in m.group(2) else f'<td{m.group(1)} class="short">{m.group(2)}</td>', body)
    # outside tables, a path in code may break after a slash, as a URL does in a paper
    pieces = re.split(r"(<table.*?</table>)", body, flags=re.S)
    body = "".join(piece if piece.startswith("<table") else re.sub(r"<code>([^<]*)</code>", lambda m: "<code>" + re.sub(r"(?<=\w)/(?=\w)", "/<wbr>", m.group(1)) + "</code>", piece) for piece in pieces)
    if re.search("[\u2013\u2014]", body): stop("the page has an en or em dash; the source has two hyphens outside a code span")
    title = re.search(r'<p class="title">(.*?)</p>', source).group(1)
    page = (f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>{title}</title>\n<style>\n'
            + (HERE / "guide.css").read_text(encoding="utf-8") + "</style>\n</head>\n<body>\n" + body + "</body>\n</html>\n")
    (HERE / f"{NAME}.html").write_text(page, encoding="utf-8")
    print(f"guide/{NAME}.html: {counts['fig']} figures, {counts['tab']} tables, {counts['eq']} numbered equations")


def figure_pdf(name):
    """Prints figures/NAME.svg to guide/figures/NAME.pdf with Chrome, on a page of the figure's own size,
    unless that was done since the SVG last changed. The PDF keeps the figure as shapes and text, in the
    typeface it was drawn in."""
    svg, pdf = HERE.parent / "figures" / f"{name}.svg", HERE / "figures" / f"{name}.pdf"
    if not svg.exists(): stop(f"figures/{name}.svg does not exist")
    if pdf.exists() and pdf.stat().st_mtime >= svg.stat().st_mtime: return
    width, height = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg.read_text(encoding="utf-8")).groups()
    pdf.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        page = Path(folder) / "figure.html"
        page.write_text(f"<!doctype html><style>@page {{ size: {width}px {height}px; margin: 0 }} html, body {{ margin: 0; height: {height}px; overflow: hidden }} "
                        f"img {{ display: block; width: {width}px; height: {height}px }}</style><img src=\"{svg.as_uri()}\">", encoding="utf-8")
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", page.as_uri()], capture_output=True)
    if not pdf.exists(): stop(f"Chrome did not print figures/{name}.svg")


def tex_of(pieces):
    """Each piece of Markdown as LaTeX, in one run of pandoc."""
    made = subprocess.run(["pandoc", "-f", MARKDOWN + "+raw_tex", "-t", "latex", "--wrap=none"], input="\n\nPIECESEPARATOR\n\n".join(pieces), capture_output=True, text=True)
    if made.returncode or made.stderr.strip(): stop("pandoc said:\n" + made.stderr)
    return [piece.strip() for piece in made.stdout.split("PIECESEPARATOR")]


def as_latex(source, labels):
    """The guide as Markdown that pandoc turns into LaTeX: the same text with its own conventions written as
    LaTeX. Returns it with the pieces to put back afterwards (captions and references, each already LaTeX),
    keyed by the word that stands for them in the text, the names of the figures it uses, and the labels of
    the tables that float."""
    text = source.replace("<!-- contents -->\n", "").replace("<!-- appendix -->", "\\appendix")

    def reference(match):
        name = match.group(0)[1:]
        if name not in labels: stop(f"{match.group(0)} is referred to and does not exist")
        if name.startswith("eq:"): return f"\\eqref{{{name}}}"
        return f"{labels[name].split()[0]}\u00a0\\ref{{{name}}}"  # Figure, Table, Section or Appendix, tied to its number

    text = re.sub(r"@(?:fig|tab|sec|eq):[\w-]+", reference, text)
    text = re.sub(r"\[(\d+(?:, \d+)*)\]", lambda m: "\\cite{" + ",".join("ref" + n for n in m.group(1).split(", ")) + "}", text)
    text = text.replace("\u266f", "\\ensuremath{\\sharp}")  # the text face has no sharp sign
    text = text.replace("\u266d", "\\ensuremath{\\flat}")  # nor a flat sign
    text = re.sub(r"(?ms)^\$\$\n(.*?)\n\$\$ \{#(eq:[\w-]+)\}$", lambda m: f"\\begin{{equation}}\\label{{{m.group(2)}}}\n{m.group(1)}\n\\end{{equation}}", text)

    waiting, names = [], []

    def later(markdown):
        waiting.append(markdown)
        return f"PIECE{len(waiting) - 1}HERE"

    def figure(match):
        classes, label, name, caption = match.groups()
        names.append(name)
        width = "0.8\\linewidth" if "narrow" in classes else "\\linewidth"
        return (f"\\begin{{figure}}[htb]\n\\centering\n\\includegraphics[width={width}]{{figures/{name}.pdf}}\n"
                f"\\caption{{{later(caption)}}}\\label{{{label}}}\n\\end{{figure}}")

    text = re.sub(r"(?ms)^::: \{\.figure([^}]*?) #(fig:[\w-]+)\}\n!\[\]\(\.\./figures/(\w+)\.svg\)\n\nCaption: (.*?)\n:::$", figure, text)
    floating = []

    def table(match):
        classes, label, caption, rows = match.groups()
        # a long table runs over pages where it stands, and asks for room to start with more than one row.
        # A short one floats, as a figure does (floated() below).
        if "long" in classes: return f"\\needspace{{8\\baselineskip}}\n\n{rows}\n\n: {caption} \\label{{{label}}}"
        floating.append(label)
        return f"{rows}\n\n: {caption} \\label{{{label}}}"

    text = re.sub(r"(?ms)^::: \{\.table([^}]*?) #(tab:[\w-]+)\}\nCaption: (.*?)\n\n(\|.*?)\n:::$", table, text)
    text = re.sub(r"(?ms)^::: \{\.display\}\n`(.*?)`\n:::$", lambda m: "\\begin{center}\n\\small\\texttt{" + m.group(1).replace("_", "\\_") + "}\n\\end{center}\n\\noindent", text)
    text = re.sub(r"(?ms)^::: \{\.labels\}\n(.*)\n:::\s*\Z", r"\1\n", text)
    text = re.sub(r"(?m)^\*\*([^*\n]+)\*\*$", r"\\noindent\\textbf{\1}", text)  # a line that is only a bold label starts at the margin

    listed = re.search(r'(?ms)^# References \{-\}\n\n<div class="refs">\n\n(.*?)\n\n</div>', text)
    entries = re.findall(r"(?m)^\d+\. (.*)$", listed.group(1))
    widest = "9" * len(str(len(entries)))
    bibliography = (f"\\begin{{thebibliography}}{{{widest}}}\n\\addcontentsline{{toc}}{{section}}{{References}}\n"
                    + "\n".join(f"\\bibitem{{ref{k + 1}}} {later(entry)}" for k, entry in enumerate(entries)) + "\n\\end{thebibliography}")
    text = text[:listed.start()] + bibliography + text[listed.end():]
    if ":::" in text: stop("a block of guide.md was not turned into LaTeX: " + text[text.index(":::") - 60:text.index(":::") + 60])
    return text, dict(zip((f"PIECE{k}HERE" for k in range(len(waiting))), tex_of(waiting))), names, floating


def write_tex(source):
    """Writes the guide as a LaTeX article, with its figures as PDFs beside it."""
    said, body = title_page(source)
    _, counts, labels = numbered(source)
    text, pieces, names, floating = as_latex(body, labels)
    for name in names: figure_pdf(name)
    # the preamble: captions small with a bold label, tables small, floats allowed to fill most of
    # a page, and the contents list set close, one plain line a section
    head = ["\\usepackage{graphicx}", "\\usepackage{etoolbox}", "\\usepackage{needspace}", "\\usepackage[font=small,labelfont=bf,labelsep=period,tableposition=top]{caption}", "\\setlength{\\emergencystretch}{2em}",
            "\\AtBeginEnvironment{longtable}{\\small}",
            "\\renewcommand{\\topfraction}{0.9}\\renewcommand{\\bottomfraction}{0.8}\\renewcommand{\\textfraction}{0.1}\\renewcommand{\\floatpagefraction}{0.8}",
            "\\makeatletter\\renewcommand*\\l@section{\\@dottedtocline{1}{0em}{1.8em}}\\makeatother"]
    made = subprocess.run(["pandoc", "-f", MARKDOWN + "+raw_tex", "-t", "latex", "-s", "--number-sections", "--toc", "--toc-depth=1", "--wrap=none",
                           "-V", "documentclass=article", "-V", "fontsize=11pt", "-V", "geometry:margin=1.2in", "-V", "indent=true", "-V", "colorlinks=true",
                           "-V", "linkcolor=blue!45!black", "-V", "citecolor=blue!45!black", "-V", "urlcolor=blue!45!black", "-V", "toccolor=black",
                           "-V", f"title={said['title']}", "-V", f"subtitle={said['subtitle']}", "-V", f"author={said['byline']}", "-V", f"date={said['date']}",
                           "-V", f"thanks={said['note']}", "-V", f"abstract={said['abstract']}", *(part for line in head for part in ("-V", f"header-includes={line}"))],
                          input=text, capture_output=True, text=True)
    if made.returncode or made.stderr.strip(): stop("pandoc said:\n" + made.stderr)
    tex = made.stdout
    for word, piece in pieces.items():
        if tex.count(word) != 1: stop(f"{word} is in the LaTeX {tex.count(word)} times")
        tex = tex.replace(word, piece)
    # pandoc writes every table as a longtable, which stands where it is and breaks over pages. A short table
    # becomes a floating table instead, so that it stays whole and the text fills the page around it.
    def floated(match):
        columns, caption, heading, rows = match.groups()
        if not any(f"\\label{{{label}}}" in caption for label in floating): return match.group(0)
        return (f"\\begin{{table}}[htb]\n\\caption{{{caption}}}\n\\centering\\small\n\\begin{{tabular}}{{{columns}}}\n\\toprule\n{heading}\\midrule\n"
                f"{rows}\\bottomrule\n\\end{{tabular}}\n\\end{{table}}")

    tex = re.sub(r"(?s)\\begin\{longtable\}\[\]\{(.*?)\}\n\\caption\{(.*?)\}\\tabularnewline\n\\toprule\\noalign\{\}\n(.*?)\\midrule\\noalign\{\}\n\\endfirsthead\n"
                 r".*?\\endlastfoot\n(.*?)\\end\{longtable\}", floated, tex)
    # an equation belongs to the paragraph around it: no paragraph break before or after
    tex = re.sub(r"\n\n(\\begin\{equation\})", r"\n\1", tex)
    tex = re.sub(r"(\\end\{equation\})\n\n", r"\1\n", tex)
    tex = re.sub(r"(\\noindent)\n\n", r"\1 ", tex)
    # a table row that is only a bold label becomes a heading across the table
    tex = re.sub(r"(?m)^\\textbf\{([^{}]+)\} & \\\\$", r"\\addlinespace\n\\multicolumn{2}{@{}l}{\\textbf{\1}} \\\\", tex)
    # a path in typewriter type may break after a slash, as a URL does in a paper
    # and a long name after an underscore
    def breakable(match):
        name = re.sub(r"(?<=\w)/(?=\w)", lambda _: "/\\allowbreak{}", match.group(1)).replace("\\ ", "~")  # and a command is not cut at a space
        if len(match.group(1).replace("\\", "")) >= 14: name = re.sub(r"\\_(?=\w)", lambda _: "\\_\\allowbreak{}", name)
        return "\\texttt{" + name + "}"
    tex = re.sub(r"\\texttt\{([^{}]*)\}", breakable, tex)
    if re.search("[\u2013\u2014]", tex) or re.search(r"(?<![-\\/])--(?!\\/)", re.sub(r"\\texttt\{[^{}]*\}", "", tex)): stop("the LaTeX has an en or em dash")
    (HERE / f"{NAME}.tex").write_text(tex, encoding="utf-8")
    print(f"guide/{NAME}.tex: {counts['fig']} figures, {counts['tab']} tables, {counts['eq']} numbered equations, {len(names)} figure files in guide/figures/")


if __name__ == "__main__":
    source = (HERE / "guide.md").read_text(encoding="utf-8")
    write_html(source)
    if "--html" in sys.argv: sys.exit()
    pdf = HERE / f"{NAME}.pdf"
    if "--browser" in sys.argv:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--generate-pdf-document-outline", f"--print-to-pdf={pdf}", (HERE / f"{NAME}.html").as_uri()], capture_output=True)
        print(f"guide/{NAME}.pdf, printed by Chrome: {pdf.stat().st_size / 1e6:.2f} MB")
        sys.exit()
    write_tex(source)
    compiled = subprocess.run(["tectonic", f"{NAME}.tex"], cwd=HERE, capture_output=True, text=True)
    # Chrome tags the figures it prints, and the PDF writer says so for each: nothing is lost by it
    notes = sorted(set(line for line in (compiled.stdout + compiled.stderr).split("\n") if (line.startswith(("warning", "error")) or "verfull" in line or "ndefined" in line)
                       and "tagged" not in line and "warnings were issued" not in line))
    if compiled.returncode: stop("Tectonic stopped:\n" + compiled.stdout[-3000:] + compiled.stderr[-3000:])
    print(f"guide/{NAME}.pdf, compiled by Tectonic: {pdf.stat().st_size / 1e6:.2f} MB" + (f"; {len(notes)} notes:" if notes else "; no warnings"))
    for note in notes: print("  " + note)
