#!/usr/bin/env python3
"""Build LaTeX versions of Paper A and Paper B from docs/PAPER_A.typ and docs/PAPER_B.typ.

The Typst files stay the single source of the text. This script converts the body with pandoc,
puts it into a hand-written article template (title, abstract, booktabs tables, numeric references)
and compiles with tectonic. Run from docs/latex:  python3 build_papers.py [A] [B]
"""
import re, subprocess, sys, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent

PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[top=1.9cm,bottom=1.9cm,left=2.0cm,right=2.0cm]{geometry}
\usepackage{iftex}
\usepackage{amsmath,amssymb}
\usepackage{fontspec}
\setmainfont{texgyrepagella}[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]
\setsansfont{texgyreheros}[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]
\usepackage{unicode-math}
\setmathfont{texgyrepagella-math.otf}
\usepackage{microtype}
\usepackage{booktabs,array,longtable,ltcaption}
\usepackage{graphicx}
\usepackage{float}
\usepackage{placeins}
\usepackage[font=small,labelfont=bf,labelsep=period,justification=justified,singlelinecheck=false,skip=5pt]{caption}
\usepackage{enumitem}
\setlist{nosep,leftmargin=1.4em}
\usepackage{etoolbox}
\usepackage{xfp}\newcommand{\real}[1]{#1}
\usepackage{xurl}
\usepackage[numbers,sort&compress]{natbib}
\usepackage[colorlinks=true,linkcolor=black,citecolor=black,urlcolor=black]{hyperref}
\usepackage{xurl}
\def\UrlBreaks{\do\/\do\-\do\.\do\_\do0\do1\do2\do3\do4\do5\do6\do7\do8\do9}
\usepackage{bookmark}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3.5pt plus 1pt minus 1pt}
\setlength{\emergencystretch}{3em}
\renewcommand{\arraystretch}{1.12}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\setcounter{secnumdepth}{3}
\usepackage{titlesec}
\titleformat{\section}{\large\bfseries}{\thesection}{0.6em}{}
\titleformat{\subsection}{\normalsize\bfseries}{\thesubsection}{0.6em}{}
\titlespacing*{\section}{0pt}{1.4ex plus .5ex}{0.8ex}
\titlespacing*{\subsection}{0pt}{1.2ex plus .4ex}{0.6ex}
\makeatletter
\patchcmd\longtable{\par}{\if@noskipsec\mbox{}\fi\par}{}{}
\makeatother
\def\fps@figure{tbp}
\renewcommand{\topfraction}{0.9}\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.08}\renewcommand{\floatpagefraction}{0.75}
\newcommand{\pandocbounded}[1]{#1}
\hypersetup{pdftitle={%(plaintitle)s},pdfauthor={Houssem Eddine}}
\begin{document}
\suppressfloats[t]%% no float above the title
\begin{center}
{\LARGE\bfseries %(title)s\par}
\vspace{6pt}
{\large Houssem Eddine\par}
\vspace{3pt}
{\small Independent researcher\par}
\vspace{6pt}
{\small %(subtitle)s\par}
\end{center}
\vspace{2pt}
\begin{center}\begin{minipage}{0.92\linewidth}\small
\textbf{Abstract.} %(abstract)s
\end{minipage}\end{center}
\vspace{4pt}
"""


def pandoc(text, extra=()):
    r = subprocess.run(["pandoc", "-f", "typst", "-t", "latex", "--natbib", *extra],
                       input=text, capture_output=True, text=True)
    if r.returncode:
        sys.exit("pandoc failed: " + r.stderr[:2000])
    return r.stdout


def protect_refs(s):
    return re.sub(r"@((?:fig|tab):[A-Za-z0-9_]+)",
                  lambda m: "XREFX" + m.group(1).replace(":", "COLON") + "XEND", s)


def restore_refs(t):
    t = re.sub(r"XREFX((?:fig|tab))COLON([A-Za-z0-9_]+)XEND",
               lambda m: "%s~\\ref{%s:%s}" % ("Figure" if m.group(1) == "fig" else "Table", m.group(1), m.group(2)), t)
    return t


def inline(typ):
    """Typst inline markup to LaTeX (no paragraph wrapper)."""
    return pandoc(protect_refs(typ.replace("\\ ", " TITLEBREAKX "))).strip().replace("TITLEBREAKX", "\\\\")


def table_widths(rows, ncol):
    lens = [1] * ncol
    for r in rows:
        for i, c in enumerate(r[:ncol]):
            plain = re.sub(r"\\[a-zA-Z]+\{?|[{}$]", "", c)
            lens[i] = max(lens[i], min(len(plain.strip()), 34))
    w = [max(l, 7) ** 0.85 for l in lens]
    s = sum(w)
    return [x / s for x in w]


def fix_longtables(t):
    def _flat(m):  # pandoc writes relative-width column specs on several lines; reduce them to l/r/c letters
        al = "".join({"raggedright": "l", "raggedleft": "r", "centering": "c"}[a] for a in re.findall(r"\\(raggedright|raggedleft|centering)", m.group(1)))
        return "\\begin{longtable}[]{@{}%s@{}}" % al
    t = re.sub(r"\\begin\{longtable\}\[\]\{@\{\}\n(.*?)@\{\}\}", _flat, t, flags=re.S)
    out, pos = [], 0
    for m in re.finditer(r"\\begin\{longtable\}\[\]\{@\{\}([^\n]*?)@\{\}\}\n(.*?)\\end\{longtable\}", t, flags=re.S):
        out.append(t[pos:m.start()])
        spec, body = m.group(1), m.group(2)
        # caption
        cap = re.search(r"\\caption\{(.*)\}\\label\{([^}]*)\}\\tabularnewline", body, flags=re.S)
        if not cap:
            cap = re.search(r"\\caption\{(.*?)\}\\tabularnewline", body, flags=re.S)
        caption = cap.group(1) if cap else ""
        label = cap.group(2) if cap and cap.lastindex and cap.lastindex >= 2 else ""
        # label may follow as separate \label
        lab = re.search(r"\\label\{(tab:[^}]*)\}", body)
        label = lab.group(1) if lab else label
        rest = body[cap.end():] if cap else body
        rest = re.sub(r"\\endfirsthead.*?\\endhead", "", rest, flags=re.S)
        rest = re.sub(r"\\endlastfoot|\\endfoot", "", rest)
        rest = re.sub(r"\\noalign\{\}", "", rest)
        rest = re.sub(r"\\label\{[^}]*\}", "", rest)
        cols = len(re.findall(r"[lrcp]", re.sub(r"@\{\}|\|", "", spec))) or 1
        al = re.sub(r"[^lrc]", "", re.sub(r"@\{\}|\|", "", spec))
        rows = []
        for line in re.split(r"\\\\|\\tabularnewline", rest):
            line = re.sub(r"\\(toprule|midrule|bottomrule)", "", line).strip()
            if not line:
                continue
            rows.append([c.strip() for c in line.split("&")])
        rows = [[c.replace("~", " ") for c in r] for r in rows]
        hdr = rows[0] if rows else []
        def plain(c):
            return re.sub(r"\\[a-zA-Z]+\{?|[{}$\\]", "", c).strip()
        body_rows = rows[1:] or rows
        # font size by column count; char width estimate in pt
        if cols <= 5:
            size, cw = "\\footnotesize", 4.3
        elif cols <= 7:
            size, cw = "\\footnotesize\\setlength{\\tabcolsep}{3pt}", 4.1
        elif cols <= 9:
            size, cw = "\\scriptsize\\setlength{\\tabcolsep}{2.5pt}", 3.6
        else:
            size, cw = "\\scriptsize\\setlength{\\tabcolsep}{1.6pt}", 3.5
        pad = 2 * (6 if cols <= 5 else (3 if cols <= 7 else (2.5 if cols <= 9 else 1.6)))
        avail = 455.0 if cols < 10 else 435.0
        need, natural = [], []
        for i in range(cols):
            cl = [len(plain(r[i])) for r in body_rows if i < len(r)] or [1]
            hl = len(plain(hdr[i])) if i < len(hdr) else 1
            nat = max(cl)
            natural.append(nat)
            need.append(max(nat, min(hl, 14)) * cw + pad)
        tot = sum(need)
        if tot > avail:  # shrink the widest columns first, they wrap
            fixed = [i for i in range(cols) if need[i] <= 14 * cw + pad]
            for _ in range(5):
                fx = sum(need[i] for i in fixed)
                var = [i for i in range(cols) if i not in fixed]
                if not var: break
                sc = max(0.05, (avail - fx) / sum(need[i] for i in var))
                if sc >= 1: break
                for i in var:
                    need[i] = max(need[i] * sc, 14 * cw + pad) if sc < 1 else need[i]
                    if need[i] <= 14 * cw + pad + 0.01: fixed.append(i)
                fixed = list(set(fixed))
        else:  # spread spare room over the text-like (widest) columns
            spare = avail - tot
            wide = [i for i in range(cols) if natural[i] > 18] or list(range(cols))
            for i in wide:
                need[i] += spare / len(wide)
        colspec = "".join(">{%s\\arraybackslash}p{%.1fpt}" % ("\\raggedright" if (al[i:i+1] != "r" or i == 0) else "\\raggedleft", need[i] - pad) for i in range(cols))
        grouped = sum(1 for r in body_rows if not plain(r[0])) >= 2 and sum(1 for r in body_rows if plain(r[0])) >= 2
        tab = ["\\begin{table}[tbp]\n\\centering" + size + "\n\\caption{%s}%s\n" % (caption, ("\\label{%s}" % label) if label else ""),
               "\\begin{tabular}{%s}\n\\toprule\n" % colspec]
        for k, r in enumerate(rows):
            if grouped and k > 1 and plain(r[0]):
                tab.append("\\addlinespace[3pt]\\cmidrule(lr){1-%d}\n" % cols)
            tab.append(" & ".join(r + [""] * (cols - len(r))) + " \\\\\n")
            if k == 0:
                tab.append("\\midrule\n")
        tab.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
        out.append("".join(tab))
        pos = m.end()
    out.append(t[pos:])
    return "".join(out)


def build(name):
    typ = (DOCS / f"PAPER_{name}.typ").read_text()
    # title, subtitle, abstract
    tm = re.search(r"text\(size: 17pt, weight: \"bold\"\)\[(.*?)\]\n", typ)
    sm = re.search(r"text\(size: 10pt\)\[(.*?)\]\n", typ[:typ.index("\n= Introduction")])
    am = re.search(r"\*Abstract\.\*\s*(.*?)\n\]", typ, flags=re.S)
    body = typ[typ.index("\n= Introduction"):]
    body = re.sub(r"paper_fig/([a-z0-9_]+)\.svg", r"paper_fig/\1.pdf", body)
    body = re.sub(r",?\s*table\.hline\([^)]*\)", "", body)  # typst-only bottom rule; LaTeX uses booktabs
    body = protect_refs(body)
    tex = pandoc(body)
    tex = restore_refs(tex)
    tex = tex.replace("φ", "$\\varphi$") if False else tex
    tex = fix_longtables(tex)
    tex = re.sub(r"(\\end\{(?:figure|table)\})\s*\\protect\\phantomsection\\label\{([^}]+)\}\{\}", r"\\label{\2}\n\1", tex)
    tex = re.sub(r"\\begin\{figure\}(\[[^\]]*\])?", r"\\begin{figure}[tbp]", tex)
    def _mini(m):
        b = m.group(0)
        b = re.sub(r"\\begin\{table\}(\[[^\]]*\])?", "", b)
        b = b.replace("\\end{table}", "")
        b = re.sub(r"\\end(?:first)?head|\\end(?:last)?foot", "", b)
        b = re.sub(r"\\caption\{\}\s*", "", b)
        b = re.sub(r"\\(?:begin|end)\{minipage\}(\[t\]\{[^}]*\})?", "", b)
        return "\\begin{center}" + b + "\\end{center}"
    tex = re.sub(r"\\begin\{minipage\}\[t\].*?\\end\{minipage\}(\s*\\hfill)?", _mini, tex, flags=re.S)
    tex = tex.replace("\\pandocbounded{\\includegraphics", "{\\includegraphics")
    tex = re.sub(r"\\bibliography\{[^}]*\}", "", tex)
    title = inline(tm.group(1))
    plain = re.sub(r"\\\\|[\\{}$]", " ", title)
    head = PREAMBLE % dict(title=title, plaintitle=re.sub(r"\s+", " ", plain).strip(),
                           subtitle=inline(sm.group(1)) if sm else "", abstract=inline(am.group(1)))
    bib = "\n\\bibliographystyle{unsrtnat}\n\\bibliography{refs_short}\n"
    tex = re.sub(r"\\section\{References\}(\\label\{[^}]*\})?\s*", "", tex)
    tex = re.sub(r"\\begin\{center\}\\rule\{0\.5\\linewidth\}\{0\.5pt\}\\end\{center\}\s*", "", tex)
    tex = re.sub(r"\\hypertarget\{[^}]*\}\{%\s*\\section\{References\}\\label\{[^}]*\}\}\s*", "", tex)
    if "\\section{Appendix}" in tex:
        k = tex.index("\\section{Appendix}")
        tex = tex[:k] + "\\FloatBarrier\n" + bib + "\\clearpage\n\\appendix\n" + tex[k:].replace("\\section{Appendix}", "\\section{Additional material}\\suppressfloats[t]", 1)
        tail = "\n\\end{document}\n"
    else:
        tail = bib + "\\end{document}\n"
    out = HERE / f"paper_{name}S.tex"
    out.write_text(head + tex + tail)
    return out


def main():
    names = [a for a in sys.argv[1:] if a in ("A", "B")] or ["A", "B"]
    (HERE / "paper_fig").mkdir(exist_ok=True)
    shutil.copy(DOCS / "refs_short.bib", HERE / "refs_short.bib")
    native = {f.stem for f in (DOCS / "paper_fig" / "pdf").glob("*.pdf")}
    for f in (DOCS / "paper_fig" / "pdf").glob("*.pdf"):
        shutil.copy(f, HERE / "paper_fig" / f.name)
    for f in (DOCS / "paper_fig").glob("*.svg"):
        if f.stem in native:
            continue
        subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(HERE / "paper_fig" / (f.stem + ".pdf")), str(f)], check=True)
    for n in names:
        p = build(n)
        r = subprocess.run(["tectonic", "-X", "compile", p.name], cwd=HERE, capture_output=True, text=True)
        warn = [l for l in (r.stdout + r.stderr).splitlines() if re.search(r"error|Overfull|undefined|Undefined|Missing", l)]
        pdf = HERE / (p.stem + ".pdf")
        if r.returncode == 0 and pdf.exists():
            final = {"A": "PAPER_A_reliance.pdf", "B": "PAPER_B_explanation_audit.pdf"}[n]
            (DOCS.parent / "papers").mkdir(exist_ok=True)
            shutil.move(str(pdf), str(DOCS.parent / "papers" / final))
        print(n, "rc", r.returncode, *sorted(set(warn))[:25], sep="\n  ")


main()
