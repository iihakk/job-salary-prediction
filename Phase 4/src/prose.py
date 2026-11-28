"""Plain-text exports of the report prose, with the numbers and the cross-references filled in:
  report/Phase4_prose.txt              headings, paragraphs and bullets in report order
  report/Phase4_prose_no_headers.txt   the same paragraphs and bullets without any title or heading
Tables, figures and captions are left out. The paragraphs are in the same order as in the report."""
import re
from pathlib import Path

REPORT = Path(__file__).resolve().parent.parent / "report"
FILES = ("s_intro", "s_study", "s_choice", "s_model", "s_app", "s_end")


def macros():
    out = {}
    for name, value in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (REPORT / "numbers.tex").read_text()):
        out[name] = value.replace("{,}", ",")
    return out


def label_numbers():
    """Section, figure and table numbers of every \\label, by walking the sources in order."""
    src = "\n".join((REPORT / f"{f}.tex").read_text() for f in FILES)
    nums, sec, sub, fig, tab, inside = {}, 0, 0, 0, 0, None
    for m in re.finditer(r"\\(section\*?|subsection|label|begin|end)\{([^}]*)\}", src):
        kind, arg = m.group(1), m.group(2)
        if kind == "section":
            sec, sub = sec + 1, 0
        elif kind == "subsection":
            sub += 1
        elif kind == "begin" and arg.rstrip("*") in ("figure", "table"):
            inside = arg.rstrip("*")
            fig, tab = (fig + 1, tab) if inside == "figure" else (fig, tab + 1)
        elif kind == "end" and arg.rstrip("*") in ("figure", "table"):
            inside = None
        elif kind == "label":
            nums[arg] = str(fig) if inside == "figure" else str(tab) if inside == "table" else (f"{sec}.{sub}" if sub else str(sec))
    return nums


def clean(text, m, nums, headers=True):
    for _ in range(3):
        text = re.sub(r"\\(\w+)\{\}", lambda g: m.get(g.group(1), g.group(0)), text)
    text = re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", "", text, flags=re.S)
    text = re.sub(r"\\label\{[^}]*\}", "", text)
    text = re.sub(r"~?\\cite\{[^}]*\}", "", text)
    text = re.sub(r"(Sections?|Tables?|Figures?)~\\ref\{([^}]*)\}", lambda g: f"{g.group(1)} {nums[g.group(2)]}", text)
    text = re.sub(r"~?\\ref\{([^}]*)\}", lambda g: " " + nums[g.group(1)], text)
    text = re.sub(r"\\section\*?\{([^}]*)\}", lambda g: ("\n\n" + g.group(1).upper() + "\n") if headers else "\n\n", text)
    text = re.sub(r"\\subsection\{([^}]*)\}", lambda g: ("\n\n" + g.group(1) + "\n") if headers else "\n\n", text)
    text = re.sub(r"\\(textbf|emph)\{([^{}]*)\}", r"\2", text)
    text = re.sub(r"\\begin\{(itemize|enumerate)\}|\\end\{(itemize|enumerate)\}", "", text)
    text = re.sub(r"^\s*\\item\s*", "  - ", text, flags=re.M)
    text = text.replace("$R^2$", "R²").replace("\\$", "\x00").replace("\\%", "%").replace("~", " ").replace("\\,", " ")
    text = text.replace(".\\ ", ". ").replace("`yes'", "'yes'")
    text = text.replace("``", "\"").replace("''", "\"").replace("$+$", "+").replace("$\\times", "x").replace("{,}", ",")
    text = re.sub(r"\\ldots", "...", text)
    text = re.sub(r"\$([^$]*)\$", r"\1", text)
    text = text.replace("\x00", "$")          # literal dollar signs, protected from the math stripping above
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


if __name__ == "__main__":
    m, nums = macros(), label_numbers()
    abstract = clean((REPORT / "abstract.tex").read_text(), m, nums)
    for headers, name in ((True, "Phase4_prose.txt"), (False, "Phase4_prose_no_headers.txt")):
        parts = (["JOB SALARY PREDICTION, PHASE IV: MODEL AND APPLICATION DESIGN", "ABSTRACT\n" + abstract] if headers else [abstract])
        parts += [clean((REPORT / f"{f}.tex").read_text(), m, nums, headers) for f in FILES]
        text = "\n\n".join(parts) + "\n"
        (REPORT / name).write_text(text)
        print(name, len(text.split()), "words;", "LaTeX commands left:", sorted(set(re.findall(r"\\\w+", text))))
    print("cross-references:", nums)
