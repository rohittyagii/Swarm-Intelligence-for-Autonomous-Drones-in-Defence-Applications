import re

with open("main_short.tex", "r") as f:
    text = f.read()

# Add float spacing reductions before \begin{document}
spacing = r"""
\setlength{\textfloatsep}{6pt plus 1.0pt minus 2.0pt}
\setlength{\floatsep}{6pt plus 1.0pt minus 2.0pt}
\setlength{\intextsep}{6pt plus 1.0pt minus 2.0pt}
\setlength{\dbltextfloatsep}{6pt plus 1.0pt minus 2.0pt}
\setlength{\dblfloatsep}{6pt plus 1.0pt minus 2.0pt}
\linespread{0.96}
\begin{document}
"""
text = text.replace(r"\begin{document}", spacing)

# Reduce figure widths
text = text.replace(r"[width=\linewidth]", r"[width=0.85\linewidth]")

# Change table size if needed, but spacing is usually the culprit
with open("main_short.tex", "w") as f:
    f.write(text)

