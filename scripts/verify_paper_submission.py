"""Automated IJCAI 2027 submission compliance and anonymization verifier."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # PyMuPDF fallback

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LEAK_PATTERNS = [
    r"arav",
    r"kataria",
    r"aravkataria",
    r"gmail\.com",
    r"github\.com/aravkataria",
    r"lenovo",
    r"openreview",
    r"independent\s+researcher",
]

TITLE_CASE_SMALL_WORDS = {
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "into",
    "nor", "of", "on", "or", "over", "per", "the", "to", "via", "vs",
    "vs.", "with",
}


def _strip_latex_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        # Strip unescaped % comments
        cleaned = re.sub(r"(?<!\\)%.*$", "", line)
        lines.append(cleaned)
    return "\n".join(lines)


def count_abstract_words(tex_text: str) -> int:
    clean = _strip_latex_comments(tex_text)
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", clean, re.DOTALL)
    if not m:
        raise ValueError("Missing \\begin{abstract}...\\end{abstract} block in main.tex")
    abs_body = m.group(1)
    # Remove simple formatting commands while keeping their inner text
    abs_body = re.sub(r"\\(?:textbf|emph|textit|texttt|underline)\{([^{}]*)\}", r"\1", abs_body)
    abs_body = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", abs_body)
    abs_body = abs_body.replace("---", " ").replace("--", " ")
    abs_body = re.sub(r"[{}$\\]", " ", abs_body)
    words = [w for w in abs_body.split() if re.search(r"[A-Za-z0-9]", w)]
    return len(words)


def check_title_case_headings(tex_text: str) -> list[str]:
    clean = _strip_latex_comments(tex_text)
    violations: list[str] = []
    pattern = re.compile(r"\\(?:title|section\*?|subsection\*?)\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}")
    for m in pattern.finditer(clean):
        raw_heading = m.group(1).strip()
        if raw_heading.lower() == "references":
            continue
        # Strip inner LaTeX commands for word inspection
        heading = re.sub(r"\\(?:textbf|emph|textit|texttt|textsc)\{([^{}]*)\}", r"\1", raw_heading)
        heading = re.sub(r"\$[^$]*\$", "MATH", heading)
        heading = re.sub(r"[{}\\]", "", heading)
        words = re.split(r"[\s]+", heading.strip())
        for idx, word in enumerate(words):
            # Split hyphenated parts
            subwords = word.split("-")
            for sub_idx, sw in enumerate(subwords):
                core = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", sw)
                if not core or core == "MATH" or core[0].isdigit():
                    continue
                is_first = (idx == 0 and sub_idx == 0) or (idx > 0 and words[idx - 1].endswith(":"))
                lower_core = core.lower()
                if is_first or lower_core not in TITLE_CASE_SMALL_WORDS:
                    if core[0].islower():
                        violations.append(f"Heading '{raw_heading}' -> word '{core}' not capitalized")
    return violations


def find_leaks_in_text(text: str, source_name: str) -> list[str]:
    leaks: list[str] = []
    for pat in LEAK_PATTERNS:
        for m in re.finditer(pat, text, re.IGNORECASE):
            snippet_start = max(0, m.start() - 25)
            snippet_end = min(len(text), m.end() + 25)
            snippet = text[snippet_start:snippet_end].replace("\n", " ")
            leaks.append(f"{source_name}: matched /{pat}/ in '...{snippet}...'")
    return leaks


def check_bib_keys(tex_text: str, bib_text: str) -> tuple[list[str], list[str]]:
    clean_tex = _strip_latex_comments(tex_text)
    cited: set[str] = set()
    for m in re.finditer(r"\\(?:cite|shortcite|citeauthor|citeyear|nocite)\*?\{([^}]+)\}", clean_tex):
        for key in m.group(1).split(","):
            k = key.strip()
            if k:
                cited.add(k)
    defined = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text))
    missing = sorted(cited - defined)
    return sorted(cited), missing


def verify_submission(paper_dir: Path | None = None, check_repo_files: bool = True) -> dict:
    if paper_dir is None:
        paper_dir = PROJECT_ROOT / "paper"

    errors: list[str] = []
    warnings: list[str] = []

    main_tex_path = paper_dir / "main.tex"
    main_pdf_path = paper_dir / "main.pdf"
    main_log_path = paper_dir / "main.log"
    bib_path = paper_dir / "references.bib"
    appendix_tex_path = paper_dir / "appendix.tex"
    appendix_pdf_path = paper_dir / "appendix.pdf"

    if not main_tex_path.exists():
        errors.append(f"Missing {main_tex_path}")
        return {"passed": False, "errors": errors, "warnings": warnings}

    tex_text = main_tex_path.read_text(encoding="utf-8")
    clean_tex = _strip_latex_comments(tex_text)

    # 1. Abstract word count <= 200
    try:
        abstract_words = count_abstract_words(tex_text)
        if abstract_words > 200:
            errors.append(f"Abstract exceeds 200 words: {abstract_words} words")
    except ValueError as exc:
        abstract_words = -1
        errors.append(str(exc))

    # 2. Title Case headings
    heading_violations = check_title_case_headings(tex_text)
    errors.extend(heading_violations)

    # 3. Prohibited anonymous submission sections
    if re.search(r"\\section\*?\{[^}]*(acknowledg|contribution)[^}]*\}", clean_tex, re.IGNORECASE):
        errors.append("Found prohibited Acknowledgments or Contribution Statement section in anonymous main.tex")

    # 4. Line numbers & IJCAI template info
    if not re.search(r"\\usepackage\[switch\]\{lineno\}", clean_tex):
        errors.append("Missing uncommented \\usepackage[switch]{lineno} in main.tex")
    if not re.search(r"\\linenumbers\b", clean_tex):
        errors.append("Missing uncommented \\linenumbers in main.tex")

    pdfinfo_match = re.search(r"\\pdfinfo\s*\{([^}]*)\}", clean_tex, re.DOTALL)
    if not pdfinfo_match or "/TemplateVersion (IJCAI.2027.0)" not in pdfinfo_match.group(1):
        errors.append("Missing intact \\pdfinfo{ /TemplateVersion (IJCAI.2027.0) } block")
    elif re.search(r"/(Author|Title|Subject|Keywords)\b", pdfinfo_match.group(1)):
        errors.append("\\pdfinfo must not contain /Author, /Title, /Subject, or /Keywords")

    # 5. BibTeX keys
    if bib_path.exists():
        bib_text = bib_path.read_text(encoding="utf-8")
        cited_keys, missing_keys = check_bib_keys(tex_text, bib_text)
        if missing_keys:
            errors.append(f"Missing BibTeX keys in references.bib: {missing_keys}")
    else:
        cited_keys = []
        errors.append(f"Missing {bib_path}")

    # 6. LaTeX log checks
    if main_log_path.exists():
        log_text = main_log_path.read_text(encoding="utf-8", errors="replace")
        undef_patterns = [
            r"LaTeX Warning: Citation .+ undefined",
            r"LaTeX Warning: Reference .+ undefined",
            r"There were undefined references",
            r"There were undefined citations",
        ]
        for pat in undef_patterns:
            if re.search(pat, log_text):
                errors.append(f"main.log contains undefined ref/citation warning matching /{pat}/")
    else:
        errors.append(f"Missing {main_log_path}; compile paper/main.tex first")

    # 7. PDF page limits, undefined '?' checks, and leaks
    num_pages = 0
    ref_start_page = None
    if not main_pdf_path.exists():
        errors.append(f"Missing {main_pdf_path}; compile paper/main.tex first")
    else:
        with fitz.open(main_pdf_path) as doc:
            num_pages = len(doc)
            if num_pages > 9:
                errors.append(f"main.pdf exceeds 9 total pages: {num_pages} pages")

            metadata = doc.metadata or {}
            for field in ("author", "title", "subject", "keywords"):
                val = (metadata.get(field) or "").strip()
                if field == "author" and val:
                    errors.append(f"PDF metadata 'author' is non-empty: '{val}'")
                if val:
                    errors.extend(find_leaks_in_text(val, f"main.pdf metadata[{field}]"))

            full_pdf_text = []
            for p_idx in range(num_pages):
                page_text = doc[p_idx].get_text("text")
                full_pdf_text.append(page_text)
                if re.search(r"^\s*References\s*$", page_text, re.MULTILINE):
                    if ref_start_page is None:
                        ref_start_page = p_idx + 1  # 1-indexed

                # Check for unresolved ?? or [?] or 'Figure ?' / 'Table ?' / 'Section ?' / 'Algorithm ?'
                if "??" in page_text or "[?]" in page_text:
                    errors.append(f"main.pdf page {p_idx + 1} contains unresolved '??' or '[?]'")
                if re.search(r"\b(?:Figure|Fig\.|Table|Section|Sec\.|Algorithm|Eq\.)\s*\?", page_text):
                    errors.append(f"main.pdf page {p_idx + 1} contains unresolved '?' cross-reference")

                # Check pages 8-9 strictly contain only references (no body headings / tables / figures)
                if p_idx >= 7:
                    if re.search(r"^\s*(?:Table|Figure)\s+\d+:", page_text, re.MULTILINE):
                        errors.append(f"main.pdf page {p_idx + 1} contains table/figure caption past page 7")
                    if re.search(r"^\s*[1-9]\s+[A-Z][a-zA-Z]+", page_text, re.MULTILINE):
                        # Avoid matching reference page numbers or years; check numbered section titles
                        for m_sec in re.finditer(r"^\s*([1-9](?:\.\d+)?)\s+([A-Z][A-Za-z]+)", page_text, re.MULTILINE):
                            if ref_start_page is None or (p_idx + 1) < ref_start_page:
                                errors.append(
                                    f"main.pdf page {p_idx + 1} contains body section '{m_sec.group(0)}' past page 7"
                                )

            joined_pdf_text = "\n".join(full_pdf_text)
            errors.extend(find_leaks_in_text(joined_pdf_text, "main.pdf"))

            if ref_start_page is None:
                errors.append("Could not detect 'References' heading in main.pdf")
            else:
                if ref_start_page > 8:
                    errors.append(f"References start on page {ref_start_page}, meaning body exceeded 7 pages")
                ref_pages_count = num_pages - ref_start_page + 1
                if ref_start_page <= 7 and num_pages > 7:
                    # Check if body ended on page 7 and references started on page 7 or 8
                    if ref_pages_count > 2 and not (ref_start_page == 7 and num_pages == 8):
                        errors.append(
                            f"References span too many pages (starts p.{ref_start_page}, ends p.{num_pages})"
                        )
                elif ref_pages_count > 2:
                    errors.append(f"References occupy {ref_pages_count} pages (max 2 allowed)")

    # 8. Check appendix PDF/TeX if present
    if appendix_tex_path.exists():
        app_tex = appendix_tex_path.read_text(encoding="utf-8")
        errors.extend(find_leaks_in_text(app_tex, "paper/appendix.tex"))
    if appendix_pdf_path.exists():
        with fitz.open(appendix_pdf_path) as app_doc:
            app_meta = app_doc.metadata or {}
            if (app_meta.get("author") or "").strip():
                errors.append(f"appendix.pdf metadata 'author' is non-empty: '{app_meta.get('author')}'")
            app_text = "\n".join(p.get_text("text") for p in app_doc)
            if "??" in app_text or "[?]" in app_text:
                errors.append("appendix.pdf contains unresolved '??' or '[?]'")
            errors.extend(find_leaks_in_text(app_text, "appendix.pdf"))

    # 9. Source & repo anonymization checks
    errors.extend(find_leaks_in_text(tex_text, "paper/main.tex"))
    if bib_path.exists():
        errors.extend(find_leaks_in_text(bib_path.read_text(encoding="utf-8"), "paper/references.bib"))

    if check_repo_files:
        for rel in ("README.md", "pyproject.toml", "run.py"):
            p = PROJECT_ROOT / rel
            if p.exists():
                errors.extend(find_leaks_in_text(p.read_text(encoding="utf-8", errors="replace"), rel))

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "num_pages": num_pages,
        "ref_start_page": ref_start_page,
        "abstract_words": abstract_words,
        "cited_keys_count": len(cited_keys),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify IJCAI 2027 submission compliance and anonymization.")
    parser.add_argument(
        "--paper-dir",
        type=Path,
        default=PROJECT_ROOT / "paper",
        help="Path to paper directory containing main.tex and main.pdf.",
    )
    parser.add_argument(
        "--skip-repo-files",
        action="store_true",
        help="Only inspect paper/ files and skip README.md/pyproject.toml/run.py.",
    )
    args = parser.parse_args()

    result = verify_submission(paper_dir=args.paper_dir, check_repo_files=not args.skip_repo_files)
    print("=" * 72)
    print("IJCAI 2027 SUBMISSION VERIFICATION REPORT")
    print("=" * 72)
    print(f"PDF Pages:       {result['num_pages']} (max 9)")
    print(f"References Page: {result['ref_start_page']}")
    print(f"Abstract Words:  {result['abstract_words']} (max 200)")
    print(f"Cited Keys:      {result['cited_keys_count']}")

    if result["warnings"]:
        print("\nWarnings:")
        for w in result["warnings"]:
            print(f"  [WARN] {w}")

    if result["errors"]:
        print("\nFailures:")
        for err in result["errors"]:
            print(f"  [FAIL] {err}")
        print("\n[RESULT] VERIFICATION FAILED")
        return 1

    print("\n[RESULT] ALL IJCAI 2027 COMPLIANCE & ANONYMIZATION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
