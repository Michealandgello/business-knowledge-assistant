from pathlib import Path

sample = (
    "Paragraph one is short and clean.\n\n"
    "Paragraph two is much longer so it forces _find_break to fall back from "
    "paragraph breaks to sentence endings. " * 12
    + "\n\n\n\n"  # Tests 3+ newline collapsing
    + "   Paragraph three has   extra   spaces\tand\ttabs.   \n"
    + "It also has single newlines.\n"
    + "Every sentence here should stay intact when chunked. " * 10
)

out = Path("knowledge/test_large.txt")
out.parent.mkdir(exist_ok=True)
out.write_text(sample * 3, encoding="utf-8")
print(f"Created {out} ({len(sample * 3)} chars)")