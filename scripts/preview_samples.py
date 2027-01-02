"""Generate isolated preview fixtures, separate from the two reference workspaces."""

import argparse
import csv
from email.message import EmailMessage
from io import BytesIO
from pathlib import Path

from docx import Document
from ebooklib import epub
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation

from relrag.infrastructure.document_parsers.office_parser import _convert_with_libreoffice
from relrag.infrastructure.document_parsers.registry import supported_extensions


def prepare(dest: Path, font: str):
    dest.mkdir(exist_ok=True, parents=True)
    for i, ext in enumerate(
        sorted(set(supported_extensions()) - {"pdf", "html", "txt", "xlsx", "docx", "xls"})
    ):
        path = dest / ("Orbit-" + ext.upper() + "." + ext)
        code = "ORBIT " + str(8130 + 31 * i)
        lines = ["Orbit inventory", "Preliminary record ORBIT 8000"]
        lines.extend(
            f"Reference {j} | unconfirmed observation in sector {j + 7}." for j in range(1, 43)
        )
        target = "Final orbit confirmation " + code
        lines.extend(["Final observations", target, "End of archive."])
        if ext in ("png", "jpeg", "jpg", "bmp", "tiff", "tif", "webp", "gif"):
            image = Image.new("RGB", (1000, 700), "white")
            canvas = ImageDraw.Draw(image)
            for xy, label in [((45, 40), "ORBIT 8000"), ((442, 480), code)]:
                canvas.text(xy, label, fill="black", font=ImageFont.truetype(font, 60))
            image.save(path)
        elif ext == "doc":
            doc = Document()
            for line in lines:
                doc.add_paragraph(line)
            source = BytesIO()
            doc.save(source)
            path.write_bytes(_convert_with_libreoffice(source.getvalue(), "docx", "doc"))
        elif ext == "pptx":
            slides = Presentation()
            for j in range(7):
                slide = slides.slides.add_slide(slides.slide_layouts[0])
                slide.shapes.title.text = "Orbit record " + str(j + 1)
                slide.placeholders[1].text = target if j == 5 else lines[j + 1]
            slides.save(path)
        elif ext in ("csv", "tsv"):
            delimiter = "," if ext == "csv" else "\t"
            with path.open("w", newline="") as f:
                writer = csv.writer(f, delimiter=delimiter)
                for j, line in enumerate(lines):
                    writer.writerow(["", line, "", "A" + delimiter + "B", "orbit " + str(j)])
        elif ext == "md":
            path.write_text("# " + "\n\n".join(lines))
        elif ext == "htm":
            path.write_text(
                "<!doctype html><html><head><style>p{font:22px sans-serif;padding:9px}</style></head><body>"
                + "".join("<p>" + line + "</p>" for line in lines)
                + "</body></html>"
            )
        elif ext == "eml":
            message = EmailMessage()
            message["Subject"] = "Confirmed archive"
            message["From"] = "test@example.invalid"
            message["To"] = "archive@example.invalid"
            message.set_content("\n\n".join(lines))
            path.write_bytes(message.as_bytes())
        elif ext in ("fb2", "epub"):
            sections = [
                "<h1>" + part[0] + "</h1>" + "".join("<p>" + x + "</p>" for x in part[1:])
                for part in (lines[:-3], lines[-3:])
            ]
            if ext == "fb2":
                path.write_text(
                    "<FictionBook><body>"
                    + "".join(
                        "<section>" + s.replace("h1>", "title>") + "</section>" for s in sections
                    )
                    + "</body></FictionBook>"
                )
            else:
                book = epub.EpubBook()
                book.set_identifier("orbit-sample")
                book.set_title("Orbit records")
                book.set_language("en")
                spine = []
                for n, html in enumerate(sections):
                    chapter = epub.EpubHtml(
                        title="Record " + str(n + 1), file_name=f"part{n}.xhtml"
                    )
                    chapter.content = html
                    book.add_item(chapter)
                    spine.append(chapter)
                book.spine = spine
                book.toc = spine
                book.add_item(epub.EpubNcx())
                epub.write_epub(str(path), book)
        else:
            raise AssertionError("Missing acceptance example for " + ext)
        print(ext, code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("font")
    args = parser.parse_args()
    prepare(args.dest, args.font)
