# Source locations in search results

RelRAG stores a position for each chunk when a parser can map its indexed text
back to the original file. Search APIs return it as `location`; the
OpenAI-compatible vector store endpoint includes the same object in result
`attributes.location`. The existing `chunk_id` identifies the indexed excerpt.

Locations use version 1 and one-based coordinates:

| `type` | Fields | Meaning |
| --- | --- | --- |
| `pdf_page` | `page` | Physical PDF page |
| `pptx_slide` | `slide` | Presentation slide |
| `spreadsheet_range` | `sheet`, `range` | Sheet name and cell range, such as `B7:D7`; CSV and TSV use the synthetic sheet name `CSV` |
| `docx_paragraph` | `paragraph` | Paragraph ordinal in the document body |
| `docx_table_row` | `row` | Table row ordinal in the document body |

For a chunk spanning multiple source parts, RelRAG returns the location of the
part containing the chunk's first indexed character. Existing chunks receive a
null location until they are reindexed; uploads processed after migration carry
coordinates automatically.
