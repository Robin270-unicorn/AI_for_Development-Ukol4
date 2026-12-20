# Sample research corpus: home composting

These seven Markdown documents are the Researcher's RAG corpus for the example
run. They were written for this homework and summarise widely published,
general home-composting guidance. They are teaching material, not an
authoritative horticultural reference.

Each `##` section is one retrieval chunk. The fact-checker accepts a claim only
when the cited chunk supports it, so the final blog post can only be as accurate
as these files.

To write about another topic, put your own `.md` or `.txt` files in a folder and
run `studio.py --corpus <folder>`. The index is rebuilt when the files change.
